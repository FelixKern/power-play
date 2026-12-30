import argparse
import dataclasses
import random

import numpy as np
import torch

from common.envs import HOCKEY_ENVS, make_env
from evaluate.evaluate import evaluate
from common.logger import Logger
from common.replay_buffer import ReplayBuffer
from common.hockey_prefill import prefill_buffer
from common.trainer import train_off_policy
from sac.sac import SACAgent, SACConfig
from sac.tqc import TQCAgent, TQCConfig
from sac.q_bias import q_bias

ALGOS = {"sac": (SACAgent, SACConfig), "tqc": (TQCAgent, TQCConfig)}


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--algo", choices=ALGOS, default="sac")
    p.add_argument("--env", default="Pendulum-v1")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--experiment", default=None, help="run name, default: the algo name")
    p.add_argument("--device", default="cpu")
    p.add_argument("--threads", type=int, default=1, help="torch CPU threads")
    # training loop
    p.add_argument("--total-steps", type=int, default=100_000)
    p.add_argument("--start-steps", type=int, default=5_000, help="random actions at the start")
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--buffer-size", type=int, default=1_000_000)
    p.add_argument("--updates-per-step", type=int, default=1, help="update-to-data ratio")
    p.add_argument("--eval-every", type=int, default=5_000)
    p.add_argument("--eval-episodes", type=int, default=10)
    p.add_argument("--checkpoint-every", type=int, default=50_000)
    # algorithm (None = default from SACConfig / TQCConfig)
    p.add_argument("--gamma", type=float)
    p.add_argument("--tau", type=float)
    p.add_argument("--lr", type=float, help="sets lr_actor, lr_critic and lr_alpha")    
    p.add_argument("--hidden-actor", type=int, nargs="+", help="e.g. --hidden-actor 256 256")
    p.add_argument("--hidden-critic", type=int, nargs="+", help="e.g. --hidden-critic 512 512 512")
    p.add_argument("--init-alpha", type=float)
    p.add_argument("--n-critics", type=int)
    p.add_argument("--n-quantiles", type=int, help="TQC only")
    p.add_argument("--drop-per-net", type=int, help="TQC only")
    # Q-bias measurement (REDQ)
    p.add_argument("--q-bias-states", type=int, default=1000, help="state-action pairs per measurement, 0 = off")
    p.add_argument("--q-bias-cutoff", type=int, default=350, help="use only the first steps of each episode")
    p.add_argument("--q-bias-max-steps", type=int, default=None,
                   help="time limit of the measurement env, 1000 as in REDQ (default: env's, Pendulum 200)")    
    # Hockey: fill the replay buffer with basic opponent games before training (off policy)
    p.add_argument("--prefill-steps", type=int, default=0, help="env steps of demonstrations, 0 = off")
    p.add_argument("--prefill-players", nargs=2, default=["strong", "weak"],
                   help="left and right player of the demonstration games")
    p.add_argument("--prefill-one-side", action="store_true",
                   help="store only the left players transitions (default: both, mirrored)")
    return p.parse_args()


def build_config(args, config_cls):
    overrides = {"gamma": args.gamma, "tau": args.tau, "init_alpha": args.init_alpha,
                 "n_critics": args.n_critics, "n_quantiles": args.n_quantiles,
                 "drop_per_net": args.drop_per_net}
    if args.lr is not None:
        overrides.update(lr_actor=args.lr, lr_critic=args.lr, lr_alpha=args.lr)
    if args.hidden_actor is not None:
        overrides["hidden_actor"] = args.hidden_actor
    if args.hidden_critic is not None:
        overrides["hidden_critic"] = args.hidden_critic
    known = {f.name for f in dataclasses.fields(config_cls)}
    for k, v in overrides.items():
        if v is not None and k not in known:
            raise SystemExit(f"--{k.replace('_', '-')} is not a parameter of {config_cls.__name__}")
    return config_cls(**{k: v for k, v in overrides.items() if v is not None})


def main():
    args = parse_args()
    torch.set_num_threads(args.threads)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    env, eval_env = make_env(args.env), make_env(args.env)

    extra_eval = None
    if args.env in HOCKEY_ENVS:
        if HOCKEY_ENVS[args.env][0] == "NORMAL":
            vs_envs = {o: make_env(f"Hockey-{o}") for o in ("weak", "strong")}

            def extra_eval(ag):
                res = {}
                for o, e in vs_envs.items():
                    r = evaluate(ag, e, n_episodes=args.eval_episodes, seed=30_000 + args.seed)
                    res.update({f"{k}_{o}": v for k, v in r.items() if k.endswith("_rate")})
                return res
    elif args.q_bias_states > 0:
        # Q-bias measurement as in REDQ (Pendulum etc.)
        bias_env = make_env(args.env, max_episode_steps=args.q_bias_max_steps)
        limit = bias_env.spec.max_episode_steps
        if limit is not None and limit < 1000:
            raise SystemExit(f"{args.env} episodes end after {limit} steps. The Q-bias measurement "
                             "(REDQ setting) needs 1000-step episodes, of which the first 350 are used. "
                             "Use --q-bias-max-steps 1000 (or --q-bias-states 0 to switch it off).")
        extra_eval = lambda ag: q_bias(ag, bias_env, n_states=args.q_bias_states,
                                       cutoff=args.q_bias_cutoff, seed=20_000 + args.seed)

    obs_dim = env.observation_space.shape[0]
    act_dim = env.action_space.shape[0]

    agent_cls, config_cls = ALGOS[args.algo]
    cfg = build_config(args, config_cls)
    agent = agent_cls(obs_dim, act_dim, cfg, device=args.device)
    buffer = ReplayBuffer(obs_dim, act_dim, args.buffer_size, device=args.device, seed=args.seed)

    if args.prefill_steps > 0:
        if args.env not in HOCKEY_ENVS:
            raise SystemExit("--prefill-steps is only implemented for Hockey")
        stats = prefill_buffer(buffer, env, args.prefill_steps, players=tuple(args.prefill_players),
                               both_sides=not args.prefill_one_side)
        print(f"prefilled replay buffer: {stats}", flush=True)

    logger = Logger(args.env, args.experiment or args.algo, args.seed,
                    config={"args": vars(args), "agent": dataclasses.asdict(cfg)})
    print(f"{args.algo} on {args.env}, seed {args.seed} -> {logger.dir}\n{cfg}", flush=True)

    train_off_policy(agent, env, eval_env, buffer, logger,
                     total_steps=args.total_steps, start_steps=args.start_steps,
                     batch_size=args.batch_size, updates_per_step=args.updates_per_step,
                     eval_every=args.eval_every, eval_episodes=args.eval_episodes,
                     checkpoint_every=args.checkpoint_every, seed=args.seed, extra_eval=extra_eval)


if __name__ == "__main__":
    main()