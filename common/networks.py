import torch.nn as nn


def mlp(in_dim: int, hidden: list[int], out_dim: int,
        activation: type[nn.Module] = nn.ReLU) -> nn.Sequential:
    """Fully connected mlp with linear output."""
    layers, last = [], in_dim
    for h in hidden:
        layers += [nn.Linear(last, h), activation()]
        last = h
    layers.append(nn.Linear(last, out_dim))
    return nn.Sequential(*layers)