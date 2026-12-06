"""
activations.py
ANN Assignment #1 - Question 2.4 (baseline activations)

Every activation is created by name through get_activation(), so the network code
never hard-codes one. In Milestone 3 the custom activation is added as ONE extra
entry in ACTIVATIONS and the rest of the pipeline picks it up automatically.
"""

import torch
import torch.nn as nn

from swiftgate import SwiftGate


class Swish(nn.Module):
    """Swish: f(x) = x * sigmoid(x)   (beta = 1, same as SiLU)."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.sigmoid(x)


# name -> factory returning a fresh nn.Module. Dict order = order used in tables/plots.
ACTIVATIONS = {
    "relu":       lambda: nn.ReLU(),
    "leaky_relu": lambda: nn.LeakyReLU(negative_slope=0.01),   # alpha = 0.01
    "elu":        lambda: nn.ELU(alpha=1.0),                    # alpha = 1.0
    "swish":      lambda: Swish(),
    "tanh":       lambda: nn.Tanh(),
    "swiftgate":  lambda: SwiftGate(),                          # Question 3, custom
}

DISPLAY_NAMES = {
    "relu": "ReLU",
    "leaky_relu": "Leaky ReLU",
    "elu": "ELU",
    "swish": "Swish",
    "tanh": "Tanh",
    "swiftgate": "SwiftGate",
}


def get_activation(name: str) -> nn.Module:
    if name not in ACTIVATIONS:
        raise ValueError(f"Unknown activation '{name}'. Available: {list(ACTIVATIONS)}")
    return ACTIVATIONS[name]()


if __name__ == "__main__":
    x = torch.linspace(-3, 3, 7)
    for n in ACTIVATIONS:
        print(f"{n:<11}", [round(v, 4) for v in get_activation(n)(x).tolist()])
