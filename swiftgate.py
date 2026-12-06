"""
swiftgate.py
ANN Assignment #1 - Question 3: custom activation function

SwiftGate (a rational self-gated unit)
--------------------------------------
Gate the input with a softsign-based gate instead of the sigmoid that Swish uses:

    f(x) = x * 0.5 * (1 + x / (1 + |x|))

Working the two sides out separately gives an equivalent closed form with no
product of two terms:

    f(x) = max(x, 0) - |x| / (2 (1 + |x|))

Derivative (full step-by-step derivation is in the Q3 write-up):

    f'(x) = 1 - 1 / (2 (1 + x)^2)      for x >= 0
    f'(x) =     1 / (2 (1 - x)^2)      for x <  0

or, with t(x) = 1 / (2 (1 + |x|)^2):   f'(x) = t(x) if x < 0 else 1 - t(x)

Properties: f(0) = 0, f'(0) = 1/2, 0 < f'(x) < 1 everywhere, f''(x) = 1/(1+|x|)^3 > 0
(so f is C2 and strictly convex, hence non-linear), range (-0.5, inf), no exp/log,
no learnable parameters.

Usage
-----
    from swiftgate import SwiftGate
    act = SwiftGate()
    y = act(x)

Self-test (run this once and keep a screenshot for the report):
    py -3.14 swiftgate.py
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


def swiftgate_derivative(x: torch.Tensor) -> torch.Tensor:
    """Analytic f'(x). Also used for the derivative plot in Question 4."""
    t = 0.5 / (1.0 + x.abs()).square()
    return torch.where(x >= 0, 1.0 - t, t)


class _SwiftGateFunction(torch.autograd.Function):
    """Forward uses the closed form; backward uses the hand-derived f'(x)."""

    @staticmethod
    def forward(ctx, x):
        ctx.save_for_backward(x)
        a = x.abs()
        return F.relu(x) - 0.5 * a / (1.0 + a)

    @staticmethod
    def backward(ctx, grad_output):
        (x,) = ctx.saved_tensors
        return grad_output * swiftgate_derivative(x)


class SwiftGate(nn.Module):
    """SwiftGate activation: f(x) = x * 0.5 * (1 + x / (1 + |x|))."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return _SwiftGateFunction.apply(x)

    def extra_repr(self) -> str:
        return "f(x) = max(x,0) - |x| / (2(1+|x|))"


# --------------------------------------------------------------------------- #
# Self-tests
# --------------------------------------------------------------------------- #
def _direct(x):
    """Textbook definition, written independently of the class above."""
    return x * 0.5 * (1.0 + x / (1.0 + x.abs()))


if __name__ == "__main__":
    torch.manual_seed(0)
    act = SwiftGate()

    # 1) forward matches the definition f(x) = x * gate(x)
    x = torch.linspace(-10, 10, 4001, dtype=torch.float64)
    err = (act(x) - _direct(x)).abs().max().item()
    print(f"1) forward vs definition, max abs error      : {err:.2e}")
    assert err < 1e-12

    # 2) hand-derived derivative matches autograd on the plain definition
    xr = x.clone().requires_grad_(True)
    _direct(xr).sum().backward()
    err = (swiftgate_derivative(x) - xr.grad).abs().max().item()
    print(f"2) analytic f' vs autograd of definition      : {err:.2e}")
    assert err < 1e-12

    # 3) custom backward passes PyTorch gradcheck (finite differences), incl. x = 0
    pts = torch.cat([torch.randn(50, dtype=torch.float64) * 3,
                     torch.tensor([0.0, 1e-3, -1e-3], dtype=torch.float64)])
    pts.requires_grad_(True)
    ok = torch.autograd.gradcheck(_SwiftGateFunction.apply, (pts,), eps=1e-6, atol=1e-6)
    print(f"3) torch.autograd.gradcheck                   : {ok}")
    assert ok

    # 4) derivative is continuous at 0 and stays strictly between 0 and 1
    d0 = swiftgate_derivative(torch.tensor([-1e-9, 0.0, 1e-9], dtype=torch.float64)).tolist()
    d_all = swiftgate_derivative(x)
    print(f"4) f' around 0 (-1e-9, 0, 1e-9)               : {[round(v, 6) for v in d0]}")
    print(f"   min f' = {d_all.min().item():.6f}, max f' = {d_all.max().item():.6f} on [-10, 10]")
    assert d_all.min() > 0 and d_all.max() < 1

    # 5) value table for the report
    print("\n      x        f(x)       f'(x)")
    for v in [-20, -5, -3, -1, 0, 1, 3, 5]:
        t = torch.tensor(float(v), dtype=torch.float64)
        print(f"  {v:>5}   {act(t).item():>9.4f}   {swiftgate_derivative(t).item():>9.4f}")

    print("\nAll SwiftGate checks passed.")
