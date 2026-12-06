"""Brent's root finder in exact Decimal arithmetic (bracketing => never diverges)."""
from __future__ import annotations

from decimal import Decimal
from typing import Callable


class ConvergenceError(RuntimeError):
    pass


def brent(
    f: Callable[[Decimal], Decimal],
    a: Decimal,
    b: Decimal,
    *,
    xtol: Decimal = Decimal("1e-18"),
    maxiter: int = 300,
) -> Decimal:
    fa, fb = f(a), f(b)
    if fa == 0:
        return a
    if fb == 0:
        return b
    if (fa > 0) == (fb > 0):
        raise ValueError("root is not bracketed by [a, b]")
    if abs(fa) < abs(fb):
        a, b, fa, fb = b, a, fb, fa
    c, fc = a, fa
    d = c
    mflag = True
    for _ in range(maxiter):
        if fb == 0 or abs(b - a) <= xtol:
            return b
        if fa != fc and fb != fc:  # inverse quadratic interpolation
            s = (a * fb * fc / ((fa - fb) * (fa - fc))
                 + b * fa * fc / ((fb - fa) * (fb - fc))
                 + c * fa * fb / ((fc - fa) * (fc - fb)))
        else:                       # secant
            s = b - fb * (b - a) / (fb - fa)
        lo, hi = sorted(((3 * a + b) / 4, b))
        if (not (lo < s < hi)
                or (mflag and abs(s - b) >= abs(b - c) / 2)
                or (not mflag and abs(s - b) >= abs(c - d) / 2)
                or (mflag and abs(b - c) < xtol)
                or (not mflag and abs(c - d) < xtol)):
            s = (a + b) / 2          # bisection fallback guarantees progress
            mflag = True
        else:
            mflag = False
        fs = f(s)
        d, c, fc = c, b, fb
        if (fa > 0) != (fs > 0):
            b, fb = s, fs
        else:
            a, fa = s, fs
        if abs(fa) < abs(fb):
            a, b, fa, fb = b, a, fb, fa
    raise ConvergenceError(f"Brent did not converge in {maxiter} iterations")
