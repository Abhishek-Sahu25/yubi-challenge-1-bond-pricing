"""Test helper: run a test body at the engine's 50-digit Decimal precision.

Decimal arithmetic uses the AMBIENT context, so an expected value computed in a test at the
default 28 digits cannot match an engine result computed at 50 digits better than ~1e-28.
"""
import functools
from decimal import localcontext


def p50(fn):
    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        with localcontext() as ctx:
            ctx.prec = 50
            return fn(*args, **kwargs)
    return wrapper
