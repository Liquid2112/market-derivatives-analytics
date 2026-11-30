"""Short-horizon pricing: the slider's leftmost stop is tau=0.02, where the
dispersion s is close to the old fixed grid spacing (0.2). No-arbitrage must hold
there too, not only at moderate tau."""
import math

import pytest

from derivatives_engine import engine as e

PS = [0.02, 0.05, 0.115, 0.17, 0.3, 0.5, 0.6, 0.8, 0.95]
KS = [0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 0.9]


@pytest.mark.parametrize("tau", [0.001, 0.01, 0.02, 0.04, 0.1, 0.5, 0.98])
def test_bounds_and_parity(tau):
    for p in PS:
        for k in KS:
            c = e.fair_price(p, k, "call", tau)
            q = e.fair_price(p, k, "put", tau)
            assert max(p - k, 0) - 1e-8 <= c <= p * (1 - k) + 1e-8, (p, k)
            assert max(k - p, 0) - 1e-8 <= q <= (1 - p) * k + 1e-8, (p, k)
            assert c - q == pytest.approx(p - k, abs=1e-8), (p, k)


@pytest.mark.parametrize("tau", [0.01, 0.02, 0.04, 0.1, 0.5, 0.98])
def test_greek_signs_and_delta_range(tau):
    for i in range(2, 99, 3):
        g = e.greeks(i / 100, 0.5, "call", tau)
        assert -1e-4 <= g["delta"] <= 1 + 1e-4
        assert g["gamma"] >= -1e-3
        assert g["vega"] >= -1e-4
        assert g["theta"] >= -1e-3


def test_matches_direct_z_space_integration():
    # Independent check: fine trapezoid in Z, bisection for the drift.
    n, zmax = 8000, 9.0
    h = 2 * zmax / n
    zs = [-zmax + i * h for i in range(n + 1)]
    ws = [math.exp(-z * z / 2) / math.sqrt(2 * math.pi) * h for z in zs]
    for tau, p, k in [(0.02, 0.17, 0.2), (0.1, 0.17, 0.2), (0.5, 0.3, 0.2)]:
        s = 2 * math.sqrt(tau / (1 - tau))
        lo, hi = -20.0, 20.0
        for _ in range(60):
            m = (lo + hi) / 2
            mean = sum(w * e._logistic(m + s * z) for w, z in zip(ws, zs))
            lo, hi = (m, hi) if mean < p else (lo, m)
        want = sum(w * max(e._logistic(m + s * z) - k, 0) for w, z in zip(ws, zs))
        assert e.fair_price(p, k, "call", tau) == pytest.approx(want, abs=1e-6)
