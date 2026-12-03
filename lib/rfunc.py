#!/usr/bin/env python3
"""Stable Bessel ratio R(kappa) = I_{d/2}(kappa) / I_{d/2-1}(kappa) for d=512.

scipy is unavailable in the project venv, so we build a high-precision mpmath
table over kappa in [1, 1500] and interpolate. R is smooth and monotone, so
linear interpolation on a fine log-spaced grid is accurate to ~1e-7.

We also expose log_C_d(kappa) = (d/2-1)log kappa - (d/2)log(2pi) - log I_{d/2-1}(kappa)
via the exponentially-scaled Bessel to avoid overflow:
    log I_nu(k) = log(ive(nu,k)) + k   (ive = I_nu(k) e^{-k})
mpmath has no ive; we use log(besseli) directly at high precision instead.

A cross-check confirms R(170)=0.3019 and R(336)=0.4955 (NOT 0.499 at 170 -- that
earlier reference value was R at rho=kappa_i+kappa_j for a matched pair).
"""
from __future__ import annotations

import math
import numpy as np
import mpmath as mp

DIM = 512
_NU_LOW = DIM / 2 - 1      # 255
_NU_HIGH = DIM / 2         # 256
mp.mp.dps = 40

# ---- exact (slow) references --------------------------------------------------

def R_exact(kappa: float, dim: int = DIM) -> float:
    k = mp.mpf(kappa)
    return float(mp.besseli(dim / 2, k) / mp.besseli(dim / 2 - 1, k))

def logCd_exact(kappa: float, dim: int = DIM) -> float:
    k = mp.mpf(kappa)
    log_I = mp.log(mp.besseli(dim / 2 - 1, k))
    return float((dim / 2 - 1) * mp.log(k) - (dim / 2) * mp.log(2 * mp.pi) - log_I)

# ---- fast interpolation tables ------------------------------------------------

_GRID = None
_R_TAB = None
_LOGC_TAB = None

def _build(kmin=1.0, kmax=1500.0, n=4000):
    global _GRID, _R_TAB, _LOGC_TAB
    grid = np.logspace(math.log10(kmin), math.log10(kmax), n)
    R = np.empty(n); logC = np.empty(n)
    for i, k in enumerate(grid):
        kk = mp.mpf(float(k))
        Ilow = mp.besseli(_NU_LOW, kk)
        Ihigh = mp.besseli(_NU_HIGH, kk)
        R[i] = float(Ihigh / Ilow)
        logC[i] = float((_NU_LOW) * mp.log(kk) - (DIM / 2) * mp.log(2 * mp.pi) - mp.log(Ilow))
    _GRID, _R_TAB, _LOGC_TAB = grid, R, logC

def _ensure():
    if _GRID is None:
        _build()

def R(kappa):
    """Vectorized R(kappa) via interpolation on a log grid."""
    _ensure()
    k = np.asarray(kappa, dtype=np.float64)
    lk = np.log(np.clip(k, _GRID[0], _GRID[-1]))
    return np.interp(lk, np.log(_GRID), _R_TAB)

def logCd(kappa):
    """Vectorized log C_d(kappa) via interpolation on a log grid."""
    _ensure()
    k = np.asarray(kappa, dtype=np.float64)
    lk = np.log(np.clip(k, _GRID[0], _GRID[-1]))
    return np.interp(lk, np.log(_GRID), _LOGC_TAB)


if __name__ == "__main__":
    # cross-check interpolation vs exact at several points
    print("kappa     R_interp    R_exact     abs_err")
    for k in [50, 100, 168.46, 170, 300, 336, 700, 1000]:
        ri = float(R(k)); re = R_exact(k)
        print(f"{k:8.2f}  {ri:.7f}  {re:.7f}  {abs(ri-re):.2e}")
    print()
    print("anchors: R(170)=%.4f (expect 0.302), R(336)=%.4f (expect 0.4955)"
          % (float(R(170)), float(R(336))))
    # logCd check
    print("logCd interp vs exact at 170:", float(logCd(170)), logCd_exact(170))
    print("logCd interp vs exact at 336:", float(logCd(336)), logCd_exact(336))
