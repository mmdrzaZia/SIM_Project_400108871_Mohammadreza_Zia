#Mohammadreza Zia
#400108871
from __future__ import annotations
from dataclasses import dataclass

import math
import numpy as np
from scipy import stats

@dataclass
class LCG:
    """
    32-bit LCG (Numerical Recipes-like).
    Produces U(0,1) with period up to 2^32.
    """
    seed: int
    a: int = 1664525
    c: int = 1013904223
    m: int = 2**32

    def __post_init__(self):
        self.state = int(self.seed) & 0xFFFFFFFF

    def rand_uint32(self) -> int:
        self.state = (self.a * self.state + self.c) % self.m
        return self.state

    def rand(self) -> float:
        return (self.rand_uint32() + 0.5) / self.m

    def sample(self, n: int) -> np.ndarray:
        return np.array([self.rand() for _ in range(int(n))], dtype=float)

class ComplementStream:
    """Antithetic stream wrapper: returns 1-U for underlying RNG."""
    def __init__(self, base: LCG):
        self.base = base
    def rand(self) -> float:
        return 1.0 - self.base.rand()

def ks_uniform_test(u: np.ndarray):
    return stats.kstest(u, 'uniform')

def chi_square_uniform_test(u: np.ndarray, k: int = 10):
    u = np.asarray(u, dtype=float)
    bins = np.linspace(0, 1, k+1)
    counts, _ = np.histogram(u, bins=bins)
    exp = np.ones(k) * len(u) / k
    return stats.chisquare(counts, exp)

def lag1_autocorr(u: np.ndarray) -> float:
    u = np.asarray(u, dtype=float)
    if len(u) < 2:
        return float('nan')
    return float(np.corrcoef(u[:-1], u[1:])[0,1])

def runs_test_above_median(u: np.ndarray):
    u = np.asarray(u, dtype=float)
    if len(u) < 2:
        return {"z": float('nan'), "p": float('nan')}
    med = np.median(u)
    signs = (u >= med).astype(int)
    runs = 1 + np.sum(signs[1:] != signs[:-1])
    n1 = int(np.sum(signs))
    n0 = len(u) - n1
    if n0 == 0 or n1 == 0:
        return {"z": float('nan'), "p": float('nan')}
    mu = 1 + 2*n0*n1/(n0+n1)
    var = (2*n0*n1*(2*n0*n1 - n0 - n1))/(((n0+n1)**2)*(n0+n1-1))
    z = (runs - mu)/math.sqrt(var)
    p = 2*(1 - stats.norm.cdf(abs(z)))
    return {"runs": int(runs), "z": float(z), "p": float(p)}
