#Mohammadreza Zia
#400108871
from __future__ import annotations
import numpy as np
from scipy import stats

def inv_exponential(u: float, scale: float = 1.0) -> float:
    u = float(u)
    return -scale * np.log(1.0 - u)

def inv_weibull(u: float, k: float, lam: float) -> float:
    u = float(u)
    return lam * (-np.log(1.0 - u))**(1.0/k)

def inv_triangular(u: float, a: float, c: float, b: float) -> float:
    u = float(u)
    Fc = (c - a) / (b - a)
    if u < Fc:
        return a + np.sqrt(u*(b-a)*(c-a))
    return b - np.sqrt((1-u)*(b-a)*(b-c))

def box_muller_normals(u1: float, u2: float):
    r = np.sqrt(-2*np.log(max(1e-12, 1-u1)))
    theta = 2*np.pi*u2
    return r*np.cos(theta), r*np.sin(theta)

def poisson_knuth(lam: float, rng_u) -> int:
    L = np.exp(-lam)
    k = 0
    p = 1.0
    while p > L:
        k += 1
        p *= rng_u()
    return k - 1

def accept_reject_beta21(rng_u) -> float:
    # Beta(2,1) ~ density 2x on [0,1]
    while True:
        x = rng_u()
        y = rng_u()
        if y <= 2*x:
            return x

def sample_with_lcg_ppf(dist_name: str, params: tuple, rng_u, n: int):
    d = getattr(stats, dist_name)
    u = np.array([rng_u() for _ in range(int(n))], dtype=float)
    return d.ppf(u, *params)

def generate_interarrivals(rng_u, dist_name: str, params: tuple, n: int):
    return sample_with_lcg_ppf(dist_name, params, rng_u, n)

def plot_hist_vs_pdf(*args, **kwargs):
    # plotting happens in main/statistics
    pass
