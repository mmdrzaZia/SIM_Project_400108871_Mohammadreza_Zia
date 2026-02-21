#Mohammadreza Zia
#400108871
from __future__ import annotations
import math
from typing import Protocol, Sequence, Iterable, Tuple, List
import numpy as np
import pandas as pd
import scipy.stats as st
import matplotlib.pyplot as plt

class _SimLike(Protocol):
    responses: Sequence[float]
    waits: Sequence[float]

def descriptive_stats(x: np.ndarray) -> dict:
    x = np.asarray(x, dtype=float)
    return {
        "n": int(len(x)),
        "mean": float(np.mean(x)) if len(x) else float("nan"),
        "std": float(np.std(x, ddof=1)) if len(x) > 1 else float("nan"),
        "min": float(np.min(x)) if len(x) else float("nan"),
        "p25": float(np.percentile(x, 25)) if len(x) else float("nan"),
        "median": float(np.percentile(x, 50)) if len(x) else float("nan"),
        "p75": float(np.percentile(x, 75)) if len(x) else float("nan"),
        "max": float(np.max(x)) if len(x) else float("nan"),
    }

def ecdf(x: np.ndarray):
    x = np.sort(np.asarray(x, dtype=float))
    y = np.arange(1, len(x)+1)/len(x) if len(x) else np.array([])
    return x, y

def fit_candidates(x: np.ndarray) -> pd.DataFrame:
    x = np.asarray(x, dtype=float)
    candidates = ["expon", "weibull_min", "gamma", "lognorm"]
    rows=[]
    for name in candidates:
        dist = getattr(st, name)
        try:
            params = dist.fit(x)
            ll = np.sum(dist.logpdf(x, *params))
            k = len(params)
            aic = 2*k - 2*ll
            d, p = st.kstest(x, name, args=params)
            rows.append({"dist_name": name, "params": str(tuple(params)), "aic": float(aic), "ks_D": float(d), "ks_p": float(p)})
        except Exception as e:
            continue
    df = pd.DataFrame(rows).sort_values(["aic","ks_D"]).reset_index(drop=True)
    return df

def qq_plot(x: np.ndarray, dist_name: str, params: tuple, outpath: str):
    x = np.asarray(x, dtype=float)
    dist = getattr(st, dist_name)
    probs = (np.arange(1, len(x)+1) - 0.5)/len(x)
    theo = dist.ppf(probs, *params)
    samp = np.sort(x)
    plt.figure()
    plt.scatter(theo, samp, s=10)
    mn = min(np.min(theo), np.min(samp))
    mx = max(np.max(theo), np.max(samp))
    plt.plot([mn,mx],[mn,mx])
    plt.title(f"Q-Q plot: {dist_name}")
    plt.xlabel("Theoretical quantiles")
    plt.ylabel("Sample quantiles")
    plt.tight_layout()
    plt.savefig(outpath)
    plt.close()

def warmup_moving_average(y: np.ndarray, window: int=50, eps: float=0.01, min_index: int=100) -> int:
    y = np.asarray(y, dtype=float)
    n=len(y)
    if n < max(min_index+window+1, window+2):
        return 0
    ma = np.convolve(y, np.ones(window)/window, mode="valid")
    start = min_index
    for k in range(start, len(ma)-1):
        if abs(ma[k+1]-ma[k]) <= eps*max(1e-12, abs(ma[k])):
            return k
    return 0

def acf_values(x: np.ndarray, max_lag: int=60) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    x = x - np.mean(x)
    n=len(x)
    if n==0:
        return np.array([])
    acf=[]
    denom = np.dot(x,x)
    for lag in range(max_lag+1):
        if lag==0:
            acf.append(1.0)
        else:
            acf.append(float(np.dot(x[:-lag], x[lag:]) / denom))
    return np.array(acf)

def plot_acf(x: Sequence[float], max_lag: int, title: str, outpath: str):
    acf = acf_values(np.asarray(x,dtype=float), max_lag=max_lag)
    plt.figure()
    plt.stem(range(len(acf)), acf)
    plt.title(title)
    plt.xlabel("lag")
    plt.ylabel("ACF")
    plt.tight_layout()
    plt.savefig(outpath)
    plt.close()

def batch_means_ci(y: np.ndarray, batch_size: int=200) -> dict:
    y = np.asarray(y, dtype=float)
    n=len(y)
    b=int(batch_size)
    if n < 2*b:
        return {"mean": float(np.mean(y)) if n else float("nan"),
                "ci_low": float("nan"), "ci_high": float("nan"),
                "half_width": float("nan"), "m_batches": 0, "batch_size": b}
    m = n // b
    y = y[:m*b]
    batches = y.reshape(m,b).mean(axis=1)
    mean = float(batches.mean())
    s = float(batches.std(ddof=1))
    t = st.t.ppf(0.975, df=m-1)
    half = t*s/math.sqrt(m)
    return {"mean": mean, "ci_low": mean-half, "ci_high": mean+half,
            "half_width": half, "m_batches": int(m), "batch_size": int(b)}

def ci95_over_replications(vals: np.ndarray):
    vals = np.asarray(vals, dtype=float)
    n=len(vals)
    if n<2:
        m=float(np.mean(vals)) if n else float("nan")
        return m, float("nan"), float("nan"), float("nan"), n
    m=float(np.mean(vals))
    s=float(np.std(vals, ddof=1))
    t=st.t.ppf(0.975, df=n-1)
    half=t*s/math.sqrt(n)
    return m, half, m-half, m+half, n

def ci95(vals: np.ndarray):
    m, half, lo, hi, n = ci95_over_replications(vals)
    return {"n": int(n), "mean": float(m), "half_width": float(half), "ci_low": float(lo), "ci_high": float(hi)}

def paired_t_test(df_res: pd.DataFrame, polA: str, polB: str, metric: str="mean_response") -> dict:
    a = df_res[df_res["policy"]==polA].sort_values("rep")[metric].to_numpy()
    b = df_res[df_res["policy"]==polB].sort_values("rep")[metric].to_numpy()
    n=min(len(a),len(b))
    d = a[:n]-b[:n]
    d = d[np.isfinite(d)]
    if len(d)<2:
        return {"polA":polA,"polB":polB,"metric":metric,"n":int(len(d)),"t":float("nan"),"p":float("nan"),"mean_diff":float(np.mean(d)) if len(d) else float("nan")}
    t,p = st.ttest_1samp(d, 0.0)
    return {"polA":polA,"polB":polB,"metric":metric,"n":int(len(d)),"t":float(t),"p":float(p),"mean_diff":float(np.mean(d))}

def show_paired_diffs(df_res: pd.DataFrame, polA: str, polB: str, metric: str="mean_response") -> pd.DataFrame:
    a = df_res[df_res["policy"]==polA].sort_values("rep")[["rep",metric]].rename(columns={metric:"A"})
    b = df_res[df_res["policy"]==polB].sort_values("rep")[["rep",metric]].rename(columns={metric:"B"})
    m = a.merge(b, on="rep", how="inner")
    m["diff"]=m["A"]-m["B"]
    return m

def evaluate_batch_sizes(x: np.ndarray, batch_sizes: Iterable[int], max_lag: int=20) -> pd.DataFrame:
    x = np.asarray(x, dtype=float)
    rows=[]
    for bs in batch_sizes:
        try:
            r=batch_means_ci(x, batch_size=int(bs))
            acf_b = acf_values(x, max_lag=max_lag)
            rows.append({"batch_size": int(bs), "m_batches": int(r["m_batches"]), "half_width": float(r["half_width"]),
                         "acf_lag1": float(acf_b[1]) if len(acf_b)>1 else float("nan"),
                         "acf_lag2": float(acf_b[2]) if len(acf_b)>2 else float("nan")})
        except Exception as e:
            rows.append({"batch_size": int(bs), "m_batches": 0, "half_width": float("nan"), "error": str(e)})
    return pd.DataFrame(rows)

def summarize_after_warmup(sim: _SimLike, k0: int) -> dict:
    r=np.asarray(sim.responses, dtype=float)
    w=np.asarray(sim.waits, dtype=float)
    r2=r[k0:] if 0<=k0<len(r) else r
    w2=w[k0:] if 0<=k0<len(w) else w
    return {"k0_removed": int(k0), "n_used": int(len(r2)),
            "mean_wait": float(np.mean(w2)) if len(w2) else float("nan"),
            "mean_response": float(np.mean(r2)) if len(r2) else float("nan")}
