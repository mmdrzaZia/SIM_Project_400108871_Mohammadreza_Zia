#Mohammadreza Zia
#400108871
from __future__ import annotations

import json
import ast
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.stats as st
import matplotlib.pyplot as plt

from .rng_8871 import LCG
from .distributions_8871 import inv_exponential

from .simulator_8871 import Simulator, CentralQueue, PerServerQueue, rr_assigner
from .statistics_8871 import (
    descriptive_stats, ecdf, fit_candidates, qq_plot,
    warmup_moving_average, plot_acf, batch_means_ci
)

ROOT = Path(__file__).resolve().parents[1]


def load_config() -> dict:
    return json.loads((ROOT / "config.json").read_text(encoding="utf-8"))


def ensure_dirs():
    (ROOT / "results" / "figures").mkdir(parents=True, exist_ok=True)


def _parse_params(p):
    if isinstance(p, (list, tuple, np.ndarray)):
        return tuple(p)
    if isinstance(p, str):
        v = ast.literal_eval(p)
        if isinstance(v, (list, tuple)):
            return tuple(v)
    raise ValueError(f"Bad params: {p!r}")


def plot_hist_ecdf(x: np.ndarray, bins: int, out_dir: Path):
    plt.figure()
    plt.hist(x, bins=bins)
    plt.title("Histogram of Interarrival_Time")
    plt.xlabel("Interarrival_Time")
    plt.ylabel("Count")
    plt.tight_layout()
    plt.savefig(out_dir / "hist_interarrival.png")
    plt.close()

    xs, ys = ecdf(x)
    plt.figure()
    plt.step(xs, ys, where="post")
    plt.title("ECDF of Interarrival_Time")
    plt.xlabel("Interarrival_Time")
    plt.ylabel("F(x)")
    plt.tight_layout()
    plt.savefig(out_dir / "ecdf_interarrival.png")
    plt.close()


def run_one(policy_name: str, cfg: dict, dist_name: str, dist_params: tuple, seed_arr: int, seed_srv: int) -> Simulator:
    n_servers = int(cfg["n_servers"])
    t_end = float(cfg["t_end"])
    service_scale = float(cfg["service_scale"])
    trace_limit = int(cfg.get("trace_limit", 350))
    student_id = cfg.get("student_id", "STUDENT_ID_HERE")

    lcg_arr = LCG(seed_arr)
    lcg_srv = LCG(seed_srv)

    def interarrival_gen():
        return getattr(st, dist_name).ppf(lcg_arr.rand(), *dist_params)

    def service_gen():
        return float(inv_exponential(lcg_srv.rand(), scale=service_scale))

    if policy_name == "central":
        policy = CentralQueue()
    elif policy_name == "per_server_rr":
        policy = PerServerQueue(n_servers, assigner=rr_assigner(n_servers))
    else:
        raise ValueError(f"Unknown policy {policy_name}")

    sim = Simulator(
        n_servers=n_servers,
        policy=policy,
        interarrival_gen=interarrival_gen,
        service_gen=service_gen,
        t_end=t_end,
        trace_limit=trace_limit,
        student_id=student_id,
    )
    sim.run()
    return sim


def main():
    ensure_dirs()
    cfg = load_config()
    out_dir = ROOT / "results" / "figures"

    # ----------------- dataset -----------------
    df = pd.read_csv(ROOT / cfg["dataset_path"])
    col = "Interarrival_Time"
    if col not in df.columns:
        raise ValueError(f"Column {col} not found. Columns={df.columns.tolist()}")
    x = df[col].to_numpy(dtype=float)

    pd.DataFrame([descriptive_stats(x)]).to_csv(ROOT / "results" / "dataset_stats.csv", index=False)
    plot_hist_ecdf(x, bins=int(cfg.get("figures", {}).get("bins_hist", 25)), out_dir=out_dir)

    # ----------------- fit -----------------
    fit_table = fit_candidates(x)
    fit_table.to_csv(ROOT / "results" / "fit_table.csv", index=False)

    best_row = fit_table.iloc[0]
    best = {
        "dist_name": str(best_row["dist_name"]),
        "params": _parse_params(best_row["params"])
    }
    qq_plot(x, best["dist_name"], best["params"], outpath=str(out_dir / "qq_plot_best.png"))

    # ----------------- main replications -----------------
    policy_names = list(cfg.get("policies", ["central", "per_server_rr"]))
    R = int(cfg.get("replications", 10))
    base_seed = int(cfg.get("base_seed", 10000))
    wcfg = cfg.get("warmup", {})
    batch_size = int(cfg.get("batch_means", {}).get("batch_size", 200))

    rows = []
    trace_written = False
    first_sim = None

    for r in range(R):
        seed_arr = base_seed + 1000 * r + 1
        seed_srv = base_seed + 1000 * r + 2

        for pol in policy_names:
            sim = run_one(pol, cfg, best["dist_name"], best["params"], seed_arr, seed_srv)
            if first_sim is None:
                first_sim = sim

            resp = np.asarray(sim.responses, dtype=float)
            wait = np.asarray(sim.waits, dtype=float)

            k0 = 0
            if isinstance(wcfg, dict) and wcfg.get("enabled", True) and len(resp) > 300:
                k0 = warmup_moving_average(
                    resp,
                    window=int(wcfg.get("window", 50)),
                    eps=float(wcfg.get("eps", 0.01)),
                    min_index=int(wcfg.get("min_index", 100)),
                )
                resp2 = resp[k0:]
                wait2 = wait[k0:]
            else:
                resp2 = resp
                wait2 = wait

            bm = batch_means_ci(resp2, batch_size=batch_size) if len(resp2) else {
                "mean": float("nan"),
                "ci_low": float("nan"),
                "ci_high": float("nan"),
                "half_width": float("nan"),
                "m_batches": 0,
                "batch_size": batch_size,
            }

            rows.append({
                "rep": r, "policy": pol, "seed_arr": seed_arr, "seed_srv": seed_srv,
                "k0_removed": int(k0),
                "completed": int(sim.completed),
                "mean_wait": float(np.mean(wait2)) if len(wait2) else float("nan"),
                "mean_response": float(np.mean(resp2)) if len(resp2) else float("nan"),
                "p95_response": float(np.percentile(resp2, 95)) if len(resp2) else float("nan"),
                "p99_response": float(np.percentile(resp2, 99)) if len(resp2) else float("nan"),
                "util_avg": float(sim.summary()["util_avg"]),
                "bm_half_width": float(bm["half_width"]),
                "bm_batches": int(bm["m_batches"]),
                "bm_batch_size": int(bm["batch_size"]),
            })

            # write trace only once (first policy / first rep)
            if (not trace_written) and int(cfg.get("trace_limit", 350)) > 0:
                pd.DataFrame(sim.trace_rows).to_csv(ROOT / "results" / "trace.csv", index=False)
                trace_written = True

                # queue trajectory
                plt.figure()
                plt.step(sim.qlen_times, sim.qlen_values, where="post")
                plt.title("Queue length trajectory over time")
                plt.xlabel("time")
                plt.ylabel("queue length")
                plt.tight_layout()
                plt.savefig(out_dir / "queue_trajectory.png")
                plt.close()

                # ACF
                if len(sim.responses) > 50:
                    plot_acf(sim.responses, max_lag=60, title="ACF of Response Time",
                             outpath=str(out_dir / "acf_response.png"))

    df_res = pd.DataFrame(rows)
    df_res.to_csv(ROOT / "results" / "statistics.csv", index=False)

    logs: list[str] = []

    # 1) CRN/antithetic + paired test + CI + batch eval
    try:
        from .simulator_8871 import run_experiment_crn, compare_antithetic_pair_runs

        df_crn = run_experiment_crn(
            policies=policy_names, R=R, n_servers=int(cfg["n_servers"]), t_end=float(cfg["t_end"]),
            dist_name=best["dist_name"], dist_params=best["params"],
            batch_size=batch_size, warmup_cfg=wcfg, base_seed=base_seed,
            service_scale=float(cfg.get("service_scale", 1.0))
        )
        df_crn.to_csv(ROOT / "results" / "experiment_crn.csv", index=False)

        df_anti = compare_antithetic_pair_runs(
            policy=policy_names[0], R=R, n_servers=int(cfg["n_servers"]), t_end=float(cfg["t_end"]),
            base_seed=base_seed + 50000,
            dist_name=best["dist_name"], dist_params=best["params"],
            service_scale=float(cfg.get("service_scale", 1.0))
        )
        df_anti.to_csv(ROOT / "results" / "antithetic_summary.csv", index=False)

    except Exception as e:
        logs.append(f"CRN/antithetic skipped: {e}")

    try:
        from .statistics_8871 import paired_t_test, show_paired_diffs, ci95_over_replications, evaluate_batch_sizes

        if len(policy_names) >= 2:
            polA, polB = policy_names[0], policy_names[1]
            pd.DataFrame([paired_t_test(df_res, polA, polB, metric="mean_response")]).to_csv(
                ROOT / "results" / "paired_ttest_mean_response.csv", index=False
            )
            show_paired_diffs(df_res, polA, polB, metric="mean_response").to_csv(
                ROOT / "results" / "paired_differences_mean_response.csv", index=False
            )

        ci_rows = []
        for pol in policy_names:
            vals = df_res[df_res["policy"] == pol]["mean_response"].to_numpy(dtype=float)
            mean, half, lo, hi, n = ci95_over_replications(vals)
            ci_rows.append({
                "policy": pol, "metric": "mean_response", "n": int(n),
                "mean": float(mean), "half_width": float(half), "ci_low": float(lo), "ci_high": float(hi)
            })
        pd.DataFrame(ci_rows).to_csv(ROOT / "results" / "policy_ci_mean_response.csv", index=False)

        if first_sim is not None and len(first_sim.responses) >= 400:
            cand = sorted(set([max(50, batch_size // 2), batch_size, batch_size * 2]))
            evaluate_batch_sizes(np.asarray(first_sim.responses, dtype=float), cand, max_lag=20).to_csv(
                ROOT / "results" / "batch_size_eval.csv", index=False
            )

    except Exception as e:
        logs.append(f"Stats extras skipped: {e}")

    # 2) Run-length/MM1/sensitivity/cost
    try:
        from .simulator_8871 import run_and_ci, simulate_mm1, mm1_theory, sensitivity_servers, sensitivity_rho, cost_rate

        def pass_condition_local(row, target_hw, min_batches):
            return (float(row.get("half_width", 1e9)) <= float(target_hw)) and (int(row.get("m_batches", 0)) >= int(min_batches))

        target_hw = 0.02
        min_batches = 10
        t_list = [500, 1000, 2000, 4000, 8000]
        rows_rl = []
        for t in t_list:
            rows_rl.append(run_and_ci(
                t_end=t,
                n_servers=int(cfg["n_servers"]),
                dist_name=best["dist_name"],
                dist_params=best["params"],
                batch_size=50,
                warmup_cfg=wcfg,
                seed_base=111,
                service_scale=float(cfg.get("service_scale", 1.0))
            ))

        max_t = 200000
        grow = 2
        t_end = max(t_list)
        while t_end < max_t and not any(pass_condition_local(r, target_hw, min_batches) for r in rows_rl):
            t_end *= grow
            rows_rl.append(run_and_ci(
                t_end=t_end,
                n_servers=int(cfg["n_servers"]),
                dist_name=best["dist_name"],
                dist_params=best["params"],
                batch_size=50,
                warmup_cfg=wcfg,
                seed_base=111,
                service_scale=float(cfg.get("service_scale", 1.0))
            ))

        df_rl = pd.DataFrame(rows_rl).sort_values("t_end").reset_index(drop=True)
        df_rl.to_csv(ROOT / "results" / "run_length_suggestion.csv", index=False)

        ok = df_rl[(df_rl["half_width"] <= target_hw) & (df_rl["m_batches"] >= min_batches)]
        suggested = float(ok.iloc[0]["t_end"]) if len(ok) else float("nan")
        pd.DataFrame([{
            "target_hw": target_hw,
            "min_batches": min_batches,
            "suggested_t_end": suggested
        }]).to_csv(ROOT / "results" / "run_length_choice.csv", index=False)

        mm1_res = simulate_mm1(lambda_rate=0.8, mu_rate=1.0, t_end=50000, batch_size=200, warmup_cfg=wcfg, seed_base=2000)
        th = mm1_theory(mm1_res["lambda"], mm1_res["mu"])
        compare = pd.DataFrame([{
            "metric": "W (mean response)", "theory": th["W"], "simulation": mm1_res["sim_mean_W"],
            "rel_error": abs(mm1_res["sim_mean_W"] - th["W"]) / (th["W"] + 1e-12)
        }, {
            "metric": "Wq (mean wait)", "theory": th["Wq"], "simulation": mm1_res["sim_mean_Wq"],
            "rel_error": abs(mm1_res["sim_mean_Wq"] - th["Wq"]) / (th["Wq"] + 1e-12)
        }, {
            "metric": "rho (utilization)", "theory": th["rho"], "simulation": mm1_res["utilization_est"],
            "rel_error": abs(mm1_res["utilization_est"] - th["rho"]) / (th["rho"] + 1e-12)
        }])
        compare.to_csv(ROOT / "results" / "mm1_compare.csv", index=False)
        pd.DataFrame([mm1_res]).to_csv(ROOT / "results" / "mm1_run.csv", index=False)

        cases = [("rho near 0", 0.05, 1.0), ("rho near 0.95", 0.95, 1.0)]
        rows_cases = []
        for name, lam, mu in cases:
            r = simulate_mm1(lambda_rate=lam, mu_rate=mu, t_end=50000, batch_size=200, warmup_cfg=wcfg,
                             seed_base=3000 + int(lam * 1000))
            rows_cases.append({
                "case": name, "rho": r["rho"], "mean_W": r["sim_mean_W"], "mean_Wq": r["sim_mean_Wq"],
                "p95_W": r["sim_p95_W"], "half_width": r["CI95_half_width"]
            })
        pd.DataFrame(rows_cases).to_csv(ROOT / "results" / "mm1_cases.csv", index=False)

        deg = simulate_mm1(lambda_rate=0.8, mu_rate=50.0, t_end=20000, batch_size=200, warmup_cfg=wcfg, seed_base=4000)
        pd.DataFrame([deg])[["lambda", "mu", "rho", "sim_mean_W", "sim_mean_Wq", "utilization_est", "CI95_half_width"]].to_csv(
            ROOT / "results" / "mm1_degenerate.csv", index=False
        )

        df_s = sensitivity_servers(
            policies=policy_names, servers_list=[1, 2, 3, 4], R=R, t_end=float(cfg["t_end"]),
            dist_name=best["dist_name"], dist_params=best["params"],
            base_seed=base_seed, warmup_cfg=wcfg, batch_size=batch_size,
            service_scale=float(cfg.get("service_scale", 1.0))
        )
        df_s.to_csv(ROOT / "results" / "sensitivity_servers.csv", index=False)

        df_rho = sensitivity_rho(
            policies=policy_names, service_scales=[0.5, 1.0, 1.5, 2.0], R=R,
            n_servers=int(cfg["n_servers"]), t_end=float(cfg["t_end"]),
            dist_name=best["dist_name"], dist_params=best["params"],
            base_seed=base_seed, warmup_cfg=wcfg, batch_size=batch_size
        )
        df_rho.to_csv(ROOT / "results" / "sensitivity_rho.csv", index=False)

        # cost summary
        try:
            df_crn_local = pd.read_csv(ROOT / "results" / "experiment_crn.csv")
            Cs, Cw = 1.0, 5.0
            df_cost = df_crn_local.copy()
            df_cost["cost_rate"] = df_cost.apply(lambda r: cost_rate(r["mean_wait"], int(r["n_servers"]), Cs=Cs, Cw=Cw), axis=1)
            df_cost.groupby("policy")["cost_rate"].mean().reset_index().to_csv(ROOT / "results" / "cost_summary.csv", index=False)
        except Exception as e_cost:
            logs.append(f"Cost skipped: {e_cost}")

    except Exception as e:
        logs.append(f"RunLength/MM1/Sensitivity skipped: {e}")

    # 3) time-binned
    try:
        from .simulator_8871 import time_binned_state_metrics

        trace_path = ROOT / "results" / "trace.csv"
        if trace_path.exists():
            trace_df = pd.read_csv(trace_path).sort_values("time").reset_index(drop=True)
            if len(trace_df):
                T = float(trace_df["time"].max())
                bin_width = max(1.0, T / 50.0)

                b_all = time_binned_state_metrics(
                    trace_df,
                    bin_width=bin_width,
                    n_servers=int(cfg["n_servers"]),
                    event_filter=None,
                )
                b_dep = time_binned_state_metrics(
                    trace_df,
                    bin_width=bin_width,
                    n_servers=int(cfg["n_servers"]),
                    event_filter=["DEPARTURE"],
                )

                b_all.to_csv(ROOT / "results" / "time_binned_all.csv", index=False)
                b_dep.to_csv(ROOT / "results" / "time_binned_departure.csv", index=False)

                plt.figure()
                plt.plot(b_all["bin"], b_all["mean_queue"])
                plt.xlabel("time bin")
                plt.ylabel("mean queue length")
                plt.title("Time-dependent mean queue length (all events)")
                plt.tight_layout()
                plt.savefig(out_dir / "time_binned_mean_queue.png")
                plt.close()

                plt.figure()
                plt.plot(b_all["bin"], b_all["util_est"])
                plt.xlabel("time bin")
                plt.ylabel("estimated utilization")
                plt.title("Time-dependent utilization (all events)")
                plt.ylim(0, 1.05)
                plt.tight_layout()
                plt.savefig(out_dir / "time_binned_util.png")
                plt.close()

    except Exception as e:
        logs.append(f"Time-binned skipped: {e}")

    try:
        # 1) time-binned meta + head(15)
        trace_path = ROOT / "results" / "trace.csv"
        if trace_path.exists():
            trace_df = pd.read_csv(trace_path).sort_values("time").reset_index(drop=True)
            if len(trace_df):
                T = float(trace_df["time"].max())
                bin_width = max(1.0, T / 50.0)

                (ROOT / "results" / "time_binned_meta.txt").write_text(
                    f"T_max={T}\nbin_width={bin_width}\n",
                    encoding="utf-8",
                )

                if (ROOT / "results" / "time_binned_all.csv").exists():
                    pd.read_csv(ROOT / "results" / "time_binned_all.csv").head(15).to_csv(
                        ROOT / "results" / "time_binned_all_head15.csv", index=False
                    )

                if (ROOT / "results" / "time_binned_departure.csv").exists():
                    pd.read_csv(ROOT / "results" / "time_binned_departure.csv").head(15).to_csv(
                        ROOT / "results" / "time_binned_departure_head15.csv", index=False
                    )

        # 2) RNG tests
        from .rng_8871 import ks_uniform_test, chi_square_uniform_test, lag1_autocorr, runs_test_above_median

        n_u = 10000
        seed_rng = 12345
        lcg = LCG(seed_rng)
        u = np.array([lcg.rand() for _ in range(n_u)], dtype=float)

        lcg2 = LCG(seed_rng)
        u2 = np.array([lcg2.rand() for _ in range(5)], dtype=float)
        u1 = u[:5].copy()

        D, p = ks_uniform_test(u)
        chi2, pchi = chi_square_uniform_test(u, k=20)
        r1 = lag1_autocorr(u)
        z, pr = runs_test_above_median(u)

        u_np = np.random.default_rng(seed_rng).random(n_u)
        Dn, pn = ks_uniform_test(u_np)
        r1n = lag1_autocorr(u_np)

        pd.DataFrame([{
            "n": n_u,
            "seed": seed_rng,
            "repro_first5_match": bool(np.allclose(u1, u2)),
            "lcg_first5": u1.tolist(),
            "ks_D": float(D), "ks_p": float(p),
            "chi2_stat": float(chi2), "chi2_p": float(pchi),
            "lag1_autocorr": float(r1),
            "runs_z": float(z), "runs_p": float(pr),
            "numpy_ks_D": float(Dn), "numpy_ks_p": float(pn),
            "numpy_lag1_autocorr": float(r1n),
        }]).to_csv(ROOT / "results" / "rng_tests.csv", index=False)

        # 3) synthetic summary
        try:
            from .distributions_8871 import generate_interarrivals, sample_with_lcg_ppf

            syn1 = np.asarray(generate_interarrivals(best["dist_name"], best["params"], n=10000, seed=123), dtype=float)
            lcg_syn = LCG(777)
            syn2 = np.asarray(sample_with_lcg_ppf(best["dist_name"], best["params"], 10000, lcg_syn), dtype=float)

            pd.DataFrame([{
                "orig_n": int(len(x)),
                "orig_mean": float(np.mean(x)),
                "syn_ppf_n": int(len(syn1)),
                "syn_ppf_min": float(np.min(syn1)),
                "syn_ppf_max": float(np.max(syn1)),
                "syn_ppf_mean": float(np.mean(syn1)),
                "syn_lcg_n": int(len(syn2)),
                "syn_lcg_mean": float(np.mean(syn2)),
            }]).to_csv(ROOT / "results" / "synthetic_summary.csv", index=False)

        except Exception as e_syn:
            (ROOT / "results" / "synthetic_summary_error.txt").write_text(str(e_syn), encoding="utf-8")

    except Exception as e_nb:
        (ROOT / "results" / "notebook_style_exports_error.txt").write_text(str(e_nb), encoding="utf-8")

    try:
        figdir = ROOT / "results" / "figures"

        # Sensitivity: servers vs mean_response
        p = ROOT / "results" / "sensitivity_servers.csv"
        if p.exists():
            d = pd.read_csv(p)
            if {"scenario", "mean_response"}.issubset(d.columns):
                d["c"] = d["scenario"].astype(str).str.extract(r"c\s*=\s*(\d+)").astype(float)
                g = d.groupby("c")["mean_response"].mean().reset_index().sort_values("c")
                plt.figure()
                plt.plot(g["c"], g["mean_response"], marker="o")
                plt.xlabel("number of servers (c)")
                plt.ylabel("mean response time")
                plt.title("Sensitivity: mean response vs number of servers")
                plt.tight_layout()
                plt.savefig(figdir / "sensitivity_servers_mean_response.png")
                plt.close()

        # Sensitivity: service_scale vs mean_response
        p = ROOT / "results" / "sensitivity_rho.csv"
        if p.exists():
            d = pd.read_csv(p)
            if {"scenario", "mean_response"}.issubset(d.columns):
                d["service_scale"] = d["scenario"].astype(str).str.extract(r"service_scale\s*=\s*([0-9.]+)").astype(float)
                g = d.groupby("service_scale")["mean_response"].mean().reset_index().sort_values("service_scale")
                plt.figure()
                plt.plot(g["service_scale"], g["mean_response"], marker="o")
                plt.xlabel("service_scale")
                plt.ylabel("mean response time")
                plt.title("Sensitivity: mean response vs service_scale")
                plt.tight_layout()
                plt.savefig(figdir / "sensitivity_service_scale_mean_response.png")
                plt.close()

        # Run-length: half_width vs t_end
        p = ROOT / "results" / "run_length_suggestion.csv"
        if p.exists():
            d = pd.read_csv(p)
            if {"t_end", "half_width"}.issubset(d.columns):
                d = d.sort_values("t_end")
                plt.figure()
                plt.plot(d["t_end"], d["half_width"], marker="o")
                plt.xlabel("t_end")
                plt.ylabel("CI half-width")
                plt.title("Run-length: CI half-width vs t_end")
                plt.tight_layout()
                plt.savefig(figdir / "run_length_halfwidth_vs_tend.png")
                plt.close()

        # Cost tradeoff bar chart
        p = ROOT / "results" / "cost_summary.csv"
        if p.exists():
            d = pd.read_csv(p)
            if {"policy", "cost_rate"}.issubset(d.columns):
                plt.figure()
                plt.bar(d["policy"].astype(str), d["cost_rate"].astype(float))
                plt.xlabel("policy")
                plt.ylabel("mean cost rate")
                plt.title("Server cost vs Customer waiting cost")
                plt.tight_layout()
                plt.savefig(figdir / "cost_tradeoff.png")
                plt.close()

        # M/M/1 theory vs simulation plot
        p = ROOT / "results" / "mm1_compare.csv"
        if p.exists():
            d = pd.read_csv(p)
            if {"metric", "theory", "simulation"}.issubset(d.columns):
                xi = np.arange(len(d))
                plt.figure()
                plt.plot(xi, d["theory"].astype(float), marker="o", label="theory")
                plt.plot(xi, d["simulation"].astype(float), marker="o", label="simulation")
                plt.xticks(xi, d["metric"].astype(str), rotation=20, ha="right")
                plt.ylabel("value")
                plt.title("M/M/1: theory vs simulation")
                plt.legend()
                plt.tight_layout()
                plt.savefig(figdir / "mm1_theory_vs_sim.png")
                plt.close()

        # Paired differences histogram
        p = ROOT / "results" / "paired_differences_mean_response.csv"
        if p.exists():
            d = pd.read_csv(p)
            cand_cols = [c for c in d.columns if "diff" in c.lower()]
            if cand_cols:
                col = cand_cols[0]
                plt.figure()
                plt.hist(d[col].dropna().to_numpy(dtype=float), bins=20)
                plt.xlabel(col)
                plt.ylabel("count")
                plt.title("Paired differences (mean response)")
                plt.tight_layout()
                plt.savefig(figdir / "paired_differences_hist.png")
                plt.close()

    except Exception as e_plot:
        (ROOT / "results" / "extra_plot_error.txt").write_text(str(e_plot), encoding="utf-8")

    if logs:
        (ROOT / "results" / "extra_outputs_error.txt").write_text("\n".join(logs), encoding="utf-8")

    print("Done. Results saved in results/.")


try:
    figdir = ROOT / "results" / "figures"

    # generate U(0,1) stream from LCG (independent)
    seed_rng = 12345
    n_u = 20000
    lcg = LCG(seed_rng)
    u = np.array([lcg.rand() for _ in range(n_u)], dtype=float)

    # 1) histogram of U
    plt.figure()
    plt.hist(u, bins=50)
    plt.xlabel("u")
    plt.ylabel("count")
    plt.title("LCG RNG: Histogram of U(0,1)")
    plt.tight_layout()
    plt.savefig(figdir / "rng_hist_u.png")
    plt.close()

    # 2) ECDF of U
    xs, ys = ecdf(u)
    plt.figure()
    plt.step(xs, ys, where="post")
    plt.xlabel("u")
    plt.ylabel("F(u)")
    plt.title("LCG RNG: ECDF of U(0,1)")
    plt.tight_layout()
    plt.savefig(figdir / "rng_ecdf_u.png")
    plt.close()

    # 3) scatter u_i vs u_{i+1}
    plt.figure()
    plt.scatter(u[:-1], u[1:], s=2)
    plt.xlabel(r"$u_i$")
    plt.ylabel(r"$u_{i+1}$")
    plt.title("LCG RNG: Lag-1 scatter")
    plt.tight_layout()
    plt.savefig(figdir / "rng_scatter_lag1.png")
    plt.close()

    # 4) ACF of U (reuse your plot_acf helper)
    try:
        plot_acf(u, max_lag=60, title="LCG RNG: ACF", outpath=str(figdir / "rng_acf.png"))
    except Exception:
        pass

except Exception as e_rngplt:
    (ROOT / "results" / "rng_plots_error.txt").write_text(str(e_rngplt), encoding="utf-8")

if __name__ == "__main__":
    main()