#Mohammadreza Zia
#400108871
from __future__ import annotations
from dataclasses import dataclass, field
from enum import Enum, auto
from collections import deque
from typing import Callable, Deque, Dict, List, Optional, Iterable
import heapq
import numpy as np
import pandas as pd
import scipy.stats as stats

from .rng_8871 import LCG, ComplementStream
from .distributions_8871 import inv_exponential
from .statistics_8871 import warmup_moving_average, batch_means_ci

ID_STUDENT = "400108871"

class EType(Enum):
    ARRIVAL = auto()
    DEPARTURE = auto()
    FAILURE = auto()
    REPAIR = auto()

@dataclass(order=True)
class Event:
    time: float
    seq: int
    etype: EType = field(compare=False)
    job_id: int = field(compare=False, default=-1)
    server_id: Optional[int] = field(compare=False, default=None)

@dataclass
class Job:
    jid: int
    arrival: float
    service: float
    start: Optional[float]=None
    depart: Optional[float]=None

@dataclass
class Server:
    busy: bool=False
    failed: bool=False
    current_job: Optional[int]=None

class Policy:
    def on_arrival(self, sim: "Simulator", job: Job) -> None: ...
    def pick_for_server(self, sim: "Simulator", sid: int) -> Optional[Job]: ...

class CentralQueue(Policy):
    def __init__(self):
        self.q: Deque[Job]=deque()
    def on_arrival(self, sim:"Simulator", job:Job)->None:
        self.q.append(job)
    def pick_for_server(self, sim:"Simulator", sid:int)->Optional[Job]:
        return self.q.popleft() if self.q else None
    def qlen(self)->int:
        return len(self.q)

def rr_assigner(n:int):
    stt={"k":0}
    def f(jid:int, sim:"Simulator")->int:
        sid=stt["k"]%n
        stt["k"]+=1
        return sid
    return f

class PerServerQueue(Policy):
    def __init__(self, n:int, assigner:Callable[[int,"Simulator"],int]):
        self.qs: List[Deque[Job]]=[deque() for _ in range(n)]
        self.assigner=assigner
    def on_arrival(self, sim:"Simulator", job:Job)->None:
        sid=self.assigner(job.jid, sim)
        self.qs[sid].append(job)
    def pick_for_server(self, sim:"Simulator", sid:int)->Optional[Job]:
        q=self.qs[sid]
        return q.popleft() if q else None
    def qlen(self)->int:
        return sum(len(q) for q in self.qs)

class Simulator:
    def __init__(self, n_servers:int, policy:Policy,
                 interarrival_gen:Callable[[],float], service_gen:Callable[[],float],
                 t_end:float, trace_limit:int=350, student_id:str=ID_STUDENT):
        self.student_id=student_id
        self.t=0.0
        self.t_end=float(t_end)
        self.n=int(n_servers)
        self.servers=[Server() for _ in range(self.n)]
        self.policy=policy
        self.interarrival_gen=interarrival_gen
        self.service_gen=service_gen
        self.seq=0
        self.fel: List[Event]=[]
        self.next_jid=1
        self.jobs: Dict[int,Job]={}
        self.waits: List[float]=[]
        self.responses: List[float]=[]
        self.completed=0
        self.busy_time=np.zeros(self.n)
        self.last_busy_change=np.zeros(self.n)
        self.trace_rows: List[dict]=[]
        self.trace_limit=int(trace_limit)
        self.qlen_times: List[float]=[]
        self.qlen_values: List[int]=[]

    def push(self, time:float, etype:EType, jid:int=-1, sid:Optional[int]=None)->None:
        self.seq+=1
        heapq.heappush(self.fel, Event(float(time), self.seq, etype, jid, sid))

    def _queue_len(self)->int:
        return self.policy.qlen() if hasattr(self.policy,"qlen") else 0

    def log_state(self, ev:Event)->None:
        qlen=self._queue_len()
        busy=sum(1 for s in self.servers if s.busy and not s.failed)
        failed=sum(1 for s in self.servers if s.failed)
        self.qlen_times.append(self.t)
        self.qlen_values.append(qlen)
        if len(self.trace_rows)<self.trace_limit:
            self.trace_rows.append({
                "student_id": self.student_id,
                "time": self.t,
                "event": ev.etype.name,
                "job_id": ev.job_id,
                "server_id": ev.server_id,
                "queue_len": qlen,
                "busy_servers": busy,
                "failed_servers": failed,
                "FEL_size": len(self.fel),
            })

    def schedule_next_arrival(self)->None:
        t_next=self.t+float(self.interarrival_gen())
        if t_next<=self.t_end:
            jid=self.next_jid; self.next_jid+=1
            job=Job(jid, t_next, float(self.service_gen()))
            self.jobs[jid]=job
            self.push(t_next, EType.ARRIVAL, jid)

    def try_start(self, sid:int)->None:
        s=self.servers[sid]
        if s.failed or s.busy: return
        job=self.policy.pick_for_server(self, sid)
        if job is None: return
        job.start=self.t
        s.busy=True
        s.current_job=job.jid
        self.last_busy_change[sid]=self.t
        self.push(self.t+job.service, EType.DEPARTURE, job.jid, sid)

    def finish(self, sid:int, jid:int)->None:
        job=self.jobs[jid]
        job.depart=self.t
        wt=float(job.start-job.arrival)
        rt=float(job.depart-job.arrival)
        self.waits.append(wt)
        self.responses.append(rt)
        self.completed+=1
        self.busy_time[sid]+=self.t-self.last_busy_change[sid]
        s=self.servers[sid]
        s.busy=False
        s.current_job=None

    def run(self)->None:
        self.schedule_next_arrival()
        while self.fel:
            ev=heapq.heappop(self.fel)
            if ev.time>self.t_end: break
            self.t=ev.time
            self.log_state(ev)
            if ev.etype==EType.ARRIVAL:
                job=self.jobs[ev.job_id]
                self.policy.on_arrival(self, job)
                for sid in range(self.n):
                    self.try_start(sid)
                self.schedule_next_arrival()
            elif ev.etype==EType.DEPARTURE:
                self.finish(int(ev.server_id), ev.job_id)
                self.try_start(int(ev.server_id))
        for sid in range(self.n):
            if self.servers[sid].busy:
                self.busy_time[sid]+=self.t_end-self.last_busy_change[sid]

    def summary(self)->dict:
        util=self.busy_time/self.t_end if self.t_end>0 else np.zeros(self.n)
        resp=np.asarray(self.responses,dtype=float)
        wait=np.asarray(self.waits,dtype=float)
        return {
            "completed": int(self.completed),
            "mean_wait": float(wait.mean()) if len(wait) else 0.0,
            "mean_response": float(resp.mean()) if len(resp) else 0.0,
            "p95_response": float(np.percentile(resp,95)) if len(resp) else 0.0,
            "p99_response": float(np.percentile(resp,99)) if len(resp) else 0.0,
            "util_avg": float(np.mean(util)),
            "util_per_server": util.tolist(),
        }


def make_policy(policy_name:str, n_servers:int)->Policy:
    if policy_name=="central":
        return CentralQueue()
    if policy_name=="per_server_rr":
        return PerServerQueue(n_servers, assigner=rr_assigner(n_servers))
    raise ValueError(f"Unknown policy_name: {policy_name}")

def run_policy_once(*, policy_name:str, n_servers:int, t_end:float,
                    dist_name:str, dist_params:tuple,
                    service_scale:float, warmup_cfg:dict|bool,
                    batch_size:int, seed_arr:int, seed_srv:int)->dict:
    lcg_arr=LCG(seed_arr)
    lcg_srv=LCG(seed_srv)

    def interarrival_gen():
        u=lcg_arr.rand()
        return getattr(stats, dist_name).ppf(u, *dist_params)

    def service_gen():
        return inv_exponential(lcg_srv.rand(), scale=service_scale)

    sim=Simulator(n_servers=n_servers, policy=make_policy(policy_name,n_servers),
                  interarrival_gen=interarrival_gen, service_gen=service_gen,
                  t_end=t_end, trace_limit=0)
    sim.run()

    resp=np.asarray(sim.responses,dtype=float)
    wait=np.asarray(sim.waits,dtype=float)

    enabled=True; window=50; eps=0.01; min_index=100
    if isinstance(warmup_cfg, dict):
        enabled=bool(warmup_cfg.get("enabled", True))
        window=int(warmup_cfg.get("window", 50))
        eps=float(warmup_cfg.get("eps", 0.01))
        min_index=int(warmup_cfg.get("min_index", 100))
    elif isinstance(warmup_cfg, bool):
        enabled=warmup_cfg

    k0=0
    if enabled and len(resp)>(min_index+window+5):
        k0=warmup_moving_average(resp, window=window, eps=eps, min_index=min_index)
        resp=resp[k0:]; wait=wait[k0:]

    ci=batch_means_ci(resp, batch_size=batch_size) if len(resp) else {"half_width": float("nan"), "m_batches": 0, "batch_size": batch_size, "ci_low": float("nan"), "ci_high": float("nan")}
    return {
        "completed": int(sim.completed),
        "warmup_removed": int(k0),
        "mean_response": float(np.mean(resp)) if len(resp) else float("nan"),
        "mean_wait": float(np.mean(wait)) if len(wait) else float("nan"),
        "p95_response": float(np.percentile(resp,95)) if len(resp) else float("nan"),
        "p99_response": float(np.percentile(resp,99)) if len(resp) else float("nan"),
        "CI95_half_width": float(ci["half_width"]),
        "m_batches": int(ci["m_batches"]),
        "batch_size": int(ci["batch_size"]),
        "util_avg": float(sim.summary()["util_avg"]),
    }

def run_experiment_crn(*, policies:List[str], R:int, n_servers:int, t_end:float,
                       dist_name:str, dist_params:tuple,
                       batch_size:int, warmup_cfg, base_seed:int,
                       service_scale:float=1.0)->pd.DataFrame:
    rows=[]
    for r in range(int(R)):
        seed_arr=base_seed+1000*r+1
        seed_srv=base_seed+1000*r+2
        for pol in policies:
            out=run_policy_once(policy_name=pol, n_servers=n_servers, t_end=t_end,
                                dist_name=dist_name, dist_params=dist_params,
                                service_scale=service_scale, warmup_cfg=warmup_cfg,
                                batch_size=batch_size, seed_arr=seed_arr, seed_srv=seed_srv)
            out.update({"rep": r, "policy": pol, "seed_arr": seed_arr, "seed_srv": seed_srv,
                        "n_servers": n_servers, "t_end": t_end, "service_scale": service_scale})
            rows.append(out)
    return pd.DataFrame(rows)

def run_policy_once_stream(*, policy_name:str, n_servers:int, t_end:float,
                           dist_name:str, dist_params:tuple,
                           service_scale:float, warmup_cfg, batch_size:int,
                           seed_arr:int, seed_srv:int, use_complement:bool)->float:
    base_arr=LCG(seed_arr); base_srv=LCG(seed_srv)
    rng_arr=ComplementStream(base_arr) if use_complement else base_arr
    rng_srv=ComplementStream(base_srv) if use_complement else base_srv

    def interarrival_gen():
        u=rng_arr.rand()
        return getattr(stats, dist_name).ppf(u, *dist_params)
    def service_gen():
        return inv_exponential(rng_srv.rand(), scale=service_scale)

    sim=Simulator(n_servers=n_servers, policy=make_policy(policy_name,n_servers),
                  interarrival_gen=interarrival_gen, service_gen=service_gen, t_end=t_end, trace_limit=0)
    sim.run()
    resp=np.asarray(sim.responses,dtype=float)
    if warmup_cfg:
        window=50; eps=0.01; min_index=100
        if isinstance(warmup_cfg, dict):
            window=int(warmup_cfg.get("window",50)); eps=float(warmup_cfg.get("eps",0.01)); min_index=int(warmup_cfg.get("min_index",100))
        if len(resp)>(min_index+window+5):
            k0=warmup_moving_average(resp, window=window, eps=eps, min_index=min_index)
            resp=resp[k0:]
    return float(np.mean(resp)) if len(resp) else float("nan")

def compare_antithetic_pair_runs(*, policy:str, R:int, n_servers:int, t_end:float, base_seed:int,
                                 dist_name:str, dist_params:tuple, service_scale:float)->pd.DataFrame:
    y_norm=[]; y_anti=[]
    for r in range(int(R)):
        seed_arr=base_seed+1000*r+1
        seed_srv=base_seed+1000*r+2
        y1=run_policy_once_stream(policy_name=policy, n_servers=n_servers, t_end=t_end,
                                  dist_name=dist_name, dist_params=dist_params,
                                  service_scale=service_scale, warmup_cfg=False, batch_size=200,
                                  seed_arr=seed_arr, seed_srv=seed_srv, use_complement=False)
        y2=run_policy_once_stream(policy_name=policy, n_servers=n_servers, t_end=t_end,
                                  dist_name=dist_name, dist_params=dist_params,
                                  service_scale=service_scale, warmup_cfg=False, batch_size=200,
                                  seed_arr=seed_arr, seed_srv=seed_srv, use_complement=True)
        y_norm.append(y1); y_anti.append(0.5*(y1+y2))
    y_norm=np.array(y_norm); y_anti=np.array(y_anti)
    var_norm=float(np.var(y_norm,ddof=1)) if len(y_norm)>1 else float("nan")
    var_anti=float(np.var(y_anti,ddof=1)) if len(y_anti)>1 else float("nan")
    vr=float((1-var_anti/var_norm)*100) if np.isfinite(var_norm) and var_norm>0 and np.isfinite(var_anti) else float("nan")
    return pd.DataFrame([{
        "policy": policy, "R": int(R),
        "mean_normal": float(np.mean(y_norm)),
        "mean_antithetic_avg": float(np.mean(y_anti)),
        "var_normal": var_norm,
        "var_antithetic_avg": var_anti,
        "variance_reduction_%": vr
    }])

def run_and_ci(*, t_end: int, n_servers:int, dist_name:str, dist_params:tuple,
               batch_size:int, warmup_cfg, seed_base:int=111, service_scale:float=1.0)->dict:
    # deterministic seeds derived from t_end
    seed_arr=seed_base+int(t_end)
    seed_srv=seed_base+100000+int(t_end)
    out=run_policy_once(policy_name="central", n_servers=n_servers, t_end=float(t_end),
                        dist_name=dist_name, dist_params=dist_params,
                        service_scale=service_scale, warmup_cfg=warmup_cfg, batch_size=batch_size,
                        seed_arr=seed_arr, seed_srv=seed_srv)
    return {"t_end": float(t_end), "completed": int(out["completed"]), "mean": float(out["mean_response"]),
            "half_width": float(out["CI95_half_width"]), "m_batches": int(out["m_batches"]), "batch_size": int(batch_size)}

def pass_condition(row:dict, target_hw:float, min_batches:int)->bool:
    return (float(row["half_width"])<=float(target_hw)) and (int(row["m_batches"])>=int(min_batches))

def simulate_mm1(*, lambda_rate:float, mu_rate:float, t_end:int, batch_size:int, warmup_cfg, seed_base:int=1000)->dict:
    assert lambda_rate < mu_rate, "λ < μ لازم است"
    lcg_arr=LCG(seed_base+1); lcg_srv=LCG(seed_base+2)
    def interarrival_gen(): return inv_exponential(lcg_arr.rand(), scale=1.0/lambda_rate)
    def service_gen(): return inv_exponential(lcg_srv.rand(), scale=1.0/mu_rate)
    sim=Simulator(n_servers=1, policy=CentralQueue(), interarrival_gen=interarrival_gen, service_gen=service_gen, t_end=float(t_end), trace_limit=0)
    sim.run()
    resp=np.asarray(sim.responses,dtype=float)
    wait=np.asarray(sim.waits,dtype=float)
    # warmup
    enabled=True; window=50; eps=0.01; min_index=100
    if isinstance(warmup_cfg, dict):
        enabled=bool(warmup_cfg.get("enabled", True)); window=int(warmup_cfg.get("window",50)); eps=float(warmup_cfg.get("eps",0.01)); min_index=int(warmup_cfg.get("min_index",100))
    elif isinstance(warmup_cfg, bool):
        enabled=warmup_cfg
    k0=0
    if enabled and len(resp)>(min_index+window+5):
        k0=warmup_moving_average(resp, window=window, eps=eps, min_index=min_index)
        resp=resp[k0:]; wait=wait[k0:]
    ci=batch_means_ci(resp, batch_size=batch_size)
    return {
        "lambda": float(lambda_rate), "mu": float(mu_rate), "rho": float(lambda_rate/mu_rate),
        "t_end": float(t_end), "completed": int(sim.completed), "warmup_removed": int(k0),
        "sim_mean_W": float(np.mean(resp)) if len(resp) else float("nan"),
        "sim_mean_Wq": float(np.mean(wait)) if len(wait) else float("nan"),
        "sim_p95_W": float(np.percentile(resp,95)) if len(resp) else float("nan"),
        "sim_p99_W": float(np.percentile(resp,99)) if len(resp) else float("nan"),
        "CI95_half_width": float(ci["half_width"]),
        "m_batches": int(ci["m_batches"]), "batch_size": int(ci["batch_size"]),
        "utilization_est": float(sim.summary()["util_avg"]),
    }

def mm1_theory(lambda_rate:float, mu_rate:float)->dict:
    rho=lambda_rate/mu_rate
    W=1.0/(mu_rate-lambda_rate)
    Wq=rho/(mu_rate-lambda_rate)
    L=rho/(1.0-rho)
    return {"W":W,"Wq":Wq,"L":L,"rho":rho}

def sensitivity_servers(*, policies:List[str], servers_list:Iterable[int], R:int, t_end:float,
                        dist_name:str, dist_params:tuple, base_seed:int, warmup_cfg, batch_size:int, service_scale:float=1.0)->pd.DataFrame:
    all_rows=[]
    for c in servers_list:
        df=run_experiment_crn(policies=policies, R=R, n_servers=int(c), t_end=float(t_end),
                              dist_name=dist_name, dist_params=dist_params,
                              batch_size=batch_size, warmup_cfg=warmup_cfg, base_seed=base_seed+100000*int(c),
                              service_scale=service_scale)
        df["scenario"]=f"c={int(c)}"
        all_rows.append(df)
    return pd.concat(all_rows, ignore_index=True)

def sensitivity_rho(*, policies:List[str], service_scales:Iterable[float], R:int, n_servers:int, t_end:float,
                    dist_name:str, dist_params:tuple, base_seed:int, warmup_cfg, batch_size:int)->pd.DataFrame:
    all_rows=[]
    for sc in service_scales:
        df=run_experiment_crn(policies=policies, R=R, n_servers=int(n_servers), t_end=float(t_end),
                              dist_name=dist_name, dist_params=dist_params,
                              batch_size=batch_size, warmup_cfg=warmup_cfg, base_seed=base_seed+50000+int(sc*1000),
                              service_scale=float(sc))
        df["scenario"]=f"service_scale={sc}"
        all_rows.append(df)
    return pd.concat(all_rows, ignore_index=True)

def time_binned_state_metrics(trace_df: pd.DataFrame, *, bin_width: float, n_servers:int,
                             event_filter: Optional[List[str]]=None)->pd.DataFrame:
    df=trace_df.copy()
    if event_filter is not None:
        df=df[df["event"].isin(event_filter)].copy()
    df=df.dropna(subset=["time","queue_len","busy_servers"]).sort_values("time")
    df["bin"]=(df["time"]//bin_width).astype(int)
    gq=df.groupby("bin")["queue_len"]
    gb=df.groupby("bin")["busy_servers"]
    out=pd.DataFrame({
        "bin": gq.mean().index.astype(int),
        "mean_queue": gq.mean().values,
        "p95_queue": gq.quantile(0.95).values,
        "max_queue": gq.max().values,
        "mean_busy": gb.mean().values,
        "util_est": (gb.mean().values/float(n_servers)),
        "n_events": gq.size().values
    }).sort_values("bin")
    return out

def cost_rate(mean_wait: float, n_servers: int, Cs: float=1.0, Cw: float=1.0) -> float:
    return float(n_servers)*float(Cs) + float(Cw)*float(mean_wait)
