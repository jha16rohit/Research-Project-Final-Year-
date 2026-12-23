"""Pure protocol helpers for T18/T19/T20. No training dependencies."""
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
import json
import math
import os
import tempfile
import numpy as np
import pandas as pd
from baselines.Failure_Correction.correction import Calibration, Smoother, fit_calibration

SEED_CAL = (701, 702)
SEED_DEV = (711,)
SEED_EVAL = (11, 22, 33)
FAMILIES = ("fltrust", "zeno")
ATTACKS = ("A1", "A2")
VARIANTS = ("original", "reference", "noise", "both")
ROLE_COUNTS = {"protected": 7000, "reference_pool": 500, "calibration": 500, "test": 2000}
ROLE_NAMES = tuple(ROLE_COUNTS)
BUDGET = 4.0
DELTA = 1e-5
RECALL_TOL = 0.05
TARGET_FRR = 0.05


def jsonable(x):
    if isinstance(x, np.ndarray): return jsonable(x.tolist())
    if isinstance(x, np.generic): return jsonable(x.item())
    if isinstance(x, float): return x if math.isfinite(x) else None
    if isinstance(x, dict): return {str(k): jsonable(v) for k,v in x.items()}
    if isinstance(x, (list, tuple)): return [jsonable(v) for v in x]
    return x


def digest(x):
    return sha256(json.dumps(jsonable(x), sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def file_hash(path):
    h = sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda:f.read(1024*1024), b""): h.update(block)
    return h.hexdigest()


def atomic_json(path, obj):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as f:
        tmp = f.name
        json.dump(jsonable(obj), f, sort_keys=True, indent=2, allow_nan=False)
    os.replace(tmp, path)


def load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def fixed_manifest(path, obj):
    path = Path(path)
    if path.exists():
        if digest(load_json(path)) != digest(obj):
            raise RuntimeError(f"Manifest differs: {path}. Use a new --out directory; do not overwrite results.")
    else:
        atomic_json(path, obj)


def atomic_csv(path, rows, columns):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    fd,tmp = tempfile.mkstemp(dir=path.parent, suffix=".csv")
    os.close(fd)
    try:
        pd.DataFrame(rows, columns=columns).to_csv(tmp, index=False)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp): os.unlink(tmp)


def seed_int(*parts):
    return int(digest(parts)[:15], 16) % (2**31 - 1)


def reference_ranges(df, sites, counts):
    p = df[df.split == "reference_pool"]
    avail = {s:{c:p.index[(p.site==s)&(p.y==c)].to_numpy() for c in (0,1)} for s in sites}
    low = [max(0, n-len(avail[s][0])) for s,n in zip(sites,counts)]
    high = [min(n, len(avail[s][1])) for s,n in zip(sites,counts)]
    if any(l>h for l,h in zip(low,high)):
        raise ValueError("Reference pool cannot meet requested site counts")
    return avail, low, high


def exact_draw(df, sites, counts, sick, seed, draw):
    avail, low, high = reference_ranges(df, sites, counts)
    if not sum(low)<=sick<=sum(high):
        raise ValueError(f"Reference prevalence infeasible: {sick}, range {sum(low)}..{sum(high)}")
    rng = np.random.default_rng([int(seed), int(counts[0]), int(sick), int(draw)])
    k = list(low)
    while sum(k)<sick:
        room = np.asarray(high)-k
        k[rng.choice(len(sites),p=room/room.sum())]+=1
    idx = np.concatenate([np.r_[rng.choice(avail[s][1],k[i],replace=False),
                               rng.choice(avail[s][0],counts[i]-k[i],replace=False)] for i,s in enumerate(sites)])
    assert len(idx)==sum(counts) and len(np.unique(idx))==len(idx)
    assert int(df.loc[idx,"y"].sum())==sick
    return idx


def shared_sick(df, sites, mixes):
    ranges = [reference_ranges(df,sites,counts)[1:] for counts in mixes.values()]
    low=max(sum(l) for l,h in ranges); high=min(sum(h) for l,h in ranges)
    if low>high: raise ValueError("Reference designs have no common feasible prevalence")
    target=round(sum(next(iter(mixes.values())))*df[df.split=="reference_pool"].y.mean())
    return int(np.clip(target,low,high))


def dirichlet_partition(frame, alpha, seed=2026, max_tries=2000):
    """One class-specific probability vector per label, reused across frozen roles.
    Rejection-sampling conditions on minimum client and reference feasibility;
    it does NOT represent an unconditional Dirichlet draw."""
    if alpha not in (1.0,0.3): raise ValueError("Only specified T20 alphas 1.0 and 0.3")
    if frame.split.value_counts().to_dict()!=ROLE_COUNTS:
        raise ValueError(f"Expected frozen 10k role counts {ROLE_COUNTS}; got {frame.split.value_counts().to_dict()}")
    sites=[f"client_{i:02d}" for i in range(1,11)]
    mixes={"R1":tuple([10]*10),"R3":tuple(55 if i==5 else 5 for i in range(10))}
    rng=np.random.default_rng(seed)
    for attempt in range(1,max_tries+1):
        probs=np.stack([rng.dirichlet(np.full(10,alpha)) for _ in (0,1)])
        assignment=np.empty(len(frame),dtype=int)
        for role in ROLE_NAMES:
            for c in (0,1):
                idx=np.flatnonzero((frame.split.to_numpy()==role)&(frame.y.to_numpy()==c))
                assignment[idx]=rng.choice(10,size=len(idx),p=probs[c])
        # Check all roles before using the partition. AUC may be unavailable
        # if a test site is single-class; that is recorded rather than forced.
        part=frame.copy()
        part["site"]=[sites[i] for i in assignment]
        counts=part.groupby(["site","split"]).size().unstack(fill_value=0).reindex(index=sites,columns=ROLE_NAMES,fill_value=0)
        if (counts["protected"]<20).any() or (counts["test"]<10).any():continue
        if (counts["calibration"]<1).any():continue
        try: sick=shared_sick(part,sites,mixes)
        except ValueError:continue
        return part,sites,mixes,sick,{"alpha":alpha,"partition_seed":seed,"accepted_attempt":attempt,
            "conditional_sampling":True,"probabilities":probs,"assignment_hash":digest(assignment),
            "site_role_counts":counts.to_dict(),
            "site_label_rates":part.groupby(["site","split"]).y.mean().unstack().to_dict()}
    raise RuntimeError("No feasible CDC partition found; do not silently change alpha or reference design.")



def frozen_cdc_partition(frame, alpha, client_col="client"):
    """Reuse the supplied frozen alpha CSV, retaining every row, role, and client.
    Filename/provenance must be checked separately; no alpha fit is inferred.
    Reference mix counts come from the stored R1/R3 membership flags; actual
    calibration/dev/eval draws are matched in size and sick count."""
    if alpha not in (1.0,0.3): raise ValueError("Expected alpha 1.0 or 0.3")
    required={client_col,"row_id","split","y","R1_balanced","R3_skewed"}
    if not required<=set(frame.columns):
        raise ValueError(f"Frozen CDC schema missing {sorted(required-set(frame.columns))}")
    if len(frame)!=10000:raise ValueError(f"Frozen CDC expected 10000 rows; got {len(frame)}")
    if frame.row_id.isna().any() or not frame.row_id.is_unique:raise ValueError("Missing or duplicate frozen row_id")
    if frame[client_col].isna().any():raise ValueError("Missing frozen client ID")
    if set(frame.split)!=set(ROLE_NAMES):raise ValueError(f"Unexpected frozen CDC roles: {sorted(set(frame.split))}")
    if not frame.y.isin([0,1]).all():raise ValueError("Frozen CDC requires binary y")
    p=frame.copy()
    p["site"]=p[client_col].astype(str)
    import re
    def natural(x):return tuple((0,int(v)) if v.isdigit() else (1,v.lower()) for v in re.split(r"(\d+)",x))
    sites=sorted(p.site.unique().tolist(),key=natural)
    if len(sites)!=10:raise ValueError(f"Expected 10 frozen clients, got {len(sites)}")
    mixes={}
    for name,col in (("R1","R1_balanced"),("R3","R3_skewed")):
        raw=p[col].astype(str).str.strip().str.lower()
        if not raw.isin(["true","false","1","0","1.0","0.0"]).all():raise ValueError(f"Invalid membership flags in {col}")
        mask=raw.isin(["true","1","1.0"])
        if (mask & (p.split!="reference_pool")).any():raise ValueError(f"{col} includes non-reference records")
        counts=p.loc[mask].site.value_counts().reindex(sites,fill_value=0)
        mixes[name]=tuple(int(x) for x in counts)
    if sum(mixes["R1"])!=sum(mixes["R3"]) or sum(mixes["R1"])<=0:
        raise ValueError(f"Frozen reference design sizes differ: R1={sum(mixes['R1'])}, R3={sum(mixes['R3'])}; confirm the research design before changing either.")
    sick=shared_sick(p,sites,mixes)
    counts=p.groupby(["site","split"]).size().unstack(fill_value=0).reindex(index=sites,columns=ROLE_NAMES,fill_value=0)
    if (counts["protected"]<1).any() or (counts["test"]<1).any() or (counts["reference_pool"]<1).any():
        raise ValueError("Frozen CDC has empty protected/test/reference role for at least one client; do not repartition automatically.")
    meta={"alpha_declared":alpha,"mode":"existing frozen partition; no Dirichlet resampling",
          "alpha_provenance":"prepared source filename; verify preparation script separately",
          "assignment_hash":digest(list(zip(p.row_id.astype(str).tolist(),p.site.tolist(),p.split.tolist()))),
          "site_role_counts":counts.to_dict(),"site_label_rates":p.groupby(["site","split"]).y.mean().unstack().to_dict(),
          "actual_role_counts":p.split.value_counts().to_dict(),
          "matches_planned_role_counts":p.split.value_counts().to_dict()==ROLE_COUNTS,
          "reference_mix_source":"existing R1_balanced / R3_skewed flags; independent prevalence-matched redraws"}
    return p,sites,mixes,sick,meta

def smooth_trace(scores, valid, ema):
    x=np.array(scores,dtype=float,copy=True)
    valid=np.asarray(valid,dtype=bool)&np.isfinite(x)
    x[~valid]=np.nan
    if ema:
        s=Smoother(.8)
        x=np.array([s(row) for row in x])
    return x


def fit_clean(traces, variant, ema, burn_in):
    """EMA follows original time order, invalid observations are not imputed.
    Exclude entire invalid rows from fitting, report omissions explicitly."""
    clean=[]; excluded=0; kept=0
    for tr in traces:
        scores=smooth_trace(tr["scores"],tr["valid"],ema)[burn_in:]
        good=np.isfinite(scores).all(axis=1)
        excluded+=int((~good).sum()); kept+=int(good.sum())
        if good.any(): clean.append((scores[good],np.asarray(tr["sigma"])))
    if kept<2: raise ValueError("Too few finite clean calibration rounds")
    c=fit_calibration(clean,variant,TARGET_FRR,beta=None,burn_in=0)
    return c,{"calibration_rows":kept,"excluded_rows":excluded,"burn_in":burn_in,"target_clean_frr":TARGET_FRR}


def cal_dict(c): return jsonable(asdict(c))
def cal_from(d):
    d=dict(d);d["mu_site"]=np.asarray(d["mu_site"],dtype=float)
    return Calibration(**d)


def rejection_stats(mask, attacker, main_indices):
    r=np.asarray(mask,dtype=bool)
    honest=[i for i in range(r.shape[1]) if i!=attacker]
    main=[i for i in main_indices if i!=attacker]
    return {"frr_all_sites":float(r[:,honest].mean()) if honest else None,
            "frr_main_sites":float(r[:,main].mean()) if main else None,
            "malicious_recall":float(r[:,attacker].mean()) if attacker is not None else None}


def choose_k(cal, traces, ema, target, tolerance=RECALL_TOL):
    """Development-only score replay on fixed baseline trajectories.
    The replay is a proxy; end-to-end dev validation and evaluation are separate.
    Pick the k with least FRR among recall matches; otherwise nearest recall."""
    xs=[]
    for tr in traces:
        a=tr["attacker_index"]
        if a is None:continue
        x=smooth_trace(tr["scores"],tr["valid"],ema)
        mu,sd=cal.centre_spread(tr["sigma"])
        z=(mu-x)/sd
        xs.append((z,a))
    if not xs:raise ValueError("No attacked development trajectories")
    if cal.variant=="original":
        def zero_prediction(tr):
            x=smooth_trace(tr["scores"],tr["valid"],ema)
            return rejection_stats((x<=0)|~np.isfinite(x),tr["attacker_index"],range(x.shape[1]))
        vals=[zero_prediction(tr) for tr in traces if tr["attacker_index"] is not None]
        rr=float(np.mean([v["malicious_recall"] for v in vals])); fr=float(np.mean([v["frr_all_sites"] for v in vals]))
        return 0.,rr,fr,abs(rr-target)<=tolerance
    # Quantile grid includes the clean-fit k, plus extremes.
    z=np.concatenate([x[np.isfinite(x)] for x,a in xs])
    if not len(z):raise ValueError("All development scores are invalid")
    grid=np.unique(np.r_[cal.k, np.quantile(z,np.linspace(0,1,101)), z.min()-1,z.max()+1])
    options=[]
    for k in grid:
        metrics=[rejection_stats((x>=k)|~np.isfinite(x),a,range(x.shape[1])) for x,a in xs]
        rr=float(np.mean([m["malicious_recall"] for m in metrics]))
        fr=float(np.mean([m["frr_all_sites"] for m in metrics]))
        gap=abs(rr-target)
        options.append(((0,fr,gap,k) if gap<=tolerance else (1,gap,fr,k),float(k),rr,fr,gap<=tolerance))
    _,k,rr,fr,match=min(options,key=lambda v:v[0])
    return k,rr,fr,match


def paired_summary(rows, selection, tol=RECALL_TOL):
    """Summarize paired attacked evaluation: never mark an unmatched comparison matched."""
    groups={}
    for row in rows:
        if row["phase"]!="evaluation" or row["attack"]=="none":continue
        key=(row["mix"],row["dp"],row["family"],row["method"])
        groups.setdefault(key,[]).append(row)
    out=[]
    for (mix,dp,fam,method),items in sorted(groups.items()):
        if fam not in FAMILIES or method=="baseline":continue
        base=groups.get((mix,dp,fam,"baseline"),[])
        key=lambda r:(r["attack"],r["attacker"],r["seed"],r["draw"],r["reference_hash"])
        bm={key(r):r for r in base}
        if len(bm)!=len(base) or len({key(r) for r in items})!=len(items):
            raise RuntimeError("Duplicate evaluation pair")
        if set(bm)!={key(r) for r in items}:continue  # partial run, not evidence
        pairs=[(r,bm[key(r)]) for r in items]
        avg=lambda field,j:float(np.mean([p[j][field] for p in pairs]))
        r0,r1=avg("malicious_recall",1),avg("malicious_recall",0)
        dev=selection.get((mix,dp,fam,method),{})
        gap=r1-r0
        out.append({"mix":mix,"dp":dp,"family":fam,"method":method,"pairs":len(pairs),
                    "baseline_recall":r0,"candidate_recall":r1,"recall_gap":gap,
                    "dev_actual_match":dev.get("dev_actual_match"),
                    "evaluation_match":abs(gap)<=tol,
                    "matched_comparison":bool(dev.get("dev_actual_match")) and abs(gap)<=tol,
                    "baseline_frr":avg("frr_all_sites",1),"candidate_frr":avg("frr_all_sites",0),
                    "frr_difference":avg("frr_all_sites",0)-avg("frr_all_sites",1),
                    "main_frr_difference":avg("frr_main_sites",0)-avg("frr_main_sites",1),
                    "worst_f1_difference":avg("worst_site_f1",0)-avg("worst_site_f1",1)})
    return out
