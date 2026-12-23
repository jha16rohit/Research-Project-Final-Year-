"""Actual FL experiment runner for T18 (pilot), T19 (E4), and T20 (E3/E5).
Run from project root; never modifies existing baseline or results_v3 files.
Requires existing torch, opacus, numpy, pandas, sklearn environment and datasets.
"""
from __future__ import annotations
import argparse
import copy
import importlib.metadata as im
import json
from pathlib import Path
import secrets
import time
import numpy as np
import pandas as pd
from baselines import aggregators as A
from baselines.attacks import label_flip, sign_reverse
from baselines.Failure_Correction import correction as C
from baselines.Failure_Correction import research_protocol as P

ROOT=Path(__file__).resolve().parents[2]
PROC=ROOT/"data"/"processed"
LR=.01; BATCH=8; EPOCHS=1; CLIP=1.
HEART_SITES=["cleveland","hungary","switzerland","va"]
HEART_MIX={"R1":(6,6,6,6),"R3":(18,2,2,2)}
DP_CONDITIONS={"clip":None,"eps4":4.}
SUMMARY_FIELDS=["worst_site_f1","mean_f1","worst_site_auc","pooled_auc","macro_auc",
                "worst_site_f1_main","worst_site_bal_acc_main"]
RUN_COLS=["run_id","stage","profile","phase","dataset","model","mix","draw","reference_hash",
          "seed","dp","family","method","variant","ema","k","attack","attacker","rounds",
          "frr_all_sites","frr_main_sites","malicious_recall","no_update_rounds","invalid_rounds",
          "honest_max_epsilon","honest_epsilon_ok","runtime_s"]+SUMMARY_FIELDS
SITE_COLS=["run_id","stage","phase","dataset","model","mix","draw","seed","dp","family",
           "method","attack","attacker","site","role","n_train","sigma","epsilon_spent",
           "honest","rejection_rate","attenuation","n_test","n_neg","f1","recall","acc","auc",
           "bal_acc","lazy_f1"]
SEL_COLS=["mix","dp","family","method","variant","ema","k","clean_fit_k",
          "calibration_rows","excluded_rows","burn_in","target_clean_frr","baseline_dev_recall",
          "proxy_recall","proxy_frr","proxy_match","dev_actual_recall","dev_actual_frr","dev_actual_match"]
COMP_COLS=["mix","dp","family","method","pairs","baseline_recall","candidate_recall","recall_gap",
           "dev_actual_match","evaluation_match","matched_comparison","baseline_frr","candidate_frr",
           "frr_difference","main_frr_difference","worst_f1_difference"]
REF_COLS=["phase","mix","draw","seed","sick","size","reference_hash","site_counts"]
PRIV_COLS=["attempt_id","run_id","phase","dp","site","honest","nominal_epsilon","nominal_delta",
           "status","epsilon_spent","note"]


def args():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--stage",choices=["t18","t19","e3","e5"],required=True)
    ap.add_argument("--profile",choices=["pilot","standard","full"],default=None)
    ap.add_argument("--out",type=Path,default=ROOT/"data"/"results_correction")
    ap.add_argument("--check",action="store_true",help="Only inspect schema, dependencies, reference draw feasibility and planned run count. No private training.")
    ap.add_argument("--cdc-source",type=Path)
    ap.add_argument("--cdc-alpha",type=float,choices=[1.,.3])
    ap.add_argument("--cdc-label",default="y")
    ap.add_argument("--cdc-split",default="split")
    fg=ap.add_mutually_exclusive_group()
    fg.add_argument("--cdc-features",nargs="+")
    fg.add_argument("--cdc-feature-json",type=Path,help="JSON with a features array")
    ap.add_argument("--cdc-already-scaled",action="store_true",help="Use only if historic preprocessing is verified; otherwise fit scaling on reference pool only.")
    ap.add_argument("--cdc-partition-seed",type=int,default=2026)
    ap.add_argument("--cdc-frozen-partition",action="store_true",help="Reuse original client and split assignments from prepared alpha CSV")
    ap.add_argument("--cdc-client",default="client",help="Client ID column in frozen alpha CSV")
    ap.add_argument("--threads",type=int,default=1)
    a=ap.parse_args()
    a.profile=a.profile or ("pilot" if a.stage=="t18" else "standard")
    if a.stage=="t18" and a.profile!="pilot":ap.error("T18 is the pilot; use T19 standard/full for E4")
    if a.stage!="t18" and a.profile=="pilot":ap.error("Use T18 for pilot; E4/E3/E5 require standard/full")
    if a.stage=="e5" and (a.cdc_source is None or a.cdc_alpha is None or not (a.cdc_features or a.cdc_feature_json)):
        ap.error("E5 requires --cdc-source, --cdc-alpha, and explicit features from --cdc-features or --cdc-feature-json")
    if a.threads<1:ap.error("threads must be positive")
    return a


def backend():
    # Deliberately lazy: protocol unit tests do not need Torch/Opacus.
    global torch,nn,DataLoader,TensorDataset,PrivacyEngine,train_local,site_metrics
    import torch
    from torch import nn
    from torch.utils.data import DataLoader,TensorDataset
    from opacus import PrivacyEngine
    from baselines.fl_common import train_local,site_metrics
    return tuple((x,im.version(x)) for x in ("torch","opacus","numpy","pandas","scikit-learn"))


def load_dataset(a):
    if a.stage!="e5":
        path=PROC/"heart_ready.csv"; stats=PROC/"scaler_stats.json"
        features=json.loads(stats.read_text(encoding="utf-8"))["features"]
        f=pd.read_csv(path).reset_index(drop=True)
        sites=HEART_SITES; mixes=HEART_MIX; sick=16
        name="heart"; metadata={"source":str(path),"source_sha256":P.file_hash(path),
                               "scaler_sha256":P.file_hash(stats),"features":features,
                               "partition":"existing frozen hospital split"}
        if set(f.site)!=set(sites):raise ValueError("Unexpected heart sites")
    else:
        path=a.cdc_source.resolve(); f=pd.read_csv(path).reset_index(drop=True)
        features=a.cdc_features or json.loads(a.cdc_feature_json.read_text(encoding="utf-8"))["features"]
        if a.cdc_label==a.cdc_split:raise ValueError("CDC label and role columns must differ")
        if {"y","split"} & (set(f.columns)-{a.cdc_label,a.cdc_split}):
            raise ValueError("Ambiguous duplicate y/split fields")
        if {a.cdc_label,a.cdc_split}&set(features):raise ValueError("CDC label/split must not be features")
        if set(features)&{"site","client","client_id","row","row_id","R1_balanced","R2_proportional","R3_skewed"}:
            raise ValueError("Do not use client/ID/reference-membership fields as features")
        f=f.rename(columns={a.cdc_label:"y",a.cdc_split:"split"})
        if not set(features)<=set(f.columns):raise ValueError("CDC feature names absent")
        f["y"]=pd.to_numeric(f.y,errors="raise")
        if not f.y.isin([0,1]).all():raise ValueError("CDC label must be explicitly binary 0/1")
        expected_name={1.0:"cdc_alpha1p0_ready.csv",0.3:"cdc_alpha0p3_ready.csv"}[a.cdc_alpha]
        if a.cdc_frozen_partition:
            if path.name.lower()!=expected_name:
                raise ValueError(f"Expected prepared alpha file {expected_name}, got {path.name}. Do not relabel kappa as alpha.")
            if a.cdc_client in features:raise ValueError("Frozen client ID must not be a modeling feature")
            f,sites,mixes,sick,part=P.frozen_cdc_partition(f,a.cdc_alpha,a.cdc_client)
        else:
            if path.name.lower() in ("cdc_alpha1p0_ready.csv","cdc_alpha0p3_ready.csv"):
                raise ValueError("Prepared alpha partition detected. Pass --cdc-frozen-partition; no accidental repartition.")
            f,sites,mixes,sick,part=P.dirichlet_partition(f,a.cdc_alpha,a.cdc_partition_seed)
        name=f"cdc_alpha_{a.cdc_alpha:g}"
        metadata={"source":str(path),"source_sha256":P.file_hash(path),"features":features,
                  "partition":part,"preprocessed":bool(a.cdc_already_scaled)}
        if not a.cdc_already_scaled:
            # Fit only on the public reference pool, using no test statistics.
            x=f[features].apply(pd.to_numeric,errors="raise")
            ref=x[f.split=="reference_pool"]; mean=ref.mean(); sd=ref.std(ddof=0).replace(0,1)
            f[features]=(x-mean)/sd
            metadata["reference_scaler"]={"mean":mean.to_dict(),"std":sd.to_dict()}
    if not features or len(set(features))!=len(features) or set(features)&{"y","site","split"}:
        raise ValueError("Invalid features")
    if not set(features)<=set(f.columns):raise ValueError("Missing feature columns")
    f["y"]=pd.to_numeric(f["y"],errors="raise")
    if not f.y.isin([0,1]).all():raise ValueError("Binary y required")
    if not np.isfinite(f[features].to_numpy(dtype=float)).all():raise ValueError("Features contain missing/nonfinite values; use existing preprocessing")
    if not set(f.split)<=set(P.ROLE_NAMES):raise ValueError(f"Unexpected split values: {set(f.split)}")
    for site in sites:
        for role in ("protected","test","reference_pool"):
            if not ((f.site==site)&(f.split==role)).any():raise ValueError(f"Empty {site}/{role}")
    for counts in mixes.values():P.exact_draw(f,sites,counts,sick,301,0)
    metadata.update({"dataset":name,"sites":sites,"mixes":mixes,"matched_sick":sick,
                     "role_counts":f.groupby(["site","split"]).size().unstack(fill_value=0).to_dict()})
    return f,features,sites,mixes,sick,name,metadata


def tensors(f,features,sites):
    out={}
    for s in sites:
        out[s]={}
        for role,key in [("protected","train"),("test","test")]:
            p=f[(f.site==s)&(f.split==role)]
            out[s][key]=(torch.tensor(p[features].to_numpy(dtype=np.float32)),
                         torch.tensor(p.y.to_numpy(dtype=np.float32)))
    return out


def model_for(d,kind,seed):
    # Isolate seed from global sampling/noise state.
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        if kind=="logreg":return nn.Linear(d,1)
        return nn.Sequential(nn.Linear(d,32),nn.ReLU(),nn.Linear(32,1))


def clone_state(model):
    return {k:v.detach().clone() for k,v in model.state_dict().items()}


def flatten(state):
    return np.concatenate([v.detach().cpu().numpy().ravel() for v in state.values()]).astype(np.float64)


def unflatten(v,template):
    out={}; i=0
    for k,t in template.items():
        n=t.numel();out[k]=torch.as_tensor(v[i:i+n],dtype=t.dtype).reshape(t.shape).clone();i+=n
    if i!=len(v):raise ValueError("Parameter dimension mismatch")
    return out


class PrivateClient:
    """Architecture-general DP-SGD equivalent to dp_pilot, with per-client
    accountant retained across every round; separate experimental noise PRNG."""
    _sigma_cache={}

    def __init__(self,X,y,d,kind,eps,seed,noise_seed,rounds):
        model=model_for(d,kind,seed)
        opt=torch.optim.SGD(model.parameters(),lr=LR)
        loader=DataLoader(TensorDataset(X,y),batch_size=BATCH,shuffle=True,
                          generator=torch.Generator().manual_seed(seed))
        self.engine=PrivacyEngine(accountant="rdp")
        common=dict(module=model,optimizer=opt,data_loader=loader,max_grad_norm=CLIP,
                    poisson_sampling=True,noise_generator=torch.Generator().manual_seed(noise_seed))
        self.eps=eps
        if eps is None:
            self.model,self.opt,self.loader=self.engine.make_private(noise_multiplier=0.,**common)
        else:
            cache_key=(len(X),BATCH,eps,P.DELTA,rounds,EPOCHS)
            if cache_key in self._sigma_cache:
                self.model,self.opt,self.loader=self.engine.make_private(
                    noise_multiplier=self._sigma_cache[cache_key],**common)
            else:
                self.model,self.opt,self.loader=self.engine.make_private_with_epsilon(
                    target_epsilon=eps,target_delta=P.DELTA,epochs=rounds*EPOCHS,**common)
                self._sigma_cache[cache_key]=float(self.opt.noise_multiplier)
        self.sigma=float(self.opt.noise_multiplier)
        self.loss=nn.BCEWithLogitsLoss()

    def train(self,state):
        self.model._module.load_state_dict(state)
        self.model.train()
        for _ in range(EPOCHS):
            for xb,yb in self.loader:
                self.opt.zero_grad()
                out=self.model(xb).squeeze(1)
                # Keep the accountant/noise step on an empty Poisson batch.
                loss=self.loss(out,yb) if len(yb) else out.sum()
                loss.backward()
                self.opt.step()
        return clone_state(self.model._module)

    def spent(self):
        return None if self.eps is None else float(self.engine.get_epsilon(P.DELTA))


def evaluate(model,data,sites,main):
    from sklearn.metrics import roc_auc_score
    per={};probs=[];truths=[]
    model.eval()
    for s in sites:
        m=site_metrics(model,*data[s]["test"])
        probs.append(m.pop("_prob"));truths.append(m.pop("_truth"));per[s]=m
    f1=[per[s]["f1"] for s in sites]; auc=[per[s]["auc"] for s in sites if np.isfinite(per[s]["auc"])]
    bal=[per[s]["bal_acc"] for s in main if np.isfinite(per[s]["bal_acc"])]
    yt=np.concatenate(truths); yp=np.concatenate(probs)
    return per,{"worst_site_f1":min(f1),"mean_f1":float(np.mean(f1)),
                "worst_site_auc":min(auc) if auc else None,
                "pooled_auc":float(roc_auc_score(yt,yp)) if len(np.unique(yt))==2 else None,
                "macro_auc":float(np.mean(auc)) if auc else None,
                "worst_site_f1_main":min(per[s]["f1"] for s in main),
                "worst_site_bal_acc_main":min(bal) if len(bal)==len(main) else None}


def profile(a,sites,mixes):
    if a.profile=="pilot": rounds=12; seeds=[11]; draws=1; mix_names=["R1"]; variants=["both"]; emas=[False,True]
    elif a.profile=="standard":rounds=50;seeds=list(P.SEED_EVAL);draws=1;mix_names=list(mixes);variants=list(P.VARIANTS);emas=[False,True]
    else:rounds=50;seeds=[11,22,33,44,55];draws=3;mix_names=list(mixes);variants=list(P.VARIANTS);emas=[False,True]
    if a.stage in ("e3","e5"):
        # Prespecified combined+EMA sensitivity candidate, not selected from evaluation.
        variants=["both"];emas=[True]
    attack_sites=list(sites)
    # CDC standard is a prespecified sensitivity benchmark, not all-client
    # coverage. Full profile runs both attacks against every client.
    if a.stage=="e5" and a.profile=="standard":
        skew=sites[int(np.argmax(mixes["R3"]))]
        attack_sites=[sites[0] if sites[0]!=skew else sites[1],skew]
        seeds=[11,22]
    return {"rounds":rounds,"eval_seeds":seeds,"draws":draws,"mix_names":mix_names,
            "variants":variants,"emas":emas,"cal_seeds":list(P.SEED_CAL),"dev_seeds":list(P.SEED_DEV),
            "burn_in":2 if a.profile=="pilot" else 10,
            "attacks":[["none","none"]]+[[atk,s] for atk in P.ATTACKS for s in attack_sites],
            "dp_conditions":DP_CONDITIONS,"reference_seeds":{"calibration":701,"development":711,"evaluation":301}}


class Experiment:
    def __init__(self,a,frame,features,sites,mixes,sick,name,meta,config,versions):
        self.a=a;self.frame=frame;self.features=features;self.sites=sites;self.mixes=mixes;self.sick=sick
        self.name=name;self.conf=config;self.kind="mlp" if a.stage=="e3" else "logreg"
        self.main=[s for s in sites if s!="switzerland"];self.main_idx=[sites.index(s) for s in self.main]
        self.p=Path(a.out)/f"{a.stage}_{name}_{a.profile}";self.p.mkdir(parents=True,exist_ok=True)
        self.data=tensors(frame,features,sites)
        source_paths=[Path(__file__),Path(P.__file__),Path(C.__file__),Path(A.__file__),
                      ROOT/"baselines"/"attacks.py",ROOT/"baselines"/"fl_common.py",ROOT/"baselines"/"dp_pilot.py"]
        self.manifest={"stage":a.stage,"profile":a.profile,"dataset":meta,"model":self.kind,
            "config":config,"versions":dict(versions),"source_hashes":{str(p.relative_to(ROOT)):P.file_hash(p) for p in source_paths},
            "settings":{"lr":LR,"batch":BATCH,"epochs":EPOCHS,"clip":CLIP,"delta":P.DELTA,"accountant":"rdp","poisson":True,
                        "recall_tolerance":P.RECALL_TOL,"threads":a.threads,"ema_beta":.8},
            "privacy_note":"Experimental per-run accountants only. Clip-only has no DP guarantee. Distinct noise streams; private seed records excluded from evidence. Repeated releases compose; prior experiments, reference preprocessing and secure RNG are not certified here.",
            "selection_rule":"Fit clean baseline trajectories, choose k on development baseline score replay against baseline recall, then validate actual candidate on development. Freeze before evaluation; no evaluation tuning. Report matched only if actual dev and paired evaluation recall gaps <= 0.05.",
            "evaluation_note":"Independent trajectories and reference draw seeds, not independent private patient populations. Exploratory only; do not rewrite Gate 2 or use confirmatory seeds."}
        P.fixed_manifest(self.p/"manifest.json",self.manifest)
        self.manifest_hash=P.digest(self.manifest)
        self.refs={};self.selection={};self.expected=set();self.started=time.time()
        self.completed=0

    def ref(self,phase,mix,draw):
        key=(phase,mix,draw)
        if key not in self.refs:
            sd=self.conf["reference_seeds"]["development" if phase=="dev_validation" else phase]
            ix=P.exact_draw(self.frame,self.sites,self.mixes[mix],self.sick,sd,draw)
            p=self.frame.loc[ix]
            rh=P.digest(ix.tolist())
            self.refs[key]=((torch.tensor(p[self.features].to_numpy(dtype=np.float32)),torch.tensor(p.y.to_numpy(dtype=np.float32))),
                {"phase":phase,"mix":mix,"draw":draw,"seed":sd,"sick":int(p.y.sum()),"size":len(p),
                 "reference_hash":rh,"site_counts":json.dumps(p.site.value_counts().to_dict(),sort_keys=True)})
        return self.refs[key]

    def run(self,phase,mix,draw,seed,dp,family,method,attack,attacker,cal=None,ema=False):
        ref,ref_info=self.ref(phase,mix,draw)
        cfg={"stage":self.a.stage,"profile":self.a.profile,"phase":phase,"dataset":self.name,
             "model":self.kind,"mix":mix,"draw":draw,"reference_hash":ref_info["reference_hash"],
             "seed":seed,"dp":dp,"family":family,"method":method,"variant":None if cal is None else cal.variant,
             "ema":bool(ema),"k":None if cal is None else float(cal.k),"attack":attack,"attacker":attacker,
             "rounds":self.conf["rounds"]}
        unique=P.digest({"manifest":self.manifest_hash,"cfg":cfg,"cal":None if cal is None else P.cal_dict(cal)})
        rid=f"{self.a.stage}-{phase}-{unique[:24]}"
        self.expected.add(rid)
        path=self.p/"runs"/(rid+".json")
        if path.exists():
            obj=P.load_json(path)
            if obj["run"]["run_id"]!=rid:raise RuntimeError("Invalid cached run identity")
            self.completed+=1
            return obj
        # Reserve an attempt even if training crashes. Distinct experimental noise
        # per run/client; do not export actual seeds in evidence.
        aid=rid+"-"+secrets.token_hex(6)
        seeds={s:secrets.randbits(62) for s in self.sites}
        attempt=self.p/"attempts"/(aid+".json")
        P.atomic_json(self.p/"private_noise_seeds"/(aid+".json"),seeds)
        eps=DP_CONDITIONS[dp]
        ledger=[{"attempt_id":aid,"run_id":rid,"phase":phase,"dp":dp,"site":s,"honest":s!=attacker,
                 "nominal_epsilon":eps if s!=attacker else None,"nominal_delta":P.DELTA if eps is not None and s!=attacker else None,
                 "status":"started","epsilon_spent":None,"note":"Attempt reservation; clip has no finite guarantee."} for s in self.sites]
        P.atomic_json(attempt,ledger)
        t0=time.time(); model=model_for(len(self.features),self.kind,seed)
        clients={}
        # Pair initial model and local sampling seeds across methods. Noise is
        # independent between released runs rather than shared across methods.
        torch.manual_seed(P.seed_int("run",seed,draw,mix,phase))
        sizes=np.array([len(self.data[s]["train"][0]) for s in self.sites],dtype=float)
        for i,s in enumerate(self.sites):
            X,y=self.data[s]["train"]
            if attack=="A1" and s==attacker:y=label_flip(y)
            clients[s]=PrivateClient(X,y,len(self.features),self.kind,eps,P.seed_int(seed,draw,mix,i),seeds[s],self.conf["rounds"])
        Xr,yr=ref; loss_model=model_for(len(self.features),self.kind,seed)
        X64=Xr.numpy().astype(np.float64); y64=yr.numpy().astype(np.float64)
        sm=C.Smoother(.8) if ema else None
        sig=np.array([clients[s].sigma for s in self.sites]); tau=None if cal is None else cal.threshold(sig)
        weights=[]; raw_scores=[]; valids=[]; noops=0; invalid_rounds=0
        who=None if attacker=="none" else self.sites.index(attacker)
        for r in range(self.conf["rounds"]):
            state=clone_state(model);g=flatten(state)
            delta=np.stack([flatten(clients[s].train(state))-g for s in self.sites])
            if attack=="A2":delta=sign_reverse(delta,who)
            vector_valid=np.isfinite(delta).all(axis=1)&np.isfinite(np.linalg.norm(delta,axis=1))
            root=None; scores=np.full(len(self.sites),np.nan); valid=vector_valid.copy()
            if family=="fltrust":
                rt=model_for(len(self.features),self.kind,seed);rt.load_state_dict(state)
                train_local(rt,Xr,yr,EPOCHS,LR,BATCH,P.seed_int(seed,draw,mix,r,"root"))
                root=flatten(clone_state(rt))-g
                scores=C.cosine_scores(delta,root)
                valid &= (np.linalg.norm(delta,axis=1)>C.NORM_EPS)
                if not np.isfinite(root).all() or not np.isfinite(np.linalg.norm(root)) or np.linalg.norm(root)<=C.NORM_EPS:valid[:]=False
            elif family=="zeno":
                def ref_loss(v):
                    if self.kind=="logreg":
                        z=X64@v[:-1]+v[-1]
                        return float(np.mean(np.logaddexp(0.,z)-y64*z))
                    loss_model.load_state_dict(unflatten(v,state));loss_model.eval()
                    with torch.no_grad():return float(nn.functional.binary_cross_entropy_with_logits(loss_model(Xr).squeeze(1),yr))
                scores=C.zeno_scores(g,delta,ref_loss,rho=C.ZENO_RHO,lr=LR)
                valid &= np.isfinite(scores)
            if not valid.all():invalid_rounds+=1
            if cal is not None:
                current=np.where(valid,scores,np.nan)
                use=sm(current) if sm else current
                res=C.aggregate_result(delta,use,tau,root,mode=family)
            else:
                # Keep original baseline formula; do not quietly alter it on invalid input.
                if not vector_valid.all():raise FloatingPointError("Nonfinite client update in baseline")
                if family=="fltrust":
                    if not np.isfinite(root).all():raise FloatingPointError("Nonfinite baseline root")
                    res=A.fltrust(delta,root)
                elif family=="zeno":
                    if not np.isfinite(scores).all():raise FloatingPointError("Nonfinite Zeno baseline scores")
                    res=A.zeno(delta,ref_loss,g,b=1,rho=C.ZENO_RHO,lr=LR)
                elif family=="fedavg":res=A.fedavg(delta,sizes)
                elif family=="median":res=A.coord_median(delta)
                else:raise ValueError(family)
            if not np.isfinite(res.delta).all():raise FloatingPointError("Nonfinite aggregate")
            if res.weights is not None:
                ww=np.asarray(res.weights)
                if not np.isfinite(ww).all() or (ww<0).any() or not (np.isclose(ww.sum(),1) or np.isclose(ww.sum(),0)):raise ValueError("Bad aggregation weights")
                weights.append(ww.copy())
            if not np.any(res.delta):noops+=1
            model.load_state_dict(unflatten(g+res.delta,state))
            if phase in ("calibration","development"):
                raw_scores.append(scores.copy());valids.append(valid.copy())
        # Baseline controls without rejection are explicitly N/A, including FedAvg.
        mask=None if family in ("median","fedavg") else A.rejected(np.stack(weights))
        met={"frr_all_sites":None,"frr_main_sites":None,"malicious_recall":None}
        if mask is not None:met=P.rejection_stats(mask,who,self.main_idx)
        per,summ=evaluate(model,self.data,self.sites,self.main) if phase=="evaluation" else ({},{})
        spent={s:clients[s].spent() for s in self.sites}
        honest=[spent[s] for s in self.sites if s!=attacker and spent[s] is not None]
        maxeps=max(honest) if honest else None
        eps_ok=None if eps is None else bool(len(honest)==len(self.sites)-(who is not None) and all(np.isfinite(v) and v<=eps+1e-6 for v in honest))
        row={"run_id":rid,**cfg,**met,**summ,"no_update_rounds":noops,"invalid_rounds":invalid_rounds,
             "honest_max_epsilon":maxeps,"honest_epsilon_ok":eps_ok,"runtime_s":round(time.time()-t0,3)}
        sr=[]
        for i,s in enumerate(self.sites):
            base={k:row[k] for k in ["run_id","stage","phase","dataset","model","mix","draw","seed","dp","family","method","attack","attacker"]}
            sr.append({**base,"site":s,"role":"test" if phase=="evaluation" else "not_evaluated",
                       "n_train":int(sizes[i]),"sigma":float(sig[i]),"epsilon_spent":spent[s],"honest":s!=attacker,
                       "rejection_rate":None if mask is None else float(mask[:,i].mean()),
                       "attenuation":None if not weights else float(np.mean([A.attenuation(w,sizes)[i] for w in weights])),
                       **per.get(s,{})})
        out={"run":row,"sites":sr}
        if phase in ("calibration","development"):out["trace"]={"scores":raw_scores,"valid":valids,"sigma":sig,"attacker_index":who}
        P.atomic_json(path,out)
        for r in ledger:
            r["status"]="completed";r["epsilon_spent"]=spent[r["site"]] if r["honest"] else None
        P.atomic_json(attempt,ledger)
        self.completed+=1
        print(f"PASS {rid} {mix} {dp} {family}/{method} {attack}:{attacker} ({row['runtime_s']:.1f}s)",flush=True)
        return P.load_json(path)

    def collect(self):
        rows=[];site_rows=[]
        for path in sorted((self.p/"runs").glob("*.json")):
            obj=P.load_json(path);rows.append(obj["run"]);site_rows.extend(obj["sites"])
        P.atomic_csv(self.p/"runs.csv",rows,RUN_COLS)
        P.atomic_csv(self.p/"per_site.csv",site_rows,SITE_COLS)
        P.atomic_csv(self.p/"reference_manifest.csv",[v[1] for v in self.refs.values()],REF_COLS)
        P.atomic_csv(self.p/"selection.csv",list(self.selection.values()),SEL_COLS)
        P.atomic_csv(self.p/"comparisons.csv",P.paired_summary(rows,self.selection),COMP_COLS)
        ledger=[r for path in sorted((self.p/"attempts").glob("*.json")) for r in P.load_json(path)]
        P.atomic_csv(self.p/"privacy_ledger.csv",ledger,PRIV_COLS)
        # Conservative nominal composition within this stage only; any clip-only
        # attempt means there is no finite combined guarantee. No real privacy
        # claim about earlier stages or publication of nonsecure RNG experiments.
        composition={}
        for s in self.sites:
            ll=[r for r in ledger if r["site"]==s and r["honest"]]
            clip=any(r["dp"]=="clip" for r in ll)
            composition[s]={"attempts":len(ll),"clip_only_present":clip,
                            "nominal_eps4_sum":sum(r["nominal_epsilon"] or 0 for r in ll),
                            "nominal_eps4_delta_sum":sum(r["nominal_delta"] or 0 for r in ll),
                            "joint_finite_guarantee_claimed":False}
        P.atomic_json(self.p/"accounting_summary.json",composition)
        row_ids={r["run_id"] for r in rows};bad=[r["run_id"] for r in rows if r["dp"]=="eps4" and r["honest_epsilon_ok"] is not True]
        return rows, row_ids, bad

    def execute(self):
        try:
            self._execute()
            rows,ids,bad=self.collect()
            eval_rows=[r for r in rows if r["phase"]=="evaluation"]
            comparisons=P.paired_summary(rows,self.selection)
            planned_counts=planned(self.conf)
            phase_counts={phase:sum(r["phase"]==phase for r in rows) for phase in planned_counts}
            expected_comparisons=len(self.conf["mix_names"])*len(DP_CONDITIONS)*len(P.FAMILIES)*len(self.conf["variants"])*len(self.conf["emas"])
            ok=(self.expected==ids and phase_counts==planned_counts and len(comparisons)==expected_comparisons and not bad)
            summary={"stage":self.a.stage,"profile":self.a.profile,"dataset":self.name,"model":self.kind,
                     "run_count":len(ids),"expected_count":len(self.expected),
                     "eval_count":len(eval_rows),"phase_counts":phase_counts,"planned_phase_counts":planned_counts,
                     "eps4_accountant_failures":bad,
                     "comparison_count":len(comparisons),"expected_comparisons":expected_comparisons,"matched_comparisons":sum(c["matched_comparison"] for c in comparisons),
                     "complete":ok,"elapsed_s":round(time.time()-self.started,1),
                     "note":"Execution complete does not imply research hypothesis or privacy guarantee passed; unmatched comparisons remain reported."}
            P.atomic_json(self.p/"completion.json",summary);print(json.dumps(summary,indent=2),flush=True)
            if not ok:raise RuntimeError("Research execution incomplete or privacy-accountant failure")
        except BaseException:
            self.collect()
            raise

    def _execute(self):
        conf=self.conf; dp_names=list(DP_CONDITIONS); attacked=conf["attacks"][1:]
        # Calibrate independently by architecture, family and reference mix using
        # clean baseline trajectories under both clipping and actual eps4.
        fits={}; dev={}
        for mix in conf["mix_names"]:
            for fam in P.FAMILIES:
                clean=[]
                for seed in conf["cal_seeds"]:
                    for dp in dp_names:
                        obj=self.run("calibration",mix,0,seed,dp,fam,"baseline","none","none")
                        clean.append(obj["trace"])
                for var in conf["variants"]:
                    for ema in conf["emas"]:
                        method=var+("_ema" if ema else "_raw")
                        cal,info=P.fit_clean(clean,var,ema,conf["burn_in"])
                        fits[(mix,fam,method)]=(cal,info,ema)
                for dp in dp_names:
                    rr=[self.run("development",mix,0,seed,dp,fam,"baseline",atk,who)
                        for seed in conf["dev_seeds"] for atk,who in attacked]
                    target=float(np.mean([r["run"]["malicious_recall"] for r in rr]))
                    dev[(mix,dp,fam)]=target
                    for (mm,ff,method),(clean_cal,info,ema) in list(fits.items()):
                        if mm!=mix or ff!=fam:continue
                        cal=copy.deepcopy(clean_cal)
                        k,proxy,proxy_frr,match=P.choose_k(cal,[r["trace"] for r in rr],ema,target)
                        cal.k=k
                        rec={"mix":mix,"dp":dp,"family":fam,"method":method,"variant":cal.variant,"ema":ema,
                             "k":k,"clean_fit_k":float(clean_cal.k),**info,"baseline_dev_recall":target,
                             "proxy_recall":proxy,"proxy_frr":proxy_frr,"proxy_match":match}
                        # No iterative search on evaluation. Actual development
                        # validation is a separate run on the selected threshold.
                        actual=[self.run("dev_validation",mix,0,seed,dp,fam,method,atk,who,cal,ema)
                                for seed in conf["dev_seeds"] for atk,who in attacked]
                        recall=float(np.mean([x["run"]["malicious_recall"] for x in actual]))
                        rec.update({"dev_actual_recall":recall,
                                    "dev_actual_frr":float(np.mean([x["run"]["frr_all_sites"] for x in actual])),
                                    "dev_actual_match":abs(recall-target)<=P.RECALL_TOL})
                        self.selection[(mix,dp,fam,method)]=rec
        frozen=[]
        for key,rec in self.selection.items():
            mix,dp,fam,method=key
            c=copy.deepcopy(fits[(mix,fam,method)][0]);c.k=rec["k"]
            frozen.append({**rec,"calibration":P.cal_dict(c)})
        P.fixed_manifest(self.p/"frozen_selection.json",frozen)
        self.collect()
        # Matched FedAvg & median controls prior to corrected evaluation (T27
        # evidence for E4). No rejection metrics are invented for them.
        for mix in conf["mix_names"]:
            for dp in dp_names:
                for draw in range(conf["draws"]):
                    for seed in conf["eval_seeds"]:
                        for atk,who in conf["attacks"]:
                            for fam in ("fedavg","median",*P.FAMILIES):
                                self.run("evaluation",mix,draw,seed,dp,fam,"baseline",atk,who)
                            for fam in P.FAMILIES:
                                for (mm,dd,ff,method),rec in self.selection.items():
                                    if (mm,dd,ff)!=(mix,dp,fam):continue
                                    c=copy.deepcopy(fits[(mix,fam,method)][0]);c.k=rec["k"]
                                    self.run("evaluation",mix,draw,seed,dp,fam,method,atk,who,c,rec["ema"])
                        self.collect()


def planned(conf):
    m=len(conf["mix_names"]); d=len(DP_CONDITIONS); f=len(P.FAMILIES)
    v=len(conf["variants"])*len(conf["emas"]); attacks=len(conf["attacks"])-1
    return {"calibration":m*d*f*len(conf["cal_seeds"]),
            "development":m*d*f*len(conf["dev_seeds"])*attacks,
            "dev_validation":m*d*f*v*len(conf["dev_seeds"])*attacks,
            "evaluation":m*d*conf["draws"]*len(conf["eval_seeds"])*(attacks+1)*(4+f*v)}


def main():
    a=args()
    # Schema and reference feasibility before importing heavy libraries.
    f,features,sites,mixes,sick,name,meta=load_dataset(a)
    conf=profile(a,sites,mixes)
    for phase,refseed in conf["reference_seeds"].items():
        for mix in conf["mix_names"]:
            for draw in range(conf["draws"] if phase=="evaluation" else 1):
                P.exact_draw(f,sites,mixes[mix],sick,refseed,draw)
    v=backend();torch.set_num_threads(a.threads)
    counts=planned(conf)
    print(json.dumps(P.jsonable({"stage":a.stage,"profile":a.profile,"dataset":name,
                                 "sites":sites,"features":features,"matched_sick":sick,
                                 "planned_runs":counts,"total":sum(counts.values()),"dependencies":dict(v)}),indent=2),flush=True)
    if a.check:
        print("PREFLIGHT PASSED: schema, reference draws and dependencies. No training executed.")
        return
    Experiment(a,f,features,sites,mixes,sick,name,meta,conf,v).execute()


if __name__=="__main__":
    main()
