"""Protocol tests only; these do not execute actual Torch/Opacus training."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import numpy as np
import pandas as pd
from baselines.Failure_Correction import research_protocol as P
from baselines.Failure_Correction import run_research as R
from baselines.Failure_Correction.correction import Calibration

def main():
    n=0
    def check(ok,label):
        nonlocal n
        assert ok,label
        n+=1;print("PASS:",label)
    rng=np.random.default_rng(0)
    heart=pd.DataFrame([(s,"reference_pool",c) for s in R.HEART_SITES for c in (0,1) for i in range(30)],columns=["site","split","y"])
    for mix,counts in R.HEART_MIX.items():
        ix=P.exact_draw(heart,R.HEART_SITES,counts,16,301,0)
        check((heart.loc[ix].site.value_counts().reindex(R.HEART_SITES).to_numpy()==counts).all() and heart.loc[ix].y.sum()==16,
              "exact reference counts and prevalence "+mix)
        check(np.array_equal(ix,P.exact_draw(heart,R.HEART_SITES,counts,16,301,0)),"deterministic reference draw "+mix)
    check(P.digest(P.exact_draw(heart,R.HEART_SITES,R.HEART_MIX["R1"],16,701,0))!=P.digest(P.exact_draw(heart,R.HEART_SITES,R.HEART_MIX["R1"],16,301,0)),"stage reference seeds differ")
    tr=[]
    for sig in [np.zeros(4),np.arange(1.,5.)]:
        raw=rng.normal(.2,.1,(12,4));valid=np.ones_like(raw,dtype=bool);valid[4,0]=False
        tr.append({"scores":raw,"valid":valid,"sigma":sig,"attacker_index":None})
    c,info=P.fit_clean(tr,"both",True,2)
    check(info["excluded_rows"]==2 and info["calibration_rows"]==18,"invalid rows explicitly excluded after chronological EMA")
    check(np.isfinite(c.threshold(np.arange(1.,5.))).all(),"noise-aware calibration finite")
    attacks=[]
    for a in range(4):
        raw=rng.normal(.2,.1,(12,4));raw[:,a]-=.6
        attacks.append({"scores":raw,"valid":np.ones_like(raw,dtype=bool),"sigma":np.arange(1.,5.),"attacker_index":a})
    k,rec,fr,matched=P.choose_k(c,attacks,True,.75)
    check(np.isfinite(k) and 0<=rec<=1 and 0<=fr<=1 and matched==(abs(rec-.75)<=P.RECALL_TOL),"dev proxy candidate truthfully labels recall matching")
    c0=Calibration("original",np.zeros(4),0.,1.,1.,0.,0.)
    check(P.choose_k(c0,attacks,False,.75)[0]==0,"zero-threshold original does not tune k")
    metric=P.rejection_stats([[False,True,True,False]],1,[0,1,3])
    check(metric["frr_all_sites"]==1/3 and metric["frr_main_sites"]==0 and metric["malicious_recall"]==1,"main FRR excludes Swiss and attacker")
    with TemporaryDirectory() as td:
        f=Path(td)/"manifest.json";P.fixed_manifest(f,{"a":1});P.fixed_manifest(f,{"a":1})
        try:P.fixed_manifest(f,{"a":2})
        except RuntimeError:check(True,"resume refuses changed manifest")
        else:raise AssertionError("changed manifest accepted")
        P.atomic_json(Path(td)/"nan.json",{"value":float("nan")})
        check(P.load_json(Path(td)/"nan.json")["value"] is None,"JSON stores unavailable as null")
    # Validate exact alpha partition parameters on a MOCK 10k cohort.
    rng=np.random.default_rng(42)
    df=pd.DataFrame({"split":sum([[s]*n for s,n in P.ROLE_COUNTS.items()],[]),"y":rng.binomial(1,.15,10000)})
    hashes=[]
    for alpha in [1.,.3]:
        f,sites,mixes,sick,meta=P.dirichlet_partition(df,alpha)
        hashes.append(meta["assignment_hash"])
        check(f.split.equals(df.split) and f.y.equals(df.y),"CDC role/label preservation alpha "+str(alpha))
        check(len(sites)==10 and meta["alpha"]==alpha,"CDC exact requested alpha "+str(alpha))
        for mix,counts in mixes.items():
            P.exact_draw(f,sites,counts,sick,301,0)
        check(True,"CDC matched prevalence reference draws alpha "+str(alpha))
    check(hashes[0]!=hashes[1],"CDC alpha partitions distinct")
    # Use the last mock partition as a stand-in for a prepared alpha file.
    frozen=f.copy();frozen["client"]=frozen.site;frozen["row_id"]=np.arange(len(frozen))
    for mix,col in (("R1","R1_balanced"),("R3","R3_skewed")):
        frozen[col]=False
        frozen.loc[P.exact_draw(frozen,sites,mixes[mix],sick,301,0),col]=True
    kept,site_order,ref_mixes,sick2,meta=P.frozen_cdc_partition(frozen,.3)
    check(kept.client.equals(frozen.client) and kept.site.equals(frozen.site) and kept.split.equals(frozen.split),
          "frozen CDC client and role assignments unchanged")
    check(kept.row_id.equals(frozen.row_id) and kept.y.equals(frozen.y),"frozen CDC row IDs and labels unchanged")
    check(ref_mixes==mixes and site_order==sites,"frozen CDC reference design reused")
    check(meta["alpha_declared"]==.3 and "no Dirichlet resampling" in meta["mode"],"frozen CDC reports declared alpha without resampling")
    bad=frozen.copy();bad.loc[bad.index[0],"row_id"]=bad.loc[bad.index[1],"row_id"]
    try:P.frozen_cdc_partition(bad,.3)
    except ValueError:check(True,"duplicate row ID rejected")
    else:raise AssertionError("duplicate row ID accepted")
    with TemporaryDirectory() as td:
        path=Path(td)/"cdc_alpha0p3_ready.csv"
        frozen["BMI"]=np.linspace(19,35,len(frozen));frozen.to_csv(path,index=False)
        a=SimpleNamespace(stage="e5",cdc_source=path,cdc_features=["BMI"],cdc_feature_json=None,
                          cdc_label="y",cdc_split="split",cdc_alpha=.3,cdc_partition_seed=2026,
                          cdc_frozen_partition=True,cdc_client="client",cdc_already_scaled=False)
        loaded,feats,_,_,_,label,metadata=R.load_dataset(a)
        check(loaded.client.equals(frozen.client) and label=="cdc_alpha_0.3" and feats==["BMI"],
              "actual loader reuses frozen CDC source")
        check(abs(loaded.loc[loaded.split=="reference_pool","BMI"].mean())<1e-9,
              "CDC scaling fits reference pool only")
        a.cdc_frozen_partition=False
        try:R.load_dataset(a)
        except ValueError:check(True,"prepared alpha file cannot be accidentally repartitioned")
        else:raise AssertionError("prepared partition was silently resampled")
    a=SimpleNamespace(profile="pilot",stage="t18")
    conf=R.profile(a,R.HEART_SITES,R.HEART_MIX)
    check(sum(R.planned(conf).values())==248,"T18 expected run count")
    a=SimpleNamespace(profile="standard",stage="e5")
    conf=R.profile(a,sites,mixes)
    check(len(conf["attacks"])==5 and conf["eval_seeds"]==[11,22],"prespecified CDC standard scope")
    base={"phase":"evaluation","mix":"R1","dp":"eps4","family":"fltrust","attack":"A1","attacker":"hungary",
          "seed":11,"draw":0,"reference_hash":"same","frr_all_sites":.2,"frr_main_sites":.3,"worst_site_f1":.7}
    b={**base,"method":"baseline","malicious_recall":.8}
    x={**base,"method":"both_ema","malicious_recall":.6}
    sel={("R1","eps4","fltrust","both_ema"):{"dev_actual_match":True}}
    comp=P.paired_summary([b,x],sel)
    check(len(comp)==1 and not comp[0]["matched_comparison"],"unmatched real recall gap never labeled matched")
    x["malicious_recall"]=.78
    check(P.paired_summary([b,x],sel)[0]["matched_comparison"],"match requires both development and paired evaluation")
    check(P.paired_summary([b,{**x,"reference_hash":"different"}],sel)==[],"pair mismatch rejected")
    # Exercise full pilot orchestration with mock run records only. This
    # verifies scheduling/freeze sequence, not training or efficacy.
    class MockRun(R.Experiment):
        def __init__(self,path):
            self.p=Path(path);self.conf=R.profile(SimpleNamespace(profile="pilot",stage="t18"),R.HEART_SITES,R.HEART_MIX)
            self.selection={};self.calls=[]
        def run(self,phase,mix,draw,seed,dp,family,method,attack,attacker,cal=None,ema=False):
            if phase=="evaluation":assert (self.p/"frozen_selection.json").exists()
            self.calls.append((phase,mix,draw,seed,dp,family,method,attack,attacker))
            z=np.random.default_rng(P.seed_int(phase,seed,dp,family,method,attacker)).normal(.2,.15,(12,4))
            i=None if attacker=="none" else R.HEART_SITES.index(attacker)
            if i is not None:z[:,i]-=.5
            return {"run":{"malicious_recall":.75 if i is not None else None,"frr_all_sites":.1},
                    "trace":{"scores":z,"valid":np.ones_like(z,dtype=bool),"sigma":np.zeros(4) if dp=="clip" else np.arange(1.,5.),"attacker_index":i}}
        def collect(self):pass
    with TemporaryDirectory() as td:
        m=MockRun(td);m._execute()
        check(len(m.calls)==sum(R.planned(m.conf).values())==len(set(m.calls)),"mock orchestration schedules exact distinct pilot runs")
        check(len(P.load_json(m.p/"frozen_selection.json"))==8,"all selections frozen before evaluation")
    print(f"{n} protocol checks passed (no FL training).")
if __name__=="__main__":main()
