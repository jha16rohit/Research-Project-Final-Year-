"""Check completed research stage evidence and create a safe-to-share summary ZIP.
Does not include individual records, raw per-round scores, private RNG seeds,
or model weights. Does not certify formal privacy or success of a hypothesis.
"""
from pathlib import Path
import argparse
import json
from zipfile import ZipFile, ZIP_DEFLATED
import numpy as np
import pandas as pd
from baselines.Failure_Correction import research_protocol as P
from baselines.Failure_Correction import run_research as R

ROOT=Path(__file__).resolve().parents[2]
REQUIRED=["manifest.json","frozen_selection.json","completion.json","runs.csv","per_site.csv",
          "reference_manifest.csv","selection.csv","comparisons.csv","privacy_ledger.csv","accounting_summary.json"]

def audit(folder):
    for f in REQUIRED:
        if not (folder/f).is_file():raise ValueError(f"Missing {f}")
    meta=P.load_json(folder/"manifest.json");c=P.load_json(folder/"completion.json")
    r=pd.read_csv(folder/"runs.csv");s=pd.read_csv(folder/"per_site.csv")
    comp=pd.read_csv(folder/"comparisons.csv");sel=pd.read_csv(folder/"selection.csv")
    ledger=pd.read_csv(folder/"privacy_ledger.csv");refs=pd.read_csv(folder/"reference_manifest.csv")
    planned=R.planned(meta["config"]);site_count=len(meta["dataset"]["sites"])
    assert c["complete"] is True,"Stage not completed"
    assert len(r)==sum(planned.values())==c["run_count"]==c["expected_count"],"Run count mismatch"
    assert r.run_id.is_unique,"Duplicate run IDs"
    assert r.phase.value_counts().to_dict()==planned,"Stage phase counts mismatch"
    assert len(s)==len(r)*site_count and not s.duplicated(["run_id","site"]).any(),"Per-site coverage mismatch"
    assert set(s.run_id)==set(r.run_id),"Site rows lack run IDs"
    assert (s.groupby("run_id").size()==site_count).all(),"Incomplete per-site rows"
    assert set(s.site)==set(meta["dataset"]["sites"]),"Unexpected site"
    eps=r[r.dp=="eps4"]
    assert len(eps)>0 and eps.honest_epsilon_ok.astype(str).str.lower().eq("true").all(),"Honest epsilon check failed"
    assert np.isfinite(eps.honest_max_epsilon).all() and (eps.honest_max_epsilon<=4.000001).all(),"Honest epsilon exceeds target"
    assert not c["eps4_accountant_failures"],"Stored accountant failure"
    control=r[r.family.isin(["fedavg","median"])]
    assert control[["frr_all_sites","frr_main_sites","malicious_recall"]].isna().all().all(),"Control rejection metrics invented"
    assert r.loc[r.attack=="none","malicious_recall"].isna().all(),"Clean malicious recall should be unavailable"
    ev=r[r.phase=="evaluation"]
    assert np.isfinite(ev["worst_site_f1"]).all(),"Missing evaluation utility"
    assert np.isfinite(ev["pooled_auc"]).all(),"Missing pooled AUC"
    assert len(comp)==c["expected_comparisons"]==c["comparison_count"],"Comparison coverage mismatch"
    matches=comp.matched_comparison.astype(str).str.lower().eq("true")
    assert (comp.loc[matches,"recall_gap"].abs()<=P.RECALL_TOL+1e-12).all(),"Mislabelled matched recall"
    assert comp.loc[matches,"dev_actual_match"].astype(str).str.lower().eq("true").all(),"Missing actual dev match"
    assert len(sel)==len(P.load_json(folder/"frozen_selection.json"))==len(comp),"Selection coverage mismatch"
    refset=set(zip(refs.phase,refs.mix,refs.draw,refs.reference_hash))
    assert all((row.phase,row.mix,row.draw,row.reference_hash) in refset for row in r.itertuples()),"Run reference identity absent"
    assert set(r.run_id)<=set(ledger[ledger.status=="completed"].run_id),"Completed run ledger coverage missing"
    return {"stage":c["stage"],"profile":c["profile"],"dataset":c["dataset"],"runs":len(r),
            "evaluation_runs":len(ev),"matched_comparisons":int(matches.sum()),"comparisons":len(comp),
            "honest_epsilon_max":float(eps.honest_max_epsilon.max()),
            "status":"EXECUTION_VERIFIED","note":"A negative/unmatched research result is not a failed execution. Report it honestly."}

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out",type=Path,default=ROOT/"data"/"results_correction")
    ap.add_argument("--profile",choices=["standard","full"],default="standard")
    ap.add_argument("--stage",choices=["t18","t19","e3","e5","all"],default="all")
    ap.add_argument("--zip",type=Path,default=ROOT/"T18_T19_T20_Research_Evidence.zip")
    a=ap.parse_args()
    names={"t18":["t18_heart_pilot"],"t19":[f"t19_heart_{a.profile}"],
           "e3":[f"e3_heart_{a.profile}"],"e5":[f"e5_cdc_alpha_1_{a.profile}",f"e5_cdc_alpha_0.3_{a.profile}"]}
    selected=sum(names.values(),[]) if a.stage=="all" else names[a.stage]
    report=[];ok=[]
    for name in selected:
        folder=a.out/name
        try:
            result=audit(folder);report.append(result);ok.append(folder)
            print("VERIFIED:",name,result["runs"],"runs",flush=True)
        except (AssertionError,ValueError,KeyError,FileNotFoundError) as e:
            report.append({"folder":name,"status":"INCOMPLETE","reason":str(e)})
            print("INCOMPLETE:",name,str(e),flush=True)
    if not ok:raise SystemExit("No completed stage evidence; no ZIP created.")
    # Never overwrite existing evidence bundles unless user deliberately chooses a new name.
    if a.zip.exists():raise SystemExit(f"Evidence zip already exists: {a.zip}. Use --zip with a new name.")
    a.zip.parent.mkdir(parents=True,exist_ok=True)
    with ZipFile(a.zip,"x",compression=ZIP_DEFLATED) as z:
        for folder in ok:
            for f in REQUIRED:z.write(folder/f,f"{folder.name}/{f}")
        z.writestr("verification_summary.json",json.dumps(P.jsonable(report),indent=2))
    print(json.dumps(P.jsonable(report),indent=2));print("Evidence ZIP:",a.zip)
    if len(ok)!=len(selected):raise SystemExit("Partial evidence only; remaining stages incomplete.")
if __name__=="__main__":main()
