"""Build a dataset-only Parquet release; never copy the whole private checkout."""
from __future__ import annotations
import argparse
import gzip
import hashlib
import json
from pathlib import Path, PurePosixPath
import subprocess
from zipfile import ZipFile, ZIP_DEFLATED

ROOT=Path(__file__).resolve().parent
SPLITS=("train","validation","test")
REPO="Kai9987kai/supermix-dataproject"
CONFIGS={
    "synthetic": tuple(f"data/{m}/{{split}}.jsonl" for m in ("text","code","image","audio","table","motion","mesh")),
    "fusion":("data/fusion/{split}.jsonl",),
    "contrast":("data/contrast/{split}.jsonl",),
    "grid_planning":("data/grid-planning/{split}.jsonl.gz",),
    "keydoor":("data/keydoor/{split}.jsonl.gz",),
    "memory_fork":("data/memory-fork/{split}.jsonl.gz",),
    "plant_trial":("data/plant_trial/{split}.jsonl.gz",),
    "quadrat_fusion":("data/quadrat_fusion/{split}.jsonl.gz",),
    "ledger_reconciliation":("data/ledger_reconciliation/{split}.jsonl.gz",),
    "ledger_restore":("data/ledger_restore/{split}.jsonl.gz",),
    "market_routes":("data/market_routes/{split}.jsonl.gz",),
    "invoice_allocations":("data/invoice_allocations/{split}.jsonl.gz",),
    "cashflow_timing":("data/cashflow_timing/{split}.jsonl.gz",),
    "installment_quotes":("data/installment_quotes/{split}.jsonl.gz",),
    "tone_legend":("data/tone_legend/{split}.jsonl.gz",),
    "mesh_passage":("data/mesh_passage/{split}.jsonl.gz",),
    "pond_drift":("data/pond_drift/{split}.jsonl.gz",),
    "soundscape_sync":("data/soundscape_sync/{split}.jsonl.gz",),
    "rain_garden":("data/rain_garden/{split}.jsonl.gz",),
    "habitat_survey":("data/habitat_survey/{split}.jsonl.gz",),
    "pollinator_sim":("data/pollinator_sim/{split}.jsonl.gz",),
    "unit_chains":("data/unit_chains/{split}.jsonl.gz",),
    "wildlife_survey":("data/wildlife_survey/{split}.jsonl.gz",),
    "plan_verification":("data/plan_verification/{split}.jsonl.gz",),
    "workflow_imitation":("data/workflow_imitation/{split}.jsonl.gz",),
    "workflow_recovery":("data/workflow_recovery/{split}.jsonl.gz",),
    "plan_preference":("data/plan_preference/{split}.jsonl.gz",),
    "grounded_lookup":("data/grounded_lookup/{split}.jsonl.gz",),
    "state_execution":("data/state_execution/{split}.jsonl.gz",),
    "lexical":tuple(f"data/lexical/{{split}}-{t}.jsonl.gz" for t in ("synonym","broader_category")),
    "lexical_hard":("data/lexical-hard/{split}.jsonl.gz",),
    "appliance_energy":("data/timeseries/appliance-energy/{split}.jsonl.gz",),
    "bike_demand":("data/timeseries/bike-demand/{split}.jsonl.gz",),
    "handwritten_digits":("data/real/optdigits/{split}.jsonl",),
    "wine_quality":("data/real/wine-quality/{split}.jsonl",),
    "spoken_digits":("data/speech/{split}.jsonl.gz",),
    "paired_digits":("data/paired-digits/{split}.jsonl.gz",),
    "phone_motion":("data/motion-har/{split}.jsonl.gz",),
}
LICENSES={
    **dict.fromkeys(("synthetic","fusion","contrast","grid_planning","keydoor","memory_fork","plan_preference","grounded_lookup","state_execution","workflow_imitation","workflow_recovery","plan_verification","plant_trial","wildlife_survey","quadrat_fusion","ledger_reconciliation","ledger_restore","unit_chains","pollinator_sim","habitat_survey","rain_garden","soundscape_sync","pond_drift","tone_legend","mesh_passage","cashflow_timing","installment_quotes","invoice_allocations","market_routes"),"CC0-1.0"),
    **dict.fromkeys(("lexical","lexical_hard"),"LicenseRef-Princeton-WordNet-3.0"),
    **dict.fromkeys(("appliance_energy","bike_demand","handwritten_digits","wine_quality","phone_motion"),"CC-BY-4.0"),
    **dict.fromkeys(("spoken_digits","paired_digits"),"CC-BY-SA-4.0"),
}
NOTES=("data/grid-planning","data/keydoor","data/memory-fork","data/training-modes","data/workflow-notes","data/plan_verification","data/plant_trial","data/wildlife_survey","data/quadrat_fusion","data/ledger_reconciliation","data/ledger_restore","data/unit_chains","data/pollinator_sim","data/habitat_survey","data/rain_garden","data/soundscape_sync","data/pond_drift","data/tone_legend","data/mesh_passage","data/cashflow_timing","data/installment_quotes","data/invoice_allocations","data/market_routes","data/lexical","data/lexical-hard",
       "data/timeseries","data/real","data/speech","data/paired-digits","data/motion-har")
NOTE_NAMES={"README.md","LICENSE-WORDNET.txt","manifest.json","baseline.json"}
FIELDS=("id","group","split","mode","task","license","input_json","target_json","source_json",
        "assets_json","refs_json","metadata_json")

def sha(raw):
    return hashlib.sha256(raw).hexdigest()

def dump(obj):
    return json.dumps(obj,ensure_ascii=False,sort_keys=True,separators=(",",":"),allow_nan=False)

def opaque(namespace,value):
    return sha(f"{namespace}:{value}".encode())[:32]

def asset_refs(row):
    assets=row.get("assets",[])
    if "asset" in row:
        assets=[row["asset"],*assets]
    return assets

def map_row(config,r):
    s=r.get("source",{})
    if s.get("license",LICENSES[config])!=LICENSES[config]:
        raise ValueError(f"Unexpected licence in {config}")
    source={k:v for k,v in s.items() if k not in {"speaker","file","subject_group"}}
    refs={}
    if r.get("refs"):
        if config!="paired_digits" or set(r["refs"])!={"audio","image"}:
            raise ValueError("Unexpected external record reference")
        refs={role:{"config":cfg,"id":opaque(cfg,r["refs"][role])}
              for role,cfg in (("audio","spoken_digits"),("image","handwritten_digits"))}
    meta={k:v for k,v in r.items() if k not in {"schema","id","group","split","mode","task","input","target","source","assets","asset","refs"}}
    if "pair" in meta:
        meta["pair"]={**meta["pair"],"id":opaque(config+":pair",meta["pair"]["id"])}
    return {
        "id":opaque(config,r["id"]),"group":opaque(config+":group",r.get("group",r["id"])),
        "split":r["split"],"mode":r["mode"],"task":r["task"],"license":LICENSES[config],
        "input_json":dump(r["input"]),"target_json":dump(r["target"]),"source_json":dump(source),
        "assets_json":dump(asset_refs(r)),"refs_json":dump(refs),"metadata_json":dump(meta)
    }

def read_rows(path):
    op=gzip.open if path.suffix==".gz" else open
    with op(path,"rt",encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)

def asset_file(ref,root):
    p=PurePosixPath(ref["path"])
    if p.is_absolute() or ".." in p.parts or len(p.parts)<3 or p.parts[0]!="assets" or p.suffix not in {".wav",".png",".obj"}:
        raise ValueError("Unsafe or unknown asset path")
    f=root.joinpath(*p.parts)
    if not f.resolve().is_relative_to((root/"assets").resolve()):
        raise ValueError("Asset outside release root")
    raw=f.read_bytes()
    if sha(raw)!=ref["sha256"] or len(raw)!=ref["bytes"]:
        raise ValueError(f"Asset checksum mismatch: {p}")
    return raw

def card(counts,repo):
    front=["---","pretty_name: SUPERMIX Dataproject","license: other",
           "license_name: per-configuration-see-dataset-card","language:","- en","tags:",
           "- multimodal","- benchmark","- time-series","- synthetic","configs:"]
    for config in CONFIGS:
        front.extend([f"- config_name: {config}", "  data_files:"])
        for s in SPLITS:
            front.extend([f"  - split: {s}",f"    path: data/{config}/{s}.parquet"])
    front.append("---")
    rows=["| Configuration | Train | Validation | Test | Licence |",
          "| --- | ---: | ---: | ---: | --- |"]
    for c in CONFIGS:
        k=counts[c]
        rows.append(f"| {c} | {k['train']:,} | {k['validation']:,} | {k['test']:,} | {LICENSES[c]} |")
    total=sum(sum(x.values()) for x in counts.values())
    body=f"""

# SUPERMIX Dataproject

**{total:,} examples across {len(CONFIGS)} configurations**, for testing small models on routing, recognition, forecasting, lexical reasoning, grid planning, grounded lookup, preference ranking, program execution, and multi-step workflow recovery. This is a public dataset-only snapshot, not a trained model. Different configurations should normally be scored separately. The count includes derived pairs and overlapping time windows, not {total:,} independent observations. Unreviewed web staging is excluded.

{chr(10).join(rows)}

## Read the data

```python
import json
from datasets import load_dataset

ds = load_dataset("{repo}", "keydoor", split="train")
item = ds[0]
inputs = json.loads(item["input_json"])
target = json.loads(item["target_json"])
```

Objects are JSON strings so all Parquet shards have a stable schema. Use only `input_json` and the resolved assets at inference. Targets, opaque IDs, group metadata, and references are not predictors. For `paired_digits`, the IDs and configuration names in `refs_json` resolve to the same split of `spoken_digits` and `handwritten_digits`; use the two source input payloads, not their targets. Other assets referenced by `assets_json` are provided separately in `media-assets.zip`. Entries preserve their `assets/...` relative paths and checksums.

For preference training and supervised lookup or execution, see the [training examples](source-notes/training-modes/README.md).

For offline demonstrations, outage recovery, and scoring, see the [workflow notes](source-notes/workflow-notes/README.md).

The [plan-verification notes](source-notes/plan_verification/README.md) cover paired verdicts, first-error labels, and budget constraints.

See the [plant-trial](source-notes/plant_trial/README.md) and [wildlife-survey](source-notes/wildlife_survey/README.md) notes for the two synthetic biology and ecology reasoning tasks.

See [quadrat fusion](source-notes/quadrat_fusion/README.md) for the paired plant-raster and field-note task.

See [ledger reconciliation](source-notes/ledger_reconciliation/README.md) for temporal reasoning over shuffled entries and corrections.

See [ledger restoration timing](source-notes/ledger_restore/README.md) for a harder paired test of the cutoff and restoration rules.

Finance benchmarks: [cash-flow timing](source-notes/cashflow_timing/README.md), [installment quotes](source-notes/installment_quotes/README.md), [invoice allocations](source-notes/invoice_allocations/README.md), and [visual market routes](source-notes/market_routes/README.md) use fictional terms and exact cents.

See [tone legend](source-notes/tone_legend/README.md) for raw PCM, raster and query fusion, and [mesh passage](source-notes/mesh_passage/README.md) for indexed 3D geometry and trajectory fusion.

See [pond drift forecasts](source-notes/pond_drift/README.md) for trajectory reasoning with hidden observations.

See [soundscape clock alignment](source-notes/soundscape_sync/README.md) for synthetic spectrum and logger fusion.

See [matched rain-garden interventions](source-notes/rain_garden/README.md) for controlled counterfactual simulation.

See [habitat survey reasoning](source-notes/habitat_survey/README.md) for exact occupancy bounds from maps and incomplete field logs.

See [pollinator flight simulation](source-notes/pollinator_sim/README.md) for raster and weather-sequence fusion.

See [unit conversion chains](source-notes/unit_chains/README.md) for exact rational arithmetic over synthetic rule tables.

## Attribution and licences

- Original generated fixtures and planning data: [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/).
- Princeton University [WordNet 3.0](https://wordnet.princeton.edu/): `lexical` and `lexical_hard`. The original licence notice is included in both source-note folders. These questions are constructed from relations rather than copied glosses.
- [UCI Optical Recognition of Handwritten Digits](https://doi.org/10.24432/C50P49), [Wine Quality](https://doi.org/10.24432/C56S3T), [Appliances Energy Prediction](https://doi.org/10.24432/C5VC8G), [Bike Sharing](https://doi.org/10.24432/C5W894), and [Human Activity Recognition Using Smartphones](https://doi.org/10.24432/C54S4K): [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). See [source notes](source-notes) for creators, transforms, and split rules.
- [Free Spoken Digit Dataset](https://github.com/Jakobovski/free-spoken-digit-dataset), Jakobovski and contributors: [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). The release contains compact speech features, not raw voice recordings. Derived pairing manifests use CC BY-SA 4.0; constituent images retain CC BY 4.0.

The same licence does not cover every configuration. Retain the applicable terms and attribution. Source notes include split design, limitations, reference baselines, and original source checksums. This release normalises the record format, omits speaker handles and source WAV filenames from public rows, and uses opaque IDs. The matched vocabulary set still uses a historical lexicon. Speech holdouts cover one speaker each. Motion and time windows are correlated. Grid worlds are synthetic and fully observable. Do not use these sets to infer the identity of speakers or participants or to claim general-purpose model performance.
"""
    return "\n".join(front)+body

def export(out,repo):
    import pyarrow as pa
    import pyarrow.parquet as pq
    if out.exists() and any(out.iterdir()):
        raise ValueError("Export needs an empty output folder")
    out.mkdir(parents=True,exist_ok=True)
    counts={}
    assets={}
    IDs={}
    paired=[]
    schema=pa.schema([(k,pa.string()) for k in FIELDS])
    for name,patterns in CONFIGS.items():
        counts[name]={}
        for split in SPLITS:
            records=[]
            ids=set()
            for template in patterns:
                p=ROOT/template.format(split=split)
                for r in read_rows(p):
                    if r["split"]!=split:
                        raise ValueError(f"Cross-split input {p}")
                    v=map_row(name,r)
                    if v["id"] in ids:
                        raise ValueError(f"Duplicate exported ID in {name}/{split}")
                    ids.add(v["id"])
                    if name=="paired_digits":
                        paired.extend((split,ref) for ref in json.loads(v["refs_json"]).values())
                    for ref in asset_refs(r):
                        if ref["path"] not in assets:
                            assets[ref["path"]]=(ref["sha256"],asset_file(ref,ROOT))
                        elif assets[ref["path"]][0]!=ref["sha256"]:
                            raise ValueError("Conflicting assets")
                    records.append(v)
            if not records:
                raise ValueError(f"Empty split: {name}/{split}")
            if name in {"spoken_digits","handwritten_digits"}:
                IDs[name,split]=ids
            dest=out/"data"/name/f"{split}.parquet"
            dest.parent.mkdir(parents=True,exist_ok=True)
            pq.write_table(pa.Table.from_pylist(records,schema=schema),dest,compression="zstd")
            counts[name][split]=len(records)
    for split,ref in paired:
        if ref["id"] not in IDs[ref["config"],split]:
            raise ValueError("Paired input reference does not resolve within its split")
    with ZipFile(out/"media-assets.zip","w",compression=ZIP_DEFLATED) as z:
        for name,(_,data) in sorted(assets.items()):
            z.writestr(name,data)
    for directory in NOTES:
        p=ROOT/directory
        dest=out/"source-notes"/p.name
        dest.mkdir(parents=True,exist_ok=True)
        for name in NOTE_NAMES:
            if (p/name).is_file():
                (dest/name).write_bytes((p/name).read_bytes())
    revision=subprocess.check_output(["git","-C",str(ROOT),"rev-parse","HEAD"],text=True).strip()
    (out/"README.md").write_bytes(card(counts,repo).encode("utf-8"))
    manifest={"snapshot_version":1,"source_revision":revision,"configs":counts,"assets":len(assets),"files":{}}
    for f in sorted(out.rglob("*")):
        if f.is_file():
            manifest["files"][f.relative_to(out).as_posix()]={"sha256":sha(f.read_bytes()),"bytes":f.stat().st_size}
    (out/"release-manifest.json").write_bytes((json.dumps(manifest,sort_keys=True,indent=2)+"\n").encode())
    return verify(out)

def verify(out):
    import pyarrow.parquet as pq
    m=json.loads((out/"release-manifest.json").read_bytes())
    found={f.relative_to(out).as_posix() for f in out.rglob("*") if f.is_file()}
    if found!=set(m["files"])|{"release-manifest.json"}:
        raise ValueError("Unexpected release files")
    for p,v in m["files"].items():
        raw=(out/p).read_bytes()
        if sha(raw)!=v["sha256"] or len(raw)!=v["bytes"]:
            raise ValueError(f"Release checksum failed: {p}")
    for c,splits in m["configs"].items():
        for split,n in splits.items():
            f=pq.ParquetFile(out/"data"/c/f"{split}.parquet")
            if f.metadata.num_rows!=n or tuple(f.schema_arrow.names)!=FIELDS:
                raise ValueError(f"Parquet schema/count mismatch: {c}/{split}")
    with ZipFile(out/"media-assets.zip") as z:
        if len(z.namelist())!=m["assets"] or z.testzip() is not None:
            raise ValueError("Invalid media asset pack")
    return {"configurations":len(m["configs"]),"rows":sum(sum(v.values()) for v in m["configs"].values()),
            "assets":m["assets"],"source_revision":m["source_revision"],"files":len(found)}

def stage(out,repo):
    from huggingface_hub import HfApi
    verify(out)
    api=HfApi()
    user=api.whoami()["name"]
    if repo.split("/",1)[0].casefold()!=user.casefold():
        raise ValueError("Authenticated Hub account does not own the requested destination")
    api.create_repo(repo,repo_type="dataset",private=True,exist_ok=False)
    return upload(out,repo)

def upload(out,repo):
    from huggingface_hub import HfApi
    verify(out)
    api=HfApi()
    before=api.dataset_info(repo)
    if not before.private:
        raise ValueError("Expected a private staging repo")
    info=api.upload_folder(repo_id=repo,repo_type="dataset",folder_path=out,
                           commit_message="Publish curated SUPERMIX dataset snapshot",
                           parent_commit=before.sha)
    files=set(api.list_repo_files(repo,repo_type="dataset",revision=info.oid))
    expected={p.relative_to(out).as_posix() for p in out.rglob("*") if p.is_file()}
    if files-expected not in (set(),{".gitattributes"}) or not expected<=files:
        raise ValueError("Unexpected file listing; leaving dataset private")
    return {"repo":repo,"commit":info.oid,"files":len(files),"private":True}

def release(out,repo,commit):
    from huggingface_hub import HfApi,hf_hub_download
    verify(out)
    api=HfApi()
    if api.dataset_info(repo).sha!=commit:
        raise ValueError("Hugging Face head changed; not publicising")
    remote=hf_hub_download(repo,"release-manifest.json",repo_type="dataset",revision=commit)
    if Path(remote).read_bytes()!=(out/"release-manifest.json").read_bytes():
        raise ValueError("Hub release manifest does not match verified export")
    api.update_repo_settings(repo,repo_type="dataset",private=False)
    public=HfApi(token=False).dataset_info(repo,token=False)
    if public.private or public.sha!=commit:
        raise ValueError("Anonymous visibility or revision check failed")
    check=hf_hub_download(repo,"release-manifest.json",repo_type="dataset",revision=commit,token=False,force_download=True)
    if Path(check).read_bytes()!=(out/"release-manifest.json").read_bytes():
        raise ValueError("Public manifest mismatch")
    return {"url":f"https://huggingface.co/datasets/{repo}","commit":commit,"public":True}

def refresh(out,repo,parent_commit):
    from huggingface_hub import HfApi,hf_hub_download
    checked=verify(out)
    api=HfApi()
    if repo.split("/",1)[0].casefold()!=api.whoami()["name"].casefold():
        raise ValueError("Wrong Hugging Face account")
    before=api.dataset_info(repo)
    if not parent_commit or before.private or before.sha!=parent_commit:
        raise ValueError("Unexpected Hub visibility or revision")
    remote=Path(hf_hub_download(repo,"release-manifest.json",repo_type="dataset",
                               revision=parent_commit,token=False))
    old=json.loads(remote.read_bytes())
    new=json.loads((out/"release-manifest.json").read_bytes())
    for file,info in old["files"].items():
        if file not in new["files"] or (file.endswith(".parquet") and new["files"][file]!=info):
            raise ValueError(f"Prior dataset files changed: {file}")
    expected=set(new["files"])|{"release-manifest.json"}
    if set(api.list_repo_files(repo,repo_type="dataset",revision=parent_commit))-expected-{".gitattributes"}:
        raise ValueError("There are public files outside the verified release")
    info=api.upload_folder(repo_id=repo,repo_type="dataset",folder_path=out,
                           parent_commit=parent_commit,commit_message="Refresh verified SUPERMIX dataset")
    after=HfApi(token=False).dataset_info(repo,token=False)
    if after.private or after.sha!=info.oid:
        raise ValueError("New public revision did not verify")
    shipped=hf_hub_download(repo,"release-manifest.json",repo_type="dataset",revision=info.oid,token=False)
    if Path(shipped).read_bytes()!=(out/"release-manifest.json").read_bytes():
        raise ValueError("Public manifest mismatch")
    added=set(new["files"])-set(old["files"])
    samples=sorted(f for f in added if f.endswith("/test.parquet"))
    for sample in samples or ["data/memory_fork/test.parquet"]:
        downloaded=hf_hub_download(repo,sample,repo_type="dataset",revision=info.oid,token=False)
        if sha(Path(downloaded).read_bytes())!=new["files"][sample]["sha256"]:
            raise ValueError(f"Public data checksum mismatch: {sample}")
    return {**checked,"commit":info.oid,"public":True,"url":f"https://huggingface.co/datasets/{repo}"}

if __name__=="__main__":
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument("command",choices=("export","verify","stage","upload","release","refresh"))
    a.add_argument("out",type=Path)
    a.add_argument("--repo",default=REPO)
    a.add_argument("--commit")
    args=a.parse_args()
    print(json.dumps({"export":lambda:export(args.out,args.repo),"verify":lambda:verify(args.out),
                      "stage":lambda:stage(args.out,args.repo),"upload":lambda:upload(args.out,args.repo),
                      "release":lambda:release(args.out,args.repo,args.commit),"refresh":lambda:refresh(args.out,args.repo,args.commit)}[args.command](),sort_keys=True))
