"""Import pinned CC BY 4.0 datasets, separate from synthetic data and web staging."""
from __future__ import annotations
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import io
import json
import math
from pathlib import Path
from urllib.request import build_opener, HTTPRedirectHandler, Request
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parent
SPLITS = ("train","validation","test")
HOST = "https://archive.ics.uci.edu"
LICENSE = "CC-BY-4.0"
LICENSE_URL = "https://creativecommons.org/licenses/by/4.0/"
MANIFEST = {
    "optdigits": {
        "title": "Optical Recognition of Handwritten Digits",
        "creators": "E. Alpaydin and C. Kaynak (1998)",
        "doi": "https://doi.org/10.24432/C50P49",
        "page": HOST+"/dataset/80/optical%2Brecognition%2Bof%2Bhandwritten%2Bdigits",
        "archive": HOST+"/static/public/80/optical+recognition+of+handwritten+digits.zip",
        "archive_sha256": "0d7b054fea010270e9b3f06411c654c5e59547732ad626381980baffe0a23fb0",
        "members": ("optdigits.tra","optdigits.tes"),
        "mode": "image", "task": "digit_classification",
    },
    "wine-quality": {
        "title": "Wine Quality",
        "creators": "P. Cortez, A. Cerdeira, F. Almeida, T. Matos and J. Reis (2009)",
        "doi": "https://doi.org/10.24432/C56S3T",
        "page": HOST+"/dataset/186/wine%2Bquality",
        "archive": HOST+"/static/public/186/wine+quality.zip",
        "archive_sha256": "3ed56667f4b828242bd732d7d1dd7f2861e54432239d7fa63877014cbb0304d4",
        "members": ("winequality-red.csv","winequality-white.csv"),
        "mode": "table", "task": "ordinal_quality_prediction",
    },
}
ARCHIVES = {"optdigits":"digits.zip","wine-quality":"wine.zip"}
COLUMNS = ("fixed acidity","volatile acidity","citric acid","residual sugar","chlorides",
           "free sulfur dioxide","total sulfur dioxide","density","pH","sulphates","alcohol")
MAX_BYTES = 2_000_000

def digest(raw):
    return hashlib.sha256(raw).hexdigest()

def encode(data):
    return json.dumps(data,sort_keys=True,ensure_ascii=False,allow_nan=False,separators=(",",":"))

class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self,req,fp,code,msg,headers,newurl):
        return None

def fetch(name):
    spec=MANIFEST[name]
    req=Request(spec["archive"],headers={"User-Agent":"SupermixDataProject/0.1 (+https://github.com/kai9987kai/supermix-dataproject)"})
    with build_opener(NoRedirect).open(req,timeout=25) as reply:
        return reply.read(MAX_BYTES+1)

def members(name,raw):
    spec=MANIFEST[name]
    if len(raw)>MAX_BYTES or digest(raw)!=spec["archive_sha256"]:
        raise ValueError(f"{name}: unexpected archive digest or size")
    with ZipFile(io.BytesIO(raw)) as src:
        selected = {}
        for name in spec["members"]:
            info=src.getinfo(name)
            if info.file_size>MAX_BYTES or sum(f.filename==name for f in src.infolist())!=1:
                raise ValueError("Invalid archive member")
            selected[name]=src.read(info)
        return selected

def input_id(name,features):
    return name+"-"+digest(encode(features).encode("utf-8"))

def candidate_rows(name,parts):
    for member,raw in parts.items():
        stream=io.StringIO(raw.decode("utf-8-sig"))
        if name=="optdigits":
            for line,row in enumerate(csv.reader(stream),1):
                if not row:
                    continue
                pixels = [int(cell) for cell in row]
                if len(pixels)!=65 or not 0<=pixels[-1]<=9 or not all(0<=p<=16 for p in pixels[:-1]):
                    raise ValueError(f"Bad digit row: {member}:{line}")
                feat={"height":8,"width":8,"pixel_max":16,"pixels":[pixels[i:i+8] for i in range(0,64,8)]}
                yield member,line,feat,{"digit":pixels[-1]}
        else:
            reader=csv.reader(stream,delimiter=";")
            if tuple(next(reader,())) != COLUMNS+("quality",):
                raise ValueError(f"Unexpected wine header: {member}")
            for line,row in enumerate(reader,2):
                if not row:
                    continue
                if len(row)!=12:
                    raise ValueError(f"Bad wine row: {member}:{line}")
                nums=[float(v) for v in row[:-1]]
                quality=int(row[-1])
                if not all(math.isfinite(v) for v in nums) or not 0<=quality<=10:
                    raise ValueError(f"Invalid wine feature or label: {member}:{line}")
                feat={"wine_type":"red" if member=="winequality-red.csv" else "white",
                      "measurements":dict(zip(COLUMNS,nums))}
                yield member,line,feat,{"quality":quality}

def assemble(name,parts):
    spec=MANIFEST[name]
    grouped=defaultdict(list)
    for member,line,feat,target in candidate_rows(name,parts):
        grouped[input_id(name,feat)].append((member,line,feat,target))
    rows=[]
    conflicts=duplicates=0
    for key,examples in sorted(grouped.items()):
        if len({encode(ex[3]) for ex in examples})>1:
            conflicts+=len(examples)
            continue
        duplicates+=len(examples)-1
        # If an exact input occurs in the published digit test, never move it to training.
        member,line,feat,target=min(examples,key=lambda e:(e[0]!="optdigits.tes",e[0],e[1]))
        bucket=int(key.rsplit("-",1)[1][:8],16)%100
        if name=="optdigits":
            split="test" if member=="optdigits.tes" else "validation" if bucket<15 else "train"
        else:
            split="train" if bucket<70 else "validation" if bucket<85 else "test"
        rows.append({"schema":1,"id":key,"group":key,"split":split,"mode":spec["mode"],
                     "task":spec["task"],"input":feat,"target":target,
                     "source":{"kind":"licensed","dataset":name,"member":member,"line":line,
                               "license":LICENSE,"doi":spec["doi"]}})
    return rows,{"source_rows":sum(len(v) for v in grouped.values()),"conflicting_rows_dropped":conflicts,
                "same_label_duplicates_dropped":duplicates,
                "label_counts":dict(Counter(next(iter(r["target"].values())) for r in rows))}

def write_snapshot(base,archives=None):
    out={}
    for name,spec in MANIFEST.items():
        raw=(archives/ARCHIVES[name]).read_bytes() if archives else fetch(name)
        out[name]=assemble(name,members(name,raw))
    manifest={"version":1,"license":LICENSE,"license_url":LICENSE_URL,"datasets":{}}
    for name,(rows,audit) in out.items():
        dst=base/name
        dst.mkdir(parents=True,exist_ok=True)
        shards={}
        for split in SPLITS:
            chosen=[r for r in rows if r["split"]==split]
            encoded="".join(encode(r)+"\n" for r in chosen).encode("utf-8")
            (dst/f"{split}.jsonl").write_bytes(encoded)
            shards[split]={"rows":len(chosen),"sha256":digest(encoded)}
        manifest["datasets"][name]={**MANIFEST[name],**audit,"shards":shards}
    (base/"manifest.json").write_bytes((json.dumps(manifest,sort_keys=True,indent=2)+"\n").encode("utf-8"))
    return verify(base)

def verify_shard(path,meta,name,split):
    raw=path.read_bytes()
    if digest(raw)!=meta["sha256"]:
        raise ValueError(f"Invalid snapshot digest: {path}")
    rows=[json.loads(line) for line in raw.splitlines()]
    if not rows or len(rows)!=meta["rows"]:
        raise ValueError(f"Unexpected row count: {path}")
    ids=set()
    spec=MANIFEST[name]
    for r in rows:
        sid=r["id"]
        src=r["source"]
        if (sid in ids or sid!=input_id(name,r["input"]) or r["group"]!=sid or r["split"]!=split
            or r["schema"]!=1 or r["mode"]!=spec["mode"] or r["task"]!=spec["task"]
            or src["kind"]!="licensed" or src["dataset"]!=name or src["license"]!=LICENSE
            or src["member"] not in spec["members"] or src["line"]<1 or src["doi"]!=spec["doi"]
            or (name=="optdigits" and (src["member"]=="optdigits.tes")!=(split=="test"))):
            raise ValueError(f"Invalid provenance, duplicate or split: {path}")
        ids.add(sid)
    return ids

def verify(base):
    manifest=json.loads((base/"manifest.json").read_text(encoding="utf-8"))
    if manifest["version"]!=1 or manifest["license"]!=LICENSE or manifest["license_url"]!=LICENSE_URL or set(manifest["datasets"])!=set(MANIFEST):
        raise ValueError("Invalid real-data manifest")
    results={}
    for name,spec in MANIFEST.items():
        entry=manifest["datasets"][name]
        if any(encode(entry[k])!=encode(v) for k,v in spec.items()):
            raise ValueError("Unrecognised source metadata")
        seen=set()
        counts={}
        for split in SPLITS:
            ids=verify_shard(base/name/f"{split}.jsonl",entry["shards"][split],name,split)
            if ids & seen:
                raise ValueError(f"Input leakage across splits: {name}")
            seen.update(ids)
            counts[split]=len(ids)
        if len(seen)+entry["same_label_duplicates_dropped"]+entry["conflicting_rows_dropped"]!=entry["source_rows"]:
            raise ValueError(f"Invalid deduplication audit: {name}")
        results[name]=counts
    return results

def main():
    app=argparse.ArgumentParser(description=__doc__)
    app.add_argument("command",choices=("import","verify"))
    app.add_argument("--archives-dir",type=Path,help="Optional folder with pinned digits.zip and wine.zip")
    args=app.parse_args()
    base=ROOT/"data"/"real"
    result=write_snapshot(base,args.archives_dir) if args.command=="import" else verify(base)
    print(json.dumps(result,sort_keys=True))

if __name__=="__main__":
    main()
