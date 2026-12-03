"""Build and verify chronology-safe forecasting snapshots from UCI archives."""
from __future__ import annotations
import argparse
from collections import Counter
import csv
from datetime import datetime, timedelta
import gzip
import hashlib
import io
import json
from pathlib import Path
from urllib.request import build_opener, HTTPRedirectHandler, Request
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parent
SPLITS = ("train","validation","test")
HISTORY = 12
LICENSE = "CC-BY-4.0"
LICENSE_URL = "https://creativecommons.org/licenses/by/4.0/"
SPECS = {
    "appliance-energy": {
        "title":"Appliances Energy Prediction","creator":"L. Candanedo (2017)",
        "doi":"https://doi.org/10.24432/C5VC8G",
        "archive":"https://archive.ics.uci.edu/static/public/374/appliances+energy+prediction.zip",
        "archive_sha256":"2fccf354445d886e7917620b0195db1f3e3e34d5a067a93b844694a4c561255a",
        "member":"energydata_complete.csv","step_minutes":10,"horizon_steps":6,
        "value":"Appliances","unit":"Wh per 10-minute interval"},
    "bike-demand": {
        "title":"Bike Sharing","creator":"H. Fanaee-T (2013)",
        "doi":"https://doi.org/10.24432/C5W894",
        "archive":"https://archive.ics.uci.edu/static/public/275/bike+sharing+dataset.zip",
        "archive_sha256":"b70182d0d0508e9abbb79306ce5c0cec34869000f8220175ac83d11dbe845401",
        "member":"hour.csv","step_minutes":60,"horizon_steps":1,
        "value":"cnt","unit":"rentals per hour"},
}
MAX_ARCHIVE = 12_000_000
MAX_MEMBER = 20_000_000

def digest(raw):
    return hashlib.sha256(raw).hexdigest()

def dump(x):
    return json.dumps(x, sort_keys=True, separators=(",",":"), allow_nan=False)

class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None

def get_points(name, archives):
    spec=SPECS[name]
    if archives:
        path=archives/f"{name}.zip"
        with path.open("rb") as f:
            raw=f.read(MAX_ARCHIVE+1)
    else:
        request=Request(spec["archive"], headers={"User-Agent":"SupermixDataProject/0.1 (+https://github.com/kai9987kai/supermix-dataproject)"})
        with build_opener(NoRedirect).open(request, timeout=30) as response:
            raw=response.read(MAX_ARCHIVE+1)
    if len(raw)>MAX_ARCHIVE or digest(raw)!=spec["archive_sha256"]:
        raise ValueError(f"{name}: archive checksum or size failed")
    with ZipFile(io.BytesIO(raw)) as z:
        item=z.getinfo(spec["member"])
        if item.file_size>MAX_MEMBER or sum(x.filename==item.filename for x in z.infolist())!=1:
            raise ValueError("Unexpected archive member")
        with io.TextIOWrapper(z.open(item), encoding="utf-8-sig",newline="") as f:
            return read_points(name,f)

def read_points(name,stream):
    spec=SPECS[name]
    points=[]
    for row in csv.DictReader(stream):
        if name=="appliance-energy":
            t=datetime.fromisoformat(row["date"])
        else:
            h=int(row["hr"])
            if not 0<=h<=23:
                raise ValueError("Invalid bike hour")
            t=datetime.fromisoformat(row["dteday"]).replace(hour=h)
        value=int(row[spec["value"]])
        if t.tzinfo or t.second or t.microsecond or value<0:
            raise ValueError("Unexpected source value or timestamp")
        if points and t<=points[-1][0]:
            raise ValueError("Source timestamps must be strictly increasing")
        points.append((t,value))
    if not points:
        raise ValueError("Empty source")
    return points

def partitions(points):
    a,b=len(points)*70//100,len(points)*85//100
    return dict(zip(SPLITS,(points[:a],points[a:b],points[b:])))

def windows(name,split,points,history=HISTORY):
    spec=SPECS[name]
    step=timedelta(minutes=spec["step_minutes"])
    jump=spec["horizon_steps"]
    length=history+jump
    for j in range(len(points)-length+1):
        t0=points[j][0]
        last=points[j+history-1][0]
        t,y=points[j+length-1]
        # Given strictly increasing points, explicitly check every interval.
        if any(points[j+k][0]-points[j+k-1][0]!=step for k in range(1,length)):
            continue
        yield {
            "schema":1,"id":f"{name}-{t.isoformat(timespec='minutes')}","mode":"timeseries",
            "task":"one_hour_ahead","split":split,
            "window_start":t0.isoformat(),"input_end":last.isoformat(),"target_at":t.isoformat(),
            "input":{"history":[p[1] for p in points[j:j+history]],"step_minutes":spec["step_minutes"],
                     "horizon_steps":jump,"unit":spec["unit"]},
            "target":{"value":y},
            "source":{"kind":"licensed","dataset":name,"doi":spec["doi"],"license":LICENSE}
        }

def write_snapshot(base,archives=None):
    loaded={name:get_points(name,archives) for name in SPECS}
    manifest={"version":1,"license_url":LICENSE_URL,"history":HISTORY,"datasets":{}}
    for name,points in loaded.items():
        dest=base/name
        dest.mkdir(parents=True,exist_ok=True)
        entry={**SPECS[name],"source_points":len(points),"shards":{}}
        for split,part in partitions(points).items():
            rows=list(windows(name,split,part))
            if not rows:
                raise ValueError(f"No contiguous windows: {name}/{split}")
            body=("".join(dump(x)+"\n" for x in rows)).encode()
            path=dest/f"{split}.jsonl.gz"
            with path.open("wb") as f:
                with gzip.GzipFile(filename="",fileobj=f,mode="wb",mtime=0,compresslevel=6) as z:
                    z.write(body)
            entry["shards"][split]={
                "rows":len(rows),"source_points":len(part),
                "source_start":part[0][0].isoformat(),"source_end":part[-1][0].isoformat(),
                "sha256":digest(path.read_bytes()),
                "persistence_mae":round(sum(abs(r["target"]["value"]-r["input"]["history"][-1]) for r in rows)/len(rows),6),
            }
        manifest["datasets"][name]=entry
    (base/"manifest.json").write_bytes((json.dumps(manifest,indent=2,sort_keys=True)+"\n").encode())
    return verify(base)

def verify(base):
    manifest=json.loads((base/"manifest.json").read_bytes())
    if manifest["version"]!=1 or manifest["history"]!=HISTORY or manifest["license_url"]!=LICENSE_URL or set(manifest["datasets"])!=set(SPECS):
        raise ValueError("Malformed time-series manifest")
    out={}
    for name,spec in SPECS.items():
        entry=manifest["datasets"][name]
        if any(entry[k]!=v for k,v in spec.items()):
            raise ValueError(f"Invalid provenance: {name}")
        before=None
        counts={}
        ids=set()
        step=timedelta(minutes=spec["step_minutes"])
        for split in SPLITS:
            m=entry["shards"][split]
            start,end=(datetime.fromisoformat(m[k]) for k in ("source_start","source_end"))
            if start>end or (before is not None and before>=start):
                raise ValueError(f"Overlapping chronological split: {name}/{split}")
            before=end
            raw=(base/name/f"{split}.jsonl.gz").read_bytes()
            if digest(raw)!=m["sha256"]:
                raise ValueError(f"Invalid shard digest: {name}/{split}")
            rows=[json.loads(x) for x in gzip.decompress(raw).splitlines()]
            error=0
            for row in rows:
                a,b,c=(datetime.fromisoformat(row[k]) for k in ("window_start","input_end","target_at"))
                x=row["input"]
                y=row["target"]["value"]
                src=row["source"]
                key=f"{name}-{c.isoformat(timespec='minutes')}"
                if (not start<=a<b<c<=end or b-a!=step*(HISTORY-1)
                    or c-b!=step*spec["horizon_steps"] or row["id"]!=key or key in ids or row["split"]!=split
                    or row["schema"]!=1 or row["mode"]!="timeseries" or row["task"]!="one_hour_ahead"
                    or len(x["history"])!=HISTORY or x["step_minutes"]!=spec["step_minutes"]
                    or x["horizon_steps"]!=spec["horizon_steps"] or x["unit"]!=spec["unit"]
                    or not all(type(v) is int and v>=0 for v in x["history"]+[y])
                    or src!={"kind":"licensed","dataset":name,"doi":spec["doi"],"license":LICENSE}):
                    raise ValueError(f"Invalid forecasting window: {row['id']}")
                ids.add(key)
                error+=abs(y-x["history"][-1])
            if not rows or len(rows)!=m["rows"] or round(error/len(rows),6)!=m["persistence_mae"]:
                raise ValueError(f"Invalid shard statistics: {name}/{split}")
            counts[split]=len(rows)
        if sum(m["source_points"] for m in entry["shards"].values())!=entry["source_points"]:
            raise ValueError("Inconsistent source points")
        out[name]=counts
    return out

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("command",choices=("import","verify"))
    p.add_argument("--archives-dir",type=Path)
    args=p.parse_args()
    dest=ROOT/"data"/"timeseries"
    result=write_snapshot(dest,args.archives_dir) if args.command=="import" else verify(dest)
    print(json.dumps(result,sort_keys=True))

if __name__=="__main__":
    main()
