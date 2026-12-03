"""UCI HAR participant-disjoint motion windows, using only public inertial channels."""
from __future__ import annotations
import argparse
import base64
from collections import Counter
from contextlib import ExitStack
import gzip
import hashlib
import io
import itertools
import json
import math
from pathlib import Path
import statistics
import struct
from urllib.request import Request, build_opener, HTTPRedirectHandler
from zipfile import ZipFile

ROOT=Path(__file__).resolve().parent
URL="https://archive.ics.uci.edu/static/public/240/human+activity+recognition+using+smartphones.zip"
ARCHIVE_SHA="c00b803081a5c797cd5e4b83700a9810b38d53d9d84e01917e090e1fdbc81031"
DOI="https://doi.org/10.24432/C54S4K"
LICENSE="CC-BY-4.0"
LICENSE_URL="https://creativecommons.org/licenses/by/4.0/"
SHAPE=[16,6]
CHANNELS=["acc_x","acc_y","acc_z","gyro_x","gyro_y","gyro_z"]
SCALES=[64,64,64,32,32,32]
LABELS=("walking","walking_upstairs","walking_downstairs","sitting","standing","lying")
TRAIN_SUBJECTS={1,3,5,6,7,8,11,14,15,16,17,19,21,22,23,25,26,27,28,29,30}
VALIDATION_SUBJECTS={1,14,27}
TEST_SUBJECTS={2,4,9,10,12,13,18,20,24}
EXPECTED={"train":TRAIN_SUBJECTS-VALIDATION_SUBJECTS,"validation":VALIDATION_SUBJECTS,"test":TEST_SUBJECTS}
FORMAT="b64-s8-mean8-time-major-v1"
CAP=70_000_000

def sha(data):
    return hashlib.sha256(data).hexdigest()

def dump(obj):
    return json.dumps(obj,sort_keys=True,separators=(",",":"),allow_nan=False)

def choose_split(source,subject):
    if source=="test" and subject in TEST_SUBJECTS:
        return "test"
    if source=="train" and subject in TRAIN_SUBJECTS:
        return "validation" if subject in VALIDATION_SUBJECTS else "train"
    raise ValueError("Unexpected published source split or subject")

def encode_window(channels):
    if len(channels)!=6 or any(len(col)!=128 or not all(math.isfinite(x) for x in col) for col in channels):
        raise ValueError("Expected six finite sequences of 128 samples")
    values=[]
    clips=0
    for start in range(0,128,8):
        for col,scale in zip(channels,SCALES):
            q=round(sum(col[start:start+8])*scale/8)
            clips+=not (-127<=q<=127)
            values.append(max(-127,min(127,q)))
    return struct.pack("96b",*values),clips

class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self,req,fp,code,msg,headers,newurl):
        return None

def archive_bytes(path):
    if path:
        with path.open("rb") as f:
            raw=f.read(CAP+1)
    else:
        q=Request(URL,headers={"User-Agent":"SupermixDataProject/0.1 (+https://github.com/kai9987kai/supermix-dataproject)"})
        with build_opener(NoRedirect).open(q,timeout=55) as f:
            raw=f.read(CAP+1)
    if len(raw)>CAP or sha(raw)!=ARCHIVE_SHA:
        raise ValueError("Unexpected UCI HAR archive checksum or size")
    with ZipFile(io.BytesIO(raw)) as outer:
        member=outer.getinfo("UCI HAR Dataset.zip")
        if member.file_size>CAP:
            raise ValueError("Nested archive exceeds limits")
        return outer.read(member)

def source_rows(raw):
    with ZipFile(io.BytesIO(raw)) as z:
        for source,total in (("train",7352),("test",2947)):
            prefix=f"UCI HAR Dataset/{source}/"
            files=[prefix+f"subject_{source}.txt",prefix+f"y_{source}.txt"]
            files+=[prefix+f"Inertial Signals/{kind}_{axis}_{source}.txt"
                    for kind in ("total_acc","body_gyro") for axis in "xyz"]
            with ExitStack() as ctx:
                readers=[]
                for filename in files:
                    item=z.getinfo(filename)
                    if item.file_size>20_000_000 or item.is_dir():
                        raise ValueError(f"Unexpected archive member {filename}")
                    readers.append(ctx.enter_context(io.TextIOWrapper(z.open(item),encoding="ascii")))
                n=0
                for n,parts in enumerate(itertools.zip_longest(*readers),1):
                    if None in parts:
                        raise ValueError("Unequal source stream lengths")
                    subject,label=map(int,parts[:2])
                    if not 1<=label<=len(LABELS):
                        raise ValueError("Unknown activity code")
                    data,clips=encode_window([[float(x) for x in line.split()] for line in parts[2:]])
                    yield ({
                        "schema":1,"id":f"har-{source}-{n:05d}","group":f"har-person-{subject:02d}",
                        "mode":"motion","task":"activity_classification","split":choose_split(source,subject),
                        "input":{"encoding":FORMAT,"sequence_b64":base64.b64encode(data).decode("ascii")},
                        "target":{"activity":LABELS[label-1]},
                        "source":{"kind":"licensed","doi":DOI,"license":LICENSE,"partition":source,
                                  "source_row":n,"subject_group":subject}
                    },clips)
                if n!=total:
                    raise ValueError("Unexpected source row count")

def build(base,path):
    raw=archive_bytes(path)
    rows={s:[] for s in EXPECTED}
    for row,clips in source_rows(raw):
        rows[row["split"]].append((row,clips))
    base.mkdir(parents=True,exist_ok=True)
    manifest={"schema":1,"doi":DOI,"archive":URL,"archive_sha256":ARCHIVE_SHA,"license":LICENSE,
              "license_url":LICENSE_URL,"shape":SHAPE,"channels":CHANNELS,"quantisation_scale":SCALES,
              "sample_rate_hz":50,"raw_frames":128,"frames_per_mean":8,"encoding":FORMAT,"shards":{}}
    previous=set()
    # Preserve test first. Exact feature copies of a later-priority split are dropped.
    for split in ("test","validation","train"):
        kept=[(r,c) for r,c in rows[split] if r["input"]["sequence_b64"] not in previous]
        previous.update(r["input"]["sequence_b64"] for r,_ in kept)
        body=("".join(dump(r)+"\n" for r,_ in kept)).encode()
        file=base/f"{split}.jsonl.gz"
        with file.open("wb") as f:
            with gzip.GzipFile(filename="",fileobj=f,mode="wb",mtime=0,compresslevel=6) as z:
                z.write(body)
        manifest["shards"][split]={"rows":len(kept),"source_windows":len(rows[split]),
            "dropped_exact_cross_split":len(rows[split])-len(kept),"clipped_scalar_values":sum(c for _,c in kept),
            "subjects":sorted(EXPECTED[split]),"label_counts":dict(Counter(r["target"]["activity"] for r,_ in kept)),
            "sha256":sha(file.read_bytes())}
    (base/"manifest.json").write_bytes((json.dumps(manifest,indent=2,sort_keys=True)+"\n").encode())
    return verify(base)

def decode(row):
    raw=base64.b64decode(row["input"]["sequence_b64"],validate=True)
    return struct.unpack("96b",raw)

def verify(base):
    manifest=json.loads((base/"manifest.json").read_bytes())
    if (manifest["schema"]!=1 or manifest["archive"]!=URL or manifest["archive_sha256"]!=ARCHIVE_SHA
        or manifest["doi"]!=DOI or manifest["license"]!=LICENSE or manifest["license_url"]!=LICENSE_URL
        or manifest["shape"]!=SHAPE or manifest["channels"]!=CHANNELS or manifest["quantisation_scale"]!=SCALES
        or manifest["encoding"]!=FORMAT or set(manifest["shards"])!=set(EXPECTED)):
        raise ValueError("Invalid motion manifest")
    ids=set()
    fingerprints={}
    sizes={}
    for split,expected in EXPECTED.items():
        meta=manifest["shards"][split]
        raw=(base/f"{split}.jsonl.gz").read_bytes()
        if sha(raw)!=meta["sha256"] or set(meta["subjects"])!=expected:
            raise ValueError(f"Invalid shard digest or subject list: {split}")
        n=0
        counts=Counter()
        subjects=set()
        for line in gzip.decompress(raw).splitlines():
            r=json.loads(line)
            src=r["source"]
            values=decode(r)
            subject=src["subject_group"]
            if (r["schema"]!=1 or r["mode"]!="motion" or r["task"]!="activity_classification"
                or r["id"]!=f"har-{src['partition']}-{src['source_row']:05d}" or r["id"] in ids
                or r["split"]!=split or choose_split(src["partition"],subject)!=split
                or r["group"]!=f"har-person-{subject:02d}" or src["license"]!=LICENSE or src["doi"]!=DOI
                or r["input"]["encoding"]!=FORMAT or -128 in values or r["target"]["activity"] not in LABELS):
                raise ValueError(f"Invalid motion row: {r['id']}")
            if fingerprints.setdefault(values,split)!=split:
                raise ValueError("Exact motion input reused across splits")
            subjects.add(subject);ids.add(r["id"]);counts[r["target"]["activity"]]+=1;n+=1
        if subjects!=expected or n!=meta["rows"] or counts!=meta["label_counts"] or meta["source_windows"]!=n+meta["dropped_exact_cross_split"]:
            raise ValueError("Motion shard totals or coverage mismatch")
        sizes[split]=n
    if sum(m["source_windows"] for m in manifest["shards"].values())!=10299:
        raise ValueError("Unaccounted source windows")
    return sizes

def summary(row):
    ints=decode(row)
    result=[]
    for axis,s in enumerate(SCALES):
        signal=[v/s for v in ints[axis::6]]
        result.extend((statistics.mean(signal),statistics.pstdev(signal)))
    return result

def read_features(base,split):
    with gzip.open(base/f"{split}.jsonl.gz","rt",encoding="utf-8") as f:
        for line in f:
            r=json.loads(line)
            yield summary(r),r["target"]["activity"]

def baseline(base):
    verify(base)
    train=list(read_features(base,"train"))
    std=[max(1e-9,statistics.pstdev(x[j] for x,_ in train)) for j in range(12)]
    by_label={y:[x for x,k in train if k==y] for y in LABELS}
    centroids={y:[statistics.mean(x[j] for x in xs) for j in range(12)] for y,xs in by_label.items()}
    majority=max(by_label,key=lambda y:len(by_label[y]))
    report={"method":"train_centroids_of_scaled_per_channel_mean_and_std","fit_split":"train","results":{}}
    for split in ("validation","test"):
        n=correct=common=0
        by_class=Counter()
        hits=Counter()
        for x,y in read_features(base,split):
            predicted=min(LABELS,key=lambda k:(sum(((a-b)/s)**2 for a,b,s in zip(x,centroids[k],std)),k))
            n+=1;correct+=predicted==y;common+=majority==y
            by_class[y]+=1;hits[y]+=predicted==y
        report["results"][split]={"rows":n,"accuracy":correct/n,"majority_accuracy":common/n,
                                  "recall_by_activity":{k:hits[k]/v for k,v in by_class.items()}}
    return report

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("command",choices=("import","verify","baseline"))
    p.add_argument("--archive",type=Path)
    args=p.parse_args()
    base=ROOT/"data"/"motion-har"
    if args.command=="import":
        result=build(base,args.archive)
    else:
        result={"verify":verify,"baseline":baseline}[args.command](base)
    print(json.dumps(result,indent=2,sort_keys=True))

if __name__=="__main__":
    main()
