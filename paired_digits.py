"""Balanced audio/handwriting matching tasks over two pinned source snapshots."""
from __future__ import annotations
import argparse
from collections import Counter, defaultdict
import gzip
import hashlib
import json
from pathlib import Path
from random import Random

ROOT=Path(__file__).resolve().parent
SPLITS=("train","validation","test")
REQUEST="Do the spoken and handwritten digits represent the same number?"
LICENSE="CC-BY-SA-4.0"
LICENSE_URL="https://creativecommons.org/licenses/by-sa/4.0/"

def sha(raw):
    return hashlib.sha256(raw).hexdigest()

def dump(obj):
    return json.dumps(obj,sort_keys=True,separators=(",",":"),allow_nan=False)

def seed(s):
    return int(sha(s.encode())[:16],16)

def load_sources(root,split):
    base=root/"data"
    a=base/"speech"/f"{split}.jsonl.gz"
    b=base/"real/optdigits"/f"{split}.jsonl"
    manifests=[json.loads(p.read_bytes()) for p in (base/"speech/manifest.json",base/"real/manifest.json")]
    audio_blob,image_blob=a.read_bytes(),b.read_bytes()
    digests={"audio":sha(audio_blob),"image":sha(image_blob)}
    if digests["audio"]!=manifests[0]["shards"][split]["sha256"] or digests["image"]!=manifests[1]["datasets"]["optdigits"]["shards"][split]["sha256"]:
        raise ValueError(f"Source snapshot checksum mismatch: {split}")
    def index(raw):
        rows=[json.loads(l) for l in raw.splitlines()]
        out={r["id"]:r for r in rows}
        if len(out)!=len(rows) or any(r["split"]!=split for r in rows):
            raise ValueError("Invalid source split")
        return out
    return index(gzip.decompress(audio_blob)),index(image_blob),digests

def make_pairs(split,audio,images):
    pools=defaultdict(list)
    for ref,row in sorted(images.items()):
        pools[row["target"]["digit"]].append(ref)
    order=list(range(10))
    for digit in order:
        if not pools[digit]:
            raise ValueError(f"No image for digit {digit}")
        Random(seed(f"image-pool:{split}:{digit}")).shuffle(pools[digit])
    blocks=defaultdict(dict)
    for ref,row in sorted(audio.items()):
        group=(row["source"]["speaker"],Path(row["source"]["file"]).stem.rsplit("_",1)[-1])
        digit=row["target"]["digit"]
        if digit in blocks[group]:
            raise ValueError("Repeated digit in a speaker/take block")
        blocks[group][digit]=ref
    rows=[]
    for n,(group,voices) in enumerate(sorted(blocks.items())):
        if set(voices)!=set(order):
            raise ValueError("Audio block must contain one recording of each digit")
        gid=sha(f"{split}:{group[0]}:{group[1]}".encode())[:24]
        rng=Random(seed(gid))
        order=list(range(10))
        rng.shuffle(order)
        offset=rng.randrange(1,10)
        raster={d:pools[d][n%len(pools[d])] for d in order}
        for j,digit in enumerate(order):
            a=voices[digit]
            candidates=[(raster[digit],True),(raster[order[(j+offset)%10]],False)]
            rng.shuffle(candidates)
            for k,(i,match) in enumerate(candidates):
                rows.append({"schema":1,"id":f"paired-{gid}-{j:02d}{k}","mode":"paired-digits",
                             "task":"audio_image_agreement","split":split,"group":gid,
                             "input":{"request":REQUEST},"refs":{"audio":a,"image":i},
                             "target":{"match":match}})
    Random(seed(f"shuffle:{split}")).shuffle(rows)
    return rows

def verify_pairs(split,rows,audio,images):
    if not rows:
        raise ValueError("Empty pairing dataset")
    ids,pairs=set(),set()
    by_group=defaultdict(lambda:[Counter(),Counter()])
    all_audio,all_images=Counter(),Counter()
    for r in rows:
        a,i=r["refs"]["audio"],r["refs"]["image"]
        truth=r["target"]["match"]
        if r["split"]!=split or a not in audio or i not in images or audio[a]["split"]!=split or images[i]["split"]!=split:
            raise ValueError("Cross-split reference or missing split input")
        if type(truth) is not bool or truth!=(audio[a]["target"]["digit"]==images[i]["target"]["digit"]):
            raise ValueError(f"Invalid pair label: {r['id']}")
        if r["schema"]!=1 or r["mode"]!="paired-digits" or r["task"]!="audio_image_agreement" or r["input"]!={"request":REQUEST} or r["id"] in ids or (a,i) in pairs:
            raise ValueError("Invalid or duplicate pairing record")
        ac,ic=by_group[r["group"]]
        ac[a,truth]+=1
        ic[i,truth]+=1
        ids.add(r["id"])
        pairs.add((a,i))
        all_audio[a,truth]+=1
        all_images[i,truth]+=1
    for group,(ac,ic) in by_group.items():
        for tally in (ac,ic):
            if len(tally)!=20 or any(v!=1 or tally[k,not y]!=1 for (k,y),v in tally.items()):
                raise ValueError(f"One-modality imbalance in block {group}")
    if set(all_audio)!={(a,b) for a in audio for b in (False,True)} or any(c!=1 for c in all_audio.values()):
        raise ValueError("Poor audio coverage")
    if any(n!=all_images[k,not label] for (k,label),n in all_images.items()):
        raise ValueError("Image side imbalance")
    return {"rows":len(rows),"matches":sum(r["target"]["match"] for r in rows),
            "mismatches":sum(not r["target"]["match"] for r in rows),"groups":len(by_group)}

def model_input(row,audio,images):
    """Resolve feature content, discarding IDs, file names and constituent labels."""
    a=audio[row["refs"]["audio"]]["input"]
    i=images[row["refs"]["image"]]["input"]
    return {"request":REQUEST,"audio":a,"image":i}

def shard(root,split):
    return root/"data/paired-digits"/f"{split}.jsonl.gz"

def build(root):
    manifest={"schema":1,"license":LICENSE,"license_url":LICENSE_URL,"shards":{}}
    base=root/"data/paired-digits"
    base.mkdir(parents=True,exist_ok=True)
    for split in SPLITS:
        a,i,src=load_sources(root,split)
        rows=make_pairs(split,a,i)
        counts=verify_pairs(split,rows,a,i)
        f=shard(root,split)
        with f.open("wb") as raw:
            with gzip.GzipFile(filename="",fileobj=raw,mode="wb",mtime=0,compresslevel=6) as z:
                z.write(("".join(dump(r)+"\n" for r in rows)).encode())
        manifest["shards"][split]={**counts,"source_sha256":src,"sha256":sha(f.read_bytes())}
    (base/"manifest.json").write_bytes((json.dumps(manifest,indent=2,sort_keys=True)+"\n").encode())
    return verify(root)

def verify(root):
    manifest=json.loads((root/"data/paired-digits/manifest.json").read_bytes())
    if manifest["schema"]!=1 or manifest["license"]!=LICENSE or manifest["license_url"]!=LICENSE_URL or set(manifest["shards"])!=set(SPLITS):
        raise ValueError("Invalid paired-digits manifest")
    results={}
    for split in SPLITS:
        a,i,digests=load_sources(root,split)
        meta=manifest["shards"][split]
        raw=shard(root,split).read_bytes()
        if sha(raw)!=meta["sha256"] or meta["source_sha256"]!=digests:
            raise ValueError(f"Pair shard or source checksum failed: {split}")
        rows=[json.loads(l) for l in gzip.decompress(raw).splitlines()]
        actual=verify_pairs(split,rows,a,i)
        if any(actual[k]!=meta[k] for k in actual):
            raise ValueError(f"Pair manifest counts failed: {split}")
        results[split]=actual
    return results

def centroid(rows,field):
    sums={}
    counts=Counter()
    for row in rows.values():
        digit=row["target"]["digit"]
        x=[v for frame in row["input"][field] for v in frame]
        buf=sums.setdefault(digit,[0]*len(x))
        for j,v in enumerate(x):
            buf[j]+=v
        counts[digit]+=1
    return {k:[v/counts[k] for v in s] for k,s in sums.items()}

def predictions(rows,field,centroids):
    out={}
    for ref,row in rows.items():
        x=[v for frame in row["input"][field] for v in frame]
        out[ref]=min(centroids,key=lambda k:(sum((v-c)**2 for v,c in zip(x,centroids[k])),k))
    return out

def baseline(root):
    verify(root)
    a,i,_=load_sources(root,"train")
    ac,ic=centroid(a,"log_bands"),centroid(i,"pixels")
    report={"method":"independent_train_centroids_then_compare","training_split":"train","results":{}}
    for split in ("validation","test"):
        a,i,_=load_sources(root,split)
        ap,ip=predictions(a,"log_bands",ac),predictions(i,"pixels",ic)
        rows=[json.loads(l) for l in gzip.decompress(shard(root,split).read_bytes()).splitlines()]
        correct=Counter()
        pairs=defaultdict(list)
        for row in rows:
            ar,ir=row["refs"]["audio"],row["refs"]["image"]
            y=row["target"]["match"]
            hit=(ap[ar]==ip[ir])==y
            correct["both"]+=hit
            # Each reference receives the same fixed prediction in its two rows.
            correct["audio_only_control"]+=(ap[ar]%2==0)==y
            correct["image_only_control"]+=(ip[ir]%2==0)==y
            pairs[ar].append(hit)
        report["results"][split]={"rows":len(rows),"row_accuracy":{k:v/len(rows) for k,v in correct.items()},
                                  "both_correct_per_audio_pair":sum(all(v) for v in pairs.values())/len(pairs)}
    return report

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command",choices=("build","verify","baseline"))
    args=parser.parse_args()
    f={"build":build,"verify":verify,"baseline":baseline}[args.command]
    print(json.dumps(f(ROOT),indent=2,sort_keys=True))

if __name__=="__main__":
    main()
