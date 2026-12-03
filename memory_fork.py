"""Counterfactual event sequences for testing memory at a final fork."""
from __future__ import annotations
from collections import Counter, defaultdict
import gzip
import hashlib
import json
from pathlib import Path
from random import Random

ROOT=Path(__file__).resolve().parent
SEED=260311
SIZES={"train":3200,"validation":800,"test":800}
LICENSE="CC0-1.0"
CUES={"cue_left":"left","cue_right":"right"}
OTHER=("wait","decoy_left","decoy_right","static","swap")
REQUEST=("At the fork, choose left or right. The first cue sets the direction. "
         "Each swap reverses it. Ignore wait, decoy and static events.")

def digest(raw):
    return hashlib.sha256(raw).hexdigest()

def dump(obj):
    return json.dumps(obj,sort_keys=True,separators=(",",":"),allow_nan=False)

def solve(events):
    if len(events)<3 or events[0] not in CUES or events[-1]!="fork" or any(x not in OTHER for x in events[1:-1]):
        raise ValueError("Invalid cue/order/event sequence")
    right=events[0]=="cue_right"
    for x in events[1:-1]:
        if x=="swap":
            right=not right
    return "right" if right else "left"

def generate(seed=SEED,sizes=SIZES):
    rng=Random(seed)
    all_events=set()
    out={}
    for split,n in sizes.items():
        rows=[]
        for j in range(n):
            long=split=="test" and j%4>=2
            cohort="long" if long else "familiar"
            intervention="cue" if j%2==0 else "swap"
            for _ in range(1200):
                length=rng.randint(36,64) if long else rng.randint(8,24)
                events=[rng.choice(tuple(CUES))]
                events+=rng.choices(OTHER,weights=(7,3,3,2,2),k=length-2)
                events.append("fork")
                changed=events.copy()
                if intervention=="cue":
                    changed[0]=next(x for x in CUES if x!=events[0])
                else:
                    edit=rng.randint(1,min(6,length-17) if long else length-2)
                    events[edit]="wait"
                    changed[edit]="swap"
                signatures=[tuple(x) for x in (events,changed)]
                if not any(t in all_events for t in signatures):
                    break
            else:
                raise ValueError("Could not sample a unique paired trace")
            all_events.update(signatures)
            group=digest(dump(sorted(signatures)).encode())
            variants=[events,changed]
            rng.shuffle(variants)
            for side,seq in enumerate(variants):
                rows.append({
                    "schema":1,"id":f"fork-{group[:24]}-{side}","group":group,
                    "mode":"environment","task":"delayed_fork","split":split,
                    "input":{"request":REQUEST,"events":seq},"target":{"direction":solve(seq)},
                    "pair":{"id":group,"side":side,"intervention":intervention},
                    "source":{"kind":"synthetic","license":LICENSE,"generator":"memory_fork.py:generate/v1",
                              "cohort":cohort}
                })
        rng.shuffle(rows)
        out[split]=rows
    return out

def validate(dataset):
    if set(dataset)!=set(SIZES):
        raise ValueError("Unexpected memory split")
    seen=set()
    ids=set()
    groups=set()
    counts={}
    for split,rows in dataset.items():
        pairs=defaultdict(list)
        cohorts=Counter()
        for r in rows:
            seq=r["input"]["events"]
            source=r["source"]
            label=r["target"]["direction"]
            cohort=source["cohort"]
            is_long=cohort=="long"
            expected_right=(seq[0]=="cue_right") ^ (seq.count("swap")%2==1)
            if (r["id"] in ids or tuple(seq) in seen or r["split"]!=split or r["mode"]!="environment"
                or r["schema"]!=1 or r["task"]!="delayed_fork" or r["input"]["request"]!=REQUEST
                or label!=solve(seq) or (label=="right")!=expected_right
                or r["group"]!=r["pair"]["id"] or source["license"]!=LICENSE
                or cohort not in ("familiar","long")
                or (is_long and (split!="test" or not 36<=len(seq)<=64))
                or (not is_long and not 8<=len(seq)<=24)):
                raise ValueError("Bad memory-fork row")
            pairs[r["group"]].append(r)
            seen.add(tuple(seq));ids.add(r["id"]);cohorts[cohort]+=1
        if not pairs:
            raise ValueError("Empty memory dataset")
        for gid,p in pairs.items():
            if gid in groups or len(p)!=2 or {r["pair"]["side"] for r in p}!={0,1} or p[0]["source"]!=p[1]["source"]:
                raise ValueError("Missing or reused memory pair")
            a,b=(r["input"]["events"] for r in p)
            change=[(i,x,y) for i,(x,y) in enumerate(zip(a,b)) if x!=y]
            intervention=p[0]["pair"]["intervention"]
            if (len(a)!=len(b) or len(change)!=1 or p[0]["target"]==p[1]["target"]
                or intervention!=p[1]["pair"]["intervention"]
                or gid!=digest(dump(sorted([a,b])).encode())
                or (p[0]["source"]["cohort"]=="long" and a[-16:]!=b[-16:])):
                raise ValueError("Invalid counterfactual or unequal long suffixes")
            i,x,y=change[0]
            if not (intervention=="cue" and i==0 and {x,y}==set(CUES) or
                    intervention=="swap" and i>0 and {x,y}=={"wait","swap"}):
                raise ValueError("Wrong declared memory intervention")
            groups.add(gid)
        counts[split]={"rows":len(rows),"pairs":len(pairs),"long":cohorts["long"],"familiar":cohorts["familiar"]}
    return counts

def baseline(dataset):
    report={}
    def predict(seq,k):
        right=False
        for e in seq[-k:]:
            if e in CUES:
                right=e=="cue_right"
            elif e=="swap":
                right=not right
        return "right" if right else "left"
    for split in ("validation","test"):
        cohorts=defaultdict(list)
        for r in dataset[split]:
            cohorts[r["source"]["cohort"]].append(r)
        results={}
        for cohort,rows in cohorts.items():
            stats={"rows":len(rows),"full_history_accuracy":
                   sum(solve(r["input"]["events"])==r["target"]["direction"] for r in rows)/len(rows)}
            for k in (1,4,16):
                pairs=defaultdict(list)
                for r in rows:
                    pairs[r["group"]].append(predict(r["input"]["events"],k)==r["target"]["direction"])
                stats[f"last_{k}_row_accuracy"]=sum(sum(x) for x in pairs.values())/len(rows)
                stats[f"last_{k}_both_correct"]=sum(all(x) for x in pairs.values())/len(pairs)
            results[cohort]=stats
        report[split]=results
    return report

def build(base):
    data=generate()
    stats=validate(data)
    base.mkdir(parents=True,exist_ok=True)
    m={"schema":1,"seed":SEED,"license":LICENSE,"shards":{}}
    for split,rows in data.items():
        f=base/f"{split}.jsonl.gz"
        with f.open("wb") as raw:
            with gzip.GzipFile(filename="",fileobj=raw,mode="wb",mtime=0,compresslevel=6) as z:
                z.write(("".join(dump(r)+"\n" for r in rows)).encode())
        m["shards"][split]={**stats[split],"sha256":digest(f.read_bytes())}
    for p,obj in (("manifest.json",m),("baseline.json",baseline(data))):
        (base/p).write_bytes((json.dumps(obj,indent=2,sort_keys=True)+"\n").encode())
    return stats

def verify(base):
    m=json.loads((base/"manifest.json").read_bytes())
    if m["schema"]!=1 or m["seed"]!=SEED or m["license"]!=LICENSE or set(m["shards"])!=set(SIZES):
        raise ValueError("Invalid manifest")
    rows={}
    for split in SIZES:
        raw=(base/f"{split}.jsonl.gz").read_bytes()
        if digest(raw)!=m["shards"][split]["sha256"]:
            raise ValueError("Memory shard checksum mismatch")
        rows[split]=[json.loads(line) for line in gzip.decompress(raw).splitlines()]
    stats=validate(rows)
    for split,actual in stats.items():
        if actual["pairs"]!=SIZES[split] or any(m["shards"][split][k]!=v for k,v in actual.items()):
            raise ValueError("Memory shard count mismatch")
    if baseline(rows)!=json.loads((base/"baseline.json").read_bytes()):
        raise ValueError("Recorded baselines do not reproduce")
    return stats

if __name__=="__main__":
    import argparse
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("command",choices=("build","verify"))
    base=ROOT/"data/memory-fork"
    print(json.dumps({"build":build,"verify":verify}[p.parse_args().command](base),sort_keys=True))
