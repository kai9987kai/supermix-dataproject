"""Create and audit spelling-controlled WordNet multiple-choice examples."""
from __future__ import annotations
import argparse
from collections import Counter, defaultdict
from difflib import SequenceMatcher
from functools import lru_cache
import gzip
import json
from pathlib import Path
from random import Random

from lexical import ARCHIVE_SHA, LICENSE, POS, SOURCE, SPLITS, TASKS, components, dig, dump, key, load_archive

ROOT=Path(__file__).resolve().parent
QUOTA={"train":4400,"validation":1100,"test":1100}
RULE="same length and unigram/bigram overlap stats; zero shared trigrams; matching endpoint flags"

@lru_cache(maxsize=250_000)
def grams(w,n):
    return frozenset(w[i:i+n] for i in range(len(w)-n+1))

def zero_trigram(a,b):
    return not grams(a,3)&grams(b,3)

def signature(a,b):
    # The numerator and denominator of 1- and 2-gram Jaccard ties across choices.
    u,v=grams(b,1),grams(b,2)
    return (len(b),len(u),len(v),len(grams(a,1)&u),len(grams(a,2)&v),a[0]==b[0],a[-1]==b[-1])

def make_rows(senses):
    assignment=components(senses)
    pools=defaultdict(set)
    member=defaultdict(set)
    for sid,(words,_) in senses.items():
        pos=sid[0]
        for w in words:
            pools[assignment[w],pos,len(w),len(grams(w,1)),len(grams(w,2))].add(w)
            member[w,pos].add(sid)
    pools={k:sorted(p) for k,p in pools.items()}

    @lru_cache(maxsize=100_000)
    def ancestor_words(sid):
        stack=list(senses[sid][1])
        seen={sid}
        out=set()
        while stack:
            p=stack.pop()
            if p not in senses or p in seen:
                continue
            seen.add(p)
            w,e=senses[p]
            out.update(w)
            stack.extend(e)
        return frozenset(out)

    rows={s:[] for s in SPLITS}
    counts=Counter()
    used=set()
    for sid in sorted(senses,key=lambda k:key("lexhard:"+k)):
        words,edges=senses[sid]
        pos=sid[0]
        split=assignment[words[0]]
        if all(counts[split,t]>=QUOTA[split] for t in TASKS):
            continue
        rng=Random(key("lexhard:"+sid))
        prompts=list(words)
        rng.shuffle(prompts)
        for task in TASKS:
            if counts[split,task]>=QUOTA[split] or (task=="broader_category" and pos not in "nv"):
                continue
            produced=False
            for lemma in prompts[:5]:
                blocked={w for x in member[lemma,pos] for w in senses[x][0]}
                if task=="synonym":
                    possibilities=[(w,None) for w in words if w!=lemma]
                    request="Which option shares a WordNet sense with this lemma?"
                else:
                    possibilities=[(w,p) for p in edges if p in senses
                                   for w in senses[p][0] if assignment[w]==split and w not in blocked]
                    if not possibilities:
                        continue
                    for x in member[lemma,pos]:
                        blocked.update(ancestor_words(x))
                    request="Which option names a broader WordNet category for this lemma?"
                rng.shuffle(possibilities)
                for answer,parent in possibilities[:9]:
                    ukey=(task,pos,lemma,answer)
                    if ukey in used or not zero_trigram(lemma,answer):
                        continue
                    sig=signature(lemma,answer)
                    pool=pools[split,pos,*sig[:3]]
                    if len(pool)<4:
                        continue
                    rivals=[]
                    # Deterministic bounded sample; compare candidates of the same word shape.
                    for j in rng.sample(range(len(pool)),min(len(pool),620)):
                        rival=pool[j]
                        if rival==answer or rival in blocked or not zero_trigram(lemma,rival):
                            continue
                        if signature(lemma,rival)==sig:
                            rivals.append(rival)
                            if len(rivals)==3:
                                break
                    if len(rivals)!=3:
                        continue
                    rivals.append(answer)
                    rng.shuffle(rivals)
                    rows[split].append({
                        "schema":1,"id":f"wnhard-{sid}-{task}","mode":"text","task":task,
                        "group":sid,"split":split,"input":{"request":request,"lemma":lemma,
                        "part_of_speech":POS[pos],"choices":rivals},"target":{"choice":answer},
                        "source":{"kind":"licensed","dataset":"Princeton WordNet 3.0","url":SOURCE,
                                  "license":LICENSE,"synset":sid,
                                  **({"broader_synset":parent} if parent else {})}
                    })
                    counts[split,task]+=1
                    used.add(ukey)
                    produced=True
                    break
                if produced:
                    break
    for split in SPLITS:
        Random(key("reorder:"+split)).shuffle(rows[split])
    return rows

def verify_rows(rows):
    if set(rows)!=set(SPLITS):
        raise ValueError("Unexpected lexical-hard splits")
    ids=set()
    words={}
    counts={}
    for split in SPLITS:
        report=Counter()
        for r in rows[split]:
            x=r["input"]
            w=x["lemma"]
            choices=x["choices"]
            if (r["schema"]!=1 or r["mode"]!="text" or r["task"] not in TASKS or r["split"]!=split
                or len(choices)!=4 or len(set(choices))!=4 or w in choices
                or r["target"]["choice"] not in choices or r["id"] in ids
                or x["part_of_speech"] not in POS.values()):
                raise ValueError("Malformed lexical-hard example")
            if len({signature(w,v) for v in choices})!=1 or not all(zero_trigram(w,v) for v in choices):
                raise ValueError(f"Uncontrolled spelling feature in {r['id']}")
            for term in [w,*choices]:
                if words.setdefault(term,split)!=split:
                    raise ValueError(f"Lexical-hard split leakage: {term}")
            report[r["task"]]+=1
            ids.add(r["id"])
        counts[split]=dict(report)
    return counts

def fractional_hit(choices,values,gold):
    best=max(values)
    winners=[w for w,v in zip(choices,values) if v==best]
    return 1/len(winners) if gold in winners else 0.0

def scores(rows):
    acc=defaultdict(Counter)
    def jaccard(a,b,n):
        x,y=grams(a,n),grams(b,n)
        return len(x&y)/len(x|y) if x|y else 0
    for r in rows:
        x=r["input"]
        name,opts=x["lemma"],x["choices"]
        gold=r["target"]["choice"]
        k=r["task"]
        acc[k]["rows"]+=1
        acc[k]["ngram"]+=fractional_hit(opts,[tuple(jaccard(name,b,n) for n in (3,2,1)) for b in opts],gold)
        acc[k]["sequence"]+=fractional_hit(opts,[SequenceMatcher(None,name,b,autojunk=False).ratio() for b in opts],gold)
    return {k:{"rows":v["rows"],"ngram_accuracy":v["ngram"]/v["rows"],
               "sequence_accuracy":v["sequence"]/v["rows"]} for k,v in sorted(acc.items())}

def build(base,archive):
    senses,licence=load_archive(archive)
    rows=make_rows(senses)
    results=verify_rows(rows)
    base.mkdir(parents=True,exist_ok=True)
    report={"version":1,"license":LICENSE,"archive_sha256":ARCHIVE_SHA,"constraint":RULE,
            "license_sha256":dig(licence),"shards":{}}
    (base/"LICENSE-WORDNET.txt").write_bytes(licence)
    for split,items in rows.items():
        if set(results[split])!=set(TASKS):
            raise ValueError("Empty task or split")
        f=base/f"{split}.jsonl.gz"
        with f.open("wb") as h:
            with gzip.GzipFile(filename="",fileobj=h,mode="wb",mtime=0,compresslevel=6) as z:
                z.write(("".join(dump(r)+"\n" for r in items)).encode())
        report["shards"][split]={"rows":len(items),"tasks":results[split],"sha256":dig(f.read_bytes())}
    (base/"manifest.json").write_bytes((json.dumps(report,indent=2,sort_keys=True)+"\n").encode())
    return results

def load(base):
    m=json.loads((base/"manifest.json").read_bytes())
    if (m["version"]!=1 or m["license"]!=LICENSE or m["archive_sha256"]!=ARCHIVE_SHA
        or m["constraint"]!=RULE or dig((base/"LICENSE-WORDNET.txt").read_bytes())!=m["license_sha256"]
        or set(m["shards"])!=set(SPLITS)):
        raise ValueError("Invalid lexical-hard manifest")
    rows={}
    for split in SPLITS:
        raw=(base/f"{split}.jsonl.gz").read_bytes()
        if dig(raw)!=m["shards"][split]["sha256"]:
            raise ValueError(f"Invalid lexical-hard shard: {split}")
        rows[split]=[json.loads(line) for line in gzip.decompress(raw).splitlines()]
    for split,c in verify_rows(rows).items():
        if c!=m["shards"][split]["tasks"] or sum(c.values())!=m["shards"][split]["rows"]:
            raise ValueError("Lexical-hard counts mismatch")
    return rows

def benchmark(root):
    hard=load(root/"data/lexical-hard")
    base=root/"data/lexical"
    metadata=json.loads((base/"manifest.json").read_bytes())
    orig={}
    for split in SPLITS:
        orig[split]=[]
        for task in TASKS:
            k=f"{split}-{task}.jsonl.gz"
            blob=(base/k).read_bytes()
            if dig(blob)!=metadata["shards"][k]["sha256"]:
                raise ValueError(f"Original lexical shard mismatch: {k}")
            orig[split].extend(json.loads(line) for line in gzip.decompress(blob).splitlines())
    words={}
    for dataset in (orig,hard):
        for split,rows in dataset.items():
            for row in rows:
                x=row["input"]
                for w in [x["lemma"],*x["choices"]]:
                    if words.setdefault(w,split)!=split:
                        raise ValueError(f"Lexical leakage across snapshots: {w}")
    return {"scoring":"Expected accuracy with uniform tie-breaking",
            "original":{s:scores(orig[s]) for s in ("validation","test")},
            "matched":{s:scores(hard[s]) for s in ("validation","test")}}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("command",choices=("build","verify","benchmark"))
    p.add_argument("--archive",type=Path)
    args=p.parse_args()
    base=ROOT/"data/lexical-hard"
    if args.command=="build":
        result=build(base,args.archive)
    elif args.command=="verify":
        result=verify_rows(load(base))
    else:
        result=benchmark(ROOT)
    print(json.dumps(result,indent=2,sort_keys=True))

if __name__=="__main__":
    main()
