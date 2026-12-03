"""Make split-safe WordNet synonym and broader-category training questions."""
from __future__ import annotations
import argparse
from collections import Counter, defaultdict
from functools import lru_cache
import gzip
import hashlib
import io
import json
from pathlib import Path
from random import Random
import re
import tarfile
from urllib.request import build_opener, HTTPRedirectHandler, Request

ROOT = Path(__file__).resolve().parent
URL = "https://wordnetcode.princeton.edu/3.0/WordNet-3.0.tar.gz"
ARCHIVE_SHA = "640db279c949a88f61f851dd54ebbb22d003f8b90b85267042ef85a3781d3a52"
LICENSE = "LicenseRef-Princeton-WordNet-3.0"
SOURCE = "https://wordnet.princeton.edu/"
SPLITS = ("train","validation","test")
TASKS = ("synonym","broader_category")
POS = {"n":"noun", "v":"verb", "a":"adjective", "r":"adverb"}
FILES = {"n":"noun","v":"verb","a":"adj","r":"adv"}

def dig(raw):
    return hashlib.sha256(raw).hexdigest()

def dump(obj):
    return json.dumps(obj,sort_keys=True,separators=(",",":"),allow_nan=False)

def key(value):
    return int(dig(value.encode())[:16],16)

def parse_lines(lines,pos):
    out={}
    for line in lines:
        if not re.match(r"^[0-9]{8} ",line):
            continue
        fields=line.split("|",1)[0].split()
        count=int(fields[3],16)
        words=[]
        for j in range(count):
            word=fields[4+2*j].lower().replace("_"," ")
            if re.fullmatch(r"[a-z]+(?:[ -][a-z]+){0,3}",word) and len(word)<=40:
                words.append(word)
        words=tuple(dict.fromkeys(words))
        if not words:
            continue
        at=4+2*count
        pointers=int(fields[at])
        parents=[]
        for j in range(pointers):
            sym,offset,kind,addr=fields[at+1+4*j:at+5+4*j]
            if sym in ("@","@i") and addr=="0000":
                parents.append(f"{'a' if kind=='s' else kind}:{offset}")
        out[f"{pos}:{fields[0]}"]=(words,tuple(parents))
    return out

class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None

def load_archive(path):
    limit=20_000_000
    if path:
        with path.open("rb") as f:
            raw=f.read(limit+1)
    else:
        q=Request(URL, headers={"User-Agent":"SupermixDataProject/0.1 (+https://github.com/kai9987kai/supermix-dataproject)"})
        with build_opener(NoRedirect).open(q,timeout=30) as f:
            raw=f.read(limit+1)
    if len(raw)>limit or dig(raw)!=ARCHIVE_SHA:
        raise ValueError("Unexpected WordNet archive SHA-256 or size")
    with tarfile.open(fileobj=io.BytesIO(raw),mode="r:gz") as archive:
        def member(name):
            item=archive.getmember("WordNet-3.0/"+name)
            if not item.isfile() or item.size>limit:
                raise ValueError("Unexpected WordNet archive member")
            with archive.extractfile(item) as f:
                return f.read()
        senses={}
        for pos,name in FILES.items():
            senses.update(parse_lines(member("dict/data."+name).decode("ascii").splitlines(),pos))
        licence=member("LICENSE")
    return senses,licence

def components(senses):
    # Identity is the normalised lemma, even when reused in another part of speech.
    links={}
    def find(w):
        links.setdefault(w,w)
        while links[w]!=w:
            links[w]=links[links[w]]
            w=links[w]
        return w
    for words,_ in senses.values():
        for w in words[1:]:
            a,b=find(words[0]),find(w)
            links[max(a,b)]=min(a,b)
        find(words[0])
    out={}
    for w in links:
        root=find(w)
        bucket=key("wordnet3:"+root)%100
        out[w]="train" if bucket<70 else "validation" if bucket<85 else "test"
    return out

def make_rows(senses,limit=24000):
    assignment=components(senses)
    vocab=defaultdict(set)
    memberships=defaultdict(set)
    for sid,(words,_) in senses.items():
        pos=sid[0]
        for w in words:
            vocab[assignment[w],pos].add(w)
            memberships[w,pos].add(sid)
    vocab={k:sorted(v) for k,v in vocab.items()}

    @lru_cache(maxsize=100_000)
    def ancestor_words(sid):
        seen={sid}
        queue=list(senses[sid][1])
        out=set()
        while queue:
            parent=queue.pop()
            if parent in seen or parent not in senses:
                continue
            seen.add(parent)
            words,edges=senses[parent]
            out.update(words)
            queue.extend(edges)
        return frozenset(out)

    quotas = {s:limit*p//200 for s,p in (("train",70),("validation",15),("test",15))}
    sizes=Counter()
    rows=[]
    for sid in sorted(senses,key=lambda s:key("order:"+s)):
        words,edges=senses[sid]
        pos=sid[0]
        split=assignment[words[0]]
        pool=vocab[split,pos]
        if len(pool)<4:
            continue
        rng=Random(key(sid))
        lemma=rng.choice(words)
        for task in TASKS:
            if sizes[split,task]>=quotas[split]:
                continue
            blocked={w for s in memberships[lemma,pos] for w in senses[s][0]}
            parent=None
            if task=="synonym":
                choices=[w for w in words if w!=lemma]
                if not choices:
                    continue
                answer=rng.choice(choices)
                request="Which option shares a WordNet sense with this lemma?"
            else:
                if pos not in {"n","v"}:
                    continue
                choices=[(w,p) for p in edges if p in senses
                         for w in senses[p][0] if assignment[w]==split and w not in blocked]
                if not choices:
                    continue
                answer,parent=rng.choice(choices)
                for s in memberships[lemma,pos]:
                    blocked.update(ancestor_words(s))
                request="Which option names a broader WordNet category for this lemma?"
            blocked.add(answer)
            options=[]
            while len(options)<3:
                if len(blocked)+len(options)>=len(pool)+3:
                    break
                # Bound work even if a tiny fixture has too few eligible choices.
                for _ in range(128):
                    w=rng.choice(pool)
                    if w not in blocked and w not in options:
                        options.append(w)
                        break
                else:
                    break
            if len(options)!=3:
                continue
            options.append(answer)
            rng.shuffle(options)
            rows.append({
                "schema":1,"mode":"text","task":task,"split":split,"id":f"wn3-{sid}-{task}",
                "group":sid,"input":{"request":request,"lemma":lemma,"part_of_speech":POS[pos],"choices":options},
                "target":{"choice":answer},
                "source":{"kind":"licensed","dataset":"Princeton WordNet 3.0","license":LICENSE,
                          "url":SOURCE,"synset":sid,**({"broader_synset":parent} if parent else {})}
            })
            sizes[split,task]+=1
    return rows

def verify_rows(rows):
    counts=Counter()
    used={}
    ids=set()
    for r in rows:
        split,task=r["split"],r["task"]
        x=r["input"]
        choices=x["choices"]
        if (split not in SPLITS or task not in TASKS or len(choices)!=4 or len(set(choices))!=4
            or x["lemma"] in choices or x["part_of_speech"] not in POS.values()
            or r["target"]["choice"] not in choices or r["id"] in ids
            or r["schema"]!=1 or r["mode"]!="text" or r["source"]["license"]!=LICENSE):
            raise ValueError(f"Invalid lexical row: {r['id']}")
        ids.add(r["id"])
        for w in [x["lemma"],*choices]:
            if used.setdefault(w,split)!=split:
                raise ValueError(f"Lemma split leakage: {w}")
        counts[f"{split}/{task}"]+=1
    return dict(counts)

def build(path,archive):
    senses,license_bytes=load_archive(archive)
    rows=make_rows(senses)
    counts=verify_rows(rows)
    path.mkdir(parents=True,exist_ok=True)
    (path/"LICENSE-WORDNET.txt").write_bytes(license_bytes)
    report={"version":1,"source_archive":URL,"source_sha256":ARCHIVE_SHA,
            "license":LICENSE,"license_sha256":dig(license_bytes),"shards":{}}
    for split in SPLITS:
        for task in TASKS:
            names=f"{split}-{task}.jsonl.gz"
            subset=[r for r in rows if (r["split"],r["task"])==(split,task)]
            if not subset:
                raise ValueError(f"Missing split/task: {split}/{task}")
            payload=("".join(dump(r)+"\n" for r in subset)).encode()
            with (path/names).open("wb") as f:
                with gzip.GzipFile(filename="",fileobj=f,mode="wb",mtime=0,compresslevel=6) as z:
                    z.write(payload)
            report["shards"][names]={"rows":counts[f"{split}/{task}"],"sha256":dig((path/names).read_bytes()),
                                      "answer_slots":[sum(r["input"]["choices"][i]==r["target"]["choice"] for r in subset) for i in range(4)]}
    (path/"manifest.json").write_bytes((json.dumps(report,indent=2,sort_keys=True)+"\n").encode())
    return verify(path)

def verify(path):
    report=json.loads((path/"manifest.json").read_bytes())
    expected={f"{s}-{t}.jsonl.gz":(s,t) for s in SPLITS for t in TASKS}
    if (report["version"]!=1 or report["source_archive"]!=URL or report["source_sha256"]!=ARCHIVE_SHA
        or report["license"]!=LICENSE or report["license_sha256"]!=dig((path/"LICENSE-WORDNET.txt").read_bytes())
        or set(expected)!=set(report["shards"])):
        raise ValueError("Invalid lexical manifest")
    rows=[]
    for name,(split,task) in expected.items():
        raw=(path/name).read_bytes()
        meta=report["shards"][name]
        if dig(raw)!=meta["sha256"]:
            raise ValueError(f"Shard checksum failed: {name}")
        subset=[json.loads(l) for l in gzip.decompress(raw).splitlines()]
        if len(subset)!=meta["rows"] or any((r["split"],r["task"])!=(split,task) for r in subset):
            raise ValueError(f"Shard split or count failed: {name}")
        rows.extend(subset)
    return verify_rows(rows)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("command",choices=("import","verify"))
    p.add_argument("--archive",type=Path)
    args=p.parse_args()
    target=ROOT/"data/lexical"
    print(json.dumps(build(target,args.archive) if args.command=="import" else verify(target),sort_keys=True))

if __name__=="__main__":
    main()
