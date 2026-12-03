"""Small, dependency-free SUPERMIX dataset builder."""
from __future__ import annotations
import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import io
import json
import math
from pathlib import Path, PurePosixPath
import re
import struct
import time
from urllib.parse import urlsplit
from urllib.request import build_opener, HTTPRedirectHandler, Request
import wave
import zlib
from recipes import add_v2
from fusion import add_fusion
from contrast import add_contrast, validate_pairs

SINGLE_MODES = ("text", "code", "image", "audio", "table", "motion", "mesh")
MODES = SINGLE_MODES + ("fusion", "contrast")
SPLITS = ("train", "validation", "test")
USER_AGENT = "SupermixDataProject/0.1 (+https://github.com/kai9987kai/supermix-dataproject)"
WIKI = "https://www.wikidata.org"
LICENSE = WIKI + "/wiki/Wikidata:Licensing"
QIDS = ("Q405", "Q111", "Q319", "Q193", "Q313", "Q525", "Q308", "Q2", "Q340", "Q324",
        "Q339", "Q544", "Q634", "Q15", "Q48", "Q51", "Q46", "Q49", "Q18", "Q3960")

def digest(data):
    return hashlib.sha256(data).hexdigest()

def jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8", newline="\n") as f:
        for row in rows:
            f.write(json.dumps(row, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n")
    tmp.replace(path)

def png(size, color, shape):
    def chunk(kind, data):
        item = kind + data
        return struct.pack(">I", len(data)) + item + struct.pack(">I", zlib.crc32(item))
    def pixel(x, y):
        xx, yy = x - size // 2, y - size // 2
        inside = {"disc": xx*xx+yy*yy <= 16**2, "square": max(abs(xx),abs(yy)) <= 14,
                  "diamond": abs(xx)+abs(yy) <= 19}[shape]
        return bytes(color if inside else (18, 22, 34))
    raw = b"".join(b"\0" + b"".join(pixel(x,y) for x in range(size)) for y in range(size))
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR",struct.pack(">IIBBBBB",size,size,8,2,0,0,0)) + chunk(b"IDAT",zlib.compress(raw)) + chunk(b"IEND",b"")

def wav(hz, n=2):
    rate = 8000
    samples = []
    for i in range(rate):
        t = i / rate
        phase = (t % (1/n)) * n
        env = min(1, phase * 30, max(0, (0.7-phase)*30))
        samples.append(round(6500 * env * math.sin(2 * math.pi * hz * t)))
    buf = io.BytesIO()
    with wave.open(buf,"wb") as out:
        out.setparams((1,2,rate,0,"NONE","not compressed"))
        out.writeframes(struct.pack("<"+"h"*len(samples),*samples))
    return buf.getvalue()

def asset(root, mode, key, ext, data):
    rel = f"assets/{mode}/{key}.{ext}"
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return {"path": rel, "sha256": digest(data), "bytes": len(data)}

def generate(root):
    # A scenario stays wholly in one split, including all its paired modalities.
    scenes = [
        ("amber", "disc", (239,163,43), 220, 2, "train"),
        ("aqua", "diamond", (54,197,201), 310, 3, "train"),
        ("violet", "square", (153,98,217), 370, 4, "train"),
        ("coral", "disc", (236,106,101), 430, 5, "validation"),
        ("lime", "diamond", (172,212,71), 510, 6, "test"),
    ]
    collections = {(m,s):[] for m in MODES for s in SPLITS}
    for scene_idx, (name, shape, rgb, hz, _old_count, split) in enumerate(scenes):
        for variant in range(2):
            n = 2 + 2*scene_idx + variant
            group = f"scene-{name}"
            key = f"{name}-{variant}"
            def add(mode, task, x, y, a=None):
                row = {"schema": 1, "id": f"{mode}-{key}", "group": group, "split": split,
                       "mode": mode, "task": task, "input": x, "target": y,
                       "source": {"kind":"synthetic","generator":"dataproject.py:generate/v1",
                                  "license":"CC0-1.0","license_url":"https://creativecommons.org/publicdomain/zero/1.0/"}}
                if a: row["asset"] = a
                collections[mode, split].append(row)
            positions = [[i,i*n] for i in range(5)]
            add("text","instruction",{"text":f"A sensor ticks every {n} seconds. The first tick is now. How many seconds until the fourth tick?"},{"text":str(3*n)})
            add("code","function_synthesis",{"language":"python","prompt":f"Write ticks(start) returning {n} successive integers beginning at start."},{"code":f"def ticks(start):\n    return list(range(start, start + {n}))\n","examples":[{"args":[4],"returns":list(range(4,4+n))}]})
            add("image","caption",{"request":"Describe the central flat shape."},{"text":f"A centred {name} {shape} on a dark background."},asset(root,"image",key,"png",png(64+8*variant,rgb,shape)))
            add("audio","count_pulses",{"request":"Count audible tone pulses.","sample_rate":8000},{"pulse_count":n},asset(root,"audio",key,"wav",wav(hz+variant*20,n)))
            add("table","aggregation",{"columns":["bin","count"],"rows":[["A",n],["B",n+2],["C",2]],"question":"What is the total count?"},{"total":2*n+4})
            add("motion","next_position",{"axes":["frame","x"],"observations":positions[:4]},{"next":positions[4]})
            obj = f"o prism\nv 0 0 0\nv 1 0 0\nv 0 1 0\nv 0 0 {n}\nv 1 0 {n}\nv 0 1 {n}\nf 3 2 1\nf 4 5 6\nf 1 2 5 4\nf 2 3 6 5\nf 3 1 4 6\n"
            add("mesh","geometry_qa",{"format":"obj","question":"What is the Z span?"},{"z_span":n,"vertices":6,"faces":5},asset(root,"mesh",key,"obj",obj.encode()))
    add_v2(root, collections, asset, png, wav)
    add_fusion(root, collections, asset, png, wav)
    add_contrast(root, collections, asset, png, wav)
    for (mode,split), rows in collections.items():
        jsonl(root / "data" / mode / f"{split}.jsonl", rows)

class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None

def download(url, max_bytes):
    parts = urlsplit(url)
    if parts.scheme != "https" or parts.netloc != "www.wikidata.org" or parts.query or parts.fragment:
        raise ValueError("Only the Wikidata HTTPS origin is allowed")
    if parts.path != "/robots.txt" and not re.fullmatch(r"/wiki/Special:EntityData/Q[1-9][0-9]{0,10}\.json", parts.path):
        raise ValueError("Unsupported Wikidata path")
    request = Request(url, headers={"User-Agent":USER_AGENT, "Accept":"application/json" if parts.path.endswith(".json") else "text/plain"})
    with build_opener(NoRedirect).open(request,timeout=15) as response:
        expected = "application/json" if parts.path.endswith(".json") else "text/plain"
        if response.headers.get_content_type() != expected:
            raise ValueError(f"Unexpected response content type for {parts.path}")
        data = response.read(max_bytes+1)
    if len(data)>max_bytes:
        raise ValueError("Response exceeds byte limit")
    return data

def robots_allowed(rules, url):
    # Support the wildcard and longest-match rules used by Wikidata.
    groups, agents, directives = [], [], []
    for line in rules.splitlines():
        key, _, value = line.split("#",1)[0].partition(":")
        key, value = key.strip().lower(), value.strip()
        if key == "user-agent":
            if directives:
                groups.append((agents,directives))
                agents, directives = [], []
            agents.append(value.lower())
        elif key in {"allow","disallow"} and agents:
            directives.append((key,value))
    if agents:
        groups.append((agents,directives))
    token = USER_AGENT.split("/",1)[0].lower()
    ranked = [(max((len(a) if a != "*" else 0 for a in aa if a in (token,"*")),default=-1), dd) for aa,dd in groups]
    top = max((n for n,_ in ranked),default=-1)
    if top < 0:
        return False
    path = urlsplit(url).path
    hits = []
    for rank, dd in ranked:
        if rank != top:
            continue
        for key, value in dd:
            if not value:
                continue
            pattern = "^" + ".*".join(re.escape(p) for p in value.rstrip("$").split("*")) + ("$" if value.endswith("$") else "")
            if re.search(pattern,path):
                hits.append((len(value.replace("*","").rstrip("$")),key == "allow"))
    return max(hits,default=(0,True))[1]

def import_wikidata(root, ids):
    ids = list(dict.fromkeys(ids))
    if not 1 <= len(ids) <= 20 or any(not re.fullmatch(r"Q[1-9][0-9]{0,10}",q) for q in ids):
        raise ValueError("Supply 1 to 20 Wikidata Q IDs, not URLs")
    rules = download(WIKI+"/robots.txt",256_000).decode("utf-8")
    rows = []
    for n, q in enumerate(ids):
        url = WIKI + f"/wiki/Special:EntityData/{q}.json"
        if not robots_allowed(rules,url):
            raise ValueError(f"Wikidata robots rules do not permit {q}")
        if n:
            time.sleep(1.1)
        raw = download(url,2_000_000)
        e = json.loads(raw)["entities"][q]
        label = e["labels"]["en"]["value"]
        desc = e["descriptions"]["en"]["value"]
        rev = e["lastrevid"]
        if e["id"] != q or not isinstance(rev,int) or not all(isinstance(x,str) and 0<len(x)<=250 for x in (label,desc)):
            raise ValueError(f"Unexpected Wikidata record: {q}")
        rows.append({"schema":1,"id":f"wikidata-{q.lower()}","group":f"wikidata-{q.lower()}",
                     "split":"unassigned","mode":"text","task":"entity_description",
                     "input":{"entity_id":q,"label":label},"target":{"text":desc},
                     "source":{"kind":"web","url":url,"revision":rev,"revision_url":f"{WIKI}/w/index.php?title={q}&oldid={rev}",
                               "license":"CC0-1.0","license_url":LICENSE,"sha256":digest(raw),
                               "retrieved_at":datetime.now(timezone.utc).isoformat()}})
    jsonl(root/"data/web-staging/wikidata.jsonl",rows)
    return rows

def validate(root):
    seen, groups, input_splits, asset_splits, counts = set(), {}, {}, {}, Counter()
    pairs = []
    for mode in MODES:
        for split in SPLITS:
            p = root / "data" / mode / f"{split}.jsonl"
            for line in p.read_text(encoding="utf-8").splitlines():
                row = json.loads(line)
                if row["schema"] != 1 or row["mode"] != mode or row["split"] != split or row["id"] in seen:
                    raise ValueError(f"Duplicate or invalid row: {p}")
                if not row["input"] or not row["target"] or not row["source"]["license"]:
                    raise ValueError(f"Missing input, target or license: {p}")
                seen.add(row["id"])
                if groups.setdefault(row["group"],split) != split:
                    raise ValueError(f"Group leakage: {row['group']}")
                if mode == "contrast":
                    pairs.append(row)
                if mode in {"fusion","contrast"}:
                    refs = row.get("assets")
                    roles = {"image":".png","audio":".wav","mesh":".obj"}
                    if not isinstance(refs,list) or not 1 <= len(refs) <= 2 or "asset" in row:
                        raise ValueError(f"Invalid fusion assets: {row['id']}")
                    used = set()
                    for a in refs:
                        role = a.get("role")
                        if role not in roles or role in used or PurePosixPath(a["path"]).suffix != roles[role]:
                            raise ValueError(f"Invalid fusion asset role: {row['id']}")
                        used.add(role)
                else:
                    refs = [row["asset"]] if "asset" in row else []
                for a in refs:
                    rel = PurePosixPath(a["path"])
                    fp = root.joinpath(*rel.parts)
                    if rel.is_absolute() or ".." in rel.parts or not fp.resolve().is_relative_to((root/"assets").resolve()):
                        raise ValueError("Invalid asset path")
                    body = fp.read_bytes()
                    if len(body) != a["bytes"] or digest(body) != a["sha256"]:
                        raise ValueError(f"Invalid asset checksum: {rel}")
                    if asset_splits.setdefault(a["sha256"],split) != split:
                        raise ValueError(f"Asset split leakage: {rel}")
                input_key = (mode,json.dumps(row["input"], sort_keys=True),tuple(sorted((a.get("role",""),a["sha256"]) for a in refs)))
                if input_splits.setdefault(input_key,split) != split:
                    raise ValueError(f"Input split leakage: {row['id']}")
                counts[mode] += 1
    validate_pairs(pairs)
    p = root/"data/web-staging/wikidata.jsonl"
    if p.exists():
        for line in p.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            s = row["source"]
            if row["id"] in seen or row["split"] != "unassigned" or s["kind"] != "web" or s["license"] != "CC0-1.0" or not s["revision"] or not s["url"].startswith(WIKI+"/") or not re.fullmatch("[a-f0-9]{64}",s["sha256"]):
                raise ValueError("Invalid staging provenance")
            seen.add(row["id"])
    return dict(counts)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("generate",help="Rebuild original examples and assets")
    sub.add_parser("validate",help="Check group splits, metadata and asset digests")
    web = sub.add_parser("scrape",help="Import allowlisted public Wikidata entity data to staging")
    web.add_argument("ids",nargs="*",default=QIDS)
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    if args.command == "generate":
        generate(root)
        print(json.dumps(validate(root),sort_keys=True))
    elif args.command == "scrape":
        print(f"Staged {len(import_wikidata(root,args.ids))} Wikidata records.")
    else:
        print(json.dumps(validate(root),sort_keys=True))

if __name__ == "__main__":
    main()
