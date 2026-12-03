"""Synthetic overhead quadrat rasters paired with field-note queries."""
from collections import Counter, defaultdict
import gzip
import hashlib
import json
from pathlib import Path
from random import Random

ROOT = Path(__file__).resolve().parent
SIZES = {"train":1200, "validation":200, "test":200}
REQUEST = ("Count the focal plant pixels in the half named by the field note. "
           "2 is the focal plant, 0 is bare ground, and 1 and 3 are other cover. "
           "West is the left half of the raster. East is the right half. "
           "Report the count and whether it meets the minimum.")


def pack(x):
    return json.dumps(x,sort_keys=True,separators=(",",":"))


def solve(x):
    west = x["field_note"]["zone"] == "west"
    minimum = x["field_note"]["minimum"]
    count = 0
    for r in x["raster"]:
        mid = len(r)//2
        count += (r[:mid] if west else r[mid:]).count("2")
    return {"count":count,"meets_minimum":count>=minimum}


def flip(raster):
    return [r[len(r)//2:]+r[:len(r)//2] for r in raster]


def generate():
    rng = Random(260319)
    seen, result = set(), {}
    for split, n in SIZES.items():
        rows = []
        for i in range(n):
            side_len = 12 if split=="test" and i%2 else 8
            half = side_len*side_len//2
            minimum = rng.randrange(5,half//2)
            counts = [rng.randrange(1,minimum),rng.randrange(minimum,half)]
            rng.shuffle(counts)
            halves = [rng.choices("013",k=half) for _ in range(2)]
            for pixels,count in zip(halves,counts):
                for j in rng.sample(range(half),count):
                    pixels[j] = "2"
            width = side_len//2
            raster = ["".join(halves[0][j:j+width]+halves[1][j:j+width])
                      for j in range(0,half,width)]
            flipped = flip(raster)
            group = hashlib.sha256(pack(min(raster,flipped)).encode()).hexdigest()
            if group in seen:
                raise ValueError("Duplicate map across scenarios")
            seen.add(group)
            examples = [(pic,zone) for pic in (raster,flipped) for zone in ("east","west")]
            rng.shuffle(examples)
            for j,(pic,zone) in enumerate(examples):
                x = {"request":REQUEST,"raster":pic,
                     "field_note":{"zone":zone,"minimum":minimum}}
                rows.append({"schema":1,"id":f"{group}-{j}","group":group,
                             "split":split,"mode":"image+text","task":"survey_quadrat_count",
                             "input":x,"target":solve(x),
                             "source":{"kind":"synthetic","license":"CC0-1.0",
                                       "generator":"quadrats.py:generate/v1",
                                       "cohort":"large" if side_len==12 else "standard"}})
        rng.shuffle(rows)
        result[split] = rows
    return result


def ceiling(rows, field):
    buckets = defaultdict(Counter)
    for r in rows:
        x = r["input"]
        view = x[field] if field != "image_and_threshold" else [x["raster"],x["field_note"]["minimum"]]
        buckets[pack(view)][r["target"]["meets_minimum"]] += 1
    return sum(max(v.values()) for v in buckets.values())/len(rows)


def validate(splits):
    if set(splits)!=set(SIZES):
        raise ValueError("Bad splits")
    seen, ids, inputs, counts = set(),set(),set(),{}
    for split, rows in splits.items():
        groups = defaultdict(list)
        for r in rows:
            x = r["input"]
            raster = x["raster"]
            key = pack(x)
            want = 12 if r["source"]["cohort"]=="large" else 8
            if (r["split"]!=split or r["id"] in ids or key in inputs or
                r["source"]["license"]!="CC0-1.0" or
                len(raster)!=want or any(len(line)!=want or set(line)-set("0123") for line in raster)
                or solve(x)!=r["target"]):
                raise ValueError("Invalid row")
            ids.add(r["id"])
            inputs.add(key)
            groups[r["group"]].append(r)
        for group, pair in groups.items():
            xs = [r["input"] for r in pair]
            raster = xs[0]["raster"]
            switched = flip(raster)
            if (len(pair)!=4 or group in seen or len({x["field_note"]["minimum"] for x in xs})!=1 or
                {(tuple(x["raster"]),x["field_note"]["zone"]) for x in xs} !=
                {(tuple(p),z) for p in (raster,switched) for z in ("east","west")} or
                sum(r["target"]["meets_minimum"] for r in pair)!=2 or
                group!=hashlib.sha256(pack(min(raster,switched)).encode()).hexdigest()):
                raise ValueError("Invalid group")
            seen.add(group)
        if (len(rows)!=4*SIZES[split] or
            sum(r["source"]["cohort"]=="large" for r in rows)!=(400 if split=="test" else 0) or
            any(ceiling(rows,f)!=0.5 for f in ("raster","field_note","image_and_threshold"))):
            raise ValueError("Bad sizes or fusion control")
        counts[split]=len(rows)
    return counts


def build():
    data = generate()
    counts = validate(data)
    dest = ROOT/"data"/"quadrat_fusion"
    dest.mkdir(parents=True,exist_ok=True)
    for split, rows in data.items():
        raw = ("\n".join(map(pack,rows))+"\n").encode()
        (dest/f"{split}.jsonl.gz").write_bytes(gzip.compress(raw,mtime=0))
    controls = {s:{f:ceiling(rows,f) for f in ("raster","field_note","image_and_threshold")}
                for s,rows in data.items()}
    (dest/"baseline.json").write_text(json.dumps(controls,indent=2)+"\n",encoding="utf-8")
    return counts


if __name__=="__main__":
    print(json.dumps(build(),sort_keys=True))
