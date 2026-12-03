"""Original synthetic data for interpreting plant and wildlife survey evidence."""
from collections import Counter, defaultdict
from fractions import Fraction
import gzip
import hashlib
import json
from pathlib import Path
from random import Random
import sys

ROOT = Path(__file__).resolve().parent
SIZES = {"train": 1600, "validation": 400, "test": 400}
MODES = {"plant_trial": "plant_growth_contrast", "wildlife_survey": "survey_occupancy"}
FIELDS = {"plant_trial": "focus_variety", "wildlife_survey": "visits"}
REQUEST = {
    "plant_trial": ("For the focal variety, subtract average control growth from average shade "
                    "growth. Growth is end minus start. Report the difference, rounded to the "
                    "nearest whole mm (ties to even), and the direction of the unrounded change."),
    "wildlife_survey": ("In this model occupancy is constant, completed visits are independent "
                        "conditional on presence, and there are no false positives. Use the given "
                        "prior and visit probabilities to report occupancy in basis points (nearest "
                        "whole basis point, ties to even) and whether it is at least half. Ignore "
                        "missed visits. A completed non-detection has likelihood 1 minus detection "
                        "probability if occupied, or 1 if not occupied."),
}


def pack(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"))


def plant_effect(records, variety):
    growth = defaultdict(list)
    for record in records:
        if record["variety"] == variety:
            growth[record["condition"]].append(record["end_mm"]-record["start_mm"])
    effect = (Fraction(sum(growth["shade"]),len(growth["shade"])) -
              Fraction(sum(growth["control"]),len(growth["control"])))
    return {"delta_mm":round(effect),"direction":"increase" if effect>0 else "decrease" if effect<0 else "no_change"}


def occupancy(prior_pct, visits):
    present = Fraction(prior_pct,100)
    absent = 1-present
    for visit in visits:
        state = visit["observation"]
        if state == "detected":
            absent = 0
            present *= Fraction(visit["detect_if_present_pct"],100)
        elif state == "not_detected":
            present *= 1-Fraction(visit["detect_if_present_pct"],100)
        elif state != "missed":
            raise ValueError("Unknown observation status")
    chance = present/(present+absent)
    return {"occupancy_probability_bp":round(chance*10000),"at_least_half":chance>=Fraction(1,2)}


def target(mode, x):
    return (plant_effect(x["records"],x["focus_variety"]) if mode=="plant_trial"
            else occupancy(x["prior_pct"],x["visits"]))


def decision(mode, y):
    return y["direction" if mode=="plant_trial" else "at_least_half"]


def plant_pair(rng, extended):
    labels = [f"Line-{n}" for n in rng.sample(range(100,1000),2)]
    # Symmetric variation in growth across matched trays, plus independent final heights.
    blocks = rng.choice((7,9)) if extended else rng.choice((3,5))
    rows = []
    rng.shuffle(labels)
    for sign,variety in zip((1,-1),labels):
        effect = rng.randint(3,9)
        for b in range(blocks):
            ctrl = rng.randint(13,25)
            offset = rng.randint(-2,2)
            for condition,growth in (("control",ctrl),("shade",ctrl+sign*effect+offset)):
                end = rng.randint(39,92)
                rows.append({"variety":variety,"tray":b+1,"condition":condition,
                             "start_mm":end-growth,"end_mm":end})
    rng.shuffle(rows)
    return [{"records":rows,"focus_variety":v} for v in labels]


def survey_pair(rng, extended):
    prior = rng.randint(57,69)
    low = rng.randint(5,15)
    high = rng.randint(65,89)
    others = [rng.randint(5,95) for _ in range(rng.randint(5,7) if extended else rng.randint(1,4))]
    template = [{"detect_if_present_pct":v,"observation":"missed"} for v in [low,high,*others]]
    # Swap which of two scheduled visits was actually completed. No detections in either twin.
    weak,strong = [v.copy() for v in template],[v.copy() for v in template]
    weak[0]["observation"] = strong[1]["observation"] = "not_detected"
    order = rng.sample(range(len(template)),len(template))
    return [{"prior_pct":prior,"visits":[visits[i] for i in order]} for visits in (weak,strong)]


def signature(mode,x):
    if mode=="plant_trial":
        # Ignore row order, line names and tray order in the scenario identity.
        lines = defaultdict(lambda:defaultdict(list))
        for r in x["records"]:
            lines[r["variety"]][r["tray"]].append((r["condition"],r["start_mm"],r["end_mm"]))
        return pack(sorted(sorted(sorted(tray) for tray in line.values()) for line in lines.values()))
    return pack([x["prior_pct"],sorted(v["detect_if_present_pct"] for v in x["visits"])])


def generate():
    rng = Random(260318)
    out = {}
    for mode, sample in (("plant_trial",plant_pair),("wildlife_survey",survey_pair)):
        out[mode], seen = {},set()
        for split,count in SIZES.items():
            rows = []
            for i in range(count):
                extended = split=="test" and i%2==1
                for _ in range(1000):
                    pair = sample(rng,extended)
                    key = signature(mode,pair[0])
                    if key not in seen:
                        break
                else:
                    raise ValueError("Cannot sample a fresh scenario")
                seen.add(key)
                group = hashlib.sha256((mode+":"+key).encode()).hexdigest()
                rng.shuffle(pair)
                for side,x in enumerate(pair):
                    rows.append({"schema":1,"id":f"{group}-{side}","group":group,
                                 "split":split,"mode":"biology","task":MODES[mode],
                                 "input":{"request":REQUEST[mode],**x},"target":target(mode,x),
                                 "source":{"kind":"synthetic","license":"CC0-1.0",
                                           "generator":"bio_modes.py:generate/v1",
                                           "cohort":"extended" if extended else "standard"}})
            rng.shuffle(rows)
            out[mode][split] = rows
    return out


def validate(data):
    if set(data)!=set(MODES):
        raise ValueError("Unexpected biology configs")
    counts = {}
    for mode,splits in data.items():
        if set(splits)!=set(SIZES):
            raise ValueError("Unexpected split keys")
        counts[mode], seen, ids, inputs = {},set(),set(),set()
        for split, rows in splits.items():
            groups = defaultdict(list)
            for r in rows:
                x = r["input"]
                fingerprint = pack(x)
                if (r["split"]!=split or r["task"]!=MODES[mode] or
                    r["source"]["license"]!="CC0-1.0" or r["target"]!=target(mode,x)
                    or r["id"] in ids or fingerprint in inputs):
                    raise ValueError("Invalid or duplicate biology row")
                ids.add(r["id"])
                inputs.add(fingerprint)
                groups[r["group"]].append(r)
            extended = 0
            for group,pair in groups.items():
                if len(pair)!=2:
                    raise ValueError("Unexpected pair size")
                a,b = (r["input"] for r in pair)
                sig = signature(mode,a)
                changed = {k for k in a if a[k]!=b[k]}
                if (sig in seen or sig!=signature(mode,b) or
                    group!=hashlib.sha256((mode+":"+sig).encode()).hexdigest() or
                    changed!={FIELDS[mode]} or
                    len({decision(mode,r["target"]) for r in pair})!=2):
                    raise ValueError("Pair differs in the wrong fields or leaks across splits")
                seen.add(sig)
                if mode=="wildlife_survey":
                    states = [Counter(v["observation"] for v in x["visits"]) for x in (a,b)]
                    probabilities = [[v["detect_if_present_pct"] for v in x["visits"]] for x in (a,b)]
                    if states[0]!=states[1] or states[0]["not_detected"]!=1 or probabilities[0]!=probabilities[1]:
                        raise ValueError("Survey twins changed counts or detection probabilities")
                long = len(a["visits"])>=7 if mode=="wildlife_survey" else len(a["records"])>=28
                if any(r["source"]["cohort"]!=("extended" if long else "standard") for r in pair):
                    raise ValueError("Bad cohort")
                extended += long
            if len(rows)!=2*SIZES[split] or extended!=(SIZES[split]//2 if split=="test" else 0):
                raise ValueError("Unexpected split or holdout size")
            counts[mode][split] = len(rows)
    return counts


def controls(data):
    out = {}
    for mode,splits in data.items():
        out[mode] = {}
        for split,rows in splits.items():
            buckets = defaultdict(Counter)
            for r in rows:
                x = r["input"]
                masked = {k:v for k,v in x.items() if k!=FIELDS[mode]}
                if mode=="wildlife_survey":
                    masked["counts"] = Counter(v["observation"] for v in x["visits"])
                    masked["scheduled_probabilities"] = [v["detect_if_present_pct"] for v in x["visits"]]
                buckets[pack(masked)][decision(mode,r["target"])] += 1
            out[mode][split] = {"omission_accuracy_ceiling":sum(max(c.values()) for c in buckets.values())/len(rows)}
    return out


def build():
    data = generate()
    counts = validate(data)
    results = controls(data)
    for mode,splits in data.items():
        path = ROOT/"data"/mode
        path.mkdir(parents=True,exist_ok=True)
        for split,rows in splits.items():
            raw = ("\n".join(map(pack,rows))+"\n").encode()
            (path/f"{split}.jsonl.gz").write_bytes(gzip.compress(raw,mtime=0))
        (path/"baseline.json").write_bytes((json.dumps(results[mode],indent=2)+"\n").encode())
    return counts


if __name__=="__main__":
    if sys.argv[1:]!=["build"]:
        raise SystemExit("Usage: python bio_modes.py build")
    print(json.dumps(build(),sort_keys=True))
