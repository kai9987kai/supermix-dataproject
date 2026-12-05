"""Toy movement forecasts on a wrapping grid; not an animal movement model."""
from collections import defaultdict
import gzip
from hashlib import sha256
from random import Random

from ledger_reconciliation import ROOT, pack

GROUPS = {"train": 1200, "validation": 200, "test": 200}
SIZE = 19
RULE = ("Positions are [x,y] on the stated square grid. A fixed heading of one "
        "cell north, south, east or west combines with a known current vector "
        "on every tick. North decreases y. Current row t advances tick t to t+1. "
        "Wrap both coordinates modulo grid size. A null track frame is unobserved. "
        "Infer heading from the visible track frames and report the next position "
        "after the last frame, and the position after the final current row.")
HEADINGS = ((1,0),(-1,0),(0,1),(0,-1))


def solve(inp, wrap=True):
    grid = inp["grid_size"]
    path, current = inp["track"], inp["currents"]
    if path[0] is None or path[-1] is None or len(current)<len(path):
        raise ValueError("Missing boundary observation or forecast")
    candidates = []
    for heading in HEADINGS:
        pt = path[0]
        for i,flow in enumerate(current[:len(path)-1],1):
            pt = [(a+b+c)%grid for a,b,c in zip(pt,heading,flow)]
            if path[i] is not None and pt!=path[i]:
                break
        else:
            candidates.append(heading)
    if len(candidates)!=1:
        raise ValueError("Track does not determine a unique heading")
    point = path[-1]
    first = None
    for flow in current[len(path)-1:]:
        point = [a+b+c for a,b,c in zip(point,candidates[0],flow)]
        if wrap:
            point = [v%grid for v in point]
        if first is None:
            first = point
    return {"next":first,"final":point}


def generate():
    splits = {}
    used_inputs = set()
    for salt,(split,n) in enumerate(GROUPS.items()):
        rng = Random(541937+salt)
        rows = []
        i = 0
        while i < n:
            long = split=="test" and i%2==0
            h = rng.randint(16,18) if long else rng.randint(3,5)
            past = rng.randint(2,4)
            endpoint = [rng.randint(6,12),rng.randint(6,12)]
            axis = rng.randrange(2)
            known = [rng.choice([-1,1])]+[rng.randint(-1,1) for _ in range(h-1)]
            tracks, currents = [], []
            flows = [[rng.randint(-1,1),rng.randint(-1,1)] for _ in range(past)]
            hidden = rng.randrange(1,past)
            for direction in (1,-1):
                heading = [0,0]
                heading[axis] = direction
                p = [endpoint]
                for f in reversed(flows):
                    p.append([(v-a-b)%SIZE for v,a,b in zip(p[-1],heading,f)])
                p.reverse()
                p[hidden] = None
                tracks.append(p)
            for j in (0,1):
                future = [[0,0] for _ in known]
                for t,v in enumerate(known):
                    future[t][1-axis]=v if t>0 or j==0 else -v
                currents.append(flows+future)
            group = sha256(pack([tracks,currents]).encode()).hexdigest()
            combos = [(a,b) for a in (0,1) for b in (0,1)]
            signatures = {pack([tracks[a],currents[b]]) for a,b in combos}
            if signatures & used_inputs:
                continue
            used_inputs.update(signatures)
            i += 1
            rng.shuffle(combos)
            for p,(a,b) in enumerate(combos):
                direction = (1,-1)[a]
                future = currents[b][past:]
                nxt = [(v+(direction if k==axis else future[0][k]))%SIZE
                       for k,v in enumerate(endpoint)]
                end = [(v+(direction*h if k==axis else sum(f[k] for f in future)))%SIZE
                       for k,v in enumerate(endpoint)]
                rows.append(dict(schema=1,id=f"{group}-{p}",group=group,split=split,
                                 mode="motion+table+text",task="forecast_wrapped_drift",
                                 input=dict(request=RULE,grid_size=SIZE,track=tracks[a],currents=currents[b]),
                                 target={"next":nxt,"final":end},
                                 source=dict(kind="synthetic",license="CC0-1.0",
                                             generator="pond_drift.py:generate/v1")))
        rng.shuffle(rows)
        splits[split]=rows
    return splits


def validate(splits):
    if set(splits)!=set(GROUPS):
        raise ValueError("Invalid splits")
    all_groups, ids, inputs = set(),set(),set()
    metrics = {}
    for split,rows in splits.items():
        groups = defaultdict(list)
        wrong_unwrapped = long_count = 0
        for row in rows:
            x = row["input"]
            fingerprint = pack(x)
            if (row["split"]!=split or row["group"] in all_groups or row["id"] in ids
                    or fingerprint in inputs or row["source"]["license"]!="CC0-1.0"
                    or solve(x)!=row["target"]):
                raise ValueError("Duplicate or invalid forecast")
            ids.add(row["id"])
            inputs.add(fingerprint)
            groups[row["group"]].append(row)
            long = len(x["currents"])-len(x["track"])+1>5
            wrong = solve(x,wrap=False)!=row["target"]
            long_count += long
            wrong_unwrapped += wrong
        for group in groups.values():
            if len(group)!=4 or len({tuple(r["input"]["track"][-1]) for r in group})!=1:
                raise ValueError("Invalid matched group")
            for key in ("track","currents"):
                same = defaultdict(set)
                for r in group:
                    same[pack(r["input"][key])].add(tuple(r["target"]["final"]))
                if sorted(map(len,same.values()))!=[2,2]:
                    raise ValueError("Single input distinguishes outputs")
        all_groups.update(groups)
        if len(groups)!=GROUPS[split] or long_count!=(len(rows)//2 if split=="test" else 0):
            raise ValueError("Wrong split shape")
        metrics[split] = dict(rows=len(rows),groups=len(groups),long_horizon_rows=long_count,
                              unwrapped_position_exact_accuracy=1-wrong_unwrapped/len(rows),
                              single_input_final_row_ceiling=.5,single_input_final_group_ceiling=0)
    return metrics


def build():
    splits = generate()
    metrics = validate(splits)
    out = ROOT/"data"/"pond_drift"
    out.mkdir(parents=True,exist_ok=True)
    for s,rows in splits.items():
        (out/f"{s}.jsonl.gz").write_bytes(gzip.compress(("\n".join(map(pack,rows))+"\n").encode(),mtime=0))
    (out/"baseline.json").write_bytes((pack(metrics)+"\n").encode())
    return metrics


if __name__=="__main__":
    print(pack(build()))
