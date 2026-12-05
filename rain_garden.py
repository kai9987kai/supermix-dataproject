"""Toy paired counterfactual simulation, not a hydrology forecast."""
from collections import Counter, defaultdict
from hashlib import sha256
from random import Random
import gzip

from ledger_reconciliation import ROOT, pack

GROUPS = {"train": 1200, "validation": 200, "test": 200}
RULE = ("Replay the same signed weather values twice from initial water. After each value, "
        "clamp water to [0,10]. In the treatment replay only, at the specified zero-indexed "
        "tick, after weather, add 2 if the queried tile is 1 or subtract 2 if it is 2, "
        "then clamp again. Read coordinates as [x,y] with y down. Return both final water "
        "values, treatment minus control absolute error from the goal, and improved if "
        "the change is negative, worsened if positive, unchanged otherwise.")


def solve(inp):
    q = inp["query"]
    x, y = q["plot"]
    amount = {1: 2, 2: -2}[inp["map"][y][x]]
    control = treated = q["initial"]
    def clamp(v):
        return max(0, min(10, v))
    for tick, change in enumerate(inp["weather"]):
        control, treated = clamp(control + change), clamp(treated + change)
        if tick == q["treatment_tick"]:
            treated = clamp(treated + amount)
    delta = abs(treated - q["goal"]) - abs(control - q["goal"])
    return {"control": control, "treated": treated, "error_change": delta,
            "verdict": "improved" if delta < 0 else "worsened" if delta else "unchanged"}


def generate():
    splits = {}
    for salt, (split, groups) in enumerate(GROUPS.items()):
        rnd = Random(416100 + salt)
        rows = []
        for i in range(groups):
            long = split == "test" and i % 2 == 0
            n = rnd.randint(13,18) if long else rnd.randint(6,9)
            goal = rnd.randint(4,6)
            initial = goal + rnd.choice([-1,0,1])
            level, weather = initial, []
            for _ in range(n-2):
                step = rnd.choice([d for d in range(-2,3) if goal-2 <= level+d <= goal+2])
                weather.append(step)
                level += step
            weather.append(goal-level)
            x, y = rnd.randrange(6), rnd.randrange(6)
            base = [[rnd.randrange(3) for _ in range(6)] for _ in range(6)]
            maps = [[row[:] for row in base] for _ in range(2)]
            maps[0][y][x], maps[1][y][x] = 1,2
            query = dict(plot=[x,y],initial=initial,goal=goal,
                         treatment_tick=rnd.randrange(9 if long else 1,n-1))
            logs = [weather+[-2],weather+[2]]
            group = sha256(pack([query,maps,logs]).encode()).hexdigest()
            cases = [(j,k) for j in range(2) for k in range(2)]
            rnd.shuffle(cases)
            for p,(j,k) in enumerate(cases):
                final = goal + (-2 if k==0 else 2)
                treated = final + (2 if j==0 else -2)
                delta = -2 if j==k else 2
                rows.append(dict(schema=1,id=f"{group}-{p}",group=group,split=split,
                                 mode="raster+time-series+text",task="matched_garden_intervention",
                                 input=dict(request=RULE,map=maps[j],weather=logs[k],query=query),
                                 target=dict(control=final,treated=treated,error_change=delta,
                                             verdict="improved" if delta<0 else "worsened"),
                                 source=dict(kind="synthetic",license="CC0-1.0",
                                             generator="rain_garden.py:generate/v1")))
        rnd.shuffle(rows)
        splits[split] = rows
    return splits


def validate(splits):
    if set(splits) != set(GROUPS):
        raise ValueError("Unexpected split")
    old, ids, inputs = set(), set(), set()
    metrics = {}
    for split,rows in splits.items():
        groups = defaultdict(list)
        for r in rows:
            x = r["input"]
            raw = pack(x)
            if (r["split"]!=split or r["group"] in old or r["id"] in ids or raw in inputs
                    or r["source"]["license"] != "CC0-1.0" or solve(x)!=r["target"]):
                raise ValueError("Wrong metadata, duplicate, or replay failure")
            ids.add(r["id"])
            inputs.add(raw)
            groups[r["group"]].append(r)
        for rs in groups.values():
            a,b = defaultdict(list),defaultdict(list)
            if len(rs)!=4 or len({pack(r["input"]["query"]) for r in rs})!=1:
                raise ValueError("Invalid 2x2 group")
            for r in rs:
                a[pack(r["input"]["map"])].append(r["target"]["verdict"])
                b[pack(r["input"]["weather"])].append(r["target"]["verdict"])
            for axis in (a,b):
                if len(axis)!=2 or any(Counter(v)!={"improved":1,"worsened":1} for v in axis.values()):
                    raise ValueError("A reduced input should not distinguish effect direction")
        old.update(groups)
        long = sum(len(r["input"]["weather"])>9 for r in rows)
        simple = sum(solve({**r["input"],"weather":r["input"]["weather"][:9]})==r["target"] for r in rows)/len(rows)
        if (len(groups)!=GROUPS[split] or long!=(len(rows)//2 if split=="test" else 0)
                or simple!=(.5 if split=="test" else 1)):
            raise ValueError("Invalid split size or horizon cohort")
        metrics[split] = {"rows":len(rows),"groups":len(groups),"extended_rows":long,
                          "first_nine_exact_accuracy":simple,
                          "map_or_weather_only_verdict_row_ceiling":.5,
                          "map_or_weather_only_verdict_group_ceiling":0}
    return metrics


def build():
    splits=generate()
    metrics=validate(splits)
    out=ROOT/"data"/"rain_garden"
    out.mkdir(parents=True,exist_ok=True)
    for s,rs in splits.items():
        (out/f"{s}.jsonl.gz").write_bytes(gzip.compress(("\n".join(map(pack,rs))+"\n").encode(),mtime=0))
    (out/"baseline.json").write_bytes((pack(metrics)+"\n").encode())
    return metrics


if __name__=="__main__":
    print(pack(build()))
