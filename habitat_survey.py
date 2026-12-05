"""Synthetic wetland reasoning with imperfect observation, not field biology."""
from collections import Counter, defaultdict
from hashlib import sha256
from random import Random
import gzip

from ledger_reconciliation import ROOT, pack

GROUPS = {"train": 1200, "validation": 200, "test": 200}
RULE = ("Count occupied focal plots (raster value 2) inside the inclusive frame "
        "[x0,y0,x1,y1]. Coordinates are [x,y] and rows increase down. Occupancy is "
        "constant across visits. A sighting proves occupancy; a census with no "
        "sighting proves absence; a glance with no sighting is inconclusive. "
        "Return lower and upper possible counts and the verdict: occupied if at "
        "least one is certain, absent if none is possible, otherwise undetermined.")


def solve(inp):
    x0, y0, x1, y1 = inp["frame"]
    raster = inp["raster"]
    focal = {(x, y) for y in range(y0, y1 + 1) for x in range(x0, x1 + 1)
             if raster[y][x] == 2}
    seen, empty = set(), set()
    for x, y, method, detected in inp["visits"]:
        pos = (x, y)
        if pos not in focal:
            continue
        if detected:
            seen.add(pos)
        elif method == "census":
            empty.add(pos)
    if seen & empty:
        raise ValueError("Contradictory observations")
    low, high = len(seen), len(focal - empty)
    return {"lower": low, "upper": high,
            "verdict": "occupied" if low else "absent" if not high else "undetermined"}


def generate():
    data = {}
    for salt, (split, count) in enumerate(GROUPS.items()):
        rnd = Random(970114 + salt)
        rows = []
        for i in range(count):
            size = 8
            x0, y0 = rnd.randrange(6), rnd.randrange(6)
            frame = [x0, y0, x0+2, y0+2]
            inside = [(x, y) for y in range(y0, y0+3) for x in range(x0, x0+3)]
            a, b = rnd.sample(inside, 2)
            maps = []
            base = [[rnd.randrange(3) for x in range(size)] for y in range(size)]
            for x, y in inside:
                base[y][x] %= 2
            for x, y in (a, b):
                m = [r[:] for r in base]
                m[y][x] = 2
                maps.append(m)
            seen = bool(i % 2)
            long = split == "test" and (i // 2) % 2 == 0
            n = rnd.randint(12, 16) if long else rnd.randint(5, 8)
            positions = [(x,y) for y in range(size) for x in range(size) if (x,y) not in (a,b)]
            # Use distinct distractor sites so the latent static world is consistent.
            distractors = [[x,y,rnd.choice(("glance","census")),rnd.choice((0,1))]
                           for x,y in rnd.sample(positions,n-3)]
            previous = [[*a,"glance",0],[*b,"glance",0],*distractors]
            rnd.shuffle(previous)
            idx = rnd.randrange(8, n) if long else rnd.randrange(n)
            logs = [previous[:idx] + [[*pos,"census",int(seen)]] + previous[idx:]
                    for pos in (a,b)]
            group = sha256(pack([frame, maps, logs]).encode()).hexdigest()
            pairs = [(j,k) for j in range(2) for k in range(2)]
            rnd.shuffle(pairs)
            for r, (j,k) in enumerate(pairs):
                target = ({"lower":int(seen),"upper":int(seen),
                           "verdict":"occupied" if seen else "absent"} if j == k
                          else {"lower":0,"upper":1,"verdict":"undetermined"})
                rows.append(dict(schema=1,id=f"{group}-{r}",group=group,split=split,
                                 mode="raster+table+text",task="habitat_occupancy_bounds",
                                 input=dict(request=RULE,frame=frame,raster=maps[j],visits=logs[k]),
                                 target=target,source=dict(kind="synthetic",license="CC0-1.0",
                                 generator="habitat_survey.py:generate/v1")))
        rnd.shuffle(rows)
        data[split] = rows
    return data


def validate(data):
    if set(data) != set(GROUPS):
        raise ValueError("Unexpected splits")
    all_ids, all_inputs, all_groups = set(), set(), set()
    metrics = {}
    for split, rows in data.items():
        groups = defaultdict(list)
        for r in rows:
            x = r["input"]
            serial = pack(x)
            if (r["split"] != split or r["group"] in all_groups or r["id"] in all_ids
                    or serial in all_inputs or solve(x) != r["target"]
                    or r["source"]["license"] != "CC0-1.0" or x["request"] != RULE):
                raise ValueError("Invalid, inconsistent, or repeated row")
            all_inputs.add(serial)
            all_ids.add(r["id"])
            groups[r["group"]].append(r)
        all_groups.update(groups)
        for g in groups.values():
            by_map, by_visits = defaultdict(list), defaultdict(list)
            if len(g) != 4 or len({pack(r["input"]["frame"]) for r in g}) != 1:
                raise ValueError("Invalid group")
            for r in g:
                by_map[pack(r["input"]["raster"])].append(r["target"]["verdict"])
                by_visits[pack(r["input"]["visits"])].append(r["target"]["verdict"])
            if any(len(b) != 2 or any(len(v) != 2 or v.count("undetermined") != 1
                        for v in b.values()) for b in (by_map, by_visits)):
                raise ValueError("Map/log ablation balance broken")
        long = sum(len(r["input"]["visits"]) > 8 for r in rows)
        count = GROUPS[split]
        expected = {"occupied":count,"absent":count,"undetermined":2*count}
        actual = dict(Counter(r["target"]["verdict"] for r in rows))
        short_exact = sum(solve({**r["input"],"visits":r["input"]["visits"][:8]})
                          == r["target"] for r in rows)/len(rows)
        if (len(groups) != count or actual != expected
                or long != (len(rows)//2 if split == "test" else 0)
                or short_exact != (.75 if split == "test" else 1)):
            raise ValueError("Unbalanced splits or broken late-evidence cohort")
        metrics[split] = {"rows":len(rows),"groups":count,"long_logs":long,
                          "verdicts":actual,"first_eight_exact_accuracy":short_exact,
                          "map_or_log_only_exact_row_ceiling":.5,
                          "map_or_log_only_complete_group_ceiling":0}
    return metrics


def build():
    data = generate()
    metrics = validate(data)
    out = ROOT/"data"/"habitat_survey"
    out.mkdir(parents=True, exist_ok=True)
    for split, rows in data.items():
        (out/f"{split}.jsonl.gz").write_bytes(gzip.compress(("\n".join(map(pack,rows))+"\n").encode(),mtime=0))
    (out/"baseline.json").write_bytes((pack(metrics)+"\n").encode())
    return metrics


if __name__ == "__main__":
    print(pack(build()))
