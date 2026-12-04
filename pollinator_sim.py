"""Deterministic raster + sensor fusion benchmark for a fictional garden."""
from collections import defaultdict
import gzip
from hashlib import sha256
from random import Random

from ledger_reconciliation import ROOT, pack

GROUPS = {"train": 1200, "validation": 200, "test": 200}
DELTAS = {"N": (0, -2), "S": (0, 2), "W": (-2, 0), "E": (2, 0)}
RULE = ("In this toy simulation, take off on the first zero-indexed tick ending two "
        "consecutive readings with warmth >= 3 and gust <= 1. Move two cells in that "
        "tick's heading. Coordinates are [x,y], with y increasing down. Tile 2 is a "
        "flower; tiles 0 and 1 are not. Return takeoff_tick, landing and found_flower.")


def solve(sample):
    warm, gust, heading = (
        sample["weather"][k] for k in ("warmth", "gust", "heading"))
    run = 0
    for tick, (w, g, direction) in enumerate(zip(warm, gust, heading)):
        run = run + 1 if w >= 3 and g <= 1 else 0
        if run == 2:
            x, y = sample["start"]
            dx, dy = DELTAS[direction]
            x, y = x + dx, y + dy
            return dict(takeoff_tick=tick, landing=[x, y], found_flower=sample["raster"][y][x] == 2)
    raise ValueError("No takeoff")


def make_groups():
    for k, (split, count) in enumerate(GROUPS.items()):
        rng = Random(463052 + k)
        rows = []
        for i in range(count):
            n = rng.randint(11, 16) if split == "test" and i % 2 == 0 else rng.randint(5, 8)
            tick = rng.randrange(8 if n > 8 else 2, n)
            x, y = rng.randint(2, 6), rng.randint(2, 6)
            headings = rng.sample(list(DELTAS), 2)
            positions = [(x + DELTAS[d][0], y + DELTAS[d][1]) for d in headings]
            base = [[rng.randrange(3) for _ in range(9)] for _ in range(9)]
            rasters = [[row[:] for row in base] for _ in range(2)]
            for j in range(2):
                for m, (xx, yy) in enumerate(positions):
                    rasters[j][yy][xx] = 2 if j == m else 1
            weather = {"warmth": [rng.randrange(1, 6) for _ in range(n)],
                       "gust": [rng.randrange(5) for _ in range(n)],
                       "heading": [rng.choice(list(DELTAS)) for _ in range(n)]}
            prev = False
            for j in range(tick - 1):
                good = weather["warmth"][j] >= 3 and weather["gust"][j] <= 1
                if good and (prev or j == tick - 2):
                    weather["gust"][j] = rng.randrange(2, 5)
                    good = False
                prev = good
            weather["warmth"][tick-1:tick+1] = [rng.randrange(3, 6) for _ in range(2)]
            weather["gust"][tick-1:tick+1] = [rng.randrange(2) for _ in range(2)]
            group = sha256(pack([split, i, base, weather]).encode()).hexdigest()
            cases = [(j, m) for j in range(2) for m in range(2)]
            rng.shuffle(cases)
            for index, (j, m) in enumerate(cases):
                seq = {key: val[:] for key, val in weather.items()}
                seq["heading"][tick] = headings[m]
                rows.append(dict(schema=1, id=f"{group}-{index}", group=group, split=split,
                                 mode="raster+time-series+text", task="pollinator_flight",
                                 input=dict(request=RULE, start=[x,y], raster=rasters[j], weather=seq),
                                 target=dict(takeoff_tick=tick, landing=list(positions[m]), found_flower=j==m),
                                 source=dict(kind="synthetic", license="CC0-1.0",
                                             generator="pollinator_sim.py:make_groups/v1")))
        rng.shuffle(rows)
        yield split, rows


def validate(data):
    if set(data) != set(GROUPS):
        raise ValueError("Unexpected splits")
    seen_groups, seen_ids, seen_inputs = set(), set(), set()
    metrics = {}
    for split, rows in data.items():
        groups = defaultdict(list)
        for row in rows:
            x, y = row["input"], row["target"]
            key = pack(x)
            if (row["split"] != split or row["group"] in seen_groups or row["id"] in seen_ids
                    or key in seen_inputs or solve(x) != y or row["source"]["license"] != "CC0-1.0"):
                raise ValueError("Invalid row, reused input or failed simulator replay")
            seen_ids.add(row["id"])
            seen_inputs.add(key)
            groups[row["group"]].append(row)
        seen_groups.update(groups)
        if len(groups) != GROUPS[split]:
            raise ValueError("Bad expected group count")
        for group in groups.values():
            seen = set()
            by_raster, by_weather = defaultdict(list), defaultdict(list)
            for row in group:
                x, y = row["input"], row["target"]
                raster, weather = pack(x["raster"]), pack(x["weather"])
                seen.add((raster, weather))
                by_raster[raster].append(y)
                by_weather[weather].append(y)
            if (len(group) != len(seen) or len(seen) != 4
                    or len({pack(r["input"]["start"]) for r in group}) != 1
                    or len(by_raster) != 2 or len(by_weather) != 2
                    or any(len(v) != 2 or {y["found_flower"] for y in v} != {False, True}
                           for v in (*by_raster.values(), *by_weather.values()))):
                raise ValueError("Broken 2x2 controls")
        long = sum(len(row["input"]["weather"]["gust"]) > 8 for row in rows)
        if long != (len(rows)//2 if split == "test" else 0):
            raise ValueError("Invalid held-out cohort")
        metrics[split] = {"rows": len(rows), "groups": len(groups), "beyond_8_ticks": long,
                          "eight_tick_exact_row_accuracy": (len(rows)-long)/len(rows),
                          "single_modality_flower_row_ceiling": .5,
                          "single_modality_flower_group_ceiling": 0,
                          "simulator_exact_row_accuracy": 1.0}
    return metrics


def build():
    data = dict(make_groups())
    metrics = validate(data)
    out = ROOT / "data" / "pollinator_sim"
    out.mkdir(parents=True, exist_ok=True)
    for split, rows in data.items():
        (out / f"{split}.jsonl.gz").write_bytes(gzip.compress(("\n".join(map(pack, rows))+"\n").encode(), mtime=0))
    (out / "baseline.json").write_text(pack(metrics)+"\n", encoding="utf-8")
    return metrics


if __name__ == "__main__":
    print(pack(build()))
