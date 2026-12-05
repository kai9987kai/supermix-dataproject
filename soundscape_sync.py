"""Fictional acoustic sensor alignment; no real recordings or species labels."""
from collections import Counter, defaultdict
from hashlib import sha256
import gzip
from random import Random

from ledger_reconciliation import ROOT, pack

GROUPS = {"train": 1200, "validation": 200, "test": 200}
WIDTH = 32
RULE = ("Each sync row records [logger_tick, sensor_frame]. The frame rate is "
        "constant between the two anchors. Convert the event tick to a sensor "
        "frame by exact linear interpolation. In that raster column, return "
        "the zero-indexed band with greatest energy and its energy value. "
        "Raster rows are bands; columns are sensor frames.")


def locate(anchors, tick):
    (a, u), (b, v) = sorted(anchors)
    if not a < tick < b or not u < v:
        raise ValueError("Invalid anchors or event tick")
    shift, rem = divmod((tick-a)*(v-u), b-a)
    if rem:
        raise ValueError("Non-integer sensor frame")
    return u+shift


def solve(inp, unit_rate=False):
    anchors = inp["anchors"]
    raster = inp["raster"]
    tick = inp["event_tick"]
    if unit_rate:
        start, frame = min(anchors)
        f = frame+tick-start
    else:
        f = locate(anchors,tick)
    energies = [band[f] for band in raster]
    band = max(range(len(energies)),key=energies.__getitem__)
    if energies.count(energies[band]) != 1:
        raise ValueError("No unique dominant band")
    return {"band":band,"energy":energies[band]}


def generate():
    splits = {}
    for salt,(split,n) in enumerate(GROUPS.items()):
        rng = Random(512330+salt)
        rows = []
        for i in range(n):
            rate = 2 if split=="test" and i%2==0 else 1
            tick0 = rng.randrange(100,10000)
            interval = rng.randint(7,9)
            event_offset = rng.randint(2,interval-2)
            tick = tick0+event_offset
            base = rng.randint(0,4)
            starts = [base,base+rng.randint(4,7)]
            logs = [[[tick0,u],[tick0+interval,u+interval*rate]] for u in starts]
            if rng.randrange(2):
                for log in logs:
                    log.reverse()
            f,g = [u+event_offset*rate for u in starts]
            a,b = rng.sample(range(3),2)
            strengths = [rng.randint(6,9),rng.randint(6,9)]
            raw = [[rng.randrange(3) for _ in range(WIDTH)] for _ in range(3)]
            rasters = [[band[:] for band in raw] for _ in range(2)]
            for j,raster in enumerate(rasters):
                raster[(a,b)[j]][f] = strengths[j]
                raster[(b,a)[j]][g] = strengths[1-j]
            group = sha256(pack([tick,logs,rasters]).encode()).hexdigest()
            positions = [(0,0),(0,1),(1,0),(1,1)]
            rng.shuffle(positions)
            for p,(j,k) in enumerate(positions):
                target = (j+k)%2
                rows.append(dict(schema=1,id=f"{group}-{p}",group=group,split=split,
                                 mode="spectrogram+table+text",task="align_sensor_clocks",
                                 input=dict(request=RULE,raster=rasters[j],anchors=logs[k],event_tick=tick),
                                 target=dict(band=(a,b)[target],energy=strengths[target]),
                                 source=dict(kind="synthetic",license="CC0-1.0",
                                             generator="soundscape_sync.py:generate/v1")))
        rng.shuffle(rows)
        splits[split] = rows
    return splits


def validate(splits):
    if set(splits)!=set(GROUPS):
        raise ValueError("Invalid splits")
    seen_groups,seen_ids,seen_inputs = set(),set(),set()
    metrics = {}
    for split,rows in splits.items():
        groups = defaultdict(list)
        shifted = right = 0
        for r in rows:
            x = r["input"]
            raw = pack(x)
            if (r["split"]!=split or r["group"] in seen_groups or r["id"] in seen_ids
                    or raw in seen_inputs or r["source"]["license"]!="CC0-1.0"
                    or solve(x)!=r["target"]):
                raise ValueError("Duplicate or invalid row")
            seen_ids.add(r["id"])
            seen_inputs.add(raw)
            groups[r["group"]].append(r)
            (a,u),(b,v) = sorted(x["anchors"])
            shifted += v-u != b-a
            try:
                right += solve(x,unit_rate=True)==r["target"]
            except ValueError:
                pass
        for rs in groups.values():
            if len(rs)!=4 or len({r["input"]["event_tick"] for r in rs})!=1:
                raise ValueError("Invalid crossed group")
            for key in ("raster","anchors"):
                by_input = defaultdict(list)
                for r in rs:
                    by_input[pack(r["input"][key])].append(r["target"]["band"])
                if len(by_input)!=2 or any(len(set(b))!=2 for b in by_input.values()):
                    raise ValueError("Single input must be insufficient")
        seen_groups.update(groups)
        if len(groups)!=GROUPS[split] or shifted!=(len(rows)//2 if split=="test" else 0):
            raise ValueError("Wrong split shape")
        metrics[split] = dict(rows=len(rows),groups=len(groups),shifted_rate_rows=shifted,
                              assume_unit_rate_exact_accuracy=right/len(rows),
                              single_input_band_row_ceiling=.5,single_input_band_group_ceiling=0)
    return metrics


def build():
    splits = generate()
    metrics = validate(splits)
    out = ROOT/"data"/"soundscape_sync"
    out.mkdir(parents=True, exist_ok=True)
    for s,rows in splits.items():
        raw = ("\n".join(map(pack,rows))+"\n").encode()
        (out/f"{s}.jsonl.gz").write_bytes(gzip.compress(raw,mtime=0))
    (out/"baseline.json").write_bytes((pack(metrics)+"\n").encode())
    return metrics


if __name__=="__main__":
    print(pack(build()))
