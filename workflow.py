"""Synthetic workflow demonstrations and counterfactual outage recovery."""
from collections import defaultdict
from heapq import heappop, heappush
from pathlib import Path
from random import Random
import gzip
import hashlib
import json
import sys

ROOT = Path(__file__).resolve().parent
SIZES = {"train": 1600, "validation": 400, "test": 400}
CONFIGS = ("workflow_imitation", "workflow_recovery")
REQUEST = "Move the workpiece from start to goal. Obey station availability and minimise total cost. Return the actions in order."


def dump(x):
    return json.dumps(x, sort_keys=True, separators=(",", ":"))


def digest(x):
    return hashlib.sha256(dump(x).encode()).hexdigest()


def plan(q):
    """Dijkstra, with lexical action-order tie-breaking for the reference label."""
    outgoing = defaultdict(list)
    for step in q["steps"]:
        if step["station"] not in q["unavailable"]:
            outgoing[step["from"]].append(step)
    queue = [(0, (), q["start"])]
    visited = set()
    while queue:
        cost, path, node = heappop(queue)
        if node in visited:
            continue
        visited.add(node)
        if node == q["goal"]:
            return list(path)
        for step in outgoing[node]:
            heappush(queue, (cost+step["cost"], path+(step["action"],), step["to"]))
    raise ValueError("Goal is unreachable")


def optimal_cost(q):
    """Independent shortest-cost check by repeated edge relaxation."""
    edges = [s for s in q["steps"] if s["station"] not in q["unavailable"]]
    nodes = {node for s in edges for node in (s["from"], s["to"])} | {q["start"], q["goal"]}
    best = {node: float("inf") for node in nodes}
    best[q["start"]] = 0
    for _ in range(len(nodes)-1):
        old = best.copy()
        for s in edges:
            best[s["to"]] = min(best[s["to"]], old[s["from"]]+s["cost"])
        if old == best:
            break
    return best[q["goal"]]


def replay(q, actions):
    by_name = {s["action"]: s for s in q["steps"]}
    node, visited, cost = q["start"], {q["start"]}, 0
    trajectory = []
    for action in actions:
        step = by_name.get(action)
        if (step is None or step["station"] in q["unavailable"] or
            step["from"] != node or step["to"] in visited or node == q["goal"]):
            raise ValueError("Unknown, unavailable, or invalid next action")
        cost += step["cost"]
        trajectory.append({"state": node, "action": action, "next_state": step["to"],
                           "step_cost": step["cost"]})
        node = step["to"]
        visited.add(node)
    if node != q["goal"]:
        raise ValueError("Actions do not reach the goal")
    return {"actions": list(actions), "cost": cost, "trajectory": trajectory}


def score(q, actions):
    """Accept any optimal successful plan, not just exact reference action strings."""
    try:
        cost = replay(q, actions)["cost"]
    except ValueError:
        return {"success": False, "optimal": False, "cost": None}
    return {"success": True, "optimal": cost == optimal_cost(q), "cost": cost}


def scenario(rng, extended):
    # A completed preparation prefix, two disjoint processing lines, and decoys.
    alternate = rng.randint(5, 7) if extended else rng.randint(2, 4)
    goal = 4 + alternate
    decoy_count = rng.randint(2, 5)
    edges = [(0, 1, "prep", rng.randint(1, 12)), (1, 2, "prep", rng.randint(1, 12)),
             (2, 3, "direct", rng.randint(1, 3)), (3, goal, "direct", rng.randint(1, 3))]
    line = [2, *range(4, goal), goal]
    edges += [(a, b, "backup", rng.randint(3, 10)) for a, b in zip(line, line[1:])]
    for node in range(goal+1, goal+1+decoy_count):
        edges.append((rng.randrange(0, node), node, "decoy", rng.randint(1, 12)))
    # Signature is independent of random public node/action/station labels.
    sig = digest(edges)
    states = [f"W{x:02d}" for x in rng.sample(range(16, 97), goal+1+decoy_count)]
    actions = [f"A{x:02d}" for x in rng.sample(range(16, 97), len(edges))]
    stations = dict(zip(("prep", "direct", "backup", "decoy"),
                        [f"S{x:02d}" for x in rng.sample(range(16, 97), 4)]))
    steps = [{"from": states[a], "to": states[b], "station": stations[station],
              "action": actions[idx], "cost": cost}
             for idx, (a,b,station,cost) in enumerate(edges)]
    rng.shuffle(steps)
    return sig, states, stations, steps, goal


def generate():
    rng = Random(260316)
    seen = set()
    datasets = {config:{s:[] for s in SIZES} for config in CONFIGS}
    for split, count in SIZES.items():
        for i in range(count):
            extended = split == "test" and i%2 == 1
            for _ in range(500):
                sig, states, stations, steps, goal = scenario(rng, extended)
                if sig not in seen:
                    break
            else:
                raise ValueError("Could not draw a disjoint topology-and-cost signature")
            seen.add(sig)
            common = {"request": REQUEST, "goal": states[goal], "steps": steps}
            demo = {**common, "start": states[0], "unavailable": []}
            trace = replay(demo, plan(demo))
            cohort = "long_backup" if extended else "standard"
            src = {"kind":"synthetic", "license":"CC0-1.0", "generator":"workflow.py:generate/v1",
                   "cohort":cohort}
            core = {"schema":1, "group":sig, "split":split, "source":src}
            datasets["workflow_imitation"][split].append({
                **core, "id":sig+"-demo", "mode":"imitation", "task":"offline_workflow_demonstration",
                "input":demo, "target":trace,
            })
            prefix = trace["actions"][:2]
            old_plan = trace["actions"][2:]
            blocked = [stations["direct"], stations["backup"]]
            rng.shuffle(blocked)
            for j, station in enumerate(blocked):
                q = {**common, "start":states[2], "unavailable":[station],
                     "completed_actions":prefix, "previous_plan":old_plan}
                datasets["workflow_recovery"][split].append({
                    **core, "id":f"{sig}-recovery-{j}", "mode":"decision",
                    "task":"replan_after_station_outage", "input":q, "target":replay(q, plan(q)),
                })
        for config in CONFIGS:
            rng.shuffle(datasets[config][split])
    return datasets


def validate(datasets):
    if set(datasets) != set(CONFIGS) or any(set(splits) != set(SIZES) for splits in datasets.values()):
        raise ValueError("Unexpected workflow configurations or splits")
    groups, ids, input_keys = set(), set(), set()
    counts = {config:{} for config in CONFIGS}
    for split, count in SIZES.items():
        demo, pairs = {}, defaultdict(list)
        for config in CONFIGS:
            rows = datasets[config][split]
            counts[config][split] = len(rows)
            if len(rows) != count*(1 if config == "workflow_imitation" else 2):
                raise ValueError("Unexpected shard sizes")
            for r in rows:
                q, t = r["input"], r["target"]
                key = dump(q)
                if (r["split"] != split or r["id"] in ids or key in input_keys
                    or r["source"]["license"] != "CC0-1.0" or
                    replay(q, t["actions"]) != t or optimal_cost(q) != t["cost"]):
                    raise ValueError("Duplicated or invalid workflow row")
                ids.add(r["id"])
                input_keys.add(key)
                if config == "workflow_imitation":
                    g = r["group"]
                    if g in groups:
                        raise ValueError("Repeated scenario")
                    groups.add(g)
                    demo[g] = r
                else:
                    pairs[r["group"]].append(r)
        if set(pairs) != set(demo):
            raise ValueError("Recovery scenarios must resolve to same-split demonstrations")
        extended = 0
        for g, pair in pairs.items():
            if len(pair) != 2:
                raise ValueError("Recovery pair incomplete")
            a, b = (r["input"] for r in pair)
            t = demo[g]["target"]
            if ({k:v for k,v in a.items() if k != "unavailable"} !=
                {k:v for k,v in b.items() if k != "unavailable"} or
                len(a["unavailable"]) != 1 or len(b["unavailable"]) != 1 or
                a["unavailable"] == b["unavailable"] or a["steps"] != demo[g]["input"]["steps"] or
                a["start"] != t["trajectory"][1]["next_state"] or a["completed_actions"] != t["actions"][:2]
                or a["previous_plan"] != t["actions"][2:] or
                pair[0]["target"]["actions"] == pair[1]["target"]["actions"] or
                sum(score(r["input"], r["input"]["previous_plan"])["success"] for r in pair) != 1):
                raise ValueError("Recovery pair invalid")
            is_long = max(len(r["target"]["actions"]) for r in pair) >= 6
            cohort = "long_backup" if is_long else "standard"
            if any(r["source"]["cohort"] != cohort for r in [*pair, demo[g]]):
                raise ValueError("Invalid cohort")
            extended += is_long
        if extended != (count//2 if split=="test" else 0):
            raise ValueError("Unexpected holdout composition")
    return counts


def controls(datasets):
    out = {}
    for split, rows in datasets["workflow_recovery"].items():
        successes = sum(score(r["input"], r["input"]["previous_plan"])["success"] for r in rows)
        out[split] = {"reuse_pre_outage_plan_success": successes/len(rows),
                      "reuse_pre_outage_plan_pair_success": 0.0}
    return out


def build():
    datasets = generate()
    counts = validate(datasets)
    for config, splits in datasets.items():
        folder = ROOT/"data"/config
        folder.mkdir(parents=True, exist_ok=True)
        for split, rows in splits.items():
            raw = ("\n".join(map(dump, rows))+"\n").encode()
            (folder/f"{split}.jsonl.gz").write_bytes(gzip.compress(raw, mtime=0))
    notes = ROOT/"data"/"workflow-notes"
    notes.mkdir(parents=True, exist_ok=True)
    (notes/"baseline.json").write_bytes((json.dumps(controls(datasets),indent=2)+"\n").encode())
    return counts


if __name__ == "__main__":
    if sys.argv[1:] != ["build"]:
        raise SystemExit("Usage: python workflow.py build")
    print(json.dumps(build(), sort_keys=True))
