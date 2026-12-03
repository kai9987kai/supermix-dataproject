"""Check candidate workflows for execution errors and budget violations."""
from collections import Counter, defaultdict
from pathlib import Path
from random import Random
import gzip
import json
import sys

import workflow

ROOT = Path(__file__).resolve().parent
CONFIG = "plan_verification"
FAULTS = ("station_unavailable", "wrong_state", "over_budget")
REQUEST = ("Audit the proposed action list from start to goal. Return whether it finishes "
           "legally within budget, the first failure reason, its zero-based step index "
           "for action errors, and the cost of executed actions.")


def verdict(q, actions):
    node = q["start"]
    cost = 0
    seen = {node}
    by_action = {s["action"]:s for s in q["steps"]}
    for i, action in enumerate(actions):
        step = by_action.get(action)
        reason = None
        if step is None:
            reason = "unknown_action"
        elif node == q["goal"]:
            reason = "past_goal"
        elif step["from"] != node:
            reason = "wrong_state"
        elif step["station"] in q["unavailable"]:
            reason = "station_unavailable"
        elif step["to"] in seen:
            reason = "repeated_state"
        if reason:
            return {"accepted":False,"reason":reason,"step_index":i,"cost":cost}
        node = step["to"]
        seen.add(node)
        cost += step["cost"]
    reason = ("goal_not_reached" if node != q["goal"] else
              "over_budget" if cost > q["budget"] else "ok")
    return {"accepted":reason=="ok","reason":reason,"step_index":None,"cost":cost}


def read(source, split):
    with gzip.open(ROOT/"data"/source/f"{split}.jsonl.gz", "rt", encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def generate():
    rng = Random(260317)
    data = {}
    for split in workflow.SIZES:
        demos = {r["group"]:r for r in read("workflow_imitation", split)}
        recovery = defaultdict(list)
        for r in read("workflow_recovery", split):
            recovery[r["group"]].append(r)
        scenario_ids = sorted(demos)
        rng.shuffle(scenario_ids)
        rows = []
        for i, key in enumerate(scenario_ids):
            demo = demos[key]
            prefix = demo["target"]["actions"][:2]
            q = {**demo["input"], "request":REQUEST}
            # Sample either processing line, even when the longer line is not optimal.
            source = rng.choice(recovery[key])
            actions = prefix+source["target"]["actions"]
            cost = workflow.replay(q, actions)["cost"]
            q.update(proposed_actions=actions,budget=cost+rng.randint(1,5))
            positive, negative = q.copy(), q.copy()
            fault = FAULTS[i%len(FAULTS)]
            if fault == "station_unavailable":
                by_name = {s["action"]:s for s in q["steps"]}
                used = by_name[actions[2]]["station"]
                unused = source["input"]["unavailable"][0]
                positive["unavailable"] = [unused]
                negative["unavailable"] = [used]
            elif fault == "wrong_state":
                scrambled = actions.copy()
                j = rng.randrange(len(actions)-1)
                scrambled[j],scrambled[j+1] = scrambled[j+1],scrambled[j]
                negative["proposed_actions"] = scrambled
            else:
                negative["budget"] = cost-rng.randint(1,3)
            variants = [positive,negative]
            rng.shuffle(variants)
            for j, x in enumerate(variants):
                rows.append({
                    "schema":1, "id":f"{key}-audit-{j}", "group":key, "split":split,
                    "mode":"verification", "task":"audit_workflow",
                    "input":x, "target":verdict(x,x["proposed_actions"]),
                    "source":{"kind":"synthetic","license":"CC0-1.0",
                              "generator":"plan_verification.py:generate/v1",
                              "cohort":demo["source"]["cohort"]},
                })
        rng.shuffle(rows)
        data[split] = rows
    return data


def validate(data):
    counts = {}
    seen = set()
    if set(data)!=set(workflow.SIZES):
        raise ValueError("Unexpected splits")
    fault_field = dict(zip(FAULTS, ("unavailable","proposed_actions","budget")))
    for split, rows in data.items():
        sources = {r["group"]:r for r in read("workflow_imitation",split)}
        groups = defaultdict(list)
        ids = set()
        reasons = Counter()
        if len(rows)!=2*workflow.SIZES[split]:
            raise ValueError("Wrong split size")
        for r in rows:
            x, t = r["input"], r["target"]
            if (r["split"]!=split or r["id"] in ids or r["group"] not in sources or
                r["source"]["license"]!="CC0-1.0" or t!=verdict(x,x["proposed_actions"])):
                raise ValueError("Invalid audit row")
            ids.add(r["id"])
            groups[r["group"]].append(r)
            reasons[t["reason"]] += 1
        for group, pair in groups.items():
            if group in seen or len(pair)!=2 or sum(r["target"]["accepted"] for r in pair)!=1:
                raise ValueError("Invalid audit pair or cross-split leak")
            seen.add(group)
            good,bad = sorted(pair,key=lambda r:not r["target"]["accepted"])
            g,b = good["input"],bad["input"]
            reason = bad["target"]["reason"]
            changed = {k for k in set(g)|set(b) if g.get(k)!=b.get(k)}
            demo = sources[group]
            if (reason not in fault_field or changed!={fault_field[reason]} or
                len(g["proposed_actions"])!=len(b["proposed_actions"]) or
                any(g[k]!=demo["input"][k] for k in ("start","goal","steps")) or
                any(r["source"]["cohort"]!=demo["source"]["cohort"] for r in pair)):
                raise ValueError("Pair does not match its source or expected intervention")
            if workflow.replay(g,g["proposed_actions"])["cost"] != good["target"]["cost"]:
                raise ValueError("Positive plan fails independent replay")
            if reason=="over_budget":
                if workflow.replay(b,b["proposed_actions"])["cost"] <= b["budget"]:
                    raise ValueError("Negative plan did not exceed its budget")
            else:
                i = bad["target"]["step_index"]
                try:
                    workflow.replay(b,b["proposed_actions"])
                except ValueError:
                    prefix = b["proposed_actions"][:i]
                    action_index = {s["action"]:s for s in b["steps"]}
                    node = action_index[prefix[-1]]["to"] if prefix else b["start"]
                    if workflow.replay({**b,"goal":node},prefix)["cost"]!=bad["target"]["cost"]:
                        raise ValueError("Failure cost or prefix is wrong")
                    step = action_index[b["proposed_actions"][i]]
                    if not (step["from"]!=node if reason=="wrong_state" else
                            step["from"]==node and step["station"] in b["unavailable"]):
                        raise ValueError("Failure index or reason is wrong")
                else:
                    raise ValueError("Negative plan passed independent replay")
        if max(reasons[f] for f in FAULTS)-min(reasons[f] for f in FAULTS)>1:
            raise ValueError("Unbalanced failure types")
        counts[split] = len(rows)
    return counts


def controls(data):
    out = {}
    for split, rows in data.items():
        by_length = defaultdict(Counter)
        for r in rows:
            by_length[len(r["input"]["proposed_actions"])][r["target"]["accepted"]] += 1
        out[split] = {
            "length_only_binary_ceiling": sum(max(c.values()) for c in by_length.values())/len(rows),
            "binary_length_only_pair_ceiling": 0.0,
            "verdict_counts": dict(Counter(r["target"]["reason"] for r in rows)),
        }
    return out


def build():
    rows = generate()
    counts = validate(rows)
    dest = ROOT/"data"/CONFIG
    dest.mkdir(parents=True,exist_ok=True)
    for split, records in rows.items():
        raw = ("\n".join(workflow.dump(r) for r in records)+"\n").encode()
        (dest/f"{split}.jsonl.gz").write_bytes(gzip.compress(raw,mtime=0))
    (dest/"baseline.json").write_bytes((json.dumps(controls(rows),indent=2)+"\n").encode())
    return counts


if __name__ == "__main__":
    if sys.argv[1:] != ["build"]:
        raise SystemExit("Usage: python plan_verification.py build")
    print(json.dumps(build(),sort_keys=True))
