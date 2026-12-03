"""Paired, stateful grid routes in which a key is required to pass a door."""
from __future__ import annotations
from collections import Counter, defaultdict, deque
import gzip
import hashlib
import json
from pathlib import Path
from random import Random

from grid_planning import MOVES, adjacent, board, distance_map, layout_id

ROOT=Path(__file__).resolve().parent
SIZES={"train":900,"validation":150,"test":150}
SEED=2579057
LICENSE="CC0-1.0"

def dump(x):
    return json.dumps(x,sort_keys=True,separators=(",",":"),allow_nan=False)

def digest(raw):
    return hashlib.sha256(raw).hexdigest()

def transitions(grid,state):
    r,c,has_key=state
    for action,(dr,dc) in MOVES.items():
        i,j=r+dr,c+dc
        if not(0<=i<len(grid) and 0<=j<len(grid[i])):
            continue
        tile=grid[i][j]
        if tile=="#" or tile=="D" and not has_key:
            continue
        yield action,(i,j,has_key or tile=="K")

def solve(grid,start,goal,initial_key):
    state=(*start,initial_key or grid[start[0]][start[1]]=="K")
    q=deque([state])
    path={state:[]}
    first={state:set()}
    winners=[]
    d=None
    while q:
        p=q.popleft()
        if d is not None and len(path[p])>d:
            break
        if p[:2]==goal:
            d=len(path[p])
            winners.append(p)
            continue
        for action,n in transitions(grid,p):
            previous=first[p] if path[p] else {action}
            if n not in path:
                path[n]=path[p]+[action]
                first[n]=set(previous)
                q.append(n)
            elif len(path[n])==len(path[p])+1:
                first[n].update(previous)
    if not winners:
        return {"reachable":False,"distance":None,"actions":[],"optimal_first_steps":[]}
    all_first=set().union(*(first[p] for p in winners))
    return {"reachable":True,"distance":d,"actions":path[winners[0]],
            "optimal_first_steps":[a for a in MOVES if a in all_first]}

def existing_layouts(root):
    base=root/"data/grid-planning"
    out=set()
    for split in SIZES:
        with gzip.open(base/f"{split}.jsonl.gz","rt",encoding="utf-8") as f:
            out.update(json.loads(line)["group"] for line in f)
    return out

def board_with_door(grid,rng):
    coords=[(r,c) for r,line in enumerate(grid) for c,v in enumerate(line) if v=="#"]
    rng.shuffle(coords)
    for door in coords:
        sides=sorted(p for _,p in adjacent(grid,door))
        if len(sides)<2:
            continue
        candidates=[]
        while sides:
            region=set(distance_map(grid,sides[0]))
            sides=[x for x in sides if x not in region]
            if len(region)>=4:
                candidates.append(sorted(region))
        if len(candidates)<2:
            continue
        a,b=rng.sample(candidates,2)
        key,start_a,goal_a=rng.sample(a,3)
        start_b,goal_b=rng.sample(b,2)
        g=[list(row) for row in grid]
        g[door[0]][door[1]]="D"
        g[key[0]][key[1]]="K"
        return ["".join(row) for row in g],[(start_a,goal_b),(start_b,goal_a)]
    return None

def build_rows(seed=SEED,sizes=SIZES,reserved=()):
    rng=Random(seed)
    taken=set(reserved)
    result={}
    for split,m in sizes.items():
        rows=[]
        for j in range(m):
            family=("ring" if split=="test" and j%2==0 else
                    "switchback" if (j//2 if split=="test" else j)%2 else "divider")
            for _ in range(1200):
                raw=board(rng,family)
                gid=layout_id(raw)
                if gid in taken:
                    continue
                built=board_with_door(raw,rng)
                if built is not None:
                    break
            else:
                raise ValueError("Could not build diverse door maps")
            taken.add(gid)
            grid,scenarios=built
            for k,(start,goal) in enumerate(scenarios):
                for initial in (False,True):
                    rows.append({"schema":1,"id":f"keydoor-{gid[:24]}-{k}{int(initial)}","group":gid,
                                 "mode":"environment","task":"keydoor_shortest_route","split":split,
                                 "input":{"grid":grid,"start":list(start),"goal":list(goal),"initial_has_key":initial},
                                 "target":solve(grid,start,goal,initial),
                                 "source":{"kind":"synthetic","generator":"keydoor.py:build_rows/v1",
                                           "layout_family":family,"license":LICENSE}})
        rng.shuffle(rows)
        result[split]=rows
    return result

def check_rows(dataset,reserved=()):
    res={}
    ids=set()
    seen={}
    blocked=set(reserved)
    if set(dataset)!=set(SIZES):
        raise ValueError("Unexpected split keys")
    for split,rows in dataset.items():
        stats=Counter()
        groups=defaultdict(Counter)
        scenarios=defaultdict(Counter)
        for r in rows:
            v=r["input"];grid=v["grid"];n=len(grid);start,goal=tuple(v["start"]),tuple(v["goal"])
            layout_family=r["source"]["layout_family"]
            if (not 7<=n<=10 or any(len(x)!=n or set(x)-set("#.DK") for x in grid)
                or sum(x.count("K") for x in grid)!=1 or sum(x.count("D") for x in grid)!=1
                or type(v["initial_has_key"]) is not bool or any(len(p)!=2 or any(type(y) is not int or not 0<=y<n for y in p) or grid[p[0]][p[1]]!="." for p in (start,goal))):
                raise ValueError("Malformed key-door grid")
            stripped=[x.replace("D","#").replace("K",".") for x in grid]
            gid=layout_id(stripped)
            if (gid!=r["group"] or gid in blocked or seen.setdefault(gid,(split,layout_family,grid))!=(split,layout_family,grid)
                or r["id"] in ids or r["split"]!=split or r["task"]!="keydoor_shortest_route"
                or layout_family not in ("divider","switchback","ring") or (layout_family=="ring" and split!="test")):
                raise ValueError("Grid reuse or invalid metadata")
            ids.add(r["id"])
            expected=solve(grid,start,goal,v["initial_has_key"])
            if expected!=r["target"]:
                raise ValueError(f"Wrong key-door target: {r['id']}")
            if expected["reachable"]:
                a,b=start
                key=v["initial_has_key"]
                for move in expected["actions"]:
                    da,db=MOVES[move];a+=da;b+=db
                    if not(0<=a<n and 0<=b<n) or grid[a][b]=="#" or (grid[a][b]=="D" and not key):
                        raise ValueError("Illegal expert trajectory")
                    key=key or grid[a][b]=="K"
                if (a,b)!=goal:
                    raise ValueError("Expert trajectory did not reach the goal")
            groups[gid][expected["reachable"]]+=1
            scenarios[(gid,start,goal)][v["initial_has_key"]]+=1
            stats[layout_family]+=1
        if not groups or any(v!={True:3,False:1} for v in groups.values()) or any(v!={True:1,False:1} for v in scenarios.values()):
            raise ValueError("Incorrect balance or missing counterfactual pair")
        res[split]={"rows":len(rows),"layouts":len(groups),"reachable":sum(x[True] for x in groups.values()),"ring":stats["ring"]}
    return res

def build(root):
    reserved=existing_layouts(root)
    rows=build_rows(reserved=reserved)
    counts=check_rows(rows,reserved)
    base=root/"data/keydoor"
    base.mkdir(parents=True,exist_ok=True)
    manifest={"version":1,"license":LICENSE,"seed":SEED,"shards":{}}
    for split,x in rows.items():
        f=base/f"{split}.jsonl.gz"
        with f.open("wb") as raw:
            with gzip.GzipFile(filename="",fileobj=raw,mode="wb",mtime=0,compresslevel=6) as z:
                z.write(("".join(dump(r)+"\n" for r in x)).encode())
        manifest["shards"][split]={**counts[split],"sha256":digest(f.read_bytes())}
    (base/"manifest.json").write_bytes((json.dumps(manifest,indent=2,sort_keys=True)+"\n").encode())
    return counts

def verify(root):
    base=root/"data/keydoor"
    m=json.loads((base/"manifest.json").read_bytes())
    if m["version"]!=1 or m["license"]!=LICENSE or m["seed"]!=SEED or set(m["shards"])!=set(SIZES):
        raise ValueError("Invalid key-door manifest")
    rows={}
    for split in SIZES:
        raw=(base/f"{split}.jsonl.gz").read_bytes()
        if digest(raw)!=m["shards"][split]["sha256"]:
            raise ValueError(f"Key-door shard digest mismatch: {split}")
        rows[split]=[json.loads(l) for l in gzip.decompress(raw).splitlines()]
    actual=check_rows(rows,existing_layouts(root))
    for split,c in actual.items():
        if c["layouts"]!=SIZES[split] or any(m["shards"][split][k]!=v for k,v in c.items()):
            raise ValueError("Key-door manifest count mismatch")
    return actual

if __name__=="__main__":
    import argparse
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument("command",choices=("build","verify"))
    print(json.dumps({"build":build,"verify":verify}[a.parse_args().command](ROOT),sort_keys=True))
