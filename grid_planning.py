"""Generate original grid-world planning tasks with verified shortest paths."""
from __future__ import annotations
import argparse
from collections import Counter, defaultdict, deque
import gzip
import hashlib
from itertools import product
import json
from pathlib import Path
from random import Random

ROOT=Path(__file__).resolve().parent
SEED=1203901
MAPS={"train":1200,"validation":300,"test":300}
MOVES={"N":(-1,0),"E":(0,1),"S":(1,0),"W":(0,-1)}
LICENSE="CC0-1.0"
LICENSE_URL="https://creativecommons.org/publicdomain/zero/1.0/"
FAMILIES={"divider","switchback","ring"}

def dump(o):
    return json.dumps(o,sort_keys=True,separators=(",",":"),allow_nan=False)

def digest(raw):
    return hashlib.sha256(raw).hexdigest()

def layout_id(grid):
    rotations=[]
    v=tuple(grid)
    for _ in range(4):
        rotations.extend((v,tuple(r[::-1] for r in v)))
        v=tuple("".join(row) for row in zip(*v[::-1]))
    return digest("\n".join(min(rotations)).encode())

def adjacent(grid,p):
    r,c=p
    for direction,(dr,dc) in MOVES.items():
        nr,nc=r+dr,c+dc
        if 0<=nr<len(grid) and 0<=nc<len(grid[nr]) and grid[nr][nc]==".":
            yield direction,(nr,nc)

def distance_map(grid,origin):
    pending=deque([origin])
    dist={origin:0}
    while pending:
        p=pending.popleft()
        for _,q in adjacent(grid,p):
            if q not in dist:
                dist[q]=dist[p]+1
                pending.append(q)
    return dist

def solve(grid,start,goal):
    dist=distance_map(grid,goal)
    if start not in dist:
        return {"reachable":False,"distance":None,"optimal_first_steps":[],"actions":[]}
    def onward(p):
        return [(move,q) for move,q in adjacent(grid,p) if dist.get(q)==dist[p]-1]
    p=start
    path=[]
    while p!=goal:
        move,p=onward(p)[0]
        path.append(move)
    return {"reachable":True,"distance":dist[start],
            "optimal_first_steps":[m for m,_ in onward(start)],"actions":path}

def board(rng,family):
    n=rng.choice([7,8,9,10])
    cells=[["." for _ in range(n)] for _ in range(n)]
    if family=="ring":
        w=rng.randint(3,n-2)
        h=rng.randint(3,n-2)
        r=rng.randint(0,n-h)
        c=rng.randint(0,n-w)
        for y,x in product(range(r,r+h),range(c,c+w)):
            if y in (r,r+h-1) or x in (c,c+w-1):
                cells[y][x]="#"
    else:
        a=rng.randint(2,n-3)
        b=rng.choice([c for c in range(2,n-2) if c!=a]) if family=="switchback" else a
        middle=rng.randint(2,n-3)
        for y in range(n):
            cells[y][a if y<middle else b]="#"
        for x in range(min(a,b),max(a,b)+1):
            cells[middle][x]="#"
        if rng.randrange(2):
            cells=[list(row) for row in zip(*cells)]
    for y,x in product(range(n),repeat=2):
        if cells[y][x]=="." and rng.random()<0.13:
            cells[y][x]="#"
    return tuple("".join(row) for row in cells)

def query_pairs(grid,rng):
    available={(r,c) for r,line in enumerate(grid) for c,v in enumerate(line) if v=="."}
    points=sorted(available)
    component={}
    while available:
        origin=min(available)
        group=distance_map(grid,origin).keys()
        component.update((p,origin) for p in group)
        available.difference_update(group)
    if len(set(component.values()))<2:
        return None
    sampled=set()
    queries=[]
    for reachable in (True,False)*3:
        for _ in range(180):
            a,b=rng.sample(points,2)
            if (component[a]==component[b])!=reachable or (a,b) in sampled:
                continue
            if sum(abs(x-y) for x,y in zip(a,b))<3:
                continue
            sampled.add((a,b))
            queries.append((a,b))
            break
        else:
            return None
    rng.shuffle(queries)
    return queries

def generate(seed=SEED,counts=MAPS):
    rng=Random(seed)
    results={}
    used=set()
    for split,total in counts.items():
        rows=[]
        for i in range(total):
            family=("ring" if split=="test" and i%2==0 else
                    "switchback" if (i//2 if split=="test" else i)%2 else "divider")
            for _ in range(1500):
                grid=board(rng,family)
                lid=layout_id(grid)
                if lid in used:
                    continue
                if (pairs:=query_pairs(grid,rng)) is not None:
                    break
            else:
                raise ValueError(f"Unable to generate diverse grid: {split}/{family}")
            used.add(lid)
            for q,(a,b) in enumerate(pairs):
                rows.append({"schema":1,"id":f"grid-{lid[:20]}-{q}","group":lid,
                             "mode":"environment","task":"shortest_route","split":split,
                             "input":{"grid":list(grid),"start":list(a),"goal":list(b)},
                             "target":solve(grid,a,b),
                             "source":{"kind":"synthetic","layout_family":family,"generator":"grid_planning.py:generate/v1","license":LICENSE}})
        rng.shuffle(rows)
        results[split]=rows
    return results

def validate_rows(rows):
    if set(rows)!=set(MAPS):
        raise ValueError("Unexpected grid splits")
    seen=set()
    layouts={}
    counts={}
    for split,items in rows.items():
        buckets=defaultdict(Counter)
        pairs=defaultdict(set)
        families=Counter()
        for r in items:
            family=r["source"]["layout_family"]
            x=r["input"]
            grid=tuple(x["grid"])
            start,goal=tuple(x["start"]),tuple(x["goal"])
            if (not 7<=len(grid)<=10 or any(len(z)!=len(grid) or not set(z)<={".","#"} for z in grid)
                or len(start)!=2 or len(goal)!=2 or start==goal
                or not all(type(y) is int and 0<=y<len(grid) for y in start+goal)
                or grid[start[0]][start[1]]!="." or grid[goal[0]][goal[1]]!="."):
                raise ValueError("Invalid input grid or coordinates")
            lid=layout_id(grid)
            if (r["id"] in seen or lid!=r["group"] or r["split"]!=split or r["schema"]!=1
                or r["task"]!="shortest_route" or r["mode"]!="environment"
                or family not in FAMILIES or (family=="ring" and split!="test")
                or r["source"]["license"]!=LICENSE or r["source"]["kind"]!="synthetic"
                or (start,goal) in pairs[lid]):
                raise ValueError("Invalid or duplicate grid record")
            seen.add(r["id"])
            pairs[lid].add((start,goal))
            if layouts.setdefault(lid,(split,family,grid))!=(split,family,grid):
                raise ValueError("Canonical layout reused across a split, family or transform")
            y=r["target"]
            expected=solve(grid,start,goal)
            # Independent forward distances check the reverse-oracle result.
            forward=distance_map(grid,start).get(goal)
            if y!=expected or y["distance"]!=forward:
                raise ValueError(f"Incorrect target for {r['id']}")
            buckets[lid][y["reachable"]]+=1
            families[family]+=1
        if not buckets or any(t!={True:3,False:3} for t in buckets.values()):
            raise ValueError("Unbalanced reachability per map")
        counts[split]={"rows":len(items),"maps":len(buckets),"reachable":sum(c[True] for c in buckets.values()),
                       "by_family":dict(families)}
    return counts

def build(base):
    dataset=generate()
    results=validate_rows(dataset)
    base.mkdir(parents=True,exist_ok=True)
    manifest={"schema":1,"license":LICENSE,"license_url":LICENSE_URL,"seed":SEED,"shards":{}}
    for split,rows in dataset.items():
        raw=("".join(dump(r)+"\n" for r in rows)).encode()
        f=base/f"{split}.jsonl.gz"
        with f.open("wb") as h:
            with gzip.GzipFile(filename="",mode="wb",fileobj=h,mtime=0,compresslevel=6) as z:
                z.write(raw)
        manifest["shards"][split]={**results[split],"sha256":digest(f.read_bytes())}
    (base/"manifest.json").write_bytes((json.dumps(manifest,indent=2,sort_keys=True)+"\n").encode())
    return results

def load(base):
    m=json.loads((base/"manifest.json").read_bytes())
    if m["schema"]!=1 or m["seed"]!=SEED or m["license"]!=LICENSE or m["license_url"]!=LICENSE_URL or set(m["shards"])!=set(MAPS):
        raise ValueError("Invalid grid manifest")
    result={}
    for split in MAPS:
        raw=(base/f"{split}.jsonl.gz").read_bytes()
        if digest(raw)!=m["shards"][split]["sha256"]:
            raise ValueError(f"Grid shard digest failed: {split}")
        result[split]=[json.loads(line) for line in gzip.decompress(raw).splitlines()]
    actual=validate_rows(result)
    for split,c in actual.items():
        if c["maps"]!=MAPS[split] or any(v!=m["shards"][split][k] for k,v in c.items()):
            raise ValueError("Unexpected grid shard counts")
    return result,actual

def baseline(rows):
    report={"method":"wall_blind_manhattan","results":{}}
    for split in ("validation","test"):
        detail=defaultdict(Counter)
        for row in rows[split]:
            x,y=row["input"],row["target"]
            grp=row["source"]["layout_family"]
            for s in (grp,"all"):
                count=detail[s]
                count["rows"]+=1
                if not y["reachable"]:
                    continue
                count["reachable"]+=1
                start,goal=x["start"],x["goal"]
                def gap(r,c):
                    return abs(r-goal[0])+abs(c-goal[1])
                guess=min(MOVES,key=lambda k:gap(start[0]+MOVES[k][0],start[1]+MOVES[k][1]))
                count["optimal_first"]+=guess in y["optimal_first_steps"]
                count["exact_distance"]+=gap(*start)==y["distance"]
        report["results"][split]={k:{"rows":v["rows"],"reachable":v["reachable"],
                                     "always_reachable_accuracy":v["reachable"]/v["rows"],
                                     "optimal_first_step_on_reachable":v["optimal_first"]/v["reachable"],
                                     "exact_distance_on_reachable":v["exact_distance"]/v["reachable"]}
                                  for k,v in detail.items()}
    return report

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("command",choices=("build","verify","baseline"))
    args=p.parse_args()
    base=ROOT/"data"/"grid-planning"
    if args.command=="build":
        result=build(base)
    else:
        rows,counts=load(base)
        result=counts if args.command=="verify" else baseline(rows)
    print(json.dumps(result,indent=2,sort_keys=True))

if __name__=="__main__":
    main()
