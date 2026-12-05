"""Compact, original PCM/raster and indexed mesh/motion fusion benchmarks."""
from collections import defaultdict
from hashlib import sha256
from itertools import product
from random import Random
import gzip

from ledger_reconciliation import ROOT, pack

GROUPS = {"train": 600, "validation": 100, "test": 100}
MESH_GROUPS = {k:2*v for k,v in GROUPS.items()}
AUDIO_TEXT = ("The clip has two consecutive 16-sample tone windows. A window "
              "contains either one cycle (low) or two cycles (high). At the specified "
              "raster coordinates [x,y], the first cell labels low and the cell "
              "immediately to its right labels high. Palette 1 is amber and 2 is violet. "
              "Return the palette name for note {note}.")
MESH_TEXT = ("The indexed triangle mesh describes two disconnected solid axis-aligned "
             "boxes, not a single solid. For each trajectory frame [x,y,z], contact "
             "occurs if the point lies in or on either box. Return the first contact "
             "frame (zero indexed), or null if all frames are clear. Do not interpolate.")


def tone(bit, phase, amp, bias, kind):
    cycle = 16//(bit+1)
    return [bias+amp*(1 if p<cycle//2 else -1) if kind=="square"
            else bias+amp*(cycle//2-abs(p-cycle//2)*2)
            for p in ((i+phase)%cycle for i in range(16))]


def decode(samples, midpoint=True):
    if len(samples)!=16:
        raise ValueError("Unexpected note size")
    center = (max(samples)+min(samples))/2 if midpoint else 0
    edges = sum(samples[i-1]<center<=x for i,x in enumerate(samples))
    if edges not in (1,2):
        raise ValueError("Cannot classify note")
    return edges-1


def solve_audio(inp, midpoint=True):
    note = int(inp["request"][-2])-1
    x,y = inp["legend"]
    bit = decode(inp["pcm"][16*note:16*(note+1)],midpoint)
    return {"palette":{1:"amber",2:"violet"}[inp["raster"][y][x+bit]]}


FACES = ((0,1,3,2),(4,6,7,5),(0,4,5,1),(2,3,7,6),(0,2,6,4),(1,5,7,3))


def box(lo,hi):
    return [[lo[k] if i & (4>>k)==0 else hi[k] for k in range(3)] for i in range(8)]


def make_mesh(rects, vertex_order, face_order):
    vertices = [v for lo,hi in rects for v in box(lo,hi)]
    triangles = [(offset+a,offset+b,offset+c) for offset in (0,8)
                 for face in FACES for a,b,c in ((face[0],face[1],face[2]),(face[0],face[2],face[3]))]
    ix = {v:i for i,v in enumerate(vertex_order)}
    return {"vertices":[vertices[k] for k in vertex_order],
            "triangles":[[ix[j] for j in triangles[k]] for k in face_order]}


def solve_mesh(inp, separate=True):
    mesh = inp["mesh"]
    vertices = mesh["vertices"]
    if separate:
        graph = [set() for _ in vertices]
        for tri in mesh["triangles"]:
            for v in tri:
                graph[v].update(tri)
        unseen, components = set(range(len(vertices))), []
        while unseen:
            stack, pts = [unseen.pop()], []
            while stack:
                v = stack.pop()
                pts.append(vertices[v])
                nbr = graph[v] & unseen
                unseen -= nbr
                stack.extend(nbr)
            components.append(pts)
        if len(components)!=2 or any(len(c)!=8 for c in components):
            raise ValueError("Expected two closed box components")
    else:
        components = [vertices]
    bounds = [[(min(d),max(d)) for d in zip(*pts)] for pts in components]
    for frame,pt in enumerate(inp["track"]):
        if any(all(a<=v<=b for v,(a,b) in zip(pt,rect)) for rect in bounds):
            return {"first_contact":frame}
    return {"first_contact":None}


def audio_cases(rng, holdout):
    x,y = rng.randrange(4),rng.randrange(5)
    bg = [[rng.randrange(4) for _ in range(5)] for _ in range(5)]
    a,b = [[row[:] for row in bg] for _ in (0,1)]
    a[y][x:x+2], b[y][x:x+2] = [1,2],[2,1]
    rasters = [a,b]
    phase = [rng.randrange(16),rng.randrange(16)]
    amp = [rng.randint(10,50),rng.randint(10,50)]
    bias = [rng.choice([-1,1])*9*v if holdout else 0 for v in amp]
    kind = "triangle" if holdout else "square"
    pcms = [tone(j,phase[0],amp[0],bias[0],kind)+tone(1-j,phase[1],amp[1],bias[1],kind)
            for j in (0,1)]
    return [(dict(request=AUDIO_TEXT.format(note=k+1),raster=rasters[i],legend=[x,y],
                  pcm=pcms[j],sample_rate=1600),
             {"palette":("amber","violet")[(i+j+k)%2]})
            for i,j,k in product((0,1),repeat=3)]


def mesh_cases(rng, holdout):
    x,y,z = [rng.randrange(-100,101) for _ in range(3)]
    width,height,depth = rng.randint(5,9),rng.randint(2,5),rng.randint(1,3)
    v,f = list(range(16)),list(range(24))
    rng.shuffle(v)
    rng.shuffle(f)
    meshes = [make_mesh([
        ([x-width,y-height,z-depth],[x+gap-1,y+height,z+depth]),
        ([x+gap+1,y-height,z-depth],[x+width,y+height,z+depth])],v,f)
              for gap in (-2,2)]
    prefix = rng.randint(7,10) if holdout else rng.randint(2,3)
    tracks = [[[x+lane,y,z-depth-prefix+i] for i in range(prefix+2*depth+2)]
              for lane in (-2,2)]
    return [(dict(request=MESH_TEXT,mesh=meshes[i],track=tracks[j]),
             {"first_contact":None if i==j else prefix})
            for i,j in product((0,1),repeat=2)]


MODES = {
    "tone_legend": (GROUPS, audio_cases, solve_audio, ("raster","pcm","request"),
                    "audio+image+text", "read_tone_legend"),
    "mesh_passage": (MESH_GROUPS, mesh_cases, solve_mesh, ("mesh","track"),
                     "mesh+motion+text", "find_first_contact"),
}


def generate(name):
    sizes,cases,_,_,mode,task = MODES[name]
    result = {}
    for salt,(split,n) in enumerate(sizes.items()):
        rng = Random(963100+salt+(name=="mesh_passage")*100)
        rows = []
        for i in range(n):
            batch = cases(rng,split=="test" and i%2==0)
            group = sha256(pack(batch).encode()).hexdigest()
            rng.shuffle(batch)
            for p,(inp,target) in enumerate(batch):
                rows.append(dict(schema=1,id=f"{group}-{p}",group=group,split=split,
                                 mode=mode,task=task,input=inp,target=target,
                                 source=dict(kind="synthetic",license="CC0-1.0",
                                             generator=f"multimodal_pairs.py:{name}/v1")))
        rng.shuffle(rows)
        result[split]=rows
    return result


def validate(name,splits):
    sizes,_,solve,factors,_,_ = MODES[name]
    if set(splits)!=set(sizes):
        raise ValueError("Invalid split names")
    seen, observed_groups = set(),set()
    report = {}
    for split,rows in splits.items():
        groups = defaultdict(list)
        shortcut = held_out = 0
        for r in rows:
            x = r["input"]
            raw = pack(x)
            if (raw in seen or r["group"] in observed_groups or r["split"]!=split
                    or r["source"]["license"]!="CC0-1.0" or solve(x)!=r["target"]):
                raise ValueError("Invalid, duplicate, or unreplayable input")
            seen.add(raw)
            groups[r["group"]].append(r)
            if name=="tone_legend":
                held_out += min(x["pcm"][:16])>0 or max(x["pcm"][:16])<0
            else:
                held_out += len(x["track"])>=11
            try:
                shortcut += solve(x,False)==r["target"]
            except ValueError:
                pass
        for group in groups.values():
            if len(group)!=2**len(factors) or len({r["id"] for r in group})!=len(group):
                raise ValueError("Invalid crossed group")
            for missing in factors:
                pairs = defaultdict(list)
                for r in group:
                    pairs[pack({k:v for k,v in r["input"].items() if k!=missing})].append(pack(r["target"]))
                if len(pairs)!=len(group)//2 or any(len(p)!=2 or p[0]==p[1] for p in pairs.values()):
                    raise ValueError(f"Degenerate modality ablation: {missing}")
        if name=="mesh_passage":
            # Prefix length is recoverable from calibrated geometry and initial track position.
            held_out = sum(min(v[2] for v in r["input"]["mesh"]["vertices"])-r["input"]["track"][0][2]>=7
                           for r in rows)
        if len(groups)!=sizes[split] or held_out!=(len(rows)//2 if split=="test" else 0):
            raise ValueError("Wrong split or holdout size")
        observed_groups.update(groups)
        report[split] = dict(rows=len(rows),groups=len(groups),held_out=held_out,
                             shortcut_exact_accuracy=shortcut/len(rows),
                             missing_factor_row_ceiling=.5,missing_factor_group_ceiling=0)
    return report


def build(name):
    splits = generate(name)
    metrics = validate(name,splits)
    out = ROOT/"data"/name
    out.mkdir(parents=True,exist_ok=True)
    for s,rows in splits.items():
        (out/f"{s}.jsonl.gz").write_bytes(gzip.compress(("\n".join(map(pack,rows))+"\n").encode(),mtime=0))
    (out/"baseline.json").write_bytes((pack(metrics)+"\n").encode())
    return metrics


if __name__=="__main__":
    print(pack({name:build(name) for name in MODES}))
