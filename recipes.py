"""Deterministic v2 recipe bank; original v1 rows remain unchanged."""
from __future__ import annotations

def add_v2(root, buckets, asset, png, wav):
    palette = [
        ("orange", (245,139,45)), ("blue", (70,134,228)), ("green", (92,190,94)),
        ("pink", (233,102,166)), ("yellow", (233,206,60)), ("purple", (155,98,226)),
    ]
    shapes = ("disc","square","diamond")
    for i in range(30):
        group = f"lab-v2-{i:02}"
        split = {0:"validation",1:"test"}.get(i % 5, "train")
        tier = i % 3
        color, base = palette[i % len(palette)]
        rgb = tuple(max(0,min(255,v + 4*(i // len(palette)-2))) for v in base)
        for variant in range(2):
            key = f"{group}-{variant}"
            n = i * 2 + variant + 8
            shape = shapes[(i // len(palette) + variant) % len(shapes)]
            def add(mode, task, x, y, media=None):
                row = {"schema":1,"id":f"{mode}-{key}","group":group,"split":split,
                       "mode":mode,"task":task,"input":x,"target":y,
                       "source":{"kind":"synthetic","generator":"recipes.py:add_v2",
                                 "license":"CC0-1.0","license_url":"https://creativecommons.org/publicdomain/zero/1.0/"}}
                if media: row["asset"] = media
                buckets[mode,split].append(row)
            if tier == 0:
                add("text","unit_conversion",{"text":f"Convert {n} minutes to seconds. Reply with the number."},{"text":str(n*60)})
                add("code","list_transform",{"language":"python","prompt":f"Write adjust(values) returning a new list with {n} added to each integer."},{"code":f"def adjust(values):\n    return [x + {n} for x in values]\n","examples":[{"args":[[0,2,-3]],"returns":[n,n+2,n-3]}]})
                add("table","argmax",{"columns":["station","count"],"rows":[["North",n],["East",n-3],["West",n+2]],"question":"Which station has the highest count?"},{"station":"West"})
            elif tier == 1:
                add("text","deduction",{"text":f"A crate holds {n} blue tokens and {n+3} white tokens. Remove {variant+2} blue tokens. How many tokens remain?"},{"text":str(2*n+1-variant)})
                add("code","filter",{"language":"python","prompt":f"Write keep(values) returning only integers at least {n}, in input order."},{"code":f"def keep(values):\n    return [x for x in values if x >= {n}]\n","examples":[{"args":[[n+2,n-2,n]],"returns":[n+2,n]}]})
                add("table","lookup",{"columns":["bus","minute"],"rows":[["A",n-2],["B",n],["C",n+3]],"question":"When does bus B leave?"},{"minute":n})
            else:
                add("text","reformat",{"text":f"Return exactly the compact JSON array for these two integers in order: {n+2}, {n}."},{"text":f"[{n+2},{n}]"})
                add("code","mapping",{"language":"python","prompt":f"Write index(values) returning a dict mapping each string in values to its starting position, starting at {n}. Assume strings are unique."},{"code":f"def index(values):\n    return {{value: pos for pos, value in enumerate(values, start={n})}}\n","examples":[{"args":[["x","a"]],"returns":{"x":n,"a":n+1}}]})
                add("table","difference",{"columns":["day","orders"],"rows":[["Mon",n],["Tue",n+variant+3]],"question":"By how many did orders rise?"},{"increase":variant+3})
            img = asset(root,"image",key,"png",png(56+2*n,rgb,shape))
            itask, request, ans = [
                ("shape_classification","Name the central shape.",{"shape":shape}),
                ("colour_classification","Name the closest basic colour of the foreground shape.",{"colour":color}),
                ("caption","Describe the central flat shape.",{"text":f"A centred {color} {shape} against a dark background."}),
            ][tier]
            add("image",itask,{"request":request},ans,img)
            pulses = 2 + ((i+variant) % 6)
            hz = 275 + n*11
            # Every clip has full one-second duration at exactly 8 kHz.
            sound = asset(root,"audio",key,"wav",wav(hz,pulses))
            atask, request, ans = [
                ("count_pulses","Count the tones.",{"pulse_count":pulses}),
                ("pulse_parity","Is the number of tones odd or even?",{"parity":"odd" if pulses%2 else "even"}),
                ("pulse_threshold","Are there at least five tones?",{"at_least_five":pulses>=5}),
            ][tier]
            add("audio",atask,{"request":request,"sample_rate":8000},ans,sound)
            if tier == 0:
                f = lambda t: n + (variant+2)*t
            elif tier == 1:
                f = lambda t: n - t*t
            else:
                f = lambda t: n + (variant+1)*t*t
            add("motion",("linear_next","negative_acceleration","positive_acceleration")[tier],
                {"axes":["frame","x"],"observations":[[t,f(t)] for t in range(5)]},{"next":[5,f(5)]})
            w, d, h = n, variant+2, 2+((n+i)%7)
            obj = f"o box\nv 0 0 0\nv {w} 0 0\nv {w} {d} 0\nv 0 {d} 0\nv 0 0 {h}\nv {w} 0 {h}\nv {w} {d} {h}\nv 0 {d} {h}\nf 4 3 2 1\nf 5 6 7 8\nf 1 2 6 5\nf 2 3 7 6\nf 3 4 8 7\nf 4 1 5 8\n"
            mesh = asset(root,"mesh",key,"obj",obj.encode())
            mtask, ask, ans = [
                ("geometry_bounds","Give the axis-aligned width, depth and height.",{"dimensions":[w,d,h]}),
                ("geometry_volume","Find the enclosed volume.",{"volume":w*d*h}),
                ("geometry_surface","Find the total surface area.",{"surface_area":2*(w*d+w*h+d*h)}),
            ][tier]
            add("mesh",mtask,{"format":"obj","question":ask},ans,mesh)
