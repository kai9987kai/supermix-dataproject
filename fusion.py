"""Generate paired-input tasks whose answers depend on multiple channels."""
from __future__ import annotations
from random import Random

def add_fusion(root, buckets, asset, png, wav):
    shapes = ("disc", "square", "diamond")
    for i in range(120):
        rng = Random(41201+i)
        group = f"fusion-v3-{i:03d}"
        split = {0:"validation",1:"test"}.get(i%5,"train")
        shape = rng.choice(shapes)
        pulses = rng.randint(2,7)
        rgb = (70+i, rng.randint(145,220), rng.randint(145,225))
        image = {"role":"image",**asset(root,"image",group,"png",png(72+i%12,rgb,shape))}
        audio = {"role":"audio",**asset(root,"audio",group,"wav",wav(1000+i*7,pulses))}
        width, depth, height = 81+i, 2+rng.randrange(6), 3+rng.randrange(6)
        obj = f"o gate\nv 0 0 0\nv {width} 0 0\nv {width} {depth} 0\nv 0 {depth} 0\nv 0 0 {height}\nv {width} 0 {height}\nv {width} {depth} {height}\nv 0 {depth} {height}\nf 4 3 2 1\nf 5 6 7 8\nf 1 2 6 5\nf 2 3 7 6\nf 3 4 8 7\nf 4 1 5 8\n"
        mesh = {"role":"mesh",**asset(root,"mesh",group,"obj",obj.encode("ascii"))}
        def add(task, parts, observed, target):
            buckets["fusion",split].append({
                "schema":1, "id":f"{group}-{task}", "group":group, "split":split, "mode":"fusion",
                "task":task, "input":observed, "target":target, "assets":parts,
                "source":{"kind":"synthetic","generator":"fusion.py:add_fusion",
                          "license":"CC0-1.0","license_url":"https://creativecommons.org/publicdomain/zero/1.0/"}
            })
        add("identify_and_count",[image,audio],{"request":"Name the central shape and count the tones."},
            {"shape":shape,"pulse_count":pulses})

        mismatch = (i//5)%2
        change = (i//10)%3
        stated_shape = rng.choice([s for s in shapes if s!=shape]) if mismatch and change!=1 else shape
        stated_count = rng.choice([p for p in range(2,8) if p!=pulses]) if mismatch and change!=0 else pulses
        add("check_manifest",[image,audio],
            {"request":"Does the manifest agree with both media files? Name any mismatched fields.",
             "manifest":{"shape":stated_shape,"pulse_count":stated_count}},
            {"matches":not mismatch,"mismatched_fields":(
                (["shape"] if stated_shape!=shape else [])+
                (["pulse_count"] if stated_count!=pulses else []))})

        multiplier, opening = rng.randint(2,12), rng.randint(0,20)
        add("score_from_audio",[audio],
            {"request":"Add the starting score to points earned from all audible tones.",
             "rules":{"starting_score":opening,"points_per_tone":multiplier}},
            {"final_score":opening+pulses*multiplier})

        labels = rng.sample(list(shapes),len(shapes))
        costs = rng.sample(range(1,50),len(shapes))
        add("image_table_lookup",[image],
            {"request":"Return the item code paired with the pictured shape in the table.",
             "columns":["shape","item_code"],"rows":list(zip(labels,costs))},
            {"item_code":costs[labels.index(shape)]})

        over = ((i//5 + i%5)%2)==0
        offset = rng.randint(1,16)
        span = width+offset if over else width-offset
        x = rng.randint(-40,25)
        add("mesh_motion_span",[mesh],
            {"request":"Compare the sampled trajectory's X span with the mesh X span. Return mesh span minus trajectory span and whether that difference is nonnegative.",
             "axis":"x","samples":[x,x+span//3,x+(2*span)//3,x+span]},
            {"remaining_span":width-span,"fits_span":width>=span})
