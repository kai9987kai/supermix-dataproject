# Key-and-door planning

Original synthetic examples licensed CC0 1.0. Moves are N/E/S/W on a visible map. A key (`K`) is picked up automatically and persists; a locked door (`D`) is passable only when the agent holds a key. Walls are `#`, open cells are `.`, and coordinates are zero-based row/column.

For each start and goal, two rows differ only in whether the agent starts with a key. In one of each map's two paired scenarios, the agent without a key cannot get to the key and the goal is unreachable. There are 4,800 rows on 1,200 layouts, with 3,600 train, 600 validation and 600 test. The test split includes ring layouts omitted from training and validation. Layout IDs reject rotations and reflections, and layouts used in the earlier grid-planning set are excluded.

Provide only `input`. The target includes reachability, shortest distance, all optimal first steps, and one legal shortest trajectory. Score any legal shortest route as correct, not just the supplied tie-break route. Benchmark both members of each pair and report reachability and route completion separately. A policy that always predicts reachable gets 75% on reachability here, but fails the blocked scenarios. No SUPERMIX results are claimed.

Run `python keydoor.py verify` to check labels, replay expert paths and verify checksums.
