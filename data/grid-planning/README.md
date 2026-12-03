# Grid-world planning

Original synthetic data under [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/). Each row gives a visible grid, a start and a goal. The task is to detect unreachable goals or supply a shortest valid route. The solver runs on actual generated boards, not assumed success probabilities.

| Split | Layouts | Queries | Unreachable |
| --- | ---: | ---: | ---: |
| Train | 1,200 | 7,200 | 3,600 |
| Validation | 300 | 1,800 | 900 |
| Test | 300 | 1,800 | 900 |

Each layout has three reachable and three unreachable queries. The splitter treats a board and its rotations/reflections as the same layout. Half the test queries use a **closed-ring obstacle family** absent from train and validation. These are still generated, fully observable, static environments; this set does not evaluate exploration or partial observability.

Input coordinates are zero-based `[row, column]`, with `.` for an open cell and `#` for a wall. Moves are N/E/S/W only, with unit cost. The target contains a reachability flag, shortest distance, every optimal first action, and one reference trajectory. The verifier recomputes shortest distances using graph search in both directions; all 5,400 reachable trajectories were also replayed separately. Accept any legal shortest trajectory, not just the reference sequence. For an unreachable goal, distance is null and action arrays are empty.

Load gzip JSONL with `gzip.open(path, "rt", encoding="utf-8")`. Give the model only `input`, not the layout family, group, or target. Score reachability, first-step correctness, and legal shortest-route completion separately. Compare the ring subset to the familiar families.

```sh
python grid_planning.py verify
python grid_planning.py baseline
python grid_planning.py build
```

The [wall-blind baseline](baseline.json) predicts that every goal is reachable, so it gets **50.0%** reachability accuracy; on reachable test queries its first move is optimal **77.2%** of the time (73.3% on rings). That does not mean it completes those routes. These are baseline scores, not a measured SONAPSE or SUPERMIX model result.
