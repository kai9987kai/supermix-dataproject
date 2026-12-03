# Memory fork: paired history challenge

Original synthetic records, licensed [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/). This is a controlled memory task, not a benchmark of real-world navigation. The first cue sets a direction; each subsequent swap reverses it. Ignore waits, decoys and static. At the fork, give the resulting direction.

Each pair differs at exactly one cue or swap event. Its two final observations are identical, but the correct actions are opposite. In the long test slice, the final 16 events are also identical. Use only `input`, not pair metadata or labels. The terminal observation alone cannot distinguish the paired choices under independent inference.

| Split | Rows | Paired histories | Length |
| --- | ---: | ---: | --- |
| Train | 6,400 | 3,200 | 8–24 events |
| Validation | 1,600 | 800 | 8–24 events |
| Test | 1,600 | 800 | Half 8–24; half 36–64 |

The verifier checks unique full histories across splits, paired labels, exact interventions, and the long-slice suffix condition. See [baseline.json](baseline.json) for symbolic controls. On the long test slice, the last-16-event control gets 50% per row and 0% with both members correct. A reference rule interpreter with full history gets 100%; this validates the task and does not measure a learned model.

Decode `*.jsonl.gz` with `gzip.open`. Score both per-row and strict pair accuracy, separating familiar and long cohorts. The paired structure can be used to test controllers with shorter windows or limited recurrent state. Run `python memory_fork.py verify` to check the snapshot and reproduce the reference scores.
