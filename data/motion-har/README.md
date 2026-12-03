# Real phone-motion activity windows

Adapted from J. Reyes-Ortiz, D. Anguita, A. Ghio, L. Oneto and X. Parra (2013), [Human Activity Recognition Using Smartphones](https://doi.org/10.24432/C54S4K), UCI Machine Learning Repository, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

The supervised task is to recognise walking, walking upstairs, walking downstairs, sitting, standing, or lying. The source was collected under a controlled protocol and the samples are not representative of all phones, phone placements, or users. The task is activity recognition, not participant identification.

| Split | Windows | Participants |
| --- | ---: | ---: |
| Train | 6,306 | 18 |
| Validation | 1,046 | 3 |
| Test | 2,947 | 9 |

Test uses UCI's original publisher partition. Validation holds out three entire participants from the publisher's train partition. Each row preserves the original partition and line number. The validator checks participant separation and exact quantised-feature overlap; the importer found none across these splits. Windows collected from the same person overlap in time. Do not treat them as independent observations.

Each source window has 128 samples at 50 Hz. The importer takes the mean of each consecutive eight-sample block of total acceleration and body angular velocity, then quantises to signed bytes. This yields a **16 × 6** time-major sequence ordered as acceleration X/Y/Z, then gyroscope X/Y/Z. Decode with `motion_har.decode(row)`, reshape to 16 × 6, and divide the channels by the respective manifest scales (64 for acceleration, 32 for angular velocity). This is a lossy adaptation; one scalar clipped in the training shard. The manifest has exact processing details, source and shard hashes, counts by activity, and clipping totals.

Provide a model only the decoded sequence. IDs, participant groups and original row positions are bookkeeping. Use `target.activity` as the supervised label. Read compressed shards with `gzip.open(path, "rt", encoding="utf-8")`.

```sh
python motion_har.py verify
python motion_har.py import
python motion_har.py baseline
```

The [baseline](baseline.json) compares per-axis means and standard deviations to centroids fitted only on training subjects. On test, it scored 75.4% versus 18.2% for the train-majority class. Per-class recall is included. These are baseline results, not a trained SUPERMIX result.
