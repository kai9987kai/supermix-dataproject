# Spoken digits (FSDD)

Adapted from the [Free Spoken Digit Dataset, Jakobovski and contributors](https://github.com/Jakobovski/free-spoken-digit-dataset/tree/26eb9aaf76e81b692f806f9140c2d2777410d7a1), under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). The feature snapshots are distributed under the same licence. The source commit, archive SHA-256 and original WAV SHA-256s are preserved. This repo does not redistribute raw recordings, accent metadata, or other contributor profile details.

| Split | Recordings | Speakers |
| --- | ---: | ---: |
| Train | 2,000 | 4 |
| Validation | 500 | 1 |
| Test | 500 | 1 |

These are custom **speaker-disjoint** splits, not the upstream take-number split. Each included speaker contributes 50 clips for every digit. The validator checks the separation and refuses exact WAV reuse across splits. The evaluation is on one speaker per holdout, so it is not an estimate for general speech recognition. The features are for recognising what digit was spoken, not who spoke it.

Waveforms are peak-normalised per clip. At 20 evenly spaced positions the extractor applies a Hann window, computes an FFT, pools power into 16 linear frequency bands, and quantises log-power to integers 0–63. This is a compact fixed-size feature representation, not a waveform that can be auditioned.

Read the shards with `gzip.open(path, "rt", encoding="utf-8")`. Give the model only `input.log_bands` and representation metadata. **Never feed the file name or row ID**: both reveal the label. `target.digit` is the supervised target.

```sh
python speech.py verify
python speech.py import
python speech_baseline.py
```

The [baseline](baseline.json) fits digit centroids only on training features. It scores 48.0% on validation and 76.2% on test. The difference shows why a result from one held-out speaker should not be generalised. This is not a SUPERMIX score.
