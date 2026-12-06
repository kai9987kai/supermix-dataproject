# SUPERMIX Dataproject

A small, inspectable multimodal dataset bank for SUPERMIX smoke tests, adapters, and pipeline experiments. The included fixtures test whether a loader works. They are too small and too regular to train a capable model or support performance claims.

| Mode | Example task | Storage |
| --- | --- | --- |
| Text | Follow a short arithmetic instruction | JSONL |
| Code | Generate a small Python function with an example | JSONL, never executed by the loader |
| Image | Caption a coloured shape | PNG + JSONL |
| Audio | Count distinct tone pulses | WAV + JSONL |
| Table | Aggregate a tiny table | JSONL |
| Motion | Predict the next coordinate in a trajectory | JSONL |
| Mesh | Answer a geometry question | OBJ + JSONL |

| Fusion | Combine image plus audio, image or audio plus a table, and mesh plus motion | JSONL + linked assets |

| Contrast | Predict how an answer changes when exactly one input changes | Paired JSONL + linked assets |

## Finance benchmarks (v29–v31)

**25,600 CC0 examples** of fictional financial reasoning. No personal records or real financial products are used.

- [Cash-flow timing](data/cashflow_timing): find daily cash shortfalls when a receipt arrives early or late, even when the closing balance stays the same.
- [Installment quotes](data/installment_quotes): compare all-in costs under separate upfront and monthly caps, including fees and cases where neither offer qualifies.

- [Invoice allocation at a cutoff](data/invoice_allocations), new in v30: reconcile split receipts and credits without counting future payments.

- [Visual market routes](data/market_routes), new in v31: combine a tile map, price table and coupon rules to find the least expensive stall including travel.

Each has 4,800 train, 800 validation and 800 test rows plus matched controls. Total: **268,202 rows across 38 configurations**.

## What changed in v28

Two new compact multimodal benchmarks add **12,800 CC0 synthetic examples**: [tone legend](data/tone_legend) combines raw PCM, raster pixels and a written query; [mesh passage](data/mesh_passage) combines indexed triangle geometry with 3D motion and a collision rule. Each has 4,800 train, 800 validation and 800 test rows. Total: **242,602 rows across 34 configurations**.

## What changed in v27

[Pond drift forecasts](data/pond_drift) adds **6,400 CC0 synthetic examples** combining partial motion tracks, current tables, and a written simulation rule. Predict the next and final positions under both familiar and longer horizons. Total: **229,802 rows across 32 configurations**.

## What changed in v26

[Soundscape clock alignment](data/soundscape_sync) adds **6,400 CC0 synthetic examples** combining a spectrogram-like raster, a clock-sync table, and a written query. Half of test uses an unseen sensor clock rate. Total: **223,402 rows across 31 configurations**.

## What changed in v25

[Matched rain-garden interventions](data/rain_garden) adds **6,400 CC0 synthetic examples** for comparing a treatment against an untreated replay under the same weather. Evaluate exact outcomes and whether treatment helped, including longer held-out weather sequences. Total: **217,002 rows across 30 configurations**.

## What changed in v24

[Habitat survey reasoning](data/habitat_survey) adds **6,400 CC0 synthetic examples**. Combine a habitat raster, written query and incomplete survey log to distinguish confirmed presence, confirmed absence, and insufficient evidence. Half the test logs are longer than any training log. Total: **210,602 rows across 29 configurations**.

## What changed in v23

[Pollinator flight simulation](data/pollinator_sim) adds **6,400 CC0 synthetic examples** of a toy ecology simulation in which weather sequences determine flight timing and landing, while the raster determines whether a flower is found. Half of the test set uses longer weather sequences than training. Total: **204,202 rows across 28 configurations** when exported. This is a controlled reasoning benchmark, not a biological predictor.

## What changed in v22

[Exact unit conversion chains](data/unit_chains) adds **8,000 synthetic examples** for composing and reversing conversion ratios. Half of test uses three to five hops, more than any training example. Total: **197,802 rows across 27 public configurations**.

## What changed in v21

[Ledger restoration timing](data/ledger_restore) adds **9,600 synthetic examples** where crossing the cutoff flips the correct verdict. Ignoring restores reaches 50% per row but solves none of the complete pairs. The dataset now has **189,802 rows across 26 public configurations**, with prior configurations unchanged.

## What changed in v20

[Ledger reconciliation](data/ledger_reconciliation) adds **8,000 synthetic table-and-text examples** for reconstructing game-point balances after voids and restorations. Half the test set has longer ledgers and revision histories. The release contains **180,202 rows across 25 public configurations**.

## What changed in v19

[Quadrat fusion](data/quadrat_fusion) adds **6,400 synthetic visual ecology rows**, bringing the total to **172,202 rows across 24 public configurations**. Every group crosses two categorical plant maps with two field notes and controls for image-only or note-only predictions.

## What changed in v18

Two synthetic biology and ecology configurations add **9,600 rows**. [Plant trials](data/plant_trial) teach how to compare growth between treatments when starting heights vary. [Wildlife surveys](data/wildlife_survey) teach how to update occupancy estimates when visits were missed or nothing was detected. Both provide paired examples, held-out longer inputs and documented shortcut controls. Total: **165,802 rows across 23 public configurations**.

## What changed in v17

[Plan verification](data/plan_verification) adds **4,800 paired audit examples** over existing workflow scenarios. The new task checks proposed actions against station availability, execution order, and budget, and labels the first failure. The dataset now contains **156,202 rows across 21 public configurations**.

## What changed in v16

[Workflow imitation and recovery](data/workflow-notes) add **7,200 rows**: 2,400 verified action traces and 4,800 paired decisions after a simulated station outage. Both recovery examples start from the same partially completed workflow, but one outage invalidates the old plan and the other does not. Total: **151,402 rows across 20 public configurations**.

## What changed in v15

[Paired training modes](data/training-modes) add **16,200 examples** in three new Hugging Face configurations: preference ranking, grounded answering with evidence or abstention, and register-program execution. Each has split-disjoint pairs, an extended test cohort, and a documented format for preference or supervised training. The corpus now has **144,202 records across 18 public configurations**, excluding staging.

## What changed in v14

[Memory fork](data/memory-fork) adds **9,600** counterfactual histories that test whether a controller remembers an early cue or switch. The corpus now has **128,002 split records**, excluding unreviewed staging. Each long-test pair has the same last 16 observations and opposite labels. See the [public Hugging Face dataset](https://huggingface.co/datasets/Kai9987kai/supermix-dataproject).

## What changed in v13

[Key-and-door planning](data/keydoor) adds **4,800** paired route tasks. The only difference within a pair is whether the agent starts with the key. The corpus now has **118,402 split records** excluding unreviewed web staging. The dataset-only Hugging Face export uses Parquet with per-configuration licences and does not copy this private checkout.

## What changed in v12

[Spelling-controlled WordNet](data/lexical-hard) adds **12,141** synonym and broader-category questions without shared character trigrams or unequal short n-gram overlap. The side-by-side spelling baselines show what the control removes. The repository now has **113,602 examples** across split collections, excluding web staging.

## What changed in v11

[Grid-world planning](data/grid-planning) adds **10,800** route and reachability queries over 1,800 layouts, with verified shortest paths and a test-only obstacle family. The repository now has **101,461 examples** across the split collections, excluding web staging. The earlier datasets remain unchanged.

## What changed in v10

[Real phone-motion data](data/motion-har) adds **10,299 accelerometer and gyroscope windows** covering six activities, with 30 participants split disjointly. The repo now contains **90,661 examples** across its split collections, excluding web staging. A train-only baseline and checked source attribution are included.

## What changed in v9

[Paired real digits](data/paired-digits) add **6,000** audio-and-handwriting agreement tasks, derived from the existing FSDD and UCI snapshots. Every audio and image input is balanced across match and mismatch labels. The repo now contains **80,362 examples**, including these derived pairs and excluding web staging. The original splits are unchanged.

## What changed in v8

[Spoken-digit audio features](data/speech) add **3,000 real recordings represented as compact feature grids**, with separate speakers in train, validation and test. The repo now has **74,362 examples** across its split collections, excluding web staging. Source attribution, checksums and a train-only recognition baseline are included.

## What changed in v7

[WordNet vocabulary snapshots](data/lexical) add **22,170** real-relation questions: 12,000 synonym and 10,170 broader-category choices. The dataset bank now has **71,362** records across its split collections, excluding web staging. The lexical splits keep normalised lemmas disjoint, including distractors. Verify the snapshots with `python lexical.py verify`.

## What changed in v6

[Real time-series snapshots](data/timeseries) add **36,138 one-hour-ahead forecasting windows**: 19,684 for appliance energy and 16,454 for hourly bike rentals. The repo contains **49,192 examples across its split datasets**; the 20 Wikidata staging records are not included. The forecast windows have sealed chronological boundaries and a last-observation baseline for each split. Run `python timeseries.py verify` to check the six gzip-compressed JSONL shards offline.

## What changed in v5

[Real-data snapshots](data/real) add openly licensed handwritten-digit and physicochemical table records. They have separate train, validation and test shards, source attribution, and pinned checksums. Use `python realdata.py verify` to check the committed snapshots. The synthetic fixtures and Wikidata staging remain unchanged.

## What changed in v4

Adds 512 minimal-change pairs in [data/contrast](data/contrast), for 1,024 new examples. Each pair changes exactly one detail: the shape in a PNG, the number of tones in a WAV, the points-per-tone rule, or a single lookup-table cell. Both members remain in the same group and split. The validator checks that only the declared input changed and that the target changed too.

The combined synthetic collection now has **2,114 examples** (1,294 train / 410 validation / 410 test). The earlier single-mode and fusion sets are unchanged. The contrast collection has its own 640 train, 192 validation and 192 test rows. The 20 web examples are still staged separately.

For a useful score, count a pair as correct only if both answers are correct. Compare full inputs with text-only or one-media baselines. Write predictions as JSONL with `id` and a structured `prediction`, then run `python score_contrast.py predictions.jsonl --split test` (or use `--split validation`). The scorer reports row and pair accuracy and scores missing predictions as incorrect. Feed only the input and decoded media to the model; pair IDs, order, asset names and intervention metadata are for bookkeeping, not model features. These are controlled synthetic tests, not a real-world benchmark.

## What changed in v3

Adds **600 cross-modal examples** from 120 original scenes (360 train, 120 validation, 120 test). With the 490 single-mode examples, the usable total is **1,090** (654 train / 218 validation / 218 test). The 20 web-staged rows are unchanged and excluded. For example, a row may ask the model to compare an image and a tone sequence to a manifest, or combine an OBJ mesh's dimensions with a sampled trajectory.

Start with `data/fusion/train.jsonl`. Each row's `assets` list identifies the image, audio or mesh by its `role`, path and SHA-256 digest. Structured inputs such as the manifest, table or trajectory are in `input`. Load assets relative to the repository root, and use `target` only as supervision. Keep scene groups intact. Single-mode loaders can ignore `data/fusion`; their files are unchanged.

Agreement labels are balanced in each split. The split checks prevent exact group, input and asset reuse; they do not prove the synthetic scenes represent real-world generalisation.

## What changed in v2

Tasks now include unit conversion, structured outputs, Python filtering and mapping, colour and shape recognition, audio pulse parity and thresholds, table lookups, accelerating trajectories, and estimating bounds, area and volume from a mesh. The generated assets are 70 PNGs, 70 WAVs, and 70 OBJs. Shapes, tones, and box geometry are deliberately simple; the fixtures are not a benchmark for natural images, speech, or human motion.

## Run it

Requires Python 3.10+; no dependencies. On Windows use `py -3` in place of `python` if needed.

```sh
python dataproject.py generate
python dataproject.py scrape
python dataproject.py validate
python -m unittest discover -s tests
```

`generate` rebuilds the original fixtures; do not manually edit generated files. Each of the seven single-mode collections has 42 train, 14 validation and 14 test records, for 490 examples total (294 train / 98 validation / 98 test). The original 70 IDs and split assignments are retained; some fixtures were regenerated to remove duplicate inputs across splits. A scenario stays in one split across every modality. Validation also rejects identical inputs and byte-identical assets in different splits; it does not measure semantic similarity. Paths in records are relative to the repo root.

## Web import

`scrape` makes bounded requests to Wikidata's public EntityData endpoint and extracts only English labels and descriptions. The default batch covers astronomy and geography; pass one to twenty IDs to change the selection (e.g. `python dataproject.py scrape Q405 Q111`). The importer identifies itself, reads robots.txt, spaces requests, limits response size, and rejects redirects and arbitrary URLs. It does not crawl links or collect accounts, web pages with personal data, or copied images/audio. Use non-person items only.

The scraper replaces `data/web-staging/wikidata.jsonl` in one write. Every row records the source URL, item revision, retrieval time, raw response digest, and [Wikidata's CC0 licensing policy](https://www.wikidata.org/wiki/Wikidata:Licensing). Staging is intentionally excluded from training. Review labels, rights, quality, and duplicates before promoting rows into a split. Do not assume new sources carry the same reuse terms.

## Record contract

Each JSONL row has `schema`, `id`, `group`, `split`, `mode`, `task`, `input`, `target`, and `source`. File-based modalities also have an `asset` object containing `path`, `bytes`, and `sha256`. Stage data separately and keep test records out of training exports. Keep large media out of Git; add a checksum-backed asset manifest and use dedicated dataset storage when the collection grows.

Original generated fixtures are marked CC0-1.0. Imported rows retain their recorded source terms. Do not include private or unlicensed material.
