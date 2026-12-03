# Princeton WordNet vocabulary snapshots

Adapted from **Princeton University, WordNet 3.0**. The upstream redistribution terms and copyright notice are included in [LICENSE-WORDNET.txt](LICENSE-WORDNET.txt). The licence for this data is not CC0. The manifest pins the [upstream archive](https://wordnetcode.princeton.edu/3.0/WordNet-3.0.tar.gz), records each shard checksum and shows the distribution of correct choice positions.

The two tasks ask learners to choose a synonym in the same sense or a broader category linked directly to that sense. The importer uses published lexical relations and constructs its own four-choice questions. It does not reproduce WordNet glosses or example sentences. There are 22,170 questions: 16,800 train, 2,745 validation and 2,625 test.

The split groups are connected components formed by shared normalised lemmas, including across parts of speech. A lemma, including every distractor, appears in at most one split. Broader-category links that would cross splits are skipped, so coverage is different by task. Closely related, inflected or derived forms can still occur in different splits. Exact WordNet relations are the answer key; the questions are not a guarantee of human agreement on all meanings. WordNet is a historical lexicon and may contain dated categories or terms. Review samples for suitability before using them in a user-facing model.

Read shards with `gzip.open(path, "rt", encoding="utf-8")`. Provide only `input`; `target.choice` is the expected choice string. The theoretical four-choice random baseline is 25%, not a measured SUPERMIX result.

```sh
python lexical.py verify
python lexical.py import
```

Verification is offline. Import checks the archive SHA-256, reads only the expected data members, and reconstructs the six compressed shards and licence. Do not remove the attribution or notice when redistributing.
