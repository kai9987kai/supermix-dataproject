# WordNet with spelling-matched choices

This companion dataset adapts the lexical relations in [Princeton WordNet 3.0](https://wordnet.princeton.edu/). Upstream copyright and terms are included in [LICENSE-WORDNET.txt](LICENSE-WORDNET.txt). No gloss text is copied. The original [lexical collection](../lexical) is unchanged.

| Split | Synonym | Broader category |
| --- | ---: | ---: |
| Train | 4,400 | 4,400 |
| Validation | 1,100 | 581 |
| Test | 1,100 | 560 |

All four choices in each question have the same length, the same starting-/ending-character match flags, and the same unigram and bigram Jaccard overlap with the question lemma. No choice shares a character trigram with the lemma. Incorrect choices exclude known words for the specified relation and part of speech, including broader ancestors for category questions.

The original lemma-to-split assignment is preserved for every word, including wrong answers. Some WordNet relations are reused within their original split, so this is a controlled companion set, not a wholly independent corpus. The eligibility filters also change the mix of words and senses. This is not a paired causal estimate and does not eliminate every possible spelling or frequency heuristic.

| Held-out test task | Character-sequence matcher, original | Character-sequence matcher, matched |
| --- | ---: | ---: |
| Synonym | 79.9% | 25.8% |
| Broader category | 49.8% | 26.8% |

The [baseline report](baseline.json) measures two spelling-only methods with uniform tie credit. The exact n-gram method is at 25% on the matched set **by construction**; the character-sequence matcher is a separate check. Neither is a SUPERMIX result.

Load the compressed JSONL with `gzip.open(path, "rt", encoding="utf-8")`. Feed only `input`, not source IDs or targets. Score the original and matched test sets separately.

```sh
python lexical_hard.py verify
python lexical_hard.py benchmark
python lexical_hard.py build
```
