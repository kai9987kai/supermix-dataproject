# Tone legend: audio + pixels + language

Original CC0 toy data. The input contains 32 signed mono PCM samples
at 1,600 Hz, a 5×5 palette-index image with an explicit legend location,
and a written request selecting one of two 16-sample tone windows.
Count one or two cycles to classify the selected note, then read
its label from the image. No downloaded recordings or image files.
These short windows are signal-processing fixtures, not natural audio.

The eight variants in each group cross reversed notes, reversed legend
colours, and the requested note. With any one factor missing, even
the other two cannot exceed 50% palette accuracy or correctly answer
a whole group. The text template is fixed; this tests text-conditioned
selection, not paraphrase robustness.

4,800 train / 800 validation / 800 test. Half of test uses triangle
waves and a nonzero DC shift; training uses centered square waves.
A detector using only zero crossings without recentering gets 50%
of test examples exactly right, counting abstentions as incorrect.
The exact midpoint-based solver replays every row. Use only input
values for inference, not IDs or group metadata.

Rebuild with `python multimodal_pairs.py`.
