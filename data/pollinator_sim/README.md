# Pollinator flight simulation

Original synthetic data (CC0-1.0). A fictional flying pollinator follows a short,
stated rule, not a species model. No field observations or biological sequences
are used. This dataset cannot predict pollinator behavior in real gardens.

Each example combines a 9 × 9 categorical garden raster, an ordered weather
sequence, coordinates, and a written simulation rule. Output the first takeoff
tick, landing coordinates and whether a flower is found. The raster codes are
0 (empty), 1 (vegetation), 2 (flower). Warmth and gust are toy ordinal readings,
not physical units. Coordinates are [x,y] with the origin at the top left.

There are 4,800 train, 800 validation and 800 test examples. Each group has
two maps × two timelines: flipping either alone flips whether the pollinator
finds a flower. Use only the input object when predicting, with no access to
other rows in the group. Identical inputs and groups do not cross splits.
Half the test examples take off after tick 7; training and validation are
at most eight ticks long.

Report exact structured output, flower verdict accuracy and full-group
flower verdict accuracy. With either single modality removed, any deterministic
flower decision rule has a 50% row ceiling and zero fully correct groups.
An exact simulator restricted to the first eight readings, abstaining if
no takeoff appears, gets 50% exact test rows (abstentions count as errors).
These are diagnostic controls, not trained-model performance.

Rebuild and validate: `python pollinator_sim.py`.
