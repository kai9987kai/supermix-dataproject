# Matched rain-garden interventions

Original synthetic CC0-1.0 data. This is an integer toy simulator, not a
forecast or a garden-management guide. Compare two replays under the same
weather: one untreated and one with a single storage adjustment. The selected
map tile says whether that adjustment adds or removes 2 units. Score exact
control and treated water, signed error change relative to the stated goal,
and whether the intervention helped. The simulator itself also handles ties,
but the dataset focuses on matched improve/worsen reversals.

Each group crosses two maps that differ only at the queried plot and two
weather sequences that differ only in their final reading. Either change
alone flips the verdict. Map-only and weather-only predictors at best get
50% of the verdicts and 0% of complete four-row groups. Use inputs only,
not IDs, row order, targets, or group membership.

4,800 train / 800 validation / 800 test examples. Half of test has 13 to 18
ticks and an intervention after the ninth observation. Training stops at
nine ticks. An exact solver capped at nine observations scores 50% exact
structured output on test. These controls are not trained model scores.

Rebuild: python rain_garden.py.
