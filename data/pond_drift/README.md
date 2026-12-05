# Pond drift forecasts

An original CC0 toy simulation, not a model of real animal behavior.
Infer a fixed cardinal heading from partial motion observations and
recorded currents. Forecast the next and final positions using future
current rows and modular grid coordinates. A hidden historical frame
is marked null; it is not a static position.

Each four-row group crosses two tracks sharing the same last position
with two otherwise identical current tables. Changing either input
changes the correct endpoint. A predictor given just the track or
just the table can get at most 50% of final positions and 0% of
complete groups. Ignore row identifiers and group labels at inference.

4,800 train / 800 validation / 800 test. Half of test uses 16–18
forecast ticks (training uses 3–5). The replay solver matches every
label. A solver that ignores future wrap scores 50% exact joint
next/final position on test. These are solver checks, not model scores.
Rebuild with `python pond_drift.py`.
