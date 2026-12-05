# Habitat survey reasoning

Original synthetic CC0-1.0 benchmark. Infer bounds on occupied focal plots from
a categorical raster, a rectangular query and a simulated visit log. This is a
logic exercise about missing evidence, not a wildlife model or field protocol.

Coordinates are [x,y] with y increasing downward, and the query frame is
inclusive. Raster value 2 means focal, not occupied. Each visit is
[x,y,method,detected]. A sighting proves presence. A census that sees nothing
proves absence; a quick glance that sees nothing does not. The toy world is
static. Output exact lower and upper bounds and an occupancy verdict.

4,800 train / 800 validation / 800 test. Each four-row group crosses two maps
with two logs, changing which focal plot has decisive evidence. Half the test
logs have 12 to 16 entries, with the decisive census after the eighth entry.
Any map-only or log-only predictor is capped at 50% exact row accuracy and
0% complete-group accuracy in this balanced design. Reading only the first
eight visits gets 75% exact test accuracy even with the exact solver, because
it misses half the answerable long-log cases. Always-undetermined scores 50%.

Use only the input object, never IDs, groups or targets, as model input. Report
exact bounds, per-verdict accuracy, and all-four group accuracy separately.
Rebuild: python habitat_survey.py.
