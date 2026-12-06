# Finance: visual market routes

Synthetic CC0 examples, with no real vendors or transaction data.
Given a tile map, a fictional price table and a written budget rule,
find the cheapest stall including round-trip travel. Apply purchase
quantity, stall fees and conditional coupons. Report the winning stall,
route length, goods cost, total in integer cents and budget fit.

Each four-row group swaps which stall occupies each route and reverses
the price advantage. Dropping either the map or price table caps
exact-answer accuracy at 50% on these matched examples. Half the test
set uses larger maps and longer detours than training. The
obstacle-blind Manhattan-distance solver gets 50.0% exact on test
but picks the correct stall 76.4% of the time. Measure both.

4,800 train / 800 validation / 800 test. The map is an inline integer
raster, not a photo. The examples are toy reasoning tasks, not shopping
or transport recommendations. Use only input values at inference.

Rebuild with `python market_routes.py`.
