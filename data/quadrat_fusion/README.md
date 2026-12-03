# Quadrat fusion

Each synthetic quadrat is an overhead categorical raster. The field note identifies the west (left) or east (right) half and a minimum. Count focal-plant pixels in that half and report whether the count meets the minimum. Pixels are 0 (bare ground), 1 or 3 (other cover), and 2 (focal plant). Convert each string row to a categorical pixel array; this is not a collection of photographs or real field observations.

A group crosses both field notes with a raster and a second raster with its two halves exchanged. Both rasters and both notes occur with opposite labels, and the threshold is held fixed. The maximum binary accuracy for the raster alone, the field note alone, or the raster and threshold without the zone is 50%, measured on every split. Exact groups and raster inputs do not repeat across splits. Half of the test set uses 12 by 12 rasters rather than the 8 by 8 seen in training. Use only input_json during inference. Report count error, binary accuracy, and the fraction of groups where all four binary decisions are correct.

The 6,400 rows come from 1,600 synthetic scenarios and are licensed CC0-1.0.
