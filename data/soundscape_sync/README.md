# Soundscape clock alignment

This CC0-1.0 benchmark uses entirely fictional acoustic sensor readings.
It contains no audio recordings, species labels, or field measurements.
Use the two logger-to-sensor sync anchors to find the event's frame,
then read its strongest band and energy from a small synthetic
spectrogram-like raster.

Each four-row group crosses two otherwise matched rasters with two
otherwise matched clock logs. Changing either input swaps the correct
band. The event tick is fixed within a group; given it and either input
alone, the band accuracy ceiling is 50% per row and 0% per full group.
Do not use IDs, row position, or group membership as predictors.

There are 4,800 train, 800 validation, and 800 test examples, with no
exact input duplicates or shared groups across splits. Half the test set
runs at two sensor frames per logger tick rather than one. The exact
clock-and-raster solver replays all labels; assuming a one-to-one rate
gets 50% exact band-and-energy accuracy across test. This is a shortcut
baseline, not a trained model result. Score exact band and energy,
full-group accuracy, and the held-out rate slice separately.

Rebuild with `python soundscape_sync.py`.
