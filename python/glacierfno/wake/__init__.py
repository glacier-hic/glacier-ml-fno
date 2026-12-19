"""glacierfno.wake -- the causal source -> wake FNO (workflow_wake/).

Predicts the jet-induced wake, (arr - arr_bg) of a FastHydro pair file, from the
jet's source term source/S (optionally with the background evolution arr_bg as
input), on a droplet-centered window, trained with a random causal cutoff per
sample (docs/README_wake.md).

Modules
-------
window -- where each event's window sits (droplet_window_origins) and the crop
data   -- per-channel RMS scales, the float16 in-RAM path, causal batches
model  -- the FNO of a wake config, and loading a run's checkpoint
"""
