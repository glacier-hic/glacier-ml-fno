# loc_libs — local helper library for FNO4d data I/O, visualisation, and training.
# Install with `pip install -e ./loc_libs` to make all modules importable without
# sys.path manipulation.
#
# Modules
# -------
# read_3d_hdf5      – read glacier / FNO4d evolution HDF5 files lazily (MultiH5Array)
# data              – the unified pipeline: build_source, FluidDataset, collate, loaders
# downsample        – spatial coarsen (pad/crop) + tau skipping: write a coarse h5
#                     (write_downsampled_h5 / CLI) or downsample lazily in the
#                     DataLoader (DownsampledArrayView, parse_downsample_cfg)
# fast_data         – MC-Glauber IC + Milne FV hydro -> FNO4d HDF5, with an X-SCAPE
#                     CausalLiquefier jet-source port (see docs/README_FastData.md)
# memory_utils      – process memory helpers (MemoryPrinter, calculate_model_memory)
# training_utils    – training helpers (enable_log_tee, patch_trainer_checkpoint)
# parse_training_log – parse and plot neuralop training logs
# NormFn / NormFn3d  – 3-D+1 normalisation functions (see loc_libs/README_NormFn3d.md)
# remote            – training data and outputs on the OSDF (osdf://, default) or
#                     Google Cloud Storage (gs://): download into a cache or stream
# gcs_utils         – Google Cloud Storage upload/download helpers used by remote
#                     Optional: requires  pip install -e './loc_libs[gcs]'
#                               or:       pip install -r requirements-gcs.txt
