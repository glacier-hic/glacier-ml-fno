"""glacierfno -- the package of glacier-ml-fno (formerly FNO4d's loc_libs).

Install with ``pip install -e python`` from the repository root (extras: ``[osdf]``,
``[gcs]``); then ``import glacierfno.data`` and so on, from anywhere.

Modules
-------
data              -- the unified pipeline: build_source, FluidDataset, collate, loaders,
                     train/val split, event fingerprints; data.evolution_array reads
                     glacier / FNO4d evolution HDF5 files lazily (EvolutionArray)
remote            -- training data and outputs on the OSDF (osdf://, default) or Google
                     Cloud Storage (gs://): download into a cache or stream
gcs_utils         -- Google Cloud Storage upload/download helpers used by remote
downsample        -- spatial coarsen (pad/crop) + tau skipping, as a file
                     (python -m glacierfno.downsample) or lazily (DownsampledArrayView)
repad_h5          -- give files a common tau length (python -m glacierfno.repad_h5)
h5_inspect        -- look inside a file (python -m glacierfno.h5_inspect)
fast_data         -- MC-Glauber IC + Milne FV hydro -> FNO4d HDF5, with an X-SCAPE
                     CausalLiquefier jet-source port (docs/README_FastData.md); vendored
                     verbatim by glacier-contrib's FastHydro
NormFn, NormFn3d, norm_utils, envelope_basis -- normalisation (docs/README_NormFn3d.md)
LossFn            -- losses (docs/README_LossFn.md)
training_utils, rollout, eval, model_eval, memory_utils, parse_training_log
                  -- training, evaluation and logging helpers
contour_v_plot, skinnycontour -- plotting helpers
"""

from importlib.metadata import PackageNotFoundError as _PackageNotFoundError
from importlib.metadata import version as _version

try:
    __version__ = _version("glacierfno")        # python/pyproject.toml, as installed
except _PackageNotFoundError:                   # a checkout on sys.path, not installed
    __version__ = "unknown"

