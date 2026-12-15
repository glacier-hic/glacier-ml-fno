"""Unified dataset & DataLoader stack (``docs/notes/DATA_PIPELINE_PLAN.md``).

One source interface + one Dataset + one collate + one loader builder:

    ArraySource  ->  FluidDataset  ->  make_collate  ->  build_dataloaders

Primary API
-----------
    from glacierfno.data import build_source, DownsampledArrayView
    from glacierfno.data import FluidDataset, make_collate, build_dataloaders
    from glacierfno.data import BlockBatchSampler, worker_init_fn, ArraySource
    from glacierfno.data.evolution_array import EvolutionArray   # what build_source returns

The legacy per-event dataset classes (``fluid_datasets.py``), the ROOT reader and
the Zarr reader were removed, and the legacy HDF5 reader (``MultiH5Array``) was
retired; they are in the ``fno4d-final`` tag.
"""

from .sources import ArraySource, DownsampledArrayView, build_source
from .dataset import FluidDataset, WindowIndexDataset
from .collate import (make_collate, resolve_windowing, validate_windowing,
                      MODES, AR_MODES, TAU_SAFE_MODEL_TYPES,
                      ALWAYS_CAUSAL_MODEL_TYPES)
from .loader import build_dataloaders, BlockBatchSampler, worker_init_fn
from .split import train_split

__all__ = [
    'ArraySource', 'DownsampledArrayView', 'build_source',
    'FluidDataset', 'WindowIndexDataset', 'make_collate',
    'resolve_windowing', 'validate_windowing',
    'MODES', 'AR_MODES', 'TAU_SAFE_MODEL_TYPES',
    'ALWAYS_CAUSAL_MODEL_TYPES',
    'build_dataloaders', 'BlockBatchSampler', 'worker_init_fn', 'train_split',
]
