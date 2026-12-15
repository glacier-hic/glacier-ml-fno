"""
glacierfno/repad_h5.py -- give evolution files a common tau length: glacier's implementation.

This was a vendored copy of the repad logic of glacier's ``pyglacier.fno_h5_writer``; it now
forwards there, so the files' format logic lives in one place.

    python -m glacierfno.repad_h5 run*/*.h5                    # to the largest
    python -m glacierfno.repad_h5 run*/*.h5 --choose-ntau 200  # to a pinned extent
    python -m glacierfno.repad_h5 run*/*.h5 --dry-run
    python -m pyglacier.repad_h5 ...                           # the same

The training reader (EvolutionArray) reads files of different tau length without repadding;
repadding is for tools that need one length (and rebuilds stale shared-background views).
"""

from pyglacier.fno_h5_writer import refresh_row_views, repad_to, write_row_view
from pyglacier.fno_h5_writer import _tau_datasets as tau_datasets
from pyglacier.repad_h5 import main

__all__ = ["repad_to", "tau_datasets", "write_row_view", "refresh_row_views", "main"]

if __name__ == "__main__":
    import sys
    sys.exit(main())
