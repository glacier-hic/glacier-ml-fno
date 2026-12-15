# Python API

The classes and functions of the `glacierfno` package with their signatures and
documentation, generated from the docstrings in
[`python/glacierfno/`](https://github.com/glacier-hic/glacier-ml-fno/tree/main/python/glacierfno).
The pages follow the path of a training run: read the data, normalize it, train and score the
model. Each page starts with short examples of its most used calls.

| page | what you do with it | modules |
|---|---|---|
| [glacierfno.data](data.md) | open evolution files lazily, build the datasets and DataLoaders, window the τ axis, cut train from validation, fingerprint events, downsample | `data.sources`, `data.evolution_array`, `data.dataset`, `data.collate`, `data.loader`, `data.split`, `data.fingerprint`, `downsample`, `repad_h5` |
| [Normalization and losses](norm.md) | fit, save and invert a normalizer; the normalization functions; the combined L² + gradient loss | `norm_utils`, `NormFn3d`, `LossFn` |
| [Evaluation](eval.md) | inference through the training data path, the metrics, rollout; the run log, checkpoints and memory helpers of the training scripts | `eval`, `model_eval`, `rollout`, `training_utils`, `memory_utils` |
| [glacierfno.remote](remote.md) | read training files from the OSDF or GCS, download or stream; upload a run | `remote` |

## Reading these pages

- **Names.** Modules are imported from the package: `from glacierfno.data import build_source`,
  `from glacierfno.norm_utils import Normalizer`. `glacierfno.data` re-exports its most used
  names; the other modules are imported by their own path.
- **What needs what.** The data path, the normalizers and `ModelEval` need numpy, h5py and
  pyglacier (for `pyglacier.evolution_layout`); `glacierfno.data` also imports torch for its
  DataLoaders, which MLX training uses too. The OSDF needs the `osdf` extra, GCS the `gcs`
  extra ([Install](../start/install.md)).
- **Arrays.** An evolution is `(4, nx, ny, neta, ntau)` with the channels
  (e, vx, vy, vz); a batch adds the event axis in front. Model inputs and outputs are
  `(B, 4, X, Y, Z, T)`.
- **Docstring style.** Most docstrings are numpy style; some older ones list parameters as
  `name : description` on one line, which these pages show as the type.
- **Not listed.** Modules for notebooks and plots (`contour_v_plot`, `skinnycontour`,
  `parse_training_log`, `envelope_basis`, `NormFn`), the GCS helpers (`gcs_utils`), the
  command-line inspector `python -m glacierfno.h5_inspect FILE`, and `fast_data`, the
  MC-Glauber and Milne finite-volume hydro that glacier-contrib's FastHydro vendors.

## The other packages

| package | where | documented on |
|---|---|---|
| `neuralop` | the vendored PyTorch fork, `external/neuraloperator-4d-2.0.0/` | [Models](../models/index.md); upstream API at the [neuraloperator site](https://neuraloperator.github.io/dev/index.html) |
| `neuralop_mlx` | the MLX port, `python/neuralop_mlx/` | [Porting status](../mlx/porting.md#the-neuralop_mlx-api) |
| `neuralop_mlx_cpp` | the C++/Metal inference library, `cpp/neuralop_mlx_cpp/` | [C++ inference](../mlx/cpp.md) |
| `pyglacier` | GLACIER's package; `pyglacier.evolution_layout` describes the files | [GLACIER's Python API](https://glacier-hic.github.io/glacier/python/api/bulk/) |
