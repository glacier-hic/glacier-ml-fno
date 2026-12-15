# About glacier-ml-fno

glacier-ml-fno trains Fourier neural operators (FNOs) as surrogates of the 3+1D viscous hydrodynamic evolution of heavy-ion collisions. The training data are the MUSIC evolutions that [GLACIER](https://glacier-hic.github.io/glacier/) productions write to HDF5: per event, the energy density and the flow velocity on a grid in (x, y, ηs, τ), from the initial condition to freeze-out. The package reads these files lazily, locally or from the Open Science Data Federation (OSDF), normalizes them, and trains and evaluates the models in PyTorch; an MLX port for Apple Silicon follows the PyTorch stack. Trained models run inside X-SCAPE through [glacier-contrib](https://github.com/glacier-hic/glacier-contrib) (`PyFNOHydro`, `FnoHydro`).

The repository was called FNO4d; its last state is the git tag `fno4d-final`. Its Python package is `glacierfno`, and the PyTorch FNO is a minimal fork of [neuraloperator](https://github.com/neuraloperator/neuraloperator), vendored in `external/`.

| Stack       | Package                                                  | Backend               | Status                                                                    |
| ----------- | -------------------------------------------------------- | --------------------- | ------------------------------------------------------------------------- |
| PyTorch     | `neuralop` (fork in `external/neuraloperator-4d-2.0.0/`) | CUDA, CPU             | production                                                                |
| MLX         | `neuralop_mlx` (`python/neuralop_mlx/`)                  | Metal (Apple Silicon) | experimental: inference checked against PyTorch, training to be validated |
| C++ / Metal | `neuralop_mlx_cpp`                                       | Metal                 | experimental, no physics tests yet                                        |

This section explains why a neural-operator surrogate of 3+1D hydro is worth building, how this repository fits between GLACIER and X-SCAPE, and whom to credit. To get going right away, see [Get started](https://glacier-hic.github.io/glacier-ml-fno/start/index.md).

- **Why a neural-operator surrogate**

  ______________________________________________________________________

  What 3+1D hydro costs per event, what a fast surrogate of it would let you do, and why the plain 4D FNO was extended for this problem.

  [Why a surrogate](https://glacier-hic.github.io/glacier-ml-fno/about/why/index.md)

- **How it fits with GLACIER**

  ______________________________________________________________________

  The three repositories, the data flow from a production to a model running in X-SCAPE, and `pyglacier.evolution_layout`, the file format both sides agree on.

  [How it fits](https://glacier-hic.github.io/glacier-ml-fno/about/glacier/index.md)

- **Credits and citing**

  ______________________________________________________________________

  The neuraloperator library this is built on, the papers to cite, and the licenses.

  [Credits and citing](https://glacier-hic.github.io/glacier-ml-fno/about/credits/index.md)
