# C++ inference

`neuralop_mlx_cpp` runs a trained FNO from C++ on Apple silicon, with MLX's C++ library as the compute back end and no Python at inference time. It is inference only, and **experimental**: the FNO matches PyTorch to about 1e-7 (`tests/test_export_cpp.py`), but there are no physics tests yet. The source is [`cpp/neuralop_mlx_cpp/`](https://github.com/glacier-hic/glacier-ml-fno/tree/main/cpp/neuralop_mlx_cpp), its own guide its [`README.md`](https://github.com/glacier-hic/glacier-ml-fno/blob/main/cpp/neuralop_mlx_cpp/README.md), and its design notes [`PLAN.md`](https://github.com/glacier-hic/glacier-ml-fno/blob/main/cpp/neuralop_mlx_cpp/PLAN.md).

It exists for the same reason as the MLX port: PyTorch's MPS back end has no working complex FFT, and LibTorch on a Mac would inherit that. MLX has a correct N-dimensional real FFT on Metal.

| what                 | how                                                                                                                                                                                      |
| -------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| models               | `FNO`, checked against PyTorch; `FNOTauEta` (`src/fno_tau_eta.cpp`), built but not yet checked                                                                                           |
| weights              | `.safetensors`, MLX or PyTorch layout, detected from the key names                                                                                                                       |
| architecture         | a JSON written by `export_weights.py`, or the training YAML as it is (unknown keys are ignored)                                                                                          |
| spectral contraction | a custom Metal kernel (default), or reshape + batched matmul (`--cpu`, or a build without the Metal toolchain); both run on MLX's default device, the Apple GPU, despite the flag's name |
| runtime              | no Python; `fno_infer` links `libmlx` from the MLX package it was built against                                                                                                          |

## Build

Prerequisites: macOS 13 or later on Apple silicon, the Xcode command-line tools (`xcode-select --install`), and an environment with MLX, the one used for training. For the custom Metal kernel you also need the Metal compiler toolchain, which is separate from the command-line tools:

```bash
xcodebuild -downloadComponent MetalToolchain     # optional: without it the matmul path is built
```

From the repository root:

```bash
cmake \
  -DMLX_DIR=$(python -c "import importlib.util, os; sp=importlib.util.find_spec('mlx'); print(os.path.join(list(sp.submodule_search_locations)[0],'share','cmake','MLX'))") \
  -DCMAKE_BUILD_TYPE=Release \
  -S cpp/neuralop_mlx_cpp -B cpp/neuralop_mlx_cpp/build
cmake --build cpp/neuralop_mlx_cpp/build --target fno_infer -j
```

If the `python -c` snippet fails, pass the path to `mlx/share/cmake/MLX` in your environment directly. On Linux the same commands build against the `mlx[cpu]` wheel (no Metal: the matmul path), which is how the library is tested outside a Mac. The JSON parser, `nlohmann/json.hpp`, is in `third_party/`; CMake downloads it only when it is missing.

| CMake option         | default | meaning                                                                                                                         |
| -------------------- | ------- | ------------------------------------------------------------------------------------------------------------------------------- |
| `NEURALOP_USE_METAL` | `ON`    | compile `kernels/spectral_contract.metal` into `neuralop_metal.metallib` next to the library; `OFF` builds the matmul path only |
| `MLX_DIR`            | none    | `MLX/share/cmake/MLX`, if it is not on `CMAKE_PREFIX_PATH`                                                                      |

## Export the weights

`tools/export_weights.py` converts a PyTorch checkpoint into the MLX safetensors layout the library reads and writes the architecture as JSON. It needs the Python `neuralop_mlx` package, so run it once on the Mac, in the training environment:

```bash
python cpp/neuralop_mlx_cpp/tools/export_weights.py \
    --pt workflow_torch/checkpoints/best_model_state_dict.pt \
    --train-config workflow_torch/config.yaml \
    --out weights.safetensors \
    --config-out model_config.json
```

`--safetensors FILE` instead of `--pt FILE` converts a PyTorch safetensors file; without `--config-out` the JSON is written next to `--out`. The script reads the model's hyper-parameters from the training YAML (a missing one takes the script's default, e.g. `hidden_channels` 64, `n_layers` 4) and builds a plain `FNO` only, with `positional_embedding` "grid" or none and `fft_norm` "forward". A `workflow_mlx` checkpoint is already in the MLX layout and needs no export. A PyTorch safetensors file can in principle be loaded by the library directly (the loader splits the complex weights itself), but that path is not tested. After the export, the `.safetensors` file runs wherever `fno_infer` and its `libmlx` are.

Checked against PyTorch

`tests/test_export_cpp.py` exports a small PyTorch FNO with the script and compares the outputs of PyTorch, MLX and, with `NEURALOP_CPP_BIN=<build>/fno_infer`, the C++ library (both contractions) on one input: they agree to about 1e-7. The first run of this check found the C++ grid embedding spaced by (hi − lo)/(n − 1) instead of neuralop's (hi − lo)/n, an error of 1e-3, and an export script that could not build its model; both are fixed.

```bash
NEURALOP_CPP_BIN=cpp/neuralop_mlx_cpp/build/fno_infer python -m pytest -q tests/test_export_cpp.py
```

## Run

```bash
./cpp/neuralop_mlx_cpp/build/fno_infer weights.safetensors model_config.json 1 64 64 32 64
./cpp/neuralop_mlx_cpp/build/fno_infer --cpu weights.safetensors model_config.json 1 64 64 32 64
./cpp/neuralop_mlx_cpp/build/fno_infer --input x.safetensors --output y.safetensors \
    weights.safetensors model_config.json
```

The arguments are the weights, the config (`.json` or the training `.yaml`), the batch size and the grid, one number per axis of `n_modes` (x, y, η, τ for a 4D model). `fno_infer` is a demo and a benchmark: it builds a random input of that shape (`--seed N`, default 0), runs a warm-up pass that compiles the Metal kernels, then times the forward pass. `--input FILE` takes the input from a safetensors file (key `x`; batch and grid then come from it, and size arguments after the config are ignored with a warning), and `--output FILE` writes the input and the output (`x`, `y`). `--cpu` switches to the matmul contraction at run time, so the two can be compared without rebuilding; it still runs on the GPU.

Measured on a Mac at `hidden_channels = 16` (a 4D FNO with 8 modes per axis on a 32 × 32 × 16 × 40 grid): both contractions take about 56 ms, Python MLX about 42 ms with the same weights. The C++ library is not faster yet at this size; a gain of the custom kernel at `hidden_channels` ≥ 64 is expected but not measured.

## Use it from C++

```cpp
#include "neuralop_mlx_cpp/fno_inference.h"
namespace no = neuralop;
namespace mx = mlx::core;

no::FNOConfig cfg = no::FNOConfig::from_json("model_config.json");
no::FNO model(cfg.in_channels, cfg.out_channels, cfg.hidden_channels,
              cfg.n_layers, cfg.n_modes,
              cfg.positional_embedding, cfg.use_channel_mlp,
              cfg.lifting_channel_ratio, cfg.projection_channel_ratio,
              cfg.channel_mlp_expansion,
              cfg.fno_skip, cfg.channel_mlp_skip, cfg.fft_norm,
              cfg.metallib_path);
no::load_weights(model, "weights.safetensors");      // MLX or PyTorch layout

mx::array x = mx::random::normal({1, 4, 64, 64, 32, 64});   // (B, C, x, y, eta, tau)
mx::array y = model.forward(x);
mx::eval(y);                                          // MLX is lazy: this runs it
```

Link against the static library: `target_link_libraries(my_app PRIVATE neuralop_mlx_cpp)`.

### FNOTauEta

`src/fno_tau_eta.h` and `src/fno_tau_eta.cpp` implement the τ/η embedding model ([FNOTauEta](https://glacier-hic.github.io/glacier-ml-fno/models/tau-eta/index.md)). It is part of the library and compiles, but has no test against the Python model yet. The checkpoint holds `tau_max` and `eta_max` but not the grid: build the τ and η vectors from the `tau_min`, `dtau`, `eta_min` and `deta` of the training data (`embedding_grid.json` next to a `workflow_torch` checkpoint), and always pass both. Unlike the Python models, the C++ forward has no fallback for an empty vector.

```cpp
std::vector<float> tau_vals(n_tau), eta_vals(n_eta);
for (int i = 0; i < n_tau; ++i) tau_vals[i] = tau_min + i * dtau;
for (int i = 0; i < n_eta; ++i) eta_vals[i] = eta_min + i * deta;

neuralop::FNOTauEta model(4, 4, /*hidden_channels=*/32, /*n_layers=*/6,
                          /*n_modes=*/{8, 8, 4, 6}, /*tau_max=*/12.4f, /*eta_max=*/4.0f);
neuralop::load_weights(model, "model.safetensors");
auto pred = model.forward(x, tau_vals, eta_vals);
mlx::core::eval(pred);
```

## Weight layouts

`load_weights` tells the two layouts apart by their key names:

| MLX layout (`export_weights.py`, the MLX `Trainer`)        | PyTorch layout (`safetensors.torch.save_file`)                |
| ---------------------------------------------------------- | ------------------------------------------------------------- |
| `fno_blocks.convs.i.weight_r`, `.weight_i` (float32 pairs) | `fno_blocks.convs.i.weight.tensor` (complex64), split on load |
| `fno_blocks.fno_skips.i.linear.weight`                     | `fno_blocks.fno_skips.i.conv.weight` (out, in, 1), squeezed   |
| `fno_blocks.channel_mlps.i.fcs.j.weight`                   | `fno_blocks.channel_mlp.i.fcs.j.weight`                       |
| `fno_blocks.mlp_skips.i.alpha`                             | `fno_blocks.channel_mlp_skips.i.weight` (soft gating)         |
| `lifting.fcs.j.weight`, `projection.fcs.j.weight`          | the same                                                      |

For `FNOTauEta` the trunk's keys carry the prefix `_fno.` (MLX) or `fno.` (PyTorch), plus `tau_biases.i.proj.weight`, `eta_biases.i.proj.weight`, `_tau_max` and `_eta_max`.

## The Metal kernel

The spectral contraction `out[b, e, s] = Σ_c x_ft[b, c, s] · W[c, e, s]` is a tiled threadgroup kernel: one thread per output element on a `(prod_s, out_ch, batch)` grid, threadgroups of `(1, TILE_C, 1)` with `TILE_C` 8 or 16. The threads of a group share one `(s, batch)` position, load `TILE_C` values of `x_ft` into threadgroup memory together, and each accumulates over its own weight column `e`, so every `x_ft` value is read from device memory once per tile instead of once per output channel.
