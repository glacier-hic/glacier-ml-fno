# C++ inference

`neuralop_mlx_cpp` runs a trained FNO from C++ on Apple silicon, with MLX's C++ library as the compute back end and no Python at inference time. It is inference only, and **experimental: there are no physics tests yet**. The source is [`cpp/neuralop_mlx_cpp/`](https://github.com/glacier-hic/glacier-ml-fno/tree/main/cpp/neuralop_mlx_cpp), its own guide its [`README.md`](https://github.com/glacier-hic/glacier-ml-fno/blob/main/cpp/neuralop_mlx_cpp/README.md), and its design notes [`PLAN.md`](https://github.com/glacier-hic/glacier-ml-fno/blob/main/cpp/neuralop_mlx_cpp/PLAN.md).

It exists for the same reason as the MLX port: PyTorch's MPS back end has no working complex FFT, and LibTorch on a Mac would inherit that. MLX has a correct N-dimensional real FFT on Metal.

| what                 | how                                                                                                                                       |
| -------------------- | ----------------------------------------------------------------------------------------------------------------------------------------- |
| models               | `FNO` (in the library); `FNOTauEta` (`src/fno_tau_eta.cpp`, which you add to your own build)                                              |
| weights              | `.safetensors`, MLX or PyTorch layout, detected from the key names                                                                        |
| architecture         | a JSON written by `export_weights.py`, or the training YAML as it is (unknown keys are ignored)                                           |
| spectral contraction | a custom Metal kernel (default), or reshape + batched matmul (`--cpu`, or a build without the Metal toolchain); both run on the Apple GPU |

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

If the `python -c` snippet fails, pass the path to `mlx/share/cmake/MLX` in your environment directly. The JSON parser, `nlohmann/json.hpp`, is in `third_party/`; CMake downloads it only when it is missing.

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

`--safetensors FILE` instead of `--pt FILE` converts a PyTorch safetensors file; without `--config-out` the JSON is written next to `--out`. The script reads the model's hyper-parameters from the training YAML (a missing one takes the script's default, e.g. `hidden_channels` 64, `n_layers` 4) and builds a plain `FNO` only. A PyTorch safetensors file can also be loaded by the library directly: the loader splits its complex weights into real and imaginary parts itself. After the export, the `.safetensors` file runs anywhere `fno_infer` runs, without Python.

What the tests cover

`tests/test_weight_transfer.py` runs the script's two loaders (`--pt` and `--safetensors`) and compares the MLX model's output with the PyTorch model's. The C++ library itself has no test in the repository: compare `fno_infer`'s output with the Python model once on a new build.

## Run

```bash
./cpp/neuralop_mlx_cpp/build/fno_infer weights.safetensors model_config.json 1 64 64 32 64
./cpp/neuralop_mlx_cpp/build/fno_infer --cpu weights.safetensors model_config.json 1 64 64 32 64
```

The arguments are the weights, the config (`.json` or the training `.yaml`), the batch size and the grid, one number per axis of `n_modes` (x, y, η, τ for a 4D model). `fno_infer` is a demo and a benchmark: it builds a random input of that shape, runs a warm-up pass that compiles the Metal kernels, then times the forward pass. `--cpu` switches to the matmul path at run time, so the two can be compared without rebuilding.

The custom kernel gains most at `hidden_channels` ≥ 64. At `hidden_channels = 16` both paths are limited by memory bandwidth and perform alike.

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

`src/fno_tau_eta.h` and `src/fno_tau_eta.cpp` implement the τ/η embedding model ([FNOTauEta](https://glacier-hic.github.io/glacier-ml-fno/models/tau-eta/index.md)); `fno_tau_eta.cpp` is not in the library's default sources, so add it to your `CMakeLists.txt` next to `fno.cpp`. The checkpoint holds `tau_max` and `eta_max` but not the grid: build the τ and η vectors from the `tau_min`, `dtau`, `eta_min` and `deta` of the training data, and always pass both. Unlike the Python models, the C++ forward has no fallback for an empty vector.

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
