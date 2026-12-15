// examples/infer.cpp — minimal inference demo for neuralop_mlx_cpp
//
// Usage:
//   ./fno_infer [flags] <weights.safetensors> <config.(json|yaml)> <B> <d0> [d1 d2 …]
//   ./fno_infer [flags] --input x.safetensors <weights.safetensors> <config.(json|yaml)>
//
// Flags:
//   --cpu, --matmul   the reshape + batched-matmul spectral contraction instead of the Metal
//                     kernel. It still runs on MLX's default device (the GPU on a Mac), not on
//                     the CPU: use it to compare the two contractions.
//   --seed N          seed of the random input (default 0), so runs can be compared
//   --input FILE      read the input from FILE.safetensors (key "x", float32,
//                     (B, C, d0, d1, …)) instead of a random one; B and the dims then come
//                     from the file
//   --output FILE     write the input and the output to FILE.safetensors (keys "x", "y")
//
// Examples:
//   ./fno_infer weights.safetensors model_config.json 1 50 50 50 10
//   ./fno_infer --cpu weights.safetensors config_test_train.yaml 1 50 50 50 10
//   ./fno_infer --input x.safetensors --output y.safetensors weights.safetensors config.yaml

#include <chrono>
#include <cstdlib>
#include <iostream>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#include <mlx/mlx.h>
#include "neuralop_mlx_cpp/fno_inference.h"
#include "../src/fno.h"
#include "../src/weight_loader.h"
#include "../src/spectral_contract.h"

namespace mx = mlx::core;
using namespace neuralop;

int main(int argc, char* argv[]) {
  // ── Parse flags ────────────────────────────────────────────────────────────
  bool force_cpu = false;
  uint64_t seed = 0;
  std::string input_path, output_path;
  std::vector<const char*> pos_args;
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    const bool has_value = i + 1 < argc;
    if ((a == "--seed" || a == "--input" || a == "--output") && !has_value) {
      std::cerr << "Error: " << a << " needs a value\n";
      return 1;
    }
    if (a == "--cpu" || a == "--matmul") force_cpu = true;
    else if (a == "--seed" && has_value) seed = std::strtoull(argv[++i], nullptr, 10);
    else if (a == "--input" && has_value) input_path = argv[++i];
    else if (a == "--output" && has_value) output_path = argv[++i];
    else pos_args.push_back(argv[i]);
  }

  const size_t n_required = input_path.empty() ? 4 : 2;
  if (pos_args.size() < n_required) {
    std::cerr << "Usage: " << argv[0]
              << " [--cpu] [--seed N] [--output y.safetensors]"
                 " <weights.safetensors> <config.(json|yaml)> <batch> <d0> [d1 d2 …]\n"
              << "       " << argv[0]
              << " [--cpu] --input x.safetensors [--output y.safetensors]"
                 " <weights.safetensors> <config.(json|yaml)>\n";
    return 1;
  }

  if (force_cpu) {
    neuralop::spectral_contract_force_cpu(true);
    std::cout << "[Mode] matmul contraction (--cpu), on MLX's default device\n";
  } else {
    std::cout << "[Mode] Metal kernel if built, else the matmul contraction\n";
  }

  const std::string weights_path = pos_args[0];
  const std::string config_path  = pos_args[1];

  // The input: from --input, or random (seeded) with the shape on the command line.
  std::optional<mx::array> file_input;
  int batch = 0;
  std::vector<int> spatial;
  if (!input_path.empty()) {
    try {
      auto loaded = mx::load_safetensors(input_path).first;
      auto it = loaded.find("x");
      if (it == loaded.end()) throw std::runtime_error("no key \"x\" in " + input_path);
      file_input = mx::astype(it->second, mx::float32);
    } catch (const std::exception& e) {
      std::cerr << "Failed to read the input: " << e.what() << "\n";
      return 1;
    }
    batch = file_input->shape(0);
    for (int i = 2; i < file_input->ndim(); ++i) spatial.push_back(file_input->shape(i));
    if (pos_args.size() > 2)
      std::cerr << "Warning: with --input the batch and grid come from " << input_path
                << "; the " << pos_args.size() - 2 << " size argument(s) after the config are ignored\n";
  } else {
    batch = std::atoi(pos_args[2]);
    for (size_t i = 3; i < pos_args.size(); ++i) spatial.push_back(std::atoi(pos_args[i]));
  }

  if (spatial.empty()) {
    std::cerr << "Error: provide at least one spatial dimension\n";
    return 1;
  }

  // ── Load config (JSON or YAML, detected by extension) ────────────────────
  FNOConfig cfg;
  try {
    cfg = FNOConfig::from_file(config_path);
  } catch (const std::exception& e) {
    std::cerr << "Failed to load config: " << e.what() << "\n";
    return 1;
  }

  if ((int)spatial.size() != (int)cfg.n_modes.size()) {
    std::cerr << "Error: config has " << cfg.n_modes.size()
              << " spatial dims but " << spatial.size()
              << " were specified on the command line.\n";
    return 1;
  }

  // ── Print config ─────────────────────────────────────────────────────────
  std::cout << "Config (" << config_path << "):\n";
  std::cout << "  in_channels              = " << cfg.in_channels << "\n";
  std::cout << "  out_channels             = " << cfg.out_channels << "\n";
  std::cout << "  hidden_channels          = " << cfg.hidden_channels << "\n";
  std::cout << "  n_layers                 = " << cfg.n_layers << "\n";
  std::cout << "  n_modes                  = [";
  for (size_t i = 0; i < cfg.n_modes.size(); ++i)
    std::cout << (i ? ", " : "") << cfg.n_modes[i];
  std::cout << "]\n";
  std::cout << "  lifting_channel_ratio    = " << cfg.lifting_channel_ratio << "\n";
  std::cout << "  projection_channel_ratio = " << cfg.projection_channel_ratio << "\n";
  std::cout << "  positional_embedding     = " << (cfg.positional_embedding ? "true" : "false") << "\n";
  std::cout << "  use_channel_mlp          = " << (cfg.use_channel_mlp ? "true" : "false") << "\n";
  std::cout << "  channel_mlp_expansion    = " << cfg.channel_mlp_expansion << "\n";
  std::cout << "  fno_skip                 = " << cfg.fno_skip << "\n";
  std::cout << "  channel_mlp_skip         = " << cfg.channel_mlp_skip << "\n";
  std::cout << "  fft_norm                 = " << cfg.fft_norm << "\n";
  if (!cfg.metallib_path.empty())
    std::cout << "  metallib_path            = " << cfg.metallib_path << "\n";

  // ── Build model ───────────────────────────────────────────────────────────
  FNO model(cfg.in_channels, cfg.out_channels, cfg.hidden_channels,
             cfg.n_layers, cfg.n_modes,
             cfg.positional_embedding, cfg.use_channel_mlp,
             cfg.lifting_channel_ratio, cfg.projection_channel_ratio,
             cfg.channel_mlp_expansion,
             cfg.fno_skip, cfg.channel_mlp_skip,
             cfg.fft_norm, cfg.metallib_path);

  // ── Load weights ──────────────────────────────────────────────────────────
  std::cout << "Loading weights from " << weights_path << " …\n";
  try {
    load_weights(model, weights_path);
  } catch (const std::exception& e) {
    std::cerr << "Failed to load weights: " << e.what() << "\n";
    return 1;
  }

  // ── Build random input ────────────────────────────────────────────────────
  mx::Shape input_shape = {batch, cfg.in_channels};
  for (int d : spatial) input_shape.push_back(d);

  std::cout << "Input shape: [";
  for (int i = 0; i < (int)input_shape.size(); ++i) {
    if (i) std::cout << ", ";
    std::cout << input_shape[i];
  }
  std::cout << "]\n";

  if (file_input && file_input->shape(1) != cfg.in_channels) {
    std::cerr << "Error: the input has " << file_input->shape(1)
              << " channels, the model " << cfg.in_channels << "\n";
    return 1;
  }
  mx::random::seed(seed);
  auto input = file_input ? *file_input : mx::random::normal(input_shape);
  mx::eval(input);  // realise input before timing

  // ── Warm-up + inference ────────────────────────────────────────────────────
  {
    // Warm-up run (compiles Metal kernels / JIT)
    std::cout << "Warm-up pass …\n";
    auto out_warmup = model.forward(input);
    mx::eval(out_warmup);
  }

  // Timed run
  auto t0 = std::chrono::high_resolution_clock::now();
  auto output = model.forward(input);
  mx::eval(output);
  auto t1 = std::chrono::high_resolution_clock::now();
  double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

  // ── Print results ─────────────────────────────────────────────────────────
  std::cout << "Output shape: [";
  for (int i = 0; i < output.ndim(); ++i) {
    if (i) std::cout << ", ";
    std::cout << output.shape(i);
  }
  std::cout << "]\n";
  std::cout << "Inference time: " << ms << " ms\n";

  // Basic sanity: print a few output values
  auto flat = mx::flatten(output);
  mx::eval(flat);
  std::cout << "First 4 output values: ";
  for (int i = 0; i < std::min(4, (int)flat.size()); ++i) {
    auto val = mx::take(flat, i).item<float>();
    std::cout << val << "  ";
  }
  std::cout << "\n";

  if (!output_path.empty()) {
    mx::save_safetensors(output_path, {{"x", input}, {"y", output}});
    std::cout << "Input and output written to " << output_path << "\n";
  }
  return 0;
}
