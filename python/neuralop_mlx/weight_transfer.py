"""Load weights from a trained PyTorch FNO into an MLX FNO.

Typical usage
-------------
From a live PyTorch model object::

    from neuralop_mlx.weight_transfer import load_from_torch
    mlx_model = load_from_torch(pt_model, mlx_model)

From a saved checkpoint (.pt / .pth)::

    mlx_model = load_from_torch("best_model.pt", mlx_model)

The function returns the same mlx_model with weights updated in place and
calls mx.eval() so the arrays are immediately materialised.

Architecture constraints
------------------------
Both models must have been constructed with the same hyperparameters:
  n_modes, in_channels, out_channels, hidden_channels, n_layers,
  lifting_channel_ratio, projection_channel_ratio, use_channel_mlp.

Weight layout differences handled automatically
-----------------------------------------------
| PyTorch                                  | MLX                                  |
|------------------------------------------|--------------------------------------|
| convs[i].weight.tensor  (complex64)      | convs[i].weight_r + weight_i (float) |
| convs[i].bias  shape (C,1,..,1)          | convs[i].bias  shape (1,C,1,..,1)    |
| fno_skips[i].conv.weight  (out,in,1)     | fno_skips[i].linear.weight (out,in)  |
| channel_mlp[i].fcs[j].weight (out,in,1) | channel_mlps[i].fcs[j].weight (out,in)|
| channel_mlp_skips[i].weight (1,C,1,..)  | mlp_skips[i].alpha  (C,)             |
| lifting/projection fcs[j].weight (o,i,1)| same but (o,i) — Conv1d→Linear       |
"""

from __future__ import annotations

import numpy as np
import mlx.core as mx


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------

def load_from_torch(source, mlx_model, map_location="cpu"):
    """Transfer weights from a PyTorch FNO to an MLX FNO.

    Parameters
    ----------
    source : str | Path | dict | torch.nn.Module
        A path to a checkpoint (``torch.save(model.state_dict(), path)`` or a dict with
        ``model_state_dict``), such a dict itself, or a live PyTorch model object.
    mlx_model : neuralop_mlx.models.FNO
        The target MLX model (already constructed with matching architecture).
    map_location : str
        Passed to ``torch.load`` when loading from a file. Default "cpu".

    Returns
    -------
    mlx_model : neuralop_mlx.models.FNO
        Same object, weights updated in place.
    """
    try:
        import torch
    except ImportError as e:
        raise ImportError("PyTorch is required for weight transfer.") from e

    state_dict = _resolve_state_dict(source, map_location)
    n_layers = mlx_model.n_layers

    # --- spectral conv layers ---
    for i in range(n_layers):
        prefix = f"fno_blocks.convs.{i}"
        mlx_conv = mlx_model.fno_blocks.convs[i]

        w = _get_complex_weight(state_dict, prefix)
        if tuple(w.shape) != tuple(mlx_conv.weight_r.shape):
            raise ValueError(
                f"spectral weight shape mismatch at '{prefix}': MLX expects "
                f"{tuple(mlx_conv.weight_r.shape)}, torch supplied "
                f"{tuple(w.shape)} — n_modes or channels differ.")
        mlx_conv.weight_r = mx.array(w.real.astype(np.float32))
        mlx_conv.weight_i = mx.array(w.imag.astype(np.float32))

        bias_key = f"{prefix}.bias"
        if bias_key in state_dict and mlx_conv.bias is not None:
            pt_bias = state_dict[bias_key].numpy().astype(np.float32)
            # PT shape: (C, 1, ..., 1) → MLX shape: (1, C, 1, ..., 1)
            mlx_conv.bias = mx.array(pt_bias.reshape(mlx_conv.bias.shape))

    # --- FNO skip connections (linear) ---
    for i in range(n_layers):
        pt_key_base = f"fno_blocks.fno_skips.{i}"
        mlx_skip = mlx_model.fno_blocks.fno_skips[i]

        # PyTorch: Flattened1dConv stores weight as (out, in, 1) Conv1d kernel
        w = _find_weight(state_dict, [
            f"{pt_key_base}.conv.weight",
            f"{pt_key_base}.weight",
        ])
        if w is not None:
            w_np = w.numpy().astype(np.float32)
            if w_np.ndim == 3:          # (out, in, 1) → (out, in)
                w_np = w_np[:, :, 0]
            _assign(mlx_skip.linear, "weight", w_np)

    # --- channel MLP layers ---
    if mlx_model.fno_blocks.channel_mlps is not None:
        for i in range(n_layers):
            # PyTorch uses 'channel_mlp' (no s); MLX uses 'channel_mlps'
            pt_prefix = f"fno_blocks.channel_mlp.{i}"
            mlx_mlp = mlx_model.fno_blocks.channel_mlps[i]
            _transfer_channel_mlp_weights(state_dict, pt_prefix, mlx_mlp)

    # --- MLP skip connections (soft-gating) ---
    if mlx_model.fno_blocks.mlp_skips is not None:
        for i in range(n_layers):
            mlx_skip = mlx_model.fno_blocks.mlp_skips[i]
            w = _find_weight(state_dict, [
                f"fno_blocks.channel_mlp_skips.{i}.weight",
                f"fno_blocks.mlp_skips.{i}.weight",
                f"fno_blocks.mlp_skips.{i}.alpha",
            ])
            if w is not None:
                # PT shape: (1, C, 1, ..., 1) → flatten to (C,)
                _assign(mlx_skip, "alpha",
                        w.numpy().astype(np.float32).reshape(-1))

    # --- lifting MLP ---
    _transfer_channel_mlp_weights(state_dict, "lifting", mlx_model.lifting)

    # --- projection MLP ---
    _transfer_channel_mlp_weights(state_dict, "projection", mlx_model.projection)

    mx.eval(mlx_model.parameters())
    return mlx_model


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _looks_like_state_dict(d: dict) -> bool:
    """Heuristic: a state dict has tensor values, not nested dicts."""
    try:
        import torch
        return all(isinstance(v, torch.Tensor) for v in d.values())
    except ImportError:
        return False


def _find_weight(state_dict: dict, candidates: list, seen: set = None):
    """Return the first key that exists in state_dict, or None.

    When ``seen`` is given, the matched key is recorded so a caller can report
    torch keys that no MLX attribute claimed — the failure mode that otherwise
    transfers a mismatched architecture partially and silently.
    """
    for key in candidates:
        if key in state_dict:
            if seen is not None:
                seen.add(key)
            return state_dict[key]
    return None


def _assign(module, attr: str, value_np, strict: bool = True):
    """Set an MLX parameter, asserting the shape matches what the module expects.

    Without the check, a checkpoint from a differently-shaped model is copied in
    happily and the model runs, and is wrong.

    ``strict=False`` restores the historical permissive behaviour, where the
    assignment simply replaces the attribute and MLX ``nn.Linear`` silently
    adopts the new shape.  That is how a projection-width divergence between the
    two ``FNO`` implementations went unnoticed: every transfer quietly rebuilt
    the MLX head to torch's width, so no test ever observed the mismatch.  Leave
    it at the default.
    """
    current = getattr(module, attr, None)
    arr = mx.array(value_np)
    if strict and current is not None and tuple(current.shape) != tuple(arr.shape):
        raise ValueError(
            f"shape mismatch assigning {attr}: MLX expects {tuple(current.shape)}, "
            f"torch checkpoint supplied {tuple(arr.shape)}")
    setattr(module, attr, arr)


def _report_unused(state_dict: dict, seen: set, what: str):
    """Raise if any torch tensor key went unclaimed by the transfer."""
    unused = sorted(k for k in state_dict if k not in seen)
    if unused:
        raise KeyError(
            f"{what}: {len(unused)} torch key(s) were not transferred, which means "
            f"the two architectures do not match: {unused[:12]}"
            + (" ..." if len(unused) > 12 else ""))


def _get_complex_weight(state_dict: dict, prefix: str) -> np.ndarray:
    """Extract complex weight from a PyTorch SpectralConv layer.

    Handles three storage formats:
    - DenseTensor (.weight.tensor) — neuralop default when factorization=None
    - Plain complex tensor (.weight)
    - Tucker factorized tensor (.weight.core + .weight.factors.factor_N) — TFNO
    """
    import torch

    # --- Dense / DenseTensor ---
    candidates = [
        f"{prefix}.weight.tensor",   # DenseTensor (neuralop default)
        f"{prefix}.weight",          # plain complex tensor
    ]
    for key in candidates:
        if key in state_dict:
            t = state_dict[key]
            if t.is_complex():
                return t.numpy().astype(np.complex64)
            # Some checkpoints store real/imag stacked on last dim
            if t.shape[-1] == 2:
                arr = t.numpy()
                return arr[..., 0].astype(np.float32) + 1j * arr[..., 1].astype(np.float32)
            return t.numpy().astype(np.complex64)

    # --- Tucker factorized (TFNO) ---
    # Keys: {prefix}.weight.core  and  {prefix}.weight.factors.factor_0, factor_1, ...
    core_key = f"{prefix}.weight.core"
    if core_key in state_dict:
        try:
            import tensorly as tl
        except ImportError as exc:
            raise ImportError(
                "tensorly is required to load Tucker-factorized TFNO weights. "
                "Install it with: pip install tensorly"
            ) from exc

        # Convert to numpy before reconstruction. Use a temporary numpy backend
        # to avoid interfering with any PyTorch-backed tensorly calls elsewhere
        # (tl.set_backend is global; restore it after reconstruction).
        core = state_dict[core_key].numpy()

        factors = []
        i = 0
        while True:
            fkey = f"{prefix}.weight.factors.factor_{i}"
            if fkey not in state_dict:
                break
            factors.append(state_dict[fkey].numpy())
            i += 1

        if not factors:
            raise KeyError(
                f"Found Tucker core at '{core_key}' but no factor matrices. "
                f"Available keys: {[k for k in state_dict if k.startswith(prefix)]}"
            )

        _prev_backend = tl.get_backend()
        try:
            tl.set_backend("numpy")
            dense = tl.tucker_to_tensor((core, factors)).astype(np.complex64)
        finally:
            tl.set_backend(_prev_backend)

        return dense

    raise KeyError(
        f"Cannot find spectral conv weight for prefix '{prefix}'. "
        f"Tried dense keys {candidates} and Tucker key '{core_key}'. "
        f"Available keys with that prefix: {[k for k in state_dict if k.startswith(prefix)]}"
    )


def _transfer_channel_mlp_weights(state_dict: dict, pt_prefix: str, mlx_mlp,
                                  index_map=None, seen=None, strict=True):
    """Copy ChannelMLP weights: Conv1d (out, in, 1) → Linear (out, in).

    ``index_map`` maps the MLX ``fcs`` index to the torch index.  The stock FNO
    stores ``{prefix}.fcs.{j}``, but ``causal_fno_4d._ChannelMLP`` is an
    ``nn.Sequential`` in which GELU occupies the odd slots, so its Linears live at
    ``{prefix}.mlp.0`` and ``{prefix}.mlp.2`` — pass ``index_map=lambda j: 2 * j``.
    Getting this off by one silently copies the first Linear into both slots.
    """
    if index_map is None:
        def index_map(j):
            return j
    for j, fc in enumerate(mlx_mlp.fcs):
        t_idx = index_map(j)
        w = _find_weight(state_dict, [
            f"{pt_prefix}.fcs.{j}.weight",
            f"{pt_prefix}.fc{j}.weight",
            f"{pt_prefix}.{t_idx}.weight",
        ], seen=seen)
        if w is not None:
            w_np = w.numpy().astype(np.float32)
            if w_np.ndim == 3:          # Conv1d kernel (out, in, 1) → (out, in)
                w_np = w_np[:, :, 0]
            _assign(fc, "weight", w_np, strict=strict)

        b = _find_weight(state_dict, [
            f"{pt_prefix}.fcs.{j}.bias",
            f"{pt_prefix}.fc{j}.bias",
            f"{pt_prefix}.{t_idx}.bias",
        ], seen=seen)
        if b is not None:
            _assign(fc, "bias", b.numpy().astype(np.float32), strict=strict)


# ---------------------------------------------------------------------------
# State-dict resolution (shared by every loader)
# ---------------------------------------------------------------------------

def _resolve_state_dict(source, map_location="cpu") -> dict:
    """Return a ``{key: torch.Tensor}`` dict from a path, checkpoint dict, or module."""
    try:
        import torch
    except ImportError as e:
        raise ImportError("PyTorch is required for weight transfer.") from e

    import pathlib as _pathlib
    if isinstance(source, (str, _pathlib.Path, dict)):
        # a path, or what torch.load would return: a state dict or a checkpoint dict
        raw = (source if isinstance(source, dict)
               else torch.load(str(source), map_location=map_location, weights_only=False))
        if isinstance(raw, dict) and "model_state_dict" in raw:
            state_dict = raw["model_state_dict"]
        elif isinstance(raw, dict) and not _looks_like_state_dict(raw):
            for key in ("state_dict", "model", "net"):
                if key in raw:
                    state_dict = raw[key]
                    break
            else:
                state_dict = raw
        else:
            state_dict = raw
    else:
        state_dict = source.state_dict()

    # Drop non-tensor entries such as BaseModel's pickled ``_metadata``
    # (PORTING_NOTES.md §3f).
    return {k: v.cpu() for k, v in state_dict.items()
            if isinstance(v, torch.Tensor)}


def _transfer_spectral_conv(state_dict, prefix, mlx_conv, seen):
    """Copy a torch SpectralConv (dense or Tucker) into an MLX SpectralConvND."""
    w = _get_complex_weight(state_dict, prefix)
    if tuple(w.shape) != tuple(mlx_conv.weight_r.shape):
        raise ValueError(
            f"spectral weight shape mismatch at '{prefix}': MLX expects "
            f"{tuple(mlx_conv.weight_r.shape)}, torch supplied {tuple(w.shape)}. "
            f"n_modes / channels differ between the two models.")
    mlx_conv.weight_r = mx.array(w.real.astype(np.float32))
    mlx_conv.weight_i = mx.array(w.imag.astype(np.float32))
    for k in (f"{prefix}.weight.tensor", f"{prefix}.weight", f"{prefix}.weight.core"):
        if k in state_dict:
            seen.add(k)
    i = 0
    while f"{prefix}.weight.factors.factor_{i}" in state_dict:
        seen.add(f"{prefix}.weight.factors.factor_{i}")
        i += 1

    b = _find_weight(state_dict, [f"{prefix}.bias"], seen=seen)
    if b is not None and mlx_conv.bias is not None:
        # torch (C, 1, ..., 1) -> MLX (1, C, 1, ..., 1)
        mlx_conv.bias = mx.array(
            b.numpy().astype(np.float32).reshape(mlx_conv.bias.shape))


def _transfer_pointwise(state_dict, prefix, mlx_linear, seen):
    """torch nn.Conv3d(k=1) or nn.Linear -> MLX nn.Linear.

    A 1x1x1 Conv3d kernel is stored (out, in, 1, 1, 1); squeeze the trailing
    singleton axes.  A plain Linear is already (out, in).
    """
    w = _find_weight(state_dict, [f"{prefix}.weight"], seen=seen)
    if w is not None:
        w_np = w.numpy().astype(np.float32)
        while w_np.ndim > 2 and w_np.shape[-1] == 1:
            w_np = w_np[..., 0]
        _assign(mlx_linear, "weight", w_np)
    b = _find_weight(state_dict, [f"{prefix}.bias"], seen=seen)
    if b is not None and getattr(mlx_linear, "bias", None) is not None:
        _assign(mlx_linear, "bias", b.numpy().astype(np.float32))


def _transfer_temporal_conv(state_dict, prefix, mlx_conv, seen):
    """torch nn.Conv1d (O, I, K) -> MLX nn.Conv1d (O, K, I).

    This is the only genuine layout permute in the file: MLX convolutions are
    channels-last.
    """
    w = _find_weight(state_dict, [f"{prefix}.weight"], seen=seen)
    if w is not None:
        _assign(mlx_conv, "weight", w.numpy().astype(np.float32).transpose(0, 2, 1))
    b = _find_weight(state_dict, [f"{prefix}.bias"], seen=seen)
    if b is not None:
        _assign(mlx_conv, "bias", b.numpy().astype(np.float32))


# ---------------------------------------------------------------------------
# CausalFNO4D / CausalFNO4DTauEta
# ---------------------------------------------------------------------------

def load_causal_fno4d_from_torch(source, mlx_model, map_location="cpu"):
    """Transfer a torch ``CausalFNO4D`` or ``CausalFNO4DTauEta`` into its MLX twin.

    Tucker-factorized spectral weights are densified on the way in (the MLX
    ``SpectralConvND`` is dense-only), which is exact — the reconstructed tensor
    is the same operator.

    Parameters
    ----------
    source : str | Path | torch.nn.Module
        Checkpoint path or a live torch model.
    mlx_model : CausalFNO4D | CausalFNO4DTauEta
        Target, already constructed with matching hyperparameters.
    """
    state_dict = _resolve_state_dict(source, map_location)
    seen = set()

    # CausalFNO4DTauEta wraps the trunk in `.model`; CausalFNO4D is the trunk.
    trunk = getattr(mlx_model, "model", mlx_model)
    prefix = "model." if trunk is not mlx_model else ""

    # torch _ChannelMLP is an nn.Sequential with GELU in the odd slots,
    # so Linear j lives at index 2*j.
    _transfer_channel_mlp_weights(state_dict, f"{prefix}lift.mlp", trunk.lift,
                                  index_map=lambda j: 2 * j, seen=seen, strict=True)
    _transfer_channel_mlp_weights(state_dict, f"{prefix}proj.mlp", trunk.proj,
                                  index_map=lambda j: 2 * j, seen=seen, strict=True)

    for i, blk in enumerate(trunk.blocks):
        base = f"{prefix}blocks.{i}"
        _transfer_spectral_conv(state_dict, f"{base}.spatial_conv",
                                blk.spatial_conv, seen)
        _transfer_pointwise(state_dict, f"{base}.spatial_skip",
                            blk.spatial_skip, seen)
        _transfer_temporal_conv(state_dict, f"{base}.temporal_conv",
                                blk.temporal.conv, seen)

    for name in ("tau_biases", "eta_biases"):
        biases = getattr(mlx_model, name, None)
        if biases is None:
            continue
        for i, bias in enumerate(biases):
            w = _find_weight(state_dict, [f"{name}.{i}.proj.weight"], seen=seen)
            if w is not None:
                _assign(bias.proj, "weight", w.numpy().astype(np.float32))

    _report_unused(state_dict, seen, "load_causal_fno4d_from_torch")
    mx.eval(mlx_model.parameters())
    return mlx_model


# ---------------------------------------------------------------------------
# LogLoTauEta
# ---------------------------------------------------------------------------

def load_loglo_from_torch(source, mlx_model, map_location="cpu"):
    """Transfer a torch ``LogLoTauEta`` into its MLX twin.

    Tucker-factorized spectral weights (the torch default, ``rank=0.05``) are
    densified on the way in, which is exact — the reconstructed tensor is the
    same operator.  The MLX ``SpectralConvND`` has no factorized path.

    The one mapping worth reading twice: torch's branch MLPs are
    ``nn.Sequential(Pointwise, GELU, Pointwise)``, so their Linears live at
    ``net.0`` and ``net.**2**`` — index 1 is the GELU.  The MLX side names them
    ``fc1``/``fc2`` precisely so this cannot be misread as 0/1.

    Parameters
    ----------
    source : str | Path | torch.nn.Module
        Checkpoint path or a live torch model.
    mlx_model : neuralop_mlx.models.LogLoTauEta
        Target, already constructed with matching hyperparameters.
    """
    state_dict = _resolve_state_dict(source, map_location)
    seen = set()

    _transfer_pointwise(state_dict, "lift.lin", mlx_model.lift.lin, seen)

    for i, blk in enumerate(mlx_model.blocks):
        base = f"blocks.{i}"
        # A disabled branch builds no submodules on either side, so there is
        # nothing to map and no torch key to leave unclaimed.
        active = ["global"] + (["local"] if blk.use_local_branch else [])
        for branch in active:
            conv = getattr(blk, f"{branch}_conv")
            _transfer_spectral_conv(state_dict, f"{base}.{branch}_conv", conv, seen)
            _transfer_pointwise(state_dict, f"{base}.{branch}_skip.lin",
                                getattr(blk, f"{branch}_skip").lin, seen)
            _transfer_branch_mlp(state_dict, f"{base}.{branch}_mlp",
                                 getattr(blk, f"{branch}_mlp"), seen)
            # SoftGating keeps torch's (1, C, 1, 1, 1) layout, so this is a
            # straight copy with no reshape.
            gate = getattr(blk, f"{branch}_gate")
            w = _find_weight(state_dict, [f"{base}.{branch}_gate.weight"], seen=seen)
            if w is not None:
                _assign(gate, "weight", w.numpy().astype(np.float32))
            b = _find_weight(state_dict, [f"{base}.{branch}_gate.bias"], seen=seen)
            if b is not None and gate.bias is not None:
                _assign(gate, "bias", b.numpy().astype(np.float32))
        if blk.use_hfp_branch:
            _transfer_branch_mlp(state_dict, f"{base}.hfp_mlp", blk.hfp_mlp, seen)

    for name in ("tau_biases", "eta_biases"):
        for i, bias in enumerate(getattr(mlx_model, name)):
            w = _find_weight(state_dict, [f"{name}.{i}.proj.weight"], seen=seen)
            if w is not None:
                _assign(bias.proj, "weight", w.numpy().astype(np.float32))

    # torch proj is nn.Sequential(Pointwise, GELU, Pointwise) -> keys proj.0/proj.2
    _transfer_pointwise(state_dict, "proj.0.lin", mlx_model.proj.fc1.lin, seen)
    _transfer_pointwise(state_dict, "proj.2.lin", mlx_model.proj.fc2.lin, seen)

    if mlx_model.temporal_convs is not None:
        for i, tconv in enumerate(mlx_model.temporal_convs):
            _transfer_temporal_conv(state_dict, f"temporal_convs.{i}",
                                    tconv.conv, seen)

    _report_unused(state_dict, seen, "load_loglo_from_torch")
    mx.eval(mlx_model.parameters())
    return mlx_model


def _transfer_branch_mlp(state_dict, prefix, mlx_mlp, seen):
    """torch ``net.0`` / ``net.2`` (GELU at index 1) -> MLX ``fc1`` / ``fc2``."""
    _transfer_pointwise(state_dict, f"{prefix}.net.0.lin", mlx_mlp.fc1.lin, seen)
    _transfer_pointwise(state_dict, f"{prefix}.net.2.lin", mlx_mlp.fc2.lin, seen)
