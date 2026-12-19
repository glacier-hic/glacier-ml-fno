"""Normalization scales, the float16 in-RAM path and causal batches of the wake trainer.

Normalization is a per-channel RMS over the train events, with no mean
subtraction, so zero stays zero and the causal masking / zero-outside-window
conventions are unchanged.
"""
import numpy as np

#: events per HDF5 read in the streaming (float16) path
LOAD_CHUNK = 8

#: largest |value| float16 holds with margin (its max is 65504)
FLOAT16_LIMIT = 6e4


def channel_rms(A, idx):
    """Per-channel RMS over events idx of an in-RAM array A (N, C, ...), one event
    at a time (no full-size temporaries)."""
    return np.sqrt(sum((A[i].astype(np.float64)**2).mean(axis=(1, 2, 3, 4)) for i in idx)
                   / len(idx))


def stream_rms(ds, n, chunk=LOAD_CHUNK):
    """Per-channel RMS of ds[:n] (an HDF5 dataset, or any array), read `chunk`
    events at a time; the same per-event-mean average as channel_rms."""
    acc = np.zeros(ds.shape[1])
    for a in range(0, n, chunk):
        blk = ds[a:min(a + chunk, n)].astype(np.float64)
        acc += (blk**2).mean(axis=(2, 3, 4, 5)).sum(axis=0)
    return np.sqrt(acc / n)


def read_normalized(parts, scale, out, chunk=LOAD_CHUNK):
    """Fill `out` (N, C, ...) from `parts`, a list of (dataset, n_events, offset into
    out), divided by the per-channel `scale`, `chunk` events at a time, casting to
    out.dtype. -> per-channel max |normalized value|.

    float16 can neither hold the raw values (a wake RMS of ~0.02 would lose its
    small tails to underflow) nor be normalized in place without a float32 copy
    of everything, hence read, divide and cast per chunk.
    """
    s = np.asarray(scale, dtype=np.float32)[None, :, None, None, None, None]
    amax = np.zeros(out.shape[1])
    for ds, n, off in parts:
        for a in range(0, n, chunk):
            b = min(a + chunk, n)
            blk = ds[a:b] / s
            amax = np.maximum(amax, np.abs(blk).max(axis=(0, 2, 3, 4, 5)))
            out[off + a:off + b] = blk
    if out.dtype == np.float16 and not (amax < FLOAT16_LIMIT).all():
        raise OverflowError(f'normalized |max| {amax} overflows float16')
    return amax


def causal_batch(S_t, wake_t, gi, cutoff, device, bg_t=None):
    """Event gi as one causal sample: S (and the background, if given, as channels
    4-7) zeroed after frame `cutoff` (frame `cutoff` itself is kept).

    -> x (1, C, X, Y, Z, T) float32, y the wake (1, 4, ...) float32, and a
    (1, 1, 1, 1, 1, T) mask that is 1 on frames 0..cutoff; all on `device`.
    The tensors in RAM may be float16; the model is float32.
    """
    import torch

    x = S_t[gi:gi + 1] if bg_t is None else torch.cat([S_t[gi:gi + 1], bg_t[gi:gi + 1]], dim=1)
    x = x.to(torch.float32, copy=True)
    x[..., cutoff + 1:] = 0.0
    y = wake_t[gi:gi + 1].float()
    T = x.shape[-1]
    mask = torch.zeros(1, 1, 1, 1, 1, T)
    mask[..., :cutoff + 1] = 1.0
    return x.to(device), y.to(device), mask.to(device)


def val_cache_index(cfg, win):
    """-> (path of the window cache that holds the run's val events, their indices in it).

    With val_cache_file the val events are all of that file, in order (the
    trainer appends them after the train events, so val_idx[i] is event i of
    the file); otherwise they are events val_idx of cache_file. Either cache
    also records each event's source (attrs hdf5_dir, datasets event_file,
    event_index).
    """
    val_idx = np.asarray(win['val_idx'])
    if cfg.get('val_cache_file'):
        return cfg['val_cache_file'], val_idx - val_idx[0]
    return cfg['cache_file'], val_idx
