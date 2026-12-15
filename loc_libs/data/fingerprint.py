"""
loc_libs/data/fingerprint.py -- recognise the same collision in two data sets.

A generator seed fixes the collision, so data sets made with the same seeds repeat each
other: two X-SCAPE campaigns started at the same FIRST_SEED, two FastHydro runs with the
same master seed (the default is shared by every config), or a bigger run that repeats a
smaller one (FastHydro's per-event seeds are a prefix-stable stream).  Training on one and
testing on the other scores memorised events.  Real case: data/dAu_25ev_mb.h5 is, bit for
bit, events 0-24 of FNO_Hydro_Data/flat/dAu_250ev_mb.h5.

Each event gets two keys:

``ic_key``
    blake2b-128 of the event's first stored frame, ``arr[e, ..., 0]`` (all channels, as
    float32): its initial condition.  Exact -- a match is the same collision on the same
    grid -- and robust to everything after tau0: the jet leg of a pair and its background
    share it (they start from the same fluid), so do jet campaigns that differ only in the
    jet settings.  Not found across output grids, dtypes or --keep-bits roundings.
``seed_key``
    The generator's own identity of the collision, where the file records one; it does not
    depend on the grid.  FastHydro: ``diag/seed`` (the event's initial-condition seed).
    X-SCAPE PyJetscape: the production (``prod``), ``prod_seed``, ``prod_reuse`` and the
    event's index in its file.  None for files without them (e.g. converted ROOT files).

Keys are cached per file under ``$FNO4D_KEY_CACHE`` (default ``~/.cache/fno4d/event_keys``;
``off`` disables it), invalidated by the file's size and mtime.

Used by workflow_torch/train.py (``data_manifest.json`` next to the checkpoints: every train
and val row with its file, event and keys), workflow_torch/evaluate.py (test events that
were trained on are excluded or reported) and workflow_torch/check_overlap.py (any files,
or files against a run's manifest).  HDF5 only.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

__all__ = ["MANIFEST_NAME", "h5_view", "h5_rows", "file_event_keys", "row_keys", "duplicates",
           "overlap", "write_manifest", "read_manifest", "manifest_keys",
           "record_training_data", "format_rows", "check_eval_overlap"]

MANIFEST_NAME = "data_manifest.json"
MANIFEST_FORMAT = "fno4d/data_manifest"
MANIFEST_VERSION = 1
_CACHE_VERSION = 1


# ---------------------------------------------------------------------------------- rows
def h5_view(paths, *, start_event=0, nevents=-1, h5_key="arr", unique_bg=None):
    """The MultiH5Array that ``build_source`` exposes for these arguments."""
    from read_3d_hdf5 import MultiH5Array

    paths = [str(paths)] if isinstance(paths, (str, os.PathLike)) else [str(p) for p in paths]
    full = MultiH5Array(paths, key=h5_key, unique_bg=unique_bg)
    total = len(full)
    start = int(start_event or 0)
    stop = total if nevents is None or int(nevents) <= 0 else min(start + int(nevents), total)
    return MultiH5Array(paths, start, stop, key=h5_key, unique_bg=unique_bg)


def h5_rows(paths, *, start_event=0, nevents=-1, h5_key="arr", unique_bg=None):
    """``[(path, file-local event)]``, one per row that ``build_source`` exposes for these
    arguments (same ``start_event`` / ``nevents`` / ``unique_bg`` rules as
    read_3d_data_hdf5), in row order; ``(path, event, key)`` when ``h5_key`` names
    several evolutions ('both').  Reads metadata only."""
    view = h5_view(paths, start_event=start_event, nevents=nevents, h5_key=h5_key,
                    unique_bg=unique_bg)
    return view.source_rows() if len(view.keys) > 1 else view.source_events()


# ---------------------------------------------------------------------------------- keys
def _cache_dir():
    d = os.environ.get("FNO4D_KEY_CACHE", "")
    if d.lower() == "off":
        return None
    return Path(d) if d else Path.home() / ".cache" / "fno4d" / "event_keys"


def _is_remote(path):
    return "://" in str(path) and not str(path).startswith("file://")


def _open(path):
    """h5py.File for a local path or a remote URI (osdf://, gs://): see remote.py."""
    try:
        from remote import open_h5
    except ImportError:
        from loc_libs.remote import open_h5
    return open_h5(path)


def _cache_file(path, h5_key):
    d = _cache_dir()
    if d is None:
        return None
    where = str(path) if _is_remote(path) else os.path.abspath(path)
    tag = hashlib.sha1(f"{where}|{h5_key}".encode()).hexdigest()[:20]
    return d / f"{tag}.json"


def _stamp(path):
    if _is_remote(path):
        try:
            from remote import stat
        except ImportError:
            from loc_libs.remote import stat
        return stat(path)
    st = os.stat(path)
    return {"path": os.path.abspath(path), "size": st.st_size, "mtime_ns": st.st_mtime_ns}


def _attr(f, name):
    if name not in f.attrs:
        return None
    v = f.attrs[name]
    if isinstance(v, bytes):
        v = v.decode()
    if isinstance(v, np.generic):
        v = v.item()
    return v


def _seed_keys(f, n):
    """Per-event generator identity, or [None] * n."""
    if "diag" in f and "seed" in f["diag"] and _attr(f, "master_seed") is not None:
        seeds = f["diag"]["seed"][:n]                          # FastHydro: the IC seed
        out = [f"fasthydro:{int(s)}" for s in seeds]
        return out + [None] * (n - len(out))
    prod, seed = _attr(f, "prod"), _attr(f, "prod_seed")
    if prod is not None and seed is not None and int(seed) > 0:  # X-SCAPE PyJetscape
        reuse = _attr(f, "prod_reuse") or 1
        return [f"xscape:{prod}:seed{int(seed)}:reuse{int(reuse)}:event{e}" for e in range(n)]
    return [None] * n


def file_event_keys(path, h5_key="arr", events=None, *, progress=None):
    """``{event: (ic_key, seed_key)}`` for the given file-local events (default all) of one
    HDF5 file, from the cache where it is current."""
    import h5py

    cache = _cache_file(path, h5_key)
    stamp = _stamp(path)
    cached = {}
    if cache is not None and cache.exists():
        try:
            c = json.loads(cache.read_text())
            if c.get("version") == _CACHE_VERSION and all(
                    c.get(k) == v for k, v in stamp.items()):
                cached = {int(e): tuple(v) for e, v in c["keys"].items()}
        except (OSError, ValueError, KeyError):
            cached = {}
    with _open(path) as f:
        ds = f[h5_key]
        n = ds.shape[0]
        want = range(n) if events is None else sorted({int(e) for e in events})
        todo = [e for e in want if e not in cached]
        if todo:
            seeds = _seed_keys(f, n)
            t0 = time.time()
            for k, e in enumerate(todo):
                frame = np.ascontiguousarray(ds[e, ..., 0], dtype=np.float32)
                h = hashlib.blake2b(digest_size=16)
                h.update(str(frame.shape).encode())
                h.update(frame.tobytes())
                cached[e] = (h.hexdigest(), seeds[e])
                if progress and (k + 1) % 100 == 0:
                    progress(f"  fingerprints {os.path.basename(path)}: {k + 1}/{len(todo)} "
                             f"({time.time() - t0:.0f} s)")
            if cache is not None:
                try:
                    cache.parent.mkdir(parents=True, exist_ok=True)
                    tmp = cache.with_suffix(".tmp")
                    tmp.write_text(json.dumps(dict(stamp, version=_CACHE_VERSION, h5_key=h5_key,
                                                   keys={str(e): list(v) for e, v in
                                                         sorted(cached.items())})))
                    tmp.replace(cache)
                except OSError:
                    pass                                     # a read-only cache is fine
    return {e: cached[e] for e in want}


def row_keys(rows, h5_key="arr", *, progress=None):
    """Keys of ``rows`` (as :func:`h5_rows` returns): list of dicts with file, event,
    ic_key, seed_key, in row order -- and key, for rows that name their evolution."""
    by_file = defaultdict(list)
    for r in rows:
        by_file[(r[0], r[2] if len(r) > 2 else h5_key)].append(r[1])
    keys = {(p, k): file_event_keys(p, k, evs, progress=progress)
            for (p, k), evs in by_file.items()}
    out = []
    for r in rows:
        p, e = r[0], int(r[1])
        k = r[2] if len(r) > 2 else h5_key
        ent = {"file": p, "event": e, "ic_key": keys[(p, k)][e][0],
               "seed_key": keys[(p, k)][e][1]}
        if len(r) > 2:
            ent["key"] = k
        out.append(ent)
    return out


# ---------------------------------------------------------------------------- comparisons
def _key_index(entries):
    idx = defaultdict(list)
    for i, r in enumerate(entries):
        for k in ("ic_key", "seed_key"):
            if r.get(k):
                idx[r[k]].append(i)
    return idx


def duplicates(entries):
    """Groups of rows (lists of indices into ``entries``) that are the same collision: the
    same ic_key or the same seed_key, joined transitively."""
    parent = list(range(len(entries)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for members in _key_index(entries).values():
        for j in members[1:]:
            a, b = find(members[0]), find(j)
            if a != b:
                parent[b] = a
    groups = defaultdict(list)
    for i in range(len(entries)):
        groups[find(i)].append(i)
    return [g for g in groups.values() if len(g) > 1]


def overlap(entries, reference):
    """``[(i, j)]``: row i of ``entries`` is the same collision as row j of ``reference``
    (same ic_key or seed_key); one pair per row i, j the first match."""
    idx = _key_index(reference)
    out = []
    for i, r in enumerate(entries):
        hits = sorted({j for k in ("ic_key", "seed_key") if r.get(k) for j in idx.get(r[k], [])})
        if hits:
            out.append((i, hits[0]))
    return out


def _how(a, b):
    same_ic = a.get("ic_key") and a.get("ic_key") == b.get("ic_key")
    return "identical first frame" if same_ic else "same generator seed"


def format_rows(pairs, entries, reference, limit=5):
    """Readable lines for the first ``limit`` pairs of :func:`overlap`."""
    lines = []
    for i, j in pairs[:limit]:
        a, b = entries[i], reference[j]
        lines.append(f"    {os.path.basename(a['file'])} event {a['event']}  =  "
                     f"{os.path.basename(b['file'])} event {b['event']}  ({_how(a, b)})")
    if len(pairs) > limit:
        lines.append(f"    ... {len(pairs) - limit} more")
    return lines


# ------------------------------------------------------------------------------ manifest
def _file_info(path):
    import h5py

    info = _stamp(path)
    info["name"] = os.path.basename(path)
    try:
        with _open(path) as f:
            info["attrs"] = {k: _attr(f, k) for k in
                             ("nevents", "prod", "prod_seed", "prod_seed_source", "prod_campaign",
                              "prod_reuse", "master_seed", "file_uuid") if k in f.attrs}
    except OSError:
        pass
    return info


def write_manifest(path, *, train, val, settings, previous=None):
    """Write ``data_manifest.json``: the files and every train / val row with its keys.
    ``previous`` (a manifest this run resumes) contributes its train rows: a resumed model
    has seen both."""
    files = sorted({r["file"] for r in train + val})
    if previous:
        old = previous["splits"]["train"]
        seen = {(r["file"], r["event"], r.get("key")) for r in train}
        train = train + [r for r in old if (r["file"], r["event"], r.get("key")) not in seen]
        files = sorted(set(files) | {r["file"] for r in old})
    doc = {
        "format": MANIFEST_FORMAT, "version": MANIFEST_VERSION,
        "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "settings": settings,
        "files": [_file_info(p) if _is_remote(p) or os.path.exists(p) else {"path": p}
                  for p in files],
        "splits": {"train": train, "val": val},
        "history": (previous or {}).get("history", []) + [
            {"date": time.strftime("%Y-%m-%dT%H:%M:%S"), "settings": settings,
             "n_train": len(train), "n_val": len(val)}],
    }
    tmp = Path(str(path) + ".tmp")
    tmp.write_text(json.dumps(doc, indent=1))
    tmp.replace(path)
    return doc


def read_manifest(path):
    doc = json.loads(Path(path).read_text())
    if doc.get("format") != MANIFEST_FORMAT:
        raise ValueError(f"{path}: not a {MANIFEST_FORMAT} file")
    return doc


def manifest_keys(doc, split="train"):
    return doc["splits"][split]


# ------------------------------------------------------------------------- train/resume
def record_training_data(model_dir, source_paths, *, n_total, n_train, start_event=0,
                         nevents=-1, h5_key="arr", unique_bg=None, mode="warn", log=print,
                         resume_from=(), extra_settings=None):
    """Fingerprint the rows a training run uses, report collisions repeated inside them
    (above all across the train / val cut), and write ``model_dir/data_manifest.json``.

    ``mode``: 'warn' (default), 'error' (raise on a train/val leak) or 'off' (nothing).
    ``resume_from``: directories to look for the manifest of the run being resumed (the
    checkpoint directory, model_dir); its train rows are kept, since the model has seen
    them.  Returns the manifest dict, or None (off, or not HDF5)."""
    if mode == "off":
        log("data manifest: off (duplicate_check: off)")
        return None
    paths = [str(p) for p in source_paths]
    if not all(p.lower().endswith((".h5", ".hdf5")) for p in paths):
        log("data manifest: skipped, event fingerprints need HDF5 inputs")
        return None
    t0 = time.time()
    view = h5_view(paths, start_event=start_event, nevents=nevents, h5_key=h5_key,
                    unique_bg=unique_bg)
    rows = (view.source_rows() if len(view.keys) > 1 else view.source_events())[:n_total]
    entries = row_keys(rows, h5_key, progress=log)
    train, val = entries[:n_train], entries[n_train:]
    # rows on one background by design (hydro reuse, both legs of an event) are expected
    # to match; only matches beyond that are repeated collisions
    design = view.row_groups()[:n_total]
    groups = duplicates(entries)
    shared = [g for g in groups if len({int(design[i]) for i in g}) == 1]
    repeated = [g for g in groups if len({int(design[i]) for i in g}) > 1]
    leak = [g for g in repeated if min(g) < n_train <= max(g)]
    shared_leak = [g for g in shared if min(g) < n_train <= max(g)]
    log(f"data manifest: {len(entries)} events fingerprinted in {time.time() - t0:.1f} s; "
        f"{len(repeated)} collision(s) appear more than once"
        + (f", {len(leak)} of them on both sides of the train/val cut" if leak else ""))
    if shared:
        log(f"  {len(shared)} background(s) shared by several rows by design (hydro reuse "
            "or both legs of an event)"
            + (f", {len(shared_leak)} of them on both sides of the cut"
               if shared_leak else ", each on one side of the cut"))
    for g in repeated[:5]:
        where = ", ".join(f"{'train' if i < n_train else 'val'} row {i} "
                          f"({os.path.basename(entries[i]['file'])} event {entries[i]['event']})"
                          for i in g[:4])
        log(f"  [WARN] same collision: {where}" + (" ..." if len(g) > 4 else ""))
    if leak:
        msg = (f"{len(leak)} collision(s) are in both the train and the val split: the val "
               "loss is partly measured on training events (input files repeat each other -- "
               "same seeds?). Remove the repeated file(s) or events.")
        if mode == "error":
            raise ValueError("data manifest: " + msg)
        log(f"  [WARN] {msg}")
    if shared_leak:
        msg = (f"{len(shared_leak)} shared background(s) are in both the train and the val "
               "split: the val loss is partly measured on backgrounds the model was trained on. "
               "Set group_split: true (the default) or move the cut.")
        if mode == "error":
            raise ValueError("data manifest: " + msg)
        log(f"  [WARN] {msg}")
    path = Path(model_dir) / MANIFEST_NAME
    previous = None
    for d in resume_from:
        p = Path(d) / MANIFEST_NAME
        if p.exists():
            try:
                previous = read_manifest(p)
                log(f"data manifest: resuming {p} ({len(previous['splits']['train'])} train "
                    "rows kept)")
                was = previous.get("settings", {})
                if (was.get("n_total") == int(n_total) and was.get("n_train") is not None
                        and int(was["n_train"]) != int(n_train)):
                    log(f"  [WARN] data manifest: the resumed run cut train/val at "
                        f"{was['n_train']}, this one at {n_train} (group_split?); val rows "
                        "it trained on are kept as train rows")
                break
            except (OSError, ValueError):
                continue
    else:
        if resume_from:
            log("  [WARN] data manifest: the resumed run has none; the rows its first part "
                "trained on are not recorded")
    settings = dict(h5_key=h5_key if isinstance(h5_key, str) else list(h5_key),
                    unique_bg=unique_bg, start_event=int(start_event or 0),
                    nevents=int(nevents if nevents is not None else -1), n_total=int(n_total),
                    n_train=int(n_train), **(extra_settings or {}))
    doc = write_manifest(path, train=train, val=val, settings=settings, previous=previous)
    log(f"data manifest → {path}  ({len(doc['splits']['train'])} train, "
        f"{len(doc['splits']['val'])} val rows)")
    return doc


# ------------------------------------------------------------------------------ evaluate
def check_eval_overlap(model_dir, source_paths, lo, hi, *, nevents=-1, h5_key="arr",
                       unique_bg=None, mode="exclude", log=print):
    """Compare the events an evaluation scores (rows [lo, hi) of ``build_source(paths,
    nevents=...)``) with the training run's ``data_manifest.json``.

    ``mode``: 'exclude' (default: score only events the model was not trained on), 'report'
    (score all, say which were trained on), 'error' (refuse) or 'off'.  Events that were in
    the run's val split, or appear twice in the evaluation, are reported only.
    -> ``(keep, info)``: ``keep`` a boolean mask over the hi - lo rows (None = all), ``info``
    a dict for metrics_eval.json."""
    info = {"mode": mode, "checked": False}
    if mode == "off":
        return None, dict(info, reason="eval_overlap: off")
    if mode not in ("exclude", "report", "error"):
        raise ValueError(f"eval_overlap must be exclude | report | error | off, got {mode!r}")
    paths = [str(p) for p in source_paths]
    if not all(p.lower().endswith((".h5", ".hdf5")) for p in paths):
        log("[WARN] eval overlap: not checked, event fingerprints need HDF5 inputs")
        return None, dict(info, reason="not HDF5")
    mpath = Path(model_dir) / MANIFEST_NAME
    if not mpath.exists():
        log(f"[WARN] eval overlap: no {MANIFEST_NAME} in {model_dir} (a run from before "
            "train.py wrote one): cannot tell whether these events were trained on. "
            "check_overlap.py can compare the files directly.")
        return None, dict(info, reason=f"no {MANIFEST_NAME}")
    doc = read_manifest(mpath)
    rows = h5_rows(paths, nevents=nevents, h5_key=h5_key, unique_bg=unique_bg)[lo:hi]
    t0 = time.time()
    entries = row_keys(rows, h5_key, progress=log)
    train, val = manifest_keys(doc, "train"), manifest_keys(doc, "val")
    in_train = overlap(entries, train)
    in_val = overlap(entries, val)
    twice = duplicates(entries)
    n = len(entries)
    info.update(checked=True, manifest=str(mpath), n_events=n, n_in_train=len(in_train),
                n_in_val=len(in_val), n_repeated_groups=len(twice))
    log(f"eval overlap: {n} events fingerprinted in {time.time() - t0:.1f} s against "
        f"{mpath} ({len(train)} train, {len(val)} val rows)")
    if in_train:
        log(f"  [WARN] {len(in_train)} of {n} events were TRAINED on (the same collision as a "
            "training event):")
        for line in format_rows(in_train, entries, train):
            log(line)
    if in_val:
        log(f"  note: {len(in_val)} of {n} events were in the run's val split (used for model "
            "selection, not for training)")
    if twice:
        log(f"  note: {len(twice)} collision(s) appear more than once among these events")
    keep = None
    if in_train:
        if mode == "error":
            raise ValueError(f"eval overlap: {len(in_train)} of {n} evaluation events were used "
                             "in training (eval_overlap: error)")
        if mode == "exclude":
            keep = np.ones(n, bool)
            keep[[i for i, _ in in_train]] = False
            if not keep.any():
                raise ValueError("eval overlap: every evaluation event was used in training -- "
                                 "nothing left to score")
            info["n_excluded"] = int((~keep).sum())
            log(f"  → excluded: scoring the other {int(keep.sum())} events "
                "(eval_overlap: report keeps them)")
    if not in_train:
        log("  none of these events was trained on")
    info["excluded_rows"] = [] if keep is None else [int(i) for i in np.flatnonzero(~keep)]
    return keep, info
