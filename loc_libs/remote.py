"""
loc_libs/remote.py -- training data and outputs on the OSDF (``osdf://``, the default
remote) or on Google Cloud Storage (``gs://``).

Where the training files come from is ``data_source`` in the workflow configs:

    local   files on disk (input_dir + input_files)
    osdf    the Open Science Data Federation, through pelicanfs: e.g.
            input_dir: osdf:///fno4hic/RHIC/AuAu_dijet_viz  (glacier's productions)
    gcs     Google Cloud Storage, through gcsfs: input_dir: gs://bucket/path
            (bash install.sh --gcs; gcs_key_file names a service-account key)

and how a remote file is read is ``remote_mode``:

    download  (default) copy each file once into cache_dir, mirroring its remote path
              (cache_dir/osdf/fno4hic/..., cache_dir/gs/bucket/...), then read it lazily
              from disk. A file already there with the remote size is not fetched again;
              a fetch goes to <file>.part first, so an interrupted one never looks done.
    stream    no local copy: h5py reads byte ranges over HTTP (open_h5). Good for a
              look at a few events or for windowed reads; one-shot training reads whole
              evolutions every epoch, which download serves better.

A public OSDF namespace (such as /fno4hic) reads without credentials. Writing to the OSDF
(``output_prefix: osdf:///...``) goes through glacier's js_osdf.py, which keeps the login
(``js_osdf.py login`` once, in a browser): found as $GLACIER_OSDF_TOOL, as glacier-osdf on
the PATH, or in the glacier checkout pyglacier comes from. GCS uploads use gcs_utils.

    from remote import resolve_inputs, upload_dir
    paths = resolve_inputs(["AuAu_0_10_jet_seed0003.h5"], data_source="osdf",
                           input_dir="osdf:///fno4hic/RHIC/AuAu_dijet_viz", cache_dir="./data")
    upload_dir("out/run01", "osdf:///fno4hic/runs/run01")
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

SOURCES = ("local", "osdf", "gcs")
MODES = ("download", "stream")
#: protocols accepted for each remote source
PROTOCOLS = {"osdf": ("osdf", "pelican"), "gcs": ("gs", "gcs")}
#: former data_source values -> (data_source, remote_mode)
LEGACY = {"gcs_download": ("gcs", "download")}

__all__ = ["SOURCES", "MODES", "is_remote", "configure", "open_h5", "stat", "fetch",
           "fetch_dir", "resolve_inputs", "upload_dir", "parse_source"]


def is_remote(path) -> bool:
    """True for a URI with a protocol other than file://."""
    s = str(path)
    return "://" in s and not s.startswith("file://")


def _protocol(uri) -> str:
    return str(uri).split("://", 1)[0]


def _require(protocol):
    try:
        if protocol in PROTOCOLS["osdf"]:
            import pelicanfs  # noqa: F401
        elif protocol in PROTOCOLS["gcs"]:
            import gcsfs  # noqa: F401
    except ImportError as e:
        how = ("pip install 'pelicanfs>=1.4' 'aiowebdav2<1' (or pyglacier[pelican])"
               if protocol in PROTOCOLS["osdf"] else "bash install.sh --gcs")
        raise ImportError(f"{protocol}:// needs {e.name}: {how}") from e


def configure(gcs_key_file=None):
    """Credentials for later opens. They go into fsspec's global config, so every
    filesystem instance sees them, however this module was imported (as ``remote`` or
    ``loc_libs.remote``) and in forked DataLoader workers too."""
    if gcs_key_file:
        import fsspec.config
        for p in PROTOCOLS["gcs"]:
            fsspec.config.conf.setdefault(p, {})["token"] = str(gcs_key_file)


def _fs(uri):
    """(filesystem, path within it) for a URI."""
    from fsspec.core import url_to_fs
    _require(_protocol(uri))
    return url_to_fs(str(uri))


def open_h5(path, mode="r", **kw):
    """``h5py.File`` for a local path, or for a remote URI over an fsspec file object
    (lazy: h5py reads only the byte ranges it needs). Remote files open read-only."""
    import h5py
    try:                                    # Blosc, the productions' default compression
        import hdf5plugin  # noqa: F401
    except ImportError:
        pass
    if not is_remote(path):
        return h5py.File(path, mode, **kw)
    if mode != "r":
        raise ValueError(f"{path}: remote HDF5 files open read-only, not {mode!r}")
    fs, p = _fs(path)
    return h5py.File(fs.open(p, "rb"), "r", **kw)


def stat(uri) -> dict:
    """``{"path", "size", "mtime_ns"}`` of a remote file, as os.stat gives them locally;
    ``mtime_ns`` is None where the store reports no modification time."""
    fs, p = _fs(uri)
    info = fs.info(p)
    m = info.get("mtime") or info.get("updated") or info.get("last_modified")
    if hasattr(m, "timestamp"):
        m = m.timestamp()
    try:
        m = int(float(m) * 1e9) if m is not None else None
    except (TypeError, ValueError):
        m = None
    return {"path": str(uri), "size": info.get("size"), "mtime_ns": m}


def _cache_path(uri, cache_dir) -> Path:
    _, p = _fs(uri)
    return Path(cache_dir) / _protocol(uri) / p.lstrip("/")


def _get(fs, rpath, local: Path, size, overwrite, log):
    if local.exists() and not overwrite and (size is None or local.stat().st_size == size):
        log(f"  cached   {local}")
        return
    local.parent.mkdir(parents=True, exist_ok=True)
    part = local.with_name(local.name + ".part")
    t0 = time.perf_counter()
    fs.get_file(rpath, str(part))
    got = part.stat().st_size
    if size is not None and got != size:
        raise OSError(f"{rpath}: fetched {got} bytes, the remote file has {size}")
    os.replace(part, local)
    log(f"  fetched  {local}  ({got / 2**20:.0f} MiB, {time.perf_counter() - t0:.1f} s)")


def fetch(uris, cache_dir, *, overwrite=False, log=print) -> list:
    """Copy remote files into ``cache_dir`` (mirroring their remote paths) unless they are
    already there with the remote size; return the local paths, in order."""
    out = []
    for uri in uris:
        fs, p = _fs(uri)
        local = _cache_path(uri, cache_dir)
        _get(fs, p, local, fs.info(p).get("size"), overwrite, log)
        out.append(str(local))
    return out


def fetch_dir(uri, local_dir, *, overwrite=False, log=print) -> Path:
    """Copy every file below a remote directory into ``local_dir``, keeping the relative
    paths (e.g. a run's checkpoints, to resume from)."""
    fs, root = _fs(uri)
    root_s = root.strip("/")
    n = 0
    for f, info in fs.find(root, detail=True).items():
        rel = f.strip("/")[len(root_s):].lstrip("/")
        if rel:
            _get(fs, f, Path(local_dir) / rel, info.get("size"), overwrite, log)
            n += 1
    if n == 0:
        raise FileNotFoundError(f"nothing below {uri}")
    return Path(local_dir)


def parse_source(data_source, remote_mode="download"):
    """Validate (data_source, remote_mode); map the former values (gcs_download)."""
    if data_source in LEGACY:
        data_source, remote_mode = LEGACY[data_source]
    if data_source not in SOURCES:
        raise ValueError(f"data_source must be one of {', '.join(SOURCES)}, got {data_source!r}"
                         " (gcs_stream was ROOT-only and is gone; use gcs with remote_mode: stream)")
    if remote_mode not in MODES:
        raise ValueError(f"remote_mode must be one of {', '.join(MODES)}, got {remote_mode!r}")
    return data_source, remote_mode


def resolve_inputs(input_files, *, data_source="local", input_dir=".", remote_mode="download",
                   cache_dir="./data", overwrite=False, gcs_key_file=None, log=print) -> list:
    """The paths the readers open: local paths (local, or remote downloaded into
    cache_dir) or the URIs themselves (stream). An input file that is already a URI is
    taken as it is; otherwise it is joined to input_dir."""
    data_source, remote_mode = parse_source(data_source, remote_mode)
    if not input_files:
        raise ValueError("input_files is empty: set at least one file in the YAML config")
    if data_source == "local":
        paths = [str(Path(input_dir) / f) for f in input_files]
        for p in paths:
            if not Path(p).exists():
                raise FileNotFoundError(f"Input file not found: {p}")
        return paths

    configure(gcs_key_file)
    base = str(input_dir).rstrip("/")
    uris = [str(f) if is_remote(f) else f"{base}/{str(f).lstrip('/')}" for f in input_files]
    for u in uris:
        if not is_remote(u) or _protocol(u) not in PROTOCOLS[data_source]:
            want = " or ".join(f"{p}://" for p in PROTOCOLS[data_source])
            raise ValueError(f"data_source {data_source} wants {want} inputs, got {u!r} "
                             "(set input_dir to the remote directory)")
    if remote_mode == "stream":
        for u in uris:                      # fail now, not in a DataLoader worker
            fs, p = _fs(u)
            fs.info(p)
        return uris
    log(f"Fetching {len(uris)} file(s) into {cache_dir} ...")
    return fetch(uris, cache_dir, overwrite=overwrite, log=log)


# ------------------------------------------------------------------------------ uploads
def _js_osdf():
    """The command that runs glacier's js_osdf.py."""
    tool = os.environ.get("GLACIER_OSDF_TOOL")
    if not tool:
        tool = shutil.which("glacier-osdf")
    why = ""
    if not tool:
        try:
            from pyglacier import paths
            root = paths._glacier_root()
            if root is None:
                why = " (pyglacier is not in a glacier checkout)"
            elif (root / "tools/remote_transfer/js_osdf.py").is_file():
                tool = str(root / "tools/remote_transfer/js_osdf.py")
            else:
                why = f" (no tools/remote_transfer/js_osdf.py in {root})"
        except Exception as e:                  # no pyglacier, or one that fails to import
            why = f" (pyglacier: {type(e).__name__}: {e})"
    if not tool:
        raise FileNotFoundError(
            "uploading to the OSDF needs glacier's js_osdf.py: set GLACIER_OSDF_TOOL to it, "
            "or put glacier-osdf on the PATH, or install pyglacier from a glacier checkout"
            + why)
    return [sys.executable, tool] if tool.endswith(".py") else [tool]


def upload_dir(local_dir, prefix, *, gcs_key_file=None, show_progress=None, log=print):
    """Upload a local directory tree to ``gs://...`` or ``osdf:///<namespace>/...``,
    keeping relative paths. To the OSDF, the first path component is the namespace
    (osdf:///fno4hic/runs/run01 -> namespace /fno4hic, folder runs/run01); js_osdf.py
    uploads one directory's files per call, so every subdirectory is a call of its own."""
    local_dir = Path(local_dir)
    proto = _protocol(prefix)
    if proto in PROTOCOLS["gcs"]:
        _require(proto)
        from gcs_utils import upload_gcs_dir
        upload_gcs_dir(str(local_dir), str(prefix), gcs_key_file, show_progress=show_progress)
        return
    if proto not in PROTOCOLS["osdf"]:
        raise ValueError(f"upload to {prefix!r}: only osdf:// and gs:// are supported")
    parts = [p for p in str(prefix).split("://", 1)[1].split("/") if p]
    if len(parts) < 2:
        raise ValueError(f"{prefix}: name a folder below the namespace, e.g. "
                         "osdf:///fno4hic/runs/run01")
    namespace, folder = "/" + parts[0], parts[1:]
    cmd = _js_osdf()
    dirs = [local_dir] + sorted(d for d in local_dir.rglob("*") if d.is_dir())
    for d in dirs:
        if not any(f.is_file() for f in d.iterdir()):
            continue
        rel = d.relative_to(local_dir).parts
        where = folder + list(rel)
        args = cmd + ["upload", str(d), "--namespace", namespace, "--as", where[-1]]
        if len(where) > 1:
            args += ["--prefix", "/".join(where[:-1])]
        log("  " + " ".join(args[1:] if args[0] == sys.executable else args))
        subprocess.run(args, check=True)
