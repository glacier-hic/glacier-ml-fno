# glacierfno.remote

Training data and outputs on the OSDF (`osdf://`, the default remote) or on Google Cloud
Storage (`gs://`). The workflow scripts call it through the `data_source`, `remote_mode`,
`input_dir`, `cache_dir` and `output_prefix` keys
([Config keys](../reference/config.md#remote-data-and-outputs)); the guide is
[Remote data: OSDF and GCS](../data/remote.md).

| function | what it does |
|---|---|
| `parse_source` | checks `data_source` (`local`, `osdf`, `gcs`) and `remote_mode` (`download`, `stream`); maps the former `gcs_download` to `gcs` + `download` |
| `resolve_inputs` | the paths the reader opens: local files, files downloaded into `cache_dir`, or the URIs themselves when streaming |
| `fetch`, `fetch_dir` | copy remote files, or a whole remote directory (a run's checkpoints, to resume from), to a local directory |
| `open_h5` | an `h5py.File` for a local path, or for a remote URI over an fsspec file object |
| `upload_dir` | upload a local directory tree to `gs://...` or `osdf:///<namespace>/...` |
| `configure`, `is_remote`, `stat` | GCS credentials, the URI test, size and mtime of a remote file |

## Examples

### Download once, then read from disk

`remote_mode: download` copies each file into `cache_dir`, mirroring its remote path
(`cache_dir/osdf/fno4hic/...`). A file already there with the remote size is not fetched
again, and a fetch writes `<file>.part` first, so an interrupted one never looks complete.

```python
from glacierfno.remote import resolve_inputs
from glacierfno.data import build_source

paths = resolve_inputs(
    ["AuAu_0_10_glacierfno_test_0001.h5", "AuAu_0_10_glacierfno_test_0002.h5"],
    data_source="osdf", input_dir="osdf:///fno4hic/test/glacierfno/AuAu_0_10_hydro",
    remote_mode="download", cache_dir="../data/cache")
source, grid = build_source(paths)
```

`/fno4hic` is a public namespace: reading needs no login.

### Stream without a copy

With `remote_mode="stream"` the same call returns the URIs, and `h5py` reads byte ranges over
HTTP through `open_h5`. It suits a look at a few events or windowed reads; training that
reads whole evolutions every epoch is served better by a download.

!!! note "macOS and streamed sources"
    On macOS a forked DataLoader worker crashes (SIGSEGV in Network.framework) once it reads
    over the network after the main process has. `train.py` and `resume.py` therefore run a
    streamed remote source without workers and log why (`safe_num_workers` in
    [glacierfno.data](data.md#dataloaders)). `remote_mode: download` keeps the workers.

### Upload a run

```python
from glacierfno.remote import upload_dir

upload_dir("out", "osdf:///fno4hic/runs/run01/logs")
upload_dir("checkpoints", "osdf:///fno4hic/runs/run01/checkpoints")
```

Uploads to the OSDF go through GLACIER's `tools/remote_transfer/js_osdf.py`, after its
`login`. It is found as `$GLACIER_OSDF_TOOL`, as `glacier-osdf` on the `PATH`, or in the
glacier checkout that pyglacier comes from. The first path component is the namespace
(`osdf:///fno4hic/runs/run01`: namespace `/fno4hic`, folder `runs/run01`). Uploads to
`gs://` use `glacierfno.gcs_utils` and need the `gcs` extra (`tools/install/install.sh --gcs`).

## Reference

::: glacierfno.remote
    options:
      members: [parse_source, resolve_inputs, fetch, fetch_dir, open_h5, upload_dir, configure, is_remote, stat]
