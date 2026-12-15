# glacierfno.remote

Training data and outputs on the OSDF (`osdf://`, the default remote) or on Google Cloud Storage (`gs://`). The workflow scripts call it through the `data_source`, `remote_mode`, `input_dir`, `cache_dir` and `output_prefix` keys ([Config keys](https://glacier-hic.github.io/glacier-ml-fno/reference/config/#remote-data-and-outputs)); the guide is [Remote data: OSDF and GCS](https://glacier-hic.github.io/glacier-ml-fno/data/remote/index.md).

| function                         | what it does                                                                                                                                 |
| -------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------- |
| `parse_source`                   | checks `data_source` (`local`, `osdf`, `gcs`) and `remote_mode` (`download`, `stream`); maps the former `gcs_download` to `gcs` + `download` |
| `resolve_inputs`                 | the paths the reader opens: local files, files downloaded into `cache_dir`, or the URIs themselves when streaming                            |
| `fetch`, `fetch_dir`             | copy remote files, or a whole remote directory (a run's checkpoints, to resume from), to a local directory                                   |
| `open_h5`                        | an `h5py.File` for a local path, or for a remote URI over an fsspec file object                                                              |
| `upload_dir`                     | upload a local directory tree to `gs://...` or `osdf:///<namespace>/...`                                                                     |
| `configure`, `is_remote`, `stat` | GCS credentials, the URI test, size and mtime of a remote file                                                                               |

## Examples

### Download once, then read from disk

`remote_mode: download` copies each file into `cache_dir`, mirroring its remote path (`cache_dir/osdf/fno4hic/...`). A file already there with the remote size is not fetched again, and a fetch writes `<file>.part` first, so an interrupted one never looks complete.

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

With `remote_mode="stream"` the same call returns the URIs, and `h5py` reads byte ranges over HTTP through `open_h5`. It suits a look at a few events or windowed reads; training that reads whole evolutions every epoch is served better by a download.

macOS and streamed sources

On macOS a forked DataLoader worker crashes (SIGSEGV in Network.framework) once it reads over the network after the main process has. `train.py` and `resume.py` therefore run a streamed remote source without workers and log why (`safe_num_workers` in [glacierfno.data](https://glacier-hic.github.io/glacier-ml-fno/api/data/#dataloaders)). `remote_mode: download` keeps the workers.

### Upload a run

```python
from glacierfno.remote import upload_dir

upload_dir("out", "osdf:///fno4hic/runs/run01/logs")
upload_dir("checkpoints", "osdf:///fno4hic/runs/run01/checkpoints")
```

Uploads to the OSDF go through GLACIER's `tools/remote_transfer/js_osdf.py`, after its `login`. It is found as `$GLACIER_OSDF_TOOL`, as `glacier-osdf` on the `PATH`, or in the glacier checkout that pyglacier comes from. The first path component is the namespace (`osdf:///fno4hic/runs/run01`: namespace `/fno4hic`, folder `runs/run01`). Uploads to `gs://` use `glacierfno.gcs_utils` and need the `gcs` extra (`tools/install/install.sh --gcs`).

## Reference

### `glacierfno.remote`

glacierfno/remote.py -- training data and outputs on the OSDF (`osdf://`, the default remote) or on Google Cloud Storage (`gs://`).

Where the training files come from is `data_source` in the workflow configs:

```text
local   files on disk (input_dir + input_files)
osdf    the Open Science Data Federation, through pelicanfs: e.g.
        input_dir: osdf:///fno4hic/RHIC/AuAu_dijet_viz  (glacier's productions)
gcs     Google Cloud Storage, through gcsfs: input_dir: gs://bucket/path
        (bash install.sh --gcs; gcs_key_file names a service-account key)
```

and how a remote file is read is `remote_mode`:

```text
download  (default) copy each file once into cache_dir, mirroring its remote path
          (cache_dir/osdf/fno4hic/..., cache_dir/gs/bucket/...), then read it lazily
          from disk. A file already there with the remote size is not fetched again;
          a fetch goes to <file>.part first, so an interrupted one never looks done.
stream    no local copy: h5py reads byte ranges over HTTP (open_h5). Good for a
          look at a few events or for windowed reads; one-shot training reads whole
          evolutions every epoch, which download serves better.
```

A public OSDF namespace (such as /fno4hic) reads without credentials. Writing to the OSDF (`output_prefix: osdf:///...`) goes through glacier's js_osdf.py, which keeps the login (`js_osdf.py login` once, in a browser): found as $GLACIER_OSDF_TOOL, as glacier-osdf on the PATH, or in the glacier checkout pyglacier comes from. GCS uploads use gcs_utils.

```text
from glacierfno.remote import resolve_inputs, upload_dir
paths = resolve_inputs(["AuAu_0_10_jet_seed0003.h5"], data_source="osdf",
                       input_dir="osdf:///fno4hic/RHIC/AuAu_dijet_viz", cache_dir="./data")
upload_dir("out/run01", "osdf:///fno4hic/runs/run01")
```

#### `parse_source(data_source, remote_mode='download')`

Validate (data_source, remote_mode); map the former values (gcs_download).

#### `resolve_inputs(input_files, *, data_source='local', input_dir='.', remote_mode='download', cache_dir='./data', overwrite=False, gcs_key_file=None, log=print) -> list`

The paths the readers open: local paths (local, or remote downloaded into cache_dir) or the URIs themselves (stream). An input file that is already a URI is taken as it is; otherwise it is joined to input_dir.

#### `fetch(uris, cache_dir, *, overwrite=False, log=print) -> list`

Copy remote files into `cache_dir` (mirroring their remote paths) unless they are already there with the remote size; return the local paths, in order.

#### `fetch_dir(uri, local_dir, *, overwrite=False, log=print) -> Path`

Copy every file below a remote directory into `local_dir`, keeping the relative paths (e.g. a run's checkpoints, to resume from).

#### `open_h5(path, mode='r', **kw)`

`h5py.File` for a local path, or for a remote URI over an fsspec file object (lazy: h5py reads only the byte ranges it needs). Remote files open read-only.

#### `upload_dir(local_dir, prefix, *, gcs_key_file=None, show_progress=None, log=print)`

Upload a local directory tree to `gs://...` or `osdf:///<namespace>/...`, keeping relative paths. To the OSDF, the first path component is the namespace (osdf:///fno4hic/runs/run01 -> namespace /fno4hic, folder runs/run01); js_osdf.py uploads one directory's files per call, so every subdirectory is a call of its own.

#### `configure(gcs_key_file=None)`

Credentials for later opens. They go into fsspec's global config, so every filesystem instance sees them, in forked DataLoader workers too.

#### `is_remote(path) -> bool`

True for a URI with a protocol other than file://.

#### `stat(uri) -> dict`

`{"path", "size", "mtime_ns"}` of a remote file, as os.stat gives them locally; `mtime_ns` is None where the store reports no modification time.
