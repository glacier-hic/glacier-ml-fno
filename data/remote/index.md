# Remote data: OSDF and GCS

The training files do not have to be on the training machine. With `data_source: osdf` the scripts read GLACIER's productions from the Open Science Data Federation (OSDF), whose namespace `osdf:///fno4hic` is public and reads without a login; with `data_source: gcs`, from a Google Cloud Storage bucket. A remote file is either downloaded once into a local cache (the default) or read by byte range over HTTP, and a run's logs and checkpoints can be uploaded to the same places at the end. The code is [`python/glacierfno/remote.py`](https://github.com/glacier-hic/glacier-ml-fno/blob/main/python/glacierfno/remote.py); `train.py`, `resume.py` and `evaluate.py` take the same keys.

## Where the files are: `data_source`

| `data_source` | `input_dir`                                                                          | Through                                                          | Notes                                                                                                        |
| ------------- | ------------------------------------------------------------------------------------ | ---------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------ |
| `local`       | a directory on disk                                                                  | h5py                                                             |                                                                                                              |
| `osdf`        | `osdf:///<namespace>/<path>`, e.g. `osdf:///fno4hic/test/glacierfno/AuAu_0_10_hydro` | `pelicanfs` (the `osdf` extra, installed by default)             | a public namespace reads without credentials                                                                 |
| `gcs`         | `gs://bucket/path`                                                                   | `gcsfs` (the `gcs` extra: `bash tools/install/install.sh --gcs`) | `gcs_key_file` names a service-account key for a private bucket; the former `gcs_download` is still accepted |

`input_files` are joined to `input_dir`; an entry that is already a full URI is taken as it is. `osdf://` and `pelican://` URIs belong to `osdf`, `gs://` and `gcs://` to `gcs`. A missing driver raises an `ImportError` that says what to install.

## How they are read: `remote_mode`

| `remote_mode`        | How                                                                   | Best for                                                                  |
| -------------------- | --------------------------------------------------------------------- | ------------------------------------------------------------------------- |
| `download` (default) | each file is copied once into `cache_dir`, then read lazily from disk | repeated runs on the same files, many epochs, parallel DataLoader workers |
| `stream`             | no local copy: h5py reads byte ranges over HTTP                       | a look at a few events, windowed reads, little local disk                 |

One-shot (`trajectory`) training reads whole evolutions every epoch, which `download` serves better; both modes give the same model. With `stream`, every remote file is checked when the run starts, so a wrong path fails there and not in a DataLoader worker.

macOS: a streamed source runs without workers

On macOS a forked DataLoader worker crashes in the network stack once it uses the network after the main process has. With `remote_mode: stream` on a Mac, the scripts therefore set `num_workers` to 0 and say so in the log. `remote_mode: download` reads local copies and keeps the workers.

## The cache

A downloaded file lands in `cache_dir`, under the protocol and its remote path:

```text
cache_dir/osdf/fno4hic/test/glacierfno/AuAu_0_10_hydro/AuAu_0_10_glacierfno_test_0001.h5
cache_dir/gs/bucket/path/file.h5
```

With the default configs, run from `workflow_torch/`, `cache_dir: ../data/cache` is `data/cache/` at the repository root.

| Condition                                | Result                                                                                                 |
| ---------------------------------------- | ------------------------------------------------------------------------------------------------------ |
| no local copy                            | downloaded, to `<file>.part` first and renamed when complete, so an interrupted fetch never looks done |
| a local copy with the remote file's size | used (`cached` in the log)                                                                             |
| a local copy of another size             | downloaded again                                                                                       |
| `overwrite_cache: true`                  | always downloaded again                                                                                |

`evaluate.py` takes `data_source`, `remote_mode` and `cache_dir` from the training config unless its own config sets them.

## The keys

```yaml
data_source: osdf                  # local | osdf | gcs
remote_mode: download              # download | stream
input_dir:   osdf:///fno4hic/test/glacierfno/AuAu_0_10_hydro    # or gs://my-bucket/data
input_files:
  - AuAu_0_10_glacierfno_test_0001.h5
  - AuAu_0_10_glacierfno_test_0002.h5
cache_dir:       ../data/cache     # files land in cache_dir/<osdf|gs>/<path>
overwrite_cache: false
# gcs_key_file: /path/to/service_account.json    # gcs only
# gcs_show_progress: null          # null = a bar in a terminal, silent in batch jobs
# output_prefix: osdf:///fno4hic/runs/run01      # or gs://my-bucket/runs/run01
```

| Key                 | Default                                       | Meaning                                                                              |
| ------------------- | --------------------------------------------- | ------------------------------------------------------------------------------------ |
| `data_source`       | `local` (`osdf` in the shipped `config.yaml`) | where the files are                                                                  |
| `remote_mode`       | `download`                                    | how remote files are read                                                            |
| `input_dir`         | `.`                                           | a directory, or the remote URI the `input_files` are joined to                       |
| `cache_dir`         | `./data`                                      | the download cache (the former `local_data_dir` is still read)                       |
| `overwrite_cache`   | `false`                                       | download again even if a copy is there                                               |
| `output_prefix`     | none                                          | upload the outputs here after the run (the former `gcs_output_prefix` is still read) |
| `gcs_key_file`      | none                                          | a service-account JSON key, for a private bucket                                     |
| `gcs_show_progress` | `null`                                        | the download progress bar for GCS: `null` automatic, `true`, `false`                 |

## Uploading a run: `output_prefix`

With `output_prefix` set, `train.py` and `resume.py` upload the run after the last epoch, the log flushed first:

| Local                                                                               | Uploaded to                    |
| ----------------------------------------------------------------------------------- | ------------------------------ |
| `odir/` (the log, `metrics.json`, the curves)                                       | `{output_prefix}/logs/`        |
| `model_dir/` (the weights, optimizer state, periodic checkpoints, `normalizer.npz`) | `{output_prefix}/checkpoints/` |

- **To the OSDF** (`osdf:///<namespace>/<folder>`) the upload goes through GLACIER's [`js_osdf.py`](https://glacier-hic.github.io/glacier/run/osdf/), which keeps the login: run `js_osdf.py login` once (in a browser). The first path component is the namespace, so `osdf:///fno4hic/runs/run01` is the folder `runs/run01` in `/fno4hic`; writing to it needs write access there. The tool is found as `$GLACIER_OSDF_TOOL`, as `glacier-osdf` on the `PATH` (GLACIER's Mac wheel), or as `tools/remote_transfer/js_osdf.py` in the glacier checkout `pyglacier` comes from.
- **To GCS** (`gs://bucket/...`) it uses `glacierfno.gcs_utils.upload_gcs_dir` without overwriting, so a rerun after a crash transfers only what changed. The service account needs write access to the bucket.

From Python, the same: `glacierfno.remote.upload_dir("out/run01", "osdf:///fno4hic/runs/run01")`.

**By hand**, as a backup or for files the workflow does not move, the same tool, with the same layout:

```bash
glacier-osdf download test/glacierfno/AuAu_0_10_hydro --to data       # /fno4hic reads without a login
glacier-osdf login                                                    # once, to write
glacier-osdf upload out --prefix runs/run01 --as logs                 # -> osdf:///fno4hic/runs/run01/logs/
glacier-osdf upload checkpoints --prefix runs/run01                   # -> .../runs/run01/checkpoints/
```

`glacier-osdf` is a command in the [training image](https://glacier-hic.github.io/glacier-ml-fno/start/container/index.md) and in GLACIER's Mac wheel; elsewhere it is `tools/remote_transfer/js_osdf.py` of a glacier checkout. The image also has the Pelican CLI (`pelican object get/put`) as a last resort.

## Resuming from a remote checkpoint

`resume.py` with `resume_model_source: remote` reads the checkpoint directory from an `osdf://` or `gs://` URI in `resume_model_dir`: it is fetched into `local_model_cache` (default `./cache/checkpoints`) with the same size check, then resumed from as a local one.

## Reading a remote file directly

`open_h5` opens a local path or a remote URI as an `h5py.File`; for a remote one, h5py reads only the byte ranges it needs. It also imports `hdf5plugin`, which reading the Blosc-compressed productions requires.

```python
from glacierfno.remote import open_h5, stat

u = "osdf:///fno4hic/test/glacierfno/AuAu_0_10_hydro/AuAu_0_10_glacierfno_test_0001.h5"
stat(u)        # {'path': ..., 'size': 618874966, 'mtime_ns': None}
with open_h5(u) as f:
    first = f["arr"][0, 0, 32, 32, 16, :3]    # three values of one cell, a few byte ranges
```

For GCS, `glacierfno.remote.configure(gcs_key_file=...)` first; the OSDF needs no key. `resolve_inputs(...)` returns the paths the reader opens (local copies, or the URIs to stream), and `fetch(uris, cache_dir)` and `fetch_dir(uri, local_dir)` download files and whole directories. The full API: [glacierfno.remote](https://glacier-hic.github.io/glacier-ml-fno/api/remote/index.md).

## Troubleshooting

| Message                                               | Fix                                                                                                             |
| ----------------------------------------------------- | --------------------------------------------------------------------------------------------------------------- |
| `ImportError: osdf:// needs pelicanfs`                | `pip install 'pelicanfs>=1.4' 'aiowebdav2<1'`, or `pip install -e "python[osdf]"`                               |
| `ImportError: gs:// needs gcsfs`                      | `bash tools/install/install.sh --gcs`                                                                           |
| `data_source osdf wants osdf:// or pelican:// inputs` | set `input_dir` to the remote directory                                                                         |
| `uploading to the OSDF needs glacier's js_osdf.py`    | set `GLACIER_OSDF_TOOL` to it, put `glacier-osdf` on the `PATH`, or install pyglacier from a glacier checkout   |
| slow streaming on a cluster node                      | switch to `remote_mode: download`: the transfer happens once at the start, and every later read hits local disk |

GCS credentials, IAM roles and the `gcs_utils` helpers for moving model artifacts are covered in [`docs/README_train_gcs.md`](https://github.com/glacier-hic/glacier-ml-fno/blob/main/docs/README_train_gcs.md).
