# FNO4d Training — remote data (OSDF, Google Cloud Storage)

Training on HDF5 files stored on the OSDF (Open Science Data Federation) or in
Google Cloud Storage, without keeping a copy of the dataset on the training machine
beforehand, and uploading the run's logs and checkpoints afterwards. The trainer is
[`workflow_torch/train.py`](../workflow_torch/train.py); the remote access is
[`glacierfno/remote.py`](../python/glacierfno/remote.py).

> **Base documentation** — this file describes only the remote-data steps.
> For parameters, data format, normalisation, model architecture, metrics,
> checkpoints, and output files see [README_train.md](README_train.md).

> **Setup and environment** — see the main [README.md](../README.md) for
> installation, environment activation, pre-flight checks, and GCS package
> installation (`bash tools/install/install.sh --gcs`).

---

## Data sources and access modes

`data_source` says where the files are:

| `data_source` | `input_dir` | Notes |
|---|---|---|
| `local` (default) | a directory on disk | |
| `osdf` | `osdf:///<namespace>/<path>`, e.g. `osdf:///fno4hic/RHIC/AuAu_dijet_viz` | through `pelicanfs` (the `osdf` extra, installed by default); a public namespace such as `/fno4hic` (glacier's productions) reads without credentials |
| `gcs` | `gs://bucket/path` | through `gcsfs` (the `gcs` extra); `gcs_key_file` names a service-account key. The former `gcs_download` is still accepted as `gcs` |

`input_files` are joined to `input_dir`; an entry that is already a full URI is taken
as it is. For a remote source, `remote_mode` says how the files are read:

| `remote_mode` | How data is read | Best for |
|------|-----------------|---------|
| **`download`** (default) | Each file is copied once into `cache_dir`, mirroring its remote path (`cache_dir/osdf/fno4hic/...`, `cache_dir/gs/bucket/...`), then read lazily from disk | Repeated runs on the same files; many epochs; shared network filesystems; GPU nodes with large local SSD |
| **`stream`** | No local copy: h5py reads byte ranges over HTTP | A look at a few events; windowed reads; low local-disk instances |

One-shot (`trajectory`) training reads whole evolutions every epoch, which `download`
serves better. Both modes produce identical model artifacts. The former ROOT-only
`gcs_stream` mode and the `train_gcs/` scripts were removed (tag `fno4d-final`).

---

## Prerequisites

### 1 — Packages

The OSDF client (`pelicanfs`, the `osdf` extra) is part of the base install.
Uploads to the OSDF go through glacier's `js_osdf.py` (run `js_osdf.py login` once, in
a browser); it is found as `$GLACIER_OSDF_TOOL`, as `glacier-osdf` on the PATH, or in
the glacier checkout `pyglacier` comes from.

For GCS, install the `gcs` extra (not included in the base install):

```bash
bash tools/install/install.sh --gcs
# or, in an already-active env:
pip install -e "python[osdf,gcs]"
```

This installs `gcsfs` (fsspec driver), `google-cloud-storage` (download and
upload API), and `tqdm` (byte-level progress bar for downloads).

The rest of this section is about GCS credentials.

### 2 — Service-account key file

GCS authentication uses a **service-account JSON key file**.

1. In the Google Cloud Console, navigate to
   **IAM & Admin → Service Accounts → Create service account**.
2. Grant the account the **Storage Object Viewer** role.  There are two ways:
   - **Project-wide** (IAM & Admin → IAM): the account can read from all
     buckets in the project.
   - **Bucket-level** (Cloud Storage → Buckets → *bucket* → Permissions →
     Grant access): the account is restricted to that specific bucket.
     In many organisation setups the service account does **not** receive
     project-wide roles automatically — you must add it explicitly to each
     bucket it needs to access.
3. Under **Keys → Add key → Create new key**, select **JSON** and download the
   file.  Keep it outside the repo and never commit it to git.

```
/path/to/service_account.json   # example location — NOT inside the repo
```

> **Minimum IAM permissions required**
>
> | Operation | Role |
> |-----------|------|
> | Streaming (read-only) | `roles/storage.objectViewer` |
> | Download (read-only) | `roles/storage.objectViewer` |
> | List bucket contents (optional) | `roles/storage.objectViewer` (includes `storage.objects.list`) |
>
> **Project-wide vs bucket-level access** — In some Google Cloud organisations
> the service account is granted roles only on specific buckets, not
> project-wide.  If access to a bucket is unexpectedly denied, check the
> bucket's own **Permissions** tab (Cloud Storage → Buckets → *bucket* →
> Permissions) and add the service account there with the required role even
> if it already appears in the project-level IAM policy.

---

## Running

The trainer is `workflow_torch/train.py` for every source; only the config changes:

```bash
cd workflow_torch
python train.py --config my_remote_run.yaml
```

The four `train_gcs/` scripts (PyTorch and MLX, streaming and download) were removed in
the glacier-ml-fno cleanup; they are in the tag `fno4d-final`. `resume.py` and
`evaluate.py` take the same keys (`resume_model_source: remote` reads a checkpoint
directory from an `osdf://` or `gs://` URI).

---

## YAML configuration

The config is the usual `workflow_torch/config.yaml` with these keys set:

```yaml
# --- remote input ---
data_source: osdf                  # local | osdf | gcs
remote_mode: download              # download | stream
input_dir:   osdf:///fno4hic/RHIC/AuAu_dijet_viz    # or gs://my-bucket/data
input_files:
  - AuAu_0_10_jet_seed0003.h5

# --- local cache (remote_mode: download) ---
cache_dir:       ./data            # files land in cache_dir/<osdf|gs>/<path>
overwrite_cache: false             # true = always re-download even if the file exists

# --- GCS only ---
# gcs_key_file: /path/to/service_account.json
# gcs_show_progress: null          # null = auto (bar in terminal, silent in batch/redirect)
                                   # true  = always show bar | false = never show bar

# --- outputs ---
# output_prefix: osdf:///fno4hic/runs/run01    # or gs://my-bucket/runs/run01

# --- everything else is unchanged from config.yaml ---
```

#### Download caching behaviour

| Condition | Result |
|-----------|--------|
| Local file absent | Downloaded (to `<file>.part` first, so an interrupted fetch never looks done) |
| Local file present, same size as the remote file | Skipped — cached file is used |
| Local file present, size differs | Re-downloaded (file is corrupted or stale) |
| `overwrite_cache: true` | Always re-downloaded regardless of local state |

The size comparison uses the remote file's metadata, which the store returns
without an extra download. For large files (multi-GiB) the cached path typically
saves minutes per run on subsequent training iterations.

---

## Remote YAML keys at a glance

| Key | Used by | Required | Default | Description |
|-----|---------|----------|---------|-------------|
| `data_source` | all | no | `local` | `local` \| `osdf` \| `gcs` (`gcs_download` = `gcs`) |
| `remote_mode` | osdf, gcs | no | `download` | `download` \| `stream` |
| `input_dir` | all | no | `.` | directory, or the remote URI the `input_files` are joined to |
| `cache_dir` | download | no | `./data` | Local directory for downloaded files (former `local_data_dir`, still read) |
| `overwrite_cache` | download | no | `false` | Force re-download even if cached file exists |
| `output_prefix` | all | no | `null` | Upload `odir` (as `logs/`) and `model_dir` (as `checkpoints/`) here after training: `osdf:///<namespace>/...` or `gs://...` (former `gcs_output_prefix`, still read) |
| `gcs_key_file` | gcs | for private buckets | — | Path to service-account JSON key file |
| `gcs_show_progress` | gcs | no | `null` | Progress bar: `null` = auto (shown in terminal / Jupyter, silent in batch); `true` = always; `false` = never |

---

## Syncing model artifacts between GCS and local disk

`upload_gcs_dir` and `download_gcs_dir` are symmetric counterparts — same
arguments, same `pattern` filter, same size-based skip logic, opposite
direction.  Both preserve the relative directory structure.

```
local_dir/best_model.safetensors    ↔    gs_prefix/best_model.safetensors
local_dir/checkpoint_10/model.pt    ↔    gs_prefix/checkpoint_10/model.pt
```

---

## Uploading checkpoints and model artifacts to GCS

After training, call `upload_gcs_dir` to push the entire `model_dir` (and/or
`odir`) back to GCS.  The size-check skips anything already uploaded, so
re-running the call after adding new checkpoints only transfers the new files.

### Upload a full output directory

```python
from glacierfno.gcs_utils import upload_gcs_dir

# push everything in model_dir to GCS
gs_uris = upload_gcs_dir(
    local_dir  = './checkpoints',
    gs_prefix  = 'gs://my-bucket/runs/run01/checkpoints',
    key_file   = '/path/to/key.json',
    overwrite  = False,   # skip blobs that already exist with the same size
)
# gs_uris is a list of every gs:// URI written or already present
```

### Upload specific file types only

The `pattern` argument is a standard `pathlib` glob relative to `local_dir`:

```python
# safetensors and JSON files only (model weights + metadata)
upload_gcs_dir('./checkpoints', 'gs://my-bucket/runs/run01/checkpoints',
               '/path/to/key.json', pattern='**/*.safetensors')

upload_gcs_dir('./checkpoints', 'gs://my-bucket/runs/run01/checkpoints',
               '/path/to/key.json', pattern='**/*.json')

# periodic checkpoint subdirs only
upload_gcs_dir('./checkpoints', 'gs://my-bucket/runs/run01/checkpoints',
               '/path/to/key.json', pattern='checkpoint_*/**/*')
```

### Upload a single file

```python
from glacierfno.gcs_utils import upload_gcs_file

upload_gcs_file(
    local_path = './checkpoints/best_model.safetensors',
    gs_uri     = 'gs://my-bucket/runs/run01/checkpoints/best_model.safetensors',
    key_file   = '/path/to/key.json',
)
```

### Post-training upload — built into `train.py`

`workflow_torch/train.py` uploads the run after the final timing log when
`output_prefix` is set, through `glacierfno.remote.upload_dir` (the log file is
flushed first):

```yaml
output_prefix: gs://my-bucket/runs/run01       # or osdf:///fno4hic/runs/run01
```

What gets uploaded:

| Local path | Destination |
|-----------|----------------|
| `model_dir/` | `{output_prefix}/checkpoints/` |
| `odir/` | `{output_prefix}/logs/` |

`model_dir` holds the model weights, optimizer state, periodic checkpoints,
and `normalizer.npz`.  `odir` holds the log file, `metrics*.json`, and
`training_curves*.svg`.  The log file is explicitly flushed before the upload
so the full training log — including the timing line — is captured.

To `gs://` the upload uses `upload_gcs_dir` with `overwrite=False`, so re-running
a script that crashed mid-training only transfers the files that changed since the
last successful upload. To `osdf:///<namespace>/<folder>` it calls glacier's
`js_osdf.py upload` once per directory (log in once with `js_osdf.py login`); the
first path component is the namespace.

### Required IAM permissions for upload

The service account used for uploading needs write access in addition to
read:

| Operation | Minimum role |
|-----------|-------------|
| Upload (write) | `roles/storage.objectCreator` |
| Upload + overwrite | `roles/storage.objectUser` (= Creator + delete) |
| Full read + write | `roles/storage.objectAdmin` |

These roles must be granted on the **destination bucket** — either via the
project-level IAM policy (IAM & Admin → IAM) or directly on the bucket
(Cloud Storage → Buckets → *bucket* → Permissions → Grant access).  In
organisations where service accounts do not receive project-wide roles
automatically, the bucket-level grant is required even if the account can
read from other buckets.

A separate upload-only key can be used alongside the read-only download key
if the training machine and the storage destination are in different trust
domains.

---

## Downloading a GCS directory to local disk

### Option A — `gsutil` (simplest, no Python needed)

```bash
# install the Cloud SDK once if needed
pip install gsutil
# or via the full SDK: https://cloud.google.com/sdk/docs/install

# download an entire GCS prefix to a local folder
gsutil -m cp -r gs://my-bucket/data/ ./data/

# with explicit credentials (service-account key)
GOOGLE_APPLICATION_CREDENTIALS=/path/to/key.json gsutil -m cp -r gs://my-bucket/data/ ./data/
```

`-m` enables parallel transfers; `-r` is recursive.

---

### Option B — `download_gcs_dir` (Python, symmetric with `upload_gcs_dir`)

The primary Python option for downloading a directory.  It mirrors
`upload_gcs_dir` exactly: same argument names, same `pattern` filter,
same size-based skip logic, opposite direction.

```python
from glacierfno.gcs_utils import download_gcs_dir

# download everything
local_paths = download_gcs_dir(
    gs_prefix = 'gs://my-bucket/runs/run01/checkpoints',
    local_dir = './checkpoints',
    key_file  = '/path/to/key.json',
    overwrite = False,    # skip files already cached with matching size
    pattern   = '**/*',  # default — download everything
)

# download only model weights and metadata
local_paths = download_gcs_dir(
    'gs://my-bucket/runs/run01/checkpoints', './checkpoints',
    '/path/to/key.json', pattern='**/*.safetensors')

local_paths = download_gcs_dir(
    'gs://my-bucket/runs/run01/checkpoints', './checkpoints',
    '/path/to/key.json', pattern='**/*.json')

# download only a specific checkpoint subdirectory
local_paths = download_gcs_dir(
    'gs://my-bucket/runs/run01/checkpoints', './checkpoints',
    '/path/to/key.json', pattern='checkpoint_50/**/*')
```

The prefix-relative directory structure is always preserved:

```
gs_prefix/best_model.safetensors    →  local_dir/best_model.safetensors
gs_prefix/checkpoint_10/model.pt    →  local_dir/checkpoint_10/model.pt
gs_prefix/last_state.json           →  local_dir/last_state.json
```

> **Pattern note** — the `**/<tail>` form (e.g. `**/*.safetensors`) works on
> all Python versions ≥ 3.9.  Arbitrary `**` placement (e.g.
> `checkpoint_*/**/*`) requires Python 3.12+ for full correctness; on earlier
> versions use `download_gcs_prefix` with explicit blob enumeration instead.

### Option C — `download_gcs_prefix` (Python, flat or structured, no pattern filter)

Use when you need `preserve_structure=False` (all files land flat in
`local_dir`) or when working with data files that don't need pattern
filtering:

```python
from glacierfno.gcs_utils import download_gcs_prefix

local_paths = download_gcs_prefix(
    gs_prefix          = 'gs://my-bucket/data/',
    local_dir          = './data',
    key_file           = '/path/to/key.json',
    overwrite          = False,
    preserve_structure = True,   # False = flat (basename only — beware collisions)
)
```

After the sync, list the local files in `input_files` with `data_source: local`.
(With `data_source: gcs` and `remote_mode: download`, `train.py` looks for its cache
under `cache_dir/gs/<bucket>/<path>`; files already there with the remote size are
not fetched again.)

---

## `glacierfno.gcs_utils` API

The GCS helpers live in `python/glacierfno/gcs_utils.py`; `glacierfno.remote` uses
them for GCS uploads.  They can also be called directly for scripting or
interactive use.

```python
from glacierfno.gcs_utils import (
    get_gcs_storage_options,
    download_gcs_files, download_gcs_prefix,
    download_gcs_dir,
    upload_gcs_file,   upload_gcs_dir,
)

# --- fsspec storage_options (token) for gcsfs ---
opts = get_gcs_storage_options('/path/to/key.json')

# --- download specific files ---
local_paths = download_gcs_files(
    gs_uris       = ['gs://my-bucket/data/file1.h5'],
    local_dir     = './data',
    key_file      = '/path/to/key.json',
    overwrite     = False,
    show_progress = None,   # None = auto (terminal/Jupyter); True/False = force on/off
)

# --- download a directory (with optional pattern filter) ---
local_paths = download_gcs_dir(
    gs_prefix     = 'gs://my-bucket/runs/run01/checkpoints',
    local_dir     = './checkpoints',
    key_file      = '/path/to/key.json',
    overwrite     = False,
    pattern       = '**/*',   # glob relative to gs_prefix; default = everything
    show_progress = None,
)

# --- download a directory (flat layout, no pattern filter) ---
local_paths = download_gcs_prefix(
    gs_prefix          = 'gs://my-bucket/data/',
    local_dir          = './data',
    key_file           = '/path/to/key.json',
    overwrite          = False,
    preserve_structure = True,   # False = flat (basename only)
    show_progress      = None,
)

# --- upload a single file ---
upload_gcs_file('./checkpoints/best_model.safetensors',
                'gs://my-bucket/runs/run01/checkpoints/best_model.safetensors',
                '/path/to/key.json')

# --- upload a whole directory (checkpoints, logs, …) ---
upload_gcs_dir(
    local_dir = './checkpoints',
    gs_prefix = 'gs://my-bucket/runs/run01/checkpoints',
    key_file  = '/path/to/key.json',
    overwrite = False,
    pattern   = '**/*',          # glob relative to local_dir; default = everything
)
```

The module uses lazy import guards: importing `gcs_utils` succeeds even when
`gcsfs` / `google-cloud-storage` are absent.  An `ImportError` with an
install hint is raised only when a GCS function is actually called.

```python
from glacierfno.gcs_utils import check_gcs_dependencies

check_gcs_dependencies()                  # check gcsfs only (streaming)
check_gcs_dependencies(require_storage=True)  # also check google-cloud-storage (download)
```

---

## Running on a remote GPU instance (Lambda / HPC)

### Streaming (no data transfer)

```bash
# 1 — install the packages in the instance env (add --gcs for gs://)
bash tools/install/install.sh --gcs

# 2 — for a private GCS bucket, copy the key file (never commit it to git)
scp /local/key.json user@instance:/secure/key.json

# 3 — set data_source, remote_mode: stream, input_dir (and gcs_key_file), then run
cd workflow_torch
python train.py --config my_remote_run.yaml
```

The HDF5 files stay remote and are read over the network. On a Lambda instance
with a 10 Gbps uplink the streaming overhead for a typical training run is
small compared to GPU compute time.  For very large files or many epochs,
consider the download mode instead.

### Download (cache locally, then train)

```bash
# 1–2 — same as streaming

# 3 — set data_source, remote_mode: download, input_dir, cache_dir and input_files
cd workflow_torch
python train.py --config my_remote_run.yaml
```

On the first run the files are downloaded to `cache_dir`.  All subsequent
runs — including resuming after a checkpoint — reuse the cached local files.
This is the recommended mode when training for many epochs on a persistent
instance.

---

## Normalisation and inference

The `normalizer.npz` file saved to `model_dir` is identical to the one
produced by a local run and can be loaded the same way at inference time:

```python
from glacierfno.norm_utils import Normalizer

normalizer = Normalizer.load('checkpoints/normalizer.npz')
pred_physical = normalizer.inverse(model_output_array)
```

Inference-time data can also be read directly from a remote file:

```python
from glacierfno.remote import configure, open_h5

configure(gcs_key_file='/path/to/key.json')    # GCS only; the OSDF needs no key
with open_h5('osdf:///fno4hic/RHIC/AuAu_dijet_viz/AuAu_0_10_jet_seed0003.h5') as f:
    first = f['arr'][0]                         # h5py reads only these byte ranges
```

`workflow_torch/evaluate.py` takes the same `data_source` / `remote_mode` /
`cache_dir` keys (see [README_eval.md](README_eval.md)).

---

## Output files

A remote run produces the same output files as a local one — no new files are
created.  See [README_train.md — Output files](README_train.md#output-files)
for the full table.

The only additional files written by the download mode are the cached HDF5
files in `cache_dir/`.  This directory is **not** touched by the streaming mode.

---

## Troubleshooting

### `ImportError: gs:// needs gcsfs` / `osdf:// needs pelicanfs`

The client is not installed.  Run:

```bash
bash tools/install/install.sh --gcs
# or:
pip install -e "python[osdf,gcs]"
```

### `google.auth.exceptions.DefaultCredentialsError`

The key file path in `gcs_key_file` is wrong or the file does not exist.
Check with:

```bash
python -c "from pathlib import Path; print(Path('/your/key.json').exists())"
```

### `google.api_core.exceptions.Forbidden` / 403

The service account lacks permission on the bucket.  Verify it has at least
the **Storage Object Viewer** (`roles/storage.objectViewer`) role for reads,
or **Storage Object Creator / User** for uploads.

Check **both** permission levels — project-wide and bucket-level:
- Project-wide: GCP Console → IAM & Admin → IAM → find the service-account
  email and confirm the role appears there.
- Bucket-level: GCP Console → Cloud Storage → Buckets → *bucket* →
  Permissions → confirm the service-account email is listed.

In many organisation setups a service account does **not** automatically
inherit project-wide roles.  If the account is missing from the bucket's own
Permissions tab, add it there explicitly with the required role — a
project-level entry alone is not enough in those configurations.

### `FileNotFoundError: gs://…`

The blob path does not exist in the bucket.  List available files:

```python
from google.cloud import storage
from google.oauth2 import service_account

creds = service_account.Credentials.from_service_account_file('/path/to/key.json')
client = storage.Client(credentials=creds, project=creds.project_id)
for blob in client.list_blobs('my-bucket', prefix='data/'):
    print(blob.name, blob.size)
```

### Slow streaming on a HPC node

Network throughput between the HPC cluster and the OSDF or GCS may be limited.  Switch to
the download mode so the transfer happens once at the start of the job and
all subsequent reads (including DataLoader workers) hit local disk.
