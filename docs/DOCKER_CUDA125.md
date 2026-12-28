# Strata CUDA 12.5.0 — Desktop UI inside Docker

This variant uses the **same React web application** as the Tauri desktop edition:
`app/host/src` (UI) + `app/host/server` (HTTP host) + bundled Python Strata Control
+ source-built CUDA model engines. No second UI, no `.sh` setup wrapper, and no
model is needed to open the interface.

## Start

Host requirements: Linux x86_64, Docker Engine with Compose v2, NVIDIA Container
Toolkit, a working host NVIDIA driver, AVX2-capable CPU, enough disk and RAM.
The target is **two NVIDIA A40 on PCIe (sm_86)**. RTX 4060 (sm_89) is an optional
second architecture. The build always uses **CUDA Toolkit 12.5.0**, not CUDA 12.9/13.

```bash
git clone https://github.com/uia-zyx/strata-cuda-12.5.0.git
cd strata-cuda-12.5.0
docker compose up -d --build
```

Open **http://127.0.0.1:8791/#/models**. This shows the existing desktop Model
screen, with model versions, weights, optional drafting/vision, downloads,
GPU selection and the Run action. Chat and monitor are in the same web app.
Downloads and model state persist in Docker volume `strata-data`; `up -d`
on subsequent starts does not redownload them.

The image build is large: it compiles the generic engine plus Hy4, Inkling,
Ling32, NemoChonk, Glimmer, DeepSeek V4.1 and the vision reader. The model
weights **are not baked into the image**. Downloading them is an explicit user
action in the UI, so the server always starts with an empty model library.
Some combinations depend on the upstream Strata model catalog and supported
formats; a successful image build alone does not establish model compatibility.

For an A40-only build set `CUDA_ARCHITECTURES=86` in your shell or a local
`.env` file before `docker compose up -d --build`. To compile for both
A40 and RTX 4060 keep `86;89`. The user can set more CUDA architecture
numbers, provided CUDA 12.5 supports them. Do not select sm_120 (Blackwell)
with CUDA 12.5.

## Debian 9 / Debian 10 caveat

The container's Ubuntu 22.04 build stage and Ubuntu 24.04 runtime userspace
can run on a different distribution, but **Docker cannot install or replace
the host's NVIDIA kernel driver**. The kernel, GPU driver, Docker daemon
and NVIDIA Container Toolkit must work together on the actual Debian host.

CUDA 12.x minor-version compatibility starts at driver 525.60.13 on Linux,
subject to feature limitations. For full CUDA 12.5 GA compatibility the
matching toolkit driver is 555.42.02. On older drivers, the image may fail
to initialize CUDA, and CUDA features that require a newer driver can fail
even if a trivial kernel succeeds. The host's kernel may also be too old for
a modern NVIDIA driver or Docker GPU runtime. **Do not assume Debian 9/10
will work without checking the actual driver and kernel versions.**

Check on the host:

```bash
uname -r
nvidia-smi --query-gpu=name,driver_version,pci.bus_id,memory.total --format=csv
docker version
docker compose version
docker info
```

If NVIDIA runtime is supported:

```bash
docker run --rm --gpus all nvidia/cuda:12.5.0-base-ubuntu22.04 nvidia-smi
```

This tests GPU visibility, **not** Strata inference.

## Offline mode

During `docker compose build`, base images, apt, npm, Python dependencies
and build prerequisites must be fetched. In the UI, select and download every
desired model, its drafter, vision files and any required extras, then verify
model load. After preparation, stop the container and set
`STRATA_OFFLINE=1` (in `.env` or exported environment variable) before
starting again. The Strata Control acquisition layer refuses downloads in
offline mode. `STRATA_NO_AUTO_UPDATE=1` is set by default.

For **network-enforced offline operation**, remove outbound connectivity with
host firewall rules or a dedicated internal Docker network after loading the
model, while retaining a way to reach the UI through a trusted local reverse
proxy. A simple `STRATA_OFFLINE=1` is an application-level prohibition, **not**
a network isolation guarantee.

Do not delete the `strata-data` volume: it holds weights, keys, settings and
other state. Use `docker compose down`, not `docker compose down -v`.

## Multi-GPU and multi-user performance

- `sm_86` native machine code for A40; avoid pretending the two 48-GiB
  devices form one coherent 96-GiB VRAM pool without NVLink.
- Both GPUs are exposed by default. Choose GPU roles/layer split in the
  existing Models screen; prefer keeping a small model on one card rather
  than forcing PCIe transfers. Measure before switching on expert parallelism.
- `CUDA_MODULE_LOADING=LAZY` reduces initialization overhead; `CUDA_CACHE_PATH`
  and `CUDA_CACHE_MAXSIZE` retain the JIT cache in the data volume.
- `CUDA_DEVICE_MAX_CONNECTIONS` and `OMP_NUM_THREADS` are configurable,
  **not universal performance wins**. Tune them with real prefill/decode
  throughput, p50/p95 latency, queue depth and VRAM use under several
  simultaneous users.
- The HTTP UI binds to loopback by default. For network users use an
  authenticated reverse proxy and appropriate API-key handling.
  Do not simply expose an unprotected UI/LLM API.

## CI, package and release

Workflow `.github/workflows/cuda125-compose.yml` builds directly from the
repository, verifies that the bundled UI starts without a model, and
optionally publishes the image to
`ghcr.io/uia-zyx/strata-cuda-12.5.0:cuda12.5.0-a40`. It can also create a
GitHub Release containing `compose.yaml` and the image tag. This action is
**not** an A40 hardware validation. Source-built images should be published
only when the workflow's build and headless HTTP smoke checks actually pass.

The `STRATA_COMMIT` Compose build argument should be set to your current
`git rev-parse HEAD` when you need exact benchmark/source provenance; the
workflow uses its checked-out commit automatically. Compose's built-in
fallback is a source snapshot identifier, not a guarantee of matching later
local edits.

## Current validation limits

The code changes are committed, but until a GitHub Actions build passes and
the real GPUs are benchmarked, **do not call this CUDA 12.5 image validated
on Debian 9/10, on A40 or on RTX 4060**.
