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

## Qwen Flash-Next Q4 on dual A40 with large system RAM

Choose the Unsloth UD-Q4_K_XL version and both cards in Models. Keep the existing
memory/resource profile and use Auto for the expert memory mode. In the model's
Performance & .env tab, set `STRATA_SPLIT_ENGINE=0` to explicitly keep the
normal two-card layer split with RAM-resident experts; `auto` tries the
specialized split only when its per-card and host-memory fit checks pass.
`1` requests the specialized path but cannot override those checks. The
Compose default `auto` allows saved per-model overrides. An explicit process
environment on/off is a server-wide override.

The 111 GB GGUF set need not all be in VRAM. For Q4, the original loader can
retain experts in RAM if the available memory budget allows it; it keeps hot
experts on GPUs and uses its existing CPU, transfer and SSD fallback paths.
An A40's usable memory can be less than the nominal 48 GB. The all-cards split
requires about 44.85 GiB per card for the example Q4 pack, plus the reserve;
on refusal the normal run configuration is preserved. The specialized path
places routed experts in VRAM, not all tensors (the embedding table stays in
RAM). A container memory cap is a separate constraint from the server's
installed RAM. See [Q4 memory modes](UNSLOTH_Q4.md#what-setup-does) and
[multi-GPU tuning](MULTI_GPU.md).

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

## Move to another computer with no Internet

**Portable deployment is a pair:** an OCI/Docker image (the compiled Strata
engines, CUDA 12.5 runtime, Node host and UI) **plus the persistent Docker volume**
(model weights, prepared caches and draft weights, model run configs, chat history
and app settings). Copying the volume alone is insufficient unless the matching
image is already on the destination. A Docker volume archive is independent of
the source machine's host directory or Docker storage driver because every
important path inside the container remains stable under `/data`.

1. On the first computer, download the model, draft weights, vision files and
   any required model-specific extras **through the UI**. Confirm that the
   actual model runs. Then **stop the application** (no active writes):
   ```bash
   docker compose down
   python3 tools/docker/transfer.py export /mnt/usb/strata-offline
   ```
   The export refuses to run while the model volume is mounted by a running
   container. If you used the release image instead of building locally,
   choose the exact image tag with `--image ghcr.io/uia-zyx/strata-cuda-12.5.0:cuda12.5.0-a40`.
   It saves `image.tar`, `data.tar.gz`, a SHA-256 manifest, a transfer tool,
   both Compose definitions and an offline `.env` file.

2. Copy the **whole** `strata-offline` directory to the second computer.
   Docker Engine, Compose and NVIDIA GPU support must already work there.
   **No git clone, docker pull, pip, npm or Hugging Face download is needed**:
   ```bash
   cd /mnt/usb/strata-offline
   python3 transfer.py import .
   docker compose -f compose.release.yaml -f compose.offline.yaml up -d --pull never
   ```
   Open **http://127.0.0.1:8791/**; the desktop-style Models screen is
   displayed and installed models can be launched immediately. The internal
   Compose network has no outside route. The HTTP port is published to
   loopback; check availability on the installed Docker version.

3. The restore intentionally refuses to overwrite a volume named
   `strata-cuda125_strata-data`; move or back up an existing installation
   before restoring. SHA-256 checks ensure the two transferred archives were
   not accidentally corrupted.

**Data confidentiality:** the volume can contain chat histories, saved
prompts, model files and API credentials. Treat the archive as sensitive and
encrypt the USB drive or other transport media. Checksums are integrity
checks, not signatures or encryption.

**Hardware portability is conditional:** model weights can be carried between
A40 systems without redownloading, but GPU tuning and compiled runtime caches
may be hardware- or driver-specific. On a different GPU, clear/rebuild
incompatible caches or retune locally; do not assume every saved model run
configuration matches the destination. The container cannot upgrade a host
driver, and a model that requires more GPU/RAM than the destination has might
not start. For RTX 4060, the image must have been built for sm_89 as well.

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

### Validate 8 or more simultaneous users on two A40 cards

First inspect the actual PCIe topology (no NVLink is needed):

```bash
nvidia-smi topo -m
nvidia-smi --query-gpu=index,name,driver_version,pci.bus_id,memory.total --format=csv
```

Do not override the topology/IOMMU safety gate to make a peer link appear
available. `STRATA_CUDA_P2P=1` requests a verified direct link where supported;
`STRATA_CUDA_P2P=0` selects the safe staged route where supported. Compare the
two configurations only after requests have drained and the model has been
reloaded; keep other settings equal. Two A40 cards are separate memory
devices, not a single 96 GiB allocation.

Choose one model, quantization, context and number of request slots in the
Models UI. Start with 4 or 8 slots and verify the actual count in Monitor.
More clients than active slots are queued; 32 connected clients is not a
claim of 32 simultaneously decoding sessions. Context/KV cache per slot and
draft weights must fit without sacrificing necessary VRAM headroom.
For models that fit on one A40, compare two independent replicas against
one split model; the former can avoid PCIe traffic. For a model that needs
both cards, keep the split and let the measured topology choose transfer.

With a model loaded on the Docker host's local gateway:

```bash
python3 tools/docker/benchmark_cuda125.py --url http://127.0.0.1:8791 \
  --concurrency 1,2,4,8,16,32 --repeat 2 --max-tokens 128 --out load.json

# Separate correctness check; this short workload is not a throughput score.
python3 tools/docker/benchmark_cuda125.py --url http://127.0.0.1:8791 \
  --model YOUR_LOADED_MODEL_ID --concurrency 1,2,4,8,16,32 \
  --max-tokens 128 --echo-check --out echo.json
```

When several model IDs are listed, also use `--model` for the first command.
If authentication is enabled, set `STRATA_BENCH_API_KEY` in your local
environment, not in command history or the report. The benchmark changes
no model settings and downloads no files. It reports actual server-supplied
completion token counts, aggregate throughput, p95 request latency and TTFT,
explicit OOM/stream errors, and sampled VRAM and queued/active counts when
the server exposes them. The gateway may expose cached rather than live
metrics; the report labels those, and absent values stay absent. Increase
concurrency only after successful runs; a lower aggregate rate or worse
tail latency means the active slot count or context should be reconsidered.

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
