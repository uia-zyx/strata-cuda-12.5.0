# Fork survey: CUDA 12.5.0, dual A40 over PCI Express

Reviewed 2026-12-28. This is a selective technical review of **relevant
forks**, not a claim to have audited all 7,927 forks of Niko1221/Strata.
Their benchmarks are the respective authors' results and are **not**
reproduced on our two A40 cards.

## Forks and integration verdict

| Fork | Useful techniques | Decision for this branch |
| --- | --- | --- |
| [Hardin22/Strata-DualGPU](https://github.com/Hardin22/Strata-DualGPU) | Low-RAM expert tier on layer-split, pipelined windows, stage weight trimming, card ordering. Tested RTX 5080 + 4060 Ti, not Linux A40. | Upstream now already includes layer trimming, async tier and pipeline windows. Keep existing tested source and its controls; do not graft 2026-10 C++ engine over later code. Check benchmark matrix below. |
| [eddoursul/Lamina](https://github.com/eddoursul/Lamina) | Separate expert tiers, two-stage prompt overlap, NUMA-aware RAM arenas, distinct host read policies. Validated on a 3090 + 5070 Ti and exact models. | Research reference. Its custom engine and CLI are not drop-in Strata component packages; retain stock multi-model desktop UI and run A40 benchmarks before porting kernels. |
| [forestautomation/Strata-Cascade](https://github.com/forestautomation/Strata-Cascade) | Adaptive VRAM/pinned-RAM/SSD tiering, SSD prefetch ring, RAM-pressure guard. Tested 32 GiB host RAM and mixed GPUs. | Best for tight-RAM machines, not necessarily a dual 48-GiB A40 server. Keep opt-in idea; not a universal default, and **never pin more host memory than the kernel can safely reclaim**. |
| [RandoTeam/4gbVramStrata](https://github.com/RandoTeam/4gbVramStrata) | PCIe adaptive expert cache, card occupancy tuning, live telemetry and quality gates. Based on CUDA 13 4-GiB laptop use case. | Preserve Strata's desktop telemetry; borrow the benchmark/quality-gate methodology, not laptop-specific kernel constants. |
| [NaZawsze/strata-sm75](https://github.com/NaZawsze/strata-sm75) | Dedicated two-GPU split engine, K8V4 vs K8V8, multiple concurrent agents and 32K prefill tuning. Benchmarked two Turing Tesla T10 cards on CUDA 13. | Architecture-specific sm_75 WMMA / register tuning should not be copied blindly to A40 sm_86 or CUDA 12.5. Use the existing source-owned split engine with sm_86 build. |
| [MistVVK/XeStrata](https://github.com/MistVVK/XeStrata) | Multi-backend SYCL GPU resource arbitration and model orchestration. | Out of scope for NVIDIA-only pinned CUDA 12.5 runtime. |
| [civcode/Strata-MixedGPU](https://github.com/civcode/Strata-MixedGPU) | CUDA/HIP split for mixed NVIDIA/AMD systems. | Not relevant to two NVIDIA A40; merging adds risk and unnecessary dependencies. |

## Implemented integrations

1. **CUDA 12.5.0 native binaries** in a single Docker build. Default CUDA SM
   targets are `86;89`. The user may override them, but the specialized
   split binary is compiled for **one architecture**, `SPLIT_ARCH=86`.
2. **Two-A40 all-card split engine**, `strata-split-2-sm86` from the present
   upstream `engine/src/split` implementation, built with
   `STRATA_BUILD_SPLIT=ON`, `STRATA_SPLIT_CARDS=2` and packaged beside the
   default engine. It uses the host-memory ring, without NVLink, and Strata
   can select it when the model, draft weights and hardware meet its
   eligibility rules. `STRATA_SPLIT_ENGINE=auto` is the default in Compose.
3. **Concurrent admission policy:** `STRATA_ADMIT_SHORT_FIRST=32768`
   prioritizes short user prompts, bounded by
   `STRATA_ADMIT_MAX_WAIT_S=30`, both overridable in Compose. These are
   existing server features, not a new scheduling implementation.
4. **No double-download or hardware-specific state path:** both the image and
   the model volume can be transported together with SHA-256 integrity
   checks, then served using an internal-only Docker network, with the
   source-matched model UI and control plane.

No fork's benchmark number is a promise for an A40; no fork binary or
third-party trained weights have been redistributed by these changes.

## Benchmark and acceptance matrix (not yet executed)

Run on the actual Debian 9/10 host with two A40, with and without P2P,
using the *same* model shards, prompt corpus and seed. Always measure
`nvidia-smi topo -m`, actual link generation and width, GPU utilization,
host-CPU NUMA locality, RAM pressure, decode and prefill separately.

| Compare | Baseline | Alternative | Success criterion |
| --- | --- | --- | --- |
| Normal layer split vs all-card split | Generic `strata` with 2 GPUs and auto layer split | `strata-split-2-sm86` in eligible model | Correct answers, stable VRAM, higher decode throughput for a representative user workload |
| Speculative drafting | MTP off | Stock MTP; optional compatible DFlash | Correct token distribution and net tokens/sec gain after drafter overhead |
| Pipeline windows | `--pipeline-windows 0` | `--pipeline-windows 2` | Lower p95 latency or more tokens/sec **without** extra OOM |
| Independent per-GPU prompt buffers | Default | `STRATA_SPLIT_OWN=auto` | More tokens/sec with acceptable VRAM and consistent quality |
| Async expert tier | Default | `--adapt-async 1` on a compatible ordinary layer split | Faster generation without host paging or request starvation |
| Concurrent requests | 1 | 2, 4 and 8 sessions using model-supported `--parallel` / `--batch` | Measure aggregate throughput **and** per-user p50/p95 latency, reject pathological contention |
| Storage tiers | RAM-resident with no SSD miss | NVMe offload only where necessary | No major latency regressions, no OOM or swap storm, no needless pinned RAM |

**Compatibility limitations:** the all-card split is not a universal
replacement for every model family. The standard runner remains available.
Some DFlash, vision, batch and pipeline combinations are mutually exclusive.
A switch that is best for one model or context length may be slower for
another; retain a per-model benchmark record before changing global defaults.

## Attribution and provenance

All source code added here is based on the **existing upstream** CUDA split
engine or original Compose/transfer wiring. The forks above were investigated
for their architectural decisions, benchmarks and risks; **no unreviewed
third-party fork source files were copied**. Before any future cherry-pick,
compare with the fork's current head and original upstream, check the MIT
license and notices, inspect upstream merges, and isolate the patch with
build, correctness and long-run multi-user tests.
