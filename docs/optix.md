# NVIDIA hardware path tracing on Linux

OptiX accelerates the `Scene3D` portion of a film. Verification stays on the
CPU. The ordinary Linux build needs no CUDA headers or NVIDIA driver, and
macOS continues to use MetalRT.

## Build and run

Start with [Linux setup](setup.md#linux-headless), including the Vulkan canvas
and wgpu-native. The optional module was tested on Ubuntu 24.04 arm64 with
Clang 20, the CUDA 13.0 toolkit, OptiX 9.0 headers and NVIDIA driver 580.173.02.
The driver must provide `libcuda.so.1` and `libnvoptix.so.1`.

On the prepared Spark, run `source ~/.local/opt/bloodshot-deps/env.sh` first.
It selects the staged Clang, FFmpeg, wgpu-native and font configuration.
Run the following from the checkout, skipping the clone if the headers are installed.

```sh
mkdir -p "$HOME/.local/opt"
git clone --depth 1 --branch v9.0.0 https://github.com/NVIDIA/optix-dev.git "$HOME/.local/opt/optix-9.0"
./scripts/build-optix.sh
export BLOODSHOT_OPTIX_LIB="$PWD/target/optix/libbloodshot_optix.so"
# Select the NVIDIA Vulkan canvas on the two prepared Sparks.
export VK_DRIVER_FILES=/usr/share/vulkan/icd.d/nvidia_icd.json
./scripts/bloodshot verify copper_relay
./scripts/bloodshot verify celadon
./scripts/bloodshot test --only src/host/tests/pathtrace_linux_optix_tests
BLOODSHOT_GPU_INFO=1 BLOODSHOT_TRACE=optix ./target/celadon --stills target/optix/still --at f60 --json
```

Override `OPTIX_ROOT` (directory containing `include/optix.h`), `CUDA_HOME`
(default `/usr/local/cuda`), `OPTIX_ARCH` (default `compute_89`) or `BLOOD_CC`
(Clang with C23 `#embed`) as needed. Rebuild the module after changing its
sources or shared ABI. It embeds `trace.optixir`, `wf_trace.optixir`,
`wf_kernels.ptx`, the CUDA à-trous `filter.ptx`, and the CUDA post-OIDN
`grade.ptx`, so the runtime only needs
the module and driver in addition to the usual film dependencies. The loader
resolves the absolute path once per process, or searches the system library
path for `libbloodshot_optix.so` if unset.

## Selection and coverage

| `BLOODSHOT_TRACE` | Linux behavior |
| --- | --- |
| unset or `auto` | Try OptiX. If the module is missing, continue with wgpu and its CPU fallback. On OptiX setup or launch failure, retry on CPU. |
| `optix` | Require OptiX. Fail with the reason when unavailable or unsupported. |
| `cpu` | Always use the CPU reference tracer. |
| `wgpu` | Require the existing compute tracer. |

Set `BLOODSHOT_GPU_INFO=1` to check the device, resolution, sample count
and shading mode. Set `BLOODSHOT_TRACE_TIMING=1` to print per-pass times
and the number of acceleration structures rebuilt for each exposure.
The module uses the first visible CUDA device. Both modes
trace primary, continuation and shadow rays with OptiX. Neither requires a
change to the film.

* **Device shading** runs the path loop in CUDA. A smaller program handles
  rigid opaque geometry. The general program adds instance and vertex
  motion, UV maps and mip filtering, painted vertices, alpha cutout and
  stochastic coverage, normal maps, metallic/roughness, anisotropic GGX,
  clearcoat, emission, wetness and glass with absorption, dispersion and
  rough or thin transmission. Lighting includes studio panels, spot
  projectors, point and directional sources, finite radii, SAOH light trees
  (`BLOODSHOT_LIGHT_TREE=auto|1`), IES, sky and filtered HDR environments.
  Camera motion, roll and polygonal apertures share the CPU sampling tables.
* **Host shading** runs the Linux reference integrator with OptiX as its
  intersection engine. Each worker batches suspended pixel paths, submits
  rays and resumes each path with its own hit. Look for `batched ... rays`
  in the log. This covers hair and grooms, analytic moving ellipsoids,
  material masks, SSS, weave, weathering, panes, nested dielectrics, volume
  boundaries, fog and air, classic thermal plumes, optical exclusion boxes,
  cryo jets and shells, tilt/shift and barrel clipping, reuse and pass reveal.
  This mode can be slower than CPU on small scenes or with many short paths.
  See [the dispatch conditions](../src/linux/trace/optix/backend.c).
* Both routes support guide, diffuse/specular, matte, sky, transmittance,
  volume and eight light-group EXRs via `BLOODSHOT_AOV_DIR` and
  `BLOODSHOT_AOV`. Full-frame spatial à-trous filtering runs in CUDA on the
  OptiX trace stream (matching the CPU filter and preserving bit-exact beauty
  when pre-filter AOVs are enabled); set `BLOODSHOT_OPTIX_GPU_FILTER=0` to
  force host filtering. On hardware supporting Shader Execution Reordering
  (Ada/Blackwell), indirect bounces reorder via `optixTraverse`/`optixReorder`
  (`BLOODSHOT_OPTIX_SER=0|1|2`, default `2` for bounce depth ≥ 1). Grading,
  photon passes, probe bakes, direct-light seed passes and other auxiliary
  processing stay on the host. Single-tap pure-3D frames without 2D overlays
  develop and pack BGRA8 directly on the host (skipping Vulkan shutter upload
  and double readback, cutting ~108 MiB RSS while matching the Vulkan shutter
  within `max_err <= 1` / `>= 82 dB` PSNR; set `BLOODSHOT_PURE3D_DIRECT=0` to
  force the Vulkan shutter). Multi-frame `--stills` chunks encode opaque PNGs
  asynchronously on a bounded 2-worker `libpng` pool (`BLOODSHOT_SYNC_PNG=1`
  forces synchronous writes), overlapping PNG encoding with the next frame's
  GPU work while producing byte-identical files.
  The renderer keeps pipelines, compacted static triangle BLASes, textures,
  environments and the most recent scene resident across frames (with zero-copy
  coherent access on integrated GB10). Celadon uses a fixed sample key, so use
  separate AOV directories when retaining multiple exposures with the same key.
  See the [GB10 performance report](optix-performance.md) for timings and
  profiling.
* **Staged wavefront path tracing (opt-in)** splits multi-bounce device
  shading into traversal-only OptiX passes (`wf_trace.optixir`) and compact
  CUDA shade/compaction/resolve kernels (`wf_kernels.ptx`) over L2-sized 2D
  screen tiles with zero register spills on `sm_121`. Enable with
  `BLOODSHOT_OPTIX_WAVEFRONT=1` (override tile edge with
  `BLOODSHOT_OPTIX_WF_TILE=16..256`; auto-sized to GB10's L2 budget by
  default). Scenes requiring host shading, glass (`ior > 1`), or
  `SphereCloud3D` automatically fall back to the megakernel. Wavefront
  preserves per-pixel Sobol/sample reduction order and byte-identical
  reverse-order replay.

## Fast throughput modes (opt-in quality tradeoffs)

Beyond the zero-loss wins above (wavefront spill elimination, managed OIDN
buffers, pure-3D direct grading, and async PNG encoding), three opt-in controls
trade controlled quality for 2×–4.7× total throughput while preserving
deterministic same-backend replay and `--resume` stamp validation:

| Env var | Values | Default | Effect / Tradeoff |
| --- | --- | --- | --- |
| `BLOODSHOT_DENOISE_QUALITY` | `high`, `balanced`, `fast` | `high` | `fast` cuts 1080p GB10 OIDN time ~39 ms → ~18 ms with subtle softening (~42–55 dB vs `high`). |
| `BLOODSHOT_TRACE_SCALE` | `0.25`..`1.0` | `1.0` (unset) | Traces and denoises `Scene3D` at scaled even-aligned resolution (e.g. `0.75` → `1440×810` for 1080p), then upscales the linear HDR plate via anti-ringing Catmull-Rom before grading and native-res 2D UI compositing. Note: AOV EXRs reflect the scaled trace size. |
| `BLOODSHOT_FRAME_INTERP` | `1`, `2` | `1` (unset) | In `--stills`, renders even keyframes (`2k`) and synthesizes odd frames (`2k+1`) deterministically from `(2k, 2k+2)` via hierarchical bidirectional block-matching optical flow with occlusion blending. Forward and reverse `--at` orders are byte-identical (`cmp`). Fast camera motion/rotations can soften fine detail on odd frames. |
| `BLOODSHOT_FRAME_INTERP_CUT` | `0.0`..`1.0` | `0.14` | Normalized luma MAD threshold above which an odd frame automatically falls back to rendering the true frame (`0` disables cut fallback). |

Recommended starting points on DGX Spark GB10 (all with
`BLOODSHOT_TRACE=optix BLOODSHOT_OPTIX_WAVEFRONT=1 BLOODSHOT_DENOISE=oidn`):

* **Lossless fast default:** `BLOODSHOT_SPP=24` (~1.3–1.5× faster than prior
  `main`, ~180–200 MiB lower RSS, `>= 82 dB` parity).
* **Balanced high-speed (no temporal artifacts):**
  `BLOODSHOT_SPP=24 BLOODSHOT_DENOISE_QUALITY=fast BLOODSHOT_TRACE_SCALE=0.75`
  (~2.3–2.6× faster on Celadon/Raid/Vesper, crisp native-res 2D UI).
* **Maximum speed (smooth 60 fps motion):** add `BLOODSHOT_FRAME_INTERP=2`
  (~4.2–4.7× faster total incl. PNG encode; byte-exact reverse replay).

### Experimental OptiX controls (opt-in)

Additional opt-in environment controls expose experimental GB10 wavefront and
megakernel techniques while leaving defaults unchanged:

| Env var | Values | Default | Determinism / Notes |
| --- | --- | --- | --- |
| `BLOODSHOT_OPTIX_WF_STREAMS` | `auto`, `1`..`4` | `auto` | Runs 2–4 wavefront tile arenas concurrently across CUDA streams. `auto` selects `2` on rigid scenes (capping tile edge to `64` for L2 fit) and `4` on general/textured scenes. **Byte-identical** across stream counts. |
| `BLOODSHOT_OPTIX_RIS` | `0`, `2`..`16` | `0` | Non-temporal single-frame Resampled Importance Sampling (RIS) for direct light at primary hits in wavefront mode (evaluates `M` candidate light samples against the shading point's exact BSDF before tracing 1 shadow ray). Zero cross-frame state, **single-frame deterministic**, unbiased. |
| `BLOODSHOT_OPTIX_WF_SORT` | `0`..`4` | `0` | Wavefront ray/hit bucketing (`1` hits all depths, `2` rays, `3` both, `4` hits at heavy indirect depths 1–2 only). **Byte-identical** with `0`. |
| `BLOODSHOT_OPTIX_WF_WARP_ALLOC` | `0`, `1` | `0` | Barrier-free warp-ballot queue compaction (`__ballot_sync`) instead of block-shared compaction. **Byte-identical** with `0`. |
| `BLOODSHOT_OPTIX_HW_TEX` | `0`, `1` | `0` | Hardware `CUtexObject` 16× anisotropic `tex2DGrad` filtering for power-of-two wrapped textures (software fallback otherwise). Single-frame deterministic; ~0.9998 SSIM vs software EWA. |
| `BLOODSHOT_OPTIX_SER` / `BLOODSHOT_OPTIX_SER_FREQ` | `0`..`3` / `1`..`8` | `2` / `1` | Megakernel (`WAVEFRONT=0`) SER policy: `3` adds material-class coherence hints and reorders every `FREQ`-th bounce (e.g. `SER=3 SER_FREQ=2`). |
| `BLOODSHOT_OPTIX_ADAPTIVE_COMPACT` / `BLOODSHOT_OPTIX_COMPACT_TOL` / `BLOODSHOT_OPTIX_PILOT_SPP` | `0`, `1` / float / `4`..`32` | `0` / `0.06` / `4` | 2-pass compacting adaptive sparse wavefront (pilot pass → compact unconverged pixels → Pass-2 refinement). **Single-frame deterministic** (reverse-order byte-exact). |
| `BLOODSHOT_OPTIX_GPU_VOLUMES` | `0`, `1` | `0` | Native GPU volumetric transport (`Vol3D`/`Medium3D` analytic OBB 8³-brick DDA with 3D `CUtexObject`, `Fog` fBm + sun inscatter, `Air3D` + GPU half-res bilateral god-rays, and classic `Plume3D` fire/soot). Preserves host fallback for refractive/non-box media, panes, cryo, and mists. **Single-frame deterministic** (reverse-order byte-exact; ~50–56 dB vs CPU reference). |
| `BLOODSHOT_OPTIX_VOL_TEX` / `BLOODSHOT_OPTIX_VOL_REGS` | `0`, `1` / `0`..`255` | `1` / `192` | Toggle hardware 3D `CUtexObject` trilinear volume sampling (`1` default) and `gpu.volume` OptiX module register budget (`192` optimal on GB10). |
| `BLOODSHOT_OPTIX_GPU_GRADE` | `0`, `1` | `0` | Runs post-OIDN Catmull-Rom HDR upscale, glow/Dual-Kawase bloom, aperture diffraction blades, AgX/OCIO develop, and sRGB + grain + triangular dither → BGRA8 on CUDA (direct zero-copy on GB10; falls back cleanly for stellar flares and print optics). **Single-frame deterministic**. |
| `BLOODSHOT_OPTIX_GPU_OIDN` | `0`, `1` | `1` | Runs OIDN pre-denoise 3×3 MAD firefly clamp/pack and post-denoise unpack + fused HDR resolve directly on CUDA on GB10 unified memory (eliminating CPU cacheline bounces; falls back cleanly to CPU rows when unset/unsupported). **Single-frame deterministic**. |
| `BLOODSHOT_OPTIX_DOME_DEV` | `0`, `1` | `0` | Forces explicit `cuMemAlloc` device copies of HDRI sky/CDF buffers even when `gpu.direct` unified memory is available. |
| `BLOODSHOT_OPTIX_RESTIR` / `BLOODSHOT_OPTIX_RESTIR_M` | `0`, `1` / `4`..`24` | `0` / `8` | Wavefront ReSTIR-DI v2: stratified RIS + decorrelated spatiotemporal reservoir reuse with exact Pairwise MIS, roughness/specular M-capping, automatic camera-cut and non-contiguous tick reset, and inline `2×M` disocclusion/cut RIS boost. Use `BLOODSHOT_OPTIX_RESTIR_CUTS` for explicit cut frame indices and `BLOODSHOT_OPTIX_WARMUP=0..4` in `--stills` for cut-aware deterministic in-memory history warm-up across contiguous chunks and resumes. |
| `BLOODSHOT_OPTIX_TEMPORAL` / `BLOODSHOT_OPTIX_TAAU` | `0`, `1` | `0` | Analytic 3D motion-vector linear HDR temporal accumulation before OIDN (3×3 variance clipping + glossy alpha boost; `TAAU=1` adds Halton(2,3) camera jitter). Sequential-order deterministic. |
| `BLOODSHOT_OPTIX_GUIDE` | `0`, `1` | `0` | Double-buffered 3D spatial-hash 8-octant directional path guide (50/50 exact 1-sample MIS with BSDF). Sequential-order deterministic. |
| `BLOODSHOT_RENDERER_REV` / `BLOODSHOT_PACKAGE_SHA` | string | unset | Optional provenance stamps recorded in `--resume` metadata (`.resume.json` / `meta.json`) so resumed runs refuse to mix frames from different renderer revisions or asset packages. |

## Open Image Denoise on Linux

Set `BLOODSHOT_DENOISE=oidn` to replace the spatial à-trous passes with
Intel Open Image Denoise (OIDN) using primary albedo and normal guides
(when unset, the existing à-trous default is unchanged; OIDN never stacks
with à-trous, and skips allocating split diffuse/glossy plates when AOVs and
temporal history are off). The loader uses `dlopen` at runtime, so normal
Linux builds need no OIDN headers or link dependencies.

| Env var | Values | Default |
| --- | --- | --- |
| `BLOODSHOT_DENOISE` | `oidn` or `atrous` | `atrous` (unset) |
| `BLOODSHOT_OIDN_LIB` | Path to `libOpenImageDenoise.so*` | auto-search (see below) |
| `BLOODSHOT_OIDN_DEVICE` | `auto`, `cuda`, `cpu` | `auto` (prefers CUDA Driver API, falls back to CPU) |
| `BLOODSHOT_DENOISE_AUX` | `auto`, `clean`, `prefilter`, `noisy` | `auto` (`prefilter` with lit media, else `clean`) |
| `BLOODSHOT_DENOISE_QUALITY` | `high`, `balanced`, `fast` | `high` |
| `BLOODSHOT_DENOISE_F32` | `0`, `1` | `0` (FP16 buffers) |

Auto-discovery checks `~/.local/opt/oidn/lib/libOpenImageDenoise.so.2`,
`~/.local/opt/oidn/lib/libOpenImageDenoise.so`,
`~/.local/opt/oidn-2.5.1/lib/libOpenImageDenoise.so.2`,
`/usr/local/lib/libOpenImageDenoise.so.2`,
`/usr/lib/{aarch64,x86_64}-linux-gnu/libOpenImageDenoise.so.2`, and
`libOpenImageDenoise.so.2` via the dynamic linker.

On DGX Spark (Ubuntu 24.04 aarch64, CUDA 13.0, GB10 `sm_121`), OIDN 2.5.1
was built from `oidn-2.5.1.src.tar.gz` with Intel ISPC 1.30.0 (`aarch64`),
`libtbb-dev`, and `ninja-build`, adding `121` to the SM lists in
`devices/cuda/CMakeLists.txt` and configuring:

```sh
cmake -S oidn-2.5.1 -B build -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_INSTALL_PREFIX="$HOME/.local/opt/oidn-2.5.1" \
  -DISPC_EXECUTABLE="$ISPC_1_30_BIN/ispc" \
  -DOIDN_DEVICE_CPU=ON -DOIDN_DEVICE_CUDA=ON \
  -DOIDN_DEVICE_CUDA_API=Driver -DOIDN_APPS=ON
cmake --build build -j && cmake --install build
ln -sfn "$HOME/.local/opt/oidn-2.5.1" "$HOME/.local/opt/oidn"
```

Using `-DOIDN_DEVICE_CUDA_API=Driver` shares the primary CUDA context cleanly
with OptiX. When CUDA reports `managedMemorySupported` (such as GB10 unified
memory), the Linux OIDN loader allocates `OIDN_STORAGE_MANAGED` buffers
directly, avoiding ~49 MiB of duplicate host staging buffers and eliminating
per-frame upload/readback copies (~39 ms `high` / ~18 ms `fast` at 1080p on
GB10 CUDA vs ~730 ms on 20-core Grace CPU). Run `pathtrace_linux_oidn_tests`
to verify.

### Reproducibility and limits

Pin the backend, module and driver for resumable renders. The resume stamp
tracks `BLOODSHOT_TRACE`, but cannot detect changes to a system library,
driver or visible device. Per-pixel sample keys and explicit shutter history
determine each frame. Floating-point arithmetic and exact coplanar hit ties
can differ across backends. Verify the same backend by rendering the same
frames in reverse order and comparing the PNGs with `cmp`.

Linux still lacks the Metal Aether solver and its advanced plume modes,
multiple independent plume domains, solid fluid obstacles, impact,
liquid and steam/exhaust simulation. The classic single-domain solver
differs in feathering, clipping, HDR scaling and volume guides. Solar caustics use visible receivers and
the Linux photon limit of 8,388,608 per light. Metal's world-space cache
for indirect and submerged receivers is absent. Existing Linux restrictions
on temporal reuse with deformed meshes or grooms still apply. Default
filtering uses the Linux spatial à-trous implementation; optional Open Image
Denoise (`BLOODSHOT_DENOISE=oidn`) runs on CUDA or CPU when installed. There
is no OptiX AI denoiser or multi-GPU scheduling. Forced OptiX reports errors
for invalid packets or driver failures.

## Celadon on DGX Spark

```sh
for mode in cpu optix; do
  BLOODSHOT_TRACE="$mode" ./target/celadon --stills "target/optix/bench-$mode" \
    --at f60,f61,f62,f63,f64,f65 --json > "target/optix/bench-$mode.json"
done
./scripts/measure compare target/optix/bench-cpu/f60.png target/optix/bench-optix/f60.png --json
```

The stock film uses 1920×1080, 48 samples per pixel, five bounces, three
denoise passes and 19,110 triangles. Compare `pictures[].read_ns` from the
same executable on one GB10. This includes scene evaluation, tracing, the
filter, grade and readback. Opening the reader and encoding PNGs are separate.
