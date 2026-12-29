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
`wf_kernels.ptx`, and the CUDA à-trous `filter.ptx`, so the runtime only needs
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
  projectors, point and directional sources, finite radii, IES, sky and
  filtered HDR environments. Camera motion, roll and polygonal apertures
  share the CPU sampling tables.
* **Host shading** runs the Linux reference integrator with OptiX as its
  intersection engine. Each worker batches suspended pixel paths, submits
  rays and resumes each path with its own hit. Look for `batched ... rays`
  in the log. This covers hair and grooms, analytic moving ellipsoids,
  material masks, SSS, weave, weathering, panes, nested dielectrics, volume
  boundaries, fog and air, classic thermal plumes, optical exclusion boxes,
  cryo jets and shells, tilt/shift and barrel clipping, light trees, reuse
  and pass reveal. This mode can be slower than CPU on small scenes or with
  many short paths. See [the dispatch conditions](../src/linux/trace/optix/backend.c).
* Both routes support guide, diffuse/specular, matte, sky, transmittance,
  volume and eight light-group EXRs via `BLOODSHOT_AOV_DIR` and
  `BLOODSHOT_AOV`. Full-frame spatial à-trous filtering runs in CUDA on the
  OptiX trace stream (matching the CPU filter and preserving bit-exact beauty
  when pre-filter AOVs are enabled); set `BLOODSHOT_OPTIX_GPU_FILTER=0` to
  force host filtering. On hardware supporting Shader Execution Reordering
  (Ada/Blackwell), indirect bounces reorder via `optixTraverse`/`optixReorder`
  (`BLOODSHOT_OPTIX_SER=0|1|2`, default `2` for bounce depth ≥ 1). Grading,
  photon passes, probe bakes, direct-light seed passes and other auxiliary
  processing stay on the host. The shutter still uses the Linux Vulkan canvas.
  The renderer keeps pipelines, compacted static triangle BLASes, textures,
  environments and the most recent scene resident across frames (with zero-copy
  coherent access on integrated GB10). Celadon uses a fixed sample key, so use
  separate AOV directories when retaining multiple exposures with the same key.
  See the [GB10 performance report](optix-performance.md) for timings and
  profiling.
* **Staged wavefront path tracing (opt-in)** splits multi-bounce device
  shading into traversal-only OptiX passes (`wf_trace.optixir`) and compact
  CUDA shade/compaction/resolve kernels (`wf_kernels.ptx`) over L2-sized 2D
  screen tiles. Enable with `BLOODSHOT_OPTIX_WAVEFRONT=1` (override tile edge
  with `BLOODSHOT_OPTIX_WF_TILE=16..256`; auto-sized to GB10's L2 budget by
  default). Scenes requiring host shading, glass (`ior > 1`), or
  `SphereCloud3D` automatically fall back to the megakernel. Wavefront
  preserves per-pixel Sobol/sample reduction order and byte-identical
  reverse-order replay.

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
with OptiX (on GB10 1080p: ~40 ms `high` / ~25 ms `balanced` on CUDA vs
~730 ms on 20-core Grace CPU). Run `pathtrace_linux_oidn_tests` to verify.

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
