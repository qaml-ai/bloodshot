# Celadon on two DGX Sparks

Measured on Ubuntu 24.04 arm64, GB10, driver 580.173.02, CUDA 13.0 and
OptiX 9.0. The [build instructions](optix.md) use the same film executable
for CPU and OptiX. Celadon uses 1920×1080, 48 spp, five bounces, 19,110
triangles and three denoise passes. All measurements use stock film settings.

## Frame latency

A fresh process rendered 12 frames per unit, even frames 60–82 on the
gateway and odd frames 61–83 on the peer. First and median subsequent
`pictures[].read_ns` include tracing, filtering, grading and readback.
Reader open and PNG encoding are measured separately.

| Build | Gateway first / warm | Peer first / warm |
| --- | ---: | ---: |
| Original OptiX (`66c1124`) | 2,687 / 1,556 ms | 2,607 / 1,523 ms |
| Optimized (`97d020a`) | 1,432 / 959 ms | 1,414 / 950 ms |

On the gateway CPU, frames 60–65 took 8,928 ms first and 8,852 ms warm.
The optimized trace including filtering and readback is **9.2× faster**
than the CPU. The original six-frame OptiX run measured 1,502 ms warm.
The intermediate build with expanded material support (`8d1b64c`) took
2,564 ms. The optimized build keeps that shader and raises its register
budget to 192. CUDA events on a separate run measured 786 ms inside the
launch. The optimized PNGs matched the expanded build byte for byte.
A new process also spent about 340 ms opening the reader. On the gateway
the first PNG was ready after about 2.13 s including open and encode.
A first launch can cost more when the driver needs to compile the
program. One uncached run on the peer took 4,921 ms for the first read.

### Where the time went

Mean milliseconds after the first frame on the gateway. The original
instrumented run used 60–65, the optimized run used the even frames above.
The rows omit small host costs and do not include pipeline initialization.

| Pass | Original | Optimized |
| --- | ---: | ---: |
| Upload and allocation | 7.96 | 0.10 |
| Geometry and acceleration structures | 1.41 | 0.04 |
| OptiX launch through synchronization | 1,317.64 | 788.06 |
| CUDA output transfer | 3.39 | 0 |
| Spatial à-trous filter | 175.57 | 143.16 |
| Resolve | 2.34 | 2.35 |
| Grade | 20.17 | 17.21 |
| Vulkan shutter readback | 0.94 | 2.33 |
| PNG encode and write | 326 | 330 |

Celadon uses device shading. Advanced scenes using batched intersections
report host shading and ray queries together. These numbers do not predict
their speed. CPU filtering starts once all guides are visible. The renderer
uses one full-frame launch and keeps sample reduction order fixed.

The module owns one scene under its request lock. Exact packed geometry
bytes key the mesh cache. Changes to transforms, masks, motion or clouds
invalidate the instance hierarchy. Cameras and shader inputs refresh each
frame. The first Celadon frame built four BLASes and one TLAS. The next
eleven built none. Builds and tracing have separate CUDA streams with a
completion event. Frame uploads can overlap the build. Timing mode waits
at the build boundary to measure it independently.

On integrated devices with pageable host access through CPU page tables,
OptiX writes directly into the film's output planes. Other devices keep
explicit transfers. The shutter uses two reusable staging buffers to check
independent copies of the packed output. An inconsistent transfer is retried
before publication. Persistent disagreement fails the frame.

## Farm throughput

The two hosts started together and wrote disjoint frame numbers to local
storage. Throughput is total frames divided by the interval from the
earliest start to the latest exit, including reader open, first frame,
PNG encoding and process exit. Workers started 450 ms apart.

| Workers per Spark | Frames | Original | Optimized | Frames/s before → after |
| --- | ---: | ---: | ---: | ---: |
| 1 | 60–83 | 24.38 s | 16.61 s | 0.98 → 1.45 |
| 2 | 60–107 | 39.33 s | 25.35 s | 1.22 → 1.89 |

**Use two workers per Spark for Celadon.** A third worker per Spark
took 30.60 s for the same 48 PNGs (1.57 frames/s). All three-worker
outputs matched the two-worker run.

Utilization measures time busy. It cannot establish SM occupancy.
With one worker the faster trace left more of the interval in filtering
and PNG export. With two workers, one process can trace while the other
finishes a frame. Each process holds its own caches.

| Spark and workers | Original mean busy / W | Optimized mean / peak busy | Optimized mean / peak power |
| --- | ---: | ---: | ---: |
| Gateway, one | 63% / 33.9 W | 55% / 96% | 39.6 / 50.8 W |
| Peer, one | 67% / 33.7 W | 56% / 96% | 39.3 / 50.5 W |
| Gateway, two | 91% / 46.4 W | 88% / 96% | 50.4 / 59.7 W |
| Peer, two | 90% / 46.3 W | 85% / 96% | 50.9 / 58.5 W |

The 100 ms samples cover the whole job. The original build already kept
the GPU busy for much of each frame. The main gain came from reducing
kernel time. The extra worker overlaps the remaining host work with tracing.

### Replay

Both Sparks reproduced all 48 two-worker PNGs byte for byte. Each ran
frames 83–60 with timing enabled and 107–84 without it. The one-worker
run matched for all 24 shared frames. The peer retried two inconsistent
shutter transfers during the two-worker run and four during timed replay.
The earlier frame 65 discrepancy was consistent with stale lines from the
previous frame. Two reads of the same immutable Vulkan output could differ
even with identical input to the canvas. The checks above compare final PNG
bytes without tolerances. The CPU and GPU use different arithmetic. Their
frame 60 comparison measured SSIM 0.998558 and PSNR 53.99 dB.

The shader changes between the original and expanded feature sets have a
separate, reproducible effect. Relative to `66c1124`, frames 60–65 differed
by one 8-bit level in 176 channels total. All six match `8d1b64c` exactly.
Four archived CPU frames (60–63) also matched the current CPU output.
Hiding CUDA on the peer reproduced the gateway's forced-CPU frame 60.
Enabling all 19 EXRs preserved the beauty PNGs at frames 60 and 65,
and the 19 files for frame 65 matched between a single and a multi-frame
process.

The cache test changes the camera, width, material, instance transform and
vertex data, checks the build counts, then checks the replayed linear image
bit for bit. The readback test alternates bright and dark frames at a
non-aligned width. Both run with the module configured as in [setup](optix.md).

### Reproduce

After [setup](optix.md), run the following on both hosts. Set `first=61`
on the peer. Use separate directories for independent workers. The
single-worker benchmark uses a stride of two and stops at frame 83.

```bash
first=60
export BLOODSHOT_TRACE=optix BLOODSHOT_GPU_INFO=1 BLOODSHOT_TRACE_TIMING=1
nvidia-smi --query-gpu=timestamp,utilization.gpu,power.draw,clocks.sm \
  --format=csv,noheader,nounits -lms 100 >target/optix/smi.csv &
monitor=$!
for worker in 0 1; do
  frames=$(seq -f 'f%g' "$((first + 2 * worker))" 4 107 | paste -sd,)
  ./target/celadon --stills "target/optix/worker-$worker" --at "$frames" --json \
    >"target/optix/worker-$worker.json" 2>"target/optix/worker-$worker.log" &
  jobs[$worker]=$!
  if [ "$worker" = 0 ]; then sleep .45; fi
done
wait "${jobs[0]}" && wait "${jobs[1]}"
kill "$monitor"
```
