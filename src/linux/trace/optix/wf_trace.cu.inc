// Ultra-slim OptiX traversal-only module for staged wavefront path tracing (V2).
// Depth-0 raygen generates primary rays inline (eliminating wf_generate and initial
// queue writes). Depth >= 1 reads sequentially coalesced compact bounce arrays.
#include <optix.h>
#include <cuda_fp16.h>
#include <float.h>
#include "wf_packet.h"

extern "C" { __constant__ WfTraceParams wf; }

constexpr float WF_PI = 3.14159265358979323846f;
constexpr unsigned wf_miss = ~0u;
constexpr unsigned wf_skipped = ~0u - 3u;

static __device__ float3 wf_xyz(BsCamVec4 a) { return make_float3(a.x, a.y, a.z); }
static __device__ float3 wf_add(float3 a, float3 b) { return make_float3(a.x + b.x, a.y + b.y, a.z + b.z); }
static __device__ float3 wf_sub(float3 a, float3 b) { return make_float3(a.x - b.x, a.y - b.y, a.z - b.z); }
static __device__ float3 wf_mul(float3 a, float b) { return make_float3(a.x * b, a.y * b, a.z * b); }
static __device__ float wf_dot(float3 a, float3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
static __device__ float3 wf_cross(float3 a, float3 b) {
  return make_float3(a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x);
}
static __device__ float3 wf_unit(float3 v) { return wf_mul(v, rsqrtf(fmaxf(1.e-32f, wf_dot(v, v)))); }
static __device__ unsigned wf_hash32(unsigned x) {
  x ^= x >> 16; x *= 0x7feb352du;
  x ^= x >> 15; x *= 0x846ca68bu;
  return x ^ (x >> 16);
}
static __device__ float wf_draw(unsigned seed, unsigned sample, unsigned axis) {
  unsigned key = seed + axis;
  if (wf.white || axis >= 96u)
    return ((wf_hash32(key + sample * 0x9e3779b9u) >> 9) + .5f) * 0x1p-23f;
  unsigned scramble = wf_hash32(key), x = wf.sobol[128u * sample + axis];
  x ^= x * 0x3d20adeau;
  x += scramble;
  x *= (scramble >> 16) | 1u;
  x ^= x * 0x05526c56u; x ^= x * 0x53a22864u;
  return ((__brev(x) >> 9) + .5f) * 0x1p-23f;
}
static __device__ float3 wf_right(float3 f, float roll) {
  float3 r = make_float3(-f.z, 0.f, f.x);
  r = wf_dot(r, r) > 1.e-12f ? wf_unit(r) : make_float3(1.f, 0.f, 0.f);
  float a = roll * (WF_PI / 180.f);
  return roll ? wf_sub(wf_mul(r, cosf(a)), wf_mul(wf_cross(r, f), sinf(a))) : r;
}
static __device__ void wf_primary(unsigned x, unsigned y, unsigned seed, unsigned sample,
                                  float3 &ro, float3 &rd) {
  const BsCamera &c = wf.camera;
  float t = c.closeEye.w ? wf_draw(seed, sample, c.sky.w || c.shutter.x ? 4u : 2u) : 0.f;
  float3 eye = wf_add(wf_xyz(c.eye), wf_mul(wf_sub(wf_xyz(c.closeEye), wf_xyz(c.eye)), t));
  float3 target = wf_add(wf_xyz(c.target), wf_mul(wf_sub(wf_xyz(c.closeTarget), wf_xyz(c.target)), t));
  float3 fwd = wf_unit(wf_sub(target, eye));
  float spin = c.bank.y - c.bank.x;
  float3 r = wf_right(fwd, c.bank.x + t * (spin - 360.f * roundf(spin / 360.f)));
  float3 start = wf_unit(wf_sub(wf_xyz(c.target), wf_xyz(c.eye)));
  if (t > 0.f && fmaxf(fabsf(start.y), fabsf(fwd.y)) > .997f) {
    float3 end = wf_unit(wf_sub(wf_xyz(c.closeTarget), wf_xyz(c.closeEye)));
    float3 q = wf_add(wf_mul(wf_right(start, c.bank.x), 1.f - t), wf_mul(wf_right(end, c.bank.y), t));
    if (wf_dot(q, q) > 1.e-9f) r = wf_unit(wf_sub(q, wf_mul(fwd, wf_dot(q, fwd))));
  }
  float3 up = wf_cross(r, fwd);
  float slope = c.eye.w + (c.closeEye.w - c.eye.w) * t;
  float s = slope / (float)wf.height;
  float jx = wf.jitter_x, jy = wf.jitter_y;
  float3 d = wf_add(fwd, wf_mul(wf_add(wf_mul(r, 2.f * (x + wf_draw(seed, sample, 0u) + jx) - (float)wf.width),
                                       wf_mul(up, (float)wf.height - 2.f * (y + wf_draw(seed, sample, 1u) + jy))), s));
  float radius = c.sky.w + (c.shutter.x - c.sky.w) * t;
  if (!radius) { ro = eye; rd = wf_unit(d); return; }
  float a = wf_draw(seed, sample, 2u), b = wf_draw(seed, sample, 3u), blades = c.bank.z;
  float ang = 2.f * WF_PI * (blades < 3.f ? a : floorf(a * blades) / blades + c.bank.w / 360.f);
  float3 pupil = wf_add(wf_mul(r, cosf(ang)), wf_mul(up, sinf(ang)));
  if (blades >= 3.f) {
    ang += 2.f * WF_PI / blades;
    float3 p2 = wf_add(wf_mul(r, cosf(ang)), wf_mul(up, sinf(ang)));
    pupil = wf_add(pupil, wf_mul(wf_sub(p2, pupil), a * blades - floorf(a * blades)));
  }
  float3 off = wf_mul(pupil, radius * sqrtf(b));
  float focus = c.target.w + (c.closeTarget.w - c.target.w) * t;
  ro = wf_add(eye, off);
  rd = wf_unit(wf_sub(wf_mul(d, focus), off));
}

static __device__ float wf_sat(float x) { return fminf(1.f, fmaxf(0.f, x)); }
static __device__ int wf_wrap(int i, int n, unsigned mode) {
  if ((unsigned)i < (unsigned)n) return i;
  if (mode == 1u) return i < 0 ? 0 : n - 1;
  int period = mode == 2u ? 2 * n : n;
  i %= period;
  if (i < 0) i += period;
  return i >= n ? period - 1 - i : i;
}
static __device__ float wf_coord(float x, unsigned mode) {
  if (fabsf(x) <= 16000.f) return x;
  return mode == 1u ? wf_sat(x) : fmodf(x, 2.f);
}
static __device__ float wf_tex_red(const RtImage &im, unsigned level, int idx) {
  if (im.f16) {
    uint2 raw = reinterpret_cast<const uint2 *>(im.level[level])[idx];
    return __half22float2(*reinterpret_cast<const __half2 *>(&raw.x)).x;
  }
  return reinterpret_cast<const BsCamVec4 *>(im.level[level])[idx].x;
}
static __device__ float wf_map_red(unsigned binding, float2 uv) {
  const RtImage &im = wf.images[rt_image_index(binding, false)];
  unsigned mode = binding >> BS_MAP_BIND_SHIFT;
  if (!isfinite(uv.x) || !isfinite(uv.y)) return wf_tex_red(im, im.levels - 1u, 0);
  uv = make_float2(wf_coord(uv.x, mode % 3u), wf_coord(uv.y, mode / 3u));
  int w = (int)im.width, h = (int)im.height;
  float x = uv.x * w - .5f, y = uv.y * h - .5f;
  int i = (int)floorf(x), j = (int)floorf(y);
  int u = wf_wrap(i, w, mode % 3u), a = wf_wrap(i + 1, w, mode % 3u);
  int v = wf_wrap(j, h, mode / 3u) * w, b = wf_wrap(j + 1, h, mode / 3u) * w;
  float fx = x - i, fy = y - j;
  float r0 = wf_tex_red(im, 0, v + u) + (wf_tex_red(im, 0, v + a) - wf_tex_red(im, 0, v + u)) * fx;
  float r1 = wf_tex_red(im, 0, b + u) + (wf_tex_red(im, 0, b + a) - wf_tex_red(im, 0, b + u)) * fx;
  return r0 + (r1 - r0) * fy;
}

extern "C" __global__ void __miss__wf_nop() {}
extern "C" __global__ void __closesthit__wf_nop() {}
extern "C" __global__ void __miss__wf_sky() { optixSetPayload_0(wf_miss); }
extern "C" __global__ void __closesthit__wf_tri() {
  float2 uv = optixGetTriangleBarycentrics();
  optixSetPayload_0(optixGetInstanceId());
  optixSetPayload_1(optixGetPrimitiveIndex());
  optixSetPayload_2(__float_as_uint(uv.x));
  optixSetPayload_3(__float_as_uint(uv.y));
  optixSetPayload_4(__float_as_uint(optixGetRayTmax()));
}
extern "C" __global__ void __anyhit__wf_cov() {
  unsigned id = optixGetInstanceId(), tri = optixGetPrimitiveIndex();
  const RtDraw &o = wf.draws[id];
  if (!o.maps.alpha) return;
  float2 bary = optixGetTriangleBarycentrics();
  const unsigned *span = wf.spans + 4u * o.mesh;
  const unsigned *ix = wf.indices + span[2] + 3u * tri;
  const float *a = wf.vertices + 8ull * (span[0] + ix[0]);
  const float *b = wf.vertices + 8ull * (span[0] + ix[1]);
  const float *c = wf.vertices + 8ull * (span[0] + ix[2]);
  float2 st = make_float2(a[6] + (b[6] - a[6]) * bary.x + (c[6] - a[6]) * bary.y,
                          a[7] + (b[7] - a[7]) * bary.x + (c[7] - a[7]) * bary.y);
  float alpha = wf_sat(wf_map_red(o.maps.alpha, st));
  if (o.maps.cutoff > 0.f) {
    if (alpha < o.maps.cutoff) optixIgnoreIntersection();
    return;
  }
  float3 p = optixGetWorldRayOrigin(), d = optixGetWorldRayDirection();
  unsigned x = __float_as_uint(p.x) * 0x9e3779b9u ^ __float_as_uint(d.x) * 0x27d4eb2du;
  unsigned y = __float_as_uint(p.y) * 0x85ebca6bu ^ __float_as_uint(d.y) * 0x94d049bbu;
  unsigned z = __float_as_uint(p.z) * 0xc2b2ae35u ^ __float_as_uint(d.z) * 0x369dea0fu;
  unsigned key = optixGetPayload_1() ^ wf_hash32(x ^ y ^ z);
  unsigned bits = wf_hash32(key ^ wf_hash32(id + 0x1cc3u) ^ wf_hash32(tri + 0x2351u));
  if (alpha <= ((bits >> 9) + .5f) * 0x1p-23f) optixIgnoreIntersection();
}

static __device__ void wf_shadow_commit(unsigned idx) {
  unsigned slot = wf.q.sh_slot[idx];
  BsCamVec4 rad = wf.q.sh_rad[idx];
  if (wf.depth == 0u) {
    BsCamVec4 d0 = wf.q.direct0[slot];
    d0.x += rad.x; d0.y += rad.y; d0.z += rad.z;
    wf.q.direct0[slot] = d0;
    if (wf.has_glossy) wf.q.diffuse[slot] = wf.q.sh_diff[idx];
    if (wf.q.cur_res && !wf.sample_base && slot < wf.tw * wf.th) {
      unsigned lp = wf.use_compact ? wf.q.active_lp[slot] : slot;
      unsigned pixel = (wf.tile_y + lp / wf.tw) * wf.width + (wf.tile_x + lp % wf.tw);
      float w = wf.q.cur_res[pixel].w;
      if (w < 0.f) wf.q.cur_res[pixel].w = -w;
    }
  } else {
    BsCamVec4 ind = wf.q.indirect[slot];
    ind.x += rad.x; ind.y += rad.y; ind.z += rad.z;
    wf.q.indirect[slot] = ind;
  }
  if (wf.has_groups) {
    unsigned grp = __float_as_uint(rad.w) & 7u;
    BsCamVec4 *gp = wf.q.path_groups + 8ull * slot;
    gp[grp].x += rad.x; gp[grp].y += rad.y; gp[grp].z += rad.z;
  }
}

extern "C" __global__ void __raygen__wf_d0_rigid() {
  uint3 li = optixGetLaunchIndex();
  unsigned tid = li.x, k = li.y, lp = tid, slot = k * (wf.tw * wf.th) + tid;
  if (wf.use_compact) {
    unsigned na = wf.q.counters[WfCounterActivePix];
    if (tid >= na) return;
    lp = wf.q.active_lp[tid];
    slot = k * na + tid;
  } else if (wf.check_conv && (wf.q.pix[lp].flags & 2u)) {
    wf.q.hit_id[slot] = wf_skipped;
    return;
  }
  unsigned px = wf.tile_x + (lp % wf.tw), py = wf.tile_y + (lp / wf.tw);
  unsigned seed = wf_hash32(py * wf.width + px + (unsigned)wf.camera.temporal.x * 0x9e3779b9u);
  float3 ro, rd;
  wf_primary(px, py, seed, wf.sample_base + k, ro, rd);
  optixTraverse(wf.tree, ro, rd, 0.f, FLT_MAX, 0.f, 1u, OPTIX_RAY_FLAG_DISABLE_ANYHIT, 0, 1, 0);
  if (!optixHitObjectIsHit()) { wf.q.hit_id[slot] = wf_miss; return; }
  float2 uv = optixHitObjectGetTriangleBarycentrics();
  wf.q.hit_id[slot] = optixHitObjectGetInstanceId();
  wf.q.hit_tri[slot] = optixHitObjectGetPrimitiveIndex();
  wf.q.hit_u[slot] = uv.x;
  wf.q.hit_v[slot] = uv.y;
  wf.q.hit_t[slot] = optixHitObjectGetRayTmax();
}

extern "C" __global__ void __raygen__wf_dn_rigid() {
  unsigned tid = optixGetLaunchIndex().x;
  if (tid >= wf.q.counters[WfCounterActive]) return;
  unsigned idx = wf.use_ray_sort ? wf.q.sort_idx[tid] : tid;
  BsCamVec4 ro = wf.q.b_ro[wf.cur_buf][idx], rd = wf.q.b_rd[wf.cur_buf][idx];
  optixTraverse(wf.tree, make_float3(ro.x, ro.y, ro.z), make_float3(rd.x, rd.y, rd.z),
                0.f, FLT_MAX, 0.f, 4u, OPTIX_RAY_FLAG_DISABLE_ANYHIT, 0, 1, 0);
  if (!optixHitObjectIsHit()) { wf.q.hit_id[idx] = wf_miss; return; }
  float2 uv = optixHitObjectGetTriangleBarycentrics();
  wf.q.hit_id[idx] = optixHitObjectGetInstanceId();
  wf.q.hit_tri[idx] = optixHitObjectGetPrimitiveIndex();
  wf.q.hit_u[idx] = uv.x;
  wf.q.hit_v[idx] = uv.y;
  wf.q.hit_t[idx] = optixHitObjectGetRayTmax();
}

extern "C" __global__ void __raygen__wf_shadow_rigid() {
  unsigned idx = optixGetLaunchIndex().x;
  if (idx >= wf.q.counters[WfCounterShadow]) return;
  BsCamVec4 so = wf.q.sh_o[idx], sd = wf.q.sh_d[idx];
  optixTraverse(wf.tree, make_float3(so.x, so.y, so.z), make_float3(sd.x, sd.y, sd.z),
                0.f, so.w * (1.f - 0x1p-18f), 0.f, 2u,
                OPTIX_RAY_FLAG_TERMINATE_ON_FIRST_HIT |
                OPTIX_RAY_FLAG_DISABLE_ANYHIT | OPTIX_RAY_FLAG_DISABLE_CLOSESTHIT, 0, 1, 0);
  if (!optixHitObjectIsHit()) wf_shadow_commit(idx);
}

extern "C" __global__ void __raygen__wf_d0_general() {
  uint3 li = optixGetLaunchIndex();
  unsigned tid = li.x, k = li.y, lp = tid, slot = k * (wf.tw * wf.th) + tid;
  if (wf.use_compact) {
    unsigned na = wf.q.counters[WfCounterActivePix];
    if (tid >= na) return;
    lp = wf.q.active_lp[tid];
    slot = k * na + tid;
  } else if (wf.check_conv && (wf.q.pix[lp].flags & 2u)) {
    wf.q.hit_id[slot] = wf_skipped;
    return;
  }
  unsigned px = wf.tile_x + (lp % wf.tw), py = wf.tile_y + (lp / wf.tw);
  unsigned sample = wf.sample_base + k;
  unsigned seed = wf_hash32(py * wf.width + px + (unsigned)wf.camera.temporal.x * 0x9e3779b9u);
  float3 ro, rd;
  wf_primary(px, py, seed, sample, ro, rd);
  float time = wf_draw(seed, sample, wf.camera.sky.w || wf.camera.shutter.x ? 4u : 2u);
  unsigned id = wf_miss, tri = wf_hash32(seed + sample * 0x85ebca6bu), u = 0u, v = 0u, t = 0u;
  optixTrace(wf.tree, ro, rd, 0.f, FLT_MAX, time, 1u, OPTIX_RAY_FLAG_NONE, 0, 1, 0, id, tri, u, v, t);
  wf.q.hit_id[slot] = id;
  if (id != wf_miss) {
    wf.q.hit_tri[slot] = tri;
    wf.q.hit_u[slot] = __uint_as_float(u);
    wf.q.hit_v[slot] = __uint_as_float(v);
    wf.q.hit_t[slot] = __uint_as_float(t);
  }
}

extern "C" __global__ void __raygen__wf_dn_general() {
  unsigned tid = optixGetLaunchIndex().x;
  if (tid >= wf.q.counters[WfCounterActive]) return;
  unsigned idx = wf.use_ray_sort ? wf.q.sort_idx[tid] : tid;
  BsCamVec4 ro = wf.q.b_ro[wf.cur_buf][idx], rd = wf.q.b_rd[wf.cur_buf][idx];
  unsigned id = wf_miss, tri = wf.q.b_cov[wf.cur_buf][idx], u = 0u, v = 0u, t = 0u;
  optixTrace(wf.tree, make_float3(ro.x, ro.y, ro.z), make_float3(rd.x, rd.y, rd.z),
             0.f, FLT_MAX, ro.w, 4u, OPTIX_RAY_FLAG_NONE, 0, 1, 0, id, tri, u, v, t);
  wf.q.hit_id[idx] = id;
  if (id != wf_miss) {
    wf.q.hit_tri[idx] = tri;
    wf.q.hit_u[idx] = __uint_as_float(u);
    wf.q.hit_v[idx] = __uint_as_float(v);
    wf.q.hit_t[idx] = __uint_as_float(t);
  }
}

extern "C" __global__ void __raygen__wf_shadow_general() {
  unsigned idx = optixGetLaunchIndex().x;
  if (idx >= wf.q.counters[WfCounterShadow]) return;
  BsCamVec4 so = wf.q.sh_o[idx], sd = wf.q.sh_d[idx];
  unsigned id = 0u, cov = wf.q.sh_cov[idx];
  optixTrace(wf.tree, make_float3(so.x, so.y, so.z), make_float3(sd.x, sd.y, sd.z),
             0.f, so.w * (1.f - 0x1p-18f), sd.w, 2u,
             OPTIX_RAY_FLAG_TERMINATE_ON_FIRST_HIT | OPTIX_RAY_FLAG_DISABLE_CLOSESTHIT, 0, 1, 0, id, cov);
  if (id == wf_miss) wf_shadow_commit(idx);
}
