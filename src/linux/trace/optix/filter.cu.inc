// CUDA edge-aware spatial à-trous filter matching ../filter.c.
// Runs directly on the OptiX trace stream when pre-filter AOVs are inactive,
// avoiding the ~145 ms host spatial filter pass on high-resolution renders.
#include <math.h>
#include <stdint.h>
#include "packet.h"

static __device__ __forceinline__ float sq(float x) { return x * x; }
static __device__ __forceinline__ float hi(float a, float b) { return fmaxf(a, b); }
static __device__ __forceinline__ float lo(float a, float b) { return fminf(a, b); }
static __device__ __forceinline__ float sat(float x) { return fminf(1.f, fmaxf(0.f, x)); }
static __device__ __forceinline__ float smooth_f(float a, float b, float x) {
  float t = sat((x - a) / (b - a));
  return t * t * (3.f - 2.f * t);
}
static __device__ __forceinline__ float3 f3(BsCamVec4 a) { return make_float3(a.x, a.y, a.z); }
static __device__ __forceinline__ float4 f4(BsCamVec4 a) { return make_float4(a.x, a.y, a.z, a.w); }
static __device__ __forceinline__ BsCamVec4 b4(float4 a) { return {a.x, a.y, a.z, a.w}; }
static __device__ __forceinline__ float3 add3(float3 a, float3 b) { return make_float3(a.x + b.x, a.y + b.y, a.z + b.z); }
static __device__ __forceinline__ float3 sub3(float3 a, float3 b) { return make_float3(a.x - b.x, a.y - b.y, a.z - b.z); }
static __device__ __forceinline__ float3 mul3(float3 a, float3 b) { return make_float3(a.x * b.x, a.y * b.y, a.z * b.z); }
static __device__ __forceinline__ float3 scale3(float3 a, float s) { return make_float3(a.x * s, a.y * s, a.z * s); }
static __device__ __forceinline__ float3 div3(float3 a, float3 b) { return make_float3(a.x / b.x, a.y / b.y, a.z / b.z); }
static __device__ __forceinline__ float3 mix3(float3 a, float3 b, float t) {
  return make_float3(a.x + (b.x - a.x) * t, a.y + (b.y - a.y) * t, a.z + (b.z - a.z) * t);
}
static __device__ __forceinline__ float3 vmax3(float3 a, float3 b) {
  return make_float3(fmaxf(a.x, b.x), fmaxf(a.y, b.y), fmaxf(a.z, b.z));
}
static __device__ __forceinline__ float dot3(float3 a, float3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
static __device__ __forceinline__ float lum3(float3 c) { return 0.2126f * c.x + 0.7152f * c.y + 0.0722f * c.z; }
static __device__ __forceinline__ bool finite3(float3 v) { return isfinite(v.x) && isfinite(v.y) && isfinite(v.z); }

static __device__ __forceinline__ float4 exposed_at(const RtFilterParams &p, unsigned idx) {
  float4 a = f4(p.from[idx]);
  if (!p.gfrom) return a;
  float4 g = f4(p.gfrom[idx]);
  return make_float4(a.x + g.x, a.y + g.y, a.z + g.z, a.w + g.w);
}

static __device__ __forceinline__ float protect_c(float4 center, bool edge, float rough, float budget) {
  float3 c3 = make_float3(center.x, center.y, center.z);
  float power = dot3(c3, c3) * (1.f / 3.f);
  float cv2 = (center.w + sq(0.28f)) / (power + 1.e-5f);
  float signal = sat(1.f - 2.f * cv2);
  float keep = edge ? sq(sat(1.f - 6.f * cv2))
                    : rough < 0.f ? hi(0.56f * sat(4.f * power), 0.8f * signal)
                                  : 0.375f * sq(signal);
  return keep * sat((budget - 1.f) * (1.f / 3.f));
}

static __device__ __forceinline__ float4 finish_lobe(float4 center, float3 sum, float3 tint,
                                                     float mass, float variance, float self,
                                                     bool no_hist, bool edge, float coverage,
                                                     float rough, float budget) {
  if (!(mass > 0.f) || !finite3(sum) || !isfinite(variance)) return center;
  float inv_m = 1.f / mass;
  float3 result = scale3(mul3(sum, tint), inv_m);
  variance *= inv_m * inv_m;
  if (no_hist) {
    float trust = protect_c(center, edge, rough, budget);
    float flt = (edge ? coverage : 1.f) * (1.f - trust);
    if (flt < 1.f) {
      float3 c3 = make_float3(center.x, center.y, center.z);
      result = mix3(c3, result, flt);
      float raw = 1.f - flt;
      variance = sq(flt) * variance + raw * (raw + 2.f * flt * self * inv_m) * center.w;
    }
  }
  if (!finite3(result) || !isfinite(variance)) return center;
  return make_float4(result.x, result.y, result.z, variance);
}

static __device__ __forceinline__ float patch_win_sh(const float4 s_exp[22][22],
                                                     const float s_l2[22][22],
                                                     int lx, int ly, int ox, int oy) {
  float delta = 0.f, light = 0.f;
  for (int y = -1; y <= 1; y++) {
    for (int x = -1; x <= 1; x++) {
      if (!x && !y) continue;
      float4 p = s_exp[ly + y][lx + x];
      float4 q = s_exp[ly + y + oy][lx + x + ox];
      float dx = p.x - q.x, dy = p.y - q.y, dz = p.z - q.z;
      delta += hi(0.f, dx * dx + dy * dy + dz * dz - 3.f * (p.w + q.w));
      light += s_l2[ly + y][lx + x] + s_l2[ly + y + oy][lx + x + ox];
    }
  }
  return 1.f / (1.f + sq(delta / (24.f * sq(0.14f) + 0.14f * light)));
}

extern "C" __global__ __launch_bounds__(256) void pt_optix_filter_pass(RtFilterParams p) {
  __shared__ float4 s_exp[22][22];
  __shared__ float s_l2[22][22];

  const int x = (int)(blockIdx.x * blockDim.x + threadIdx.x);
  const int y = (int)(blockIdx.y * blockDim.y + threadIdx.y);
  const int width = (int)p.width, height = (int)p.height;
  const bool in_bounds = x < width && y < height;
  const unsigned idx = in_bounds ? (unsigned)y * p.width + (unsigned)x : 0u;

  bool edge = false;
  float cov_scale = 1.f;
  RtGuide g = {};
  if (in_bounds) {
    const RtGuide *gp = p.guide + idx;
    g.normal = gp->normal;
    g.tint = gp->tint;
    g.z = gp->z;
    g.rough = gp->rough;
    g.second = gp->second;
    g.id = gp->id;
    if (g.id == 0xFFFFFFFEu) {
      edge = true;
    } else if (p.pupil > 0.f && g.id != 0xFFFFFFFFu) {
      float blur = smooth_f(0.45f, 2.4f, p.pupil * fabsf(1.f / hi(0.0001f, g.z) - p.inv_focus));
      if (blur > 0.f) {
        edge = true;
        cov_scale = blur;
      }
    }
  }
  const bool no_hist = p.no_hist != 0u;
  const float coverage = (no_hist && p.last) ? sat(p.coverage_filter) * cov_scale : 0.f;
  const bool ring = in_bounds && edge && coverage > 0.f &&
                    x >= 3 && x + 3 < width && y >= 3 && y + 3 < height;

  if (__syncthreads_or(ring)) {
    const int bx = (int)(blockIdx.x * blockDim.x) - 3;
    const int by = (int)(blockIdx.y * blockDim.y) - 3;
    const int tid = (int)(threadIdx.y * blockDim.x + threadIdx.x);
    for (int k = tid; k < 22 * 22; k += 256) {
      int ty = k / 22, tx = k % 22;
      int gx = bx + tx, gy = by + ty;
      if (gx < 0) gx = 0; else if (gx >= width) gx = width - 1;
      if (gy < 0) gy = 0; else if (gy >= height) gy = height - 1;
      float4 v = exposed_at(p, (unsigned)gy * p.width + (unsigned)gx);
      s_exp[ty][tx] = v;
      s_l2[ty][tx] = v.x * v.x + v.y * v.y + v.z * v.z;
    }
    __syncthreads();
  }
  if (!in_bounds) return;

  const bool split = p.gfrom != nullptr;
  if ((edge && !(coverage > 0.f)) || (g.rough < 0.f && p.pass >= 2u && !(coverage > 0.f))) {
    if (split) {
      if (p.last) p.to[idx] = b4(exposed_at(p, idx));
      else { p.to[idx] = p.from[idx]; p.gto[idx] = p.gfrom[idx]; }
    } else {
      p.to[idx] = p.from[idx];
    }
    return;
  }

  const bool dual = split && !edge;
  const int step = 1 << p.pass;
  const int stride = edge ? 1 : step;
  const float4 center = edge ? exposed_at(p, idx) : f4(p.from[idx]);
  const float4 gcenter = dual ? f4(p.gfrom[idx]) : make_float4(0.f, 0.f, 0.f, 0.f);
  const float3 center3 = make_float3(center.x, center.y, center.z);
  const float3 gcenter3 = make_float3(gcenter.x, gcenter.y, gcenter.z);
  const float3 g_tint = f3(g.tint);
  const float3 g_norm = f3(g.normal);
  const float3 gt = edge ? make_float3(1.f, 1.f, 1.f) : vmax3(g_tint, make_float3(1.e-4f, 1.e-4f, 1.e-4f));
  const float3 ref = edge ? center3 : div3(center3, gt);
  const float clum = lum3(center3), cw = hi(0.f, center.w);
  const float gclum = dual ? lum3(gcenter3) : 0.f, gcw = dual ? hi(0.f, gcenter.w) : 0.f;
  const float cscale = edge ? 1.f : hi(0.01f, lum3(g_tint));
  const float cscale2 = cscale * cscale;
  const bool gloss_cap = no_hist && g.rough < 0.f;
  const float cap_reach = gloss_cap ? 0.08f + 2.f * clum + sqrtf(cw) : 0.f;
  const float gcap_reach = dual && gloss_cap ? 0.08f + 2.f * gclum + sqrtf(gcw) : 0.f;
  const float ring_v0 = ring ? sq(0.16f + 0.18f * clum) : 0.f;
  const float inv_phi_n2 = 1.f / sq(p.phi_n);
  const float phi_z_step = p.phi_z * (float)step;
  const bool lobe_ok = !edge && !p.wide && g.rough >= 0.f && g.rough < 0.5f;
  const float d2_unit = lobe_ok ? sq((float)step * 2.f * p.slope * g.z / (float)height) : 0.f;
  const float r4 = lobe_ok ? sq(sq(g.rough)) : 0.f;
  const int lx = (int)threadIdx.x + 3, ly = (int)threadIdx.y + 3;

  float3 sum = make_float3(0.f, 0.f, 0.f), gsum = make_float3(0.f, 0.f, 0.f);
  float mass = 0.f, variance = 0.f, self = 0.f;
  float gmass = 0.f, gvar = 0.f, gself = 0.f;
  const float kw[5] = {1.f, 4.f, 6.f, 4.f, 1.f};
  const bool inner = x >= 2 * stride && x + 2 * stride < width &&
                     y >= 2 * stride && y + 2 * stride < height;

  for (int j = -2; j <= 2; j++) {
    int b = y + j * stride;
    if (!inner && (b < 0 || b >= height)) continue;
    float kj = kw[j + 2];
    unsigned row_off = (unsigned)b * p.width;
    for (int i = -2; i <= 2; i++) {
      int a = x + i * stride;
      if (!inner && (a < 0 || a >= width)) continue;
      unsigned q = row_off + (unsigned)a;
      const RtGuide *hp = p.guide + q;
      if (!edge && g.id != __ldg(&hp->id)) continue;
      float4 tap = ring ? s_exp[ly + j][lx + i] : edge ? exposed_at(p, q) : f4(p.from[q]);
      float3 tap3 = make_float3(tap.x, tap.y, tap.z);
      float k = kw[i + 2] * kj;
      float3 value = tap3;
      float lobe_w = 1.f;
      if (!edge) {
        if (lobe_ok) {
          float hsec = __ldg(&hp->second);
          float sec = g.second > 0.f ? (hsec > 0.f ? lo(g.second, hsec) : g.second) : hsec;
          if (sec > 0.f) {
            float d2 = (float)(i * i + j * j) * d2_unit, c2 = sq(sec) * r4;
            if (d2 > 19.f * c2) {
              if (!dual) continue;
              lobe_w = 0.f;
            } else {
              float lobe = 1.f + d2 / hi(1.e-12f, c2);
              lobe_w = 1.f / sq(lobe);
              if (!dual) k *= lobe_w;
            }
          }
        }
        float4 hn4 = __ldg(reinterpret_cast<const float4 *>(&hp->normal));
        float4 ht4 = __ldg(reinterpret_cast<const float4 *>(&hp->tint));
        float hz = __ldg(&hp->z), hr = __ldg(&hp->rough);
        float3 dn = sub3(g_norm, make_float3(hn4.x, hn4.y, hn4.z));
        float3 ht = make_float3(ht4.x, ht4.y, ht4.z);
        float3 da = sub3(g_tint, ht);
        float dz = fabsf(g.z - hz) / hi(0.0001f, phi_z_step * lo(g.z, hz));
        k *= exp2f(-dot3(dn, dn) * inv_phi_n2 - dz - 5.f * dot3(da, da) - 3.f * fabsf(g.rough - hr));
        value = div3(value, vmax3(ht, make_float3(1.e-4f, 1.e-4f, 1.e-4f)));
      }
      if (finite3(tap3) && isfinite(tap.w)) {
        float kd = k;
        if (ring) {
          if (idx != q) {
            float3 d = sub3(tap3, center3);
            float v = ring_v0 + 9.f * hi(0.f, center.w + tap.w);
            float excess = hi(0.f, dot3(d, d) / (3.f * v) - 1.f);
            kd *= patch_win_sh(s_exp, s_l2, lx, ly, i, j) / (1.f + sq(excess));
          }
        } else {
          float noise = sqrtf(hi(0.f, tap.w) + cw);
          float3 dv = sub3(value, ref);
          float contrast2 = dot3(dv, dv) * (1.f / 3.f) * cscale2;
          float guide_l = hi(0.f, 0.5f * (clum + lum3(tap3)));
          float reach = 0.012f + 0.08f * guide_l + 2.35f * noise;
          if (edge) reach += 0.18f;
          else if (!dual && gloss_cap) reach = lo(reach, cap_reach);
          kd *= 1.f / (1.f + contrast2 / (reach * reach));
        }
        if (kd > 0.f) {
          if (idx == q) self = kd;
          sum = add3(sum, scale3(value, kd));
          mass += kd;
          variance += tap.w * kd * kd;
        }
      }
      if (dual && lobe_w > 0.f) {
        float4 gtap = f4(p.gfrom[q]);
        float3 gtap3 = make_float3(gtap.x, gtap.y, gtap.z);
        if (finite3(gtap3) && isfinite(gtap.w)) {
          float gnoise = sqrtf(hi(0.f, gtap.w) + gcw);
          float3 gdv = sub3(gtap3, gcenter3);
          float gcontrast2 = dot3(gdv, gdv) * (1.f / 3.f);
          float gguide = hi(0.f, 0.5f * (gclum + lum3(gtap3)));
          float greach = 0.012f + 0.08f * gguide + 2.35f * gnoise;
          if (gloss_cap) greach = lo(greach, gcap_reach);
          float kg = (k * lobe_w) / (1.f + gcontrast2 / (greach * greach));
          if (kg > 0.f) {
            if (idx == q) gself = kg;
            gsum = add3(gsum, scale3(gtap3, kg));
            gmass += kg;
            gvar += gtap.w * kg * kg;
          }
        }
      }
    }
  }

  float4 dout = finish_lobe(center, sum, gt, mass, variance, self, no_hist, edge, coverage, g.rough, p.budget);
  if (dual) {
    float4 gout = finish_lobe(gcenter, gsum, make_float3(1.f, 1.f, 1.f), gmass, gvar, gself,
                              no_hist, false, 0.f, g.rough, p.budget);
    if (p.last) {
      p.to[idx] = b4(make_float4(dout.x + gout.x, dout.y + gout.y, dout.z + gout.z, dout.w + gout.w));
    } else {
      p.to[idx] = b4(dout);
      p.gto[idx] = b4(gout);
    }
  } else {
    p.to[idx] = b4(dout);
  }
}

#include "oidn_gpu.cu.inc"
