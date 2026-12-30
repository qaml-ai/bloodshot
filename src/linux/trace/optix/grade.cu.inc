// CUDA post-OIDN HDR upscale, bloom/glow, aperture blades, AgX/OCIO develop,
// and sRGB + film grain + triangular dither -> BGRA8 pack.
// Mirrors src/linux/{plate_bgra.h,bloom.c,aperture.c,negative.c}.
#include <math.h>
#include <stdint.h>
#include "packet.h"
#include "../../../gpu/color_transfer_abi.h"

static __device__ __forceinline__ float g_sat(float x) { return fminf(1.f, fmaxf(0.f, x)); }
static __device__ __forceinline__ float g_clamp(float v, float lo, float hi) {
  return !isfinite(v) ? lo : (v < lo ? lo : (v > hi ? hi : v));
}
static __device__ __forceinline__ float g_clamp_s(float v, float lo, float hi) {
  return !isfinite(v) ? 0.f : (v < lo ? lo : (v > hi ? hi : v));
}
static __device__ __forceinline__ float g_smooth(float a, float b, float x) {
  float t = g_sat((x - a) / (b - a));
  return t * t * (3.f - 2.f * t);
}
static __device__ __forceinline__ float g_exp_neg(float x) { return x > 104.f ? 0.f : expf(-x); }
static __device__ __forceinline__ float3 g_v3(float x, float y, float z) { return make_float3(x, y, z); }
static __device__ __forceinline__ float3 g_rgb(float x) { return make_float3(x, x, x); }
static __device__ __forceinline__ float3 g_add(float3 a, float3 b) { return make_float3(a.x + b.x, a.y + b.y, a.z + b.z); }
static __device__ __forceinline__ float3 g_sub(float3 a, float3 b) { return make_float3(a.x - b.x, a.y - b.y, a.z - b.z); }
static __device__ __forceinline__ float3 g_mul(float3 a, float3 b) { return make_float3(a.x * b.x, a.y * b.y, a.z * b.z); }
static __device__ __forceinline__ float3 g_sc(float3 a, float s) { return make_float3(a.x * s, a.y * s, a.z * s); }
static __device__ __forceinline__ float3 g_mix(float3 a, float3 b, float t) { return g_add(a, g_sc(g_sub(b, a), t)); }
static __device__ __forceinline__ float3 g_vmax(float3 a, float3 b) { return make_float3(fmaxf(a.x, b.x), fmaxf(a.y, b.y), fmaxf(a.z, b.z)); }
static __device__ __forceinline__ float3 g_vmin(float3 a, float3 b) { return make_float3(fminf(a.x, b.x), fminf(a.y, b.y), fminf(a.z, b.z)); }
static __device__ __forceinline__ float3 g_clip(float3 a) { return g_vmin(g_rgb(1.f), g_vmax(g_rgb(0.f), a)); }
static __device__ __forceinline__ float g_peak(float3 a) { return fmaxf(a.x, fmaxf(a.y, a.z)); }
static __device__ __forceinline__ float g_lo3(float3 a) { return fminf(a.x, fminf(a.y, a.z)); }
static __device__ __forceinline__ float g_dot(float3 a, float3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
static __device__ __forceinline__ float g_lum(float3 c) { return 0.2126f * c.x + 0.7152f * c.y + 0.0722f * c.z; }
static __device__ __forceinline__ bool g_fin3(float3 c) { return isfinite(c.x) && isfinite(c.y) && isfinite(c.z); }
static __device__ __forceinline__ float3 g_fin_rgb(float3 c) {
  return make_float3(isfinite(c.x) ? c.x : 0.f, isfinite(c.y) ? c.y : 0.f, isfinite(c.z) ? c.z : 0.f);
}
static __device__ __forceinline__ float4 g_f4(BsCamVec4 v) { return make_float4(v.x, v.y, v.z, v.w); }
static __device__ __forceinline__ BsCamVec4 g_b4(float4 v) { return {v.x, v.y, v.z, v.w}; }
static __device__ __forceinline__ float4 g_add4(float4 a, float4 b) { return make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w); }
static __device__ __forceinline__ float4 g_sc4(float4 a, float s) { return make_float4(a.x * s, a.y * s, a.z * s, a.w * s); }

static __device__ __forceinline__ float4 g_tap(const BsCamVec4 *p, unsigned w, unsigned h, int x, int y) {
  if (!p || !w || !h) return make_float4(0.f, 0.f, 0.f, 0.f);
  x = x < 0 ? 0 : ((unsigned)x < w ? x : (int)w - 1);
  y = y < 0 ? 0 : ((unsigned)y < h ? y : (int)h - 1);
  return g_f4(p[(size_t)y * w + (size_t)x]);
}
static __device__ __forceinline__ float4 g_field(const BsCamVec4 *p, unsigned w, unsigned h, float x, float y) {
  if (!p || !w || !h) return make_float4(0.f, 0.f, 0.f, 0.f);
  x = fminf((float)(w - 1u), fmaxf(0.f, x));
  y = fminf((float)(h - 1u), fmaxf(0.f, y));
  int i = (int)x, j = (int)y;
  float a = x - (float)i, b = y - (float)j;
  float4 r0 = g_add4(g_sc4(g_tap(p, w, h, i, j), 1.f - a), g_sc4(g_tap(p, w, h, i + 1, j), a));
  float4 r1 = g_add4(g_sc4(g_tap(p, w, h, i, j + 1), 1.f - a), g_sc4(g_tap(p, w, h, i + 1, j + 1), a));
  return g_add4(g_sc4(r0, 1.f - b), g_sc4(r1, b));
}

// --- 1. Separable Catmull-Rom clamped HDR upscale (matches plate_bgra.h) ---
static __device__ __forceinline__ void g_cr_w(float t, float &w0, float &w1, float &w2, float &w3) {
  float t2 = t * t, t3 = t2 * t;
  w0 = -0.5f * t + t2 - 0.5f * t3;
  w1 = 1.f - 2.5f * t2 + 1.5f * t3;
  w2 = 0.5f * t + 2.f * t2 - 1.5f * t3;
  w3 = -0.5f * t2 + 0.5f * t3;
}
static __device__ __forceinline__ float4 g_cr_clamp4(float4 v, float4 a, float4 b) {
  return make_float4(fminf(fmaxf(a.x, b.x), fmaxf(fminf(a.x, b.x), v.x)),
                     fminf(fmaxf(a.y, b.y), fmaxf(fminf(a.y, b.y), v.y)),
                     fminf(fmaxf(a.z, b.z), fmaxf(fminf(a.z, b.z), v.z)),
                     fminf(fmaxf(a.w, b.w), fmaxf(fminf(a.w, b.w), v.w)));
}
extern "C" __global__ void grade_up_h(const BsCamVec4 *src, BsCamVec4 *dst,
                                      unsigned sw, unsigned sh, unsigned dw) {
  unsigned x = blockIdx.x * blockDim.x + threadIdx.x;
  unsigned y = blockIdx.y * blockDim.y + threadIdx.y;
  if (x >= dw || y >= sh) return;
  float u = ((float)x + 0.5f) * ((float)sw / (float)dw) - 0.5f;
  int ix = (int)floorf(u), mx = (int)sw - 1;
  float f = u - (float)ix, w0, w1, w2, w3;
  g_cr_w(f, w0, w1, w2, w3);
  const BsCamVec4 *sr = src + (size_t)y * sw;
  float4 c0 = g_f4(sr[ix - 1 < 0 ? 0 : (ix - 1 > mx ? mx : ix - 1)]);
  float4 c1 = g_f4(sr[ix < 0 ? 0 : (ix > mx ? mx : ix)]);
  float4 c2 = g_f4(sr[ix + 1 < 0 ? 0 : (ix + 1 > mx ? mx : ix + 1)]);
  float4 c3 = g_f4(sr[ix + 2 < 0 ? 0 : (ix + 2 > mx ? mx : ix + 2)]);
  float4 s = g_add4(g_add4(g_sc4(c0, w0), g_sc4(c1, w1)), g_add4(g_sc4(c2, w2), g_sc4(c3, w3)));
  dst[(size_t)y * dw + x] = g_b4(g_cr_clamp4(s, c1, c2));
}
extern "C" __global__ void grade_up_v(const BsCamVec4 *src, BsCamVec4 *dst,
                                      unsigned dw, unsigned sh, unsigned dh, unsigned zero_w) {
  unsigned x = blockIdx.x * blockDim.x + threadIdx.x;
  unsigned y = blockIdx.y * blockDim.y + threadIdx.y;
  if (x >= dw || y >= dh) return;
  float v = ((float)y + 0.5f) * ((float)sh / (float)dh) - 0.5f;
  int iy = (int)floorf(v), my = (int)sh - 1;
  float f = v - (float)iy, w0, w1, w2, w3;
  g_cr_w(f, w0, w1, w2, w3);
  int j0 = iy - 1 < 0 ? 0 : (iy - 1 > my ? my : iy - 1);
  int j1 = iy < 0 ? 0 : (iy > my ? my : iy);
  int j2 = iy + 1 < 0 ? 0 : (iy + 1 > my ? my : iy + 1);
  int j3 = iy + 2 < 0 ? 0 : (iy + 2 > my ? my : iy + 2);
  float4 c0 = g_f4(src[(size_t)j0 * dw + x]), c1 = g_f4(src[(size_t)j1 * dw + x]);
  float4 c2 = g_f4(src[(size_t)j2 * dw + x]), c3 = g_f4(src[(size_t)j3 * dw + x]);
  float4 s = g_add4(g_add4(g_sc4(c0, w0), g_sc4(c1, w1)), g_add4(g_sc4(c2, w2), g_sc4(c3, w3)));
  float4 out = g_cr_clamp4(s, c1, c2);
  if (zero_w) out.w = 0.f;
  dst[(size_t)y * dw + x] = g_b4(out);
}

// --- 2. Glow (quarter-res extract + separable Gaussian) & Dual-Kawase Pyramid ---
extern "C" __global__ void grade_glow_extract(const BsCamVec4 *src, BsCamVec4 *dst,
                                              unsigned sw, unsigned sh, unsigned dw, unsigned dh,
                                              float th, float k, float hth, float hk,
                                              unsigned valid_th, unsigned sep_hal) {
  unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
  unsigned j = blockIdx.y * blockDim.y + threadIdx.y;
  if (i >= dw || j >= dh) return;
  float3 a = g_rgb(0.f), ha = g_rgb(0.f);
  if (valid_th) {
    for (int t = 0; t < 4; ++t) {
      float4 s4 = g_field(src, sw, sh, (float)(4u * i) + 0.5f + (float)(2 * (t & 1)),
                          (float)(4u * j) + 0.5f + (float)(t & 2));
      float3 c = g_fin_rgb(g_v3(s4.x, s4.y, s4.z));
      float m = g_peak(c), inv = 1.f / fmaxf(1.e-5f, m);
      float soft = fminf(2.f * k, fmaxf(0.f, m - th + k));
      float ex = fmaxf(soft * (soft / (4.f * k + 1.e-5f)), m - th);
      float3 term = g_sc(c, ex * inv * 0.25f);
      if (g_fin3(term)) a = g_add(a, term);
      if (sep_hal) {
        float hs = fminf(2.f * hk, fmaxf(0.f, m - hth + hk));
        float he = fmaxf(hs * (hs / (4.f * hk + 1.e-5f)), m - hth);
        float3 hterm = g_sc(c, he * inv * 0.25f);
        if (g_fin3(hterm)) ha = g_add(ha, hterm);
      }
    }
  }
  dst[(size_t)j * dw + i] = {a.x, a.y, a.z, sep_hal ? g_dot(ha, g_v3(0.55f, 0.35f, 0.1f)) : 1.f};
}
extern "C" __global__ void grade_gauss_h(const BsCamVec4 *src, BsCamVec4 *dst,
                                         const float *kern, unsigned w, unsigned h, int r) {
  int x = (int)(blockIdx.x * blockDim.x + threadIdx.x);
  int y = (int)(blockIdx.y * blockDim.y + threadIdx.y);
  if (x >= (int)w || y >= (int)h) return;
  const BsCamVec4 *sr = src + (size_t)y * w;
  float4 c = g_sc4(g_f4(sr[x]), kern[0]);
  for (int j = 1; j <= r; ++j) {
    int a = x + j < (int)w ? x + j : (int)w - 1;
    int b = x - j >= 0 ? x - j : 0;
    c = g_add4(c, g_sc4(g_add4(g_f4(sr[a]), g_f4(sr[b])), kern[j]));
  }
  dst[(size_t)y * w + x] = g_b4(c);
}
extern "C" __global__ void grade_gauss_v(const BsCamVec4 *src, BsCamVec4 *dst,
                                         const float *kern, unsigned w, unsigned h, int r) {
  int x = (int)(blockIdx.x * blockDim.x + threadIdx.x);
  int y = (int)(blockIdx.y * blockDim.y + threadIdx.y);
  if (x >= (int)w || y >= (int)h) return;
  float4 c = g_sc4(g_f4(src[(size_t)y * w + x]), kern[0]);
  for (int j = 1; j <= r; ++j) {
    int a = y + j < (int)h ? y + j : (int)h - 1;
    int b = y - j >= 0 ? y - j : 0;
    c = g_add4(c, g_sc4(g_add4(g_f4(src[(size_t)a * w + x]), g_f4(src[(size_t)b * w + x])), kern[j]));
  }
  dst[(size_t)y * w + x] = g_b4(c);
}
extern "C" __global__ void grade_bk_extract(const BsCamVec4 *src, BsCamVec4 *dst,
                                            unsigned sw, unsigned sh, unsigned dw, unsigned dh,
                                            float th, float k, float hth, float hk,
                                            unsigned valid_th, unsigned sep_hal) {
  unsigned x = blockIdx.x * blockDim.x + threadIdx.x;
  unsigned y = blockIdx.y * blockDim.y + threadIdx.y;
  if (x >= dw || y >= dh) return;
  float3 v = g_rgb(0.f), hv = g_rgb(0.f);
  float fl = sep_hal && (hth - hk) < (th - k) ? (hth - hk) : (th - k);
  if (valid_th) {
    for (int j = 0; j < 4; ++j) {
      float4 t4 = g_tap(src, sw, sh, (int)(2u * x + (unsigned)(j & 1)), (int)(2u * y + (unsigned)(j >> 1)));
      float3 c = g_fin_rgb(g_v3(t4.x, t4.y, t4.z));
      float m = g_peak(c);
      if (m <= fl) continue;
      float inv = 1.f / fmaxf(m, 1.e-5f);
      float soft = fminf(2.f * k, fmaxf(0.f, m - th + k));
      float r = soft / (2.f * k);
      float ex = fmaxf(m - th, k * r * r);
      float gain = inv * ex;
      if (isfinite(gain)) {
        float3 term = g_sc(c, gain * 0.25f);
        if (g_fin3(term)) v = g_add(v, term);
      }
      if (sep_hal) {
        float hs = fminf(2.f * hk, fmaxf(0.f, m - hth + hk));
        float hr = hs / (2.f * hk);
        float he = fmaxf(m - hth, hk * hr * hr);
        float hg = inv * he;
        if (isfinite(hg)) {
          float3 hterm = g_sc(c, hg * 0.25f);
          if (g_fin3(hterm)) hv = g_add(hv, hterm);
        }
      }
    }
  }
  dst[(size_t)y * dw + x] = {v.x, v.y, v.z, g_dot(sep_hal ? hv : v, g_v3(0.65f, 0.27f, 0.08f))};
}
extern "C" __global__ void grade_bk_reduce(const BsCamVec4 *src, BsCamVec4 *dst,
                                           unsigned sw, unsigned sh, unsigned dw, unsigned dh) {
  unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
  unsigned j = blockIdx.y * blockDim.y + threadIdx.y;
  if (i >= dw || j >= dh) return;
  float x = ((float)i + 0.5f) * (float)sw / (float)dw - 0.5f;
  float y = ((float)j + 0.5f) * (float)sh / (float)dh - 0.5f;
  float4 d = g_add4(g_add4(g_field(src, sw, sh, x - 1.f, y - 1.f), g_field(src, sw, sh, x + 1.f, y - 1.f)),
                    g_add4(g_field(src, sw, sh, x - 1.f, y + 1.f), g_field(src, sw, sh, x + 1.f, y + 1.f)));
  dst[(size_t)j * dw + i] = g_b4(g_sc4(g_add4(g_sc4(g_field(src, sw, sh, x, y), 4.f), d), 0.125f));
}
extern "C" __global__ void grade_bk_expand(const BsCamVec4 *src, BsCamVec4 *dst,
                                           unsigned sw, unsigned sh, unsigned dw, unsigned dh,
                                           float krgb, float ka, float stretch) {
  unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
  unsigned j = blockIdx.y * blockDim.y + threadIdx.y;
  if (i >= dw || j >= dh) return;
  float x = ((float)i + 0.5f) * (float)sw / (float)dw - 0.5f;
  float y = ((float)j + 0.5f) * (float)sh / (float)dh - 0.5f;
  float4 diag = g_add4(g_add4(g_field(src, sw, sh, x - 0.5f, y - 0.5f), g_field(src, sw, sh, x + 0.5f, y - 0.5f)),
                       g_add4(g_field(src, sw, sh, x - 0.5f, y + 0.5f), g_field(src, sw, sh, x + 0.5f, y + 0.5f)));
  float4 ax = g_add4(g_add4(g_field(src, sw, sh, x - 1.f, y), g_field(src, sw, sh, x + 1.f, y)),
                     g_add4(g_field(src, sw, sh, x, y - 1.f), g_field(src, sw, sh, x, y + 1.f)));
  float4 v = g_sc4(g_add4(g_sc4(diag, 2.f), ax), 1.f / 12.f);
  if (stretch > 0.f) {
    float3 wings = g_rgb(0.f);
    for (int t = 1; t <= 4; ++t) {
      float d = (float)t * (0.65f + 0.25f * stretch);
      float4 p0 = g_field(src, sw, sh, x + d, y), p1 = g_field(src, sw, sh, x - d, y);
      wings = g_add(wings, g_sc(g_v3(p0.x + p1.x, p0.y + p1.y, p0.z + p1.z), (float)(5 - t)));
    }
    float3 mv = g_mix(g_v3(v.x, v.y, v.z), g_sc(wings, 0.05f), stretch / (stretch + 2.f));
    v.x = mv.x; v.y = mv.y; v.z = mv.z;
  }
  float4 a = g_f4(dst[(size_t)j * dw + i]);
  dst[(size_t)j * dw + i] = {a.x + (v.x - a.x) * krgb, a.y + (v.y - a.y) * krgb,
                             a.z + (v.z - a.z) * krgb, a.w + (v.w - a.w) * ka};
}

// --- 3. Aperture energy extract + directional blades (matches aperture.c) ---
extern "C" __global__ void grade_ap_extract(const BsCamVec4 *src, BsCamVec4 *dst, double *stats,
                                            unsigned sw, unsigned sh, unsigned dw, unsigned dh) {
  unsigned x = blockIdx.x * blockDim.x + threadIdx.x;
  unsigned y = blockIdx.y * blockDim.y + threadIdx.y;
  if (x >= dw || y >= dh) return;
  float en = 0.f;
  double lmx = 0.0, lmy = 0.0, lm2 = 0.0, ltot = 0.0;
  bool lit = false;
  for (unsigned dy = 0u; dy < 2u; ++dy) {
    unsigned sy = 2u * y + dy;
    if (sy >= sh) continue;
    for (unsigned dx = 0u; dx < 2u; ++dx) {
      unsigned sx = 2u * x + dx;
      if (sx >= sw) continue;
      float4 c = g_f4(src[(size_t)sy * sw + sx]);
      float3 rgb_c = g_fin_rgb(g_v3(c.x, c.y, c.z));
      float l = g_peak(rgb_c);
      if (!(l > 4.f)) continue;
      float a = fmaxf(l - 4.f, 0.f) * g_smooth(4.f, 10.f, l);
      if (isfinite(a) && a > 0.f) {
        float next = en + 0.25f * a;
        if (isfinite(next)) en = next;
        lit = true;
      }
      float k = fmaxf(0.f, g_dot(rgb_c, g_v3(0.38f, 0.52f, 0.1f)) - 4.f);
      if (isfinite(k) && k > 0.f) {
        double u = (double)sx + 0.5 - 0.5 * (double)sw;
        double v = (double)sy + 0.5 - 0.5 * (double)sh;
        lmx += u * (double)k; lmy += v * (double)k;
        lm2 += (u * u + v * v) * (double)k; ltot += (double)k;
      }
    }
  }
  dst[(size_t)y * dw + x] = {en, en, en, en};
  if (lit) atomicAdd(&stats[0], 1.0);
  if (ltot > 0.0) {
    atomicAdd(&stats[1], lmx);
    atomicAdd(&stats[2], lmy);
    atomicAdd(&stats[3], lm2);
    atomicAdd(&stats[4], ltot);
  }
}
static __device__ __forceinline__ float g_ap_zero(const BsCamVec4 *p, unsigned w, unsigned h,
                                                  float fx, float fy, int k) {
  if (fx < -1.f || fx >= (float)w || fy < -1.f || fy >= (float)h) return 0.f;
  int i = (int)floorf(fx), j = (int)floorf(fy);
  float a = fx - (float)i, b = fy - (float)j;
  auto rd = [&](int ix, int iy) -> float {
    if ((unsigned)ix >= w || (unsigned)iy >= h) return 0.f;
    BsCamVec4 v = p[(size_t)iy * w + (unsigned)ix];
    return k == 0 ? v.x : (k == 1 ? v.y : (k == 2 ? v.z : v.w));
  };
  float top = rd(i, j) + (rd(i + 1, j) - rd(i, j)) * a;
  float bot = rd(i, j + 1) + (rd(i + 1, j + 1) - rd(i, j + 1)) * a;
  return top + (bot - top) * b;
}
extern "C" __global__ void grade_ap_blades(const BsCamVec4 *src, BsCamVec4 *dst,
                                           unsigned w, unsigned h, float d, float blade, float cyl) {
  unsigned x = blockIdx.x * blockDim.x + threadIdx.x;
  unsigned y = blockIdx.y * blockDim.y + threadIdx.y;
  if (x >= w || y >= h) return;
  const float ax[4] = {0.956305f, 0.224951f, -0.731354f, 1.f};
  const float ay[4] = {0.292372f, 0.974370f, 0.681998f, 0.f};
  BsCamVec4 sc = src[(size_t)y * w + x];
  float sv[4] = {sc.x, sc.y, sc.z, sc.w}, out[4];
  for (int k = 0; k < 4; ++k) {
    float dx = ax[k] * d, dy = ay[k] * d;
    float f = k == 3 ? cyl : blade;
    float norm = 1.f + 2.f * f * (1.f + f);
    float a = g_ap_zero(src, w, h, (float)x - dx, (float)y - dy, k) +
              g_ap_zero(src, w, h, (float)x + dx, (float)y + dy, k);
    float b = g_ap_zero(src, w, h, (float)x - 2.f * dx, (float)y - 2.f * dy, k) +
              g_ap_zero(src, w, h, (float)x + 2.f * dx, (float)y + 2.f * dy, k);
    out[k] = (sv[k] + f * (a + f * b)) / norm;
  }
  dst[(size_t)y * w + x] = {out[0], out[1], out[2], out[3]};
}

// --- 4. AgX / OCIO / Film Chemistry / Aperture Diffraction / Grain / Dither -> BGRA8 ---
static __device__ __forceinline__ float g_srgb_to_lin(float c) {
  return c <= (float)BS_SRGB_SIG_KNEE ? c / (float)BS_SRGB_SLOPE
                                      : powf((c + (float)BS_SRGB_OFFSET) / (float)BS_SRGB_SCALE, (float)BS_SRGB_GAMMA);
}
static __device__ __forceinline__ float g_lin_to_srgb1(float c) {
  if (!(c > 0.f)) return 0.f;
  if (c >= 1.f) return 1.f;
  return c <= (float)BS_SRGB_LIN_KNEE ? c * (float)BS_SRGB_SLOPE
                                      : (float)BS_SRGB_SCALE * powf(c, 1.f / (float)BS_SRGB_GAMMA) - (float)BS_SRGB_OFFSET;
}
static __device__ __forceinline__ float3 g_agx_fast(float3 s, float contrast) {
  float3 in = g_v3(
    (float)BS_AGX_INSET_C0_R * s.x + (float)BS_AGX_INSET_C1_R * s.y + (float)BS_AGX_INSET_C2_R * s.z,
    (float)BS_AGX_INSET_C0_G * s.x + (float)BS_AGX_INSET_C1_G * s.y + (float)BS_AGX_INSET_C2_G * s.z,
    (float)BS_AGX_INSET_C0_B * s.x + (float)BS_AGX_INSET_C1_B * s.y + (float)BS_AGX_INSET_C2_B * s.z);
  float3 v = g_vmax(in, g_rgb((float)BS_AGX_LOG2_FLOOR));
  const float inv = 1.f / (float)BS_AGX_LOG2_RANGE;
  float3 x = g_clip(g_sc(g_add(g_v3(log2f(v.x), log2f(v.y), log2f(v.z)), g_rgb((float)BS_AGX_LOG2_OFFSET)), inv));
  if (contrast != 1.f) {
    float piv = (float)BS_AGX_LOG2_PIVOT_NUM * inv;
    x = g_clip(g_add(g_sc(g_sub(x, g_rgb(piv)), contrast), g_rgb(piv)));
  }
  auto sig1 = [](float t) -> float {
    return ((((((float)BS_AGX_POLY_C6 * t + (float)BS_AGX_POLY_C5) * t + (float)BS_AGX_POLY_C4) * t
             + (float)BS_AGX_POLY_C3) * t + (float)BS_AGX_POLY_C2) * t + (float)BS_AGX_POLY_C1) * t + (float)BS_AGX_POLY_C0;
  };
  float3 sg = g_v3(sig1(x.x), sig1(x.y), sig1(x.z));
  float3 out = g_clip(g_v3(
    (float)BS_AGX_OUTSET_C0_R * sg.x + (float)BS_AGX_OUTSET_C1_R * sg.y + (float)BS_AGX_OUTSET_C2_R * sg.z,
    (float)BS_AGX_OUTSET_C0_G * sg.x + (float)BS_AGX_OUTSET_C1_G * sg.y + (float)BS_AGX_OUTSET_C2_G * sg.z,
    (float)BS_AGX_OUTSET_C0_B * sg.x + (float)BS_AGX_OUTSET_C1_B * sg.y + (float)BS_AGX_OUTSET_C2_B * sg.z));
  return g_v3(powf(out.x, (float)BS_AGX_GAMMA), powf(out.y, (float)BS_AGX_GAMMA), powf(out.z, (float)BS_AGX_GAMMA));
}
static __device__ float g_ocio_hue(float3 c) {
  float mx = g_peak(c), mn = g_lo3(c), d = mx - mn;
  if (d <= 0.f) return 0.f;
  float h = (mx == c.x) ? (c.y - c.z) / d : (mx == c.y ? (c.z - c.x) / d + 2.f : (c.x - c.y) / d + 4.f);
  h *= 1.f / 6.f;
  return h < 0.f ? h + 1.f : h;
}
static __device__ float g_ocio_curve(float x) {
  float xp = (float)BS_AGX_OCIO_CURVE_XP, yp = (float)BS_AGX_OCIO_CURVE_YP;
  float s = x < xp ? (float)BS_AGX_OCIO_CURVE_SLOPE_LO : (float)BS_AGX_OCIO_CURVE_SLOPE_HI;
  float t = fmaxf((float)BS_AGX_OCIO_CURVE_SLOPE * (x - xp) / s, 0.f);
  return s * (t / powf(1.f + t * sqrtf(t), 2.f / 3.f)) + yp;
}
static __device__ float3 g_agx_ocio(float3 scene, float slope) {
  float3 p = g_vmax(scene, g_rgb(0.f));
  float3 c = g_v3(
    p.x * (float)BS_AGX_OCIO_INSET_C0_R + p.y * (float)BS_AGX_OCIO_INSET_C1_R + p.z * (float)BS_AGX_OCIO_INSET_C2_R,
    p.x * (float)BS_AGX_OCIO_INSET_C0_G + p.y * (float)BS_AGX_OCIO_INSET_C1_G + p.z * (float)BS_AGX_OCIO_INSET_C2_G,
    p.x * (float)BS_AGX_OCIO_INSET_C0_B + p.y * (float)BS_AGX_OCIO_INSET_C1_B + p.z * (float)BS_AGX_OCIO_INSET_C2_B);
  float pre_h = g_ocio_hue(c);
  float3 lv = g_vmax(c, g_rgb((float)BS_AGX_OCIO_LOG2_FLOOR));
  float inv = 1.f / (float)BS_AGX_LOG2_RANGE;
  float3 l = g_sc(g_add(g_v3(log2f(lv.x), log2f(lv.y), log2f(lv.z)), g_rgb((float)BS_AGX_OCIO_LOG2_OFFSET)), inv);
  if (slope != 1.f) {
    float piv = (float)BS_AGX_LOG2_PIVOT_NUM * inv;
    l = g_add(g_sc(g_sub(l, g_rgb(piv)), slope), g_rgb(piv));
  }
  l = g_vmax(g_rgb(-(float)BS_AGX_OCIO_LOG2_CLAMP), g_vmin(g_rgb((float)BS_AGX_OCIO_LOG2_CLAMP), l));
  float3 sg = g_vmax(g_v3(g_ocio_curve(l.x), g_ocio_curve(l.y), g_ocio_curve(l.z)), g_rgb(0.f));
  float3 y = g_v3(powf(sg.x, (float)BS_AGX_OCIO_GAMMA), powf(sg.y, (float)BS_AGX_OCIO_GAMMA), powf(sg.z, (float)BS_AGX_OCIO_GAMMA));
  float mx = g_peak(y), mn = g_lo3(y), d = mx - mn;
  if (d > 1e-12f && mx > 0.f) {
    float post_h = g_ocio_hue(y), dh = post_h - pre_h;
    if (dh > 0.5f) post_h -= 1.f; else if (dh < -0.5f) post_h += 1.f;
    float hf = pre_h + (float)BS_AGX_OCIO_HUE_KEEP * (post_h - pre_h);
    float h = (hf - floorf(hf)) * 6.f;
    y = g_add(g_rgb(mn), g_sc(g_v3(g_sat(fabsf(fmodf(h, 6.f) - 3.f) - 1.f),
                                   g_sat(fabsf(fmodf(h + 4.f, 6.f) - 3.f) - 1.f),
                                   g_sat(fabsf(fmodf(h + 2.f, 6.f) - 3.f) - 1.f)), d));
  }
  y = g_v3(
    y.x * (float)BS_AGX_OCIO_OUTSET_C0_R + y.y * (float)BS_AGX_OCIO_OUTSET_C1_R + y.z * (float)BS_AGX_OCIO_OUTSET_C2_R,
    y.x * (float)BS_AGX_OCIO_OUTSET_C0_G + y.y * (float)BS_AGX_OCIO_OUTSET_C1_G + y.z * (float)BS_AGX_OCIO_OUTSET_C2_G,
    y.x * (float)BS_AGX_OCIO_OUTSET_C0_B + y.y * (float)BS_AGX_OCIO_OUTSET_C1_B + y.z * (float)BS_AGX_OCIO_OUTSET_C2_B);
  float y_mn = g_lo3(y);
  if (y_mn < 0.f) {
    float3 lw = g_v3((float)BS_AGX_OCIO_LUM_R, (float)BS_AGX_OCIO_LUM_G, (float)BS_AGX_OCIO_LUM_B);
    float Y = g_dot(y, lw);
    Y = (2.f * Y - y_mn) + (Y - (2.f * Y - y_mn)) * (Y > 0.f ? g_sat(powf(Y, (float)BS_AGX_OCIO_GUARD_POWER)) : 0.f);
    float3 yo = g_sub(y, g_rgb(y_mn));
    float Yn = g_dot(yo, lw);
    Yn = 2.f * Yn + (Yn - 2.f * Yn) * (Yn > 0.f ? g_sat(powf(Yn, (float)BS_AGX_OCIO_GUARD_POWER)) : 0.f);
    y = g_sc(yo, Yn > Y ? Y / fmaxf(Yn, 1e-12f) : 1.f);
  }
  return g_clip(y);
}
static __device__ float3 g_release_print(float3 view) {
  float y = g_lum(view);
  float3 c = g_sc(g_add(g_rgb(y), g_sc(g_sub(view, g_rgb(y)), 1.04f + 0.10f * (1.f - y))), 0.86f + 0.18f * g_smooth(0.024f, 0.405f, y));
  c = g_mul(c, g_mix(g_rgb(1.f), g_v3(1.05f, 0.78f, 0.86f), g_sat(2.7f * (c.x - fmaxf(c.y, c.z)))));
  float toe = expf(-y * 13.f);
  c = g_add(g_mul(c, g_mix(g_rgb(1.f), g_v3(0.83f, 0.965f, 1.12f), toe)), g_sc(g_v3(0.00118f, 0.00171f, 0.00370f), toe));
  return g_mul(g_clip(c), g_mix(g_rgb(1.f), g_v3(1.f, 0.976f, 0.903f), g_smooth(0.47f, 0.995f, y)));
}
static __device__ float3 g_print_chem(float3 neg, float pw, float tl, float tw) {
  float3 c = neg;
  if (pw != 0.f) {
    float y = g_lum(c), hw = g_smooth(0.02f, 0.38f, y) * (1.f - 0.25f * g_smooth(0.82f, 1.f, y));
    float3 gain = pw > 0.f ? g_v3(1.f + 0.14f * pw, 1.f + 0.03f * pw, 1.f - 0.17f * pw)
                           : g_v3(1.f + 0.14f * pw, 1.f - 0.025f * pw, 1.f - 0.13f * pw);
    c = g_clip(g_mul(c, g_mix(g_rgb(1.f), gain, hw)));
  }
  if (tl > 0.f) {
    float y = g_lum(c), lift_lin = g_srgb_to_lin(tl), toe = expf(-y * 16.f);
    float3 tint = tw >= 0.f ? g_v3(1.f + 0.28f * tw, 1.f + 0.14f * tw, fmaxf(1.f - 0.42f * tw, 0.25f))
                            : g_v3(fmaxf(1.f + 0.36f * tw, 0.25f), 1.f - 0.10f * tw, 1.f - 0.34f * tw);
    c = g_clip(g_add(g_mul(c, g_mix(g_rgb(1.f), tint, toe * 0.45f)), g_sc(tint, lift_lin * toe)));
  }
  return c;
}
static __device__ __forceinline__ uint32_t g_scramble(uint32_t a) {
  uint32_t x = (a ^ (a >> 16u)) * 0x7feb352du;
  x = (x ^ (x >> 15u)) * 0x846ca68bu;
  return x ^ (x >> 16u);
}
static __device__ __forceinline__ float g_rnd(uint32_t x, uint32_t y, uint32_t key) {
  return (float)(g_scramble(x + g_scramble(y + key)) >> 8u) * (1.f / 16777216.f);
}
static __device__ float g_seed_tri(uint32_t seed, uint32_t a, uint32_t b) {
  return (float)(g_scramble(seed ^ a) >> 8u) * (1.f / 16777216.f) +
         (float)(g_scramble(seed ^ b) >> 8u) * (1.f / 16777216.f) - 1.f;
}
static __device__ float g_lattice(float ux, float uy, uint32_t k) {
  float fx = floorf(ux), fy = floorf(uy);
  uint32_t ix = (uint32_t)(fx + 8192.f), iy = (uint32_t)(fy + 8192.f);
  float tx = ux - fx, ty = uy - fy;
  float dx = tx * tx * (3.f - 2.f * tx), dy = ty * ty * (3.f - 2.f * ty);
  float a = g_rnd(ix, iy, k) + (g_rnd(ix + 1u, iy, k) - g_rnd(ix, iy, k)) * dx;
  float b = g_rnd(ix, iy + 1u, k) + (g_rnd(ix + 1u, iy + 1u, k) - g_rnd(ix, iy + 1u, k)) * dx;
  return a + (b - a) * dy;
}
static __device__ float g_tooth(float ux, float uy, uint32_t key) {
  float n0 = (g_lattice(ux, uy, g_scramble(key * 3u + 1u)) + 0.5f * g_lattice(2.f * ux + 7.31f, 2.f * uy + 7.31f, g_scramble(key * 3u + 1u) ^ 0x68e31da4u)) / 1.5f;
  float n1 = (g_lattice(ux, uy, g_scramble(key * 3u + 2u)) + 0.5f * g_lattice(2.f * ux + 7.31f, 2.f * uy + 7.31f, g_scramble(key * 3u + 2u) ^ 0x68e31da4u)) / 1.5f;
  float n2 = (g_lattice(ux, uy, g_scramble(key * 3u + 3u)) + 0.5f * g_lattice(2.f * ux + 7.31f, 2.f * uy + 7.31f, g_scramble(key * 3u + 3u) ^ 0x68e31da4u)) / 1.5f;
  return 0.5f + 0.7f * (0.2126f * n0 + 0.7152f * n1 + 0.0722f * n2 - 0.5f);
}
static __device__ float g_qnoise(float ux, float uy, uint32_t k) {
  float flx = floorf(ux), fly = floorf(uy), fx = ux - flx, fy = uy - fly;
  float dx = fx * fx * fx * (fx * (fx * 6.f - 15.f) + 10.f);
  float dy = fy * fy * fy * (fy * (fy * 6.f - 15.f) + 10.f);
  uint32_t ix = (uint32_t)((int32_t)flx + 1048576), iy = (uint32_t)((int32_t)fly + 1048576);
  uint32_t hy0 = g_scramble(iy + k), hy1 = g_scramble(iy + 1u + k);
  float a = (float)(g_scramble(ix + hy0) >> 8u) + ((float)(g_scramble(ix + 1u + hy0) >> 8u) - (float)(g_scramble(ix + hy0) >> 8u)) * dx;
  float b = (float)(g_scramble(ix + hy1) >> 8u) + ((float)(g_scramble(ix + 1u + hy1) >> 8u) - (float)(g_scramble(ix + hy1) >> 8u)) * dx;
  float vx = 1.f - 2.f * dx * (1.f - dx), vy = 1.f - 2.f * dy * (1.f - dy);
  return ((a + (b - a) * dy) * (1.f / 16777216.f) - 0.5f) / sqrtf(vx * vy);
}
static __device__ float g_cloud(float ux, float uy, uint32_t k) {
  float sx = g_rnd(17u, 53u, k) * 256.f, sy = g_rnd(97u, 131u, k) * 256.f;
  return (g_qnoise(0.9238795f * ux + 0.3826834f * uy + sx, -0.3826834f * ux + 0.9238795f * uy + sy, k) +
          0.55f * g_qnoise((0.7986355f * ux - 0.601815f * uy) * 0.52f + sy + 31.7f,
                           (0.601815f * ux + 0.7986355f * uy) * 0.52f + sx + 19.3f, k ^ 0x9e3779b9u)) * 1.3077f;
}
static __device__ float3 g_diffraction(const RtGradeDevParams &p, float u, float v) {
  const RtGradeStop &s = p.stop;
  if (!s.active || !p.ap_spread) return g_rgb(0.f);
  float4 d = g_field(p.ap_spread, s.w, s.h, u * (float)s.w - 0.5f, v * (float)s.h - 0.5f);
  float a = d.x + d.y + d.z;
  float stretch = fminf(6.f, fmaxf(0.f, p.g[BS_CINEMA_PYRAMID] - 1.f));
  float stock = fminf(1.f, fmaxf(0.f, p.g[BS_CINEMA_STOCK]));
  float3 rad = g_add(g_sc(g_v3(1.f, 0.64f, 0.33f), a * 0.11f), g_sc(g_v3(1.f, 0.44f, 0.19f), d.w * 0.083f * stretch));
  rad = g_add(rad, g_sc(g_add(g_sc(g_v3(1.f, 0.77f, 0.53f), a * 1.09f), g_sc(g_v3(0.37f, 0.64f, 0.96f), d.w)), s.bundle));
  float px = (u - 0.5f) * (float)p.w, py = (v - 0.5f) * (float)p.h;
  if (s.core >= 0.0001f) {
    float dx = (px - s.cx) * s.scale, dy = (py - s.cy) * s.scale;
    float r = sqrtf(dx * dx + dy * dy);
    float3 pt = g_sc(g_v3(1.f, 0.67f, 0.34f), 132.f / (1.f + 0.044f * r * r) * g_exp_neg(r * 0.017f));
    pt = g_add(pt, g_sc(g_v3(1.f, 0.41f, 0.16f), 0.48f * g_exp_neg(0.013f * r)));
    float inv_w = 1.f / (1.26f + 0.003f * r), inv_sw = stock > 0.f ? 1.f / (0.83f + 0.0014f * r) : 0.f;
    float ldec = g_exp_neg(r * (0.015f - stock * 0.003f));
    if (ldec != 0.f) {
      const float ax[3] = {0.956305f, 0.224951f, -0.731354f}, ay[3] = {0.292372f, 0.974370f, 0.681998f};
      float3 line = g_rgb(0.f);
      for (int k = 0; k < 3; ++k) {
        float ac = dy * ax[k] - dx * ay[k];
        float3 sp = g_sc(g_v3(0.90f, 1.f, 1.1225f), ac * inv_w);
        line = g_add(line, g_v3(1.f / (1.f + sp.x * sp.x), 1.f / (1.f + sp.y * sp.y), 1.f / (1.f + sp.z * sp.z)));
        if (stock > 0.f) {
          float3 sd = g_sc(g_sub(g_rgb(fabsf(ac)), g_sc(g_v3(0.0159f, 0.0137f, 0.0118f), r)), inv_sw);
          line = g_add(line, g_sc(g_v3(g_exp_neg(sd.x * sd.x), g_exp_neg(sd.y * sd.y), g_exp_neg(sd.z * sd.z)), stock * 0.27f));
        }
      }
      pt = g_add(pt, g_sc(g_mul(g_v3(1.f, 0.71f, 0.48f), line), 4.4f * ldec));
    }
    float width = 1.f + 0.0019f * r, absx = fabsf(dx);
    if (stock > 0.f) {
      float3 uu = g_sc(g_add(g_rgb(dy), g_sc(g_v3(-0.0026f, 0.f, 0.0026f), dx)), 1.f / width);
      float ex = g_exp_neg(absx * 0.0038f) * stock * stretch;
      pt = g_add(pt, g_mul(g_v3(0.43f, 0.67f, 0.95f), g_v3(ex / (1.f + uu.x * uu.x), ex / (1.f + uu.y * uu.y), ex / (1.f + uu.z * uu.z))));
      pt = g_add(pt, g_sc(g_v3(1.f, 0.40f, 0.09f), stock * g_exp_neg(r * 0.0087f) * 0.21f));
    }
    float f = dy / (1.3f + 0.002f * r);
    pt = g_add(pt, g_sc(g_v3(1.f, 0.51f, 0.25f), stretch * 0.56f * g_exp_neg(absx * 0.0056f) / (1.f + f * f)));
    if (stock < 1.f) {
      float sc2 = s.scale * s.scale;
      auto d2 = [&](float k) -> float { float qx = px + k * s.cx, qy = py + k * s.cy; return qx * qx + qy * qy; };
      float3 h = g_add(g_sc(g_v3(0.028f, 0.058f, 0.052f), g_exp_neg(d2(0.72f) * (sc2 / 900.f))),
                       g_add(g_sc(g_v3(0.014f, 0.004f, 0.002f), g_exp_neg(d2(1.36f) * (sc2 / 3364.f))),
                             g_sc(g_v3(0.028f, 0.008f, 0.004f), g_exp_neg(d2(-0.38f) * (sc2 / 64.f)))));
      pt = g_add(pt, g_sc(h, 1.f - stock));
    }
    rad = g_add(rad, g_sc(pt, s.core));
  }
  float star = p.g[BS_CINEMA_STAR] >= 0.f ? fminf(BS_CINEMA_STAR_MAX, p.g[BS_CINEMA_STAR]) : fmaxf(0.f, p.g[BS_CINEMA_BLOOM]);
  float3 res = g_sc(rad, star);
  float veil = fminf(1.f, fmaxf(0.f, p.g[BS_CINEMA_VEIL])), coat = fminf(1.f, fmaxf(0.f, p.g[BS_CINEMA_COATING]));
  if (s.flux > 0.f && (veil > 0.f || coat > 0.f)) {
    float psx = px * s.scale, psy = py * s.scale, cx = s.cx * s.scale, cy = s.cy * s.scale;
    float cl = fmaxf(1.f, sqrtf(cx * cx + cy * cy)), ax = cx / cl, ay = cy / cl;
    float r = sqrtf((psx - cx) * (psx - cx) + (psy - cy) * (psy - cy));
    float wash = 0.88f * g_exp_neg(r / (158.f + 0.51f * s.rms)) + 0.20f * g_exp_neg(r / 586.f);
    float3 lt = g_sc(g_v3(1.f, 0.49f, 0.19f), veil * wash * (0.53f + 0.47f * g_smooth(50.f, 15000.f, s.flux)));
    if (coat > 0.f) {
      float cmp = 1.f / (1.f + 0.014f * s.rms), aa = 0.16f * s.rms, bb = 0.09f + 0.23f * (1.f - cmp);
      auto pup = [&](float qx, float qy, float radp, float soft) -> float {
        qx /= radp; qy /= radp;
        float ox = qx - 0.21f * ax, oy = qy - 0.21f * ay, out = 1.1f + soft, o2 = ox * ox + oy * oy;
        if (o2 >= out * out) return 0.f;
        float qdot = qx * ax + qy * ay;
        float hx = qx + ax * (0.09f * qdot), hy = qy + ay * (0.09f * qdot), h = sqrtf(hx * hx + hy * hy);
        float cov = 1.f - g_smooth(0.64f, 1.f + soft, h), cut = 1.f - g_smooth(0.73f, out, sqrtf(o2));
        float rg = (h - 0.92f) / soft;
        return cut * (cov * (0.44f + 0.18f * h) + 0.36f * g_exp_neg(rg * rg));
      };
      float3 gh = g_sc(g_v3(0.043f, 0.51f, 0.69f), pup(psx + 0.78f * cx, psy + 0.78f * cy, 34.f + aa, bb));
      gh = g_add(gh, g_sc(g_v3(0.081f, 0.14f, 0.53f), pup(psx + 0.86f * cx, psy + 0.86f * cy, 51.f + aa, bb + 0.12f)));
      gh = g_add(gh, g_sc(g_v3(0.45f, 0.15f, 0.036f), pup(psx + 1.51f * cx, psy + 1.51f * cy, 92.f + aa, bb + 0.39f)));
      gh = g_add(gh, g_sc(g_v3(0.61f, 0.071f, 0.025f), pup(psx + 0.27f * cx, psy + 0.27f * cy, 16.f + 0.52f * aa, bb + 0.17f)));
      gh = g_add(gh, g_sc(g_v3(0.94f, 0.52f, 0.16f), pup(psx - 0.39f * cx, psy - 0.39f * cy, 7.f + 0.26f * aa, bb + 0.16f)));
      gh = g_add(gh, g_sc(g_v3(0.09f, 0.35f, 0.21f), pup(psx + 2.01f * cx, psy + 2.01f * cy, 28.f + aa, bb + 0.16f)));
      lt = g_add(lt, g_sc(gh, coat * (0.52f + 0.92f * cmp)));
    }
    res = g_add(res, g_sc(lt, isfinite(s.flux) ? s.flux / (s.flux + 1.3f) : 1.f));
  }
  return res;
}

extern "C" __global__ void grade_develop_bgra(RtGradeDevParams p) {
  unsigned x = blockIdx.x * blockDim.x + threadIdx.x;
  unsigned y = blockIdx.y * blockDim.y + threadIdx.y;
  if (x >= p.w || y >= p.h) return;
  float aspect = (float)p.w / (float)p.h;
  float u = ((float)x + 0.5f) / (float)p.w, v = ((float)y + 0.5f) / (float)p.h;
  float dx = (u - 0.5f) * aspect, dy = v - 0.5f;
  float r2 = (dx * dx + dy * dy) * 4.f / (1.f + aspect * aspect);
  float stock = fminf(1.f, fmaxf(0.f, p.g[BS_CINEMA_STOCK]));
  float wscale = (float)p.w / 1920.f;
  float k1 = g_clamp_s(p.g[BS_CINEMA_DISTORT_K1], -BS_CINEMA_DISTORT_K1_MAX, BS_CINEMA_DISTORT_K1_MAX);
  float wamp = p.seed ? g_clamp(p.g[BS_CINEMA_GATE_WEAVE], 0.f, BS_CINEMA_GATE_WEAVE_MAX) * wscale : 0.f;
  float su = u, sv = v;
  bool warped = false;
  if (k1 != 0.f) {
    float sc = (1.f - k1 * r2) * (k1 < 0.f ? 1.f / (1.f - k1) : 1.f);
    su = 0.5f + (u - 0.5f) * sc; sv = 0.5f + (v - 0.5f) * sc; warped = true;
  }
  if (wamp > 0.f) {
    su += g_seed_tri(p.seed, 0xA511E9B3u, 0x63D83595u) * wamp / (float)p.w;
    sv += g_seed_tri(p.seed, 0xD1B54A35u, 0x94D049BBu) * wamp / (float)p.h;
    warped = true;
  }
  float sx = warped ? (su * (float)p.w - 0.5f) : (float)x;
  float sy = warped ? (sv * (float)p.h - 0.5f) : (float)y;
  size_t idx = (size_t)y * p.w + x;
  float4 s4 = warped ? g_field(p.src, p.w, p.h, sx, sy) : g_f4(p.src[idx]);
  float3 centre = warped ? g_fin_rgb(g_v3(s4.x, s4.y, s4.z)) : g_v3(s4.x, s4.y, s4.z);
  float3 c = centre;
  if (p.g[BS_CINEMA_DIFFUSION] > 0.f) {
    float d = fminf(0.76f, 0.51f * (float)p.h / 1080.f);
    float4 h0 = g_field(p.src, p.w, p.h, sx - d, sy - d), h1 = g_field(p.src, p.w, p.h, sx - d, sy + d);
    float4 h2 = g_field(p.src, p.w, p.h, sx + d, sy - d), h3 = g_field(p.src, p.w, p.h, sx + d, sy + d);
    float3 hv = g_sc(g_v3(h0.x + h1.x + h2.x + h3.x, h0.y + h1.y + h2.y + h3.y, h0.z + h1.z + h2.z + h3.z), 0.25f);
    c = g_mix(c, hv, fminf(1.f, p.g[BS_CINEMA_DIFFUSION]));
  }
  float mtf = g_clamp(p.g[BS_CINEMA_MTF_SOFT], 0.f, BS_CINEMA_MTF_SOFT_MAX);
  float csoft = g_clamp(p.g[BS_CINEMA_CORNER_SOFT], 0.f, BS_CINEMA_CORNER_SOFT_MAX);
  if (mtf > 0.f || csoft > 0.f) {
    float sig = (mtf + csoft * r2) * wscale;
    if (sig > 0.01f) {
      float step = fmaxf(1.f, sig * 0.85f), w1 = expf(-0.5f * step * step / (sig * sig));
      if (w1 >= 1e-5f) {
        auto ff = [&](float px, float py) { float4 q = g_field(p.src, p.w, p.h, px, py); return g_fin_rgb(g_v3(q.x, q.y, q.z)); };
        float3 acc = g_add(c, g_sc(g_add(g_add(ff(sx + step, sy), ff(sx - step, sy)), g_add(ff(sx, sy + step), ff(sx, sy - step))), w1));
        float wsum = 1.f + 4.f * w1, w2 = w1 * w1;
        if (w2 >= 1e-5f) {
          acc = g_add(acc, g_sc(g_add(g_add(ff(sx + step, sy + step), ff(sx + step, sy - step)), g_add(ff(sx - step, sy + step), ff(sx - step, sy - step))), w2));
          wsum += 4.f * w2;
        }
        if (sig > 1.8f) {
          float t = fminf(1.f, (sig - 1.8f) * 1.25f), w3 = w2 * w2 * t * t * (3.f - 2.f * t), s2 = 2.f * step;
          acc = g_add(acc, g_sc(g_add(g_add(ff(sx + s2, sy), ff(sx - s2, sy)), g_add(ff(sx, sy + s2), ff(sx, sy - s2))), w3));
          wsum += 4.f * w3;
        }
        c = g_sc(acc, 1.f / wsum);
      }
    }
  }
  if (p.g[BS_CINEMA_CA] > 0.f) {
    float k = fminf(BS_CINEMA_CA_DEVICE_MAX, p.g[BS_CINEMA_CA]) / fmaxf(1.e-6f, hypotf(dx, dy));
    float tang = g_smooth(0.88f, 1.f, sqrtf(r2));
    float a = k * (dx * r2 + (-dy * tang - dx * r2) * stock);
    float b = k * (dy * r2 + (dx * tang - dy * r2) * stock);
    if (isfinite(a) && isfinite(b)) {
      c.x = fmaxf(0.f, c.x + g_field(p.src, p.w, p.h, sx - a, sy - b).x - centre.x);
      c.z = fmaxf(0.f, c.z + g_field(p.src, p.w, p.h, sx + a, sy + b).z - centre.z);
    }
  }
  if (p.g[BS_CINEMA_AMB_STRENGTH] > 0.f) {
    float du = (u - p.g[BS_CINEMA_AMB_U]) * aspect, dv = v - p.g[BS_CINEMA_AMB_V];
    float rad = fminf(BS_CINEMA_AMB_RADIUS_MAX, fmaxf(BS_CINEMA_AMB_RADIUS_MIN, p.g[BS_CINEMA_AMB_RADIUS]));
    float3 am = g_v3(p.g[BS_CINEMA_AMB_R], p.g[BS_CINEMA_AMB_G], p.g[BS_CINEMA_AMB_B]);
    c = g_add(c, g_mul(g_sc(am, p.g[BS_CINEMA_AMB_STRENGTH] * expf(-(du * du + dv * dv) / (rad * rad))), g_sub(g_rgb(1.f), g_clip(c))));
  }
  bool sep_hal = isfinite(p.g[BS_CINEMA_HAL_THRESHOLD]) && p.g[BS_CINEMA_HAL_THRESHOLD] > 0.f;
  float hs = g_clamp(p.g[BS_CINEMA_HAL_SPREAD], 0.f, 1.f);
  if (p.tail) {
    float a = (sx + 0.5f) * 0.25f - 0.5f, b = (sy + 0.5f) * 0.25f - 0.5f;
    float4 t4 = g_field(p.tail, p.lw, p.lh, a, b), l4 = g_field(p.light, p.lw, p.lh, a, b);
    float3 tail3 = g_v3(t4.x, t4.y, t4.z);
    c = g_add(c, g_sc(g_mix(g_v3(l4.x, l4.y, l4.z), tail3, 0.45f), p.g[BS_CINEMA_BLOOM]));
    if (p.g[BS_CINEMA_HALATION] > 0.f) {
      float hst = sep_hal ? t4.w : g_dot(tail3, g_v3(0.55f, 0.35f, 0.1f));
      c = g_add(c, g_sc(g_v3(1.f, 0.26f, 0.08f), hst * p.g[BS_CINEMA_HALATION]));
    }
  } else if (p.light) {
    float4 a = g_field(p.light, p.lw, p.lh, (sx + 0.5f) * 0.5f - 0.5f, (sy + 0.5f) * 0.5f - 0.5f);
    c = g_add(c, g_sc(g_v3(a.x, a.y, a.z), p.g[BS_CINEMA_BLOOM]));
    if (p.g[BS_CINEMA_HALATION] > 0.f) {
      float3 red = g_mix(g_v3(1.f, 0.095f, 0.035f), g_v3(1.f, 0.025f, 0.009f), stock);
      if (hs > 0.f) red = g_mix(red, g_v3(1.f, 0.14f, 0.028f), hs * 0.55f);
      float st = sep_hal ? a.w : (a.w + (a.x - a.w) * (0.7f * stock));
      c = g_add(c, g_sc(red, p.g[BS_CINEMA_HALATION] * st));
    }
  }
  if (p.stop.active) c = g_add(c, g_diffraction(p, su, sv));
  float inv_f = 1.f / (1.f + p.falloff * r2);
  float3 exposed = g_sc(c, inv_f * inv_f);
  float flk = g_clamp(p.g[BS_CINEMA_FLICKER], 0.f, BS_CINEMA_FLICKER_MAX);
  if (flk > 0.f && p.seed) exposed = g_sc(exposed, fmaxf(1.f + g_seed_tri(p.seed, 0x3C6EF372u, 0xBB67AE85u) * flk, 0.5f));
  float ssat = g_clamp(p.g[BS_CINEMA_SUB_SAT], 0.f, BS_CINEMA_SUB_SAT_MAX);
  if (ssat > 0.f) {
    float3 ep = g_vmax(exposed, g_rgb(0.f));
    float mx = g_peak(ep), mn = g_lo3(ep), ch = mx > 1e-5f ? (mx - mn) / mx : 0.f;
    float hk = 1.f / (1.f + fmaxf(mx - 1.5f, 0.f) * 0.25f);
    exposed = g_sc(exposed, fmaxf(1.f - ssat * ch * ch * hk * 0.72f, 0.35f));
  }
  float3 view = p.g[BS_CINEMA_AGX_OCIO] > 0.5f ? g_agx_ocio(exposed, p.contrast) : g_agx_fast(exposed, p.contrast);
  if (stock > 0.f) view = g_mix(view, g_release_print(view), stock);
  float pw = g_clamp_s(p.g[BS_CINEMA_PRINT_WARMTH], -1.f, 1.f);
  float tl = g_clamp(p.g[BS_CINEMA_TOE_LIFT], 0.f, BS_CINEMA_TOE_LIFT_MAX);
  float tw = g_clamp_s(p.g[BS_CINEMA_TOE_WARMTH], -1.f, 1.f);
  if (pw != 0.f || tl > 0.f) view = g_print_chem(view, pw, tl, tw);
  // sRGB + tooth + grain + triangular dither -> BGRA8 (matches plate_bgra.h)
  float3 sr = g_v3(g_lin_to_srgb1(view.x), g_lin_to_srgb1(view.y), g_lin_to_srgb1(view.z));
  float tooth_amt = p.g[BS_CINEMA_TOOTH];
  if (tooth_amt > 0.001f) {
    float sc = 459.f / (float)p.h, ux = ((float)x + 0.5f) * sc, uy = ((float)y + 0.5f) * sc;
    sr = g_sc(sr, 1.f - 0.24f * tooth_amt * (1.f - g_sat(4.f * g_tooth(ux, uy, 4u) - 1.1f)));
    sr = g_add(sr, g_sc(g_sub(g_rgb(1.f), sr), 0.025f * tooth_amt * g_sat(2.6f - 4.f * g_tooth(ux, uy, 9u))));
  }
  float gr = p.g[BS_CINEMA_GRAIN];
  if (gr > 0.f) {
    float l = g_lum(sr), gsz = p.g[BS_CINEMA_GRAIN_SIZE], gch = p.g[BS_CINEMA_GRAIN_CHROMA];
    if (gsz > 0.f || gch > 0.f) {
      float dw = g_smooth(0.f, 0.14f, l) * (0.2f + 0.8f * (1.f - g_smooth(0.45f, 1.f, l))) * (1.f - l * l * l * l);
      float gs = fmaxf(fmaxf(fminf(12.f, fmaxf(0.f, gsz)), 1.f) * ((float)p.w / 1920.f), 0.75f);
      uint32_t s0 = g_scramble(p.seed ^ 0x243f6a88u);
      float ux = ((float)x + 0.5f) / gs, uy = ((float)y + 0.5f) / gs, lv = g_cloud(ux, uy, s0);
      float ch = g_sat(gch);
      float3 gn = g_rgb(lv);
      if (ch > 0.f) {
        float3 col = g_v3(g_cloud(ux + 17.3f, uy + 5.1f, s0 ^ 0x85ebca6bu),
                          g_cloud(ux + 3.7f, uy + 29.9f, s0 ^ 0xc2b2ae35u),
                          g_cloud(ux + 41.1f, uy + 13.7f, s0 ^ 0x27d4eb2fu));
        float nrm = 1.f / sqrtf(fmaxf(1.f - 2.f * ch * (1.f - ch), 0.25f));
        gn = g_mul(g_mix(g_rgb(lv), col, ch), g_sc(g_mix(g_rgb(1.f), g_v3(1.06f, 0.92f, 1.12f), ch), nrm));
      }
      sr = g_add(sr, g_sc(gn, gr * dw));
    } else {
      uint32_t a = g_scramble(p.seed), b = a ^ 0x85ebca6bu;
      float fine = g_rnd(x, y, a) + g_rnd(x, y, a ^ 0x9e3779b9u) - 1.f;
      float clump = g_rnd(x, y, b) + g_rnd(x + 1u, y, b) + g_rnd(x, y + 1u, b) + g_rnd(x + 1u, y + 1u, b);
      float gn = fine * 0.75f + (clump * 0.5f - 1.f) * 1.05f;
      float w0 = (1.f - l * l) * (0.4f + 0.6f * g_smooth(0.f, 0.2f, l));
      float dye = sqrtf(g_sat(4.f * l * (1.f - l))) * g_smooth(0.015f, 0.19f, l);
      sr = g_add(sr, g_rgb(gr * gn * (w0 + (dye - w0) * stock)));
    }
  }
  float delta = g_rnd(x, y, 0x51ed270bu) - g_rnd(x, y, 0xb5297a4du);
  auto u8 = [](float q) -> uint8_t { return (uint8_t)((q <= 0.f ? 0.f : (q >= 1.f ? 255.f : q * 255.f)) + 0.5f); };
  float dr = g_sat(fminf(sr.x, 1.f - sr.x) * 255.f) * (delta / 255.f);
  float dg = g_sat(fminf(sr.y, 1.f - sr.y) * 255.f) * (delta / 255.f);
  float db = g_sat(fminf(sr.z, 1.f - sr.z) * 255.f) * (delta / 255.f);
  uint8_t *dst = p.bgra + 4ull * idx;
  dst[0] = u8(sr.z + db); dst[1] = u8(sr.y + dg); dst[2] = u8(sr.x + dr); dst[3] = 255u;
}
