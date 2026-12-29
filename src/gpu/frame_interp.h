// Deterministic hierarchical anchored bidirectional optical-flow frame
// interpolator for premultiplied BGRA8 frames (midpoint t = 0.5).
// Uses forward (A->B) and backward (B->A) anchored block matching so moving
// silhouettes cannot escape into uniform backgrounds, then splats both flows
// onto a 16x16 midpoint grid with hole-fill, 3x3 median cleanup, and
// occlusion-aware bilinear warping. Pure C23 shared across Linux, macOS, Windows.
#pragma once
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
  const uint8_t *a, *b;
  uint8_t *out;
  uint32_t w, h;
  uint32_t w4, h4, w8, h8;
  uint32_t g4w, g4h, g8w, g8h;
  uint8_t *la4, *lb4, *la8, *lb8;
  float *fx8, *fy8, *bx8, *by8;
  float *fx4, *fy4, *bx4, *by4;
  uint32_t *fsad, *bsad;
  float *sx, *sy, *sw;
  float *mvx, *mvy;
  bool simple;
} BsInterpPlan;

static inline void bs_interp_free(BsInterpPlan *p) {
  free(p->la4); free(p->lb4); free(p->la8); free(p->lb8);
  free(p->fx8); free(p->fy8); free(p->bx8); free(p->by8);
  free(p->fx4); free(p->fy4); free(p->bx4); free(p->by4);
  free(p->fsad); free(p->bsad);
  free(p->sx); free(p->sy); free(p->sw);
  free(p->mvx); free(p->mvy);
  *p = (BsInterpPlan){0};
}

static inline uint8_t bs_interp_luma_bgra(const uint8_t *px) {
  // Rec.709 integer luma on BGRA8: (18*B + 183*G + 54*R + 128) >> 8
  return (uint8_t)((18u * px[0] + 183u * px[1] + 54u * px[2] + 128u) >> 8u);
}

static inline void bs_interp_down4_row(const BsInterpPlan *p, uint32_t y4) {
  uint32_t y0 = y4 * 4u, y1 = y0 + 4u < p->h ? y0 + 4u : p->h;
  uint32_t rh = y1 - y0;
  for (uint32_t x4 = 0; x4 < p->w4; ++x4) {
    uint32_t x0 = x4 * 4u, x1 = x0 + 4u < p->w ? x0 + 4u : p->w;
    uint32_t rw = x1 - x0, cnt = rh * rw;
    uint32_t sa = 0, sb = 0;
    for (uint32_t y = y0; y < y1; ++y) {
      size_t row = (size_t)y * p->w;
      for (uint32_t x = x0; x < x1; ++x) {
        size_t off = (row + x) * 4u;
        sa += bs_interp_luma_bgra(p->a + off);
        sb += bs_interp_luma_bgra(p->b + off);
      }
    }
    size_t idx = (size_t)y4 * p->w4 + x4;
    p->la4[idx] = (uint8_t)((sa + (cnt >> 1u)) / cnt);
    p->lb4[idx] = (uint8_t)((sb + (cnt >> 1u)) / cnt);
  }
}

static inline void bs_interp_build8(const BsInterpPlan *p) {
  for (uint32_t y8 = 0; y8 < p->h8; ++y8) {
    uint32_t y0 = y8 * 2u, y1 = y0 + 1u < p->h4 ? y0 + 1u : y0;
    for (uint32_t x8 = 0; x8 < p->w8; ++x8) {
      uint32_t x0 = x8 * 2u, x1 = x0 + 1u < p->w4 ? x0 + 1u : x0;
      size_t i00 = (size_t)y0 * p->w4 + x0, i10 = (size_t)y0 * p->w4 + x1;
      size_t i01 = (size_t)y1 * p->w4 + x0, i11 = (size_t)y1 * p->w4 + x1;
      size_t idx = (size_t)y8 * p->w8 + x8;
      p->la8[idx] = (uint8_t)((p->la4[i00] + p->la4[i10] + p->la4[i01] + p->la4[i11] + 2u) >> 2u);
      p->lb8[idx] = (uint8_t)((p->lb4[i00] + p->lb4[i10] + p->lb4[i01] + p->lb4[i11] + 2u) >> 2u);
    }
  }
}

static inline int bs_interp_clampi(int v, int lo, int hi) {
  return v < lo ? lo : (v > hi ? hi : v);
}

// Anchored SAD: template `src` stays fixed at (bx, by); `ref` shifts by (dx, dy).
static inline uint32_t bs_interp_sad(const uint8_t *src, const uint8_t *ref,
                                     int w, int h, int bx, int by, int bs,
                                     int dx, int dy) {
  uint32_t sum = 0;
  for (int j = 0; j < bs; ++j) {
    int y = bs_interp_clampi(by + j, 0, h - 1);
    int yr = bs_interp_clampi(y + dy, 0, h - 1);
    const uint8_t *rs = src + (size_t)y * (size_t)w;
    const uint8_t *rr = ref + (size_t)yr * (size_t)w;
    for (int i = 0; i < bs; ++i) {
      int x = bs_interp_clampi(bx + i, 0, w - 1);
      int xr = bs_interp_clampi(x + dx, 0, w - 1);
      int d = (int)rs[x] - (int)rr[xr];
      sum += (uint32_t)(d < 0 ? -d : d);
    }
  }
  return sum;
}

static inline void bs_interp_coarse_dir(const uint8_t *s8, const uint8_t *r8,
                                        int w, int h, uint32_t gy, uint32_t g8w,
                                        float *vx8, float *vy8) {
  int by = (int)(gy * 8u);
  for (uint32_t gx = 0; gx < g8w; ++gx) {
    int bx = (int)(gx * 8u);
    uint32_t best = bs_interp_sad(s8, r8, w, h, bx, by, 8, 0, 0);
    int bdx = 0, bdy = 0;
    if (best > 0u) {
      for (int dy = -10; dy <= 10; ++dy) {
        for (int dx = -10; dx <= 10; ++dx) {
          if (!dx && !dy) continue;
          uint32_t cost = bs_interp_sad(s8, r8, w, h, bx, by, 8, dx, dy)
                          + (uint32_t)((abs(dx) + abs(dy)) * 8);
          if (cost < best) { best = cost; bdx = dx; bdy = dy; }
        }
      }
    }
    size_t idx = (size_t)gy * g8w + gx;
    vx8[idx] = (float)bdx;
    vy8[idx] = (float)bdy;
  }
}

static inline void bs_interp_coarse_row(const BsInterpPlan *p, uint32_t gy) {
  int w = (int)p->w8, h = (int)p->h8;
  bs_interp_coarse_dir(p->la8, p->lb8, w, h, gy, p->g8w, p->fx8, p->fy8);
  bs_interp_coarse_dir(p->lb8, p->la8, w, h, gy, p->g8w, p->bx8, p->by8);
}

static inline void bs_interp_fine_dir(const uint8_t *s4, const uint8_t *r4,
                                      int w, int h, uint32_t gy, uint32_t g4w,
                                      uint32_t g8w, uint32_t g8h,
                                      const float *vx8, const float *vy8,
                                      float *vx4, float *vy4, uint32_t *sad4) {
  int by = (int)(gy * 4u) - 2;
  uint32_t cy = gy / 4u < g8h ? gy / 4u : g8h - 1u;
  for (uint32_t gx = 0; gx < g4w; ++gx) {
    int bx = (int)(gx * 4u) - 2;
    size_t idx = (size_t)gy * g4w + gx;
    uint32_t zcost = bs_interp_sad(s4, r4, w, h, bx, by, 8, 0, 0);
    if (zcost == 0u) {
      vx4[idx] = 0.f; vy4[idx] = 0.f; sad4[idx] = 0u;
      continue;
    }
    uint32_t cx = gx / 4u < g8w ? gx / 4u : g8w - 1u;
    int px = (int)lroundf(vx8[(size_t)cy * g8w + cx] * 2.f);
    int py = (int)lroundf(vy8[(size_t)cy * g8w + cx] * 2.f);
    uint32_t best = zcost;
    int bdx = 0, bdy = 0;
    for (int oy = -3; oy <= 3; ++oy) {
      for (int ox = -3; ox <= 3; ++ox) {
        int dx = bs_interp_clampi(px + ox, -24, 24);
        int dy = bs_interp_clampi(py + oy, -24, 24);
        if (!dx && !dy) continue;
        uint32_t cost = bs_interp_sad(s4, r4, w, h, bx, by, 8, dx, dy)
                        + (uint32_t)((abs(dx) + abs(dy)) * 6);
        if (cost < best) { best = cost; bdx = dx; bdy = dy; }
      }
    }
    float fx = (float)bdx, fy = (float)bdy;
    uint32_t c0 = bs_interp_sad(s4, r4, w, h, bx, by, 8, bdx, bdy);
    uint32_t cl = bs_interp_sad(s4, r4, w, h, bx, by, 8, bdx - 1, bdy);
    uint32_t cr = bs_interp_sad(s4, r4, w, h, bx, by, 8, bdx + 1, bdy);
    float dx_den = (float)(cl + cr) - 2.f * (float)c0;
    if (dx_den > 1.f) {
      float sub = 0.5f * ((float)cl - (float)cr) / dx_den;
      if (sub >= -0.5f && sub <= 0.5f) fx += sub;
    }
    uint32_t cu = bs_interp_sad(s4, r4, w, h, bx, by, 8, bdx, bdy - 1);
    uint32_t cd = bs_interp_sad(s4, r4, w, h, bx, by, 8, bdx, bdy + 1);
    float dy_den = (float)(cu + cd) - 2.f * (float)c0;
    if (dy_den > 1.f) {
      float sub = 0.5f * ((float)cu - (float)cd) / dy_den;
      if (sub >= -0.5f && sub <= 0.5f) fy += sub;
    }
    vx4[idx] = fx * 4.f;
    vy4[idx] = fy * 4.f;
    sad4[idx] = c0;
  }
}

static inline void bs_interp_fine_row(const BsInterpPlan *p, uint32_t gy) {
  int w = (int)p->w4, h = (int)p->h4;
  bs_interp_fine_dir(p->la4, p->lb4, w, h, gy, p->g4w, p->g8w, p->g8h,
                     p->fx8, p->fy8, p->fx4, p->fy4, p->fsad);
  bs_interp_fine_dir(p->lb4, p->la4, w, h, gy, p->g4w, p->g8w, p->g8h,
                     p->bx8, p->by8, p->bx4, p->by4, p->bsad);
}

static inline float bs_interp_med9(float v[9]) {
  for (int i = 1; i < 9; ++i) {
    float k = v[i];
    int j = i;
    while (j > 0 && v[j - 1] > k) { v[j] = v[j - 1]; --j; }
    v[j] = k;
  }
  return v[4];
}

// Splat forward and backward anchored flows onto the midpoint grid, fill any
// disocclusion holes from neighbors, and apply a 3x3 median filter.
static inline void bs_interp_median_flow(const BsInterpPlan *p) {
  int gw = (int)p->g4w, gh = (int)p->g4h;
  size_t gn = (size_t)gw * (size_t)gh;
  memset(p->sx, 0, gn * sizeof(float));
  memset(p->sy, 0, gn * sizeof(float));
  memset(p->sw, 0, gn * sizeof(float));
  for (int gy = 0; gy < gh; ++gy) {
    for (int gx = 0; gx < gw; ++gx) {
      size_t idx = (size_t)gy * (size_t)gw + (size_t)gx;
      float fvx = p->fx4[idx], fvy = p->fy4[idx];
      int tfx = bs_interp_clampi((int)lroundf((float)gx + 0.5f * fvx * (1.f / 16.f)), 0, gw - 1);
      int tfy = bs_interp_clampi((int)lroundf((float)gy + 0.5f * fvy * (1.f / 16.f)), 0, gh - 1);
      float wf = (1.f + (fabsf(fvx) + fabsf(fvy)) * 0.25f) / (1.f + (float)p->fsad[idx] * 0.01f);
      size_t tfi = (size_t)tfy * (size_t)gw + (size_t)tfx;
      p->sx[tfi] += 0.5f * fvx * wf;
      p->sy[tfi] += 0.5f * fvy * wf;
      p->sw[tfi] += wf;

      float bvx = p->bx4[idx], bvy = p->by4[idx];
      int tbx = bs_interp_clampi((int)lroundf((float)gx + 0.5f * bvx * (1.f / 16.f)), 0, gw - 1);
      int tby = bs_interp_clampi((int)lroundf((float)gy + 0.5f * bvy * (1.f / 16.f)), 0, gh - 1);
      float wb = (1.f + (fabsf(bvx) + fabsf(bvy)) * 0.25f) / (1.f + (float)p->bsad[idx] * 0.01f);
      size_t tbi = (size_t)tby * (size_t)gw + (size_t)tbx;
      p->sx[tbi] += -0.5f * bvx * wb;
      p->sy[tbi] += -0.5f * bvy * wb;
      p->sw[tbi] += wb;
    }
  }
  for (size_t i = 0; i < gn; ++i) {
    if (p->sw[i] > 0.f) { p->sx[i] /= p->sw[i]; p->sy[i] /= p->sw[i]; }
  }
  // Fill any empty midpoint cells from populated 3x3 neighbors.
  for (int gy = 0; gy < gh; ++gy) {
    for (int gx = 0; gx < gw; ++gx) {
      size_t idx = (size_t)gy * (size_t)gw + (size_t)gx;
      if (p->sw[idx] > 0.f) continue;
      float ax = 0.f, ay = 0.f, cnt = 0.f;
      for (int dy = -1; dy <= 1; ++dy) {
        int ny = bs_interp_clampi(gy + dy, 0, gh - 1);
        for (int dx = -1; dx <= 1; ++dx) {
          int nx = bs_interp_clampi(gx + dx, 0, gw - 1);
          size_t ni = (size_t)ny * (size_t)gw + (size_t)nx;
          if (p->sw[ni] > 0.f) { ax += p->sx[ni]; ay += p->sy[ni]; cnt += 1.f; }
        }
      }
      if (cnt > 0.f) { p->sx[idx] = ax / cnt; p->sy[idx] = ay / cnt; }
    }
  }
  for (int gy = 0; gy < gh; ++gy) {
    for (int gx = 0; gx < gw; ++gx) {
      float wx[9], wy[9];
      int k = 0;
      for (int dy = -1; dy <= 1; ++dy) {
        int ny = bs_interp_clampi(gy + dy, 0, gh - 1);
        for (int dx = -1; dx <= 1; ++dx) {
          int nx = bs_interp_clampi(gx + dx, 0, gw - 1);
          size_t ni = (size_t)ny * (size_t)gw + (size_t)nx;
          wx[k] = p->sx[ni]; wy[k] = p->sy[ni]; ++k;
        }
      }
      size_t out = (size_t)gy * (size_t)gw + (size_t)gx;
      p->mvx[out] = bs_interp_med9(wx);
      p->mvy[out] = bs_interp_med9(wy);
    }
  }
}

static inline void bs_interp_sample_bgra(const uint8_t *img, uint32_t w, uint32_t h,
                                         float fx, float fy, float out[4]) {
  if (fx < 0.f) fx = 0.f;
  if (fx > (float)(w - 1u)) fx = (float)(w - 1u);
  if (fy < 0.f) fy = 0.f;
  if (fy > (float)(h - 1u)) fy = (float)(h - 1u);
  uint32_t x0 = (uint32_t)fx, y0 = (uint32_t)fy;
  uint32_t x1 = x0 + 1u < w ? x0 + 1u : x0;
  uint32_t y1 = y0 + 1u < h ? y0 + 1u : y0;
  float tx = fx - (float)x0, ty = fy - (float)y0;
  const uint8_t *p00 = img + ((size_t)y0 * w + x0) * 4u;
  const uint8_t *p10 = img + ((size_t)y0 * w + x1) * 4u;
  const uint8_t *p01 = img + ((size_t)y1 * w + x0) * 4u;
  const uint8_t *p11 = img + ((size_t)y1 * w + x1) * 4u;
  float w00 = (1.f - tx) * (1.f - ty), w10 = tx * (1.f - ty);
  float w01 = (1.f - tx) * ty, w11 = tx * ty;
  for (int c = 0; c < 4; ++c)
    out[c] = p00[c] * w00 + p10[c] * w10 + p01[c] * w01 + p11[c] * w11;
}

static inline void bs_interp_warp_row(const BsInterpPlan *p, uint32_t y) {
  uint8_t *restrict dst = p->out + (size_t)y * p->w * 4u;
  const uint8_t *restrict ra = p->a + (size_t)y * p->w * 4u;
  const uint8_t *restrict rb = p->b + (size_t)y * p->w * 4u;
  if (p->simple) {
    for (size_t i = 0; i < (size_t)p->w * 4u; ++i)
      dst[i] = (uint8_t)(((uint32_t)ra[i] + (uint32_t)rb[i] + 1u) >> 1u);
    return;
  }
  float gy_f = ((float)y + 0.5f) * (1.f / 16.f) - 0.5f;
  int gy0 = bs_interp_clampi((int)floorf(gy_f), 0, (int)p->g4h - 1);
  int gy1 = bs_interp_clampi(gy0 + 1, 0, (int)p->g4h - 1);
  float ty = (gy_f < 0.f || gy_f >= (float)(p->g4h - 1u)) ? 0.f : (gy_f - floorf(gy_f));
  const float *vx_r0 = p->mvx + (size_t)gy0 * p->g4w;
  const float *vx_r1 = p->mvx + (size_t)gy1 * p->g4w;
  const float *vy_r0 = p->mvy + (size_t)gy0 * p->g4w;
  const float *vy_r1 = p->mvy + (size_t)gy1 * p->g4w;
  for (uint32_t x = 0; x < p->w; ++x) {
    float gx_f = ((float)x + 0.5f) * (1.f / 16.f) - 0.5f;
    int gx0 = bs_interp_clampi((int)floorf(gx_f), 0, (int)p->g4w - 1);
    int gx1 = bs_interp_clampi(gx0 + 1, 0, (int)p->g4w - 1);
    float tx = (gx_f < 0.f || gx_f >= (float)(p->g4w - 1u)) ? 0.f : (gx_f - floorf(gx_f));
    float vx = (vx_r0[gx0] * (1.f - tx) + vx_r0[gx1] * tx) * (1.f - ty) +
               (vx_r1[gx0] * (1.f - tx) + vx_r1[gx1] * tx) * ty;
    float vy = (vy_r0[gx0] * (1.f - tx) + vy_r0[gx1] * tx) * (1.f - ty) +
               (vy_r1[gx0] * (1.f - tx) + vy_r1[gx1] * tx) * ty;
    const uint8_t *pa = ra + (size_t)x * 4u, *pb = rb + (size_t)x * 4u;
    uint8_t *po = dst + (size_t)x * 4u;
    if (fabsf(vx) < 0.05f && fabsf(vy) < 0.05f) {
      for (int c = 0; c < 4; ++c)
        po[c] = (uint8_t)(((uint32_t)pa[c] + (uint32_t)pb[c] + 1u) >> 1u);
      continue;
    }
    float ca[4], cb[4];
    bs_interp_sample_bgra(p->a, p->w, p->h, (float)x - vx, (float)y - vy, ca);
    bs_interp_sample_bgra(p->b, p->w, p->h, (float)x + vx, (float)y + vy, cb);
    float wdiff = fabsf(ca[0] - cb[0]) + fabsf(ca[1] - cb[1]) + fabsf(ca[2] - cb[2]);
    float udiff = (float)(abs((int)pa[0] - (int)pb[0]) + abs((int)pa[1] - (int)pb[1]) +
                          abs((int)pa[2] - (int)pb[2]));
    float blend = 0.f;
    if (wdiff > udiff + 24.f) {
      float excess = (wdiff - udiff - 24.f) * (1.f / 96.f);
      blend = excess > 1.f ? 1.f : excess;
    }
    for (int c = 0; c < 4; ++c) {
      float wm = 0.5f * (ca[c] + cb[c]);
      float um = 0.5f * ((float)pa[c] + (float)pb[c]);
      float v = wm + (um - wm) * blend;
      po[c] = (uint8_t)(v <= 0.f ? 0.f : (v >= 255.f ? 255.f : v + 0.5f));
    }
  }
}

static inline int bs_interp_setup(BsInterpPlan *p, const uint8_t *a, const uint8_t *b,
                                  uint8_t *out, uint32_t w, uint32_t h, float cut_thresh) {
  *p = (BsInterpPlan){.a = a, .b = b, .out = out, .w = w, .h = h};
  if (w < 64u || h < 64u) {
    uint64_t diff = 0;
    size_t n = (size_t)w * h;
    for (size_t i = 0; i < n; ++i) {
      int d = (int)bs_interp_luma_bgra(a + 4u * i) - (int)bs_interp_luma_bgra(b + 4u * i);
      diff += (uint64_t)(d < 0 ? -d : d);
    }
    float mad = (float)diff / (255.f * (float)n);
    if (cut_thresh > 0.f && mad > cut_thresh) return 2;
    p->simple = true;
    return 1;
  }
  p->w4 = (w + 3u) / 4u; p->h4 = (h + 3u) / 4u;
  p->w8 = (p->w4 + 1u) / 2u; p->h8 = (p->h4 + 1u) / 2u;
  p->g4w = (p->w4 + 3u) / 4u; p->g4h = (p->h4 + 3u) / 4u;
  p->g8w = (p->w8 + 7u) / 8u; p->g8h = (p->h8 + 7u) / 8u;
  size_t n4 = (size_t)p->w4 * p->h4, n8 = (size_t)p->w8 * p->h8;
  size_t g4 = (size_t)p->g4w * p->g4h, g8 = (size_t)p->g8w * p->g8h;
  p->la4 = malloc(n4); p->lb4 = malloc(n4);
  p->la8 = malloc(n8); p->lb8 = malloc(n8);
  p->fx8 = malloc(g8 * sizeof(float)); p->fy8 = malloc(g8 * sizeof(float));
  p->bx8 = malloc(g8 * sizeof(float)); p->by8 = malloc(g8 * sizeof(float));
  p->fx4 = malloc(g4 * sizeof(float)); p->fy4 = malloc(g4 * sizeof(float));
  p->bx4 = malloc(g4 * sizeof(float)); p->by4 = malloc(g4 * sizeof(float));
  p->fsad = malloc(g4 * sizeof(uint32_t)); p->bsad = malloc(g4 * sizeof(uint32_t));
  p->sx = malloc(g4 * sizeof(float)); p->sy = malloc(g4 * sizeof(float)); p->sw = malloc(g4 * sizeof(float));
  p->mvx = malloc(g4 * sizeof(float)); p->mvy = malloc(g4 * sizeof(float));
  if (!p->la4 || !p->lb4 || !p->la8 || !p->lb8 ||
      !p->fx8 || !p->fy8 || !p->bx8 || !p->by8 ||
      !p->fx4 || !p->fy4 || !p->bx4 || !p->by4 ||
      !p->fsad || !p->bsad || !p->sx || !p->sy || !p->sw || !p->mvx || !p->mvy) {
    bs_interp_free(p);
    return 0;
  }
  return 1;
}

static inline bool bs_interp_is_cut(const BsInterpPlan *p, float cut_thresh) {
  if (!(cut_thresh > 0.f)) return false;
  size_t n = (size_t)p->w8 * p->h8;
  uint64_t diff = 0;
  for (size_t i = 0; i < n; ++i) {
    int d = (int)p->la8[i] - (int)p->lb8[i];
    diff += (uint64_t)(d < 0 ? -d : d);
  }
  return ((float)diff / (255.f * (float)n)) > cut_thresh;
}

static inline uint64_t bs_interp_query_env(uint8_t *out, uint64_t out_len) {
  if (!out || out_len < 8u) return 0uLL;
  uint32_t step = 1u;
  float cut = 0.14f;
  const char *s = getenv("BLOODSHOT_FRAME_INTERP");
  if (s && s[0]) {
    while (*s == ' ' || *s == '\t') ++s;
    if (strcmp(s, "1") == 0) step = 1u;
    else if (strcmp(s, "2") == 0) step = 2u;
    else return 0uLL;
  }
  const char *c = getenv("BLOODSHOT_FRAME_INTERP_CUT");
  if (c && c[0]) {
    char *end = NULL;
    float v = strtof(c, &end);
    while (end && (*end == ' ' || *end == '\t')) ++end;
    if (!end || *end != '\0' || !isfinite(v) || v < 0.f || v > 1.f) return 0uLL;
    cut = v;
  }
  memcpy(out, &step, 4u);
  memcpy(out + 4u, &cut, 4u);
  return 1uLL;
}
