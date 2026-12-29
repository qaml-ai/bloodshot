// Direct pure-3D sRGB + film-grain + triangular-dither -> BGRA8 pack and
// L1-resident LUTs for AgX pow(2.2) and sRGB transfer. Matches shutter.wgsl.inc
// finish_plate() and display.wgsl.inc srgb()/grain()/dither() bit-for-bit.
#pragma once
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "../gpu/cinema_abi.h"
#include "../gpu/color_transfer_abi.h"
#include "rows.h"
#include "trace/math3.h"

enum { PlateLutN = 4096 };
static pthread_once_t g_plate_lut_once = PTHREAD_ONCE_INIT;
static float g_pow22_lut[PlateLutN + 1];
static float g_srgb_lut[PlateLutN + 1];

static void plate_lut_init(void) {
  for (int i = 0; i <= PlateLutN; ++i) {
    float x = (float)i * (1.f / (float)PlateLutN);
    g_pow22_lut[i] = powf(x, (float)BS_AGX_GAMMA);
    float s = x <= (float)BS_SRGB_LIN_KNEE
                  ? (float)BS_SRGB_SLOPE * x
                  : (float)BS_SRGB_SCALE * powf(x, 1.f / (float)BS_SRGB_GAMMA) -
                        (float)BS_SRGB_OFFSET;
    g_srgb_lut[i] = s;
  }
}

static inline void plate_ensure_luts(void) {
  pthread_once(&g_plate_lut_once, plate_lut_init);
}

static inline float plate_lut_eval(const float *lut, float x) {
  if (!(x > 0.f)) return 0.f;
  if (x >= 1.f) return 1.f;
  float t = x * (float)PlateLutN;
  int i = (int)t;
  float f = t - (float)i;
  return lut[i] + (lut[i + 1] - lut[i]) * f;
}

static inline V plate_pow22(V c) {
  return v3(plate_lut_eval(g_pow22_lut, c.x),
            plate_lut_eval(g_pow22_lut, c.y),
            plate_lut_eval(g_pow22_lut, c.z));
}

static inline float plate_srgb1(float x) {
  if (!(x > 0.f)) return 0.f;
  if (x <= (float)BS_SRGB_LIN_KNEE) return (float)BS_SRGB_SLOPE * x;
  if (x >= 1.f) return 1.f;
  return plate_lut_eval(g_srgb_lut, x);
}

static inline V plate_srgb(V c) {
  return v3(plate_srgb1(c.x), plate_srgb1(c.y), plate_srgb1(c.z));
}

static inline uint32_t plate_scramble(uint32_t a) {
  uint32_t x = (a ^ (a >> 16u)) * 0x7feb352du;
  x = (x ^ (x >> 15u)) * 0x846ca68bu;
  return x ^ (x >> 16u);
}

static inline float plate_rnd(uint32_t x, uint32_t y, uint32_t key) {
  return (float)(plate_scramble(x + plate_scramble(y + key)) >> 8u) * (1.f / 16777216.f);
}

static inline float plate_lattice(float ux, float uy, uint32_t k) {
  float fx = floorf(ux), fy = floorf(uy);
  uint32_t ix = (uint32_t)(fx + 8192.f), iy = (uint32_t)(fy + 8192.f);
  float tx = ux - fx, ty = uy - fy;
  float dx = tx * tx * (3.f - 2.f * tx), dy = ty * ty * (3.f - 2.f * ty);
  float a = plate_rnd(ix, iy, k) + (plate_rnd(ix + 1u, iy, k) - plate_rnd(ix, iy, k)) * dx;
  float b = plate_rnd(ix, iy + 1u, k) + (plate_rnd(ix + 1u, iy + 1u, k) - plate_rnd(ix, iy + 1u, k)) * dx;
  return a + (b - a) * dy;
}

static inline float plate_tooth(float ux, float uy, uint32_t key) {
  float n0 = (plate_lattice(ux, uy, plate_scramble(key * 3u + 1u)) +
              .5f * plate_lattice(2.f * ux + 7.31f, 2.f * uy + 7.31f, plate_scramble(key * 3u + 1u) ^ 0x68e31da4u)) / 1.5f;
  float n1 = (plate_lattice(ux, uy, plate_scramble(key * 3u + 2u)) +
              .5f * plate_lattice(2.f * ux + 7.31f, 2.f * uy + 7.31f, plate_scramble(key * 3u + 2u) ^ 0x68e31da4u)) / 1.5f;
  float n2 = (plate_lattice(ux, uy, plate_scramble(key * 3u + 3u)) +
              .5f * plate_lattice(2.f * ux + 7.31f, 2.f * uy + 7.31f, plate_scramble(key * 3u + 3u) ^ 0x68e31da4u)) / 1.5f;
  return .5f + .7f * (.2126f * n0 + .7152f * n1 + .0722f * n2 - .5f);
}

static inline float plate_grain(uint32_t x, uint32_t y, uint32_t seed) {
  uint32_t a = plate_scramble(seed), b = a ^ 0x85ebca6bu;
  float fine = plate_rnd(x, y, a) + plate_rnd(x, y, a ^ 0x9e3779b9u) - 1.f;
  float clump = plate_rnd(x, y, b) + plate_rnd(x + 1u, y, b) +
                plate_rnd(x, y + 1u, b) + plate_rnd(x + 1u, y + 1u, b);
  return fine * .75f + (clump * .5f - 1.f) * 1.05f;
}

static inline float plate_qnoise(float ux, float uy, uint32_t k) {
  float flx = floorf(ux), fly = floorf(uy);
  float fx = ux - flx, fy = uy - fly;
  float dx = fx * fx * fx * (fx * (fx * 6.f - 15.f) + 10.f);
  float dy = fy * fy * fy * (fy * (fy * 6.f - 15.f) + 10.f);
  uint32_t ix = (uint32_t)((int32_t)flx + 1048576);
  uint32_t iy = (uint32_t)((int32_t)fly + 1048576);
  uint32_t hy0 = plate_scramble(iy + k), hy1 = plate_scramble(iy + 1u + k);
  float a = (float)(plate_scramble(ix + hy0) >> 8u) +
            ((float)(plate_scramble(ix + 1u + hy0) >> 8u) - (float)(plate_scramble(ix + hy0) >> 8u)) * dx;
  float b = (float)(plate_scramble(ix + hy1) >> 8u) +
            ((float)(plate_scramble(ix + 1u + hy1) >> 8u) - (float)(plate_scramble(ix + hy1) >> 8u)) * dx;
  float vx = 1.f - 2.f * dx * (1.f - dx), vy = 1.f - 2.f * dy * (1.f - dy);
  return ((a + (b - a) * dy) * (1.f / 16777216.f) - .5f) / sqrtf(vx * vy);
}

static inline float plate_cloud(float ux, float uy, uint32_t k) {
  float sx = plate_rnd(17u, 53u, k) * 256.f, sy = plate_rnd(97u, 131u, k) * 256.f;
  float q1x = .9238795f * ux + .3826834f * uy + sx;
  float q1y = -.3826834f * ux + .9238795f * uy + sy;
  float q2x = (.7986355f * ux - .601815f * uy) * .52f + sy + 31.7f;
  float q2y = (.601815f * ux + .7986355f * uy) * .52f + sx + 19.3f;
  return (plate_qnoise(q1x, q1y, k) + .55f * plate_qnoise(q2x, q2y, k ^ 0x9e3779b9u)) * 1.3077f;
}

static inline V plate_grain_rgb(uint32_t x, uint32_t y, float w, float sz, float ch, uint32_t seed) {
  float gs = fmaxf(fmaxf(sz, 1.f) * (w / 1920.f), .75f);
  uint32_t s = plate_scramble(seed ^ 0x243f6a88u);
  float ux = ((float)x + .5f) / gs, uy = ((float)y + .5f) / gs;
  float luma = plate_cloud(ux, uy, s);
  if (ch <= 0.f) return rgb(luma);
  V col = v3(plate_cloud(ux + 17.3f, uy + 5.1f, s ^ 0x85ebca6bu),
             plate_cloud(ux + 3.7f, uy + 29.9f, s ^ 0xc2b2ae35u),
             plate_cloud(ux + 41.1f, uy + 13.7f, s ^ 0x27d4eb2fu));
  float nrm = 1.f / sqrtf(fmaxf(1.f - 2.f * ch * (1.f - ch), .25f));
  V wt = mix(rgb(1.f), v3(1.06f, .92f, 1.12f), ch);
  return mix(rgb(luma), col, ch) * (wt * nrm);
}

static inline uint8_t plate_u8(float v) {
  float s = v <= 0.f ? 0.f : (v >= 1.f ? 255.f : v * 255.f);
  return (uint8_t)(s + .5f);
}

static inline void plate_finish_bgra(uint32_t x, uint32_t y, uint32_t w, uint32_t h,
                                     V lin, const float *g, uint32_t seed, uint8_t *dst) {
  V c = plate_srgb(clip(lin));
  float tooth_amt = g[BS_CINEMA_TOOTH];
  if (tooth_amt > .001f) {
    float s = 459.f / (float)h;
    float ux = ((float)x + .5f) * s, uy = ((float)y + .5f) * s;
    c *= 1.f - .24f * tooth_amt * (1.f - sat(4.f * plate_tooth(ux, uy, 4u) - 1.1f));
    c += .025f * tooth_amt * sat(2.6f - 4.f * plate_tooth(ux, uy, 9u)) * (rgb(1.f) - c);
  }
  float gr = g[BS_CINEMA_GRAIN];
  if (gr > 0.f) {
    float l = lum(c);
    float gsz = g[BS_CINEMA_GRAIN_SIZE], gch = g[BS_CINEMA_GRAIN_CHROMA];
    if (gsz > 0.f || gch > 0.f) {
      float sin_w = smooth(0.f, .14f, l);
      float hi_w = 1.f - smooth(.45f, 1.f, l);
      float l2 = l * l;
      float dw = sin_w * (.2f + .8f * hi_w) * (1.f - l2 * l2);
      float sz = fminf(12.f, fmaxf(0.f, gsz));
      float ch = sat(gch);
      c += plate_grain_rgb(x, y, (float)w, sz, ch, seed) * (gr * dw);
    } else {
      float stock = sat(g[BS_CINEMA_STOCK]);
      float w0 = (1.f - l * l) * (.4f + .6f * smooth(0.f, .2f, l));
      float dye = sqrtf(sat(4.f * l * (1.f - l))) * smooth(.015f, .19f, l);
      c += gr * plate_grain(x, y, seed) * lerp(w0, dye, stock);
    }
  }
  float delta = plate_rnd(x, y, 0x51ed270bu) - plate_rnd(x, y, 0xb5297a4du);
  float dr = sat(fminf(c.x, 1.f - c.x) * 255.f) * (delta / 255.f);
  float dg = sat(fminf(c.y, 1.f - c.y) * 255.f) * (delta / 255.f);
  float db = sat(fminf(c.z, 1.f - c.z) * 255.f) * (delta / 255.f);
  dst[0] = plate_u8(c.z + db);
  dst[1] = plate_u8(c.y + dg);
  dst[2] = plate_u8(c.x + dr);
  dst[3] = 255u;
}

static inline bool plate_trace_scale(float *out_scale, char *err, size_t err_cap) {
  *out_scale = 1.f;
  const char *s = getenv("BLOODSHOT_TRACE_SCALE");
  if (!s || !s[0]) return true;
  char *end = NULL;
  float v = strtof(s, &end);
  while (end && (*end == ' ' || *end == '\t')) ++end;
  if (!end || *end != '\0' || !isfinite(v) || v < 0.25f || v > 1.0f) {
    snprintf(err, err_cap, "invalid BLOODSHOT_TRACE_SCALE '%s' (expected 0.25..1.0)", s);
    return false;
  }
  *out_scale = v;
  return true;
}

typedef struct {
  const V4 *src;
  V4 *dst;
  unsigned sw, sh, dw, dh;
} PlateUpJob;

static inline void plate_cr_weights(float t, float w[4]) {
  float t2 = t * t, t3 = t2 * t;
  w[0] = -.5f * t + t2 - .5f * t3;
  w[1] = 1.f - 2.5f * t2 + 1.5f * t3;
  w[2] = .5f * t + 2.f * t2 - 1.5f * t3;
  w[3] = -.5f * t2 + .5f * t3;
}

static inline V4 plate_cr_clamp4(V4 v, V4 a, V4 b) {
  V4 lo_v = {fminf(a.x, b.x), fminf(a.y, b.y), fminf(a.z, b.z), fminf(a.w, b.w)};
  V4 hi_v = {fmaxf(a.x, b.x), fmaxf(a.y, b.y), fmaxf(a.z, b.z), fmaxf(a.w, b.w)};
  return (V4){fminf(hi_v.x, fmaxf(lo_v.x, v.x)),
              fminf(hi_v.y, fmaxf(lo_v.y, v.y)),
              fminf(hi_v.z, fmaxf(lo_v.z, v.z)),
              fminf(hi_v.w, fmaxf(lo_v.w, v.w))};
}

static void plate_upscale_h_row(void *ctx, unsigned y) {
  const PlateUpJob *j = ctx;
  const V4 *restrict sr = j->src + (size_t)y * j->sw;
  V4 *restrict dr = j->dst + (size_t)y * j->dw;
  const float ratio = (float)j->sw / (float)j->dw;
  const int max_x = (int)j->sw - 1;
  for (unsigned x = 0; x < j->dw; ++x) {
    float u = ((float)x + .5f) * ratio - .5f;
    int ix = (int)floorf(u);
    float f = u - (float)ix;
    int i0 = ix - 1 < 0 ? 0 : (ix - 1 > max_x ? max_x : ix - 1);
    int i1 = ix < 0 ? 0 : (ix > max_x ? max_x : ix);
    int i2 = ix + 1 < 0 ? 0 : (ix + 1 > max_x ? max_x : ix + 1);
    int i3 = ix + 2 < 0 ? 0 : (ix + 2 > max_x ? max_x : ix + 2);
    float w[4];
    plate_cr_weights(f, w);
    V4 c0 = sr[i0], c1 = sr[i1], c2 = sr[i2], c3 = sr[i3];
    V4 sum = w[0] * c0 + w[1] * c1 + w[2] * c2 + w[3] * c3;
    dr[x] = plate_cr_clamp4(sum, c1, c2);
  }
}

static void plate_upscale_v_row(void *ctx, unsigned y) {
  const PlateUpJob *j = ctx;
  const float ratio = (float)j->sh / (float)j->dh;
  const int max_y = (int)j->sh - 1;
  float v = ((float)y + .5f) * ratio - .5f;
  int iy = (int)floorf(v);
  float f = v - (float)iy;
  int j0 = iy - 1 < 0 ? 0 : (iy - 1 > max_y ? max_y : iy - 1);
  int j1 = iy < 0 ? 0 : (iy > max_y ? max_y : iy);
  int j2 = iy + 1 < 0 ? 0 : (iy + 1 > max_y ? max_y : iy + 1);
  int j3 = iy + 2 < 0 ? 0 : (iy + 2 > max_y ? max_y : iy + 2);
  float w[4];
  plate_cr_weights(f, w);
  const V4 *restrict r0 = j->src + (size_t)j0 * j->dw;
  const V4 *restrict r1 = j->src + (size_t)j1 * j->dw;
  const V4 *restrict r2 = j->src + (size_t)j2 * j->dw;
  const V4 *restrict r3 = j->src + (size_t)j3 * j->dw;
  V4 *restrict dr = j->dst + (size_t)y * j->dw;
  for (unsigned x = 0; x < j->dw; ++x) {
    V4 c0 = r0[x], c1 = r1[x], c2 = r2[x], c3 = r3[x];
    V4 sum = w[0] * c0 + w[1] * c1 + w[2] * c2 + w[3] * c3;
    dr[x] = plate_cr_clamp4(sum, c1, c2);
  }
}

static inline void plate_upscale_hdr(const V4 *src, unsigned sw, unsigned sh,
                                     V4 *tmp, V4 *dst, unsigned dw, unsigned dh) {
  PlateUpJob jh = {src, tmp, sw, sh, dw, sh};
  bs_rows(sh, plate_upscale_h_row, &jh);
  PlateUpJob jv = {tmp, dst, dw, sh, dw, dh};
  bs_rows(dh, plate_upscale_v_row, &jv);
}
