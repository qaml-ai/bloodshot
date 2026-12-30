// POD descriptors for opt-in CUDA post-OIDN HDR upscale, bloom/glow, aperture
// diffraction, AgX/OCIO develop, and sRGB+grain+dither -> BGRA8 pack
// (BLOODSHOT_OPTIX_GPU_GRADE=1). Included by packet.h; no CUDA headers.
#pragma once
#include <stdint.h>
#include "../../../gpu/cinema_abi.h"

typedef struct {
  const BsCamVec4 *src;
  BsCamVec4 *dst;
  uint32_t sw, sh, dw, dh, zero_w;
} RtUpscaleJob;

typedef struct {
  float cx, cy, rms, flux, core, bundle, scale;
  uint32_t w, h, active, pad;
} RtGradeStop;

typedef struct {
  const BsCamVec4 *src;
  uint8_t *bgra;
  uint32_t width, height, seed, stellar;
  float g[BS_CINEMA_SLOTS];
} RtGradeJob;

typedef struct {
  const BsCamVec4 *src;
  const BsCamVec4 *light;
  const BsCamVec4 *tail;
  const BsCamVec4 *ap_spread;
  uint8_t *bgra;
  uint32_t w, h, lw, lh, seed;
  float falloff, contrast;
  RtGradeStop stop;
  float g[BS_CINEMA_SLOTS];
} RtGradeDevParams;

typedef struct {
  const BsCamVec4 *output, *glossy;
  const void *guide_raw;
  const uint8_t *emitter_flags;
  void *dst_col, *dst_alb, *dst_nrm;
  BsCamVec4 *saved_rgb;
  uint32_t ox, oy, w, h, full_w, draw_count;
  uint32_t split, f32, mist, allow_bypass;
} RtOidnPackJob;

typedef struct {
  const void *src_col;
  const BsCamVec4 *saved_rgb;
  BsCamVec4 *output;
  float *resolved_out;
  uint32_t ox, oy, w, h, full_w, f32;
} RtOidnUnpackJob;
