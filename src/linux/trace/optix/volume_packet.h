// POD descriptors for opt-in GPU volumetric transport (Fog, Air3D + god-rays,
// analytic OBB Vol3D/Medium3D null-scattering, and classic Plume3D fire/soot).
// Included by packet.h; no CUDA types cross the host/module boundary.
#pragma once
#include <stdint.h>

typedef struct {
  BsCamVec4 fog0, fog1, fog3, fog4, air0, air1;
  float fog_sun_inscatter, fog_anisotropy;
  uint32_t has_fog, has_air, has_shafts, has_fire;
} RtVolFog;

typedef struct {
  const uint32_t *data;
  const BsCamVec4 *bounds;
  uint64_t tex_obj;
  uint32_t nx, ny, nz, bx, by, bz, f16, pad;
} RtVolGrid;

typedef struct {
  BsCamVec4 bmin, bmax;
  BsCamVec4 center, half_extent;
  BsCamVec4 sigma_a_base, sigma_a_scale, emit_color;
  float majorant, sigma_s_scale, emit_scale, phase_g;
  uint32_t inst, vol_slot, flags, max_steps;
  uint32_t max_scatters, draw_mask, group, pad;
} RtNullVol;

typedef struct {
  BsCamVec4 origin, pitch;
  uint32_t nx, ny, nz, lamps;
  const BsCamVec4 *heat0;
  const BsCamVec4 *heat1;
  const BsCamVec4 *scatter;
  const BsCamVec4 *coal; // 2 * lamps: [2i]=(center, radius2), [2i+1]=(power, cdf)
  uint64_t heat0_tex, heat1_tex, scatter_tex;
} RtVolFire;

typedef struct {
  BsCamera camera;
  RtVolFog vol_fog;
  BsCamVec4 *output, *media;
  uint32_t width, height;
} RtShaftsJob;
