// Map bindings use the validated Map3D indices and per-axis addressing
// flags. A single image can be bound in both colour and linear roles.
#pragma once
#include "../../../gpu/pathtrace_map_abi.h"

typedef struct {
  uint32_t albedo,normal,roughness,metal_rough,emission,metal,coat_rough,ao,wetness;
  uint32_t alpha,profile; // IES angular lookup or projected gobo
  float scale,cutoff,normal_strength,flip_y,ao_strength,radius,water;
} RtMaps;

typedef struct {
  uint32_t width,height,levels,f16;
  const void *level[15];
  uint64_t tex;
} RtImage;

static inline
#ifdef __CUDACC__
__host__ __device__
#endif
uint32_t rt_image_index(uint32_t binding,bool color) {
  return 2*((binding&BS_MAP_BIND_MASK)-1)+color;
}
