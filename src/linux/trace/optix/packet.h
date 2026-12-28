// Private ABI of the optional Linux module. Only POD crosses dlopen or is
// copied into launch parameters. No CUDA type leaks into the film's link.
#pragma once
#include <stdint.h>
#ifdef __CUDACC__
#define _Static_assert static_assert
#endif
#include "../../../gpu/pathtrace_camera_abi.h"
#include "../../../gpu/pathtrace_draw_abi.h"
#ifdef __CUDACC__
#undef _Static_assert
#endif

typedef struct {
  BsCamVec4 x,y,z,origin,base,emit,dual_x,dual_y,dual_z,cone;
  float base_ior,coat,coat_rough,coat_ior,specular;
  float area,pmf,cdf,one_sided;
  uint32_t mesh,mask,kind,light;
} RtDraw;
typedef struct {
  BsCamVec4 normal,tint,local;
  float z,rough,second;
  uint32_t id;
} RtGuide;
typedef struct {
  BsCamera camera;
  uint64_t tree;
  const RtDraw *draws;
  const float *vertices;
  const uint32_t *indices,*spans;
  const uint16_t *sobol;
  const void *energy;
  const BsCamVec4 *backdrop,*sky;
  const double *cdf;
  BsCamVec4 *output,*glossy;
  RtGuide *guide;
  uint32_t width,height,count,lights,white;
  uint32_t sky_width,sky_height;
  float sky_pick;
} RtLaunch;

typedef struct {
  RtLaunch launch;
  uint32_t nv,ni,ns;
} RtFrame;

// Bump when changing a field's meaning even if sizeof stays the same.
#define BS_OPTIX_ABI ((1ull<<48) | (sizeof(RtFrame)<<24) | (sizeof(RtDraw)<<8) | sizeof(RtGuide))
typedef int RtRender(uint64_t abi,const RtFrame *frame,char *message,size_t capacity);
