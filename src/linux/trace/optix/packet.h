// Private ABI of the optional Linux module. Only POD crosses dlopen or is
// copied into launch parameters. No CUDA type leaks into the film's link.
#pragma once
#include <stdint.h>
#ifdef __CUDACC__
#define _Static_assert static_assert
#endif
#include "../../../gpu/pathtrace_camera_abi.h"
#include "../../../gpu/pathtrace_draw_abi.h"
#include "geometry_packet.h"
#include "maps_packet.h"
#include "material_packet.h"
#ifdef __CUDACC__
#undef _Static_assert
#endif

typedef struct {
  BsCamVec4 x,y,z,origin,base,emit,dual_x,dual_y,dual_z,cone;
  float base_ior,coat,coat_rough,coat_ior,specular;
  float area,pmf,cdf,one_sided;
  uint32_t mesh,mask,kind,light;
  uint32_t group,matte;
  RtMaps maps;
  RtMaterial material;
  uint32_t motion_offset,motion_keys;
} RtDraw;
typedef struct {
  BsCamVec4 normal,tint,local;
  float z,rough,second;
  uint32_t id;
} RtGuide;

// The shared transport yields paths at an intersection. Each result
// returns to its own lane, including stochastic coverage and ray time.
enum { RtBatchSize=512 };
typedef struct {
  BsCamVec4 origin,direction; // w = near and far respectively
  float time;
  uint32_t mask,coverage;
} RtRay;
typedef struct { float t,u,v; uint32_t id,tri; } RtHit;
typedef int RtSubmit(void *context,const RtRay *rays,RtHit *hits,uint32_t count);
typedef const char *RtShade(void *host,RtSubmit *submit,void *context);
typedef struct {
  BsCamera camera;
  uint64_t tree,solid_tree;
  const RtRay *rays;
  RtHit *hits;
  const RtSphere *spheres;
  uint32_t sphere_count;
  const RtImage *images;
  const BsCamVec4 *texels;
  uint32_t image_count,alpha;
  uint64_t texel_count;
  const RtDraw *draws;
  const float *vertices;
  const uint32_t *indices,*spans;
  const uint16_t *sobol;
  const void *energy;
  const BsCamVec4 *backdrop,*sky;
  const double *cdf;
  BsCamVec4 *output,*glossy;
  RtGuide *guide;
  BsCamVec4 *media,*matte,*groups; // three, one and eight vectors per pixel
  uint32_t width,height,count,lights,white;
  uint32_t sky_width,sky_height;
  float sky_pick;
  const RtMatrix *motion;
  uint32_t motion_count;
} RtLaunch;

typedef struct {
  RtLaunch launch;
  uint32_t nv,ni,ns;
  const RtInstance *instances;
  uint32_t instance_count;
  RtShade *shade;
  void *host;
} RtFrame;

// Bump when changing a field's meaning even if sizeof stays the same.
#define BS_OPTIX_ABI ((2ull<<48) | (sizeof(RtFrame)<<24) | (sizeof(RtDraw)<<8) | sizeof(RtGuide))
typedef int RtRender(uint64_t abi,const RtFrame *frame,char *message,size_t capacity);
