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
#include "volume_packet.h"
#include "grade_packet.h"
#ifdef __CUDACC__
#undef _Static_assert
#endif

typedef struct {
  BsCamVec4 x,y,z,origin,base,emit,dual_x,dual_y,dual_z,cone;
  float base_ior,coat,coat_rough,coat_ior,coat_kr,specular;
  float area,pmf,cdf,one_sided;
  float portal_w,portal_h,portal_inv_w,portal_inv_h,portal_r2,air_scatter;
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
enum { RtBatchSize=1024 };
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
  uint32_t image_count,alpha;
  const RtDraw *draws;
  const float *vertices;
  const uint32_t *indices,*spans;
  const uint16_t *sobol;
  const void *energy;
  const BsCamVec4 *backdrop,*sky;
  const double *cdf,*row_cdf;
  const float *row_cos,*sky_pdf;
  const uint32_t *light_tree;
  uint32_t light_tree_bytes;
  BsCamVec4 *output,*glossy;
  RtGuide *guide;
  BsCamVec4 *media,*matte,*groups; // three, one and eight vectors per pixel
  uint32_t width,height,count,lights,white,finite_suns,use_ser,keep_tint;
  uint32_t sky_width,sky_height,ser_freq;
  float sky_pick;
  const RtMatrix *motion;
  uint32_t motion_count;
  RtVolFog vol_fog;
  const RtVolGrid *vol_grids;
  uint32_t vol_grid_count;
  const RtNullVol *null_vols;
  uint32_t null_vol_count;
  RtVolFire vol_fire;
  BsCamVec4 *shafts_buf;
  uint32_t shafts_w,shafts_h;
} RtLaunch;

typedef struct {
  const BsCamVec4 *from,*gfrom;
  BsCamVec4 *to,*gto;
  const RtGuide *guide;
  uint32_t width,height,pass,last,wide,no_hist;
  float budget,coverage_filter,phi_n,phi_z;
  float slope,pupil,inv_focus;
} RtFilterParams;

typedef struct {
  BsCamera camera;
  BsCamVec4 *output,*glossy,*filter_tmp;
  const RtGuide *guide;
  uint32_t width,height,passes,wide;
} RtFilterJob;

typedef struct {
  RtLaunch launch;
  uint32_t nv,ni,ns;
  uint64_t bank_id,bank_version,maps_key,dome_id,vol_key,fire_key;
  const RtInstance *instances;
  uint32_t instance_count,gpu_volumes;
  BsCamVec4 *filter_tmp;
  uint32_t filter_passes,filter_wide;
  RtShade *shade;
  void *host;
} RtFrame;

// Bump when changing a field's meaning even if sizeof stays the same.
#define BS_OPTIX_ABI ((10ull<<48) | (sizeof(RtFrame)<<24) | (sizeof(RtDraw)<<8) | sizeof(RtGuide))
typedef int RtRender(uint64_t abi,const RtFrame *frame,char *message,size_t capacity);
typedef int RtFilter(uint64_t abi,const RtFilterJob *job,char *message,size_t capacity);
typedef int RtShafts(uint64_t abi,const RtShaftsJob *job,char *message,size_t capacity);
typedef int RtUpscale(uint64_t abi,const RtUpscaleJob *job,char *message,size_t capacity);
typedef int RtGrade(uint64_t abi,const RtGradeJob *job,char *message,size_t capacity);
typedef int RtOidnPack(uint64_t abi,const RtOidnPackJob *job,char *message,size_t capacity);
typedef int RtOidnUnpack(uint64_t abi,const RtOidnUnpackJob *job,char *message,size_t capacity);
