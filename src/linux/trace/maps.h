#pragma once
#include "world.h"

typedef struct { uint16_t r,g,b,a; } PtHalf4;

static inline float pt_f16_to_f32(uint16_t h) {
#if defined(__aarch64__)
  _Float16 v;
  memcpy(&v,&h,sizeof v);
  return (float)v;
#else
  uint32_t sign=((uint32_t)h&0x8000u)<<16;
  uint32_t exp=(h>>10)&0x1fu, frac=h&0x03ffu, bits;
  if (!exp) {
    if (!frac) bits=sign;
    else {
      int32_t e=113;
      while (!(frac&0x0400u)) { frac<<=1; e--; }
      bits=sign|((uint32_t)e<<23)|((frac&0x03ffu)<<13);
    }
  } else if (exp==0x1fu) bits=sign|0x7f800000u|(frac<<13);
  else bits=sign|((exp+(127u-15u))<<23)|(frac<<13);
  float out;
  memcpy(&out,&bits,sizeof out);
  return out;
#endif
}
static inline uint16_t pt_f32_to_f16(float f) {
#if defined(__aarch64__)
  _Float16 v=(_Float16)f;
  uint16_t h;
  memcpy(&h,&v,sizeof h);
  return h;
#else
  uint32_t bits;
  memcpy(&bits,&f,sizeof bits);
  uint32_t sign=(bits>>16)&0x8000u;
  int32_t exp=(int32_t)((bits>>23)&0xffu)-127+15;
  uint32_t frac=bits&0x7fffffu;
  if (exp<=0) {
    if (exp<-10) return (uint16_t)sign;
    frac|=0x800000u;
    uint32_t shift=(uint32_t)(14-exp);
    uint32_t half_bit=1u<<(shift-1u);
    uint32_t mant=frac>>shift;
    uint32_t rem=frac&((1u<<shift)-1u);
    if (rem>half_bit || (rem==half_bit && (mant&1u))) mant++;
    return (uint16_t)(sign|mant);
  }
  if (exp>=31) return (uint16_t)(sign|0x7bffu);
  uint32_t mant=frac>>13;
  uint32_t rem=frac&0x1fffu;
  if (rem>0x1000u || (rem==0x1000u && (mant&1u))) {
    mant++;
    if (mant==0x400u) { mant=0; exp++; if (exp>=31) return (uint16_t)(sign|0x7bffu); }
  }
  return (uint16_t)(sign|((uint32_t)exp<<10)|mant);
#endif
}
static inline V pt_half4_load(PtHalf4 h) {
  return v3(pt_f16_to_f32(h.r),pt_f16_to_f32(h.g),pt_f16_to_f32(h.b));
}
static inline PtHalf4 pt_half4_store(V v) {
  return (PtHalf4){pt_f32_to_f16(v.x),pt_f32_to_f16(v.y),pt_f32_to_f16(v.z),0u};
}

typedef struct {
  unsigned width,height,levels;
  bool f16;
  V *pixels[15];
  PtHalf4 *half_pixels[15];
  float *alpha[15]; // NULL when every texel is opaque (1.0); always linear
} Mips;
typedef struct {
  const uint32_t *record;
  Mips role[2];
  unsigned active,wanted,prior;
} Image;
struct Dome {
  int source;
  uint32_t width,height;
  uint64_t id;
  V *pixels;
  double *cdf;
  const double *row_cdf;
  const float *row_cos;
  const float *cell_pdf;
};
typedef struct {
  const uint32_t *data; // points into Maps.bytes (record + 2)
  V4 *bounds;           // 8^3 brick per-channel maxima with 1-voxel halo
  uint32_t map_index;   // 1-based Geometry3D.maps index (0 = unused)
  uint32_t nx,ny,nz,bx,by,bz;
  uint64_t stamp;
  uint8_t nz_mask;      // bit 0=R, 1=G, 2=B, 3=A
  bool f16;
} PtVol3D;
struct Maps {
  uint64_t id,version;
  uint32_t *bytes,n,used;
  Image *images;
  Dome dome;
  PtVol3D *vols;
  uint32_t vol_count;
  uint64_t vol_frame;
};
