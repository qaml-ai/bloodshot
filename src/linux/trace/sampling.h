// Indexed dimensions. No dependence on worker scheduling, earlier pixels,
// or the number of paths taken at other bounces.
#pragma once
#include "world.h"
#include "../rows.h"

// Each 12-axis block reserves the first five dimensions for film
// jitter, pupil and shutter (later blocks: flame and thermal events),
// then direct x/y/light, scatter x/y/lobe and survival. A pane stack
// has its own 32-step block per depth. For very deep events use iid,
// never recycle a generator from a previous vertex of the same path.
enum { NetAxes=128, BounceDims=12, PaneDimensions=512 };
typedef struct {
  unsigned seed, sample;
  bool white;
} Net;
typedef struct {
  V eye,fwd,right,up;
  float slope,focus,radius;
  V2 shift;
} Lens;
#pragma GCC visibility push(hidden)
extern uint16_t pt_sobol[1024][NetAxes];
void pt_init_samples(void);
Lens pt_lens(const World *world,float time);
V2 pt_aperture(const float *c,Net n);
Ray pt_pupil(Lens l,const World *world,V d,V2 stop,Net n,float *flux);
#pragma GCC visibility pop

static inline unsigned hash32(unsigned k) {
  k^=k>>16;
  k*=0x7feb352du;
  k^=k>>15;
  k*=0x846ca68bu;
  return k^(k>>16);
}
static inline float uniform(unsigned x) { return ((hash32(x)>>9)+.5f)*0x1p-23f; }
static inline float draw(Net n,unsigned dimension) {
  unsigned key=n.seed+dimension;
  // 0..95: first eight events. 96..127: primary pane stack.
  unsigned axis=dimension;
  if (dimension>=96) axis=dimension>=PaneDimensions ? dimension-PaneDimensions+96 : NetAxes;
  if (n.white || axis>=NetAxes) return uniform(key+n.sample*0x9e3779b9u);
  unsigned seed=hash32(key);
  unsigned x=pt_sobol[n.sample][axis];
  x^=x*0x3d20adeau;
  x+=seed;
  x*=(seed>>16)|1u;
  x^=x*0x05526c56u; x^=x*0x53a22864u;
  return ((__builtin_bitreverse32(x)>>9)+.5f)*0x1p-23f;
}
static inline V2 disk(float a,float b) {
  return (V2){cosf(TAU*a),sinf(TAU*a)}*sqrtf(b);
}
static inline V sphere_cap(V axis,float cos_max,float x,float y) {
  float z=1-x*(1-cos_max);
  V2 ring=disk(y,1-z*z);
  return mul(basis(axis),v3(ring.x,ring.y,z));
}
static inline V2 barrel_stop(Lens l,float clip,float x,float y,int w,int h) {
  V2 field=(V2){2*x-w+2*l.shift.x*w,h-2*y-2*l.shift.y*h}/sqrtf(sq(w)+sq(h));
  float length=sqrtf(sq(field.x)+sq(field.y));
  return field*lo(.60f*clip,.95f/hi(length,1.e-6f));
}
static inline V axis_ray(Lens l,float x,float y,int w,int h) {
  x+=l.shift.x*w;
  y+=l.shift.y*h;
  return l.fwd+((2*x-w)*l.right+(h-2*y)*l.up)*(l.slope/h);
}
static inline Ray pt_primary(Lens l,const World *world,float x,float y,int w,int h,Net n,float *flux) {
  *flux=1.f;
  V d=axis_ray(l,x,y,w,h);
  if (!l.radius) return (Ray){l.eye,unit(d)};
  V2 stop=world->pupil.x ? barrel_stop(l,world->pupil.x,x,y,w,h) : (V2){0};
  return pt_pupil(l,world,d,stop,n,flux);
}
