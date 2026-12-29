// Oriented optical voids shared by the mist and thermal ray integrators.
// See volume_exclude_mask in pathtrace_air_medium.metal.inc.
#pragma once
#include "world.h"

static inline void pt_exclusion_box(World *w,const Object *o) {
  unsigned i=w->exclusion_count++;
  Axes b=o->open.b;
  V scale=v3(norm(b.x),norm(b.y),norm(b.z));
  w->exclusions[i].inverse=dual((Axes){b.x/scale.x,b.y/scale.y,b.z/scale.z});
  w->exclusions[i].center=o->open.o;
  w->exclusions[i].extent=o->m.base.xyz*scale;
  w->exclusions[i].feather=o->m.cone.x;
}

static inline float pt_exclude(const World *w,V p) {
  float keep=1.f;
  for (unsigned i=0;i<w->exclusion_count;i++) {
    V q=project(w->exclusions[i].inverse,p-w->exclusions[i].center);
    V outside=vmax(rgb(0),vabs(q)-w->exclusions[i].extent);
    float d2=dot(outside,outside),width=w->exclusions[i].feather;
    if (d2<=0.f) return 0.f;
    if (d2<width*width) keep=lo(keep,smooth(0,width,sqrtf(d2)));
  }
  return keep;
}
