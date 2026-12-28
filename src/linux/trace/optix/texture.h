// The CPU decoder owns image validation, transfer functions and mip
// generation. Flatten only the bindings consumed by this OptiX request.
#pragma once
#include "../maps.h"

static RtMaps rt_maps(const Material *m) {
  RtMaps t={.alpha=pt_alpha_binding(m),.cutoff=m->optic.w,.scale=m->maps.w};
  if (m->finish.w==BS_DRAW_INSTANCE) {
    t.albedo=m->maps.x;
    t.normal=m->maps.y;
    t.roughness=m->maps.z;
    t.metal_rough=m->pbr.x;
    t.emission=m->pbr.y;
    t.metal=m->pbr.z;
    t.coat_rough=m->aux_maps.x;
    t.ao=m->aux_maps.y;
    t.water=m->x.w;
    if (t.water) t.wetness=m->y.w;
    t.ao_strength=sat(m->spec_tint.w);
    t.normal_strength=m->detail.y;
    t.flip_y=copysignf(1.f,m->pbr.w);
  } else if (m->finish.w==BS_DRAW_POINT_LIGHT || m->finish.w==BS_DRAW_SPOT) {
    t.profile=m->lamp.y;
    if (m->finish.w==BS_DRAW_POINT_LIGHT) t.radius=m->lamp.z;
  }
  return t;
}

static const char *rt_textures(const World *w,RtLaunch *launch,bool alpha_only) {
  launch->alpha=w->alpha;
  if (alpha_only && !w->alpha) return NULL;
  // Some bindings only need level zero. Multiple draws can refer to the
  // same view, so a filtered material lookup always wins over that shortcut.
  enum { Base=1, Pyramid=2 };
  struct Binding { uint32_t ref; bool color; uint8_t levels; };
  uint8_t needed[2*BS_MAP_MAX_COUNT]={0};
  unsigned count=0;
  for (unsigned j=0;j<launch->count;j++) {
    RtMaps t=launch->draws[j].maps;
    const struct Binding refs[]={
      {t.alpha,false,Base},{t.profile,false,Base},{t.albedo,true,Pyramid},{t.emission,true,Pyramid},
      {t.normal,false,Pyramid},{t.roughness,false,Pyramid},{t.metal_rough,false,Pyramid},
      {t.metal,false,Pyramid},{t.coat_rough,false,Pyramid},{t.ao,false,Pyramid},{t.wetness,false,Pyramid}
    };
    for (unsigned k=0;k<(alpha_only ? 1 : sizeof refs/sizeof *refs);k++) {
      if (!refs[k].ref) continue;
      unsigned i=rt_image_index(refs[k].ref,refs[k].color);
      if (!w->maps || i>=2*w->maps->used) return "missing Scene3D image on OptiX";
      if (i>=count) count=i+1;
      if (needed[i]<refs[k].levels) needed[i]=refs[k].levels;
    }
  }
  if (!count) return NULL;
  RtImage *images=calloc(count,sizeof *images);
  if (!images) return "cannot allocate OptiX texture table";
  size_t size=0;
  for (unsigned i=0;i<count;i++) {
    if (!needed[i]) continue;
    const Mips *p=&w->maps->images[i/2].role[i%2];
    if (!p->levels) { free(images); return "unbound Scene3D image on OptiX"; }
    unsigned width=p->width,height=p->height;
    RtImage *image=images+i;
    image->width=width;
    image->height=height;
    image->levels=needed[i]==Base ? 1 : p->levels;
    for (unsigned l=0;l<image->levels;l++) {
      image->offset[l]=size;
      size+=(size_t)width*height;
      width=(width+1)/2;
      height=(height+1)/2;
    }
  }
  // 4096 views of at most 15 levels and 2^26 texels each fit in size_t
  // on the supported 64-bit Linux hosts. V and BsCamVec4 have equal stride.
  BsCamVec4 *texels=malloc(size*sizeof *texels);
  if (!texels) { free(images); return "cannot allocate OptiX texture atlas"; }
  for (unsigned i=0;i<count;i++) {
    if (!needed[i]) continue;
    const Mips *p=&w->maps->images[i/2].role[i%2];
    unsigned width=p->width,height=p->height;
    for (unsigned l=0;l<images[i].levels;l++) {
      memcpy(texels+images[i].offset[l],p->pixels[l],(size_t)width*height*sizeof *texels);
      width=(width+1)/2;
      height=(height+1)/2;
    }
  }
  launch->images=images;
  launch->image_count=count;
  launch->texels=texels;
  launch->texel_count=size;
  return NULL;
}
