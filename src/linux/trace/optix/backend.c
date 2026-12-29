// Two sides of the optional module. Blood builds the loader only. The
// standalone build links the NVIDIA driver and embeds the device code.
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include "packet.h"
#ifdef BLOODSHOT_OPTIX_MODULE
#include "driver.h"
#else
#include "../transport.h"
#include "texture.h"
#include "geometry.h"
#include "queue.h"
#include <dlfcn.h>
#include <stdio.h>
#include <pthread.h>

static_assert(sizeof(V)==sizeof(BsCamVec4) && sizeof(V4)==sizeof(BsCamVec4));
static_assert(sizeof(Guide)==sizeof(RtGuide) && offsetof(Guide,z)==offsetof(RtGuide,z));
static_assert(sizeof(PtMedia)==3*sizeof(BsCamVec4) && sizeof(PtLightGroups)==8*sizeof(BsCamVec4));
static_assert(NetAxes==128 && Primary==1 && Shadow==2 && Indirect==4);

static pthread_once_t once=PTHREAD_ONCE_INIT;
static RtRender *render;
static RtFilter *filter_fn;
static char unavailable[512];

static void load(void) {
  const char *path=getenv("BLOODSHOT_OPTIX_LIB");
  if (path && *path && *path!='/') {
    snprintf(unavailable,sizeof unavailable,"BLOODSHOT_OPTIX_LIB must be an absolute path");
    return;
  }
  void *lib=dlopen(path && *path ? path : "libbloodshot_optix.so",RTLD_NOW|RTLD_LOCAL);
  if (lib) {
    render=(RtRender *)dlsym(lib,"pt_optix_render");
    filter_fn=(RtFilter *)dlsym(lib,"pt_optix_filter");
  }
  if (!render) {
    const char *error=dlerror();
    snprintf(unavailable,sizeof unavailable,"OptiX module unavailable: %s (see docs/optix.md)",error ? error : "missing entry point");
    if (lib) dlclose(lib);
  }
}

static bool white(V v) { return v.x==1 && v.y==1 && v.z==1; }
// Both transports use the same OptiX hierarchy. Keep the specialized
// estimators and multi-output paths in the reference integrator, yielding
// only at the shared intersection boundary (queue.h).
static bool shared_transport(const Exposure *e) {
  const World *w=e->world;
  const float *c=w->c;
  if (w->spheres || w->mediums || w->holdout || w->reveal || w->panes ||
      w->bank->grooms || w->fire || w->light_tree || w->nested_prio) return true;
  if (w->glass && !w->dispersion && c[BS_CAM_DENOISE_PASSES]>0 &&
      c[BS_CAM_FIREFLY_LIMIT]>0 && c[BS_CAM_BOUNCES]>=4) return true;
  if (e->budget || c[BS_CAM_HISTORY_COUNT] ||
      c[BS_CAM_AIR_SIGMA_S] || c[BS_CAM_AIR_SIGMA_A] || c[BS_CAM_DI_CANDIDATES] ||
      c[BS_CAM_PHOTONS] || c[BS_CAM_PROBE_ITERS] || c[BS_CAM_IN_FILTER_GLOSSY] ||
      c[BS_CAM_OPAQUE_SPP] || c[BS_CAM_IN_EDGE_SPP]) return true;
  for (unsigned j=0;j<w->count;j++) {
    const Object *o=w->objects+j;
    const Material *m=&o->m;
    unsigned flags=w->bank->meshes[o->mesh].span.count;
    if (o->canopy || (flags&GroomBit) || (o->moves && m->finish.w!=BS_DRAW_INSTANCE) ||
        ((flags&PaintBit) && (o->moves || (flags&MotionBit)))) return true;
    if (m->finish.w==BS_DRAW_DIRECTIONAL) continue;
    if (m->finish.w==BS_DRAW_POINT_LIGHT) {
      if (pt_lamp_ignore(m)) return true;
      continue;
    }
    if (m->finish.w==BS_DRAW_SOFTBOX || m->finish.w==BS_DRAW_STUDIO_LIGHT ||
        m->finish.w==BS_DRAW_SPOT || m->finish.w==BS_DRAW_DIFFUSER || m->finish.w==BS_DRAW_SILK) {
      if (pt_lamp_ignore(m) || pt_lamp_specular_scale(m)!=1) return true;
      continue;
    }
    if (m->finish.w!=BS_DRAW_INSTANCE) return true;
    if (m->medium.w>1.f && (pt_scatter_rate(m)>0 || peak(m->scatter.xyz)>0 ||
        peak(m->emit.xyz)>0 || (m->media.w>0 && c[BS_CAM_SPLIT_GLASS]))) return true;
    // Procedural pooling and a flooded normal map share the relief field.
    if (m->x.w && (!m->y.w || m->maps.y)) return true;
    // pt_mediums_attach has already removed inert null boundaries. A
    // zero-density medium must not change which shader evaluates the shell.
    const BsMatExt *ext=o->ext;
    if (ext && (ext->present_bits || ext->weather_flags || ext->specular_aa ||
                ext->weave_warp || ext->sheer || ext->fiber_tt)) return true;
    if (m->scatter.w || m->aux_maps.z || m->finish.y || m->z.w ||
        m->detail.w || m->lamp.x || m->lamp.z || m->close_z.w || peak(m->media.xyz)>0 ||
        m->cone.w==6 || m->film.x || m->fuzz.w || m->surface.y || !white(m->spec_tint.xyz) ||
        (m->finish.x && !white(m->coat.xyz))) return true;
  }
  return false;
}
static BsCamVec4 vector(V v) { return (BsCamVec4){v.x,v.y,v.z,0}; }

const char *pt_optix(Exposure *e,bool force,bool *active) {
  const World *w=e->world;
  const Bank *b=w->bank;
  pthread_once(&once,load);
  if (!render) return force ? unavailable : NULL;

  bool shared=shared_transport(e);
  RtDraw *draws=calloc(w->count ? w->count : 1,sizeof *draws);
  if (!draws) return "cannot allocate OptiX draws";
  uint32_t finite_suns=0;
  for (unsigned j=0;j<w->count;j++) {
    const Object *o=w->objects+j;
    const Material *m=&o->m;
    RtDraw *d=draws+j;
    float coat_kr=0.f;
    if (m->finish.x>0.f) {
      float n=m->coat.w;
      float hemi=fmaxf(0.f,logf((10893.f*n-1438.2f)/(-774.4f*n*n+10212.f*n+1.f)));
      coat_kr=1.f-(1.f-hemi)/(n*n);
    }
    uint32_t kind=(uint32_t)(int)m->finish.w;
    float portal_w=0.f,portal_h=0.f,portal_inv_w=0.f,portal_inv_h=0.f,portal_r2=0.f;
    if (kind>0 && kind!=BS_DRAW_DIRECTIONAL && kind!=BS_DRAW_POINT_LIGHT) {
      float w2=dot(m->x.xyz,m->x.xyz),h2=dot(m->y.xyz,m->y.xyz);
      if (w2>0.f && h2>0.f && fabsf(dot(m->x.xyz,m->y.xyz))<=1.e-5f*o->area) {
        portal_w=sqrtf(w2);
        portal_h=sqrtf(h2);
        portal_inv_w=1.f/portal_w;
        portal_inv_h=1.f/portal_h;
        portal_r2=.25f*fmaxf(w2,h2);
      }
    }
    if (j<w->light_count) {
      const Object *lo=w->objects+w->lights[j];
      if ((int)lo->m.finish.w==BS_DRAW_DIRECTIONAL && lo->m.cone.x<1.f) finite_suns=1;
    }
    *d=(RtDraw){
      .x=vector(m->x.xyz),.y=vector(m->y.xyz),.z=vector(m->z.xyz),.origin=vector(m->origin.xyz),
      .base={m->base.x,m->base.y,m->base.z,m->base.w},.emit={m->emit.x,m->emit.y,m->emit.z,m->emit.w},
      .dual_x=vector(o->dual.x),.dual_y=vector(o->dual.y),.dual_z=vector(o->dual.z),
      .base_ior=m->film.w,.coat=m->finish.x,.coat_rough=m->optic.y,.coat_ior=m->coat.w,.coat_kr=coat_kr,
      .cone={m->cone.x,m->cone.y,m->cone.z,m->cone.w},
      .specular=m->finish.w==BS_DRAW_INSTANCE ? m->surface.z : pt_lamp_specular_scale(m),
      .portal_w=portal_w,.portal_h=portal_h,.portal_inv_w=portal_inv_w,.portal_inv_h=portal_inv_h,.portal_r2=portal_r2,
      .mesh=o->mesh,.mask=o->mask,.kind=kind,.area=o->area,.pmf=o->pmf,.cdf=o->cdf,
      .one_sided=m->finish.w==BS_DRAW_STUDIO_LIGHT && m->cone.x>0,
      .group=pt_light_group(m),.matte=o->ext ? o->ext->matte_group : 0,
      .light=j<w->light_count ? w->lights[j] : 0,.maps=rt_maps(m),
      .material={{m->medium.x,m->medium.y,m->medium.z,m->medium.w},
                 m->lamp.w,m->lamp.y,m->media.w,m->optic.x,m->optic.z}
    };
  }
  size_t bytes;
  RtFrame f={.nv=b->nv,.ni=b->ni,.ns=b->ns,.launch={
    .width=e->width,.height=e->height,.count=w->count,.lights=w->light_count,
    .white=(e->control&White)!=0,.finite_suns=finite_suns,.keep_tint=(e->control&Oidn)!=0,
    .vertices=b->vertices,.indices=b->indices,.spans=b->spans,.draws=draws,
    .sobol=&pt_sobol[0][0],.energy=pt_energy(&bytes),.backdrop=(const void *)e->backdrop,
    .media=(void *)e->media,.matte=(void *)e->matte,.groups=(void *)e->groups,
    .output=(void *)e->output,.glossy=(void *)e->glossy,.guide=(void *)e->guide
  }};
  memcpy(&f.launch.camera,w->c,sizeof(BsCamera));
  if (w->dome) {
    f.dome_id=w->dome->id;
    f.launch.sky=(const void *)w->dome->pixels;
    f.launch.cdf=w->dome->cdf;
    f.launch.row_cdf=w->dome->row_cdf;
    f.launch.row_cos=w->dome->row_cos;
    f.launch.sky_pdf=w->dome->cell_pdf;
    f.launch.sky_width=w->dome->width;
    f.launch.sky_height=w->dome->height;
    f.launch.sky_pick=w->env_p;
  }
  static _Thread_local char message[1024];
  RtGeometry geometry={0};
  const char *error=geometry_packet(w,&f,&geometry,draws);
  if (!error && bytes!=BS_OPTIX_ENERGY_BYTES) error="unexpected GGX table dimensions";
  if (!error) error=rt_textures(w,&f,shared);
  if (shared) {
    f.shade=shade;
    f.host=e;
    e->roi_x=e->roi_y=0;
    e->roi_w=e->width;
    e->roi_h=e->height;
    e->cropped=false;
  } else if (e->allow_gpu_filter && e->filter_tmp && w->c[BS_CAM_DENOISE_PASSES]>0) {
    f.filter_tmp=(BsCamVec4 *)e->filter_tmp;
    f.filter_passes=(uint32_t)w->c[BS_CAM_DENOISE_PASSES];
    f.filter_wide=(e->control&Wide)!=0;
  }
  int rc=error ? 0 : render(BS_OPTIX_ABI,&f,message,sizeof message);
  geometry_release(&geometry);
  free((void *)f.launch.images);
  free(draws);
  if (error) return error;
  if (!rc) return message;
  if (getenv("BLOODSHOT_GPU_INFO"))
    fprintf(stderr,"trace: optix %ux%u, %.0f spp, %.0f bounces, %u instances, %s\n",
            e->width,e->height,w->c[BS_CAM_SPP],w->c[BS_CAM_BOUNCES],f.instance_count,message);
  *active=true;
  if (!shared) {
    e->has_glossy=e->glossy!=NULL;
    e->has_matte=e->matte!=NULL;
    e->has_groups=e->groups!=NULL;
    if (rc==2) e->filtered=true;
  }
  return NULL;
}

bool pt_optix_filter_plate(Exposure *e,V4 *tmp) {
  if (!filter_fn || !e || e->cropped || !e->guide || !tmp) return false;
  unsigned passes=(unsigned)e->world->c[BS_CAM_DENOISE_PASSES];
  if (!passes) return false;
  RtFilterJob job={
    .output=(BsCamVec4 *)e->output,
    .glossy=(e->has_glossy && e->glossy) ? (BsCamVec4 *)e->glossy : NULL,
    .filter_tmp=(BsCamVec4 *)tmp,
    .guide=(const RtGuide *)e->guide,
    .width=e->width,.height=e->height,.passes=passes,
    .wide=(e->control&Wide)!=0
  };
  memcpy(&job.camera,e->world->c,sizeof(BsCamera));
  char message[256];
  return filter_fn(BS_OPTIX_ABI,&job,message,sizeof message)!=0;
}
#endif
