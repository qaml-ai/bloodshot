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
#include "../medium.h"
#include "../maps.h"
#include "../fire/domain.h"
#include "../../../gpu/light_tree.h"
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
static RtShafts *shafts_fn;
static RtUpscale *upscale_fn;
static RtGrade *grade_fn;
static RtOidnPack *oidn_pack_fn;
static RtOidnUnpack *oidn_unpack_fn;
static char unavailable[512];

static bool gpu_volumes_enabled(void) {
  const char *s=getenv("BLOODSHOT_OPTIX_GPU_VOLUMES");
  return s && strcmp(s,"1")==0;
}
static bool gpu_grade_enabled(void) {
  const char *s=getenv("BLOODSHOT_OPTIX_GPU_GRADE");
  return s && strcmp(s,"1")==0;
}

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
    shafts_fn=(RtShafts *)dlsym(lib,"pt_optix_shafts");
    upscale_fn=(RtUpscale *)dlsym(lib,"pt_optix_upscale");
    grade_fn=(RtGrade *)dlsym(lib,"pt_optix_grade");
    oidn_pack_fn=(RtOidnPack *)dlsym(lib,"pt_optix_oidn_pack");
    oidn_unpack_fn=(RtOidnUnpack *)dlsym(lib,"pt_optix_oidn_unpack");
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
static bool shared_transport(const Exposure *e,bool *out_gpu_vol) {
  if (out_gpu_vol) *out_gpu_vol=false;
  const World *w=e->world;
  const float *c=w->c;
  bool gv=gpu_volumes_enabled();
  bool has_fog=w->fog0.x>0.f;
  bool has_air=c[BS_CAM_AIR_SIGMA_S]>0.f || c[BS_CAM_AIR_SIGMA_A]>0.f;
  bool has_med=w->mediums!=NULL && (w->med_analytic || w->med_all_boxes) && w->null_vol_count>0u && w->null_vol_count<=8u;
  bool has_fire=w->fire!=NULL && !w->fire->ash && !w->fire->fuel && !w->exclusion_count && !w->cryo;
  if (w->spheres || w->holdout || w->reveal || w->bank->grooms ||
      w->cryo || w->mists || w->exclusion_count) return true;
  if (!gv) {
    if (w->panes || w->mediums || w->med_tlas_nulls || w->fire || w->nested_prio || has_air) return true;
  } else {
    if (w->panes && !(has_med && w->med_tlas_nulls)) return true;
    if (w->mediums && !has_med) return true;
    if (w->med_tlas_nulls && !has_med) return true;
    if (w->fire && !has_fire) return true;
    if (w->nested_prio && !has_med) return true;
  }
  if (w->glass && !w->dispersion && c[BS_CAM_DENOISE_PASSES]>0 &&
      c[BS_CAM_FIREFLY_LIMIT]>0 && c[BS_CAM_BOUNCES]>=4) return true;
  if (e->budget || c[BS_CAM_HISTORY_COUNT] || c[BS_CAM_DI_CANDIDATES] ||
      c[BS_CAM_PHOTONS] || c[BS_CAM_PROBE_ITERS] || c[BS_CAM_IN_FILTER_GLOSSY] ||
      c[BS_CAM_OPAQUE_SPP] || c[BS_CAM_IN_EDGE_SPP]) return true;
  for (unsigned j=0;j<w->count;j++) {
    const Object *o=w->objects+j;
    const Material *m=&o->m;
    unsigned flags=w->bank->meshes[o->mesh].span.count;
    if (o->canopy || (flags&GroomBit) || (o->moves && m->finish.w!=BS_DRAW_INSTANCE) ||
        ((flags&PaintBit) && (o->moves || (flags&MotionBit)))) return true;
    if (m->finish.w==BS_DRAW_DIRECTIONAL) continue;
    if (gv && m->finish.w==BS_DRAW_FOG) continue;
    if (gv && has_fire && m->finish.w==BS_DRAW_PLUME) continue;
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
    if (m->x.w && (!m->y.w || m->maps.y)) return true;
    const BsMatExt *ext=o->ext;
    if (ext && (ext->present_bits || ext->weather_flags || ext->specular_aa ||
                ext->weave_warp || ext->sheer || ext->fiber_tt)) return true;
    if (gv && ext && (ext->dielectric_priority>0u || (m->medium.w>1.f && ext->medium_id>0u)))
      return true;
    if (m->scatter.w || m->aux_maps.z || m->finish.y || m->z.w ||
        m->detail.w || m->lamp.x || m->lamp.z || m->close_z.w || peak(m->media.xyz)>0 ||
        m->cone.w==6 || m->film.x || m->fuzz.w || m->surface.y || !white(m->spec_tint.xyz) ||
        (m->finish.x && !white(m->coat.xyz))) return true;
  }
  if (gv && (has_fog || has_air || has_med || has_fire)) {
    if (w->light_tree) return true;
    if (out_gpu_vol) *out_gpu_vol=true;
  }
  return false;
}
static BsCamVec4 vector(V v) { return (BsCamVec4){v.x,v.y,v.z,0}; }
static BsCamVec4 vector4(V4 v) { return (BsCamVec4){v.x,v.y,v.z,v.w}; }
static uint64_t vol_mix64(uint64_t h,uint64_t v) { return (h ^ v) * 1099511628211ull; }
static RtVolFog pack_vol_fog(const World *w) {
  const float *c=w->c;
  bool has_air=c[BS_CAM_AIR_SIGMA_S]>0.f || c[BS_CAM_AIR_SIGMA_A]>0.f;
  bool has_shafts=false;
  if (c[BS_CAM_AIR_SIGMA_S]>0.f)
    for (unsigned j=0;j<w->light_count;j++)
      has_shafts|=w->objects[w->lights[j]].m.lamp.x>0.f;
  return (RtVolFog){
    .fog0=vector4(w->fog0),.fog1=vector4(w->fog1),.fog3=vector4(w->fog3),
    .fog4=vector4(w->fog4),.air0=vector4(w->air0),.air1=vector4(w->air1),
    .fog_sun_inscatter=w->fog_sun_inscatter,.fog_anisotropy=w->fog_anisotropy,
    .has_fog=w->fog0.x>0.f,.has_air=has_air,.has_shafts=has_shafts,
    .has_fire=w->fire!=NULL && !w->fire->ash && !w->fire->fuel && !w->exclusion_count && !w->cryo
  };
}

const char *pt_optix(Exposure *e,bool force,bool *active) {
  const World *w=e->world;
  const Bank *b=w->bank;
  pthread_once(&once,load);
  if (!render) return force ? unavailable : NULL;

  bool gpu_vol=false;
  bool shared=shared_transport(e,&gpu_vol);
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
      .air_scatter=kind>0 ? m->lamp.x : 0.f,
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
  if (w->light_tree) {
    const BsLightTreeHeader *lth=(const BsLightTreeHeader *)w->light_tree;
    size_t ltb=bs_light_tree_buffer_size(lth->finite_count,lth->light_count,lth->distant_count,NULL,NULL);
    if (ltb>0 && ltb<=UINT32_MAX) {
      f.launch.light_tree=(const uint32_t *)w->light_tree;
      f.launch.light_tree_bytes=(uint32_t)ltb;
    }
  }
  static _Thread_local char message[1024];
  RtGeometry geometry={0};
  RtVolGrid *vol_grids=NULL;
  RtNullVol *null_vols=NULL;
  BsCamVec4 *fire_coal=NULL;
  if (!shared && gpu_vol) f.gpu_volumes=1u;
  const char *error=geometry_packet(w,&f,&geometry,draws);
  if (!error && bytes!=BS_OPTIX_ENERGY_BYTES) error="unexpected GGX table dimensions";
  if (!error) error=rt_textures(w,&f,shared);
  if (!error && !shared && gpu_vol) {
    f.launch.vol_fog=pack_vol_fog(w);
    if (w->mediums && (w->med_analytic || w->med_all_boxes) && w->null_vol_count && w->maps && w->maps->vol_count) {
      uint32_t vc=w->maps->vol_count;
      vol_grids=calloc(vc,sizeof *vol_grids);
      null_vols=calloc(w->null_vol_count,sizeof *null_vols);
      if (!vol_grids || !null_vols) error="cannot allocate OptiX volume packet";
      else {
        uint64_t vk=vol_mix64(vol_mix64(14695981039346656037ull,w->maps->id),w->maps->version);
        for (uint32_t i=0;i<vc;i++) {
          const PtVol3D *v=w->maps->vols+i;
          vol_grids[i]=(RtVolGrid){.data=v->data,.bounds=(const BsCamVec4 *)v->bounds,
            .nx=v->nx,.ny=v->ny,.nz=v->nz,.bx=v->bx,.by=v->by,.bz=v->bz,.f16=v->f16 ? 1u : 0u};
          vk=vol_mix64(vol_mix64(vk,v->map_index),((uint64_t)v->nx<<32)|((uint64_t)v->ny<<16)|v->nz);
        }
        for (uint32_t i=0;i<w->null_vol_count;i++) {
          const PtNullVol nv=w->null_vols[i];
          const Object *vo=w->objects+nv.inst;
          const BsMedium3D *hm=pt_medium_of_obj(w,vo);
          if (!hm) continue;
          null_vols[i]=(RtNullVol){
            .bmin=vector(nv.bmin),.bmax=vector(nv.bmax),
            .center={hm->center[0],hm->center[1],hm->center[2],0.f},
            .half_extent={hm->half_extent[0],hm->half_extent[1],hm->half_extent[2],0.f},
            .sigma_a_base={hm->sigma_a_base[0],hm->sigma_a_base[1],hm->sigma_a_base[2],0.f},
            .sigma_a_scale={hm->sigma_a_scale[0],hm->sigma_a_scale[1],hm->sigma_a_scale[2],0.f},
            .emit_color={hm->emit_color[0],hm->emit_color[1],hm->emit_color[2],0.f},
            .majorant=hm->majorant,.sigma_s_scale=hm->sigma_s_scale,.emit_scale=hm->emit_scale,
            .phase_g=hm->phase_g,.inst=nv.inst,.vol_slot=hm->vol_slot,.flags=hm->flags,
            .max_steps=hm->max_steps,.max_scatters=hm->max_scatters,
            .draw_mask=(uint32_t)vo->m.origin.w,.group=pt_light_group(&vo->m)
          };
        }
        f.launch.vol_grids=vol_grids; f.launch.vol_grid_count=vc;
        f.launch.null_vols=null_vols; f.launch.null_vol_count=w->null_vol_count;
        f.vol_key=vk ? vk : 1ull;
      }
    }
    if (!error && f.launch.vol_fog.has_fire && w->fire) {
      const struct Fire *fi=w->fire;
      if (fi->lamps) {
        fire_coal=malloc(2ull*fi->lamps*sizeof *fire_coal);
        if (!fire_coal) error="cannot allocate OptiX fire cluster buffer";
        else for (unsigned j=0;j<fi->lamps;j++) {
          Coal q=fi->lights[j];
          fire_coal[2*j]=(BsCamVec4){q.center.x,q.center.y,q.center.z,q.radius2};
          fire_coal[2*j+1]=(BsCamVec4){q.power.x,q.power.y,q.power.z,q.cdf};
        }
      }
      if (!error) {
        uint64_t fk=vol_mix64(vol_mix64(vol_mix64(14695981039346656037ull,fi->version),fi->step),fi->lamps);
        if (fi->heat[0]) {
          uint32_t b0=0,b1=0;
          size_t mid=4ull*fi->box.n.x*fi->box.n.y*fi->box.n.z;
          float w0=fi->heat[0][0].w,w1=fi->heat[0][mid].w;
          memcpy(&b0,&w0,4);
          memcpy(&b1,&w1,4);
          fk=vol_mix64(fk,((uint64_t)b0<<32)|b1);
        }
        f.fire_key=fk ? fk : 1ull;
        f.launch.vol_fire=(RtVolFire){
          .origin=vector(fi->box.o),.pitch=vector(fi->box.pitch),
          .nx=fi->box.n.x,.ny=fi->box.n.y,.nz=fi->box.n.z,.lamps=fi->lamps,
          .heat0=(const BsCamVec4 *)fi->heat[0],.heat1=(const BsCamVec4 *)fi->heat[1],
          .scatter=(const BsCamVec4 *)fi->scatter,.coal=fire_coal
        };
      }
    }
  }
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
  free(fire_coal);
  free(null_vols);
  free(vol_grids);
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

bool pt_optix_shafts_plate(Exposure *e) {
  if (!shafts_fn || !e || e->cropped || !gpu_volumes_enabled()) return false;
  const World *w=e->world;
  if (!(w->c[BS_CAM_AIR_SIGMA_S]>0.f)) return false;
  bool gpu_vol=false;
  if (shared_transport(e,&gpu_vol) || !gpu_vol) return false;
  RtVolFog vf=pack_vol_fog(w);
  if (!vf.has_shafts) return true;
  RtShaftsJob job={
    .vol_fog=vf,
    .output=(BsCamVec4 *)e->output,
    .media=(BsCamVec4 *)e->media,
    .width=e->width,.height=e->height
  };
  memcpy(&job.camera,w->c,sizeof(BsCamera));
  char message[256];
  return shafts_fn(BS_OPTIX_ABI,&job,message,sizeof message)!=0;
}

bool pt_optix_upscale_plate(const V4 *src,unsigned sw,unsigned sh,V4 *dst,unsigned dw,unsigned dh,bool zero_w) {
  if (!gpu_grade_enabled()) return false;
  pthread_once(&once,load);
  if (!upscale_fn || !src || !dst || !sw || !sh || !dw || !dh) return false;
  RtUpscaleJob job={.src=(const BsCamVec4 *)src,.dst=(BsCamVec4 *)dst,.sw=sw,.sh=sh,.dw=dw,.dh=dh,.zero_w=zero_w?1u:0u};
  char message[256];
  return upscale_fn(BS_OPTIX_ABI,&job,message,sizeof message)!=0;
}

bool pt_optix_grade_bgra(const V4 *src,unsigned w,unsigned h,const float *g,uint32_t seed,uint8_t *bgra) {
  if (!gpu_grade_enabled()) return false;
  pthread_once(&once,load);
  if (!grade_fn || !src || !g || !bgra || !w || !h) return false;
  RtGradeJob job={.src=(const BsCamVec4 *)src,.bgra=bgra,.width=w,.height=h,.seed=seed,.stellar=0u};
  memcpy(job.g,g,sizeof job.g);
  char message[256];
  return grade_fn(BS_OPTIX_ABI,&job,message,sizeof message)!=0;
}

bool pt_optix_oidn_pack_plate(const Exposure *e,const uint8_t *eflags,uint32_t draw_count,
                              void *dst_col,void *dst_alb,void *dst_nrm,V4 *saved_rgb,
                              bool split,bool f32,bool mist,bool allow_bypass) {
  pthread_once(&once,load);
  if (!oidn_pack_fn || !e || !e->output || !e->guide || !dst_col || !dst_alb || !dst_nrm || !saved_rgb) return false;
  RtOidnPackJob job={
    .output=(const BsCamVec4 *)e->output,.glossy=(const BsCamVec4 *)e->glossy,
    .guide_raw=e->guide,.emitter_flags=eflags,
    .dst_col=dst_col,.dst_alb=dst_alb,.dst_nrm=dst_nrm,.saved_rgb=(BsCamVec4 *)saved_rgb,
    .ox=e->roi_x,.oy=e->roi_y,.w=e->roi_w,.h=e->roi_h,.full_w=e->width,.draw_count=draw_count,
    .split=split?1u:0u,.f32=f32?1u:0u,.mist=mist?1u:0u,.allow_bypass=allow_bypass?1u:0u,
  };
  char message[256];
  return oidn_pack_fn(BS_OPTIX_ABI,&job,message,sizeof message)!=0;
}

bool pt_optix_oidn_unpack_plate(Exposure *e,const void *src_col,const V4 *saved_rgb,
                                float *resolved_out,bool f32) {
  pthread_once(&once,load);
  if (!oidn_unpack_fn || !e || !e->output || !src_col || !saved_rgb) return false;
  RtOidnUnpackJob job={
    .src_col=src_col,.saved_rgb=(const BsCamVec4 *)saved_rgb,.output=(BsCamVec4 *)e->output,
    .resolved_out=resolved_out,.ox=e->roi_x,.oy=e->roi_y,.w=e->roi_w,.h=e->roi_h,
    .full_w=e->width,.f32=f32?1u:0u,
  };
  char message[256];
  return oidn_unpack_fn(BS_OPTIX_ABI,&job,message,sizeof message)!=0;
}
#endif
