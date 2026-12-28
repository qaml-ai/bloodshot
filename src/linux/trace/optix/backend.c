// Two sides of the optional module. Blood builds the loader only. The
// standalone build links the NVIDIA driver and embeds the device code.
#include "packet.h"
#ifdef BLOODSHOT_OPTIX_MODULE
#include "driver.h"
#else
#include "../transport.h"
#include "../maps.h"
#include <dlfcn.h>
#include <stdio.h>
#include <pthread.h>

static_assert(sizeof(V)==sizeof(BsCamVec4) && sizeof(V4)==sizeof(BsCamVec4));
static_assert(sizeof(Guide)==sizeof(RtGuide) && offsetof(Guide,z)==offsetof(RtGuide,z));
static_assert(NetAxes==128 && Primary==1 && Shadow==2 && Indirect==4);

static pthread_once_t once=PTHREAD_ONCE_INIT;
static RtRender *render;
static char unavailable[512];

static void load(void) {
  const char *path=getenv("BLOODSHOT_OPTIX_LIB");
  if (path && *path && *path!='/') {
    snprintf(unavailable,sizeof unavailable,"BLOODSHOT_OPTIX_LIB must be an absolute path");
    return;
  }
  void *lib=dlopen(path && *path ? path : "libbloodshot_optix.so",RTLD_NOW|RTLD_LOCAL);
  if (lib) render=(RtRender *)dlsym(lib,"pt_optix_render");
  if (!render) {
    const char *error=dlerror();
    snprintf(unavailable,sizeof unavailable,"OptiX module unavailable: %s (see docs/optix.md)",error ? error : "missing entry point");
    if (lib) dlclose(lib);
  }
}

static bool white(V v) { return v.x==1 && v.y==1 && v.z==1; }
static const char *unsupported(const Exposure *e) {
  const World *w=e->world;
  const float *c=w->c;
  if (w->count>0xffffffu) return "Scene3D exceeds OptiX instance ID range";
  if (!w->count || w->spheres || w->mediums || w->alpha || w->holdout || w->reveal ||
      w->panes || w->glass || w->bank->grooms || w->fire || w->light_tree)
    return "Scene3D needs opaque triangle meshes without volumes or light trees on OptiX";
  if (e->media || e->matte || e->groups || e->budget || c[BS_CAM_HISTORY_COUNT] ||
      c[BS_CAM_AIR_SIGMA_S] || c[BS_CAM_AIR_SIGMA_A] || c[BS_CAM_DI_CANDIDATES] ||
      c[BS_CAM_PHOTONS] || c[BS_CAM_PROBE_ITERS] || c[BS_CAM_IN_FILTER_GLOSSY] ||
      c[BS_CAM_OPAQUE_SPP] || c[BS_CAM_IN_EDGE_SPP])
    return "Scene3D sampling settings or AOV unsupported on OptiX";
  if (w->dome && c[BS_CAM_HDRI_SOURCE]!=floorf(c[BS_CAM_HDRI_SOURCE]))
    return "Scene3D bilinear environment unsupported on OptiX";
  for (unsigned j=0;j<w->count;j++) {
    const Object *o=w->objects+j;
    const Material *m=&o->m;
    if (o->moves || o->canopy || (w->bank->meshes[o->mesh].span.count&~CountMask))
      return "Scene3D mesh motion, groom or paint unsupported on OptiX";
    if (m->finish.w==BS_DRAW_DIRECTIONAL) continue;
    if (m->finish.w==BS_DRAW_POINT_LIGHT) {
      if (pt_lamp_ignore(m) || m->lamp.y || m->lamp.z)
        return "Scene3D grouped, IES or finite-radius point light unsupported on OptiX";
      continue;
    }
    if (m->finish.w==BS_DRAW_SOFTBOX || m->finish.w==BS_DRAW_STUDIO_LIGHT) {
      if (pt_lamp_ignore(m) || pt_lamp_specular_scale(m)!=1)
        return "Scene3D shadow groups or scaled specular lights unsupported on OptiX";
      continue;
    }
    if (m->finish.w!=BS_DRAW_INSTANCE) return "Scene3D draw kind unsupported on OptiX";
    if (o->ext || m->maps.x || m->maps.y || m->maps.z || m->pbr.x || m->pbr.y || m->pbr.z ||
        m->scatter.w || m->aux_maps.x || m->aux_maps.y || m->aux_maps.z ||
        m->finish.y || m->x.w || m->z.w || m->detail.w || m->lamp.x || m->lamp.z ||
        m->close_z.w || peak(m->media.xyz)>0 || m->cone.w==6 || m->optic.x || m->film.x ||
        m->fuzz.w || m->surface.y || !white(m->spec_tint.xyz) ||
        (m->finish.x && !white(m->coat.xyz)))
      return "Scene3D material unsupported on OptiX (requires untextured isotropic opaque OpenPBR)";
  }
  return NULL;
}
static BsCamVec4 vector(V v) { return (BsCamVec4){v.x,v.y,v.z,0}; }

const char *pt_optix(Exposure *e,bool force,bool *active) {
  const World *w=e->world;
  const Bank *b=w->bank;
  const char *reason=unsupported(e);
  if (reason) return force ? reason : NULL;
  pthread_once(&once,load);
  if (!render) return force ? unavailable : NULL;

  RtDraw *draws=calloc(w->count,sizeof *draws);
  if (!draws) return "cannot allocate OptiX draws";
  for (unsigned j=0;j<w->count;j++) {
    const Object *o=w->objects+j;
    const Material *m=&o->m;
    RtDraw *d=draws+j;
    *d=(RtDraw){
      .x=vector(m->x.xyz),.y=vector(m->y.xyz),.z=vector(m->z.xyz),.origin=vector(m->origin.xyz),
      .base={m->base.x,m->base.y,m->base.z,m->base.w},.emit={m->emit.x,m->emit.y,m->emit.z,m->emit.w},
      .dual_x=vector(o->dual.x),.dual_y=vector(o->dual.y),.dual_z=vector(o->dual.z),
      .base_ior=m->film.w,.coat=m->finish.x,.coat_rough=m->optic.y,.coat_ior=m->coat.w,
      .cone={m->cone.x,m->cone.y,m->cone.z,m->cone.w},
      .specular=m->finish.w==BS_DRAW_INSTANCE ? m->surface.z : pt_lamp_specular_scale(m),
      .mesh=o->mesh,.mask=o->mask,.kind=m->finish.w,.area=o->area,.pmf=o->pmf,.cdf=o->cdf,
      .one_sided=m->finish.w==BS_DRAW_STUDIO_LIGHT && m->cone.x>0,
      .light=j<w->light_count ? w->lights[j] : 0
    };
  }
  size_t bytes;
  RtFrame f={.nv=b->nv,.ni=b->ni,.ns=b->ns,.launch={
    .width=e->width,.height=e->height,.count=w->count,.lights=w->light_count,.white=(e->control&White)!=0,
    .vertices=b->vertices,.indices=b->indices,.spans=b->spans,.draws=draws,
    .sobol=&pt_sobol[0][0],.energy=pt_energy(&bytes),.backdrop=(const void *)e->backdrop,
    .output=(void *)e->output,.glossy=(void *)e->glossy,.guide=(void *)e->guide
  }};
  memcpy(&f.launch.camera,w->c,sizeof(BsCamera));
  if (w->dome) {
    f.launch.sky=(const void *)w->dome->pixels;
    f.launch.cdf=w->dome->cdf;
    f.launch.sky_width=w->dome->width;
    f.launch.sky_height=w->dome->height;
    f.launch.sky_pick=w->env_p;
  }
  static _Thread_local char message[1024];
  int ok=render(BS_OPTIX_ABI,&f,message,sizeof message);
  free(draws);
  if (!ok) return message;
  if (getenv("BLOODSHOT_GPU_INFO"))
    fprintf(stderr,"trace: optix %ux%u, %.0f spp, %.0f bounces, %u instances, %s\n",
            e->width,e->height,w->c[BS_CAM_SPP],w->c[BS_CAM_BOUNCES],w->count,message);
  *active=true;
  e->has_glossy=e->glossy!=NULL;
  return NULL;
}
#endif
