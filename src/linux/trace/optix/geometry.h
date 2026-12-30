// Host-side projection of a validated World. Keep the same instance, mesh
// and primitive ids through traversal so the CPU can shade arbitrary hits.
#pragma once
#include "../spheres.h"

typedef struct {
  RtInstance *instances;
  RtMatrix *motion;
  RtSphere *spheres;
  uint32_t *spans;
  float *vertices;
} RtGeometry;

static void geometry_release(RtGeometry *g) {
  free(g->instances);
  free(g->motion);
  free(g->spheres);
  free(g->spans);
  free(g->vertices);
  *g=(RtGeometry){0};
}

static RtMatrix matrix(Pose p) {
  return (RtMatrix){{
    p.b.x.x,p.b.y.x,p.b.z.x,p.o.x,
    p.b.x.y,p.b.y.y,p.b.z.y,p.o.y,
    p.b.x.z,p.b.y.z,p.b.z.z,p.o.z
  }};
}

static unsigned motion_keys(const World *w,const Object *o) {
  if (!o->moves) return 0;
  if (!o->mask && !((w->med_analytic || w->med_all_boxes) && o->ext && o->ext->medium_id)) return 0;
  return o->m.close_origin.w==BS_MOTION_SRT ? BS_MOTION_SRT_KEYS : 2;
}

static BsCamVec4 sphere_vector(V4 v) {
  return (BsCamVec4){v.x,v.y,v.z,v.w};
}

static const char *geometry_packet(const World *w,RtFrame *f,RtGeometry *g,RtDraw *draws) {
  const Bank *b=w->bank;
  if ((uint64_t)w->count+w->sphere_clouds>0x1000000u)
    return "Scene3D exceeds OptiX instance ID range";
  f->instance_count=w->count+w->sphere_clouds;
  size_t keys=0,extra=0,words=b->packed_nv;
  for (unsigned i=0;i<w->count;i++) {
    const Object *o=w->objects+i;
    keys+=motion_keys(w,o);
    if (o->canopy) {
      words+=8*bank_vertices(o->canopy->span.count);
      if (words>UINT32_MAX) return "Scene3D canopy exceeds OptiX vertex range";
      extra+=4;
    }
  }
  if (b->ns+extra>UINT32_MAX) return "Scene3D canopy exceeds OptiX span range";
  g->instances=calloc(f->instance_count,sizeof *g->instances);
  if (keys) g->motion=malloc(keys*sizeof *g->motion);
  if (!g->instances || (keys && !g->motion)) goto fail;
  f->instances=g->instances;
  RtLaunch *h=&f->launch;
  h->motion=g->motion;
  h->motion_count=keys;
  h->vertices=b->vertices;
  h->indices=b->indices;
  h->spans=b->spans;
  f->nv=b->packed_nv;
  f->ni=b->ni;
  f->ns=b->ns;
  f->bank_id=b->id;
  // Burning canopies append per-frame deformed vertices outside Bank.version.
  f->bank_version=extra ? 0 : b->version;
  // Active grooms are expanded after the immutable input buffers. Only
  // their live mesh spans refer to triangles, the originals are guide tape.
  static_assert(sizeof(Span)==4*sizeof(uint32_t));
  if (b->grooms || extra) {
    g->spans=malloc((b->ns+extra)*sizeof *g->spans);
    if (!g->spans) goto fail;
    h->spans=g->spans;
    for (unsigned i=0;i<b->ns/4;i++) {
      const Span s=b->meshes[i].span;
      memcpy(g->spans+4*i,&s,sizeof s);
      if (s.index+s.length>f->ni) f->ni=s.index+s.length;
    }
  }
  // Burning blades deform separately per draw, even when the rest mesh
  // is shared. Keep both endpoints and the original local triangle order.
  if (extra) {
    g->vertices=malloc(words*sizeof *g->vertices);
    if (!g->vertices) goto fail;
    memcpy(g->vertices,b->vertices,f->nv*sizeof(float));
    h->vertices=g->vertices;
  }
  size_t next=0;
  for (unsigned i=0;i<w->count;i++) {
    const Object *o=w->objects+i;
    RtInstance *it=g->instances+i;
    it->mesh=o->mesh;
    it->mask=(f->gpu_volumes && o->null_med) ? 0u : o->mask;
    it->null_medium=(f->gpu_volumes && o->null_med) ? 0u : o->null_med;
    it->alpha=pt_alpha_binding(&o->m)!=0.f;
    if (o->canopy) {
      Span s=o->canopy->span;
      s.start=f->nv/8;
      size_t n=8*bank_vertices(s.count);
      memcpy(g->vertices+f->nv,o->canopy->posed,n*sizeof(float));
      memcpy(g->spans+f->ns,&s,sizeof s);
      draws[i].mesh=it->mesh=f->ns/4;
      f->nv+=n;
      f->ns+=4;
    }
    it->transform=matrix(o->open);
    unsigned mkeys=motion_keys(w,o);
    if (mkeys) {
      if (it->mask) { it->keys=mkeys; it->motion=g->motion+next; }
      draws[i].motion_offset=next;
      draws[i].motion_keys=mkeys;
      // Reuse the CPU's sampled SLERP matrices. Native SRT interpolation
      // would follow a different trajectory between the nine keyframes.
      for (unsigned k=0;k<mkeys;k++) {
        Pose p=mkeys==2 ? (k ? o->close : o->open)
          : srt_pose_key(o->open,o->close,(float)k/(mkeys-1));
        g->motion[next++]=matrix(p);
      }
    }
  }
  const PtSpheres *sp=w->spheres;
  if (sp) {
    g->spheres=calloc(sp->total,sizeof *g->spheres);
    if (!g->spheres) goto fail;
    h->spheres=g->spheres;
    h->sphere_count=sp->total;
    for (unsigned j=0;j<sp->total;j++) {
      if (!(sp->pos_r[j].w>0)) continue;
      g->spheres[j]=(RtSphere){
        .center=sphere_vector(sp->pos_r[j]),
        .velocity=sp->has_ext ? sphere_vector(sp->ext0[j]) : (BsCamVec4){0,0,0,1},
        .axis=sp->has_ext ? sphere_vector(sp->ext1[j]) : (BsCamVec4){0,1,0,0}
      };
    }
    for (unsigned c=0;c<sp->cloud_count;c++) {
      const PtSphereCloud cloud=sp->clouds[c];
      g->instances[w->count+c]=(RtInstance){
        .mask=cloud.mask,.first_sphere=cloud.first,.sphere_count=cloud.count
      };
    }
  }
  return NULL;
fail:
  geometry_release(g);
  return "cannot allocate OptiX geometry";
}
