// One GAS per shared triangle span, one per world-space cloud. Keep the
// per-draw transform and visibility on the IAS, including motion children.
#pragma once
#include <math.h>

static bool triangle_mesh(Request *r,const uint32_t *span,const RtLaunch *d,
                          OptixTraversableHandle *gas) {
  unsigned count=span[1]&BS_SPAN_COUNT_MASK;
  unsigned keys=span[1]&BS_SPAN_MOVING ? 2 : 1;
  // Paint follows both endpoint planes. Only the first three of the eight
  // words per vertex are positions. UV and normal storage stays untouched.
  CUdeviceptr first=(CUdeviceptr)d->vertices+32ull*span[0];
  CUdeviceptr vertices[]={first,first+32ull*count};
  unsigned flags=OPTIX_GEOMETRY_FLAG_NONE;
  OptixBuildInput triangles={.type=OPTIX_BUILD_INPUT_TYPE_TRIANGLES,.triangleArray={
    .vertexBuffers=vertices,.numVertices=count,.vertexFormat=OPTIX_VERTEX_FORMAT_FLOAT3,
    .vertexStrideInBytes=32,.indexBuffer=(CUdeviceptr)d->indices+4ull*span[2],
    .indexFormat=OPTIX_INDICES_FORMAT_UNSIGNED_INT3,.numIndexTriplets=span[3]/3,
    .flags=&flags,.numSbtRecords=1
  }};
  bool compact=keys==1 && span[3]>=300;
  return build(r,&triangles,keys,compact,gas);
}

static bool moving_instance(Request *r,const RtInstance *o,OptixInstance *instance) {
  // OptixMatrixMotionTransform has room for two matrices inline. Additional
  // matrices immediately follow those two, with the same row-major layout.
  struct Motion {
    OptixMatrixMotionTransform node;
    RtMatrix extra[BS_MOTION_SRT_KEYS-2];
  } motion={.node={
    .child=instance->traversableHandle,
    .motionOptions={.numKeys=o->keys,.timeEnd=1.f}
  }};
  static_assert(sizeof motion.node.transform==2*sizeof(RtMatrix));
  static_assert(offsetof(struct Motion,extra)==sizeof motion.node);
  memcpy(motion.node.transform,o->motion,sizeof motion.node.transform);
  size_t tail=(o->keys-2)*sizeof(RtMatrix);
  if (tail) memcpy(motion.extra,o->motion+2,tail);
  CUdeviceptr ptr;
  if (!upload(r,&ptr,&motion,sizeof motion.node+tail)) return false;
  OPTIX(optixConvertPointerToTraversableHandle(gpu.context,ptr,OPTIX_TRAVERSABLE_TYPE_MATRIX_MOTION_TRANSFORM,
                                             &instance->traversableHandle));
  return true;
}

// Same conservative swept half-extent as sp_pack_cloud. All bounds are in
// world space since sphere positions, velocities and axes already are.
static float sphere_extent(float r,float v,float u,float stretch) {
  float h=r*sqrtf(fmaxf(0,1-u*u)+stretch*stretch*(u*u));
  return h*1.00001f+fabsf(v)*.5000005f;
}

static bool sphere_buffers(Request *r,const RtLaunch *h,RtLaunch *d,CUdeviceptr *boxes) {
  CUdeviceptr ptr;
  if (!upload(r,&ptr,h->spheres,h->sphere_count*sizeof(RtSphere))) return false;
  d->spheres=(const RtSphere *)(uintptr_t)ptr;
  OptixAabb *bounds=calloc(h->sphere_count,sizeof *bounds);
  if (!bounds) {
    snprintf(r->message,r->capacity,"cannot allocate OptiX sphere bounds");
    return false;
  }
  for (unsigned i=0;i<h->sphere_count;i++) {
    RtSphere s=h->spheres[i];
    BsCamVec4 c=s.center,v=s.velocity,a=s.axis;
    float x=sphere_extent(c.w,v.x,a.x,v.w),y=sphere_extent(c.w,v.y,a.y,v.w);
    float z=sphere_extent(c.w,v.z,a.z,v.w);
    bounds[i]=(OptixAabb){c.x-x,c.y-y,c.z-z,c.x+x,c.y+y,c.z+z};
  }
  bool ok=upload(r,boxes,bounds,h->sphere_count*sizeof *bounds);
  free(bounds);
  return ok;
}

static bool cloud_mesh(Request *r,const RtInstance *o,CUdeviceptr boxes,OptixInstance *instance) {
  unsigned flags=OPTIX_GEOMETRY_FLAG_DISABLE_ANYHIT;
  CUdeviceptr first=boxes+sizeof(OptixAabb)*o->first_sphere;
  OptixBuildInput cloud={.type=OPTIX_BUILD_INPUT_TYPE_CUSTOM_PRIMITIVES,.customPrimitiveArray={
    .aabbBuffers=&first,.numPrimitives=o->sphere_count,.numSbtRecords=1,
    .flags=&flags,.primitiveIndexOffset=o->first_sphere
  }};
  instance->sbtOffset=1;
  return build(r,&cloud,1,false,&instance->traversableHandle);
}

static bool instance_tree(Request *r,const OptixInstance *instances,unsigned count,uint64_t *tree) {
  CUdeviceptr array;
  if (!upload(r,&array,instances,count*sizeof *instances)) return false;
  OptixBuildInput top={.type=OPTIX_BUILD_INPUT_TYPE_INSTANCES,
    .instanceArray={.instances=array,.numInstances=count}};
  OptixTraversableHandle ias;
  if (!build(r,&top,1,false,&ias)) return false;
  *tree=ias;
  return true;
}

static bool assemble(Request *r,const RtFrame *f,RtLaunch *d,OptixInstance *instances) {
  const RtLaunch *h=&f->launch;
  CUdeviceptr boxes=0;
  if (h->sphere_count && !sphere_buffers(r,h,d,&boxes)) return false;
  bool nulls=false;
  for (unsigned i=0;i<f->instance_count;i++) {
    const RtInstance *o=f->instances+i;
    OptixInstance *it=instances+i;
    *it=(OptixInstance){.transform={1,0,0,0,0,1,0,0,0,0,1,0},
      .instanceId=i,.visibilityMask=o->mask,
      .flags=o->alpha ? OPTIX_INSTANCE_FLAG_NONE : OPTIX_INSTANCE_FLAG_DISABLE_ANYHIT};
    if (o->sphere_count) {
      if (!cloud_mesh(r,o,boxes,it)) return false;
      continue;
    }
    OptixTraversableHandle *gas=gpu.scene.meshes+o->mesh;
    if (!*gas) {
      r->pool=&gpu.scene.model;
      if (!triangle_mesh(r,h->spans+4*o->mesh,d,gas)) return false;
      r->pool=&gpu.scene.placement;
    }
    it->traversableHandle=*gas;
    if (o->keys) {
      if (!moving_instance(r,o,it)) return false;
    } else if (o->mask) {
      memcpy(it->transform,o->transform.row,sizeof it->transform);
    }
    nulls|=o->null_medium;
  }
  if (!instance_tree(r,instances,f->instance_count,&d->tree)) return false;
  d->solid_tree=d->tree;
  if (!nulls) return true;
  // All eight hardware mask bits belong to ray classes and scrims. A
  // second IAS shares the GASes and masks out just the null boundaries.
  for (unsigned i=0;i<f->instance_count;i++)
    if (f->instances[i].null_medium) instances[i].visibilityMask=0;
  return instance_tree(r,instances,f->instance_count,&d->solid_tree);
}

// Ignore host addresses. Motion matrices are stored consecutively in
// draw order by geometry_packet and are compared separately below.
static bool same_instances(Snapshot snapshot,const RtFrame *f) {
  if (snapshot.size!=f->instance_count*sizeof(RtInstance)) return false;
  const RtInstance *previous=snapshot.bytes;
  for (unsigned i=0;i<f->instance_count;i++) {
    RtInstance it=f->instances[i],old=previous[i];
    if (memcmp(&it.transform,&old.transform,sizeof it.transform) ||
        it.keys!=old.keys || it.mesh!=old.mesh || it.mask!=old.mask || it.alpha!=old.alpha ||
        it.null_medium!=old.null_medium || it.first_sphere!=old.first_sphere ||
        it.sphere_count!=old.sphere_count) return false;
  }
  return true;
}

static bool hierarchy(Request *r,const RtFrame *f,RtLaunch *d) {
  Resident *s=&gpu.scene;
  const RtLaunch *h=&f->launch;
  size_t nv=4ull*f->nv,ni=4ull*f->ni,ns=4ull*f->ns;
  size_t spheres=h->sphere_count*sizeof(RtSphere),motion=h->motion_count*sizeof(RtMatrix);
  bool model=s->meshes && f->bank_version!=0 && s->bank_id==f->bank_id &&
      s->bank_version==f->bank_version && s->nv==f->nv && s->ni==f->ni && s->ns==f->ns;
  if (!model) {
    free(s->meshes);
    s->meshes=calloc(f->ns/4,sizeof *s->meshes);
    if (!s->meshes) goto fail;
    s->model.used=0;
    r->pool=&s->model;
    CUdeviceptr ptr;
    if (!upload(r,&ptr,h->vertices,nv)) return false;
    s->positions=(const float *)ptr;
    if (!upload(r,&ptr,h->indices,ni)) return false;
    s->triangles=(const uint32_t *)ptr;
    if (!upload(r,&ptr,h->spans,ns)) return false;
    s->ranges=(const uint32_t *)ptr;
    s->bank_id=f->bank_id;
    s->bank_version=f->bank_version;
    s->nv=f->nv;
    s->ni=f->ni;
    s->ns=f->ns;
  }
  d->vertices=s->positions;
  d->indices=s->triangles;
  d->spans=s->ranges;
  if (model && same_instances(s->instances,f) && matches(s->motion,h->motion,motion) &&
      matches(s->spheres,h->spheres,spheres)) {
    d->tree=s->tree;
    d->solid_tree=s->solid_tree;
    d->spheres=s->clouds;
    return true;
  }
  if (!save(&s->instances,f->instances,f->instance_count*sizeof(RtInstance)) ||
      !save(&s->motion,h->motion,motion) || !save(&s->spheres,h->spheres,spheres)) goto fail;
  // Keep no dangling pointers into the host packet.
  for (unsigned i=0;i<f->instance_count;i++)
    ((RtInstance *)s->instances.bytes)[i].motion=NULL;
  s->placement.used=0;
  r->pool=&s->placement;
  OptixInstance *instances=calloc(f->instance_count,sizeof *instances);
  if (!instances) goto fail;
  bool ok=assemble(r,f,d,instances);
  free(instances);
  if (!ok) return false;
  s->tree=d->tree;
  s->solid_tree=d->solid_tree;
  s->clouds=d->spheres;
  trim(&s->model);
  trim(&s->placement);
  CUDA(cuEventRecord(gpu.ready,gpu.build));
  if (s->scratch.size>(4u<<20)) {
    CUDA(cuStreamSynchronize(gpu.build));
    drop_alloc(&s->scratch);
  }
  return true;
fail:
  snprintf(r->message,r->capacity,"cannot retain OptiX geometry");
  return false;
}
