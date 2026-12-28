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
  return build(r,&triangles,keys,gas);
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
  return build(r,&cloud,1,&instance->traversableHandle);
}

static bool instance_tree(Request *r,const OptixInstance *instances,unsigned count,uint64_t *tree) {
  CUdeviceptr array;
  if (!upload(r,&array,instances,count*sizeof *instances)) return false;
  OptixBuildInput top={.type=OPTIX_BUILD_INPUT_TYPE_INSTANCES,
    .instanceArray={.instances=array,.numInstances=count}};
  OptixTraversableHandle ias;
  if (!build(r,&top,1,&ias)) return false;
  *tree=ias;
  return true;
}

static bool hierarchy(Request *r,const RtFrame *f,RtLaunch *d,OptixInstance *instances,
                      OptixTraversableHandle *meshes) {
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
    OptixTraversableHandle *gas=meshes+o->mesh;
    if (!*gas && !triangle_mesh(r,h->spans+4*o->mesh,d,gas)) return false;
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
