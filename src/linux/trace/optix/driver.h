// Included only in the separately compiled module. Lazily link the two
// entry points in one primary context. No scene data survives a request.
#pragma once
#include <cuda.h>
#include <optix.h>
#include <optix_function_table.h>
#include <dlfcn.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static const char program[]={
#embed <trace.ptx>
,0};

typedef struct {
  OptixModule module;
  OptixProgramGroup groups[4];
  OptixPipeline pipeline;
  OptixShaderBindingTable sbt;
} Pipeline;
typedef struct {
  CUcontext cuda;
  CUdevice device;
  char name[128];
  void *library;
  OptixFunctionTable api;
  OptixDeviceContext context;
  Pipeline general,rigid;
} Driver;
static Driver gpu;
static pthread_mutex_t lock=PTHREAD_MUTEX_INITIALIZER;

// Keep error text on the calling film's thread. One list owns all temporary
// CUDA allocations, including partially built acceleration structures.
typedef struct {
  char *message;
  size_t capacity;
  CUdeviceptr *buffers;
  size_t allocated,limit;
  char log[1024];
  uint64_t rays;
  Pipeline *pass;
} Request;

static bool cuda_ok(Request *r,CUresult code,const char *op) {
  if (code==CUDA_SUCCESS) return true;
  const char *why=NULL;
  cuGetErrorString(code,&why);
  snprintf(r->message,r->capacity,"%s failed (%d): %s",op,code,why ? why : "CUDA error");
  return false;
}
static bool optix_ok(Request *r,OptixResult code,const char *op) {
  if (code==OPTIX_SUCCESS) return true;
  snprintf(r->message,r->capacity,"%s: %s %.800s",op,gpu.api.optixGetErrorName(code),r->log);
  return false;
}
#define CUDA(call) do { if (!cuda_ok(r,(call),#call)) return false; } while (0)
#define OPTIX(call) do { if (!optix_ok(r,gpu.api.call,#call)) return false; } while (0)

static bool initialize(Request *r) {
  gpu.library=dlopen("libnvoptix.so.1",RTLD_NOW|RTLD_LOCAL);
  OptixQueryFunctionTable_t *query=gpu.library ?
    (OptixQueryFunctionTable_t *)dlsym(gpu.library,"optixQueryFunctionTable") : NULL;
  if (!query || query(OPTIX_ABI_VERSION,0,NULL,NULL,&gpu.api,sizeof gpu.api)!=OPTIX_SUCCESS) {
    snprintf(r->message,r->capacity,"NVIDIA driver lacks OptiX ABI %d",OPTIX_ABI_VERSION);
    return false;
  }
  OPTIX(optixDeviceContextCreate(gpu.cuda,NULL,&gpu.context));
  return true;
}

// Opaque, untextured, isotropic triangles can use a smaller program and
// a fixed two-level traversal graph. Camera motion and AOV requests are
// independent of this choice. Never select by film name or sample count.
static bool rigid_scene(const RtFrame *f) {
  const RtLaunch *h=&f->launch;
  if (f->shade || h->motion_count || h->image_count || h->alpha || h->sphere_count) return false;
  for (unsigned i=0;i<h->count;i++) {
    const RtDraw *o=h->draws+i;
    if (o->material.medium.w>1 || o->material.anisotropy || o->maps.water ||
        (h->spans[4*o->mesh+1]&(BS_SPAN_MOVING|BS_SPAN_PAINT))) return false;
  }
  return true;
}

static bool pipeline(Request *r) {
  if (!gpu.context && !initialize(r)) return false;
  Pipeline *p=r->pass;
  bool rigid=p==&gpu.rigid;
  OptixPipelineCompileOptions compile={
    .usesMotionBlur=!rigid,
    .traversableGraphFlags=rigid ? OPTIX_TRAVERSABLE_GRAPH_FLAG_ALLOW_SINGLE_LEVEL_INSTANCING
                                 : OPTIX_TRAVERSABLE_GRAPH_FLAG_ALLOW_ANY,
    .numPayloadValues=5,.numAttributeValues=2,.pipelineLaunchParamsVariableName="frame",
    .usesPrimitiveTypeFlags=OPTIX_PRIMITIVE_TYPE_FLAGS_TRIANGLE|(rigid ? 0 : OPTIX_PRIMITIVE_TYPE_FLAGS_CUSTOM)
  };
  OptixModuleCompileOptions options={.maxRegisterCount=OPTIX_COMPILE_DEFAULT_MAX_REGISTER_COUNT,
    .optLevel=OPTIX_COMPILE_OPTIMIZATION_DEFAULT,.debugLevel=OPTIX_COMPILE_DEBUG_LEVEL_NONE};
  size_t length=sizeof r->log;
  OPTIX(optixModuleCreate(gpu.context,&options,&compile,program,sizeof program-1,r->log,&length,&p->module));

  OptixProgramGroupDesc stages[]={
    {.kind=OPTIX_PROGRAM_GROUP_KIND_RAYGEN,.raygen={p->module,rigid ? "__raygen__rigid" : "__raygen__paths"}},
    {.kind=OPTIX_PROGRAM_GROUP_KIND_MISS,.miss={p->module,"__miss__sky"}},
    {.kind=OPTIX_PROGRAM_GROUP_KIND_HITGROUP,
     .hitgroup={.moduleCH=p->module,.entryFunctionNameCH="__closesthit__triangle",
                .moduleAH=rigid ? NULL : p->module,.entryFunctionNameAH=rigid ? NULL : "__anyhit__coverage"}},
    {.kind=OPTIX_PROGRAM_GROUP_KIND_HITGROUP,
     .hitgroup={.moduleCH=p->module,.entryFunctionNameCH="__closesthit__sphere",
                .moduleIS=p->module,.entryFunctionNameIS="__intersection__sphere"}}
  };
  OptixProgramGroupOptions group_options={0};
  alignas(OPTIX_SBT_RECORD_ALIGNMENT) unsigned char records[4][OPTIX_SBT_RECORD_HEADER_SIZE];
  unsigned count=rigid ? 3 : 4;
  for (unsigned i=0;i<count;i++) {
    length=sizeof r->log;
    r->log[0]=0;
    OPTIX(optixProgramGroupCreate(gpu.context,&stages[i],1,&group_options,r->log,&length,p->groups+i));
    OPTIX(optixSbtRecordPackHeader(p->groups[i],records[i]));
  }
  OptixPipelineLinkOptions link={.maxTraceDepth=1};
  length=sizeof r->log;
  r->log[0]=0;
  OPTIX(optixPipelineCreate(gpu.context,&compile,&link,p->groups,count,r->log,&length,&p->pipeline));
  // One trace at a time, at most IAS -> motion transform -> GAS.
  OptixStackSizes sizes[4]={0};
  for (unsigned i=0;i<count;i++)
    OPTIX(optixProgramGroupGetStackSize(p->groups[i],&sizes[i],p->pipeline));
  unsigned extra=sizes[1].cssMS;
  for (unsigned i=2;i<count;i++) {
    if (sizes[i].cssCH>extra) extra=sizes[i].cssCH;
    unsigned intersection=sizes[i].cssIS+sizes[i].cssAH;
    if (intersection>extra) extra=intersection;
  }
  OPTIX(optixPipelineSetStackSize(p->pipeline,0,0,sizes[0].cssRG+extra,rigid ? 2 : 3));
  CUdeviceptr base;
  unsigned stride=sizeof records[0];
  CUDA(cuMemAlloc(&base,count*stride));
  p->sbt=(OptixShaderBindingTable){.raygenRecord=base,
    .missRecordBase=base+stride,.missRecordStrideInBytes=stride,.missRecordCount=1,
    .hitgroupRecordBase=base+2*stride,.hitgroupRecordStrideInBytes=stride,.hitgroupRecordCount=count-2};
  CUDA(cuMemcpyHtoD(base,records,count*stride));
  return true;
}

static void discard_pipeline(Pipeline *p) {
  if (p->sbt.raygenRecord) cuMemFree(p->sbt.raygenRecord);
  if (p->pipeline) gpu.api.optixPipelineDestroy(p->pipeline);
  for (unsigned i=0;i<4;i++) if (p->groups[i]) gpu.api.optixProgramGroupDestroy(p->groups[i]);
  if (p->module) gpu.api.optixModuleDestroy(p->module);
}

static bool push_context(Request *r) {
  if (!gpu.cuda) {
    CUDA(cuInit(0));
    CUDA(cuDeviceGet(&gpu.device,0));
    CUDA(cuDeviceGetName(gpu.name,sizeof gpu.name,gpu.device));
    CUDA(cuDevicePrimaryCtxRetain(&gpu.cuda,gpu.device));
  }
  CUDA(cuCtxPushCurrent(gpu.cuda));
  return true;
}

static bool upload(Request *r,CUdeviceptr *ptr,const void *src,size_t bytes) {
  if (r->allocated>=r->limit) {
    snprintf(r->message,r->capacity,"OptiX buffer count exceeded");
    return false;
  }
  CUDA(cuMemAlloc(ptr,bytes));
  r->buffers[r->allocated++]=*ptr;
  if (src) CUDA(cuMemcpyHtoD(*ptr,src,bytes));
  return true;
}

static bool build(Request *r,const OptixBuildInput *input,unsigned keys,OptixTraversableHandle *handle) {
  OptixAccelBuildOptions options={.buildFlags=OPTIX_BUILD_FLAG_PREFER_FAST_TRACE,
    .operation=OPTIX_BUILD_OPERATION_BUILD,.motionOptions={.numKeys=keys,.timeEnd=1.f}};
  OptixAccelBufferSizes sizes;
  OPTIX(optixAccelComputeMemoryUsage(gpu.context,&options,input,1,&sizes));
  CUdeviceptr out,tmp;
  if (!upload(r,&out,NULL,sizes.outputSizeInBytes)) return false;
  CUDA(cuMemAlloc(&tmp,sizes.tempSizeInBytes));
  OptixResult result=gpu.api.optixAccelBuild(gpu.context,0,&options,input,1,tmp,sizes.tempSizeInBytes,
      out,sizes.outputSizeInBytes,handle,NULL,0);
  CUresult released=cuMemFree(tmp);
  return optix_ok(r,result,"optixAccelBuild") && cuda_ok(r,released,"free BVH scratch");
}

#include "hierarchy.h"

// The film owns one request and CUDA stream. Workers prepare rays and
// shade in parallel, taking turns only for the device transfer and launch.
typedef struct {
  Request *request;
  RtLaunch *device;
  CUdeviceptr params;
  pthread_mutex_t mutex;
  bool failed;
} Batch;

static bool send_rays(Batch *b,const RtRay *rays,RtHit *hits,uint32_t count) {
  Request *r=b->request;
  CUDA(cuMemcpyHtoD((CUdeviceptr)b->device->rays,rays,count*sizeof *rays));
  OPTIX(optixLaunch(r->pass->pipeline,0,b->params,sizeof(RtLaunch),&r->pass->sbt,count,1,1));
  CUDA(cuStreamSynchronize(0));
  CUDA(cuMemcpyDtoH(hits,(CUdeviceptr)b->device->hits,count*sizeof *hits));
  r->rays+=count;
  return true;
}

static int submit(void *context,const RtRay *rays,RtHit *hits,uint32_t count) {
  Batch *b=context;
  Request *r=b->request;
  pthread_mutex_lock(&b->mutex);
  bool ok=false;
  if (!b->failed && count && count<=RtBatchSize &&
      cuda_ok(r,cuCtxPushCurrent(gpu.cuda),"bind worker context")) {
    CUcontext previous;
    ok=send_rays(b,rays,hits,count);
    CUresult pop=cuCtxPopCurrent(&previous);
    if (ok) ok=cuda_ok(r,pop,"restore worker context");
  }
  b->failed=!ok;
  pthread_mutex_unlock(&b->mutex);
  return ok;
}

static bool launch(Request *r,const RtFrame *f,OptixInstance *instances,OptixTraversableHandle *meshes) {
  const RtLaunch *h=&f->launch;
  RtLaunch d=*h;
  CUdeviceptr ptr;
  size_t pixels=(size_t)h->width*h->height,sky=(size_t)h->sky_width*h->sky_height;
#define BUFFER(field,src,bytes) do { \
    if (!upload(r,&ptr,(src),(bytes))) return false; \
    d.field=(void *)(uintptr_t)ptr; \
  } while (0)
  if (f->nv) BUFFER(vertices,h->vertices,4ull*f->nv);
  if (f->ni) BUFFER(indices,h->indices,4ull*f->ni);
  if (f->ns) BUFFER(spans,h->spans,4ull*f->ns);
  if (h->count) BUFFER(draws,h->draws,h->count*sizeof(RtDraw));
  if (h->image_count) {
    BUFFER(images,h->images,h->image_count*sizeof(RtImage));
    BUFFER(texels,h->texels,h->texel_count*sizeof(BsCamVec4));
  }
  if (!hierarchy(r,f,&d,instances,meshes)) return false;
  if (f->shade) {
    BUFFER(rays,NULL,RtBatchSize*sizeof(RtRay));
    BUFFER(hits,NULL,RtBatchSize*sizeof(RtHit));
    if (!upload(r,&ptr,&d,sizeof d)) return false;
    Batch batch={.request=r,.device=&d,.params=ptr,.mutex=PTHREAD_MUTEX_INITIALIZER};
    const char *error=f->shade(f->host,submit,&batch);
    pthread_mutex_destroy(&batch.mutex);
    if (error && !r->message[0]) snprintf(r->message,r->capacity,"%s",error);
    return !error;
  }
  if (h->motion_count) BUFFER(motion,h->motion,h->motion_count*sizeof(RtMatrix));
  BUFFER(sobol,h->sobol,1024*128*sizeof(uint16_t));
  BUFFER(energy,h->energy,BS_OPTIX_ENERGY_BYTES);
  if (h->backdrop) BUFFER(backdrop,h->backdrop,pixels*sizeof(BsCamVec4));
  if (sky) {
    BUFFER(sky,h->sky,sky*sizeof(BsCamVec4));
    BUFFER(cdf,h->cdf,(sky+1)*sizeof(double));
  }
  BUFFER(output,NULL,pixels*sizeof(BsCamVec4));
  if (h->glossy) BUFFER(glossy,NULL,pixels*sizeof(BsCamVec4));
  if (h->guide) BUFFER(guide,NULL,pixels*sizeof(RtGuide));
  if (h->media) BUFFER(media,NULL,3*pixels*sizeof(BsCamVec4));
  if (h->matte) BUFFER(matte,NULL,pixels*sizeof(BsCamVec4));
  if (h->groups) BUFFER(groups,NULL,8*pixels*sizeof(BsCamVec4));
#undef BUFFER
  if (!upload(r,&ptr,&d,sizeof d)) return false;
  OPTIX(optixLaunch(r->pass->pipeline,0,ptr,sizeof d,&r->pass->sbt,d.width,d.height,1));
  CUDA(cuStreamSynchronize(0));
  CUDA(cuMemcpyDtoH(h->output,(CUdeviceptr)d.output,pixels*sizeof(BsCamVec4)));
  if (h->glossy) CUDA(cuMemcpyDtoH(h->glossy,(CUdeviceptr)d.glossy,pixels*sizeof(BsCamVec4)));
  if (h->guide) CUDA(cuMemcpyDtoH(h->guide,(CUdeviceptr)d.guide,pixels*sizeof(RtGuide)));
  if (h->media) CUDA(cuMemcpyDtoH(h->media,(CUdeviceptr)d.media,3*pixels*sizeof(BsCamVec4)));
  if (h->matte) CUDA(cuMemcpyDtoH(h->matte,(CUdeviceptr)d.matte,pixels*sizeof(BsCamVec4)));
  if (h->groups) CUDA(cuMemcpyDtoH(h->groups,(CUdeviceptr)d.groups,8*pixels*sizeof(BsCamVec4)));
  return true;
}

int pt_optix_render(uint64_t abi,const RtFrame *f,char *message,size_t capacity) {
  if (abi!=BS_OPTIX_ABI) {
    snprintf(message,capacity,"OptiX module ABI mismatch, rebuild with scripts/build-optix.sh");
    return 0;
  }
  message[0]=0;
  Request request={.message=message,.capacity=capacity,.limit=f->ns/4+2ull*f->instance_count+48};
  Request *r=&request;
  OptixInstance *instances=calloc(f->instance_count,sizeof *instances);
  OptixTraversableHandle *meshes=calloc(f->ns/4+1,sizeof *meshes);
  r->buffers=calloc(r->limit,sizeof *r->buffers);
  bool ok=false;
  pthread_mutex_lock(&lock);
  if (!instances || !meshes || !r->buffers) snprintf(message,capacity,"cannot allocate OptiX hierarchy");
  else if (push_context(r)) {
    CUcontext previous;
    r->pass=rigid_scene(f) ? &gpu.rigid : &gpu.general;
    if (!r->pass->pipeline && !pipeline(r)) {
      discard_pipeline(&gpu.rigid);
      discard_pipeline(&gpu.general);
      if (gpu.context) gpu.api.optixDeviceContextDestroy(gpu.context);
      if (gpu.library) dlclose(gpu.library);
      cuCtxPopCurrent(&previous);
      cuDevicePrimaryCtxRelease(gpu.device);
      gpu=(Driver){0};
    } else {
      ok=launch(r,f,instances,meshes);
      while (r->allocated) cuMemFree(r->buffers[--r->allocated]);
      CUresult pop=cuCtxPopCurrent(&previous);
      if (ok) ok=cuda_ok(r,pop,"restore CUDA context");
      if (ok && f->shade) snprintf(message,capacity,"%s, OptiX %d, batched %llu rays, host shading",
          gpu.name,OPTIX_VERSION,(unsigned long long)r->rays);
      else if (ok) snprintf(message,capacity,"%s, OptiX %d, device shading%s",gpu.name,OPTIX_VERSION,
                            r->pass==&gpu.rigid ? " (rigid)" : "");
    }
  }
  pthread_mutex_unlock(&lock);
  free(r->buffers);
  free(meshes);
  free(instances);
  return ok;
}
