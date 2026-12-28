// Included only in the separately compiled module. Keep one pipeline and
// primary context for the process. No scene data survives a request.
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
  CUcontext cuda;
  CUdevice device;
  char name[128];
  void *library;
  OptixFunctionTable api;
  OptixDeviceContext context;
  OptixModule module;
  OptixProgramGroup groups[3];
  OptixPipeline pipeline;
  OptixShaderBindingTable sbt;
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

static bool pipeline(Request *r) {
  gpu.library=dlopen("libnvoptix.so.1",RTLD_NOW|RTLD_LOCAL);
  OptixQueryFunctionTable_t *query=gpu.library ?
    (OptixQueryFunctionTable_t *)dlsym(gpu.library,"optixQueryFunctionTable") : NULL;
  if (!query || query(OPTIX_ABI_VERSION,0,NULL,NULL,&gpu.api,sizeof gpu.api)!=OPTIX_SUCCESS) {
    snprintf(r->message,r->capacity,"NVIDIA driver lacks OptiX ABI %d",OPTIX_ABI_VERSION);
    return false;
  }
  OPTIX(optixDeviceContextCreate(gpu.cuda,NULL,&gpu.context));
  OptixPipelineCompileOptions compile={
    .traversableGraphFlags=OPTIX_TRAVERSABLE_GRAPH_FLAG_ALLOW_SINGLE_LEVEL_INSTANCING,
    .numPayloadValues=5,.numAttributeValues=2,.pipelineLaunchParamsVariableName="frame",
    .usesPrimitiveTypeFlags=OPTIX_PRIMITIVE_TYPE_FLAGS_TRIANGLE
  };
  OptixModuleCompileOptions options={.maxRegisterCount=OPTIX_COMPILE_DEFAULT_MAX_REGISTER_COUNT,
    .optLevel=OPTIX_COMPILE_OPTIMIZATION_DEFAULT,.debugLevel=OPTIX_COMPILE_DEBUG_LEVEL_NONE};
  size_t length=sizeof r->log;
  OPTIX(optixModuleCreate(gpu.context,&options,&compile,program,sizeof program-1,r->log,&length,&gpu.module));

  OptixProgramGroupDesc stages[]={
    {.kind=OPTIX_PROGRAM_GROUP_KIND_RAYGEN,.raygen={gpu.module,"__raygen__paths"}},
    {.kind=OPTIX_PROGRAM_GROUP_KIND_MISS,.miss={gpu.module,"__miss__sky"}},
    {.kind=OPTIX_PROGRAM_GROUP_KIND_HITGROUP,
     .hitgroup={.moduleCH=gpu.module,.entryFunctionNameCH="__closesthit__triangle"}}
  };
  OptixProgramGroupOptions group_options={0};
  alignas(OPTIX_SBT_RECORD_ALIGNMENT) unsigned char records[3][OPTIX_SBT_RECORD_HEADER_SIZE];
  for (unsigned i=0;i<3;i++) {
    length=sizeof r->log;
    r->log[0]=0;
    OPTIX(optixProgramGroupCreate(gpu.context,&stages[i],1,&group_options,r->log,&length,gpu.groups+i));
    OPTIX(optixSbtRecordPackHeader(gpu.groups[i],records[i]));
  }
  OptixPipelineLinkOptions link={.maxTraceDepth=1};
  length=sizeof r->log;
  r->log[0]=0;
  OPTIX(optixPipelineCreate(gpu.context,&compile,&link,gpu.groups,3,r->log,&length,&gpu.pipeline));
  // Paths iterate in raygen. At most one closest-hit or miss frame sits
  // above it. There are no callables or custom intersections.
  OptixStackSizes sizes[3]={0};
  for (unsigned i=0;i<3;i++)
    OPTIX(optixProgramGroupGetStackSize(gpu.groups[i],&sizes[i],gpu.pipeline));
  unsigned extra=sizes[1].cssMS>sizes[2].cssCH ? sizes[1].cssMS : sizes[2].cssCH;
  OPTIX(optixPipelineSetStackSize(gpu.pipeline,0,0,sizes[0].cssRG+extra,2));
  CUdeviceptr base;
  CUDA(cuMemAlloc(&base,sizeof records));
  unsigned stride=sizeof records[0];
  gpu.sbt=(OptixShaderBindingTable){.raygenRecord=base,
    .missRecordBase=base+stride,.missRecordStrideInBytes=stride,.missRecordCount=1,
    .hitgroupRecordBase=base+2*stride,.hitgroupRecordStrideInBytes=stride,.hitgroupRecordCount=1};
  CUDA(cuMemcpyHtoD(base,records,sizeof records));
  return true;
}

static void discard_pipeline(void) {
  if (gpu.sbt.raygenRecord) cuMemFree(gpu.sbt.raygenRecord);
  if (gpu.pipeline) gpu.api.optixPipelineDestroy(gpu.pipeline);
  for (unsigned i=0;i<3;i++) if (gpu.groups[i]) gpu.api.optixProgramGroupDestroy(gpu.groups[i]);
  if (gpu.module) gpu.api.optixModuleDestroy(gpu.module);
  if (gpu.context) gpu.api.optixDeviceContextDestroy(gpu.context);
  if (gpu.library) dlclose(gpu.library);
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

static bool build(Request *r,const OptixBuildInput *input,OptixTraversableHandle *handle) {
  OptixAccelBuildOptions options={.buildFlags=OPTIX_BUILD_FLAG_PREFER_FAST_TRACE,
    .operation=OPTIX_BUILD_OPERATION_BUILD};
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

static bool hierarchy(Request *r,const RtFrame *f,RtLaunch *d,OptixInstance *instances,
                      OptixTraversableHandle *meshes) {
  const RtLaunch *h=&f->launch;
  unsigned flags=OPTIX_GEOMETRY_FLAG_DISABLE_ANYHIT;
  for (unsigned i=0;i<h->count;i++) {
    const RtDraw *o=h->draws+i;
    OptixTraversableHandle *gas=meshes+o->mesh;
    if (!*gas) {
      const uint32_t *span=h->spans+4*o->mesh;
      CUdeviceptr vertices=(CUdeviceptr)d->vertices+32ull*span[0];
      OptixBuildInput triangles={.type=OPTIX_BUILD_INPUT_TYPE_TRIANGLES,.triangleArray={
        .vertexBuffers=&vertices,.numVertices=span[1],.vertexFormat=OPTIX_VERTEX_FORMAT_FLOAT3,
        .vertexStrideInBytes=32,.indexBuffer=(CUdeviceptr)d->indices+4ull*span[2],
        .indexFormat=OPTIX_INDICES_FORMAT_UNSIGNED_INT3,.numIndexTriplets=span[3]/3,
        .flags=&flags,.numSbtRecords=1
      }};
      if (!build(r,&triangles,gas)) return false;
    }
    instances[i]=(OptixInstance){.transform={
      o->x.x,o->y.x,o->z.x,o->origin.x,
      o->x.y,o->y.y,o->z.y,o->origin.y,
      o->x.z,o->y.z,o->z.z,o->origin.z},
      .instanceId=i,.visibilityMask=o->mask,.traversableHandle=*gas};
  }
  CUdeviceptr array;
  if (!upload(r,&array,instances,h->count*sizeof *instances)) return false;
  OptixBuildInput top={.type=OPTIX_BUILD_INPUT_TYPE_INSTANCES,
    .instanceArray={.instances=array,.numInstances=h->count}};
  OptixTraversableHandle ias;
  if (!build(r,&top,&ias)) return false;
  d->tree=ias;
  return true;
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
  BUFFER(vertices,h->vertices,4ull*f->nv);
  BUFFER(indices,h->indices,4ull*f->ni);
  BUFFER(spans,h->spans,4ull*f->ns);
  BUFFER(draws,h->draws,h->count*sizeof(RtDraw));
  BUFFER(sobol,h->sobol,1024*128*sizeof(uint16_t));
  BUFFER(energy,h->energy,28*28*2*sizeof(float));
  if (h->backdrop) BUFFER(backdrop,h->backdrop,pixels*sizeof(BsCamVec4));
  if (sky) {
    BUFFER(sky,h->sky,sky*sizeof(BsCamVec4));
    BUFFER(cdf,h->cdf,(sky+1)*sizeof(double));
  }
  BUFFER(output,NULL,pixels*sizeof(BsCamVec4));
  if (h->glossy) BUFFER(glossy,NULL,pixels*sizeof(BsCamVec4));
  if (h->guide) BUFFER(guide,NULL,pixels*sizeof(RtGuide));
#undef BUFFER
  if (!hierarchy(r,f,&d,instances,meshes)) return false;
  if (!upload(r,&ptr,&d,sizeof d)) return false;
  OPTIX(optixLaunch(gpu.pipeline,0,ptr,sizeof d,&gpu.sbt,d.width,d.height,1));
  CUDA(cuStreamSynchronize(0));
  CUDA(cuMemcpyDtoH(h->output,(CUdeviceptr)d.output,pixels*sizeof(BsCamVec4)));
  if (h->glossy) CUDA(cuMemcpyDtoH(h->glossy,(CUdeviceptr)d.glossy,pixels*sizeof(BsCamVec4)));
  if (h->guide) CUDA(cuMemcpyDtoH(h->guide,(CUdeviceptr)d.guide,pixels*sizeof(RtGuide)));
  return true;
}

int pt_optix_render(uint64_t abi,const RtFrame *f,char *message,size_t capacity) {
  if (abi!=BS_OPTIX_ABI) {
    snprintf(message,capacity,"OptiX module ABI mismatch, rebuild with scripts/build-optix.sh");
    return 0;
  }
  Request request={.message=message,.capacity=capacity,.limit=f->ns/4+16};
  Request *r=&request;
  OptixInstance *instances=calloc(f->launch.count,sizeof *instances);
  OptixTraversableHandle *meshes=calloc(f->ns/4,sizeof *meshes);
  r->buffers=calloc(r->limit,sizeof *r->buffers);
  bool ok=false;
  pthread_mutex_lock(&lock);
  if (!instances || !meshes || !r->buffers) snprintf(message,capacity,"cannot allocate OptiX hierarchy");
  else if (push_context(r)) {
    CUcontext previous;
    if (!gpu.pipeline && !pipeline(r)) {
      discard_pipeline();
      cuCtxPopCurrent(&previous);
      cuDevicePrimaryCtxRelease(gpu.device);
      gpu=(Driver){0};
    } else {
      ok=launch(r,f,instances,meshes);
      while (r->allocated) cuMemFree(r->buffers[--r->allocated]);
      CUresult pop=cuCtxPopCurrent(&previous);
      if (ok) ok=cuda_ok(r,pop,"restore CUDA context");
      if (ok) snprintf(message,capacity,"%s, OptiX %d",gpu.name,OPTIX_VERSION);
    }
  }
  pthread_mutex_unlock(&lock);
  free(r->buffers);
  free(meshes);
  free(instances);
  return ok;
}
