// Included only in the separately compiled module. Lazily link the two
// entry points in one primary context. One lock owns the resident scene.
#pragma once
#include <cuda.h>
#include <optix.h>
#include <optix_function_table.h>
#include <dlfcn.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>
#include "../timing.h"
#include "resident.h"

static const unsigned char program[]={
#embed <trace.optixir>
};
static const unsigned char filter_program[]={
#embed <filter.fatbin>
};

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
  CUmodule filter_mod;
  CUfunction filter_fn,oidn_pack_fn,oidn_unpack_fn;
  Resident scene;
  CUstream build,trace;
  CUevent ready;
  bool direct,ser;
  uintptr_t planes[4];
  size_t pixels;
} Driver;
static Driver gpu;
static pthread_mutex_t lock=PTHREAD_MUTEX_INITIALIZER;

// Error text belongs to the calling film's thread.
typedef struct {
  char *message;
  size_t capacity;
  Pool *pool;
  double stamp;
  unsigned blas,tlas;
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
  CUDA(cuStreamCreate(&gpu.build,CU_STREAM_NON_BLOCKING));
  CUDA(cuStreamCreate(&gpu.trace,CU_STREAM_NON_BLOCKING));
  CUDA(cuEventCreate(&gpu.ready,CU_EVENT_DISABLE_TIMING));
  // GB10 can address ordinary film allocations through the CPU page
  // tables. Discrete GPUs retain the explicit device-to-host path.
  int integrated=0,pageable=0,tables=0;
  gpu.direct=cuDeviceGetAttribute(&integrated,CU_DEVICE_ATTRIBUTE_INTEGRATED,gpu.device)==CUDA_SUCCESS &&
      integrated && cuDeviceGetAttribute(&pageable,CU_DEVICE_ATTRIBUTE_PAGEABLE_MEMORY_ACCESS,gpu.device)==CUDA_SUCCESS &&
      pageable && cuDeviceGetAttribute(&tables,CU_DEVICE_ATTRIBUTE_PAGEABLE_MEMORY_ACCESS_USES_HOST_PAGE_TABLES,
                                        gpu.device)==CUDA_SUCCESS && tables;
  unsigned ser_flags=0;
  if (gpu.api.optixDeviceContextGetProperty(gpu.context,
        OPTIX_DEVICE_PROPERTY_SHADER_EXECUTION_REORDERING,&ser_flags,sizeof ser_flags)==OPTIX_SUCCESS)
    gpu.ser=ser_flags!=0;
  if (cuModuleLoadData(&gpu.filter_mod,filter_program)==CUDA_SUCCESS) {
    (void)cuModuleGetFunction(&gpu.filter_fn,gpu.filter_mod,"pt_optix_filter_pass");
    (void)cuModuleGetFunction(&gpu.oidn_pack_fn,gpu.filter_mod,"pt_optix_oidn_pack_kernel");
    (void)cuModuleGetFunction(&gpu.oidn_unpack_fn,gpu.filter_mod,"pt_optix_oidn_unpack_kernel");
  }
  return true;
}

// Opaque, untextured, isotropic triangles can use a smaller program and
// a fixed two-level traversal graph. Camera motion and AOV requests are
// independent of this choice. Never select by film name or sample count.
static bool rigid_scene(const RtFrame *f) {
  const RtLaunch *h=&f->launch;
  if (f->shade || f->gpu_volumes || h->motion_count || h->image_count || h->alpha || h->sphere_count) return false;
  for (unsigned i=0;i<h->count;i++) {
    const RtDraw *o=h->draws+i;
    if (o->material.medium.w>1 || o->material.anisotropy || o->maps.water ||
        (h->spans[4*o->mesh+1]&(BS_SPAN_MOVING|BS_SPAN_PAINT))) return false;
  }
  return true;
}

static unsigned reg_budget(bool rigid) {
  const char *s=getenv(rigid ? "BLOODSHOT_OPTIX_RIGID_REGS" : "BLOODSHOT_OPTIX_REGS");
  if (s && *s) {
    long v=strtol(s,NULL,10);
    if (v>=0 && v<=255) return (unsigned)v;
  }
  return 192u;
}

static uint32_t ser_mode(void) {
  const char *s=getenv("BLOODSHOT_OPTIX_SER");
  if (s && *s) {
    long v=strtol(s,NULL,10);
    if (v>=0 && v<=3) return (uint32_t)v;
  }
  return gpu.ser ? 2u : 0u;
}
static uint32_t ser_freq(void) {
  const char *s=getenv("BLOODSHOT_OPTIX_SER_FREQ");
  if (s && *s) {
    long v=strtol(s,NULL,10);
    if (v>=1 && v<=8) return (uint32_t)v;
  }
  return 1u;
}

static bool gpu_filter_enabled(void) {
  const char *s=getenv("BLOODSHOT_OPTIX_GPU_FILTER");
  if (s && *s) return strcmp(s,"0")!=0;
  return gpu.filter_fn!=NULL;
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
  OptixModuleCompileOptions options={.maxRegisterCount=reg_budget(rigid),
    .optLevel=OPTIX_COMPILE_OPTIMIZATION_DEFAULT,.debugLevel=OPTIX_COMPILE_DEBUG_LEVEL_NONE};
  size_t length=sizeof r->log;
  OPTIX(optixModuleCreate(gpu.context,&options,&compile,(const char *)program,sizeof program,
                          r->log,&length,&p->module));

  OptixProgramGroupDesc stages[]={
    {.kind=OPTIX_PROGRAM_GROUP_KIND_RAYGEN,.raygen={p->module,rigid ? "__raygen__rigid" : "__raygen__paths"}},
    {.kind=OPTIX_PROGRAM_GROUP_KIND_MISS,.miss={p->module,rigid ? "__miss__nop" : "__miss__sky"}},
    {.kind=OPTIX_PROGRAM_GROUP_KIND_HITGROUP,
     .hitgroup={.moduleCH=p->module,.entryFunctionNameCH=rigid ? "__closesthit__nop" : "__closesthit__triangle",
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

static bool reserve(Request *r,Allocation *a,size_t bytes) {
  if (a->size>=bytes && a->ptr) return true;
  if (a->ptr) CUDA(cuMemFree(a->ptr));
  *a=(Allocation){0};
  CUDA(cuMemAlloc(&a->ptr,bytes));
  a->size=bytes;
  return true;
}

static bool pool_slot(Request *r,Allocation **out) {
  Pool *p=r->pool;
  if (p->used==p->capacity) {
    size_t n=p->capacity ? 2*p->capacity : 16;
    Allocation *slots=realloc(p->slots,n*sizeof *slots);
    if (!slots) {
      snprintf(r->message,r->capacity,"cannot allocate OptiX buffer list");
      return false;
    }
    memset(slots+p->used,0,(n-p->used)*sizeof *slots);
    p->slots=slots;
    p->capacity=n;
  }
  *out=p->slots+p->used++;
  return true;
}

static bool upload(Request *r,CUdeviceptr *ptr,const void *src,size_t bytes) {
  Allocation *a;
  if (!pool_slot(r,&a) || !reserve(r,a,bytes)) return false;
  *ptr=a->ptr;
  if (src) CUDA(cuMemcpyHtoD(*ptr,src,bytes));
  return true;
}

static bool adopt(Request *r,CUdeviceptr ptr,size_t bytes) {
  Allocation *a;
  if (!pool_slot(r,&a)) { cuMemFree(ptr); return false; }
  if (a->ptr) CUDA(cuMemFree(a->ptr));
  *a=(Allocation){ptr,bytes};
  return true;
}

static bool upload_named(Request *r,Allocation *a,const void *src,size_t bytes,CUstream stream) {
  if (!reserve(r,a,bytes)) return false;
  if (src) {
    if (stream) CUDA(cuMemcpyHtoDAsync(a->ptr,src,bytes,stream));
    else CUDA(cuMemcpyHtoD(a->ptr,src,bytes));
  }
  return true;
}

static bool build(Request *r,const OptixBuildInput *input,unsigned keys,bool compact,
                  OptixTraversableHandle *handle) {
  unsigned flags=OPTIX_BUILD_FLAG_PREFER_FAST_TRACE|(compact ? OPTIX_BUILD_FLAG_ALLOW_COMPACTION : 0);
  OptixAccelBuildOptions options={.buildFlags=flags,
    .operation=OPTIX_BUILD_OPERATION_BUILD,.motionOptions={.numKeys=keys,.timeEnd=1.f}};
  OptixAccelBufferSizes sizes;
  OPTIX(optixAccelComputeMemoryUsage(gpu.context,&options,input,1,&sizes));
  if (!reserve(r,&gpu.scene.scratch,sizes.tempSizeInBytes)) return false;
  CUDA(cuStreamSynchronize(0));
  if (compact) {
    if (!gpu.scene.compact_size) CUDA(cuMemAlloc(&gpu.scene.compact_size,sizeof(uint64_t)));
    CUdeviceptr raw=0;
    CUDA(cuMemAlloc(&raw,sizes.outputSizeInBytes));
    OptixAccelEmitDesc emit={.result=gpu.scene.compact_size,.type=OPTIX_PROPERTY_TYPE_COMPACTED_SIZE};
    OptixResult res=gpu.api.optixAccelBuild(gpu.context,gpu.build,&options,input,1,
                                            gpu.scene.scratch.ptr,sizes.tempSizeInBytes,
                                            raw,sizes.outputSizeInBytes,handle,&emit,1);
    if (res!=OPTIX_SUCCESS) { cuMemFree(raw); return optix_ok(r,res,"optixAccelBuild"); }
    CUDA(cuStreamSynchronize(gpu.build));
    uint64_t compacted=0;
    CUDA(cuMemcpyDtoH(&compacted,gpu.scene.compact_size,sizeof compacted));
    if (compacted>0 && compacted<sizes.outputSizeInBytes) {
      CUdeviceptr out=0;
      if (!upload(r,&out,NULL,compacted)) { cuMemFree(raw); return false; }
      res=gpu.api.optixAccelCompact(gpu.context,gpu.build,*handle,out,compacted,handle);
      if (res!=OPTIX_SUCCESS) { cuMemFree(raw); return optix_ok(r,res,"optixAccelCompact"); }
      CUDA(cuStreamSynchronize(gpu.build));
      cuMemFree(raw);
    } else if (!adopt(r,raw,sizes.outputSizeInBytes)) {
      return false;
    }
  } else {
    CUdeviceptr out=0;
    if (!upload(r,&out,NULL,sizes.outputSizeInBytes)) return false;
    OPTIX(optixAccelBuild(gpu.context,gpu.build,&options,input,1,gpu.scene.scratch.ptr,
                          sizes.tempSizeInBytes,out,sizes.outputSizeInBytes,handle,NULL,0));
  }
  if (input->type==OPTIX_BUILD_INPUT_TYPE_INSTANCES) ++r->tlas;
  else ++r->blas;
  return true;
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

// Fault in new output pages from the CPU. A first touch by the GPU can
// otherwise stall a coherent launch for hundreds of milliseconds. Advice
// is optional; on older kernels ordinary demand paging remains correct.
static void populate(void *plane,size_t bytes) {
#ifdef MADV_POPULATE_WRITE
  if (!plane || bytes<(1u<<20)) return;
  size_t page=(size_t)sysconf(_SC_PAGESIZE);
  size_t offset=(-(uintptr_t)plane)&(page-1);
  if (bytes>offset) (void)madvise((char *)plane+offset,bytes-offset,MADV_POPULATE_WRITE);
#else
  (void)plane; (void)bytes;
#endif
}

#include "hw_tex.h"

static bool bind_textures(Request *r,const RtFrame *f,RtLaunch *d,CUstream stream) {
  Resident *s=&gpu.scene;
  const RtLaunch *h=&f->launch;
  if (!h->image_count) { d->images=NULL; return true; }
  bool use_hw=hw_tex_enabled();
  uint64_t key=f->maps_key ^ (use_hw ? 0x517cc1b727220a95ull : 0ull);
  if (s->maps_key==key && s->cached_images==h->image_count && s->images_buf.ptr) {
    d->images=(const RtImage *)(uintptr_t)s->images_buf.ptr;
    return true;
  }
  if (gpu.direct) {
    if (use_hw) {
      RtImage *dev=malloc(h->image_count*sizeof *dev);
      if (!dev) { snprintf(r->message,r->capacity,"cannot allocate hw texture table"); return false; }
      memcpy(dev,h->images,h->image_count*sizeof *dev);
      bool ok=hw_tex_build(r,s,h->images,h->image_count,f->maps_key,dev) &&
              upload_named(r,&s->images_buf,dev,h->image_count*sizeof *dev,stream);
      free(dev);
      if (!ok) return false;
    } else {
      if (!upload_named(r,&s->images_buf,h->images,h->image_count*sizeof(RtImage),stream)) return false;
    }
    s->maps_key=key;
    s->cached_images=h->image_count;
    d->images=(const RtImage *)(uintptr_t)s->images_buf.ptr;
    return true;
  }
  size_t total_bytes=0;
  for (unsigned i=0;i<h->image_count;i++) {
    const RtImage *im=h->images+i;
    size_t elem=im->f16 ? 8u : sizeof(BsCamVec4);
    unsigned w=im->width,hh=im->height;
    for (unsigned l=0;l<im->levels;l++) {
      total_bytes=(total_bytes+15u)&~(size_t)15u;
      total_bytes+=(size_t)w*hh*elem;
      w=(w+1)/2; hh=(hh+1)/2;
    }
  }
  if (!reserve(r,&s->texels_buf,total_bytes)) return false;
  RtImage *dev=calloc(h->image_count,sizeof *dev);
  if (!dev) { snprintf(r->message,r->capacity,"cannot allocate OptiX device image descriptors"); return false; }
  size_t offset=0;
  for (unsigned i=0;i<h->image_count;i++) {
    const RtImage *im=h->images+i;
    dev[i]=*im;
    size_t elem=im->f16 ? 8u : sizeof(BsCamVec4);
    unsigned w=im->width,hh=im->height;
    for (unsigned l=0;l<im->levels;l++) {
      offset=(offset+15u)&~(size_t)15u;
      size_t bytes=(size_t)w*hh*elem;
      CUdeviceptr dst=s->texels_buf.ptr+offset;
      if (!cuda_ok(r,cuMemcpyHtoD(dst,im->level[l],bytes),"upload mip level")) {
        free(dev);
        return false;
      }
      dev[i].level[l]=(const void *)(uintptr_t)dst;
      offset+=bytes;
      w=(w+1)/2; hh=(hh+1)/2;
    }
  }
  bool ok=upload_named(r,&s->images_buf,dev,h->image_count*sizeof(RtImage),0);
  free(dev);
  if (!ok) return false;
  CUDA(cuStreamSynchronize(0));
  s->maps_key=f->maps_key;
  s->cached_images=h->image_count;
  d->images=(const RtImage *)(uintptr_t)s->images_buf.ptr;
  return true;
}

static bool bind_dome(Request *r,const RtFrame *f,RtLaunch *d) {
  Resident *s=&gpu.scene;
  const RtLaunch *h=&f->launch;
  size_t sky=(size_t)h->sky_width*h->sky_height;
  if (!sky) return true;
  const char *dd=getenv("BLOODSHOT_OPTIX_DOME_DEV");
  bool use_dev=dd && strcmp(dd,"1")==0;
  if (gpu.direct && !use_dev) return true;
  if (s->dome_id!=f->dome_id || !s->sky_buf.ptr) {
    if (!upload_named(r,&s->sky_buf,h->sky,sky*sizeof(BsCamVec4),0) ||
        !upload_named(r,&s->cdf_buf,h->cdf,(sky+1)*sizeof(double),0) ||
        !upload_named(r,&s->row_cdf_buf,h->row_cdf,((size_t)h->sky_height+1)*sizeof(double),0) ||
        !upload_named(r,&s->row_cos_buf,h->row_cos,((size_t)h->sky_height+1)*sizeof(float),0) ||
        !upload_named(r,&s->sky_pdf_buf,h->sky_pdf,sky*sizeof(float),0))
      return false;
    CUDA(cuStreamSynchronize(0));
    s->dome_id=f->dome_id;
  }
  d->sky=(const BsCamVec4 *)(uintptr_t)s->sky_buf.ptr;
  d->cdf=(const double *)(uintptr_t)s->cdf_buf.ptr;
  d->row_cdf=(const double *)(uintptr_t)s->row_cdf_buf.ptr;
  d->row_cos=(const float *)(uintptr_t)s->row_cos_buf.ptr;
  d->sky_pdf=(const float *)(uintptr_t)s->sky_pdf_buf.ptr;
  return true;
}

static bool run_gpu_filter(Request *r,const RtFrame *f,const RtLaunch *d) {
  Resident *s=&gpu.scene;
  size_t pixels=(size_t)d->width*d->height;
  bool split=d->glossy!=NULL;
  BsCamVec4 *tmp=NULL;
  if (gpu.direct) {
    tmp=f->filter_tmp;
  } else {
    size_t bytes=(split ? 2u : 1u)*pixels*sizeof(BsCamVec4);
    if (!reserve(r,&s->filter_tmp_buf,bytes)) return false;
    tmp=(BsCamVec4 *)(uintptr_t)s->filter_tmp_buf.ptr;
  }
  const BsCamera *c=&d->camera;
  float spp=c->quality.x,opq=c->limits.z;
  float budget=(opq!=0.f && opq<spp) ? opq : spp;
  uint32_t no_hist=c->temporal.y==0.f ? 1u : 0u;
  float cov_filter=c->temporal.z;
  float tan_open=c->eye.w,tan_close=c->closeEye.w;
  float slope=tan_close>0.f ? .5f*(tan_open+tan_close) : tan_open;
  float lr=tan_close>0.f ? .5f*(c->sky.w+c->shutter.x) : c->sky.w;
  float inv_focus=tan_close>0.f ? .5f*(1.f/c->target.w+1.f/c->closeTarget.w) : 1.f/c->target.w;

  BsCamVec4 *from=d->output,*to=tmp;
  BsCamVec4 *gfrom=split ? d->glossy : NULL,*gto=split ? tmp+pixels : NULL;
  unsigned gx=(d->width+15u)/16u,gy=(d->height+15u)/16u;
  for (uint32_t pass=0;pass<f->filter_passes;pass++) {
    uint32_t last=(pass+1u==f->filter_passes) ? 1u : 0u;
    bool last_cov=no_hist && last && cov_filter>0.f;
    float pupil=(last_cov && slope>0.f && !f->filter_wide) ? lr*(float)d->height/(2.f*slope) : 0.f;
    RtFilterParams fp={
      .from=from,.gfrom=gfrom,.to=to,.gto=gto,.guide=d->guide,
      .width=d->width,.height=d->height,.pass=pass,.last=last,
      .wide=f->filter_wide,.no_hist=no_hist,.budget=budget,.coverage_filter=cov_filter,
      .phi_n=c->tuning.x,.phi_z=c->tuning.y,.slope=slope,.pupil=pupil,.inv_focus=inv_focus
    };
    void *args[]={&fp};
    CUDA(cuLaunchKernel(gpu.filter_fn,gx,gy,1,16,16,1,0,gpu.trace,args,NULL));
    BsCamVec4 *next_from=to;
    to=from;
    from=next_from;
    if (split) {
      BsCamVec4 *next_gfrom=gto;
      gto=gfrom;
      gfrom=next_gfrom;
    }
  }
  if (from!=d->output)
    CUDA(cuMemcpyAsync((CUdeviceptr)d->output,(CUdeviceptr)from,pixels*sizeof(BsCamVec4),gpu.trace));
  return true;
}

#include "wavefront.h"
#include "volume.h"
#include "grade.h"

static bool launch(Request *r,const RtFrame *f,bool *did_filter,bool *did_wf) {
  *did_filter=false;
  *did_wf=false;
  Resident *s=&gpu.scene;
  const RtLaunch *h=&f->launch;
  RtLaunch d=*h;
  d.use_ser=ser_mode();
  d.ser_freq=ser_freq();
  size_t pixels=(size_t)h->width*h->height;
#define NAMED(field,slot,src,bytes,stream) do { \
    if (!upload_named(r,&s->slot,(src),(bytes),(stream))) return false; \
    d.field=(void *)(uintptr_t)s->slot.ptr; \
  } while (0)
  if (!hierarchy(r,f,&d)) return false;
  if (r->stamp) {
    CUDA(cuStreamSynchronize(gpu.build));
    pt_elapsed(&r->stamp,"geometry");
    fprintf(stderr,"trace cache: blas=%u tlas=%u\n",r->blas,r->tlas);
  }
  CUstream upload_stream=f->shade ? 0 : gpu.trace;
  if (h->count) NAMED(draws,draws_buf,h->draws,h->count*sizeof(RtDraw),upload_stream);
  if (h->light_tree_bytes) NAMED(light_tree,light_tree_buf,h->light_tree,h->light_tree_bytes,upload_stream);
  if (!bind_textures(r,f,&d,upload_stream)) return false;
  if (f->shade) {
    NAMED(rays,rays_buf,NULL,RtBatchSize*sizeof(RtRay),0);
    NAMED(hits,hits_buf,NULL,RtBatchSize*sizeof(RtHit),0);
    if (!upload_named(r,&s->params_buf,&d,sizeof d,0)) return false;
    CUDA(cuEventSynchronize(gpu.ready));
    CUDA(cuStreamSynchronize(0));
    pt_elapsed(&r->stamp,"upload");
    Batch batch={.request=r,.device=&d,.params=s->params_buf.ptr,.mutex=PTHREAD_MUTEX_INITIALIZER};
    const char *error=f->shade(f->host,submit,&batch);
    pthread_mutex_destroy(&batch.mutex);
    pt_elapsed(&r->stamp,"host_shading_and_queries");
    if (error && !r->message[0]) snprintf(r->message,r->capacity,"%s",error);
    return !error;
  }
  if (h->motion_count) NAMED(motion,motion_buf,h->motion,h->motion_count*sizeof(RtMatrix),gpu.trace);
  // Both tables are immutable constants for the lifetime of this module.
  if (!s->sobol) {
    size_t n=1024*128*sizeof(uint16_t);
    CUDA(cuMemAlloc(&s->sobol,n));
    CUDA(cuMemcpyHtoD(s->sobol,h->sobol,n));
    CUDA(cuMemAlloc(&s->energy,BS_OPTIX_ENERGY_BYTES));
    CUDA(cuMemcpyHtoD(s->energy,h->energy,BS_OPTIX_ENERGY_BYTES));
    CUDA(cuStreamSynchronize(0));
  }
  d.sobol=(const uint16_t *)s->sobol;
  d.energy=(const void *)s->energy;
  if (h->backdrop && !gpu.direct) NAMED(backdrop,backdrop_buf,h->backdrop,pixels*sizeof(BsCamVec4),gpu.trace);
  if (!bind_dome(r,f,&d)) return false;
  bool do_filter=f->filter_passes>0 && d.guide!=NULL && gpu_filter_enabled() &&
                 (!gpu.direct || f->filter_tmp!=NULL);
  // A direct launch borrows these host planes only up to the stream
  // synchronization below. Output planes are never part of the scene key.
  if (gpu.direct) {
    // The host plate pool normally keeps these planes live. The addresses
    // are only a hint to suppress redundant kernel advice.
    uintptr_t planes[]={(uintptr_t)h->output,(uintptr_t)h->glossy,(uintptr_t)h->guide,
                        (uintptr_t)(do_filter ? f->filter_tmp : NULL)};
    if (gpu.pixels!=pixels || memcmp(planes,gpu.planes,sizeof planes)) {
      populate(h->output,pixels*sizeof(BsCamVec4));
      populate(h->glossy,pixels*sizeof(BsCamVec4));
      populate(h->guide,pixels*sizeof(RtGuide));
      if (do_filter) populate(f->filter_tmp,(h->glossy ? 2u : 1u)*pixels*sizeof(BsCamVec4));
      memcpy(gpu.planes,planes,sizeof planes);
      gpu.pixels=pixels;
    }
    populate(h->media,3*pixels*sizeof(BsCamVec4));
    populate(h->matte,pixels*sizeof(BsCamVec4));
    populate(h->groups,8*pixels*sizeof(BsCamVec4));
  } else {
    NAMED(output,out_buf,NULL,pixels*sizeof(BsCamVec4),0);
    if (h->glossy) NAMED(glossy,glossy_buf,NULL,pixels*sizeof(BsCamVec4),0);
    if (h->guide) NAMED(guide,guide_buf,NULL,pixels*sizeof(RtGuide),0);
    if (h->media) NAMED(media,media_buf,NULL,3*pixels*sizeof(BsCamVec4),0);
    if (h->matte) NAMED(matte,matte_buf,NULL,pixels*sizeof(BsCamVec4),0);
    if (h->groups) NAMED(groups,groups_buf,NULL,8*pixels*sizeof(BsCamVec4),0);
  }
#undef NAMED
  if (f->gpu_volumes && !bind_volumes(r,f,&d)) return false;
  bool use_wf=!f->gpu_volumes && wf_eligible(f);
  if (!use_wf && !upload_named(r,&s->params_buf,&d,sizeof d,gpu.trace)) return false;
  CUDA(cuStreamWaitEvent(gpu.trace,gpu.ready,0));
  pt_elapsed(&r->stamp,"upload");
  if (use_wf) {
    if (!wf_run(r,f,&d,r->pass==&gpu.rigid)) return false;
    *did_wf=true;
  } else if (f->gpu_volumes) {
    OPTIX(optixLaunch(g_vol_pipe.pipeline,gpu.trace,s->params_buf.ptr,sizeof d,&g_vol_pipe.sbt_vol,d.width,d.height,1));
  } else {
    OPTIX(optixLaunch(r->pass->pipeline,gpu.trace,s->params_buf.ptr,sizeof d,&r->pass->sbt,d.width,d.height,1));
  }
  if (do_filter) {
    if (r->stamp) {
      CUDA(cuStreamSynchronize(gpu.trace));
      pt_elapsed(&r->stamp,"launch");
    }
    if (!run_gpu_filter(r,f,&d)) return false;
    CUDA(cuStreamSynchronize(gpu.trace));
    pt_elapsed(&r->stamp,"gpu_filter");
    *did_filter=true;
  } else {
    CUDA(cuStreamSynchronize(gpu.trace));
    pt_elapsed(&r->stamp,"launch");
  }
  if (gpu.direct) return true;
  CUDA(cuMemcpyDtoH(h->output,(CUdeviceptr)d.output,pixels*sizeof(BsCamVec4)));
  if (h->glossy && !do_filter) CUDA(cuMemcpyDtoH(h->glossy,(CUdeviceptr)d.glossy,pixels*sizeof(BsCamVec4)));
  if (h->guide) CUDA(cuMemcpyDtoH(h->guide,(CUdeviceptr)d.guide,pixels*sizeof(RtGuide)));
  if (h->media) CUDA(cuMemcpyDtoH(h->media,(CUdeviceptr)d.media,3*pixels*sizeof(BsCamVec4)));
  if (h->matte) CUDA(cuMemcpyDtoH(h->matte,(CUdeviceptr)d.matte,pixels*sizeof(BsCamVec4)));
  if (h->groups) CUDA(cuMemcpyDtoH(h->groups,(CUdeviceptr)d.groups,8*pixels*sizeof(BsCamVec4)));
  pt_elapsed(&r->stamp,"download");
  return true;
}

int pt_optix_render(uint64_t abi,const RtFrame *f,char *message,size_t capacity) {
  if (abi!=BS_OPTIX_ABI) {
    snprintf(message,capacity,"OptiX module ABI mismatch, rebuild with scripts/build-optix.sh");
    return 0;
  }
  message[0]=0;
  Request request={.message=message,.capacity=capacity,.stamp=pt_timer()};
  Request *r=&request;
  bool ok=false,did_filter=false,did_wf=false;
  pthread_mutex_lock(&lock);
  if (push_context(r)) {
    CUcontext previous;
    r->pass=rigid_scene(f) ? &gpu.rigid : &gpu.general;
    bool need_mega=!f->gpu_volumes && !wf_eligible(f);
    bool init_ok=f->gpu_volumes ? volume_pipeline(r) : (need_mega ? (r->pass->pipeline || pipeline(r)) : (gpu.context || initialize(r)));
    if (!init_ok) {
      release_scene(&gpu.scene);
      wf_teardown();
      discard_volume_pipeline();
      discard_grade();
      if (gpu.filter_mod) cuModuleUnload(gpu.filter_mod);
      if (gpu.ready) cuEventDestroy(gpu.ready);
      if (gpu.trace) cuStreamDestroy(gpu.trace);
      if (gpu.build) cuStreamDestroy(gpu.build);
      discard_pipeline(&gpu.rigid);
      discard_pipeline(&gpu.general);
      if (gpu.context) gpu.api.optixDeviceContextDestroy(gpu.context);
      if (gpu.library) dlclose(gpu.library);
      cuCtxPopCurrent(&previous);
      cuDevicePrimaryCtxRelease(gpu.device);
      gpu=(Driver){0};
    } else {
      pt_elapsed(&r->stamp,"pipeline");
      ok=launch(r,f,&did_filter,&did_wf);
      if (!ok) {
        // Never let a partial upload or build become the next cache hit.
        cuStreamSynchronize(gpu.build);
        cuStreamSynchronize(gpu.trace);
        release_scene(&gpu.scene);
      }
      CUresult pop=cuCtxPopCurrent(&previous);
      if (ok) ok=cuda_ok(r,pop,"restore CUDA context");
      if (ok && f->shade) snprintf(message,capacity,"%s, OptiX %d, batched %llu rays, host shading",
          gpu.name,OPTIX_VERSION,(unsigned long long)r->rays);
      else if (ok) snprintf(message,capacity,"%s, OptiX %d, device shading%s%s%s",gpu.name,OPTIX_VERSION,
                            r->pass==&gpu.rigid ? " (rigid)" : "",
                            f->gpu_volumes ? "+volumes" : (did_wf ? "+wavefront" : (ser_mode() ? "+SER" : "")),
                            did_filter ? "+gpu-filter" : "");
    }
  }
  pthread_mutex_unlock(&lock);
  return ok ? (did_filter ? 2 : 1) : 0;
}

int pt_optix_filter(uint64_t abi,const RtFilterJob *job,char *message,size_t capacity) {
  if (abi!=BS_OPTIX_ABI || !job || !job->passes || !job->output || !job->guide) return 0;
  if (message && capacity) message[0]=0;
  Request request={.message=message,.capacity=capacity,.stamp=pt_timer()};
  Request *r=&request;
  bool ok=false;
  pthread_mutex_lock(&lock);
  if (gpu.cuda && gpu.filter_fn && gpu_filter_enabled() && push_context(r)) {
    CUcontext previous;
    Resident *s=&gpu.scene;
    size_t pixels=(size_t)job->width*job->height;
    RtFrame f={.filter_tmp=job->filter_tmp,.filter_passes=job->passes,.filter_wide=job->wide};
    RtLaunch d={.camera=job->camera,.output=job->output,.glossy=job->glossy,.guide=(RtGuide *)job->guide,
                .width=job->width,.height=job->height};
    ok=true;
    if (gpu.direct) {
      populate(job->filter_tmp,(job->glossy ? 2u : 1u)*pixels*sizeof(BsCamVec4));
    } else {
      ok=upload_named(r,&s->out_buf,job->output,pixels*sizeof(BsCamVec4),gpu.trace) &&
         (!job->glossy || upload_named(r,&s->glossy_buf,job->glossy,pixels*sizeof(BsCamVec4),gpu.trace)) &&
         upload_named(r,&s->guide_buf,job->guide,pixels*sizeof(RtGuide),gpu.trace);
      if (ok) {
        d.output=(BsCamVec4 *)(uintptr_t)s->out_buf.ptr;
        d.glossy=job->glossy ? (BsCamVec4 *)(uintptr_t)s->glossy_buf.ptr : NULL;
        d.guide=(RtGuide *)(uintptr_t)s->guide_buf.ptr;
      }
    }
    if (ok) ok=run_gpu_filter(r,&f,&d);
    if (ok) ok=cuda_ok(r,cuStreamSynchronize(gpu.trace),"cuStreamSynchronize(gpu.trace)");
    if (ok && !gpu.direct)
      ok=cuda_ok(r,cuMemcpyDtoH(job->output,(CUdeviceptr)d.output,pixels*sizeof(BsCamVec4)),"download filtered");
    pt_elapsed(&r->stamp,"gpu_filter");
    CUresult pop=cuCtxPopCurrent(&previous);
    if (ok) ok=cuda_ok(r,pop,"restore CUDA context");
  }
  pthread_mutex_unlock(&lock);
  return ok ? 1 : 0;
}
