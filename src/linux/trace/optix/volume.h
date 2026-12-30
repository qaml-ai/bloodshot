// Host-side GPU volumetric upload, version-keyed caching, dedicated volume
// OptiX pipeline (__raygen__volume / __raygen__shafts / __raygen__shafts_comp),
// and post-OIDN hardware air-shafts dispatch. Included inside driver.h.
#pragma once

typedef struct {
  OptixModule module;
  OptixProgramGroup groups[5]; // rg_vol, rg_shafts, rg_comp, miss, hg_tri
  OptixPipeline pipeline;
  OptixShaderBindingTable sbt_vol, sbt_shafts, sbt_comp;
  CUdeviceptr sbt_base;
} VolumePipeline;

static VolumePipeline g_vol_pipe;

static void discard_volume_pipeline(void) {
  if (g_vol_pipe.sbt_base) cuMemFree(g_vol_pipe.sbt_base);
  if (g_vol_pipe.pipeline) gpu.api.optixPipelineDestroy(g_vol_pipe.pipeline);
  for (unsigned i = 0u; i < 5u; ++i)
    if (g_vol_pipe.groups[i]) gpu.api.optixProgramGroupDestroy(g_vol_pipe.groups[i]);
  if (g_vol_pipe.module) gpu.api.optixModuleDestroy(g_vol_pipe.module);
  g_vol_pipe = (VolumePipeline){0};
}

static unsigned vol_reg_budget(void) {
  const char *s = getenv("BLOODSHOT_OPTIX_VOL_REGS");
  if (s && *s) {
    long v = strtol(s, NULL, 10);
    if (v >= 0 && v <= 255) return (unsigned)v;
  }
  return reg_budget(false);
}

static bool vol_tex_enabled(void) {
  const char *s = getenv("BLOODSHOT_OPTIX_VOL_TEX");
  return !(s && strcmp(s, "0") == 0);
}

static void vol_tex_release(Resident *s) {
  for (uint32_t i = 0u; i < s->vol_tex_count; ++i) {
    if (s->vol_tex && s->vol_tex[i]) cuTexObjectDestroy(s->vol_tex[i]);
    if (s->vol_arrays && s->vol_arrays[i]) cuArrayDestroy(s->vol_arrays[i]);
  }
  free(s->vol_tex); s->vol_tex = NULL;
  free(s->vol_arrays); s->vol_arrays = NULL;
  s->vol_tex_count = 0u;
}

static void fire_tex_release(Resident *s) {
  for (int i = 0; i < 3; ++i) {
    if (s->fire_tex[i]) cuTexObjectDestroy(s->fire_tex[i]);
    if (s->fire_arr[i]) cuArrayDestroy(s->fire_arr[i]);
    s->fire_tex[i] = 0;
    s->fire_arr[i] = NULL;
    s->fire_tex_dim[i] = 0u;
  }
}

static bool vol_make_tex3d(Request *r, uint32_t w, uint32_t h, uint32_t d,
                           CUarray_format fmt, CUarray *out_arr, CUtexObject *out_tex) {
  CUDA_ARRAY3D_DESCRIPTOR ad = {0};
  ad.Width = w;
  ad.Height = h;
  ad.Depth = d;
  ad.Format = fmt;
  ad.NumChannels = 4;
  CUarray arr = NULL;
  if (!cuda_ok(r, cuArray3DCreate(&arr, &ad), "cuArray3DCreate")) return false;
  CUDA_RESOURCE_DESC rd = {0};
  rd.resType = CU_RESOURCE_TYPE_ARRAY;
  rd.res.array.hArray = arr;
  CUDA_TEXTURE_DESC td = {0};
  td.addressMode[0] = CU_TR_ADDRESS_MODE_CLAMP;
  td.addressMode[1] = CU_TR_ADDRESS_MODE_CLAMP;
  td.addressMode[2] = CU_TR_ADDRESS_MODE_CLAMP;
  td.filterMode = CU_TR_FILTER_MODE_LINEAR;
  td.flags = CU_TRSF_NORMALIZED_COORDINATES;
  CUtexObject tex = 0;
  if (!cuda_ok(r, cuTexObjectCreate(&tex, &rd, &td, NULL), "cuTexObjectCreate(3D)")) {
    cuArrayDestroy(arr);
    return false;
  }
  *out_arr = arr;
  *out_tex = tex;
  return true;
}

static bool vol_upload_array3d(Request *r, CUarray arr, const void *src,
                               size_t row_bytes, size_t height, size_t depth, CUstream stream) {
  CUDA_MEMCPY3D cp = {0};
  cp.srcMemoryType = CU_MEMORYTYPE_HOST;
  cp.srcHost = src;
  cp.srcPitch = row_bytes;
  cp.srcHeight = height;
  cp.dstMemoryType = CU_MEMORYTYPE_ARRAY;
  cp.dstArray = arr;
  cp.WidthInBytes = row_bytes;
  cp.Height = height;
  cp.Depth = depth;
  return cuda_ok(r, cuMemcpy3DAsync(&cp, stream), "cuMemcpy3DAsync");
}

static bool volume_pipeline(Request *r) {
  if (g_vol_pipe.pipeline) return true;
  if (!gpu.context && !initialize(r)) return false;
  OptixPipelineCompileOptions compile = {
    .usesMotionBlur = 1,
    .traversableGraphFlags = OPTIX_TRAVERSABLE_GRAPH_FLAG_ALLOW_ANY,
    .numPayloadValues = 5, .numAttributeValues = 2,
    .pipelineLaunchParamsVariableName = "frame",
    .usesPrimitiveTypeFlags = OPTIX_PRIMITIVE_TYPE_FLAGS_TRIANGLE
  };
  OptixModuleCompileOptions options = {
    .maxRegisterCount = vol_reg_budget(),
    .optLevel = OPTIX_COMPILE_OPTIMIZATION_DEFAULT,
    .debugLevel = OPTIX_COMPILE_DEBUG_LEVEL_NONE
  };
  size_t length = sizeof r->log;
  OPTIX(optixModuleCreate(gpu.context, &options, &compile, (const char *)program,
                          sizeof program, r->log, &length, &g_vol_pipe.module));
  OptixProgramGroupDesc stages[5] = {
    {.kind = OPTIX_PROGRAM_GROUP_KIND_RAYGEN, .raygen = {g_vol_pipe.module, "__raygen__volume"}},
    {.kind = OPTIX_PROGRAM_GROUP_KIND_RAYGEN, .raygen = {g_vol_pipe.module, "__raygen__shafts"}},
    {.kind = OPTIX_PROGRAM_GROUP_KIND_RAYGEN, .raygen = {g_vol_pipe.module, "__raygen__shafts_comp"}},
    {.kind = OPTIX_PROGRAM_GROUP_KIND_MISS, .miss = {g_vol_pipe.module, "__miss__sky"}},
    {.kind = OPTIX_PROGRAM_GROUP_KIND_HITGROUP,
     .hitgroup = {.moduleCH = g_vol_pipe.module, .entryFunctionNameCH = "__closesthit__triangle",
                  .moduleAH = g_vol_pipe.module, .entryFunctionNameAH = "__anyhit__coverage"}}
  };
  OptixProgramGroupOptions gopts = {0};
  alignas(OPTIX_SBT_RECORD_ALIGNMENT) unsigned char records[5][OPTIX_SBT_RECORD_HEADER_SIZE];
  for (unsigned i = 0u; i < 5u; ++i) {
    length = sizeof r->log;
    r->log[0] = 0;
    OPTIX(optixProgramGroupCreate(gpu.context, &stages[i], 1, &gopts, r->log, &length, g_vol_pipe.groups + i));
    OPTIX(optixSbtRecordPackHeader(g_vol_pipe.groups[i], records[i]));
  }
  OptixPipelineLinkOptions link = {.maxTraceDepth = 1};
  length = sizeof r->log;
  r->log[0] = 0;
  OPTIX(optixPipelineCreate(gpu.context, &compile, &link, g_vol_pipe.groups, 5, r->log, &length, &g_vol_pipe.pipeline));
  OptixStackSizes sizes[5] = {0};
  for (unsigned i = 0u; i < 5u; ++i)
    OPTIX(optixProgramGroupGetStackSize(g_vol_pipe.groups[i], &sizes[i], g_vol_pipe.pipeline));
  unsigned rg = sizes[0].cssRG;
  if (sizes[1].cssRG > rg) rg = sizes[1].cssRG;
  if (sizes[2].cssRG > rg) rg = sizes[2].cssRG;
  unsigned extra = sizes[3].cssMS;
  if (sizes[4].cssCH > extra) extra = sizes[4].cssCH;
  if (sizes[4].cssAH > extra) extra = sizes[4].cssAH;
  OPTIX(optixPipelineSetStackSize(g_vol_pipe.pipeline, 0, 0, rg + extra, 3));
  unsigned stride = sizeof records[0];
  CUDA(cuMemAlloc(&g_vol_pipe.sbt_base, 5ull * stride));
  CUDA(cuMemcpyHtoD(g_vol_pipe.sbt_base, records, 5ull * stride));
  OptixShaderBindingTable tmpl = {
    .missRecordBase = g_vol_pipe.sbt_base + 3ull * stride,
    .missRecordStrideInBytes = stride, .missRecordCount = 1,
    .hitgroupRecordBase = g_vol_pipe.sbt_base + 4ull * stride,
    .hitgroupRecordStrideInBytes = stride, .hitgroupRecordCount = 1
  };
  g_vol_pipe.sbt_vol = tmpl; g_vol_pipe.sbt_vol.raygenRecord = g_vol_pipe.sbt_base;
  g_vol_pipe.sbt_shafts = tmpl; g_vol_pipe.sbt_shafts.raygenRecord = g_vol_pipe.sbt_base + stride;
  g_vol_pipe.sbt_comp = tmpl; g_vol_pipe.sbt_comp.raygenRecord = g_vol_pipe.sbt_base + 2ull * stride;
  return true;
}

static bool bind_volumes(Request *r, const RtFrame *f, RtLaunch *d) {
  Resident *s = &gpu.scene;
  const RtLaunch *h = &f->launch;
  bool use_tex = vol_tex_enabled();
  uint64_t tmask = use_tex ? 0x9e3779b97f4a7c15ull : 0ull;
  d->vol_grids = NULL; d->vol_grid_count = 0u;
  d->null_vols = NULL; d->null_vol_count = 0u;
  d->vol_fire = (RtVolFire){0};
  if (h->vol_grid_count) {
    uint64_t vkey = f->vol_key ^ tmask;
    if (s->vol_key != vkey || s->vol_grid_count != h->vol_grid_count || !s->vol_grids_buf.ptr) {
      vol_tex_release(s);
      size_t data_bytes = 0, bnd_bytes = 0;
      for (uint32_t i = 0u; i < h->vol_grid_count; ++i) {
        const RtVolGrid *g = h->vol_grids + i;
        if (!use_tex) {
          size_t vx = (size_t)g->nx * g->ny * g->nz;
          data_bytes += (vx * (g->f16 ? 8ull : 4ull) + 15ull) & ~15ull;
        }
        bnd_bytes += ((size_t)g->bx * g->by * g->bz * sizeof(BsCamVec4) + 15ull) & ~15ull;
      }
      if ((!use_tex && !reserve(r, &s->vol_data_buf, data_bytes ? data_bytes : 16ull)) ||
          !reserve(r, &s->vol_bounds_buf, bnd_bytes ? bnd_bytes : 16ull) ||
          !reserve(r, &s->vol_grids_buf, (size_t)h->vol_grid_count * sizeof(RtVolGrid)))
        return false;
      if (use_tex) {
        drop_alloc(&s->vol_data_buf);
        s->vol_arrays = calloc(h->vol_grid_count, sizeof(CUarray));
        s->vol_tex = calloc(h->vol_grid_count, sizeof(CUtexObject));
        if (!s->vol_arrays || !s->vol_tex) {
          vol_tex_release(s);
          snprintf(r->message, r->capacity, "cannot allocate OptiX 3D volume texture table");
          return false;
        }
        s->vol_tex_count = h->vol_grid_count;
      }
      RtVolGrid *dev_grids = malloc((size_t)h->vol_grid_count * sizeof(RtVolGrid));
      if (!dev_grids) { snprintf(r->message, r->capacity, "cannot stage OptiX volume descriptors"); return false; }
      size_t doff = 0, boff = 0;
      for (uint32_t i = 0u; i < h->vol_grid_count; ++i) {
        RtVolGrid g = h->vol_grids[i];
        size_t elem = g.f16 ? 8ull : 4ull;
        size_t bsz = (size_t)g.bx * g.by * g.bz * sizeof(BsCamVec4);
        CUresult rc_bnd = cuMemcpyHtoDAsync(s->vol_bounds_buf.ptr + boff, g.bounds, bsz, gpu.trace);
        if (rc_bnd != CUDA_SUCCESS) { free(dev_grids); return cuda_ok(r, rc_bnd, "upload Vol3D bounds"); }
        g.bounds = (const BsCamVec4 *)(uintptr_t)(s->vol_bounds_buf.ptr + boff);
        g.tex_obj = 0ull;
        if (use_tex && g.nx && g.ny && g.nz) {
          CUarray_format fmt = g.f16 ? CU_AD_FORMAT_HALF : CU_AD_FORMAT_UNSIGNED_INT8;
          if (!vol_make_tex3d(r, g.nx, g.ny, g.nz, fmt, &s->vol_arrays[i], &s->vol_tex[i]) ||
              !vol_upload_array3d(r, s->vol_arrays[i], g.data, (size_t)g.nx * elem, g.ny, g.nz, gpu.trace)) {
            free(dev_grids);
            vol_tex_release(s);
            return false;
          }
          g.tex_obj = (uint64_t)s->vol_tex[i];
          g.data = NULL;
        } else if (!use_tex) {
          size_t dsz = (size_t)g.nx * g.ny * g.nz * elem;
          CUresult rc1 = cuMemcpyHtoDAsync(s->vol_data_buf.ptr + doff, g.data, dsz, gpu.trace);
          if (rc1 != CUDA_SUCCESS) { free(dev_grids); return cuda_ok(r, rc1, "upload Vol3D"); }
          g.data = (const uint32_t *)(uintptr_t)(s->vol_data_buf.ptr + doff);
          doff += (dsz + 15ull) & ~15ull;
        }
        dev_grids[i] = g;
        boff += (bsz + 15ull) & ~15ull;
      }
      CUresult rc3 = cuMemcpyHtoDAsync(s->vol_grids_buf.ptr, dev_grids, (size_t)h->vol_grid_count * sizeof(RtVolGrid), gpu.trace);
      free(dev_grids);
      if (!cuda_ok(r, rc3, "upload Vol3D descriptors")) return false;
      s->vol_key = vkey;
      s->vol_grid_count = h->vol_grid_count;
    }
    d->vol_grids = (const RtVolGrid *)(uintptr_t)s->vol_grids_buf.ptr;
    d->vol_grid_count = h->vol_grid_count;
  }
  if (h->null_vol_count) {
    if (!upload_named(r, &s->null_vols_buf, h->null_vols, (size_t)h->null_vol_count * sizeof(RtNullVol), gpu.trace))
      return false;
    d->null_vols = (const RtNullVol *)(uintptr_t)s->null_vols_buf.ptr;
    d->null_vol_count = h->null_vol_count;
  }
  if (h->vol_fog.has_fire && h->vol_fire.nx && h->vol_fire.ny && h->vol_fire.nz) {
    const RtVolFire *hf = &h->vol_fire;
    size_t n_coarse = (size_t)hf->nx * hf->ny * hf->nz;
    size_t n_fine = 8ull * n_coarse;
    uint64_t fkey = f->fire_key ^ tmask;
    if (s->fire_key != fkey || (!use_tex && !s->fire_heat0_buf.ptr) || (use_tex && !s->fire_tex[0])) {
      if (use_tex) {
        drop_alloc(&s->fire_heat0_buf);
        drop_alloc(&s->fire_heat1_buf);
        drop_alloc(&s->fire_scatter_buf);
        if (s->fire_tex_dim[0] != hf->nx || s->fire_tex_dim[1] != hf->ny || s->fire_tex_dim[2] != hf->nz || !s->fire_tex[0]) {
          fire_tex_release(s);
          if (!vol_make_tex3d(r, 2u * hf->nx, 2u * hf->ny, 2u * hf->nz, CU_AD_FORMAT_FLOAT, &s->fire_arr[0], &s->fire_tex[0]) ||
              !vol_make_tex3d(r, 2u * hf->nx, 2u * hf->ny, 2u * hf->nz, CU_AD_FORMAT_FLOAT, &s->fire_arr[1], &s->fire_tex[1]) ||
              !vol_make_tex3d(r, hf->nx, hf->ny, hf->nz, CU_AD_FORMAT_FLOAT, &s->fire_arr[2], &s->fire_tex[2])) {
            fire_tex_release(s);
            return false;
          }
          s->fire_tex_dim[0] = hf->nx; s->fire_tex_dim[1] = hf->ny; s->fire_tex_dim[2] = hf->nz;
        }
        if (!vol_upload_array3d(r, s->fire_arr[0], hf->heat0, (size_t)(2u * hf->nx) * sizeof(BsCamVec4), 2u * hf->ny, 2u * hf->nz, gpu.trace) ||
            !vol_upload_array3d(r, s->fire_arr[1], hf->heat1, (size_t)(2u * hf->nx) * sizeof(BsCamVec4), 2u * hf->ny, 2u * hf->nz, gpu.trace) ||
            !vol_upload_array3d(r, s->fire_arr[2], hf->scatter, (size_t)hf->nx * sizeof(BsCamVec4), hf->ny, hf->nz, gpu.trace))
          return false;
      } else {
        fire_tex_release(s);
        if (!upload_named(r, &s->fire_heat0_buf, hf->heat0, n_fine * sizeof(BsCamVec4), gpu.trace) ||
            !upload_named(r, &s->fire_heat1_buf, hf->heat1, n_fine * sizeof(BsCamVec4), gpu.trace) ||
            !upload_named(r, &s->fire_scatter_buf, hf->scatter, n_coarse * sizeof(BsCamVec4), gpu.trace))
          return false;
      }
      if (hf->lamps && !upload_named(r, &s->fire_coal_buf, hf->coal, 2ull * hf->lamps * sizeof(BsCamVec4), gpu.trace))
        return false;
      s->fire_key = fkey;
    }
    d->vol_fire = *hf;
    d->vol_fire.heat0 = use_tex ? NULL : (const BsCamVec4 *)(uintptr_t)s->fire_heat0_buf.ptr;
    d->vol_fire.heat1 = use_tex ? NULL : (const BsCamVec4 *)(uintptr_t)s->fire_heat1_buf.ptr;
    d->vol_fire.scatter = use_tex ? NULL : (const BsCamVec4 *)(uintptr_t)s->fire_scatter_buf.ptr;
    d->vol_fire.heat0_tex = use_tex ? (uint64_t)s->fire_tex[0] : 0ull;
    d->vol_fire.heat1_tex = use_tex ? (uint64_t)s->fire_tex[1] : 0ull;
    d->vol_fire.scatter_tex = use_tex ? (uint64_t)s->fire_tex[2] : 0ull;
    d->vol_fire.coal = hf->lamps ? (const BsCamVec4 *)(uintptr_t)s->fire_coal_buf.ptr : NULL;
  }
  s->last_vol_launch = *d;
  return true;
}

int pt_optix_shafts(uint64_t abi, const RtShaftsJob *job, char *message, size_t capacity) {
  if (abi != BS_OPTIX_ABI || !job || !job->output || !job->width || !job->height) return 0;
  if (message && capacity) message[0] = 0;
  Request request = {.message = message, .capacity = capacity, .stamp = pt_timer()};
  Request *r = &request;
  bool ok = false;
  pthread_mutex_lock(&lock);
  if (gpu.cuda && g_vol_pipe.pipeline && push_context(r)) {
    CUcontext previous;
    Resident *s = &gpu.scene;
    RtLaunch d = s->last_vol_launch;
    d.camera = job->camera;
    d.vol_fog = job->vol_fog;
    d.width = job->width;
    d.height = job->height;
    d.shafts_w = (job->width + 1u) / 2u;
    d.shafts_h = (job->height + 1u) / 2u;
    size_t pixels = (size_t)job->width * job->height;
    size_t spixels = (size_t)d.shafts_w * d.shafts_h;
    ok = reserve(r, &s->shafts_buf, spixels * sizeof(BsCamVec4));
    if (ok) {
      d.shafts_buf = (BsCamVec4 *)(uintptr_t)s->shafts_buf.ptr;
      if (gpu.direct) {
        d.output = job->output;
        d.media = job->media;
      } else {
        ok = upload_named(r, &s->out_buf, job->output, pixels * sizeof(BsCamVec4), gpu.trace) &&
             (!job->media || upload_named(r, &s->media_buf, job->media, 3ull * pixels * sizeof(BsCamVec4), gpu.trace));
        if (ok) {
          d.output = (BsCamVec4 *)(uintptr_t)s->out_buf.ptr;
          d.media = job->media ? (BsCamVec4 *)(uintptr_t)s->media_buf.ptr : NULL;
        }
      }
    }
    if (ok) ok = upload_named(r, &s->params_buf, &d, sizeof d, gpu.trace);
    if (ok) ok = optix_ok(r, gpu.api.optixLaunch(g_vol_pipe.pipeline, gpu.trace, s->params_buf.ptr,
                                                  sizeof d, &g_vol_pipe.sbt_shafts, d.shafts_w, d.shafts_h, 1),
                          "optixLaunch(shafts)");
    if (ok) ok = optix_ok(r, gpu.api.optixLaunch(g_vol_pipe.pipeline, gpu.trace, s->params_buf.ptr,
                                                  sizeof d, &g_vol_pipe.sbt_comp, d.width, d.height, 1),
                          "optixLaunch(shafts_comp)");
    if (ok) ok = cuda_ok(r, cuStreamSynchronize(gpu.trace), "cuStreamSynchronize(shafts)");
    if (ok && !gpu.direct) {
      ok = cuda_ok(r, cuMemcpyDtoH(job->output, (CUdeviceptr)d.output, pixels * sizeof(BsCamVec4)), "download shafts");
      if (ok && job->media)
        ok = cuda_ok(r, cuMemcpyDtoH(job->media, (CUdeviceptr)d.media, 3ull * pixels * sizeof(BsCamVec4)), "download shafts media");
    }
    pt_elapsed(&r->stamp, "gpu_shafts");
    CUresult pop = cuCtxPopCurrent(&previous);
    if (ok) ok = cuda_ok(r, pop, "restore CUDA context");
  }
  pthread_mutex_unlock(&lock);
  return ok ? 1 : 0;
}
