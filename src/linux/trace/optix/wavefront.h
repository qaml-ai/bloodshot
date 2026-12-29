// Host orchestration for the staged OptiX wavefront path tracer (V2).
// Included inside driver.h; uses 2D screen tiles, sample-major coalescing,
// inline depth-0 raygen, coalesced ping-pong bounce state, and single-pass tile resolve.
#pragma once
#include "wf_packet.h"

static const unsigned char wf_trace_program[] = {
#embed <wf_trace.optixir>
};
static const char wf_kernels_program[] = {
#embed <wf_kernels.ptx>
,0};

typedef struct {
  OptixModule module;
  OptixProgramGroup d0_rg, dn_rg, shadow_rg, miss_pg, hit_pg;
  OptixPipeline pipeline;
  OptixShaderBindingTable d0_sbt, dn_sbt, shadow_sbt;
} WfPipeline;

typedef struct {
  WfPipeline rigid, general;
  CUmodule mod;
  CUdeviceptr frame_sym;
  CUfunction init_tile, next_depth, shade_d0_rigid, shade_d0_general;
  CUfunction shade_dn_rigid, shade_dn_general, resolve_single, accum, resolve;
} WfRuntime;

static WfRuntime g_wf;

static bool wf_enabled(void) {
  const char *s = getenv("BLOODSHOT_OPTIX_WAVEFRONT");
  return s && strcmp(s, "1") == 0;
}

static uint32_t wf_tile_dim(uint32_t spp, bool has_glossy, bool rigid) {
  const char *s = getenv("BLOODSHOT_OPTIX_WF_TILE");
  if (s && *s) {
    long v = strtol(s, NULL, 10);
    if (v >= 16 && v <= 256) return (uint32_t)v;
  }
  // Size 2D tiles for GB10's 24 MiB L2 working-set sweet spot.
  if (rigid && !has_glossy && spp >= 48u) return 48u;
  uint32_t cap = has_glossy ? 64u : 80u;
  uint32_t target = has_glossy ? (rigid ? 86016u : 262144u) : (rigid ? 153600u : 196608u);
  uint32_t pix = spp ? target / spp : 4096u;
  uint32_t d = 40u;
  while ((d + 8u) * (d + 8u) <= pix && d < cap) d += 8u;
  return d;
}

static bool wf_eligible(const RtFrame *f) {
  if (!wf_enabled() || f->shade) return false;
  const RtLaunch *h = &f->launch;
  if (h->sphere_count) return false;
  for (unsigned i = 0; i < h->count; ++i) {
    if (h->draws[i].material.medium.w > 1.f) return false;
  }
  return true;
}

static void wf_discard_pipeline(WfPipeline *p) {
  if (p->d0_sbt.raygenRecord) cuMemFree(p->d0_sbt.raygenRecord);
  if (p->dn_sbt.raygenRecord) cuMemFree(p->dn_sbt.raygenRecord);
  if (p->shadow_sbt.raygenRecord) cuMemFree(p->shadow_sbt.raygenRecord);
  if (p->d0_sbt.missRecordBase) cuMemFree(p->d0_sbt.missRecordBase);
  if (p->d0_sbt.hitgroupRecordBase) cuMemFree(p->d0_sbt.hitgroupRecordBase);
  if (p->pipeline) gpu.api.optixPipelineDestroy(p->pipeline);
  OptixProgramGroup gs[5] = {p->d0_rg, p->dn_rg, p->shadow_rg, p->miss_pg, p->hit_pg};
  for (int i = 0; i < 5; ++i) if (gs[i]) gpu.api.optixProgramGroupDestroy(gs[i]);
  if (p->module) gpu.api.optixModuleDestroy(p->module);
  *p = (WfPipeline){0};
}

static void wf_teardown(void) {
  wf_discard_pipeline(&g_wf.rigid);
  wf_discard_pipeline(&g_wf.general);
  if (g_wf.mod) cuModuleUnload(g_wf.mod);
  g_wf = (WfRuntime){0};
}

static bool wf_load_kernels(Request *r) {
  if (g_wf.mod) return true;
  CUDA(cuModuleLoadData(&g_wf.mod, wf_kernels_program));
  size_t sym_bytes = 0;
  CUDA(cuModuleGetGlobal(&g_wf.frame_sym, &sym_bytes, g_wf.mod, "frame"));
  if (sym_bytes != sizeof(RtLaunch)) {
    snprintf(r->message, r->capacity, "wavefront RtLaunch size mismatch (%zu vs %zu)",
             sym_bytes, sizeof(RtLaunch));
    return false;
  }
  CUDA(cuModuleGetFunction(&g_wf.init_tile, g_wf.mod, "wf_init_tile"));
  CUDA(cuModuleGetFunction(&g_wf.next_depth, g_wf.mod, "wf_next_depth"));
  CUDA(cuModuleGetFunction(&g_wf.shade_d0_rigid, g_wf.mod, "wf_shade_d0_rigid"));
  CUDA(cuModuleGetFunction(&g_wf.shade_d0_general, g_wf.mod, "wf_shade_d0_general"));
  CUDA(cuModuleGetFunction(&g_wf.shade_dn_rigid, g_wf.mod, "wf_shade_dn_rigid"));
  CUDA(cuModuleGetFunction(&g_wf.shade_dn_general, g_wf.mod, "wf_shade_dn_general"));
  CUDA(cuModuleGetFunction(&g_wf.resolve_single, g_wf.mod, "wf_resolve_single"));
  CUDA(cuModuleGetFunction(&g_wf.accum, g_wf.mod, "wf_accum"));
  CUDA(cuModuleGetFunction(&g_wf.resolve, g_wf.mod, "wf_resolve"));
  return true;
}

static bool wf_build_pipeline(Request *r, bool rigid) {
  WfPipeline *p = rigid ? &g_wf.rigid : &g_wf.general;
  if (p->pipeline) return true;
  OptixPipelineCompileOptions compile = {
    .usesMotionBlur = !rigid,
    .traversableGraphFlags = rigid ? OPTIX_TRAVERSABLE_GRAPH_FLAG_ALLOW_SINGLE_LEVEL_INSTANCING
                                   : OPTIX_TRAVERSABLE_GRAPH_FLAG_ALLOW_ANY,
    .numPayloadValues = 5,
    .numAttributeValues = 2,
    .pipelineLaunchParamsVariableName = "wf",
    .usesPrimitiveTypeFlags = OPTIX_PRIMITIVE_TYPE_FLAGS_TRIANGLE,
  };
  OptixModuleCompileOptions mopt = {
    .maxRegisterCount = rigid ? 64u : 96u,
    .optLevel = OPTIX_COMPILE_OPTIMIZATION_DEFAULT,
    .debugLevel = OPTIX_COMPILE_DEBUG_LEVEL_NONE,
  };
  size_t len = sizeof r->log;
  OPTIX(optixModuleCreate(gpu.context, &mopt, &compile, (const char *)wf_trace_program,
                          sizeof wf_trace_program, r->log, &len, &p->module));
  OptixProgramGroupDesc descs[5] = {
    {.kind = OPTIX_PROGRAM_GROUP_KIND_RAYGEN,
     .raygen = {p->module, rigid ? "__raygen__wf_d0_rigid" : "__raygen__wf_d0_general"}},
    {.kind = OPTIX_PROGRAM_GROUP_KIND_RAYGEN,
     .raygen = {p->module, rigid ? "__raygen__wf_dn_rigid" : "__raygen__wf_dn_general"}},
    {.kind = OPTIX_PROGRAM_GROUP_KIND_RAYGEN,
     .raygen = {p->module, rigid ? "__raygen__wf_shadow_rigid" : "__raygen__wf_shadow_general"}},
    {.kind = OPTIX_PROGRAM_GROUP_KIND_MISS,
     .miss = {p->module, rigid ? "__miss__wf_nop" : "__miss__wf_sky"}},
    {.kind = OPTIX_PROGRAM_GROUP_KIND_HITGROUP,
     .hitgroup = {.moduleCH = p->module, .entryFunctionNameCH = rigid ? "__closesthit__wf_nop" : "__closesthit__wf_tri",
                  .moduleAH = rigid ? NULL : p->module, .entryFunctionNameAH = rigid ? NULL : "__anyhit__wf_cov"}},
  };
  OptixProgramGroup pgs[5] = {0};
  OptixProgramGroupOptions gopt = {0};
  len = sizeof r->log;
  OPTIX(optixProgramGroupCreate(gpu.context, descs, 5, &gopt, r->log, &len, pgs));
  p->d0_rg = pgs[0]; p->dn_rg = pgs[1]; p->shadow_rg = pgs[2]; p->miss_pg = pgs[3]; p->hit_pg = pgs[4];
  OptixPipelineLinkOptions link = {.maxTraceDepth = 1};
  len = sizeof r->log;
  OPTIX(optixPipelineCreate(gpu.context, &compile, &link, pgs, 5, r->log, &len, &p->pipeline));
  unsigned char rec[OPTIX_SBT_RECORD_HEADER_SIZE];
  CUdeviceptr bufs[5] = {0};
  for (int i = 0; i < 5; ++i) {
    OPTIX(optixSbtRecordPackHeader(pgs[i], rec));
    CUDA(cuMemAlloc(&bufs[i], sizeof rec));
    CUDA(cuMemcpyHtoD(bufs[i], rec, sizeof rec));
  }
  OptixShaderBindingTable base_sbt = {
    .missRecordBase = bufs[3], .missRecordStrideInBytes = sizeof rec, .missRecordCount = 1,
    .hitgroupRecordBase = bufs[4], .hitgroupRecordStrideInBytes = sizeof rec, .hitgroupRecordCount = 1,
  };
  p->d0_sbt = base_sbt; p->d0_sbt.raygenRecord = bufs[0];
  p->dn_sbt = base_sbt; p->dn_sbt.raygenRecord = bufs[1];
  p->shadow_sbt = base_sbt; p->shadow_sbt.raygenRecord = bufs[2];
  return true;
}

static size_t wf_align256(size_t x) { return (x + 255u) & ~(size_t)255u; }

static bool wf_layout_arena(Request *r, Resident *s, uint32_t tile_cap, uint32_t wave_cap,
                            bool has_groups, bool has_glossy, bool has_media, bool need_pix,
                            bool rigid, WfQueues *q) {
  size_t off = 0;
#define WF_CARVE(count, T) (off = wf_align256(off), off += (size_t)(count) * sizeof(T), off - (size_t)(count) * sizeof(T))
  size_t o_cnt  = WF_CARVE(WfCounterTotal, uint32_t);
  size_t o_ro0  = WF_CARVE(wave_cap, BsCamVec4);
  size_t o_ro1  = WF_CARVE(wave_cap, BsCamVec4);
  size_t o_rd0  = WF_CARVE(wave_cap, BsCamVec4);
  size_t o_rd1  = WF_CARVE(wave_cap, BsCamVec4);
  size_t o_w0   = WF_CARVE(wave_cap, BsCamVec4);
  size_t o_w1   = WF_CARVE(wave_cap, BsCamVec4);
  size_t o_sl0  = WF_CARVE(wave_cap, uint32_t);
  size_t o_sl1  = WF_CARVE(wave_cap, uint32_t);
  size_t o_wd0  = !rigid ? WF_CARVE(wave_cap, float) : 0;
  size_t o_wd1  = !rigid ? WF_CARVE(wave_cap, float) : 0;
  size_t o_cv0  = !rigid ? WF_CARVE(wave_cap, uint32_t) : 0;
  size_t o_cv1  = !rigid ? WF_CARVE(wave_cap, uint32_t) : 0;
  size_t o_d0   = WF_CARVE(wave_cap, BsCamVec4);
  size_t o_ind  = has_glossy ? WF_CARVE(wave_cap, BsCamVec4) : o_d0;
  size_t o_diff = has_glossy ? WF_CARVE(wave_cap, BsCamVec4) : 0;
  size_t o_sh   = has_glossy ? WF_CARVE(wave_cap, BsCamVec4) : 0;
  size_t o_sky  = has_media ? WF_CARVE(wave_cap, BsCamVec4) : 0;
  size_t o_pg   = WF_CARVE(wave_cap, WfGuide);
  size_t o_psec = WF_CARVE(wave_cap, float);
  size_t o_pgrp = has_groups ? WF_CARVE(8ull * wave_cap, BsCamVec4) : 0;
  size_t o_hid  = WF_CARVE(wave_cap, uint32_t);
  size_t o_htri = WF_CARVE(wave_cap, uint32_t);
  size_t o_hu   = WF_CARVE(wave_cap, float);
  size_t o_hv   = WF_CARVE(wave_cap, float);
  size_t o_ht   = WF_CARVE(wave_cap, float);
  size_t o_sho  = WF_CARVE(wave_cap, BsCamVec4);
  size_t o_shd  = WF_CARVE(wave_cap, BsCamVec4);
  size_t o_shr  = WF_CARVE(wave_cap, BsCamVec4);
  size_t o_shdf = has_glossy ? WF_CARVE(wave_cap, BsCamVec4) : 0;
  size_t o_shsl = WF_CARVE(wave_cap, uint32_t);
  size_t o_shcv = !rigid ? WF_CARVE(wave_cap, uint32_t) : 0;
  size_t o_pix  = need_pix ? WF_CARVE(tile_cap, WfPixel) : 0;
  size_t o_xgrp = (need_pix && has_groups) ? WF_CARVE(8ull * tile_cap, BsCamVec4) : 0;
#undef WF_CARVE
  size_t total = wf_align256(off);
  if (s->wf_arena.size < total) {
    drop_alloc(&s->wf_arena);
    CUDA(cuMemAlloc(&s->wf_arena.ptr, total));
    s->wf_arena.size = total;
  }
  uintptr_t base = (uintptr_t)s->wf_arena.ptr;
  *q = (WfQueues){
    .counters = (uint32_t *)(base + o_cnt),
    .b_ro = {(BsCamVec4 *)(base + o_ro0), (BsCamVec4 *)(base + o_ro1)},
    .b_rd = {(BsCamVec4 *)(base + o_rd0), (BsCamVec4 *)(base + o_rd1)},
    .b_w = {(BsCamVec4 *)(base + o_w0), (BsCamVec4 *)(base + o_w1)},
    .b_slot = {(uint32_t *)(base + o_sl0), (uint32_t *)(base + o_sl1)},
    .b_width = {!rigid ? (float *)(base + o_wd0) : NULL, !rigid ? (float *)(base + o_wd1) : NULL},
    .b_cov = {!rigid ? (uint32_t *)(base + o_cv0) : NULL, !rigid ? (uint32_t *)(base + o_cv1) : NULL},
    .direct0 = (BsCamVec4 *)(base + o_d0), .indirect = (BsCamVec4 *)(base + o_ind),
    .diffuse = has_glossy ? (BsCamVec4 *)(base + o_diff) : NULL,
    .share = has_glossy ? (BsCamVec4 *)(base + o_sh) : NULL,
    .sky = has_media ? (BsCamVec4 *)(base + o_sky) : NULL,
    .path_guide = (WfGuide *)(base + o_pg), .path_second = (float *)(base + o_psec),
    .path_groups = has_groups ? (BsCamVec4 *)(base + o_pgrp) : NULL,
    .hit_id = (uint32_t *)(base + o_hid), .hit_tri = (uint32_t *)(base + o_htri),
    .hit_u = (float *)(base + o_hu), .hit_v = (float *)(base + o_hv), .hit_t = (float *)(base + o_ht),
    .sh_o = (BsCamVec4 *)(base + o_sho), .sh_d = (BsCamVec4 *)(base + o_shd),
    .sh_rad = (BsCamVec4 *)(base + o_shr),
    .sh_diff = has_glossy ? (BsCamVec4 *)(base + o_shdf) : NULL,
    .sh_slot = (uint32_t *)(base + o_shsl), .sh_cov = !rigid ? (uint32_t *)(base + o_shcv) : NULL,
    .pix = need_pix ? (WfPixel *)(base + o_pix) : NULL,
    .pix_groups = (need_pix && has_groups) ? (BsCamVec4 *)(base + o_xgrp) : NULL,
  };
  return true;
}

static bool wf_run(Request *r, const RtLaunch *d, bool rigid) {
  if (!wf_load_kernels(r) || !wf_build_pipeline(r, rigid)) return false;
  Resident *s = &gpu.scene;
  uint32_t spp = (uint32_t)d->camera.quality.x;
  uint32_t limit = (uint32_t)d->camera.quality.y;
  if (!d->width || !d->height || !spp) return true;
  uint32_t tdim = wf_tile_dim(spp, d->glossy != NULL, rigid);
  uint32_t tile_cap = tdim * tdim;
  bool adaptive = d->camera.tuning.z > 0.f;
  uint32_t max_wave = 262144u;
  uint32_t batch_max = adaptive ? 4u : (max_wave / tile_cap);
  if (batch_max < 1u) batch_max = 1u;
  if (batch_max > spp) batch_max = spp;
  bool single_pass = !adaptive && (batch_max == spp);
  uint32_t wave_cap = tile_cap * batch_max;
  WfQueues q = {0};
  if (!wf_layout_arena(r, s, tile_cap, wave_cap, d->groups != NULL, d->glossy != NULL,
                       d->media != NULL, !single_pass, rigid, &q))
    return false;

  uint32_t ntx = (d->width + tdim - 1u) / tdim;
  uint32_t nty = (d->height + tdim - 1u) / tdim;
  uint32_t n_batches = (spp + batch_max - 1u) / batch_max;
  uint32_t n_depths = limit + 1u;
  if (n_depths > 64u) n_depths = 64u;
  uint32_t n_d0 = ntx * nty * n_batches;
  size_t tp_count = (size_t)n_depths + n_d0;
  WfTraceParams *tp = malloc(tp_count * sizeof *tp);
  if (!tp) { snprintf(r->message, r->capacity, "cannot allocate wavefront params"); return false; }
  WfTraceParams proto = {
    .camera = d->camera, .tree = d->tree, .draws = d->draws,
    .vertices = d->vertices, .indices = d->indices, .spans = d->spans,
    .images = d->images, .sobol = d->sobol, .q = q,
    .width = d->width, .height = d->height, .white = d->white,
    .has_groups = d->groups != NULL, .has_glossy = d->glossy != NULL, .check_conv = adaptive ? 1u : 0u,
  };
  for (uint32_t dp = 0u; dp < n_depths; ++dp) {
    tp[dp] = proto;
    tp[dp].depth = dp;
    tp[dp].cur_buf = dp & 1u;
  }
  size_t cursor = n_depths;
  for (uint32_t ty = 0u; ty < d->height; ty += tdim) {
    uint32_t th = d->height - ty < tdim ? d->height - ty : tdim;
    for (uint32_t tx = 0u; tx < d->width; tx += tdim) {
      uint32_t tw = d->width - tx < tdim ? d->width - tx : tdim;
      for (uint32_t sbase = 0u; sbase < spp; sbase += batch_max) {
        tp[cursor] = proto;
        tp[cursor].tile_x = tx; tp[cursor].tile_y = ty;
        tp[cursor].tw = tw; tp[cursor].th = th;
        tp[cursor].sample_base = sbase;
        tp[cursor].depth = 0u;
        ++cursor;
      }
    }
  }
  bool up_ok = upload_named(r, &s->wf_tparams, tp, tp_count * sizeof *tp, gpu.trace);
  free(tp);
  if (!up_ok) return false;
  CUDA(cuMemcpyHtoDAsync(g_wf.frame_sym, d, sizeof *d, gpu.trace));

  WfPipeline *wfp = rigid ? &g_wf.rigid : &g_wf.general;
  CUfunction sh_d0 = rigid ? g_wf.shade_d0_rigid : g_wf.shade_d0_general;
  CUfunction sh_dn = rigid ? g_wf.shade_dn_rigid : g_wf.shade_dn_general;
  cursor = n_depths;
  for (uint32_t ty = 0u; ty < d->height; ty += tdim) {
    uint32_t th = d->height - ty < tdim ? d->height - ty : tdim;
    for (uint32_t tx = 0u; tx < d->width; tx += tdim) {
      uint32_t tw = d->width - tx < tdim ? d->width - tx : tdim;
      uint32_t tcnt = tw * th;
      unsigned blk_pix = (tcnt + 31u) / 32u;
      if (!single_pass) {
        void *ia[] = {&q, &tcnt};
        CUDA(cuLaunchKernel(g_wf.init_tile, blk_pix, 1, 1, 32, 1, 1, 0, gpu.trace, ia, NULL));
      }
      for (uint32_t sbase = 0u; sbase < spp; sbase += batch_max) {
        uint32_t sbatch = spp - sbase < batch_max ? spp - sbase : batch_max;
        uint32_t wpaths = tcnt * sbatch;
        unsigned blk_w = (wpaths + 255u) / 256u;
        CUdeviceptr tp_d0 = s->wf_tparams.ptr + cursor * sizeof(WfTraceParams);
        ++cursor;
        CUDA(cuMemsetD32Async((CUdeviceptr)(uintptr_t)q.counters, 0u, WfCounterTotal, gpu.trace));
        OPTIX(optixLaunch(wfp->pipeline, gpu.trace, tp_d0, sizeof(WfTraceParams),
                          &wfp->d0_sbt, tcnt, sbatch, 1));
        void *d0_args[] = {&q, &tx, &ty, &tw, &th, &sbase, &sbatch};
        CUDA(cuLaunchKernel(sh_d0, blk_w, 1, 1, 256, 1, 1, 0, gpu.trace, d0_args, NULL));
        if (limit > 0u) {
          CUdeviceptr tp_s0 = s->wf_tparams.ptr;
          OPTIX(optixLaunch(wfp->pipeline, gpu.trace, tp_s0, sizeof(WfTraceParams),
                            &wfp->shadow_sbt, wpaths, 1, 1));
          void *nd[] = {&q};
          CUDA(cuLaunchKernel(g_wf.next_depth, 1, 1, 1, 32, 1, 1, 0, gpu.trace, nd, NULL));
        }
        for (uint32_t dp = 1u; dp <= limit; ++dp) {
          CUdeviceptr tp_dp = s->wf_tparams.ptr + (size_t)dp * sizeof(WfTraceParams);
          OPTIX(optixLaunch(wfp->pipeline, gpu.trace, tp_dp, sizeof(WfTraceParams),
                            &wfp->dn_sbt, wpaths, 1, 1));
          uint32_t cbuf = dp & 1u;
          void *dn_args[] = {&q, &tx, &ty, &tw, &th, &sbase, &dp, &cbuf};
          CUDA(cuLaunchKernel(sh_dn, blk_w, 1, 1, 256, 1, 1, 0, gpu.trace, dn_args, NULL));
          if (dp < limit) {
            OPTIX(optixLaunch(wfp->pipeline, gpu.trace, tp_dp, sizeof(WfTraceParams),
                              &wfp->shadow_sbt, wpaths, 1, 1));
            void *nd[] = {&q};
            CUDA(cuLaunchKernel(g_wf.next_depth, 1, 1, 1, 32, 1, 1, 0, gpu.trace, nd, NULL));
          }
        }
        if (single_pass) {
          void *rs[] = {&q, &tx, &ty, &tw, &th, &spp};
          CUDA(cuLaunchKernel(g_wf.resolve_single, blk_pix, 1, 1, 32, 1, 1, 0, gpu.trace, rs, NULL));
        } else {
          void *ac[] = {&q, &tcnt, &sbase, &sbatch};
          CUDA(cuLaunchKernel(g_wf.accum, blk_pix, 1, 1, 32, 1, 1, 0, gpu.trace, ac, NULL));
        }
      }
      if (!single_pass) {
        void *rv[] = {&q, &tx, &ty, &tw, &th};
        CUDA(cuLaunchKernel(g_wf.resolve, blk_pix, 1, 1, 32, 1, 1, 0, gpu.trace, rv, NULL));
      }
    }
  }
  return true;
}
