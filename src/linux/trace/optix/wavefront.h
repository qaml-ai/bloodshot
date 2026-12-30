// Host orchestration for the staged OptiX wavefront path tracer (V2).
// Included inside driver.h; uses 2D screen tiles, sample-major coalescing,
// inline depth-0 raygen, coalesced ping-pong bounce state, and single-pass tile resolve.
#pragma once
#include "wf_packet.h"
#include "wf_graph.h"

static const unsigned char wf_trace_program[] = {
#embed <wf_trace.optixir>
};
static const unsigned char wf_kernels_program[] = {
#embed <wf_kernels.fatbin>
};

typedef struct {
  OptixModule module;
  OptixProgramGroup d0_rg, dn_rg, shadow_rg, miss_pg, hit_pg;
  OptixPipeline pipeline;
  OptixShaderBindingTable d0_sbt, dn_sbt, shadow_sbt;
} WfPipeline;

typedef struct {
  WfPipeline rigid, general;
  CUmodule mod;
  CUdeviceptr frame_sym, temp_sym;
  CUfunction init_tile, next_depth, shade_d0_rigid, shade_d0_general;
  CUfunction shade_dn_rigid, shade_dn_general, resolve_single, resolve_single_groups, accum, resolve;
  CUfunction shade_d0_exp_rigid, shade_d0_exp_general;
  CUfunction shade_dn_exp_rigid, shade_dn_exp_general;
  CUfunction sort_prefix, sort_hits_count, sort_hits_scatter;
  CUfunction sort_rays_count, sort_rays_scatter;
  CUfunction pilot_compact, resolve_compact, temporal_accum;
} WfRuntime;

static WfRuntime g_wf;

#include "wf_temporal.h"

static bool wf_enabled(void) {
  const char *s = getenv("BLOODSHOT_OPTIX_WAVEFRONT");
  return s && strcmp(s, "1") == 0;
}

static uint32_t wf_tile_dim(uint32_t spp, bool has_glossy, bool rigid, uint32_t n_streams) {
  const char *s = getenv("BLOODSHOT_OPTIX_WF_TILE");
  if (s && *s) {
    long v = strtol(s, NULL, 10);
    if (v >= 16 && v <= 4096) return (uint32_t)v;
  }
  // Size 2D tiles for GB10's 24 MiB L2 working-set sweet spot.
  // Cap rigid tiles at 64 when running >=2 concurrent streams so both arenas stay L2-resident.
  if (rigid && !has_glossy && spp >= 48u) return 48u;
  uint32_t cap = (has_glossy || (rigid && n_streams >= 2u)) ? 64u : 80u;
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
  wf_exec_teardown();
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
  size_t tsym_bytes = 0;
  CUDA(cuModuleGetGlobal(&g_wf.temp_sym, &tsym_bytes, g_wf.mod, "g_temp"));
  CUDA(cuModuleGetFunction(&g_wf.init_tile, g_wf.mod, "wf_init_tile"));
  CUDA(cuModuleGetFunction(&g_wf.next_depth, g_wf.mod, "wf_next_depth"));
  CUDA(cuModuleGetFunction(&g_wf.shade_d0_rigid, g_wf.mod, "wf_shade_d0_rigid"));
  CUDA(cuModuleGetFunction(&g_wf.shade_d0_general, g_wf.mod, "wf_shade_d0_general"));
  CUDA(cuModuleGetFunction(&g_wf.shade_dn_rigid, g_wf.mod, "wf_shade_dn_rigid"));
  CUDA(cuModuleGetFunction(&g_wf.shade_dn_general, g_wf.mod, "wf_shade_dn_general"));
  CUDA(cuModuleGetFunction(&g_wf.shade_d0_exp_rigid, g_wf.mod, "wf_shade_d0_exp_rigid"));
  CUDA(cuModuleGetFunction(&g_wf.shade_d0_exp_general, g_wf.mod, "wf_shade_d0_exp_general"));
  CUDA(cuModuleGetFunction(&g_wf.shade_dn_exp_rigid, g_wf.mod, "wf_shade_dn_exp_rigid"));
  CUDA(cuModuleGetFunction(&g_wf.shade_dn_exp_general, g_wf.mod, "wf_shade_dn_exp_general"));
  CUDA(cuModuleGetFunction(&g_wf.resolve_single, g_wf.mod, "wf_resolve_single"));
  CUDA(cuModuleGetFunction(&g_wf.resolve_single_groups, g_wf.mod, "wf_resolve_single_groups"));
  CUDA(cuModuleGetFunction(&g_wf.accum, g_wf.mod, "wf_accum"));
  CUDA(cuModuleGetFunction(&g_wf.resolve, g_wf.mod, "wf_resolve"));
  CUDA(cuModuleGetFunction(&g_wf.sort_prefix, g_wf.mod, "wf_sort_prefix"));
  CUDA(cuModuleGetFunction(&g_wf.sort_hits_count, g_wf.mod, "wf_sort_hits_count"));
  CUDA(cuModuleGetFunction(&g_wf.sort_hits_scatter, g_wf.mod, "wf_sort_hits_scatter"));
  CUDA(cuModuleGetFunction(&g_wf.sort_rays_count, g_wf.mod, "wf_sort_rays_count"));
  CUDA(cuModuleGetFunction(&g_wf.sort_rays_scatter, g_wf.mod, "wf_sort_rays_scatter"));
  CUDA(cuModuleGetFunction(&g_wf.pilot_compact, g_wf.mod, "wf_pilot_compact"));
  CUDA(cuModuleGetFunction(&g_wf.resolve_compact, g_wf.mod, "wf_resolve_compact"));
  CUDA(cuModuleGetFunction(&g_wf.temporal_accum, g_wf.mod, "wf_temporal_accum"));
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
                            bool has_groups, bool has_glossy, bool has_media, bool has_lt, bool need_pix,
                            bool rigid, bool trace_rigid, bool keep_tint, bool need_sort,
                            bool need_compact, uint32_t wf_flags, uint32_t ris_or_restir_m,
                            uint32_t n_streams, WfReservoir *cur_res, const WfReservoir *prev_res,
                            const float *guide_read, float *guide_write, float guide_cell,
                            WfQueues qs[WfMaxStreams]) {
  size_t off = 0;
  bool need_cov = !rigid && !trace_rigid;
  bool need_sec = !(keep_tint && !has_glossy);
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
  size_t o_cv0  = need_cov ? WF_CARVE(wave_cap, uint32_t) : 0;
  size_t o_cv1  = need_cov ? WF_CARVE(wave_cap, uint32_t) : 0;
  size_t o_ltn0 = has_lt ? WF_CARVE(wave_cap, uint32_t) : 0;
  size_t o_ltn1 = has_lt ? WF_CARVE(wave_cap, uint32_t) : 0;
  size_t o_d0   = WF_CARVE(wave_cap, BsCamVec4);
  size_t o_ind  = has_glossy ? WF_CARVE(wave_cap, BsCamVec4) : o_d0;
  size_t o_diff = has_glossy ? WF_CARVE(wave_cap, BsCamVec4) : 0;
  size_t o_sh   = has_glossy ? WF_CARVE(wave_cap, BsCamVec4) : 0;
  size_t o_sky  = has_media ? WF_CARVE(wave_cap, BsCamVec4) : 0;
  size_t o_pg   = keep_tint ? 0 : WF_CARVE(wave_cap, WfGuide);
  size_t o_pg16 = keep_tint ? WF_CARVE(wave_cap, WfGuide16) : 0;
  size_t o_psec = need_sec ? WF_CARVE(wave_cap, float) : 0;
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
  size_t o_shcv = need_cov ? WF_CARVE(wave_cap, uint32_t) : 0;
  size_t o_pix  = need_pix ? WF_CARVE(tile_cap, WfPixel) : 0;
  size_t o_xgrp = (need_pix && has_groups) ? WF_CARVE(8ull * tile_cap, BsCamVec4) : 0;
  size_t o_sidx = need_sort ? WF_CARVE(wave_cap, uint32_t) : 0;
  size_t o_sbin = need_sort ? WF_CARVE(32u, uint32_t) : 0;
  size_t o_alp  = need_compact ? WF_CARVE(tile_cap, uint32_t) : 0;
#undef WF_CARVE
  size_t slice_bytes = wf_align256(off);
  size_t total = slice_bytes * (size_t)n_streams;
  if (s->wf_arena.size < total) {
    drop_alloc(&s->wf_arena);
    CUDA(cuMemAlloc(&s->wf_arena.ptr, total));
    s->wf_arena.size = total;
  }
  for (uint32_t si = 0; si < n_streams; ++si) {
    uintptr_t base = (uintptr_t)s->wf_arena.ptr + (size_t)si * slice_bytes;
    qs[si] = (WfQueues){
      .counters = (uint32_t *)(base + o_cnt),
      .b_ro = {(BsCamVec4 *)(base + o_ro0), (BsCamVec4 *)(base + o_ro1)},
      .b_rd = {(BsCamVec4 *)(base + o_rd0), (BsCamVec4 *)(base + o_rd1)},
      .b_w = {(BsCamVec4 *)(base + o_w0), (BsCamVec4 *)(base + o_w1)},
      .b_slot = {(uint32_t *)(base + o_sl0), (uint32_t *)(base + o_sl1)},
      .b_width = {!rigid ? (float *)(base + o_wd0) : NULL, !rigid ? (float *)(base + o_wd1) : NULL},
      .b_cov = {need_cov ? (uint32_t *)(base + o_cv0) : NULL, need_cov ? (uint32_t *)(base + o_cv1) : NULL},
      .b_lt_n = {has_lt ? (uint32_t *)(base + o_ltn0) : NULL, has_lt ? (uint32_t *)(base + o_ltn1) : NULL},
      .direct0 = (BsCamVec4 *)(base + o_d0), .indirect = (BsCamVec4 *)(base + o_ind),
      .diffuse = has_glossy ? (BsCamVec4 *)(base + o_diff) : NULL,
      .share = has_glossy ? (BsCamVec4 *)(base + o_sh) : NULL,
      .sky = has_media ? (BsCamVec4 *)(base + o_sky) : NULL,
      .path_guide = keep_tint ? NULL : (WfGuide *)(base + o_pg),
      .path_guide16 = keep_tint ? (WfGuide16 *)(base + o_pg16) : NULL,
      .path_second = need_sec ? (float *)(base + o_psec) : NULL,
      .path_groups = has_groups ? (BsCamVec4 *)(base + o_pgrp) : NULL,
      .hit_id = (uint32_t *)(base + o_hid), .hit_tri = (uint32_t *)(base + o_htri),
      .hit_u = (float *)(base + o_hu), .hit_v = (float *)(base + o_hv), .hit_t = (float *)(base + o_ht),
      .sh_o = (BsCamVec4 *)(base + o_sho), .sh_d = (BsCamVec4 *)(base + o_shd),
      .sh_rad = (BsCamVec4 *)(base + o_shr),
      .sh_diff = has_glossy ? (BsCamVec4 *)(base + o_shdf) : NULL,
      .sh_slot = (uint32_t *)(base + o_shsl), .sh_cov = need_cov ? (uint32_t *)(base + o_shcv) : NULL,
      .pix = need_pix ? (WfPixel *)(base + o_pix) : NULL,
      .pix_groups = (need_pix && has_groups) ? (BsCamVec4 *)(base + o_xgrp) : NULL,
      .sort_idx = need_sort ? (uint32_t *)(base + o_sidx) : NULL,
      .sort_bins = need_sort ? (uint32_t *)(base + o_sbin) : NULL,
      .active_lp = need_compact ? (uint32_t *)(base + o_alp) : NULL,
      .cur_res = cur_res, .prev_res = prev_res,
      .guide_read = guide_read, .guide_write = guide_write, .guide_cell = guide_cell,
      .wf_flags = wf_flags, .restir_m = ris_or_restir_m,
    };
  }
  return true;
}

static bool wf_trace_rigid(const RtFrame *f) {
  const RtLaunch *h = &f->launch;
  if (h->motion_count || h->alpha || h->sphere_count) return false;
  for (unsigned i = 0; i < f->instance_count; ++i)
    if (f->instances[i].keys || f->instances[i].alpha) return false;
  for (unsigned i = 0; i < h->count; ++i)
    if (!h->draws[i].kind && (h->spans[4u * h->draws[i].mesh + 1u] & BS_SPAN_MOVING)) return false;
  return true;
}

static bool wf_emit_wave(Request *r, WfPipeline *wfp, CUfunction sh_d0, CUfunction sh_dn,
                         CUstream st, WfQueues q, Resident *s, size_t dp_base, CUdeviceptr tp_d0,
                         uint32_t tx, uint32_t ty, uint32_t tw, uint32_t th, uint32_t sbase,
                         uint32_t sbatch, uint32_t limit, uint32_t sort_mode, bool preserve_apix) {
  uint32_t tcnt = tw * th;
  uint32_t wpaths = tcnt * sbatch;
  unsigned blk_w = (wpaths + 255u) / 256u;
  CUDA(cuMemsetD32Async((CUdeviceptr)(uintptr_t)q.counters, 0u,
                        preserve_apix ? 3u : WfCounterTotal, st));
  if (sort_mode)
    CUDA(cuMemsetD32Async((CUdeviceptr)(uintptr_t)q.sort_bins, 0u, 32u, st));
  OPTIX(optixLaunch(wfp->pipeline, st, tp_d0, sizeof(WfTraceParams),
                    &wfp->d0_sbt, tcnt, sbatch, 1));
  void *d0_args[] = {&q, &tx, &ty, &tw, &th, &sbase, &sbatch};
  CUDA(cuLaunchKernel(sh_d0, blk_w, 1, 1, 256, 1, 1, 0, st, d0_args, NULL));
  if (limit > 0u) {
    // Use tp_d0 (carrying this tile's tile_x/tile_y/tw/th/sample_base) so wf_shadow_commit
    // confirms ReSTIR-DI reservoir visibility at the true pixel coordinates.
    OPTIX(optixLaunch(wfp->pipeline, st, tp_d0, sizeof(WfTraceParams),
                      &wfp->shadow_sbt, wpaths, 1, 1));
    void *nd[] = {&q};
    CUDA(cuLaunchKernel(g_wf.next_depth, 1, 1, 1, 32, 1, 1, 0, st, nd, NULL));
  }
  bool sort_rays = (sort_mode == 2u || sort_mode == 3u);
  for (uint32_t dp = 1u; dp <= limit; ++dp) {
    CUdeviceptr tp_dp = s->wf_tparams.ptr + (dp_base + (size_t)dp) * sizeof(WfTraceParams);
    uint32_t cbuf = dp & 1u;
    if (sort_rays) {
      void *ra[] = {&q, &cbuf};
      void *pa[] = {&q};
      CUDA(cuLaunchKernel(g_wf.sort_rays_count, blk_w, 1, 1, 256, 1, 1, 0, st, ra, NULL));
      CUDA(cuLaunchKernel(g_wf.sort_prefix, 1, 1, 1, 32, 1, 1, 0, st, pa, NULL));
      CUDA(cuLaunchKernel(g_wf.sort_rays_scatter, blk_w, 1, 1, 256, 1, 1, 0, st, ra, NULL));
    }
    OPTIX(optixLaunch(wfp->pipeline, st, tp_dp, sizeof(WfTraceParams),
                      &wfp->dn_sbt, wpaths, 1, 1));
    bool do_hit_sort = (sort_mode == 1u || sort_mode == 2u) || (sort_mode == 4u && dp <= 2u);
    WfQueues q_dn = q;
    if (do_hit_sort) {
      void *ha[] = {&q};
      CUDA(cuLaunchKernel(g_wf.sort_hits_count, blk_w, 1, 1, 256, 1, 1, 0, st, ha, NULL));
      CUDA(cuLaunchKernel(g_wf.sort_prefix, 1, 1, 1, 32, 1, 1, 0, st, ha, NULL));
      CUDA(cuLaunchKernel(g_wf.sort_hits_scatter, blk_w, 1, 1, 256, 1, 1, 0, st, ha, NULL));
      q_dn.wf_flags |= WfFlagSorted;
    } else {
      q_dn.wf_flags &= ~WfFlagSorted;
    }
    void *dn_args[] = {&q_dn, &tx, &ty, &tw, &th, &sbase, &dp, &cbuf};
    CUDA(cuLaunchKernel(sh_dn, blk_w, 1, 1, 256, 1, 1, 0, st, dn_args, NULL));
    if (dp < limit) {
      OPTIX(optixLaunch(wfp->pipeline, st, tp_dp, sizeof(WfTraceParams),
                        &wfp->shadow_sbt, wpaths, 1, 1));
      void *nd[] = {&q};
      CUDA(cuLaunchKernel(g_wf.next_depth, 1, 1, 1, 32, 1, 1, 0, st, nd, NULL));
    }
  }
  return true;
}

static bool wf_emit_tiles(Request *r, const RtLaunch *d, Resident *s, bool rigid, bool trace_rigid,
                          uint32_t spp, uint32_t limit, uint32_t tdim, uint32_t batch_max,
                          bool single_pass, bool use_compact, uint32_t pilot_spp, float compact_tol,
                          uint32_t n_depths, uint32_t sort_mode,
                          uint32_t n_streams, WfQueues qs[WfMaxStreams]) {
  WfPipeline *wfp = trace_rigid ? &g_wf.rigid : &g_wf.general;
  bool use_exp = use_compact || ((qs[0].wf_flags & (WfFlagRestir | WfFlagGuide | WfFlagRis)) != 0u);
  CUfunction sh_d0 = use_exp ? (rigid ? g_wf.shade_d0_exp_rigid : g_wf.shade_d0_exp_general)
                             : (rigid ? g_wf.shade_d0_rigid : g_wf.shade_d0_general);
  CUfunction sh_dn = use_exp ? (rigid ? g_wf.shade_dn_exp_rigid : g_wf.shade_dn_exp_general)
                             : (rigid ? g_wf.shade_dn_rigid : g_wf.shade_dn_general);
  if (n_streams > 1u) {
    CUDA(cuEventRecord(g_wf_exec.fork_ev, gpu.trace));
    for (uint32_t si = 0; si < n_streams; ++si)
      CUDA(cuStreamWaitEvent(g_wf_exec.streams[si], g_wf_exec.fork_ev, 0));
  }
  size_t cursor = (size_t)n_streams * n_depths;
  uint32_t tile_idx = 0u;
  for (uint32_t ty = 0u; ty < d->height; ty += tdim) {
    uint32_t th = d->height - ty < tdim ? d->height - ty : tdim;
    for (uint32_t tx = 0u; tx < d->width; tx += tdim) {
      uint32_t tw = d->width - tx < tdim ? d->width - tx : tdim;
      uint32_t si = n_streams > 1u ? (tile_idx % n_streams) : 0u;
      CUstream st = n_streams > 1u ? g_wf_exec.streams[si] : gpu.trace;
      WfQueues q = qs[si];
      size_t dp_base = (size_t)si * n_depths;
      ++tile_idx;
      uint32_t tcnt = tw * th;
      unsigned blk_pix = (tcnt + 31u) / 32u;
      if (use_compact) {
        // Pass 1: pilot_spp over full tile -> compact unconverged pixels into active_lp.
        CUdeviceptr tp_p1 = s->wf_tparams.ptr + cursor * sizeof(WfTraceParams);
        ++cursor;
        if (!wf_emit_wave(r, wfp, sh_d0, sh_dn, st, q, s, dp_base, tp_p1,
                          tx, ty, tw, th, 0u, pilot_spp, limit, sort_mode, false))
          return false;
        void *pc_args[] = {&q, &tw, &th, &pilot_spp, &compact_tol};
        CUDA(cuLaunchKernel(g_wf.pilot_compact, blk_pix, 1, 1, 32, 1, 1, 0, st, pc_args, NULL));
        // Pass 2: compacted active pixels for remaining spp.
        WfQueues qc = q;
        qc.wf_flags |= WfFlagCompact;
        for (uint32_t sbase = pilot_spp; sbase < spp; sbase += batch_max) {
          uint32_t sbatch = spp - sbase < batch_max ? spp - sbase : batch_max;
          CUdeviceptr tp_p2 = s->wf_tparams.ptr + cursor * sizeof(WfTraceParams);
          ++cursor;
          if (!wf_emit_wave(r, wfp, sh_d0, sh_dn, st, qc, s, dp_base, tp_p2,
                            tx, ty, tw, th, sbase, sbatch, limit, sort_mode, true))
            return false;
          void *rc_args[] = {&qc, &tx, &ty, &tw, &th, &sbase, &sbatch};
          CUDA(cuLaunchKernel(g_wf.resolve_compact, blk_pix, 1, 1, 32, 1, 1, 0, st, rc_args, NULL));
        }
        void *rv[] = {&q, &tx, &ty, &tw, &th};
        CUDA(cuLaunchKernel(g_wf.resolve, blk_pix, 1, 1, 32, 1, 1, 0, st, rv, NULL));
        continue;
      }
      if (!single_pass) {
        void *ia[] = {&q, &tcnt};
        CUDA(cuLaunchKernel(g_wf.init_tile, (tcnt + 127u) / 128u, 1, 1, 128, 1, 1, 0, st, ia, NULL));
      }
      for (uint32_t sbase = 0u; sbase < spp; sbase += batch_max) {
        uint32_t sbatch = spp - sbase < batch_max ? spp - sbase : batch_max;
        CUdeviceptr tp_d0 = s->wf_tparams.ptr + cursor * sizeof(WfTraceParams);
        ++cursor;
        if (!wf_emit_wave(r, wfp, sh_d0, sh_dn, st, q, s, dp_base, tp_d0,
                          tx, ty, tw, th, sbase, sbatch, limit, sort_mode, false))
          return false;
        if (single_pass) {
          void *rs[] = {&q, &tx, &ty, &tw, &th, &spp};
          CUfunction rfn = d->groups ? g_wf.resolve_single_groups : g_wf.resolve_single;
          CUDA(cuLaunchKernel(rfn, (tcnt + 127u) / 128u, 1, 1, 128, 1, 1, 0, st, rs, NULL));
        } else {
          void *ac[] = {&q, &tcnt, &sbase, &sbatch};
          CUDA(cuLaunchKernel(g_wf.accum, (tcnt + 127u) / 128u, 1, 1, 128, 1, 1, 0, st, ac, NULL));
        }
      }
      if (!single_pass) {
        void *rv[] = {&q, &tx, &ty, &tw, &th};
        CUDA(cuLaunchKernel(g_wf.resolve, (tcnt + 127u) / 128u, 1, 1, 128, 1, 1, 0, st, rv, NULL));
      }
    }
  }
  if (n_streams > 1u) {
    for (uint32_t si = 0; si < n_streams; ++si) {
      CUDA(cuEventRecord(g_wf_exec.join_ev[si], g_wf_exec.streams[si]));
      CUDA(cuStreamWaitEvent(gpu.trace, g_wf_exec.join_ev[si], 0));
    }
  }
  return true;
}

static bool wf_run(Request *r, const RtFrame *f, const RtLaunch *d_in, bool rigid) {
  bool trace_rigid = rigid || wf_trace_rigid(f);
  if (!wf_load_kernels(r) || !wf_build_pipeline(r, trace_rigid)) return false;
  Resident *s = &gpu.scene;
  RtLaunch d_local = *d_in;
  const RtLaunch *d = &d_local;
  uint32_t spp = (uint32_t)d->camera.quality.x;
  uint32_t limit = (uint32_t)d->camera.quality.y;
  if (!d->width || !d->height || !spp) return true;

  bool use_restir = wf_restir_enabled();
  uint32_t ris_m = use_restir ? 0u : wf_ris_m();
  bool use_guide = wf_guide_enabled();
  bool use_temp = wf_temporal_enabled() || wf_taau_enabled();
  bool use_compact = wf_adaptive_compact_enabled() && spp > 4u;
  uint32_t pilot_spp = wf_pilot_spp(spp);
  float compact_tol = d->camera.tuning.z > 0.f ? d->camera.tuning.z
                      : wf_env_float("BLOODSHOT_OPTIX_COMPACT_TOL", 0.06f, 0.005f, 0.5f);
  if (use_compact) {
    d_local.camera.tuning.z = compact_tol;
    d_local.camera.limits.w = 9999.f;
  }
  WfReservoir *cur_res = NULL;
  const WfReservoir *prev_res = NULL;
  const float *guide_read = NULL;
  float *guide_write = NULL;
  float guide_cell = 0.25f;
  if (!wf_temporal_prepare(r, f, d, use_restir, use_guide, &cur_res, &prev_res,
                           &guide_read, &guide_write, &guide_cell))
    return false;
  if ((use_temp || use_restir || use_guide) && s->temp_has_tick &&
      d_local.camera.temporal.x == s->temp_prev_tick)
    d_local.camera.temporal.x += (float)s->temp_frame_seq;
  float jx = 0.f, jy = 0.f;
  if (wf_taau_enabled()) wf_halton_jitter(s->temp_frame_seq, &jx, &jy);

  uint32_t n_streams = wf_stream_count(rigid);
  uint32_t tdim = wf_tile_dim(spp, d->glossy != NULL, rigid, n_streams);
  uint32_t tw_max = d->width < tdim ? d->width : tdim;
  uint32_t th_max = d->height < tdim ? d->height : tdim;
  uint32_t tile_cap = tw_max * th_max;
  bool adaptive = !use_compact && d->camera.tuning.z > 0.f;
  uint32_t max_wave = 262144u;
  const char *bs = getenv("BLOODSHOT_OPTIX_WF_BATCH");
  uint32_t batch_max = adaptive ? 4u : (max_wave / tile_cap);
  if (bs && *bs) {
    long bv = strtol(bs, NULL, 10);
    if (bv >= 1 && bv <= (long)spp) batch_max = (uint32_t)bv;
  }
  if (batch_max < 1u) batch_max = 1u;
  if (batch_max > spp) batch_max = spp;
  bool single_pass = !adaptive && !use_compact && (batch_max == spp);
  uint32_t wave_cap = tile_cap * batch_max;
  uint32_t sort_mode = wf_sort_mode();
  uint32_t wf_flags = (wf_env_eq1("BLOODSHOT_OPTIX_WF_WARP_ALLOC") ? WfFlagWarpAlloc : 0u) |
                      ((sort_mode == 1u || sort_mode == 2u) ? WfFlagSorted : 0u) |
                      (use_restir ? WfFlagRestir : 0u) |
                      (ris_m ? WfFlagRis : 0u) |
                      (use_guide ? WfFlagGuide : 0u);
  if (!wf_ensure_streams(r, n_streams)) return false;

  WfQueues qs[WfMaxStreams] = {0};
  if (!wf_layout_arena(r, s, tile_cap, wave_cap, d->groups != NULL, d->glossy != NULL,
                       d->media != NULL, d->light_tree != NULL, !single_pass, rigid, trace_rigid,
                       d->keep_tint != 0u, sort_mode != 0u, use_compact, wf_flags,
                       use_restir ? wf_restir_m() : ris_m, n_streams, cur_res, prev_res,
                       guide_read, guide_write, guide_cell, qs))
    return false;

  uint32_t ntx = (d->width + tdim - 1u) / tdim;
  uint32_t nty = (d->height + tdim - 1u) / tdim;
  uint32_t n_batches = use_compact ? (1u + (spp - pilot_spp + batch_max - 1u) / batch_max)
                                   : ((spp + batch_max - 1u) / batch_max);
  uint32_t n_depths = limit + 1u;
  if (n_depths > 64u) n_depths = 64u;
  uint32_t n_d0 = ntx * nty * n_batches;
  size_t tp_count = (size_t)n_streams * n_depths + n_d0;
  WfTraceParams *tp = malloc(tp_count * sizeof *tp);
  if (!tp) { snprintf(r->message, r->capacity, "cannot allocate wavefront params"); return false; }
  bool use_ray_sort = (sort_mode == 2u || sort_mode == 3u);
  WfTraceParams proto = {
    .camera = d->camera, .tree = d->tree, .draws = d->draws,
    .vertices = d->vertices, .indices = d->indices, .spans = d->spans,
    .images = d->images, .sobol = d->sobol, .q = qs[0],
    .width = d->width, .height = d->height, .white = d->white,
    .has_groups = d->groups != NULL, .has_glossy = d->glossy != NULL,
    .check_conv = adaptive ? 1u : 0u, .use_ray_sort = use_ray_sort ? 1u : 0u,
    .use_compact = 0u, .jitter_x = jx, .jitter_y = jy,
  };
  for (uint32_t si = 0; si < n_streams; ++si) {
    for (uint32_t dp = 0u; dp < n_depths; ++dp) {
      size_t ix = (size_t)si * n_depths + dp;
      tp[ix] = proto;
      tp[ix].q = qs[si];
      tp[ix].depth = dp;
      tp[ix].cur_buf = dp & 1u;
    }
  }
  size_t cursor = (size_t)n_streams * n_depths;
  uint32_t tile_idx = 0u;
  for (uint32_t ty = 0u; ty < d->height; ty += tdim) {
    uint32_t th = d->height - ty < tdim ? d->height - ty : tdim;
    for (uint32_t tx = 0u; tx < d->width; tx += tdim) {
      uint32_t tw = d->width - tx < tdim ? d->width - tx : tdim;
      uint32_t si = n_streams > 1u ? (tile_idx % n_streams) : 0u;
      ++tile_idx;
      if (use_compact) {
        tp[cursor] = proto; tp[cursor].q = qs[si];
        tp[cursor].tile_x = tx; tp[cursor].tile_y = ty; tp[cursor].tw = tw; tp[cursor].th = th;
        tp[cursor].sample_base = 0u; tp[cursor].depth = 0u; tp[cursor].use_compact = 0u;
        ++cursor;
        for (uint32_t sbase = pilot_spp; sbase < spp; sbase += batch_max) {
          tp[cursor] = proto; tp[cursor].q = qs[si]; tp[cursor].q.wf_flags |= WfFlagCompact;
          tp[cursor].tile_x = tx; tp[cursor].tile_y = ty; tp[cursor].tw = tw; tp[cursor].th = th;
          tp[cursor].sample_base = sbase; tp[cursor].depth = 0u; tp[cursor].use_compact = 1u;
          ++cursor;
        }
        continue;
      }
      for (uint32_t sbase = 0u; sbase < spp; sbase += batch_max) {
        tp[cursor] = proto;
        tp[cursor].q = qs[si];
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
  if (!wf_emit_tiles(r, d, s, rigid, trace_rigid, spp, limit, tdim, batch_max, single_pass,
                     use_compact, pilot_spp, compact_tol, n_depths, sort_mode, n_streams, qs))
    return false;
  return wf_temporal_finish(r, d, d_in->camera.temporal.x, use_restir, use_guide);
}
