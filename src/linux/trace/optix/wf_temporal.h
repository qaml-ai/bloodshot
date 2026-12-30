// Host orchestration for experimental GPU temporal accumulation, ReSTIR-DI
// reservoir history, and 3D spatial-hash path-guide double buffers.
// Included inside wavefront.h (after wf_graph.h).
#pragma once

static float wf_env_float(const char *name, float def, float lo, float hi) {
  const char *s = getenv(name);
  if (!s || !*s) return def;
  char *end = NULL;
  float v = strtof(s, &end);
  if (!end || *end || !isfinite(v) || v < lo || v > hi) return def;
  return v;
}

static bool wf_temporal_enabled(void) { return wf_env_eq1("BLOODSHOT_OPTIX_TEMPORAL"); }
static bool wf_restir_enabled(void) { return wf_env_eq1("BLOODSHOT_OPTIX_RESTIR"); }
static bool wf_guide_enabled(void) { return wf_env_eq1("BLOODSHOT_OPTIX_GUIDE"); }
static bool wf_taau_enabled(void) { return wf_env_eq1("BLOODSHOT_OPTIX_TAAU"); }
static bool wf_adaptive_compact_enabled(void) { return wf_env_eq1("BLOODSHOT_OPTIX_ADAPTIVE_COMPACT"); }

// Halton(2, 3) deterministic sub-pixel jitter in [-0.5, +0.5) for TAAU.
static void wf_halton_jitter(uint32_t idx, float *jx, float *jy) {
  uint32_t n = (idx & 7u) + 1u;
  float f2 = 0.5f, r2 = 0.f;
  for (uint32_t i = n; i; i >>= 1u) { if (i & 1u) r2 += f2; f2 *= 0.5f; }
  float f3 = 1.f / 3.f, r3 = 0.f;
  for (uint32_t i = n; i; i /= 3u) { r3 += f3 * (float)(i % 3u); f3 *= (1.f / 3.f); }
  *jx = r2 - 0.5f;
  *jy = r3 - 0.5f;
}

static bool wf_temporal_prepare(Request *r, const RtFrame *f, const RtLaunch *d,
                                bool use_restir, bool use_guide,
                                WfReservoir **cur_res, const WfReservoir **prev_res,
                                const float **guide_read, float **guide_write,
                                float *guide_cell) {
  Resident *s = &gpu.scene;
  *cur_res = NULL; *prev_res = NULL;
  *guide_read = NULL; *guide_write = NULL;
  *guide_cell = fmaxf(0.05f, d->camera.target.w * 0.08f);
  bool want_any = wf_temporal_enabled() || use_restir || use_guide || wf_taau_enabled();
  if (!want_any) return true;
  bool compat = s->temp_w == d->width && s->temp_h == d->height &&
                s->temp_bank_id == f->bank_id && s->temp_bank_ver == f->bank_version;
  if (!compat) {
    s->temp_valid = false;
    s->restir_valid = false;
    s->guide_valid = false;
    s->temp_frame_seq = 0u;
    s->temp_w = d->width;
    s->temp_h = d->height;
    s->temp_bank_id = f->bank_id;
    s->temp_bank_ver = f->bank_version;
  }
  size_t pixels = (size_t)d->width * d->height;
  if (use_restir) {
    size_t rbytes = pixels * sizeof(WfReservoir);
    if (!reserve(r, &s->restir_buf[0], rbytes) || !reserve(r, &s->restir_buf[1], rbytes))
      return false;
    uint32_t cur_i = s->temp_hist_idx & 1u;
    *cur_res = (WfReservoir *)(uintptr_t)s->restir_buf[cur_i].ptr;
    *prev_res = s->restir_valid ? (const WfReservoir *)(uintptr_t)s->restir_buf[cur_i ^ 1u].ptr : NULL;
    // Upload prev_cam + prev_draws into g_temp so ReSTIR-DI can reproject temporally during d0!
    WfTemporalParams tp = {
      .cur_cam = d->camera, .prev_cam = s->temp_cam,
      .cur_draws = d->draws,
      .prev_draws = s->restir_valid ? (const RtDraw *)(uintptr_t)s->temp_draws.ptr : NULL,
      .width = d->width, .height = d->height,
      .draw_count = d->count, .prev_draw_count = s->temp_draws_n,
    };
    CUDA(cuMemcpyHtoDAsync(g_wf.temp_sym, &tp, sizeof tp, gpu.trace));
  }
  if (use_guide) {
    size_t gbytes = (size_t)WfGuideCells * WfGuideBins * sizeof(float);
    if (!reserve(r, &s->guide_grid[0], gbytes) || !reserve(r, &s->guide_grid[1], gbytes))
      return false;
    uint32_t cur_i = s->temp_hist_idx & 1u;
    *guide_write = (float *)(uintptr_t)s->guide_grid[cur_i].ptr;
    CUDA(cuMemsetD32Async(s->guide_grid[cur_i].ptr, 0u, WfGuideCells * WfGuideBins, gpu.trace));
    *guide_read = s->guide_valid ? (const float *)(uintptr_t)s->guide_grid[cur_i ^ 1u].ptr : NULL;
  }
  return true;
}

static bool wf_temporal_finish(Request *r, const RtLaunch *d, bool use_restir, bool use_guide) {
  Resident *s = &gpu.scene;
  bool use_temp = wf_temporal_enabled() || wf_taau_enabled();
  if (!use_temp && !use_restir && !use_guide) return true;
  size_t pixels = (size_t)d->width * d->height;
  uint32_t cur_i = s->temp_hist_idx & 1u;
  if (use_temp && d->output && d->guide) {
    if (!reserve(r, &s->temp_out, pixels * sizeof(BsCamVec4)) ||
        !reserve(r, &s->temp_guide, pixels * sizeof(RtGuide)) ||
        !reserve(r, &s->temp_hist[0], pixels * sizeof(uint16_t)) ||
        !reserve(r, &s->temp_hist[1], pixels * sizeof(uint16_t)))
      return false;
    float min_alpha = wf_env_float("BLOODSHOT_OPTIX_TEMPORAL_ALPHA", 0.30f, 0.05f, 1.0f);
    float gamma = wf_env_float("BLOODSHOT_OPTIX_TEMPORAL_GAMMA", 1.5f, 0.25f, 8.0f);
    WfTemporalParams tp = {
      .cur_cam = d->camera, .prev_cam = s->temp_cam,
      .cur_draws = d->draws,
      .prev_draws = s->temp_valid ? (const RtDraw *)(uintptr_t)s->temp_draws.ptr : NULL,
      .prev_out = s->temp_valid ? (const BsCamVec4 *)(uintptr_t)s->temp_out.ptr : NULL,
      .cur_guide = d->guide,
      .prev_guide = s->temp_valid ? (const RtGuide *)(uintptr_t)s->temp_guide.ptr : NULL,
      .prev_hist = s->temp_valid ? (const uint16_t *)(uintptr_t)s->temp_hist[cur_i ^ 1u].ptr : NULL,
      .cur_out = d->output,
      .save_out = (BsCamVec4 *)(uintptr_t)s->temp_out.ptr,
      .cur_hist = (uint16_t *)(uintptr_t)s->temp_hist[cur_i].ptr,
      .width = d->width, .height = d->height,
      .draw_count = d->count, .prev_draw_count = s->temp_draws_n,
      .min_alpha = min_alpha, .gamma = gamma,
    };
    unsigned gx = (d->width + 15u) / 16u, gy = (d->height + 15u) / 16u;
    void *args[] = {&tp};
    CUDA(cuLaunchKernel(g_wf.temporal_accum, gx, gy, 1, 16, 16, 1, 0, gpu.trace, args, NULL));
    CUDA(cuMemcpyAsync(s->temp_guide.ptr, (CUdeviceptr)(uintptr_t)d->guide,
                       pixels * sizeof(RtGuide), gpu.trace));
    s->temp_valid = true;
  }
  if ((use_temp || use_restir) && d->draws && d->count) {
    if (!reserve(r, &s->temp_draws, (size_t)d->count * sizeof(RtDraw))) return false;
    CUDA(cuMemcpyAsync(s->temp_draws.ptr, (CUdeviceptr)(uintptr_t)d->draws,
                       (size_t)d->count * sizeof(RtDraw), gpu.trace));
    s->temp_draws_n = d->count;
    s->temp_cam = d->camera;
  }
  if (use_restir) s->restir_valid = true;
  if (use_guide) s->guide_valid = true;
  s->temp_hist_idx ^= 1u;
  ++s->temp_frame_seq;
  return true;
}
