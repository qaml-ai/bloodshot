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
static uint32_t wf_restir_mode(void) {
  const char *s = getenv("BLOODSHOT_OPTIX_RESTIR");
  if (!s || !*s) return 0u;
  long v = strtol(s, NULL, 10);
  return (v >= 1 && v <= 2) ? (uint32_t)v : 0u;
}
static bool wf_restir_enabled(void) { return wf_restir_mode() != 0u; }
static uint32_t wf_restir_m(void) {
  const char *s = getenv("BLOODSHOT_OPTIX_RESTIR_M");
  if (s && *s) {
    long v = strtol(s, NULL, 10);
    if (v >= 4 && v <= 24) return (uint32_t)v;
  }
  return 8u;
}
static uint32_t wf_ris_m(void) {
  const char *s = getenv("BLOODSHOT_OPTIX_RIS");
  if (s && *s) {
    long v = strtol(s, NULL, 10);
    if (v >= 2 && v <= 16) return (uint32_t)v;
  }
  return 0u;
}
static uint32_t wf_pilot_spp(uint32_t spp) {
  const char *s = getenv("BLOODSHOT_OPTIX_PILOT_SPP");
  uint32_t def = spp >= 16u ? 8u : 4u;
  if (s && *s) {
    long v = strtol(s, NULL, 10);
    if (v >= 4 && v < (long)spp) return (uint32_t)v;
  }
  return def < spp ? def : 4u;
}
static bool wf_guide_enabled(void) { return wf_env_eq1("BLOODSHOT_OPTIX_GUIDE"); }
static bool wf_taau_enabled(void) { return wf_env_eq1("BLOODSHOT_OPTIX_TAAU"); }
static bool wf_adaptive_compact_enabled(void) { return wf_env_eq1("BLOODSHOT_OPTIX_ADAPTIVE_COMPACT"); }

// Detect hard camera cuts or draw-count changes so temporal reservoirs never smear across cuts.
static bool wf_is_camera_cut(const BsCamera *cur, const BsCamera *prev,
                             uint32_t cur_draws, uint32_t prev_draws) {
  if (cur_draws != prev_draws) return true;
  float fx0 = prev->target.x - prev->eye.x, fy0 = prev->target.y - prev->eye.y, fz0 = prev->target.z - prev->eye.z;
  float fx1 = cur->target.x - cur->eye.x, fy1 = cur->target.y - cur->eye.y, fz1 = cur->target.z - cur->eye.z;
  float l0 = sqrtf(fx0 * fx0 + fy0 * fy0 + fz0 * fz0);
  float l1 = sqrtf(fx1 * fx1 + fy1 * fy1 + fz1 * fz1);
  if (l0 > 1.e-6f && l1 > 1.e-6f) {
    float cos_a = (fx0 * fx1 + fy0 * fy1 + fz0 * fz1) / (l0 * l1);
    if (cos_a < 0.85f) return true;
  }
  float slope_ref = fmaxf(fmaxf(cur->eye.w, prev->eye.w), 1.e-4f);
  if (fabsf(cur->eye.w - prev->eye.w) > 0.22f * slope_ref) return true;
  float dex = cur->eye.x - prev->eye.x, dey = cur->eye.y - prev->eye.y, dez = cur->eye.z - prev->eye.z;
  float eye_jump = sqrtf(dex * dex + dey * dey + dez * dez);
  float scale_ref = fmaxf(1.f, fmaxf(cur->target.w, prev->target.w));
  if (eye_jump > 0.45f * scale_ref) return true;
  float bdiff = cur->bank.x - prev->bank.x;
  bdiff -= 360.f * roundf(bdiff / 360.f);
  if (fabsf(bdiff) > 25.f) return true;
  return false;
}

static bool wf_tick_in_cut_list(float tick) {
  const char *s = getenv("BLOODSHOT_OPTIX_RESTIR_CUTS");
  if (!s || !*s) return false;
  long want = lroundf(tick);
  const char *p = s;
  while (*p) {
    while (*p == ',' || *p == ' ' || *p == '\t') ++p;
    if (!*p) break;
    char *end = NULL;
    long v = strtol(p, &end, 10);
    if (end == p) break;
    if (v == want) return true;
    p = end;
  }
  return false;
}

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
  bool cut = false;
  if (compat && (s->temp_valid || s->restir_valid || s->guide_valid)) {
    if (wf_is_camera_cut(&d->camera, &s->temp_cam, d->count, s->temp_draws_n) ||
        wf_tick_in_cut_list(d->camera.temporal.x)) {
      cut = true;
    } else if (s->temp_has_tick && !wf_env_eq1("BLOODSHOT_OPTIX_RESTIR_ALLOW_STRIDE")) {
      float dt = d->camera.temporal.x - s->temp_prev_tick;
      // Reset temporal history on non-contiguous frame jumps (e.g. strided workers or reverse seeks),
      // while allowing consecutive ticks (dt == 1) and static-tick scenes (dt == 0).
      if (dt != 1.f && dt != 0.f) cut = true;
    }
  }
  if (!compat || cut) {
    s->temp_valid = false;
    s->restir_valid = false;
    s->guide_valid = false;
    if (!compat) {
      s->temp_frame_seq = 0u;
      s->temp_has_tick = false;
      s->temp_w = d->width;
      s->temp_h = d->height;
      s->temp_bank_id = f->bank_id;
      s->temp_bank_ver = f->bank_version;
    }
  }
  size_t pixels = (size_t)d->width * d->height;
  if (use_restir) {
    size_t rbytes = pixels * sizeof(WfReservoir);
    if (!reserve(r, &s->restir_buf[0], rbytes) || !reserve(r, &s->restir_buf[1], rbytes))
      return false;
    uint32_t cur_i = s->temp_hist_idx & 1u;
    // Clear current reservoir buffer so sky/emitter/disoccluded pixels never retain stale entries.
    CUDA(cuMemsetD32Async(s->restir_buf[cur_i].ptr, 0u, (size_t)(rbytes / 4u), gpu.trace));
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

static bool wf_temporal_finish(Request *r, const RtLaunch *d, float raw_tick, bool use_restir, bool use_guide) {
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
  s->temp_prev_tick = raw_tick;
  s->temp_has_tick = true;
  s->temp_hist_idx ^= 1u;
  ++s->temp_frame_seq;
  return true;
}
