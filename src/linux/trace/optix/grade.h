// Host orchestration for opt-in CUDA post-OIDN HDR upscale, bloom/glow,
// aperture diffraction blades, AgX/OCIO develop, and sRGB+grain+dither -> BGRA8
// (BLOODSHOT_OPTIX_GPU_GRADE=1). Included inside driver.h.
#pragma once
#include <float.h>
#include "../../../gpu/color_transfer_abi.h"

static const unsigned char grade_program[] = {
#embed <grade.fatbin>
};

typedef struct {
  CUmodule mod;
  CUfunction up_h, up_v;
  CUfunction glow_ext, gauss_h, gauss_v;
  CUfunction bk_ext, bk_red, bk_exp;
  CUfunction ap_ext, ap_blades;
  CUfunction develop;
} GradeKernels;

static GradeKernels g_grade;

static void discard_grade(void) {
  if (g_grade.mod) cuModuleUnload(g_grade.mod);
  g_grade = (GradeKernels){0};
}

static bool grade_load(Request *r) {
  if (g_grade.mod) return true;
  if (!gpu.context && !initialize(r)) return false;
  CUDA(cuModuleLoadData(&g_grade.mod, grade_program));
  CUDA(cuModuleGetFunction(&g_grade.up_h, g_grade.mod, "grade_up_h"));
  CUDA(cuModuleGetFunction(&g_grade.up_v, g_grade.mod, "grade_up_v"));
  CUDA(cuModuleGetFunction(&g_grade.glow_ext, g_grade.mod, "grade_glow_extract"));
  CUDA(cuModuleGetFunction(&g_grade.gauss_h, g_grade.mod, "grade_gauss_h"));
  CUDA(cuModuleGetFunction(&g_grade.gauss_v, g_grade.mod, "grade_gauss_v"));
  CUDA(cuModuleGetFunction(&g_grade.bk_ext, g_grade.mod, "grade_bk_extract"));
  CUDA(cuModuleGetFunction(&g_grade.bk_red, g_grade.mod, "grade_bk_reduce"));
  CUDA(cuModuleGetFunction(&g_grade.bk_exp, g_grade.mod, "grade_bk_expand"));
  CUDA(cuModuleGetFunction(&g_grade.ap_ext, g_grade.mod, "grade_ap_extract"));
  CUDA(cuModuleGetFunction(&g_grade.ap_blades, g_grade.mod, "grade_ap_blades"));
  CUDA(cuModuleGetFunction(&g_grade.develop, g_grade.mod, "grade_develop_bgra"));
  return true;
}

static void grade_hal_knee(float raw, float *out_th, float *out_k) {
  float v = isfinite(raw) ? fminf(BS_CINEMA_THRESHOLD_MAX, fmaxf(0.f, raw)) : 0.f;
  float base = v <= 1.f ? bs_srgb_to_lin(v) : v;
  float u = fminf(1.f, fmaxf(0.f, (v - 0.65f) / (1.25f - 0.65f)));
  float t = u * u * (3.f - 2.f * u);
  float kf = 0.5f + (0.08f - 0.5f) * t;
  float knee = fmaxf(base * kf, 1.0e-4f);
  *out_th = fmaxf(base + knee * t, 1.0e-6f);
  *out_k = knee;
}

static bool grade_run_gauss(Request *r, Resident *s, CUdeviceptr img, CUdeviceptr tmp,
                            uint32_t w, uint32_t h, float sigma) {
  if (!(sigma > 0.f) || !isfinite(sigma) || !w || !h) return true;
  float k[334], total = 0.f;
  int rad = (int)ceilf(fminf(333.f, 3.f * sigma));
  if (rad < 0) rad = 0;
  if (rad > 333) rad = 333;
  for (int j = 0; j <= rad; ++j) {
    float q = (float)j / sigma;
    k[j] = expf(-0.5f * q * q);
    total += k[j] * (j ? 2.f : 1.f);
  }
  for (int j = 0; j <= rad; ++j) k[j] /= total;
  if (!upload_named(r, &s->grade_kern, k, (size_t)(rad + 1) * sizeof(float), gpu.trace)) return false;
  const float *dk = (const float *)(uintptr_t)s->grade_kern.ptr;
  unsigned gx = (w + 15u) / 16u, gy = (h + 15u) / 16u;
  BsCamVec4 *p_img = (BsCamVec4 *)(uintptr_t)img, *p_tmp = (BsCamVec4 *)(uintptr_t)tmp;
  void *ah[] = {&p_img, &p_tmp, &dk, &w, &h, &rad};
  CUDA(cuLaunchKernel(g_grade.gauss_h, gx, gy, 1, 16, 16, 1, 0, gpu.trace, ah, NULL));
  void *av[] = {&p_tmp, &p_img, &dk, &w, &h, &rad};
  CUDA(cuLaunchKernel(g_grade.gauss_v, gx, gy, 1, 16, 16, 1, 0, gpu.trace, av, NULL));
  return true;
}

static bool grade_populate_pair(uintptr_t a, size_t ab, uintptr_t b, size_t bb) {
  static uintptr_t last[2];
  static size_t last_sz[2];
  if (last[0] == a && last[1] == b && last_sz[0] == ab && last_sz[1] == bb) return false;
  if (a) populate((void *)a, ab);
  if (b) populate((void *)b, bb);
  last[0] = a; last[1] = b; last_sz[0] = ab; last_sz[1] = bb;
  return true;
}

int pt_optix_upscale(uint64_t abi, const RtUpscaleJob *job, char *message, size_t capacity) {
  if (abi != BS_OPTIX_ABI || !job || !job->src || !job->dst ||
      !job->sw || !job->sh || !job->dw || !job->dh) return 0;
  if (message && capacity) message[0] = 0;
  Request request = {.message = message, .capacity = capacity, .stamp = pt_timer()};
  Request *r = &request;
  bool ok = false;
  pthread_mutex_lock(&lock);
  if (push_context(r)) {
    CUcontext previous;
    if (grade_load(r) && gpu.direct) {
      Resident *s = &gpu.scene;
      grade_populate_pair((uintptr_t)job->src, (size_t)job->sw * job->sh * sizeof(BsCamVec4),
                          (uintptr_t)job->dst, (size_t)job->dw * job->dh * sizeof(BsCamVec4));
      size_t tmp_bytes = (size_t)job->dw * job->sh * sizeof(BsCamVec4);
      if (reserve(r, &s->grade_up_tmp, tmp_bytes)) {
        const BsCamVec4 *src = job->src;
        BsCamVec4 *tmp = (BsCamVec4 *)(uintptr_t)s->grade_up_tmp.ptr;
        BsCamVec4 *dst = job->dst;
        uint32_t sw = job->sw, sh = job->sh, dw = job->dw, dh = job->dh, zw = job->zero_w;
        void *ah[] = {&src, &tmp, &sw, &sh, &dw};
        void *av[] = {&tmp, &dst, &dw, &sh, &dh, &zw};
        ok = cuda_ok(r, cuLaunchKernel(g_grade.up_h, (dw + 15u) / 16u, (sh + 15u) / 16u, 1,
                                       16, 16, 1, 0, gpu.trace, ah, NULL), "grade_up_h") &&
             cuda_ok(r, cuLaunchKernel(g_grade.up_v, (dw + 15u) / 16u, (dh + 15u) / 16u, 1,
                                       16, 16, 1, 0, gpu.trace, av, NULL), "grade_up_v") &&
             cuda_ok(r, cuStreamSynchronize(gpu.trace), "sync(upscale)");
      }
      pt_elapsed(&r->stamp, "gpu_upscale");
    }
    CUresult pop = cuCtxPopCurrent(&previous);
    if (ok) ok = cuda_ok(r, pop, "restore CUDA context");
  }
  pthread_mutex_unlock(&lock);
  return ok ? 1 : 0;
}

int pt_optix_grade(uint64_t abi, const RtGradeJob *job, char *message, size_t capacity) {
  if (abi != BS_OPTIX_ABI || !job || !job->src || !job->bgra ||
      !job->width || !job->height || job->stellar) return 0;
  if (message && capacity) message[0] = 0;
  Request request = {.message = message, .capacity = capacity, .stamp = pt_timer()};
  Request *r = &request;
  bool ok = false;
  pthread_mutex_lock(&lock);
  if (push_context(r)) {
    CUcontext previous;
    if (grade_load(r) && gpu.direct) {
      Resident *s = &gpu.scene;
      const float *g = job->g;
      uint32_t w = job->width, h = job->height;
      const BsCamVec4 *d_src = job->src;
      const BsCamVec4 *d_light = NULL, *d_tail = NULL, *d_ap = NULL;
      uint32_t lw = 0u, lh = 0u;
      ok = true;
      // 1. Bloom / Glow
      if (g[BS_CINEMA_BLOOM] > 0.f || g[BS_CINEMA_HALATION] > 0.f) {
        float g0 = isfinite(g[BS_CINEMA_THRESHOLD]) ? g[BS_CINEMA_THRESHOLD] : (g[BS_CINEMA_THRESHOLD] > 0.f ? FLT_MAX : 0.f);
        bool hdr = g0 > 1.f;
        float th = hdr ? g0 : bs_srgb_to_lin(fminf(1.f, fmaxf(0.f, g0)));
        float k = fmaxf(1.e-4f, th * (hdr ? 0.08f : 0.5f));
        if (hdr) th += k;
        uint32_t valid_th = (isfinite(th) && isfinite(k) && isfinite(4.f * k)) ? 1u : 0u;
        uint32_t sep_hal = (isfinite(g[BS_CINEMA_HAL_THRESHOLD]) && g[BS_CINEMA_HAL_THRESHOLD] > 0.f) ? 1u : 0u;
        float hth = 0.f, hk = 0.f;
        if (sep_hal) grade_hal_knee(g[BS_CINEMA_HAL_THRESHOLD], &hth, &hk);
        if (g[BS_CINEMA_PYRAMID] >= 1.f) {
          uint32_t sws[7], shs[7];
          size_t offs[7], total = 0;
          sws[0] = (w + 1u) / 2u; shs[0] = (h + 1u) / 2u;
          float rdep = fminf(6.f, fmaxf(1.f, log2f(fmaxf(2.f, g[BS_CINEMA_SIGMA]))));
          float hs = isfinite(g[BS_CINEMA_HAL_SPREAD]) ? fminf(1.f, fmaxf(0.f, g[BS_CINEMA_HAL_SPREAD])) : 0.f;
          float hdep = hs > 0.f ? fminf(6.f, fmaxf(1.f, log2f(fmaxf(2.f, g[BS_CINEMA_SIGMA] * (1.f + 3.f * hs))))) : rdep;
          float depth = fmaxf(rdep, hdep);
          float stretch = fminf(6.f, fmaxf(0.f, g[BS_CINEMA_PYRAMID] - 1.f));
          int top = 0;
          offs[0] = 0; total = (size_t)sws[0] * shs[0];
          while ((float)top < depth && (sws[top] > 1u || shs[top] > 1u)) {
            ++top;
            sws[top] = (sws[top - 1] + 1u) / 2u;
            shs[top] = (shs[top - 1] + 1u) / 2u;
            offs[top] = total;
            total += (size_t)sws[top] * shs[top];
          }
          ok = reserve(r, &s->grade_glow, total * sizeof(BsCamVec4));
          if (ok) {
            BsCamVec4 *lv0 = (BsCamVec4 *)(uintptr_t)s->grade_glow.ptr;
            void *ae[] = {&d_src, &lv0, &w, &h, &sws[0], &shs[0], &th, &k, &hth, &hk, &valid_th, &sep_hal};
            ok = cuda_ok(r, cuLaunchKernel(g_grade.bk_ext, (sws[0] + 15u) / 16u, (shs[0] + 15u) / 16u, 1,
                                           16, 16, 1, 0, gpu.trace, ae, NULL), "bk_ext");
            for (int i = 0; ok && i < top; ++i) {
              const BsCamVec4 *ps = lv0 + offs[i];
              BsCamVec4 *pd = lv0 + offs[i + 1];
              void *ar[] = {&ps, &pd, &sws[i], &shs[i], &sws[i + 1], &shs[i + 1]};
              ok = cuda_ok(r, cuLaunchKernel(g_grade.bk_red, (sws[i + 1] + 15u) / 16u, (shs[i + 1] + 15u) / 16u, 1,
                                             16, 16, 1, 0, gpu.trace, ar, NULL), "bk_red");
            }
            for (int i = top; ok && i-- > 0;) {
              float rw = fminf(1.f, fmaxf(0.f, rdep - (float)i));
              float hw = hs > 0.f ? fminf(1.f, fmaxf(0.f, hdep - (float)i)) : rw;
              float krgb = rw * 0.71f, ka = hw * (hs > 0.f ? (0.94f + 0.035f * hs) : 0.94f);
              const BsCamVec4 *ps = lv0 + offs[i + 1];
              BsCamVec4 *pd = lv0 + offs[i];
              void *ax[] = {&ps, &pd, &sws[i + 1], &shs[i + 1], &sws[i], &shs[i], &krgb, &ka, &stretch};
              ok = cuda_ok(r, cuLaunchKernel(g_grade.bk_exp, (sws[i] + 15u) / 16u, (shs[i] + 15u) / 16u, 1,
                                             16, 16, 1, 0, gpu.trace, ax, NULL), "bk_exp");
            }
            d_light = lv0; lw = sws[0]; lh = shs[0];
          }
        } else {
          lw = w / 4u + (w % 4u != 0u);
          lh = h / 4u + (h % 4u != 0u);
          size_t n = (size_t)lw * lh;
          ok = reserve(r, &s->grade_glow, 3ull * n * sizeof(BsCamVec4));
          if (ok) {
            CUdeviceptr p_lt = s->grade_glow.ptr;
            CUdeviceptr p_tl = p_lt + n * sizeof(BsCamVec4);
            CUdeviceptr p_tm = p_tl + n * sizeof(BsCamVec4);
            BsCamVec4 *lt = (BsCamVec4 *)(uintptr_t)p_lt;
            void *ag[] = {&d_src, &lt, &w, &h, &lw, &lh, &th, &k, &hth, &hk, &valid_th, &sep_hal};
            ok = cuda_ok(r, cuLaunchKernel(g_grade.glow_ext, (lw + 15u) / 16u, (lh + 15u) / 16u, 1,
                                           16, 16, 1, 0, gpu.trace, ag, NULL), "glow_ext");
            float sigma = fminf(64.f, fmaxf(0.8f, g[BS_CINEMA_SIGMA] * 0.25f));
            if (ok) ok = grade_run_gauss(r, s, p_lt, p_tm, lw, lh, sigma);
            if (ok) ok = cuda_ok(r, cuMemcpyAsync(p_tl, p_lt, n * sizeof(BsCamVec4), gpu.trace), "copy tail");
            float hs = isfinite(g[BS_CINEMA_HAL_SPREAD]) ? fminf(1.f, fmaxf(0.f, g[BS_CINEMA_HAL_SPREAD])) : 0.f;
            float tsig = hs > 0.f ? fminf(sigma * 1.7320508f * (1.f + hs), 128.f) : sigma * 1.7320508f;
            if (ok) ok = grade_run_gauss(r, s, p_tl, p_tm, lw, lh, tsig);
            d_light = (const BsCamVec4 *)(uintptr_t)p_lt;
            d_tail = (const BsCamVec4 *)(uintptr_t)p_tl;
          }
        }
      }
      // 2. Aperture diffraction check & blades (when active and any pixel > 4.0)
      RtGradeStop stop = {0};
      float star = g[BS_CINEMA_STAR] >= 0.f ? fminf(BS_CINEMA_STAR_MAX, g[BS_CINEMA_STAR]) : fmaxf(0.f, g[BS_CINEMA_BLOOM]);
      if (ok && (g[BS_CINEMA_PYRAMID] >= 1.f || star > 0.f) &&
          (star > 0.f || g[BS_CINEMA_VEIL] > 0.f || g[BS_CINEMA_COATING] > 0.f)) {
        uint32_t aw = (w + 1u) / 2u, ah = (h + 1u) / 2u;
        size_t an = (size_t)aw * ah;
        ok = reserve(r, &s->grade_ap, 2ull * an * sizeof(BsCamVec4)) &&
             reserve(r, &s->grade_stats, 5ull * sizeof(double));
        if (ok) {
          CUDA(cuMemsetD32Async(s->grade_stats.ptr, 0u, 10u, gpu.trace));
          BsCamVec4 *a0 = (BsCamVec4 *)(uintptr_t)s->grade_ap.ptr;
          BsCamVec4 *a1 = a0 + an;
          double *st_d = (double *)(uintptr_t)s->grade_stats.ptr;
          void *aa[] = {&d_src, &a0, &st_d, &w, &h, &aw, &ah};
          ok = cuda_ok(r, cuLaunchKernel(g_grade.ap_ext, (aw + 15u) / 16u, (ah + 15u) / 16u, 1,
                                         16, 16, 1, 0, gpu.trace, aa, NULL), "ap_ext") &&
               cuda_ok(r, cuStreamSynchronize(gpu.trace), "sync(ap_ext)");
          double hs_arr[5] = {0};
          if (ok) ok = cuda_ok(r, cuMemcpyDtoH(hs_arr, s->grade_stats.ptr, sizeof hs_arr), "read ap_stats");
          if (ok && hs_arr[0] > 0.0) {
            float rad = fmaxf(4.f, 42.f * (float)ah / 540.f);
            float stretch = fminf(6.f, fmaxf(0.f, g[BS_CINEMA_PYRAMID] - 1.f));
            BsCamVec4 *cur = a0, *nxt = a1;
            for (float d = 1.f; ok && d < 4.f * rad; d *= 3.f) {
              float bl = expf(-d / rad), cy = expf(-d / (rad * (2.f + stretch)));
              void *ab[] = {&cur, &nxt, &aw, &ah, &d, &bl, &cy};
              ok = cuda_ok(r, cuLaunchKernel(g_grade.ap_blades, (aw + 15u) / 16u, (ah + 15u) / 16u, 1,
                                             16, 16, 1, 0, gpu.trace, ab, NULL), "ap_blades");
              BsCamVec4 *tmp = cur; cur = nxt; nxt = tmp;
            }
            d_ap = cur;
            stop.w = aw; stop.h = ah; stop.active = 1u; stop.scale = 1080.f / (float)h;
            double mx = hs_arr[1], my = hs_arr[2], m2 = hs_arr[3], tot = hs_arr[4];
            if (tot > 0.0 && isfinite(tot) && isfinite(mx) && isfinite(my) && isfinite(m2)) {
              mx /= tot; my /= tot;
              stop.cx = (float)mx; stop.cy = (float)my;
              float var = fmaxf(0.f, (float)(m2 / tot - mx * mx - my * my));
              float stock = fminf(1.f, fmaxf(0.f, g[BS_CINEMA_STOCK]));
              stop.flux = (float)tot * stop.scale * stop.scale;
              stop.rms = sqrtf(var) * stop.scale;
              float denom = (float)tot + (27.f + (2.6f - 27.f) * stock);
              stop.core = expf(-var / 83.f) * ((isfinite(denom) && denom > 0.f) ? (float)tot / denom : 1.f);
              stop.bundle = stock * (1.f - stop.core) * expf(-stop.flux / 31000.f);
            }
          }
        }
      }
      // 3. Develop + sRGB + grain + dither -> BGRA8 directly into host output!
      if (ok) {
        static uintptr_t last_bgra;
        static size_t last_bgra_sz;
        size_t bgra_bytes = (size_t)w * h * 4u;
        if (last_bgra != (uintptr_t)job->bgra || last_bgra_sz != bgra_bytes) {
          populate(job->bgra, bgra_bytes);
          last_bgra = (uintptr_t)job->bgra; last_bgra_sz = bgra_bytes;
        }
        RtGradeDevParams dp = {
          .src = d_src, .light = d_light, .tail = d_tail, .ap_spread = d_ap, .bgra = job->bgra,
          .w = w, .h = h, .lw = lw, .lh = lh, .seed = job->seed,
          .falloff = 1.f / sqrtf(1.f - fminf(BS_CINEMA_VIGNETTE_MAX, fmaxf(0.f, g[BS_CINEMA_VIGNETTE]))) - 1.f,
          .contrast = g[BS_CINEMA_CONTRAST] > 0.f
              ? fminf(BS_CINEMA_CONTRAST_MAX, fmaxf(BS_CINEMA_CONTRAST_MIN, g[BS_CINEMA_CONTRAST])) : 1.f,
          .stop = stop,
        };
        memcpy(dp.g, g, sizeof dp.g);
        void *ad[] = {&dp};
        ok = cuda_ok(r, cuLaunchKernel(g_grade.develop, (w + 15u) / 16u, (h + 15u) / 16u, 1,
                                       16, 16, 1, 0, gpu.trace, ad, NULL), "grade_develop_bgra") &&
             cuda_ok(r, cuStreamSynchronize(gpu.trace), "sync(grade)");
      }
      pt_elapsed(&r->stamp, "gpu_grade");
    }
    CUresult pop = cuCtxPopCurrent(&previous);
    if (ok) ok = cuda_ok(r, pop, "restore CUDA context");
  }
  pthread_mutex_unlock(&lock);
  return ok ? 1 : 0;
}

int pt_optix_oidn_pack(uint64_t abi, const RtOidnPackJob *job, char *message, size_t capacity) {
  if (abi != BS_OPTIX_ABI || !job || !job->output || !job->guide_raw || !job->dst_col ||
      !job->dst_alb || !job->dst_nrm || !job->saved_rgb || !job->w || !job->h) return 0;
  if (message && capacity) message[0] = 0;
  Request request = {.message = message, .capacity = capacity, .stamp = pt_timer()};
  Request *r = &request;
  bool ok = false;
  pthread_mutex_lock(&lock);
  if (push_context(r)) {
    CUcontext previous;
    if ((gpu.context || initialize(r)) && gpu.direct && gpu.oidn_pack_fn) {
      Resident *s = &gpu.scene;
      RtOidnPackJob djob = *job;
      ok = true;
      if (job->draw_count && job->emitter_flags) {
        ok = upload_named(r, &s->grade_kern, job->emitter_flags, job->draw_count, gpu.trace);
        if (ok) djob.emitter_flags = (const uint8_t *)(uintptr_t)s->grade_kern.ptr;
      }
      if (ok) {
        static uintptr_t last_saved;
        static size_t last_saved_sz;
        size_t sv_bytes = (size_t)job->w * job->h * sizeof(BsCamVec4);
        if (last_saved != (uintptr_t)job->saved_rgb || last_saved_sz != sv_bytes) {
          populate(job->saved_rgb, sv_bytes);
          last_saved = (uintptr_t)job->saved_rgb; last_saved_sz = sv_bytes;
        }
        void *args[] = {&djob};
        ok = cuda_ok(r, cuLaunchKernel(gpu.oidn_pack_fn, (job->w + 15u) / 16u, (job->h + 15u) / 16u, 1,
                                       16, 16, 1, 0, gpu.trace, args, NULL), "oidn_pack_gpu") &&
             cuda_ok(r, cuStreamSynchronize(gpu.trace), "sync(oidn_pack)");
      }
    }
    CUresult pop = cuCtxPopCurrent(&previous);
    if (ok) ok = cuda_ok(r, pop, "restore CUDA context");
  }
  pthread_mutex_unlock(&lock);
  return ok ? 1 : 0;
}

int pt_optix_oidn_unpack(uint64_t abi, const RtOidnUnpackJob *job, char *message, size_t capacity) {
  if (abi != BS_OPTIX_ABI || !job || !job->src_col || !job->saved_rgb || !job->output ||
      !job->w || !job->h) return 0;
  if (message && capacity) message[0] = 0;
  Request request = {.message = message, .capacity = capacity, .stamp = pt_timer()};
  Request *r = &request;
  bool ok = false;
  pthread_mutex_lock(&lock);
  if (push_context(r)) {
    CUcontext previous;
    if ((gpu.context || initialize(r)) && gpu.direct && gpu.oidn_unpack_fn) {
      if (job->resolved_out) {
        static uintptr_t last_res;
        static size_t last_res_sz;
        size_t rb = (size_t)job->w * job->h * 4u * sizeof(float);
        if (last_res != (uintptr_t)job->resolved_out || last_res_sz != rb) {
          populate(job->resolved_out, rb);
          last_res = (uintptr_t)job->resolved_out; last_res_sz = rb;
        }
      }
      RtOidnUnpackJob djob = *job;
      void *args[] = {&djob};
      ok = cuda_ok(r, cuLaunchKernel(gpu.oidn_unpack_fn, (job->w + 15u) / 16u, (job->h + 15u) / 16u, 1,
                                     16, 16, 1, 0, gpu.trace, args, NULL), "oidn_unpack_gpu") &&
           cuda_ok(r, cuStreamSynchronize(gpu.trace), "sync(oidn_unpack)");
    }
    CUresult pop = cuCtxPopCurrent(&previous);
    if (ok) ok = cuda_ok(r, pop, "restore CUDA context");
  }
  pthread_mutex_unlock(&lock);
  return ok ? 1 : 0;
}
