// Opt-in OpenImageDenoise (OIDN 2.x) denoiser for Linux (BLOODSHOT_DENOISE=oidn).
// Dynamically loaded via dlopen with zero link-time dependency on OIDN or CUDA.
// Prefers CUDA on NVIDIA GPUs (20x+ faster on GB10) and falls back cleanly to CPU.
#define _POSIX_C_SOURCE 200809L
#include "transport.h"
#include "maps.h"
#include "medium.h"
#include "timing.h"
#include "../rows.h"
#include <dlfcn.h>
#include <limits.h>
#include <math.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#pragma GCC visibility push(hidden)

typedef struct OIDNDeviceImpl *OidnDevice;
typedef struct OIDNBufferImpl *OidnBuffer;
typedef struct OIDNFilterImpl *OidnFilter;

enum {
  BS_OIDN_DEVICE_CPU = 1,
  BS_OIDN_DEVICE_CUDA = 3,
  BS_OIDN_ERROR_NONE = 0,
  BS_OIDN_ERROR_INVALID_ARGUMENT = 2,
  BS_OIDN_FORMAT_FLOAT3 = 3,
  BS_OIDN_FORMAT_HALF3 = 259,
  BS_OIDN_QUALITY_FAST = 4,
  BS_OIDN_QUALITY_BALANCED = 5,
  BS_OIDN_QUALITY_HIGH = 6,
  BS_OIDN_STORAGE_MANAGED = 3,
  BS_OIDN_HALF_PIXEL_BYTES = 8,
  BS_OIDN_FLOAT_PIXEL_BYTES = 16,
};

typedef enum { BS_OIDN_AUX_PREFILTER = 0, BS_OIDN_AUX_CLEAN = 1, BS_OIDN_AUX_NOISY = 2 } BsOidnAuxMode;
typedef enum { BS_OIDN_DEV_AUTO = 0, BS_OIDN_DEV_CUDA = 1, BS_OIDN_DEV_CPU = 2 } BsOidnDevPref;

typedef struct {
  bool ready, is_cuda, use_managed, buf_f32, bound;
  BsOidnAuxMode aux_mode;
  int version, quality;
  void *lib;
  OidnDevice dev;
  OidnFilter filter, albedo_filter, normal_filter;
  OidnBuffer oidn_buf[3]; // color, albedo, normal
  void *host_buf[3];      // staging for non-managed CUDA; NULL on CPU or unified managed memory
  V4 *saved_rgb;          // xyz = bypassed pre-OIDN RGB (x < 0 when filtered), w = variance
  size_t buf_bytes, saved_cap;
  uint32_t w, h;
  bool (*is_cuda_supported)(int);
  OidnDevice (*new_device)(int);
  void (*release_device)(OidnDevice);
  void (*commit_device)(OidnDevice);
  int (*get_device_error)(OidnDevice, const char **);
  int (*get_device_int)(OidnDevice, const char *);
  bool (*get_device_bool)(OidnDevice, const char *);
  OidnBuffer (*new_buffer)(OidnDevice, size_t);
  OidnBuffer (*new_buffer_storage)(OidnDevice, size_t, int);
  void (*release_buffer)(OidnBuffer);
  void *(*get_buffer_data)(OidnBuffer);
  void (*write_buffer)(OidnBuffer, size_t, size_t, const void *);
  void (*read_buffer)(OidnBuffer, size_t, size_t, void *);
  OidnFilter (*new_filter)(OidnDevice, const char *);
  void (*release_filter)(OidnFilter);
  void (*set_filter_image)(OidnFilter, const char *, OidnBuffer, int, size_t, size_t, size_t, size_t, size_t);
  void (*set_filter_bool)(OidnFilter, const char *, bool);
  void (*set_filter_int)(OidnFilter, const char *, int);
  void (*commit_filter)(OidnFilter);
  void (*execute_filter)(OidnFilter);
} BsOidnState;

static pthread_mutex_t g_oidn_lock = PTHREAD_MUTEX_INITIALIZER;
static BsOidnState g_oidn;
static _Thread_local char g_oidn_err[512];

bool pt_oidn_enabled(void) {
  const char *v = getenv("BLOODSHOT_DENOISE");
  return v && strcmp(v, "oidn") == 0;
}

static BsOidnAuxMode oidn_aux_env(bool mist) {
  const char *v = getenv("BLOODSHOT_DENOISE_AUX");
  if (!v || !v[0] || strcmp(v, "auto") == 0) return mist ? BS_OIDN_AUX_PREFILTER : BS_OIDN_AUX_CLEAN;
  if (strcmp(v, "prefilter") == 0) return BS_OIDN_AUX_PREFILTER;
  return strcmp(v, "noisy") == 0 ? BS_OIDN_AUX_NOISY : BS_OIDN_AUX_CLEAN;
}

static const char *oidn_aux_name(BsOidnAuxMode m) {
  return m == BS_OIDN_AUX_CLEAN ? "clean" : (m == BS_OIDN_AUX_NOISY ? "noisy" : "prefilter");
}

static bool oidn_f32_env(void) {
  const char *v = getenv("BLOODSHOT_DENOISE_F32");
  return v && strcmp(v, "1") == 0;
}

static bool oidn_gpu_pack_enabled(void) {
  const char *v = getenv("BLOODSHOT_OPTIX_GPU_OIDN");
  return !v || strcmp(v, "0") != 0;
}

static int oidn_quality_env(void) {
  const char *v = getenv("BLOODSHOT_DENOISE_QUALITY");
  if (v && strcmp(v, "balanced") == 0) return BS_OIDN_QUALITY_BALANCED;
  if (v && strcmp(v, "fast") == 0) return BS_OIDN_QUALITY_FAST;
  return BS_OIDN_QUALITY_HIGH;
}

static int oidn_aux_quality(int q) { return q > BS_OIDN_QUALITY_FAST ? q - 1 : BS_OIDN_QUALITY_FAST; }

static const char *oidn_quality_name(int q) {
  if (q == BS_OIDN_QUALITY_FAST) return "fast";
  if (q == BS_OIDN_QUALITY_BALANCED) return "balanced";
  return q == BS_OIDN_QUALITY_HIGH ? "high" : "default";
}

static BsOidnDevPref oidn_dev_pref_env(void) {
  const char *v = getenv("BLOODSHOT_OIDN_DEVICE");
  if (v && strcmp(v, "cuda") == 0) return BS_OIDN_DEV_CUDA;
  if (v && strcmp(v, "cpu") == 0) return BS_OIDN_DEV_CPU;
  return BS_OIDN_DEV_AUTO;
}

static bool oidn_check_err(const char *what) {
  const char *msg = NULL;
  int code = g_oidn.get_device_error(g_oidn.dev, &msg);
  if (code == BS_OIDN_ERROR_NONE) return true;
  snprintf(g_oidn_err, sizeof g_oidn_err, "BLOODSHOT_DENOISE=oidn %s failed (code %d): %s",
           what, code, msg ? msg : "unknown error");
  return false;
}

static bool oidn_set_quality(OidnFilter f, int quality) {
  if (!g_oidn.set_filter_int || !f || (g_oidn.version > 0 && g_oidn.version < 20100)) return true;
  g_oidn.set_filter_int(f, "quality", quality);
  const char *msg = NULL;
  int code = g_oidn.get_device_error(g_oidn.dev, &msg);
  if (code == BS_OIDN_ERROR_NONE || code == BS_OIDN_ERROR_INVALID_ARGUMENT) return true;
  snprintf(g_oidn_err, sizeof g_oidn_err, "BLOODSHOT_DENOISE=oidn oidnSetFilterInt(quality) failed (code %d): %s",
           code, msg ? msg : "unknown error");
  return false;
}

static void oidn_release_bufs(void) {
  for (int i = 0; i < 3; ++i) {
    if (g_oidn.release_buffer && g_oidn.oidn_buf[i]) g_oidn.release_buffer(g_oidn.oidn_buf[i]);
    g_oidn.oidn_buf[i] = NULL;
    free(g_oidn.host_buf[i]);
    g_oidn.host_buf[i] = NULL;
  }
  free(g_oidn.saved_rgb);
  g_oidn.saved_rgb = NULL;
  g_oidn.buf_bytes = g_oidn.saved_cap = 0u;
  g_oidn.w = g_oidn.h = 0u;
  g_oidn.bound = false;
}

static void oidn_teardown_device(void) {
  oidn_release_bufs();
  OidnFilter fs[3] = { g_oidn.albedo_filter, g_oidn.normal_filter, g_oidn.filter };
  for (int i = 0; i < 3; ++i) if (g_oidn.release_filter && fs[i]) g_oidn.release_filter(fs[i]);
  g_oidn.albedo_filter = g_oidn.normal_filter = g_oidn.filter = NULL;
  if (g_oidn.release_device && g_oidn.dev) g_oidn.release_device(g_oidn.dev);
  g_oidn.dev = NULL;
  g_oidn.ready = false;
  g_oidn.is_cuda = false;
}

static bool oidn_new_rt_filter(OidnFilter *slot, bool hdr, int quality, const char *label) {
  if (*slot) return true;
  OidnFilter f = g_oidn.new_filter(g_oidn.dev, "RT");
  if (!oidn_check_err(label) || !f) {
    if (!g_oidn_err[0])
      snprintf(g_oidn_err, sizeof g_oidn_err, "BLOODSHOT_DENOISE=oidn: oidnNewFilter(RT) returned NULL");
    return false;
  }
  g_oidn.set_filter_bool(f, "hdr", hdr);
  if (!oidn_check_err("oidnSetFilterBool(hdr)") || !oidn_set_quality(f, quality)) {
    g_oidn.release_filter(f);
    return false;
  }
  *slot = f;
  return true;
}

static bool oidn_ensure_prefilters(int aux_q) {
  return oidn_new_rt_filter(&g_oidn.albedo_filter, false, aux_q, "oidnNewFilter(RT/albedo)") &&
         oidn_new_rt_filter(&g_oidn.normal_filter, false, aux_q, "oidnNewFilter(RT/normal)");
}

static void *oidn_open_so(void) {
  const char *env = getenv("BLOODSHOT_OIDN_LIB");
  if (env && env[0] != '\0') {
    void *lib = dlopen(env, RTLD_NOW | RTLD_LOCAL);
    if (!lib) {
      const char *dl = dlerror();
      snprintf(g_oidn_err, sizeof g_oidn_err,
               "BLOODSHOT_DENOISE=oidn failed to load BLOODSHOT_OIDN_LIB='%s': %s",
               env, dl ? dl : "dlopen failed");
    }
    return lib;
  }
  char home_buf[3][4096];
  const char *paths[9];
  size_t n_paths = 0;
  const char *home = getenv("HOME");
  if (home && home[0] != '\0') {
    static const char *const rel[3] = {
      "oidn/lib/libOpenImageDenoise.so.2",
      "oidn/lib/libOpenImageDenoise.so",
      "oidn-2.5.1/lib/libOpenImageDenoise.so.2",
    };
    for (int i = 0; i < 3; ++i) {
      int n = snprintf(home_buf[i], sizeof home_buf[i], "%s/.local/opt/%s", home, rel[i]);
      if (n > 0 && (size_t)n < sizeof home_buf[i]) paths[n_paths++] = home_buf[i];
    }
  }
  paths[n_paths++] = "/usr/local/lib/libOpenImageDenoise.so.2";
  paths[n_paths++] = "/usr/lib/aarch64-linux-gnu/libOpenImageDenoise.so.2";
  paths[n_paths++] = "/usr/lib/x86_64-linux-gnu/libOpenImageDenoise.so.2";
  paths[n_paths++] = "libOpenImageDenoise.so.2";
  paths[n_paths++] = "libOpenImageDenoise.so";
  for (size_t i = 0; i < n_paths; ++i) {
    void *cand = dlopen(paths[i], RTLD_NOW | RTLD_LOCAL);
    if (cand) return cand;
  }
  snprintf(g_oidn_err, sizeof g_oidn_err,
           "BLOODSHOT_DENOISE=oidn could not find libOpenImageDenoise.so.2 "
           "(install OIDN under ~/.local/opt/oidn/lib or set BLOODSHOT_OIDN_LIB)");
  return NULL;
}

static bool oidn_load_lib(void) {
  if (g_oidn.lib) return true;
  void *lib = oidn_open_so();
  if (!lib) return false;
  const struct { void *dst; const char *name; bool req; } syms[] = {
    { &g_oidn.is_cuda_supported, "oidnIsCUDADeviceSupported", false },
    { &g_oidn.get_device_int, "oidnGetDeviceInt", false },
    { &g_oidn.get_device_bool, "oidnGetDeviceBool", false },
    { &g_oidn.set_filter_int, "oidnSetFilterInt", false },
    { &g_oidn.get_buffer_data, "oidnGetBufferData", false },
    { &g_oidn.new_buffer_storage, "oidnNewBufferWithStorage", false },
    { &g_oidn.new_device, "oidnNewDevice", true },
    { &g_oidn.release_device, "oidnReleaseDevice", true },
    { &g_oidn.commit_device, "oidnCommitDevice", true },
    { &g_oidn.get_device_error, "oidnGetDeviceError", true },
    { &g_oidn.new_buffer, "oidnNewBuffer", true },
    { &g_oidn.release_buffer, "oidnReleaseBuffer", true },
    { &g_oidn.write_buffer, "oidnWriteBuffer", true },
    { &g_oidn.read_buffer, "oidnReadBuffer", true },
    { &g_oidn.new_filter, "oidnNewFilter", true },
    { &g_oidn.release_filter, "oidnReleaseFilter", true },
    { &g_oidn.set_filter_image, "oidnSetFilterImage", true },
    { &g_oidn.set_filter_bool, "oidnSetFilterBool", true },
    { &g_oidn.commit_filter, "oidnCommitFilter", true },
    { &g_oidn.execute_filter, "oidnExecuteFilter", true },
  };
  for (size_t i = 0; i < sizeof(syms) / sizeof(syms[0]); ++i) {
    void *p = dlsym(lib, syms[i].name);
    if (!p && syms[i].req) {
      snprintf(g_oidn_err, sizeof g_oidn_err, "BLOODSHOT_DENOISE=oidn: missing required symbol '%s'", syms[i].name);
      g_oidn = (BsOidnState){0};
      dlclose(lib);
      return false;
    }
    memcpy(syms[i].dst, &p, sizeof(p));
  }
  g_oidn.lib = lib;
  return true;
}

static bool oidn_init_device(bool prefer_cuda, bool mist, int quality, BsOidnAuxMode aux_mode, bool f32) {
  BsOidnDevPref pref = oidn_dev_pref_env();
  const char *trace_env = getenv("BLOODSHOT_TRACE");
  bool trace_cpu = trace_env && strcmp(trace_env, "cpu") == 0;
  bool try_cuda = pref == BS_OIDN_DEV_CUDA || (pref == BS_OIDN_DEV_AUTO && (prefer_cuda || !trace_cpu));
  if (g_oidn.ready) {
    if ((pref == BS_OIDN_DEV_CPU && g_oidn.is_cuda) || (pref == BS_OIDN_DEV_CUDA && !g_oidn.is_cuda))
      oidn_teardown_device();
    else {
      if (aux_mode == BS_OIDN_AUX_PREFILTER && !oidn_ensure_prefilters(oidn_aux_quality(quality))) return false;
      return true;
    }
  }
  if (!oidn_load_lib()) return false;
  OidnDevice dev = NULL;
  bool is_cuda = false;
  if (try_cuda) {
    if (!g_oidn.is_cuda_supported || g_oidn.is_cuda_supported(0)) {
      dev = g_oidn.new_device(BS_OIDN_DEVICE_CUDA);
      if (dev) is_cuda = true;
      else if (pref == BS_OIDN_DEV_CUDA) {
        const char *msg = NULL;
        int code = g_oidn.get_device_error(NULL, &msg);
        snprintf(g_oidn_err, sizeof g_oidn_err,
                 "BLOODSHOT_DENOISE=oidn: failed to create CUDA device (code %d): %s",
                 code, msg ? msg : "CUDA device unavailable");
        return false;
      } else {
        (void)g_oidn.get_device_error(NULL, NULL);
      }
    } else if (pref == BS_OIDN_DEV_CUDA) {
      snprintf(g_oidn_err, sizeof g_oidn_err, "BLOODSHOT_DENOISE=oidn: CUDA device 0 is not supported by OIDN");
      return false;
    }
  }
  if (!dev) {
    dev = g_oidn.new_device(BS_OIDN_DEVICE_CPU);
    if (!dev) {
      const char *msg = NULL;
      int code = g_oidn.get_device_error(NULL, &msg);
      snprintf(g_oidn_err, sizeof g_oidn_err,
               "BLOODSHOT_DENOISE=oidn: failed to create CPU device (code %d): %s",
               code, msg ? msg : "unknown error");
      return false;
    }
  }
  g_oidn.dev = dev;
  g_oidn.is_cuda = is_cuda;
  g_oidn.commit_device(g_oidn.dev);
  if (!oidn_check_err("oidnCommitDevice")) { oidn_teardown_device(); return false; }
  g_oidn.version = g_oidn.get_device_int ? g_oidn.get_device_int(g_oidn.dev, "version") : 0;
  g_oidn.use_managed = is_cuda && g_oidn.get_device_bool && g_oidn.new_buffer_storage &&
                       g_oidn.get_buffer_data &&
                       g_oidn.get_device_bool(g_oidn.dev, "managedMemorySupported");
  if (!oidn_new_rt_filter(&g_oidn.filter, true, quality, "oidnNewFilter(RT)")) { oidn_teardown_device(); return false; }
  g_oidn.set_filter_bool(g_oidn.filter, "cleanAux", aux_mode != BS_OIDN_AUX_NOISY);
  if (!oidn_check_err("oidnSetFilterBool")) { oidn_teardown_device(); return false; }
  if (aux_mode == BS_OIDN_AUX_PREFILTER && !oidn_ensure_prefilters(oidn_aux_quality(quality))) {
    oidn_teardown_device(); return false;
  }
  g_oidn.aux_mode = aux_mode;
  g_oidn.quality = quality;
  g_oidn.buf_f32 = f32;
  g_oidn.ready = true;
  if (getenv("BLOODSHOT_GPU_INFO")) {
    int ver = g_oidn.version;
    fprintf(stderr, "trace: oidn initialized (%s, OIDN %d.%d.%d, aux=%s, f32=%d, quality=%s, mist=%d)\n",
            is_cuda ? "CUDA" : "CPU", ver / 10000, (ver / 100) % 100, ver % 100,
            oidn_aux_name(aux_mode), f32 ? 1 : 0,
            g_oidn.set_filter_int ? oidn_quality_name(quality) : "default", mist ? 1 : 0);
  }
  return true;
}

static bool oidn_ensure_bufs(uint32_t w, uint32_t h, bool f32, bool *rebound) {
  size_t px = f32 ? (size_t)BS_OIDN_FLOAT_PIXEL_BYTES : (size_t)BS_OIDN_HALF_PIXEL_BYTES;
  size_t n = (size_t)w * (size_t)h;
  size_t need = n * px;
  bool need_staging = (g_oidn.is_cuda && !g_oidn.use_managed) || !g_oidn.get_buffer_data;
  if (g_oidn.buf_f32 == f32 && g_oidn.buf_bytes >= need && g_oidn.saved_cap >= n &&
      g_oidn.oidn_buf[0] && g_oidn.oidn_buf[1] && g_oidn.oidn_buf[2] &&
      (!need_staging || (g_oidn.host_buf[0] && g_oidn.host_buf[1] && g_oidn.host_buf[2])))
    return true;
  oidn_release_bufs();
  g_oidn.saved_rgb = malloc(n * sizeof(V4));
  if (!g_oidn.saved_rgb) goto oom;
  for (int i = 0; i < 3; ++i) {
    g_oidn.oidn_buf[i] = g_oidn.use_managed
                             ? g_oidn.new_buffer_storage(g_oidn.dev, need, BS_OIDN_STORAGE_MANAGED)
                             : g_oidn.new_buffer(g_oidn.dev, need);
    if (!g_oidn.oidn_buf[i] || !oidn_check_err("oidnNewBuffer")) {
      if (!g_oidn_err[0]) snprintf(g_oidn_err, sizeof g_oidn_err, "BLOODSHOT_DENOISE=oidn: oidnNewBuffer failed");
      oidn_release_bufs();
      return false;
    }
    if (need_staging) {
      g_oidn.host_buf[i] = malloc(need);
      if (!g_oidn.host_buf[i]) goto oom;
    }
  }
  g_oidn.buf_f32 = f32;
  g_oidn.buf_bytes = need;
  g_oidn.saved_cap = n;
  *rebound = true;
  return true;
oom:
  oidn_release_bufs();
  snprintf(g_oidn_err, sizeof g_oidn_err, "BLOODSHOT_DENOISE=oidn: buffer allocation failed");
  return false;
}

static bool oidn_bind_inplace(OidnFilter f, const char *name, OidnBuffer buf, int fmt, uint32_t w, uint32_t h,
                              size_t px, int quality, const char *label) {
  if (!oidn_set_quality(f, quality)) return false;
  size_t row = (size_t)w * px;
  g_oidn.set_filter_image(f, name, buf, fmt, w, h, 0, px, row);
  g_oidn.set_filter_image(f, "output", buf, fmt, w, h, 0, px, row);
  g_oidn.commit_filter(f);
  return oidn_check_err(label);
}

static bool oidn_bind_guided(uint32_t w, uint32_t h, int fmt, size_t px, BsOidnAuxMode aux_mode, int quality) {
  size_t row = (size_t)w * px;
  if (!oidn_set_quality(g_oidn.filter, quality)) return false;
  g_oidn.set_filter_bool(g_oidn.filter, "cleanAux", aux_mode != BS_OIDN_AUX_NOISY);
  g_oidn.set_filter_image(g_oidn.filter, "color", g_oidn.oidn_buf[0], fmt, w, h, 0, px, row);
  g_oidn.set_filter_image(g_oidn.filter, "albedo", g_oidn.oidn_buf[1], fmt, w, h, 0, px, row);
  g_oidn.set_filter_image(g_oidn.filter, "normal", g_oidn.oidn_buf[2], fmt, w, h, 0, px, row);
  g_oidn.set_filter_image(g_oidn.filter, "output", g_oidn.oidn_buf[0], fmt, w, h, 0, px, row);
  g_oidn.commit_filter(g_oidn.filter);
  if (!oidn_check_err("oidnCommitFilter")) return false;
  if (aux_mode != BS_OIDN_AUX_PREFILTER) return true;
  if (!g_oidn.albedo_filter || !g_oidn.normal_filter) {
    snprintf(g_oidn_err, sizeof g_oidn_err, "BLOODSHOT_DENOISE=oidn: prefilter handle unavailable");
    return false;
  }
  int aux_q = oidn_aux_quality(quality);
  return oidn_bind_inplace(g_oidn.albedo_filter, "albedo", g_oidn.oidn_buf[1], fmt, w, h, px, aux_q,
                           "oidnCommitFilter(albedo)") &&
         oidn_bind_inplace(g_oidn.normal_filter, "normal", g_oidn.oidn_buf[2], fmt, w, h, px, aux_q,
                           "oidnCommitFilter(normal)");
}

// --- Pack (with 3x3 luminance-MAD firefly clamp & primary-hit emitter bypass) and Unpack ---
static inline V fin3(V v) {
  return (V){ isfinite(v.x) ? v.x : 0.f, isfinite(v.y) ? v.y : 0.f, isfinite(v.z) ? v.z : 0.f };
}
static inline V clamp3(V v, float a, float b) {
  return (V){ bound(v.x, a, b), bound(v.y, a, b), bound(v.z, a, b) };
}
static inline void sort_asc(float *v, unsigned n) {
  for (unsigned i = 1u; i < n; ++i) {
    float key = v[i];
    unsigned j = i;
    while (j > 0u && v[j - 1u] > key) { v[j] = v[j - 1u]; --j; }
    v[j] = key;
  }
}
static inline float sorted_median(const float *v, unsigned n) {
  unsigned m = n >> 1u;
  return (n & 1u) ? v[m] : 0.5f * (v[m - 1u] + v[m]);
}

typedef struct {
  const Exposure *e;
  void *dst_col, *dst_alb, *dst_nrm;
  V4 *saved_rgb;
  unsigned ox, oy, w, h;
  bool split, f32, mist, allow_bypass;
} OidnPackJob;

static inline bool is_primary_emitter(const World *w, const Guide *g, bool mist) {
  if (mist || g->id >= w->count) return false;
  const Material *m = &w->objects[g->id].m;
  return (m->finish.w != 0.f || peak(m->emit.xyz) > 0.f) &&
         dot(g->normal, g->normal) < 1e-8f && g->z > 0.f && g->z < 10000.f;
}

static inline V read_lit(const Exposure *e, size_t idx, bool split) {
  V d = fin3(e->output[idx].xyz);
  if (split) d += fin3(e->glossy[idx].xyz);
  return clamp3(d, 0.f, 65000.f);
}

static inline void store_pixel(void *buf, size_t idx, V v, bool f32) {
  if (f32) {
    float *p = (float *)buf + 4u * idx;
    p[0] = v.x; p[1] = v.y; p[2] = v.z; p[3] = 0.f;
  } else {
    PtHalf4 *p = (PtHalf4 *)buf + idx;
    *p = pt_half4_store(v);
  }
}

static inline V load_pixel(const void *buf, size_t idx, bool f32) {
  if (f32) {
    const float *p = (const float *)buf + 4u * idx;
    return (V){ p[0], p[1], p[2] };
  }
  return pt_half4_load(((const PtHalf4 *)buf)[idx]);
}

static void oidn_pack_row(void *ptr, unsigned ry) {
  const OidnPackJob *j = ptr;
  const Exposure *e = j->e;
  const World *w = e->world;
  unsigned full_w = e->width;
  unsigned py = j->oy + ry;
  for (unsigned rx = 0u; rx < j->w; ++rx) {
    unsigned px = j->ox + rx;
    size_t sidx = (size_t)py * full_w + px;
    size_t didx = (size_t)ry * j->w + rx;
    V lit = read_lit(e, sidx, j->split);
    float dw = e->output[sidx].w, gw = j->split ? e->glossy[sidx].w : 0.f;
    bool var_fin = isfinite(dw) && isfinite(gw);
    float var = (isfinite(dw) ? dw : 0.f) + (isfinite(gw) ? gw : 0.f);
    Guide g = e->guide[sidx];
    bool center_em = is_primary_emitter(w, &g, j->mist);
    float cy = lum(lit);
    if (!center_em && cy > 0.4f && j->w >= 2u && j->h >= 2u) {
      float ys[8];
      unsigned cnt = 0u;
      for (int dy = -1; dy <= 1; ++dy) {
        int qy = (int)ry + dy;
        if (qy < 0 || (unsigned)qy >= j->h) continue;
        for (int dx = -1; dx <= 1; ++dx) {
          if (!dx && !dy) continue;
          int qx = (int)rx + dx;
          if (qx < 0 || (unsigned)qx >= j->w) continue;
          size_t nidx = (size_t)(j->oy + (unsigned)qy) * full_w + (j->ox + (unsigned)qx);
          if (is_primary_emitter(w, e->guide + nidx, j->mist)) continue;
          ys[cnt++] = lum(read_lit(e, nidx, j->split));
        }
      }
      if (cnt >= 3u) {
        sort_asc(ys, cnt);
        float med = sorted_median(ys, cnt);
        float second_max = ys[cnt - 2u];
        float ds[8];
        for (unsigned i = 0u; i < cnt; ++i) ds[i] = fabsf(ys[i] - med);
        sort_asc(ds, cnt);
        float sigma = 1.4826f * sorted_median(ds, cnt);
        float floor_val = 0.05f + 0.25f * med;
        float cap = hi(med + 8.f * hi(sigma, floor_val), second_max);
        if (cy > cap) lit *= (cap / cy);
      }
    }
    float mean2 = dot(lit, lit) * (1.f / 3.f);
    bool bypass = j->allow_bypass && center_em && var_fin && var >= 0.f && var < 64900.f && var <= 1e-4f * mean2;
    V oidn_col = lit;
    V oidn_alb = g.id == UINT32_MAX ? rgb(0.f) : clamp3(fin3(g.tint), 0.f, 1.f);
    V oidn_n = g.id == UINT32_MAX ? rgb(0.f) : fin3(g.normal);
    if (bypass) {
      float rs[8], gs[8], bs[8];
      V sum_alb = rgb(0.f), sum_n = rgb(0.f);
      unsigned cnt = 0u;
      bool has_partial = false;
      for (int dy = -1; dy <= 1 && !has_partial; ++dy) {
        int qy = (int)ry + dy;
        if (qy < 0 || (unsigned)qy >= j->h) continue;
        for (int dx = -1; dx <= 1; ++dx) {
          if (!dx && !dy) continue;
          int qx = (int)rx + dx;
          if (qx < 0 || (unsigned)qx >= j->w) continue;
          size_t nidx = (size_t)(j->oy + (unsigned)qy) * full_w + (j->ox + (unsigned)qx);
          Guide ng = e->guide[nidx];
          if (is_primary_emitter(w, &ng, j->mist)) continue;
          if (ng.id >= w->count || !finite3(ng.normal) || dot(ng.normal, ng.normal) < 0.9f) {
            has_partial = true; break;
          }
          V nc = read_lit(e, nidx, j->split);
          rs[cnt] = nc.x; gs[cnt] = nc.y; bs[cnt] = nc.z;
          sum_alb += clamp3(fin3(ng.tint), 0.f, 1.f);
          sum_n += ng.normal;
          ++cnt;
        }
      }
      if (!has_partial && cnt > 0u) {
        sort_asc(rs, cnt); sort_asc(gs, cnt); sort_asc(bs, cnt);
        oidn_col = (V){ sorted_median(rs, cnt), sorted_median(gs, cnt), sorted_median(bs, cnt) };
        float inv_c = 1.f / (float)cnt;
        oidn_alb = sum_alb * inv_c;
        oidn_n = sum_n * inv_c;
      }
    }
    float len2 = dot(oidn_n, oidn_n);
    if (len2 > 1.f) oidn_n *= (1.f / sqrtf(len2));
    oidn_n = clamp3(oidn_n, -1.f, 1.f);
    store_pixel(j->dst_col, didx, oidn_col, j->f32);
    store_pixel(j->dst_alb, didx, oidn_alb, j->f32);
    store_pixel(j->dst_nrm, didx, oidn_n, j->f32);
    float sw = bound(isfinite(var) ? var : 0.f, 0.f, 65000.f);
    j->saved_rgb[didx] = bypass ? (V4){ lit.x, lit.y, lit.z, sw } : (V4){ -1.f, 0.f, 0.f, sw };
  }
}

static void oidn_unpack_row(void *ptr, unsigned ry) {
  const OidnPackJob *j = ptr;
  Exposure *e = (Exposure *)j->e;
  unsigned full_w = e->width;
  unsigned py = j->oy + ry;
  for (unsigned rx = 0u; rx < j->w; ++rx) {
    unsigned px = j->ox + rx;
    size_t sidx = (size_t)py * full_w + px;
    size_t didx = (size_t)ry * j->w + rx;
    V4 saved = j->saved_rgb[didx];
    if (saved.x >= 0.f) {
      e->output[sidx] = saved;
    } else {
      V c = clamp3(fin3(load_pixel(j->dst_col, didx, j->f32)), 0.f, 65000.f);
      e->output[sidx] = (V4){ c.x, c.y, c.z, saved.w };
    }
  }
}

const char *pt_oidn_denoise(Exposure *e, bool prefer_cuda) {
  if (!e || !e->output || !e->guide || !e->roi_w || !e->roi_h) return NULL;
  g_oidn_err[0] = '\0';
  const World *w = e->world;
  const float *c = w->c;
  bool mist = w->mists > 0 || pt_mediums_lit(w->mediums);
  bool f32 = oidn_f32_env();
  BsOidnAuxMode aux_mode = oidn_aux_env(mist);
  int quality = oidn_quality_env();
  uint32_t rw = e->roi_w, rh = e->roi_h;
  int fmt = f32 ? BS_OIDN_FORMAT_FLOAT3 : BS_OIDN_FORMAT_HALF3;
  size_t px = f32 ? (size_t)BS_OIDN_FLOAT_PIXEL_BYTES : (size_t)BS_OIDN_HALF_PIXEL_BYTES;
  size_t bytes = (size_t)rw * (size_t)rh * px;
  bool log_info = getenv("BLOODSHOT_GPU_INFO") != NULL;

  pthread_mutex_lock(&g_oidn_lock);
  double t_init0 = log_info ? pt_clock_ms() : 0.0;
  bool ok = oidn_init_device(prefer_cuda, mist, quality, aux_mode, f32);
  bool rebound = false;
  if (ok) ok = oidn_ensure_bufs(rw, rh, f32, &rebound);
  if (ok && (rebound || !g_oidn.bound || g_oidn.w != rw || g_oidn.h != rh ||
             g_oidn.aux_mode != aux_mode || g_oidn.quality != quality)) {
    g_oidn.bound = oidn_bind_guided(rw, rh, fmt, px, aux_mode, quality);
    g_oidn.w = g_oidn.bound ? rw : 0u;
    g_oidn.h = g_oidn.bound ? rh : 0u;
    if (!g_oidn.bound) ok = false;
    else { g_oidn.aux_mode = aux_mode; g_oidn.quality = quality; }
  }
  double init_ms = log_info ? (pt_clock_ms() - t_init0) : 0.0;
  if (ok) {
    bool use_staging = (g_oidn.is_cuda && !g_oidn.use_managed) || !g_oidn.get_buffer_data;
    void *p0 = use_staging ? g_oidn.host_buf[0] : g_oidn.get_buffer_data(g_oidn.oidn_buf[0]);
    void *p1 = use_staging ? g_oidn.host_buf[1] : g_oidn.get_buffer_data(g_oidn.oidn_buf[1]);
    void *p2 = use_staging ? g_oidn.host_buf[2] : g_oidn.get_buffer_data(g_oidn.oidn_buf[2]);
    if (!p0 || !p1 || !p2) {
      snprintf(g_oidn_err, sizeof g_oidn_err, "BLOODSHOT_DENOISE=oidn: null OIDN buffer data pointer");
      ok = false;
    } else {
      float spp = c[BS_CAM_OPAQUE_SPP] && c[BS_CAM_OPAQUE_SPP] < c[BS_CAM_SPP]
                    ? c[BS_CAM_OPAQUE_SPP] : c[BS_CAM_SPP];
      bool allow_bypass = !mist && !w->null_vol_count && !w->mediums && spp >= 2.f;
      OidnPackJob job = {
        .e = e, .dst_col = p0, .dst_alb = p1, .dst_nrm = p2, .saved_rgb = g_oidn.saved_rgb,
        .ox = e->roi_x, .oy = e->roi_y, .w = rw, .h = rh,
        .split = e->has_glossy && e->glossy != NULL, .f32 = f32, .mist = mist,
        .allow_bypass = allow_bypass,
      };
      double t_exec0 = log_info ? pt_clock_ms() : 0.0;
      bool gpu_oidn = prefer_cuda && g_oidn.is_cuda && g_oidn.use_managed && !use_staging &&
                      !e->cropped && oidn_gpu_pack_enabled();
      bool packed_gpu = false;
      if (gpu_oidn) {
        uint8_t *eflags = w->count ? malloc(w->count) : NULL;
        if (!w->count || eflags) {
          for (unsigned j = 0u; j < w->count; ++j) {
            const Material *m = &w->objects[j].m;
            eflags[j] = (m->finish.w != 0.f || peak(m->emit.xyz) > 0.f) ? 1u : 0u;
          }
          packed_gpu = pt_optix_oidn_pack_plate(e, eflags, w->count, p0, p1, p2, g_oidn.saved_rgb,
                                                job.split, f32, mist, allow_bypass);
          free(eflags);
        }
      }
      if (!packed_gpu) bs_rows(rh, oidn_pack_row, &job);
      if (use_staging) {
        g_oidn.write_buffer(g_oidn.oidn_buf[0], 0, bytes, p0);
        g_oidn.write_buffer(g_oidn.oidn_buf[1], 0, bytes, p1);
        g_oidn.write_buffer(g_oidn.oidn_buf[2], 0, bytes, p2);
        ok = oidn_check_err("oidnWriteBuffer");
      }
      if (ok && aux_mode == BS_OIDN_AUX_PREFILTER) {
        g_oidn.execute_filter(g_oidn.albedo_filter);
        ok = oidn_check_err("oidnExecuteFilter(albedo)");
        if (ok) {
          g_oidn.execute_filter(g_oidn.normal_filter);
          ok = oidn_check_err("oidnExecuteFilter(normal)");
        }
      }
      if (ok) {
        g_oidn.execute_filter(g_oidn.filter);
        ok = oidn_check_err("oidnExecuteFilter");
      }
      if (ok && use_staging) {
        g_oidn.read_buffer(g_oidn.oidn_buf[0], 0, bytes, p0);
        ok = oidn_check_err("oidnReadBuffer");
      }
      if (ok) {
        if (packed_gpu && pt_optix_oidn_unpack_plate(e, p0, g_oidn.saved_rgb, e->resolved_out, f32)) {
          if (e->resolved_out) e->resolved = true;
        } else {
          bs_rows(rh, oidn_unpack_row, &job);
        }
        e->has_glossy = false;
        e->filtered = true;
      }
      if (ok && log_info) {
        double exec_ms = pt_clock_ms() - t_exec0;
        fprintf(stderr,
                "trace: oidn %ux%u %.2f ms (oidn_ms=%.2f, oidn_init_ms=%.2f, oidn_exec_ms=%.2f, "
                "device=%s, aux=%s, quality=%s, f32=%d)\n",
                rw, rh, exec_ms, init_ms + exec_ms, init_ms, exec_ms,
                g_oidn.is_cuda ? "CUDA" : "CPU", oidn_aux_name(aux_mode),
                oidn_quality_name(quality), f32 ? 1 : 0);
      }
    }
  }
  pthread_mutex_unlock(&g_oidn_lock);
  return ok ? NULL : (g_oidn_err[0] ? g_oidn_err : "BLOODSHOT_DENOISE=oidn failed");
}

#pragma GCC visibility pop
