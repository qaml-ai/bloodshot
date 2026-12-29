#define _GNU_SOURCE
#include "../mac/err_shared.h"
#include "../gpu/frame_interp.h"
#include "rows.h"
#include <png.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <zlib.h>

static _Thread_local struct {
  uint8_t *data;
  uint64_t len, id;
} images[64];
static _Thread_local uint64_t next = 64;
static _Thread_local char error[BS_ERROR_CAP];

uint64_t bloodshot_media_last_error(uint8_t *p, uint64_t n) {
  if (!error[0])
    bs_err_set(error, sizeof error, "unsupported Linux media operation");
  uint64_t size = bs_err_copy(error, sizeof error, p, n);
  error[0] = 0;
  return size;
}
uint64_t bs_linux_error(const char *);
#include <cairo/cairo.h>
#include <libexif/exif-data.h>
#include <math.h>

static uint64_t store(uint8_t *pixels, uint32_t w, uint32_t h, uint64_t *meta) {
  for (unsigned i = 0; i < 64; i++) {
    if (images[i].data)
      continue;
    images[i].data = pixels;
    images[i].len = 4ull * w * h;
    images[i].id = next + i;
    next += 64;
    meta[0] = w;
    meta[1] = h;
    meta[2] = images[i].len;
    return images[i].id;
  }
  free(pixels);
  return bs_linux_error("image slot limit");
}

static unsigned orientation(const uint8_t *data, size_t size) {
  unsigned result = 1;
  if (size < 20 || png_sig_cmp(data, 0, 8))
    return 0;
  for (size_t pos = 8; pos <= size - 12;) {
    uint32_t n = png_get_uint_32(data + pos);
    if (n > size - pos - 12)
      return 0;
    const uint8_t *tag = data + pos + 4;
    if (!memcmp(tag, "IEND", 4))
      return n ? 0 : result;
    if (!memcmp(tag, "eXIf", 4) && n <= 65535) {
      // PNG eXIf starts at the TIFF header. libexif expects the APP1 prefix.
      uint8_t *block = malloc(n + 6);
      if (!block)
        return 0;
      memcpy(block, "Exif\0\0", 6);
      memcpy(block + 6, tag + 4, n);
      ExifData *ex = exif_data_new_from_data(block, n + 6);
      free(block);
      if (ex) {
        ExifEntry *e = exif_data_get_entry(ex, EXIF_TAG_ORIENTATION);
        if (e && e->data && e->size >= 2)
          result = exif_get_short(e->data, exif_data_get_byte_order(ex));
        exif_data_unref(ex);
      }
    }
    pos += (size_t)12 + n;
  }
  return 0;
}
uint64_t bloodshot_image_open_slice(const uint8_t *path, uint64_t len,
                                       uint64_t *meta, uint64_t cap) {
  if (!path || !len || len >= 4096 || memchr(path, 0, len) || !meta || cap < 3)
    return 0;
  char name[4096];
  memcpy(name, path, len);
  name[len] = 0;
  FILE *file = fopen(name, "rb");
  if (!file)
    return bs_linux_error("cannot open image");
  struct stat st;
  if (fstat(fileno(file), &st) || !S_ISREG(st.st_mode) || st.st_size <= 0 ||
      st.st_size > 128 * 1024 * 1024) {
    fclose(file);
    return bs_linux_error("expected a regular image up to 128 MiB");
  }
  size_t size = st.st_size;
  uint8_t *data = malloc(size);
  unsigned turn =
      data && fread(data, 1, size, file) == size ? orientation(data, size) : 0;
  fclose(file);
  png_image im = {.version = PNG_IMAGE_VERSION};
  uint8_t *pixels = NULL, *rot = NULL;
  if (!turn || turn > 8 || !png_image_begin_read_from_memory(&im, data, size))
    goto bad;
  im.format = PNG_FORMAT_RGBA;
  // Treat untagged 16-bit PNGs (no sRGB/gAMA chunk) as sRGB, matching macOS
  // ImageIO and Windows WIC; explicit sRGB and gAMA chunks stay respected.
  im.flags |= PNG_IMAGE_FLAG_16BIT_sRGB;
  unsigned w = im.width, h = im.height;
  if (!w || !h || (uint64_t)w * h > 33554432)
    goto bad;
  pixels = malloc(4ull * w * h);
  if (!pixels || !png_image_finish_read(&im, NULL, pixels, 0, NULL))
    goto bad;
  if (turn != 1) {
    rot = malloc(4ull * w * h);
    if (!rot)
      goto bad;
    for (unsigned y = 0; y < h; y++)
      for (unsigned x = 0; x < w; x++) {
        unsigned a =
            turn == 2 || turn == 3 || turn == 7 || turn == 8 ? w - 1 - x : x;
        unsigned b =
            turn == 3 || turn == 4 || turn == 6 || turn == 7 ? h - 1 - y : y;
        size_t i = turn < 5 ? b * w + a : a * h + b;
        memcpy(rot + 4 * i, pixels + 4 * (y * w + x), 4);
      }
    free(pixels);
    pixels = rot;
  }
  free(data);
  png_image_free(&im);
  return store(pixels, turn < 5 ? w : h, turn < 5 ? h : w, meta);
bad:
  bs_err_set(error, sizeof error,
             im.message[0] ? im.message
                           : "invalid, truncated or oversized PNG");
  free(data);
  free(pixels);
  png_image_free(&im);
  return 0;
}

// Linux font and drawn equivalents, not system SF symbol artwork. Keep the
// tint straight; the UI sampler handles conversion and premultiplication.
uint64_t bloodshot_sfsymbol_open_slice(const uint8_t *name, uint64_t len,
                                          const float *p, uint64_t n,
                                          uint64_t *meta, uint64_t cap) {
  if (!name || !len || !p || n < 7 || !meta || cap < 3)
    return bs_linux_error("invalid SF Symbol name, parameter or metadata slice");
  const char *glyph = len == 9 && !memcmp(name, "checkmark", 9)   ? "✓"
                      : len == 9 && !memcmp(name, "bolt.fill", 9) ? "ϟ"
                      : len == 9 && !memcmp(name, "star.fill", 9) ? "★"
                                                                  : NULL;
  bool drop = len == 9 && !memcmp(name, "drop.fill", 9);
  if (!glyph && !drop)
    return bs_linux_error("symbol has no Linux equivalent");
  for (int i = 0; i < 7; i++)
    if (!isfinite(p[i]))
      return bs_linux_error("non-finite SF Symbol parameter");
  int side = lroundf(fminf(512, fmaxf(4, p[0])) * fminf(8, fmaxf(1, p[2])));
  cairo_surface_t *surface =
      cairo_image_surface_create(CAIRO_FORMAT_A8, side, side);
  cairo_t *c = cairo_create(surface);
  if (drop) {
    cairo_save(c);
    cairo_scale(c, side, side);
    cairo_move_to(c, .5, .08);
    cairo_curve_to(c, .43, .25, .176, .428, .176, .617);
    cairo_curve_to(c, .176, 1.025, .824, 1.025, .824, .617);
    cairo_curve_to(c, .824, .428, .57, .25, .5, .08);
    cairo_close_path(c);
    cairo_restore(c);
  } else {
    cairo_select_font_face(c, "DejaVu Sans", CAIRO_FONT_SLANT_NORMAL,
                           CAIRO_FONT_WEIGHT_NORMAL);
    cairo_set_font_size(c, side * .96);
    cairo_text_extents_t box;
    cairo_text_extents(c, glyph, &box);
    cairo_move_to(c, (side - box.width) / 2 - box.x_bearing,
                  (side - box.height) / 2 - box.y_bearing);
    cairo_text_path(c, glyph);
  }
  cairo_set_source_rgba(c, 1, 1, 1, 1);
  cairo_fill_preserve(c);
  cairo_set_line_join(c, CAIRO_LINE_JOIN_ROUND);
  cairo_set_line_width(c, side * .014 * fminf(8, fmaxf(0, p[1])));
  cairo_stroke(c);
  cairo_surface_flush(surface);
  const uint8_t *alpha = cairo_image_surface_get_data(surface);
  int stride = cairo_image_surface_get_stride(surface);
  bool cairo_ok = cairo_status(c) == CAIRO_STATUS_SUCCESS &&
                  cairo_surface_status(surface) == CAIRO_STATUS_SUCCESS &&
                  alpha && stride >= side;
  uint8_t *pixels =
      cairo_ok ? malloc(4ull * (size_t)side * (size_t)side) : NULL;
  if (pixels) {
    uint8_t tint[4];
    for (int i = 0; i < 4; i++)
      tint[i] = lroundf(255 * fminf(1, fmaxf(0, p[i + 3])));
    for (int y = 0; y < side; y++)
      for (int x = 0; x < side; x++) {
        uint8_t *q = pixels + 4 * (y * side + x);
        memcpy(q, tint, 3);
        q[3] = (alpha[y * stride + x] * tint[3] + 127) / 255;
      }
  }
  cairo_destroy(c);
  cairo_surface_destroy(surface);
  if (!pixels)
    return bs_linux_error(cairo_ok ? "out of memory rasterising SF Symbol"
                                   : "cannot rasterise SF Symbol");
  return store(pixels, side, side, meta);
}
uint64_t bloodshot_image_copy_slice(uint64_t id, uint8_t *out,
                                       uint64_t cap) {
  unsigned i = id % 64;
  if (!id || !out || images[i].id != id)
    return 0;
  size_t n = cap < images[i].len ? cap : images[i].len;
  memcpy(out, images[i].data, n);
  return n;
}
void bloodshot_image_close(uint64_t id) {
  unsigned i = id % 64;
  if (images[i].id == id) {
    free(images[i].data);
    images[i].data = NULL;
    images[i].id = 0;
  }
}
uint64_t bs_linux_error(const char *s) {
  bs_err_set(error, sizeof error, s);
  return 0;
}

static_assert(__BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__,
              "little-endian RGBA8/BGRA8 layout");

static int scan_png_alpha(const uint8_t *px_ptr, size_t total,
                          bool *any_zero_out, bool *dirty_zero_out) {
  bool dirty_zero = false, any_zero = false;
  for (size_t i = 0u; i < total; i += 4u) {
    uint32_t word;
    memcpy(&word, px_ptr + i, sizeof word);
    if (word < 0xff000000u) {
      if (word >= 0x01000000u)
        return 2;
      any_zero = true;
      if (word != 0u)
        dirty_zero = true;
    }
  }
  *any_zero_out = any_zero;
  *dirty_zero_out = dirty_zero;
  return 1;
}

static bool encode_png_file(const char *path, const uint8_t *px_ptr,
                            size_t w, size_t h, uint32_t is_bgra,
                            bool any_zero, bool dirty_zero,
                            char *err_buf, size_t err_cap) {
  const size_t bpr = w * 4u;
  uint8_t *row_buf = (is_bgra || dirty_zero) ? malloc(bpr) : NULL;
  if ((is_bgra || dirty_zero) && !row_buf) {
    bs_err_set(err_buf, err_cap, "out of memory encoding PNG");
    return false;
  }
  FILE *fp = fopen(path, "wb");
  if (!fp) {
    free(row_buf);
    bs_err_set(err_buf, err_cap, "cannot create PNG file");
    return false;
  }
  setvbuf(fp, NULL, _IOFBF, 65536u);
  png_structp png =
      png_create_write_struct(PNG_LIBPNG_VER_STRING, NULL, NULL, NULL);
  png_infop info = png ? png_create_info_struct(png) : NULL;
  if (!png || !info) {
    if (png)
      png_destroy_write_struct(&png, NULL);
    fclose(fp);
    remove(path);
    free(row_buf);
    bs_err_set(err_buf, err_cap, "cannot initialize libpng writer");
    return false;
  }
  if (setjmp(png_jmpbuf(png))) {
    png_destroy_write_struct(&png, &info);
    fclose(fp);
    remove(path);
    free(row_buf);
    bs_err_set(err_buf, err_cap, "libpng write failed");
    return false;
  }
  png_init_io(png, fp);
  png_set_IHDR(png, info, (png_uint_32)w, (png_uint_32)h, 8,
               PNG_COLOR_TYPE_RGBA, PNG_INTERLACE_NONE,
               PNG_COMPRESSION_TYPE_DEFAULT, PNG_FILTER_TYPE_DEFAULT);
  png_set_sRGB(png, info, PNG_sRGB_INTENT_PERCEPTUAL);
  png_set_compression_level(png, 1);
  png_set_compression_strategy(png, Z_RLE);
  png_set_filter(png, 0, PNG_FILTER_SUB);
  png_write_info(png, info);

  for (size_t y = 0u; y < h; y++) {
    const uint8_t *src = px_ptr + y * bpr;
    if (!row_buf) {
      png_write_row(png, (png_const_bytep)src);
    } else if (is_bgra && !any_zero) {
      for (size_t i = 0u; i < bpr; i += 4u) {
        row_buf[i + 0u] = src[i + 2u];
        row_buf[i + 1u] = src[i + 1u];
        row_buf[i + 2u] = src[i + 0u];
        row_buf[i + 3u] = 255u;
      }
      png_write_row(png, row_buf);
    } else if (is_bgra) {
      for (size_t i = 0u; i < bpr; i += 4u) {
        uint8_t a = src[i + 3u];
        if (a == 0u) {
          row_buf[i + 0u] = 0u;
          row_buf[i + 1u] = 0u;
          row_buf[i + 2u] = 0u;
          row_buf[i + 3u] = 0u;
        } else {
          row_buf[i + 0u] = src[i + 2u];
          row_buf[i + 1u] = src[i + 1u];
          row_buf[i + 2u] = src[i + 0u];
          row_buf[i + 3u] = 255u;
        }
      }
      png_write_row(png, row_buf);
    } else {
      for (size_t i = 0u; i < bpr; i += 4u) {
        uint32_t word;
        memcpy(&word, src + i, sizeof word);
        uint32_t out = word >= 0xff000000u ? word : 0u;
        memcpy(row_buf + i, &out, sizeof out);
      }
      png_write_row(png, row_buf);
    }
  }
  png_write_end(png, NULL);
  png_destroy_write_struct(&png, &info);
  free(row_buf);
  if (fclose(fp) != 0) {
    remove(path);
    bs_err_set(err_buf, err_cap, "failed closing PNG file");
    return false;
  }
  return true;
}

// Direct libpng RGBA8 writer for frames whose alpha is strictly 0 or 255,
// bypassing the per-still headless ui.Window + Vulkan upload/draw/readback.
// Translucent frames (0 < a < 255) return 2 so capture_png.blood keeps the
// legacy headless window path and preview_png_lut rounding.
uint64_t bloodshot_image_write_png_slice(const uint8_t *path_ptr,
                                         uint64_t path_len,
                                         const uint8_t *px_ptr,
                                         uint64_t px_len, uint64_t width,
                                         uint64_t height, uint32_t is_bgra) {
  if (!path_ptr || path_len == 0u || path_len >= 4096u ||
      memchr(path_ptr, 0, (size_t)path_len))
    return 0uLL;
  if (!px_ptr || width == 0u || height == 0u || width > 0x7FFFFFFFu ||
      height > 0x7FFFFFFFu || is_bgra > 1u)
    return 0uLL;
  if (width > (uint64_t)(SIZE_MAX / 4u))
    return 0uLL;
  const size_t w = (size_t)width, h = (size_t)height;
  const size_t bpr = w * 4u;
  if (height > (uint64_t)(SIZE_MAX / bpr))
    return 0uLL;
  const size_t total = bpr * h;
  if (px_len < (uint64_t)total)
    return 0uLL;

  bool any_zero = false, dirty_zero = false;
  if (scan_png_alpha(px_ptr, total, &any_zero, &dirty_zero) == 2)
    return 2uLL;

  char path[4096];
  memcpy(path, path_ptr, (size_t)path_len);
  path[path_len] = '\0';
  return encode_png_file(path, px_ptr, w, h, is_bgra, any_zero, dirty_zero,
                         error, sizeof error)
             ? 1uLL
             : 0uLL;
}

// Bounded background libpng writer pool for multi-frame --stills bursts.
// Overlaps single-threaded libpng deflate (~60 ms) with the next frame's GPU trace
// while keeping byte-identical output, atomic rename, and bounded memory (3 slots).
enum { PngWorkers = 2, PngSlots = 3 };
typedef struct {
  uint8_t *px;
  size_t cap, w, h;
  uint32_t is_bgra;
  bool any_zero, dirty_zero;
  uint8_t state; // 0 = free, 1 = queued, 2 = active
  char tmp[4096], dst[4096];
} PngSlot;

static struct {
  pthread_mutex_t mu;
  pthread_cond_t work_cv, space_cv, done_cv;
  pthread_t workers[PngWorkers];
  PngSlot slots[PngSlots];
  unsigned queued, active;
  bool started, failed;
  char err[BS_ERROR_CAP];
} g_png_pool = {
    .mu = PTHREAD_MUTEX_INITIALIZER,
    .work_cv = PTHREAD_COND_INITIALIZER,
    .space_cv = PTHREAD_COND_INITIALIZER,
    .done_cv = PTHREAD_COND_INITIALIZER,
};

static void *png_worker_main(void *arg) {
  (void)arg;
  for (;;) {
    pthread_mutex_lock(&g_png_pool.mu);
    int pick = -1;
    while (pick < 0) {
      for (int i = 0; i < PngSlots; ++i) {
        if (g_png_pool.slots[i].state == 1u) {
          pick = i;
          break;
        }
      }
      if (pick < 0)
        pthread_cond_wait(&g_png_pool.work_cv, &g_png_pool.mu);
    }
    PngSlot *s = &g_png_pool.slots[pick];
    s->state = 2u;
    --g_png_pool.queued;
    ++g_png_pool.active;
    pthread_mutex_unlock(&g_png_pool.mu);

    char local_err[BS_ERROR_CAP] = {0};
    bool ok = encode_png_file(s->tmp, s->px, s->w, s->h, s->is_bgra,
                              s->any_zero, s->dirty_zero, local_err,
                              sizeof local_err);
    if (ok && rename(s->tmp, s->dst) != 0) {
      remove(s->tmp);
      bs_err_set(local_err, sizeof local_err, "failed renaming staged PNG");
      ok = false;
    }

    pthread_mutex_lock(&g_png_pool.mu);
    if (!ok && !g_png_pool.failed) {
      g_png_pool.failed = true;
      bs_err_set(g_png_pool.err, sizeof g_png_pool.err,
                 local_err[0] ? local_err : "async PNG write failed");
    }
    s->state = 0u;
    s->dst[0] = '\0';
    --g_png_pool.active;
    pthread_cond_signal(&g_png_pool.space_cv);
    if (g_png_pool.queued == 0u && g_png_pool.active == 0u)
      pthread_cond_broadcast(&g_png_pool.done_cv);
    pthread_mutex_unlock(&g_png_pool.mu);
  }
  return NULL;
}

static bool png_pool_start_locked(void) {
  if (g_png_pool.started) return true;
  for (int i = 0; i < PngWorkers; ++i) {
    if (pthread_create(&g_png_pool.workers[i], NULL, png_worker_main, NULL) != 0)
      return false;
    pthread_detach(g_png_pool.workers[i]);
  }
  g_png_pool.started = true;
  return true;
}

uint64_t bloodshot_image_write_png_async(const uint8_t *tmp_ptr,
                                         uint64_t tmp_len,
                                         const uint8_t *dst_ptr,
                                         uint64_t dst_len,
                                         const uint8_t *px_ptr,
                                         uint64_t px_len, uint64_t width,
                                         uint64_t height, uint32_t is_bgra) {
  if (!tmp_ptr || tmp_len == 0u || tmp_len >= 4096u ||
      memchr(tmp_ptr, 0, (size_t)tmp_len))
    return 0uLL;
  if (!dst_ptr || dst_len == 0u || dst_len >= 4096u ||
      memchr(dst_ptr, 0, (size_t)dst_len))
    return 0uLL;
  if (!px_ptr || width == 0u || height == 0u || width > 0x7FFFFFFFu ||
      height > 0x7FFFFFFFu || is_bgra > 1u)
    return 0uLL;
  if (width > (uint64_t)(SIZE_MAX / 4u))
    return 0uLL;
  const size_t w = (size_t)width, h = (size_t)height;
  const size_t bpr = w * 4u;
  if (height > (uint64_t)(SIZE_MAX / bpr))
    return 0uLL;
  const size_t total = bpr * h;
  if (px_len < (uint64_t)total)
    return 0uLL;

  bool any_zero = false, dirty_zero = false;
  if (scan_png_alpha(px_ptr, total, &any_zero, &dirty_zero) == 2)
    return 2uLL;

  char tmp[4096], dst[4096];
  memcpy(tmp, tmp_ptr, (size_t)tmp_len); tmp[tmp_len] = '\0';
  memcpy(dst, dst_ptr, (size_t)dst_len); dst[dst_len] = '\0';

  const char *sync_env = getenv("BLOODSHOT_SYNC_PNG");
  if (sync_env && strcmp(sync_env, "1") == 0) {
    if (!encode_png_file(tmp, px_ptr, w, h, is_bgra, any_zero, dirty_zero,
                         error, sizeof error))
      return 0uLL;
    if (rename(tmp, dst) != 0) {
      remove(tmp);
      return bs_linux_error("failed renaming staged PNG");
    }
    return 1uLL;
  }

  pthread_mutex_lock(&g_png_pool.mu);
  if (g_png_pool.failed) {
    bs_err_set(error, sizeof error, g_png_pool.err);
    pthread_mutex_unlock(&g_png_pool.mu);
    return 0uLL;
  }
  if (!png_pool_start_locked()) {
    pthread_mutex_unlock(&g_png_pool.mu);
    if (!encode_png_file(tmp, px_ptr, w, h, is_bgra, any_zero, dirty_zero,
                         error, sizeof error))
      return 0uLL;
    if (rename(tmp, dst) != 0) {
      remove(tmp);
      return bs_linux_error("failed renaming staged PNG");
    }
    return 1uLL;
  }
  // If an earlier queued/active write targets the same final path, drain first.
  for (;;) {
    bool clash = false;
    int free_idx = -1;
    for (int i = 0; i < PngSlots; ++i) {
      if (g_png_pool.slots[i].state != 0u &&
          strcmp(g_png_pool.slots[i].dst, dst) == 0)
        clash = true;
      else if (g_png_pool.slots[i].state == 0u && free_idx < 0)
        free_idx = i;
    }
    if (g_png_pool.failed) {
      bs_err_set(error, sizeof error, g_png_pool.err);
      pthread_mutex_unlock(&g_png_pool.mu);
      return 0uLL;
    }
    if (!clash && free_idx >= 0) {
      PngSlot *s = &g_png_pool.slots[free_idx];
      if (s->cap < total) {
        uint8_t *nb = realloc(s->px, total);
        if (!nb) {
          pthread_mutex_unlock(&g_png_pool.mu);
          return bs_linux_error("out of memory staging async PNG");
        }
        s->px = nb;
        s->cap = total;
      }
      memcpy(s->px, px_ptr, total);
      s->w = w;
      s->h = h;
      s->is_bgra = is_bgra;
      s->any_zero = any_zero;
      s->dirty_zero = dirty_zero;
      memcpy(s->tmp, tmp, (size_t)tmp_len + 1u);
      memcpy(s->dst, dst, (size_t)dst_len + 1u);
      s->state = 1u;
      ++g_png_pool.queued;
      pthread_cond_signal(&g_png_pool.work_cv);
      pthread_mutex_unlock(&g_png_pool.mu);
      return 1uLL;
    }
    pthread_cond_wait(&g_png_pool.space_cv, &g_png_pool.mu);
  }
}

uint64_t bloodshot_image_flush_png(void) {
  pthread_mutex_lock(&g_png_pool.mu);
  while (g_png_pool.queued > 0u || g_png_pool.active > 0u)
    pthread_cond_wait(&g_png_pool.done_cv, &g_png_pool.mu);
  bool failed = g_png_pool.failed;
  if (failed) {
    bs_err_set(error, sizeof error, g_png_pool.err);
    g_png_pool.failed = false;
    g_png_pool.err[0] = '\0';
  }
  pthread_mutex_unlock(&g_png_pool.mu);
  return failed ? 0uLL : 1uLL;
}

static void interp_down4_cb(void *ctx, unsigned y) { bs_interp_down4_row(ctx, y); }
static void interp_coarse_cb(void *ctx, unsigned y) { bs_interp_coarse_row(ctx, y); }
static void interp_fine_cb(void *ctx, unsigned y) { bs_interp_fine_row(ctx, y); }
static void interp_warp_cb(void *ctx, unsigned y) { bs_interp_warp_row(ctx, y); }

uint64_t bloodshot_image_interp_bgra(const uint8_t *a, uint64_t a_len,
                                     const uint8_t *b, uint64_t b_len,
                                     uint8_t *out, uint64_t out_len,
                                     uint64_t width, uint64_t height,
                                     float cut_thresh) {
  if (width == 0u && height == 0u) return bs_interp_query_env(out, out_len);
  if (!a || !b || !out || !width || !height || width > 0x7FFFFFFFu || height > 0x7FFFFFFFu)
    return 0uLL;
  if (width > (uint64_t)(SIZE_MAX / 4u)) return 0uLL;
  size_t bpr = (size_t)width * 4u;
  if (height > (uint64_t)(SIZE_MAX / bpr)) return 0uLL;
  uint64_t total = (uint64_t)bpr * height;
  if (a_len < total || b_len < total || out_len < total || !isfinite(cut_thresh))
    return 0uLL;
  BsInterpPlan plan;
  int st = bs_interp_setup(&plan, a, b, out, (uint32_t)width, (uint32_t)height, cut_thresh);
  if (st != 1) return (uint64_t)st;
  if (!plan.simple) {
    bs_rows(plan.h4, interp_down4_cb, &plan);
    bs_interp_build8(&plan);
    if (bs_interp_is_cut(&plan, cut_thresh)) {
      bs_interp_free(&plan);
      return 2uLL;
    }
    bs_rows(plan.g8h, interp_coarse_cb, &plan);
    bs_rows(plan.g4h, interp_fine_cb, &plan);
    bs_interp_median_flow(&plan);
  }
  bs_rows(plan.h, interp_warp_cb, &plan);
  bs_interp_free(&plan);
  return 1uLL;
}
