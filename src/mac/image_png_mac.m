// Direct ImageIO PNG export for frames whose alpha is strictly 0 or 255,
// bypassing the per-still headless ui.Window + Metal upload/draw/readback.
// Translucent frames (0 < a < 255) return 2 so capture_png.blood keeps the
// legacy BGRA8Unorm_sRGB rounding expected by preview_png_lut.
// Compiled with: -std=c23 -fobjc-arc -Wall -Wextra -Werror

#import <CoreGraphics/CoreGraphics.h>
#import <Foundation/Foundation.h>
#import <ImageIO/ImageIO.h>
#import <UniformTypeIdentifiers/UniformTypeIdentifiers.h>

#import "err_shared.h"
#include "../gpu/frame_interp.h"

#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#pragma GCC visibility push(hidden)

static_assert(__BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__, "little-endian RGBA8/BGRA8 layout");

// Returns:
//   1 = PNG written synchronously via ImageIO (matching ui_metal_save_png).
//   2 = contains 0 < a < 255; caller must fall back to the legacy ui.Window path.
//   0 = invalid input, allocation failure, or ImageIO write failure.
BLOODSHOT_EXPORT uint64_t bloodshot_image_write_png_slice(
    const uint8_t *path_ptr, uint64_t path_len,
    const uint8_t *px_ptr, uint64_t px_len,
    uint64_t width, uint64_t height,
    uint32_t is_bgra
) {
    if (!path_ptr || path_len == 0u || path_len >= 4096u || memchr(path_ptr, 0, (size_t)path_len))
        return 0uLL;
    if (!px_ptr || width == 0u || height == 0u || is_bgra > 1u)
        return 0uLL;
    if (width > (uint64_t)(SIZE_MAX / 4u)) return 0uLL;
    const size_t w = (size_t)width, h = (size_t)height;
    const size_t bpr = w * 4u;
    if (height > (uint64_t)(SIZE_MAX / bpr)) return 0uLL;
    const size_t total = bpr * h;
    if (px_len < (uint64_t)total) return 0uLL;

    // In little-endian RGBA8 and BGRA8, byte 3 is alpha. Only pixel == 0 or
    // pixel >= 0xff000000 is zero-copy safe: ui_metal_save_png zeroes RGB when
    // a == 0, whereas straight-alpha inputs (e.g. SF Symbols) may carry tint RGB.
    bool dirty_zero = false;
    for (size_t i = 0u; i < total; i += 4u) {
        uint32_t word;
        memcpy(&word, px_ptr + i, sizeof word);
        if (word < 0xff000000u) {
            if (word >= 0x01000000u) return 2uLL;
            if (word != 0u) dirty_zero = true;
        }
    }

    uint8_t *scratch = NULL;
    const uint8_t *rgba = px_ptr;
    if (is_bgra || dirty_zero) {
        scratch = (uint8_t *)malloc(total);
        if (!scratch) return 0uLL;
        if (is_bgra) {
            for (size_t i = 0u; i < total; i += 4u) {
                const uint8_t a = px_ptr[i + 3u];
                if (a == 0u) {
                    scratch[i + 0u] = 0u;
                    scratch[i + 1u] = 0u;
                    scratch[i + 2u] = 0u;
                    scratch[i + 3u] = 0u;
                } else {
                    scratch[i + 0u] = px_ptr[i + 2u];
                    scratch[i + 1u] = px_ptr[i + 1u];
                    scratch[i + 2u] = px_ptr[i + 0u];
                    scratch[i + 3u] = 255u;
                }
            }
        } else {
            for (size_t i = 0u; i < total; i += 4u) {
                uint32_t word;
                memcpy(&word, px_ptr + i, sizeof word);
                const uint32_t out = word >= 0xff000000u ? word : 0u;
                memcpy(scratch + i, &out, sizeof out);
            }
        }
        rgba = scratch;
    }

    char path[4096];
    memcpy(path, path_ptr, (size_t)path_len);
    path[path_len] = '\0';

    bool ok = false;
    @autoreleasepool {
        // Match pkg/ui/mac/metal_mac.m ui_metal_save_png: straight-alpha sRGB RGBA8.
        // Finalize synchronously before returning so the borrowed slice is never outlived.
        CGColorSpaceRef cs = CGColorSpaceCreateWithName(kCGColorSpaceSRGB);
        CGDataProviderRef prov = CGDataProviderCreateWithData(NULL, rgba, total, NULL);
        CGImageRef img = (cs && prov) ? CGImageCreate(
            w, h, 8u, 32u, bpr, cs,
            (CGBitmapInfo)(kCGBitmapByteOrder32Big | kCGImageAlphaLast),
            prov, NULL, false, kCGRenderingIntentDefault
        ) : NULL;
        CFStringRef png_uti = CFSTR("public.png");
        if (@available(macOS 11.0, *)) {
            png_uti = (__bridge CFStringRef)UTTypePNG.identifier;
        }
        CFURLRef url = CFURLCreateFromFileSystemRepresentation(
            NULL, (const UInt8 *)path, (CFIndex)path_len, false);
        CGImageDestinationRef dst = (url && img) ? CGImageDestinationCreateWithURL(url, png_uti, 1, NULL) : NULL;
        if (dst && img) {
            CGImageDestinationAddImage(dst, img, NULL);
            ok = CGImageDestinationFinalize(dst);
        }
        if (dst) CFRelease(dst);
        if (url) CFRelease(url);
        if (img) CFRelease(img);
        if (prov) CFRelease(prov);
        if (cs) CFRelease(cs);
    }
    free(scratch);
    return ok ? 1uLL : 0uLL;
}

BLOODSHOT_EXPORT uint64_t bloodshot_image_write_png_async(
    const uint8_t *tmp_ptr, uint64_t tmp_len,
    const uint8_t *final_ptr, uint64_t final_len,
    const uint8_t *px_ptr, uint64_t px_len,
    uint64_t width, uint64_t height,
    uint32_t is_bgra
) {
    if (!final_ptr || final_len == 0u || final_len >= 4096u || memchr(final_ptr, 0, (size_t)final_len))
        return 0uLL;
    uint64_t rc = bloodshot_image_write_png_slice(tmp_ptr, tmp_len, px_ptr, px_len, width, height, is_bgra);
    if (rc != 1uLL) return rc;
    char tmp[4096], dst[4096];
    memcpy(tmp, tmp_ptr, (size_t)tmp_len); tmp[tmp_len] = '\0';
    memcpy(dst, final_ptr, (size_t)final_len); dst[final_len] = '\0';
    if (rename(tmp, dst) != 0) {
        remove(tmp);
        return 0uLL;
    }
    return 1uLL;
}

BLOODSHOT_EXPORT uint64_t bloodshot_image_flush_png(void) {
    return 1uLL;
}

BLOODSHOT_EXPORT uint64_t bloodshot_image_interp_bgra(
    const uint8_t *a, uint64_t a_len,
    const uint8_t *b, uint64_t b_len,
    uint8_t *out, uint64_t out_len,
    uint64_t width, uint64_t height,
    float cut_thresh
) {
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
        for (uint32_t y = 0; y < plan.h4; ++y) bs_interp_down4_row(&plan, y);
        bs_interp_build8(&plan);
        if (bs_interp_is_cut(&plan, cut_thresh)) { bs_interp_free(&plan); return 2uLL; }
        for (uint32_t y = 0; y < plan.g8h; ++y) bs_interp_coarse_row(&plan, y);
        for (uint32_t y = 0; y < plan.g4h; ++y) bs_interp_fine_row(&plan, y);
        bs_interp_median_flow(&plan);
    }
    for (uint32_t y = 0; y < plan.h; ++y) bs_interp_warp_row(&plan, y);
    bs_interp_free(&plan);
    return 1uLL;
}

#pragma GCC visibility pop
