// Opt-in hardware CUtexObject mipmapped anisotropic filtering (BLOODSHOT_OPTIX_HW_TEX=1).
// Uses CU_AD_FORMAT_HALF / CU_AD_FORMAT_FLOAT 2D-swizzled CUmipmappedArray for power-of-two
// textures (where CUDA floor-halved mips match Bloodshot's ceil-halved mips exactly).
#pragma once

static bool hw_tex_enabled(void) {
  const char *s = getenv("BLOODSHOT_OPTIX_HW_TEX");
  return s && strcmp(s, "1") == 0;
}

static bool hw_tex_is_pow2(uint32_t v) { return v >= 2u && (v & (v - 1u)) == 0u; }

static void hw_tex_release(Resident *s) {
  for (uint32_t i = 0; i < s->hw_tex_count; ++i) {
    if (s->hw_tex && s->hw_tex[i]) cuTexObjectDestroy(s->hw_tex[i]);
    if (s->hw_arrays && s->hw_arrays[i]) cuMipmappedArrayDestroy(s->hw_arrays[i]);
  }
  free(s->hw_tex); s->hw_tex = NULL;
  free(s->hw_arrays); s->hw_arrays = NULL;
  s->hw_tex_count = 0u;
  s->hw_tex_key = 0ull;
}

static bool hw_tex_build(Request *r, Resident *s, const RtImage *host_imgs,
                         uint32_t count, uint64_t key, RtImage *out_imgs) {
  if (s->hw_tex_key == key && s->hw_tex_count == count) {
    for (uint32_t i = 0; i < count; ++i) out_imgs[i].tex = (uint64_t)s->hw_tex[i];
    return true;
  }
  hw_tex_release(s);
  s->hw_arrays = calloc(count, sizeof(CUmipmappedArray));
  s->hw_tex = calloc(count, sizeof(CUtexObject));
  if (!s->hw_arrays || !s->hw_tex) {
    hw_tex_release(s);
    snprintf(r->message, r->capacity, "cannot allocate OptiX hardware texture cache");
    return false;
  }
  s->hw_tex_count = count;
  for (uint32_t i = 0; i < count; ++i) {
    const RtImage *im = host_imgs + i;
    out_imgs[i].tex = 0ull;
    if (im->levels <= 1u || !hw_tex_is_pow2(im->width) || !hw_tex_is_pow2(im->height))
      continue;
    CUDA_ARRAY3D_DESCRIPTOR ad = {0};
    ad.Width = im->width;
    ad.Height = im->height;
    ad.Depth = 0;
    ad.Format = im->f16 ? CU_AD_FORMAT_HALF : CU_AD_FORMAT_FLOAT;
    ad.NumChannels = 4;
    ad.Flags = 0;
    CUmipmappedArray arr = NULL;
    if (!cuda_ok(r, cuMipmappedArrayCreate(&arr, &ad, im->levels), "cuMipmappedArrayCreate")) {
      hw_tex_release(s);
      return false;
    }
    s->hw_arrays[i] = arr;
    size_t elem = im->f16 ? 8u : 16u;
    uint32_t lw = im->width, lh = im->height;
    for (uint32_t l = 0; l < im->levels; ++l) {
      CUarray lvl = NULL;
      if (!cuda_ok(r, cuMipmappedArrayGetLevel(&lvl, arr, l), "cuMipmappedArrayGetLevel")) {
        hw_tex_release(s);
        return false;
      }
      CUDA_MEMCPY2D cp = {0};
      cp.srcMemoryType = CU_MEMORYTYPE_HOST;
      cp.srcHost = im->level[l];
      cp.srcPitch = (size_t)lw * elem;
      cp.dstMemoryType = CU_MEMORYTYPE_ARRAY;
      cp.dstArray = lvl;
      cp.WidthInBytes = (size_t)lw * elem;
      cp.Height = lh;
      if (!cuda_ok(r, cuMemcpy2D(&cp), "cuMemcpy2D(hw_tex)")) {
        hw_tex_release(s);
        return false;
      }
      lw = lw > 1u ? lw >> 1u : 1u;
      lh = lh > 1u ? lh >> 1u : 1u;
    }
    CUDA_RESOURCE_DESC rd = {0};
    rd.resType = CU_RESOURCE_TYPE_MIPMAPPED_ARRAY;
    rd.res.mipmap.hMipmappedArray = arr;
    CUDA_TEXTURE_DESC td = {0};
    td.addressMode[0] = CU_TR_ADDRESS_MODE_WRAP;
    td.addressMode[1] = CU_TR_ADDRESS_MODE_WRAP;
    td.addressMode[2] = CU_TR_ADDRESS_MODE_WRAP;
    td.filterMode = CU_TR_FILTER_MODE_LINEAR;
    td.mipmapFilterMode = CU_TR_FILTER_MODE_LINEAR;
    td.maxAnisotropy = 16u;
    td.minMipmapLevelClamp = 0.f;
    td.maxMipmapLevelClamp = (float)(im->levels - 1u);
    td.flags = CU_TRSF_NORMALIZED_COORDINATES;
    CUtexObject tex = 0;
    if (!cuda_ok(r, cuTexObjectCreate(&tex, &rd, &td, NULL), "cuTexObjectCreate")) {
      hw_tex_release(s);
      return false;
    }
    s->hw_tex[i] = tex;
    out_imgs[i].tex = (uint64_t)tex;
  }
  s->hw_tex_key = key;
  return true;
}
