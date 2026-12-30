// Native CUDA OIDN pack (3x3 luminance-MAD firefly clamp + primary-emitter
// bypass + FP16/FP32 pack into OIDN managed memory) and unpack + fused resolve.
// Mirrors src/linux/trace/oidn.c 1:1 on GB10 unified memory.
// Included at the end of filter.cu.inc (loaded inside gpu.filter_mod).
#include <cuda_fp16.h>

static __device__ __forceinline__ float3 og_fin3(float3 v) {
  return make_float3(isfinite(v.x) ? v.x : 0.f, isfinite(v.y) ? v.y : 0.f, isfinite(v.z) ? v.z : 0.f);
}
static __device__ __forceinline__ float og_bound(float v, float a, float b) {
  return !isfinite(v) ? a : (v < a ? a : (v > b ? b : v));
}
static __device__ __forceinline__ float3 og_clamp3(float3 v, float a, float b) {
  return make_float3(og_bound(v.x, a, b), og_bound(v.y, a, b), og_bound(v.z, a, b));
}
static __device__ __forceinline__ float og_lum(float3 v) {
  return 0.2126f * v.x + 0.7152f * v.y + 0.0722f * v.z;
}
static __device__ __forceinline__ void og_sort_asc(float *v, unsigned n) {
  for (unsigned i = 1u; i < n; ++i) {
    float key = v[i];
    unsigned j = i;
    while (j > 0u && v[j - 1u] > key) { v[j] = v[j - 1u]; --j; }
    v[j] = key;
  }
}
static __device__ __forceinline__ float og_median(const float *v, unsigned n) {
  unsigned m = n >> 1u;
  return (n & 1u) ? v[m] : 0.5f * (v[m - 1u] + v[m]);
}
static __device__ __forceinline__ bool og_primary_emitter(const uint8_t *eflags, uint32_t count,
                                                          const RtGuide &g, bool mist) {
  if (mist || g.id >= count || !eflags[g.id]) return false;
  float n2 = g.normal.x * g.normal.x + g.normal.y * g.normal.y + g.normal.z * g.normal.z;
  return n2 < 1e-8f && g.z > 0.f && g.z < 10000.f;
}
static __device__ __forceinline__ float3 og_read_lit(const BsCamVec4 *out, const BsCamVec4 *gloss,
                                                     size_t idx, bool split) {
  BsCamVec4 o = out[idx];
  float3 d = og_fin3(make_float3(o.x, o.y, o.z));
  if (split) {
    BsCamVec4 g = gloss[idx];
    float3 gd = og_fin3(make_float3(g.x, g.y, g.z));
    d.x += gd.x; d.y += gd.y; d.z += gd.z;
  }
  return og_clamp3(d, 0.f, 65000.f);
}
static __device__ __forceinline__ void og_store_pix(void *buf, size_t idx, float3 v, bool f32) {
  if (f32) {
    reinterpret_cast<float4 *>(buf)[idx] = make_float4(v.x, v.y, v.z, 0.f);
  } else {
    __half2 a = __floats2half2_rn(v.x, v.y);
    __half2 b = __floats2half2_rn(v.z, 0.f);
    uint2 u;
    u.x = *reinterpret_cast<const uint32_t *>(&a);
    u.y = *reinterpret_cast<const uint32_t *>(&b);
    reinterpret_cast<uint2 *>(buf)[idx] = u;
  }
}
static __device__ __forceinline__ float3 og_load_pix(const void *buf, size_t idx, bool f32) {
  if (f32) {
    float4 p = reinterpret_cast<const float4 *>(buf)[idx];
    return make_float3(p.x, p.y, p.z);
  }
  uint2 u = reinterpret_cast<const uint2 *>(buf)[idx];
  float2 a = __half22float2(*reinterpret_cast<const __half2 *>(&u.x));
  float2 b = __half22float2(*reinterpret_cast<const __half2 *>(&u.y));
  return make_float3(a.x, a.y, b.x);
}

extern "C" __global__ void pt_optix_oidn_pack_kernel(RtOidnPackJob j) {
  unsigned rx = blockIdx.x * blockDim.x + threadIdx.x;
  unsigned ry = blockIdx.y * blockDim.y + threadIdx.y;
  if (rx >= j.w || ry >= j.h) return;
  unsigned px = j.ox + rx, py = j.oy + ry;
  size_t sidx = (size_t)py * j.full_w + px;
  size_t didx = (size_t)ry * j.w + rx;
  bool split = j.split != 0u && j.glossy != nullptr;
  bool mist = j.mist != 0u;
  float3 lit = og_read_lit(j.output, j.glossy, sidx, split);
  float dw = j.output[sidx].w, gw = split ? j.glossy[sidx].w : 0.f;
  bool var_fin = isfinite(dw) && isfinite(gw);
  float var = (isfinite(dw) ? dw : 0.f) + (isfinite(gw) ? gw : 0.f);
  const RtGuide *guide = reinterpret_cast<const RtGuide *>(j.guide_raw);
  RtGuide g = guide[sidx];
  bool center_em = og_primary_emitter(j.emitter_flags, j.draw_count, g, mist);
  float cy = og_lum(lit);
  if (!center_em && cy > 0.4f && j.w >= 2u && j.h >= 2u) {
    float ys[8];
    unsigned cnt = 0u;
    for (int dy = -1; dy <= 1; ++dy) {
      int qy = (int)ry + dy;
      if (qy < 0 || (unsigned)qy >= j.h) continue;
      for (int dx = -1; dx <= 1; ++dx) {
        if (!dx && !dy) continue;
        int qx = (int)rx + dx;
        if (qx < 0 || (unsigned)qx >= j.w) continue;
        size_t nidx = (size_t)(j.oy + (unsigned)qy) * j.full_w + (j.ox + (unsigned)qx);
        if (og_primary_emitter(j.emitter_flags, j.draw_count, guide[nidx], mist)) continue;
        ys[cnt++] = og_lum(og_read_lit(j.output, j.glossy, nidx, split));
      }
    }
    if (cnt >= 3u) {
      og_sort_asc(ys, cnt);
      float med = og_median(ys, cnt);
      float second_max = ys[cnt - 2u];
      float ds[8];
      for (unsigned i = 0u; i < cnt; ++i) ds[i] = fabsf(ys[i] - med);
      og_sort_asc(ds, cnt);
      float sigma = 1.4826f * og_median(ds, cnt);
      float cap = fmaxf(med + 8.f * fmaxf(sigma, 0.05f + 0.25f * med), second_max);
      if (cy > cap) { float sc = cap / cy; lit.x *= sc; lit.y *= sc; lit.z *= sc; }
    }
  }
  float mean2 = (lit.x * lit.x + lit.y * lit.y + lit.z * lit.z) * (1.f / 3.f);
  bool bypass = j.allow_bypass && center_em && var_fin && var >= 0.f && var < 64900.f && var <= 1e-4f * mean2;
  float3 oidn_col = lit;
  float3 oidn_alb = g.id == 0xFFFFFFFFu ? make_float3(0.f, 0.f, 0.f)
                                        : og_clamp3(og_fin3(make_float3(g.tint.x, g.tint.y, g.tint.z)), 0.f, 1.f);
  float3 oidn_n = g.id == 0xFFFFFFFFu ? make_float3(0.f, 0.f, 0.f)
                                      : og_fin3(make_float3(g.normal.x, g.normal.y, g.normal.z));
  if (bypass) {
    float rs[8], gs[8], bs[8];
    float3 sum_alb = make_float3(0.f, 0.f, 0.f), sum_n = make_float3(0.f, 0.f, 0.f);
    unsigned cnt = 0u;
    bool has_partial = false;
    for (int dy = -1; dy <= 1 && !has_partial; ++dy) {
      int qy = (int)ry + dy;
      if (qy < 0 || (unsigned)qy >= j.h) continue;
      for (int dx = -1; dx <= 1; ++dx) {
        if (!dx && !dy) continue;
        int qx = (int)rx + dx;
        if (qx < 0 || (unsigned)qx >= j.w) continue;
        size_t nidx = (size_t)(j.oy + (unsigned)qy) * j.full_w + (j.ox + (unsigned)qx);
        RtGuide ng = guide[nidx];
        if (og_primary_emitter(j.emitter_flags, j.draw_count, ng, mist)) continue;
        float nn2 = ng.normal.x * ng.normal.x + ng.normal.y * ng.normal.y + ng.normal.z * ng.normal.z;
        if (ng.id >= j.draw_count || !isfinite(ng.normal.x) || !isfinite(ng.normal.y) ||
            !isfinite(ng.normal.z) || nn2 < 0.9f) { has_partial = true; break; }
        float3 nc = og_read_lit(j.output, j.glossy, nidx, split);
        rs[cnt] = nc.x; gs[cnt] = nc.y; bs[cnt] = nc.z;
        float3 ta = og_clamp3(og_fin3(make_float3(ng.tint.x, ng.tint.y, ng.tint.z)), 0.f, 1.f);
        sum_alb.x += ta.x; sum_alb.y += ta.y; sum_alb.z += ta.z;
        sum_n.x += ng.normal.x; sum_n.y += ng.normal.y; sum_n.z += ng.normal.z;
        ++cnt;
      }
    }
    if (!has_partial && cnt > 0u) {
      og_sort_asc(rs, cnt); og_sort_asc(gs, cnt); og_sort_asc(bs, cnt);
      oidn_col = make_float3(og_median(rs, cnt), og_median(gs, cnt), og_median(bs, cnt));
      float inv_c = 1.f / (float)cnt;
      oidn_alb = make_float3(sum_alb.x * inv_c, sum_alb.y * inv_c, sum_alb.z * inv_c);
      oidn_n = make_float3(sum_n.x * inv_c, sum_n.y * inv_c, sum_n.z * inv_c);
    }
  }
  float len2 = oidn_n.x * oidn_n.x + oidn_n.y * oidn_n.y + oidn_n.z * oidn_n.z;
  if (len2 > 1.f) { float inv = rsqrtf(len2); oidn_n.x *= inv; oidn_n.y *= inv; oidn_n.z *= inv; }
  oidn_n = og_clamp3(oidn_n, -1.f, 1.f);
  bool f32 = j.f32 != 0u;
  og_store_pix(j.dst_col, didx, oidn_col, f32);
  og_store_pix(j.dst_alb, didx, oidn_alb, f32);
  og_store_pix(j.dst_nrm, didx, oidn_n, f32);
  float sw = og_bound(isfinite(var) ? var : 0.f, 0.f, 65000.f);
  j.saved_rgb[didx] = bypass ? BsCamVec4{lit.x, lit.y, lit.z, sw} : BsCamVec4{-1.f, 0.f, 0.f, sw};
}

extern "C" __global__ void pt_optix_oidn_unpack_kernel(RtOidnUnpackJob j) {
  unsigned rx = blockIdx.x * blockDim.x + threadIdx.x;
  unsigned ry = blockIdx.y * blockDim.y + threadIdx.y;
  if (rx >= j.w || ry >= j.h) return;
  unsigned px = j.ox + rx, py = j.oy + ry;
  size_t sidx = (size_t)py * j.full_w + px;
  size_t didx = (size_t)ry * j.w + rx;
  BsCamVec4 saved = j.saved_rgb[didx];
  BsCamVec4 out_v;
  if (saved.x >= 0.f) {
    out_v = {og_bound(saved.x, 0.f, 65000.f), og_bound(saved.y, 0.f, 65000.f),
             og_bound(saved.z, 0.f, 65000.f), og_bound(saved.w, 0.f, 65000.f)};
  } else {
    float3 c = og_clamp3(og_fin3(og_load_pix(j.src_col, didx, j.f32 != 0u)), 0.f, 65000.f);
    out_v = {c.x, c.y, c.z, og_bound(saved.w, 0.f, 65000.f)};
  }
  j.output[sidx] = out_v;
  if (j.resolved_out) {
    reinterpret_cast<float4 *>(j.resolved_out)[sidx] = make_float4(out_v.x, out_v.y, out_v.z, out_v.w);
  }
}
