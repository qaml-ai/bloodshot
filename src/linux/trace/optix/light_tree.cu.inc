// Device-side SAOH binary light-tree traversal (1:1 port of src/gpu/light_tree_sample.h).
// Included inside light.cu.inc; operates directly on the 64-byte-aligned buffer built by pt_light_tree.
#pragma once

enum {
  LT_FLAG_TWO_SIDED = 1u << 0,
  LT_FLAG_OMNI = 1u << 1,
};

struct LtHeader {
  uint32_t magic, node_count, finite_count, distant_count;
  uint32_t light_count, order_offset, distant_offset, max_depth;
  float p_distant_cond, p_finite_joint;
  float pad[6];
};
static_assert(sizeof(LtHeader) == 64);

struct LtNode {
  float bmin[3], flux;
  float bmax[3], cos_theta_o;
  float axis[3], cos_theta_e;
  uint32_t child_or_light, first, count, flags;
};
static_assert(sizeof(LtNode) == 64);

struct LtDistant {
  uint32_t light_idx;
  float cdf;
};
static_assert(sizeof(LtDistant) == 8);

static __device__ float lt_clamp(float x, float lo, float hi) {
  return fminf(hi, fmaxf(lo, x));
}
static __device__ float lt_cos_sub(float sa, float ca, float sb, float cb) {
  return ca >= cb ? 1.f : lt_clamp(ca * cb + sa * sb, -1.f, 1.f);
}
static __device__ float lt_sin_sub(float sa, float ca, float sb, float cb) {
  return ca >= cb ? 0.f : lt_clamp(sa * cb - ca * sb, 0.f, 1.f);
}

static __device__ float lt_importance(const LtNode &nd, float3 p, float3 n) {
  if (!(nd.flux > 0.f)) return 0.f;
  float pcx = 0.5f * (nd.bmin[0] + nd.bmax[0]);
  float pcy = 0.5f * (nd.bmin[1] + nd.bmax[1]);
  float pcz = 0.5f * (nd.bmin[2] + nd.bmax[2]);
  float hx = 0.5f * (nd.bmax[0] - nd.bmin[0]);
  float hy = 0.5f * (nd.bmax[1] - nd.bmin[1]);
  float hz = 0.5f * (nd.bmax[2] - nd.bmin[2]);
  float r2 = hx * hx + hy * hy + hz * hz;
  float tx = pcx - p.x, ty = pcy - p.y, tz = pcz - p.z;
  float d2_c = tx * tx + ty * ty + tz * tz;
  float dx = p.x - lt_clamp(p.x, nd.bmin[0], nd.bmax[0]);
  float dy = p.y - lt_clamp(p.y, nd.bmin[1], nd.bmax[1]);
  float dz = p.z - lt_clamp(p.z, nd.bmin[2], nd.bmax[2]);
  float d2_box = dx * dx + dy * dy + dz * dz;
  bool has_n = (n.x * n.x + n.y * n.y + n.z * n.z) > 0.25f;
  bool omni = (nd.flags & LT_FLAG_OMNI) != 0u;
  bool two = (nd.flags & LT_FLAG_TWO_SIDED) != 0u;
  float scale_eps = 1e-5f * fmaxf(1.f, sqrtf(d2_c) + sqrtf(r2));

  float max_nd = 0.f;
  if (has_n) {
    max_nd = (n.x * tx + n.y * ty + n.z * tz) +
             (fabsf(n.x) * hx + fabsf(n.y) * hy + fabsf(n.z) * hz);
    if (max_nd <= -scale_eps) return 0.f;
  }
  float cos_o = nd.cos_theta_o, cos_e = nd.cos_theta_e;
  float sin_o = sqrtf(fmaxf(0.f, 1.f - cos_o * cos_o));
  if (!omni && !two && cos_o > 0.f && cos_e >= 0.f) {
    float sin_e = sqrtf(fmaxf(0.f, 1.f - cos_e * cos_e));
    float cos_oe = cos_o * cos_e - sin_o * sin_e;
    if (cos_oe >= 0.f) {
      float max_ad = -(nd.axis[0] * tx + nd.axis[1] * ty + nd.axis[2] * tz) +
                     (fabsf(nd.axis[0]) * hx + fabsf(nd.axis[1]) * hy + fabsf(nd.axis[2]) * hz);
      float req = fmaxf(0.f, cos_oe - 2e-4f) * sqrtf(d2_box);
      if (max_ad <= req - scale_eps) return 0.f;
    }
  }
  float emit_f = 1.f, recv_f = 1.f;
  if (d2_c > r2 * 1.0002f && d2_c > 1e-20f) {
    float inv_dc = rsqrtf(d2_c);
    float wix = tx * inv_dc, wiy = ty * inv_dc, wiz = tz * inv_dc;
    float sin_u = fminf(1.f, sqrtf(r2) * inv_dc);
    float cos_u = sqrtf(fmaxf(0.f, 1.f - sin_u * sin_u));
    if (!omni) {
      float cos_t = -(nd.axis[0] * wix + nd.axis[1] * wiy + nd.axis[2] * wiz);
      if (two) cos_t = fabsf(cos_t);
      cos_t = lt_clamp(cos_t, -1.f, 1.f);
      float sin_t = sqrtf(fmaxf(0.f, 1.f - cos_t * cos_t));
      float cos_t1 = lt_cos_sub(sin_t, cos_t, sin_o, cos_o);
      float sin_t1 = lt_sin_sub(sin_t, cos_t, sin_o, cos_o);
      float cos_tp = lt_cos_sub(sin_t1, cos_t1, sin_u, cos_u);
      if (cos_tp <= cos_e - 2e-4f) return 0.f;
      emit_f = cos_e >= 0.f ? fmaxf(cos_tp, 1e-4f) : fmaxf(cos_tp, 0.25f);
    }
    if (has_n) {
      float cos_i = lt_clamp(n.x * wix + n.y * wiy + n.z * wiz, -1.f, 1.f);
      float sin_i = sqrtf(fmaxf(0.f, 1.f - cos_i * cos_i));
      float cos_ip = lt_cos_sub(sin_i, cos_i, sin_u, cos_u);
      if (cos_ip <= -2e-4f) return 0.f;
      recv_f = fmaxf(cos_ip, 1e-4f);
    }
  } else {
    if (has_n && d2_box > 1e-12f) {
      float c = max_nd / sqrtf(fmaxf(d2_box, max_nd * max_nd));
      recv_f = lt_clamp(c, 1e-4f, 1.f);
    }
    if (!omni && !two && cos_o > 0.9999f && cos_e >= 0.f && d2_box > 1e-12f) {
      float ad = -(nd.axis[0] * tx + nd.axis[1] * ty + nd.axis[2] * tz) +
                 (fabsf(nd.axis[0]) * hx + fabsf(nd.axis[1]) * hy + fabsf(nd.axis[2]) * hz);
      float c = ad / sqrtf(fmaxf(d2_box, ad * ad));
      emit_f = lt_clamp(c, 1e-4f, 1.f);
    }
  }
  float d2_eff = fmaxf(d2_c, fmaxf(0.25f * r2, 1e-4f));
  float imp = (nd.flux * emit_f * recv_f) / d2_eff;
  if (!isfinite(imp) || imp <= 0.f) return 0.f;
  return fminf(imp, 1e30f);
}

static __device__ float lt_branch_prob(const LtNode &left, const LtNode &right, float3 p, float3 n) {
  float wl = lt_importance(left, p, n), wr = lt_importance(right, p, n);
  if (wl <= 0.f && wr <= 0.f) {
    wl = left.flux; wr = right.flux;
    if (wl <= 0.f && wr <= 0.f) return 0.5f;
  }
  if (wr <= 0.f) return 1.f;
  if (wl <= 0.f) return 0.f;
  float pl = (wl >= wr) ? (1.f / (1.f + wr / wl)) : ((wl / wr) / (1.f + wl / wr));
  return lt_clamp(pl, 1e-6f, 1.f - 1e-6f);
}

static __device__ bool lt_sample_light(const uint32_t *raw, float3 p, float3 n, float u,
                                       uint32_t &out_obj, float &out_pmf) {
  const LtHeader &hdr = *reinterpret_cast<const LtHeader *>(raw);
  u = lt_clamp(u, 0.f, 1.f - 0x1p-24f);
  if (hdr.distant_count > 0u && u < hdr.p_distant_cond) {
    float ud = fminf(u / hdr.p_distant_cond, 1.f - 0x1p-24f);
    const LtDistant *dist = reinterpret_cast<const LtDistant *>(raw + hdr.distant_offset);
    uint32_t left = 0u, right = hdr.distant_count - 1u;
    while (left < right) {
      uint32_t mid = (left + right) >> 1;
      if (ud >= dist[mid].cdf) left = mid + 1u; else right = mid;
    }
    uint32_t obj = dist[left].light_idx;
    float pmf = (1.f - frame.sky_pick) * frame.draws[obj].pmf;
    if (!(pmf > 0.f)) return false;
    out_obj = obj; out_pmf = pmf;
    return true;
  }
  if (hdr.p_distant_cond > 0.f) {
    float pf = 1.f - hdr.p_distant_cond;
    if (!(pf > 0.f)) return false;
    u = fminf((u - hdr.p_distant_cond) / pf, 1.f - 0x1p-24f);
  }
  if (!hdr.finite_count) return false;
  const LtNode *nodes = reinterpret_cast<const LtNode *>(raw + 16u);
  uint32_t idx = 0u, guard = hdr.max_depth + 2u;
  float pmf = 1.f;
  for (uint32_t step = 0u; step < guard; ++step) {
    const LtNode &nd = nodes[idx];
    if (nd.count <= 1u) {
      out_obj = nd.child_or_light;
      out_pmf = pmf * hdr.p_finite_joint;
      return out_pmf > 0.f;
    }
    uint32_t li = idx + 1u, ri = nd.child_or_light;
    float pl = lt_branch_prob(nodes[li], nodes[ri], p, n);
    if (pl >= 1.f) { idx = li; }
    else if (pl <= 0.f) { idx = ri; }
    else if (u < pl) { u = fminf(u / pl, 1.f - 0x1p-24f); pmf *= pl; idx = li; }
    else { float pr = 1.f - pl; u = fminf((u - pl) / pr, 1.f - 0x1p-24f); pmf *= pr; idx = ri; }
  }
  return false;
}

static __device__ float lt_pmf_light(const uint32_t *raw, float3 p, float3 n, uint32_t obj_id) {
  const LtHeader &hdr = *reinterpret_cast<const LtHeader *>(raw);
  if (obj_id >= hdr.light_count) return 0.f;
  uint32_t rank = (raw + hdr.order_offset)[obj_id];
  if (rank >= hdr.finite_count) return 0.f;
  const LtNode *nodes = reinterpret_cast<const LtNode *>(raw + 16u);
  uint32_t idx = 0u, guard = hdr.max_depth + 2u;
  float pmf = 1.f;
  for (uint32_t step = 0u; step < guard; ++step) {
    const LtNode &nd = nodes[idx];
    if (nd.count <= 1u) return pmf * hdr.p_finite_joint;
    uint32_t li = idx + 1u, ri = nd.child_or_light;
    float pl = lt_branch_prob(nodes[li], nodes[ri], p, n);
    if (rank < nodes[li].first + nodes[li].count) { pmf *= pl; idx = li; }
    else { pmf *= (1.f - pl); idx = ri; }
    if (!(pmf > 0.f)) return 0.f;
  }
  return 0.f;
}
