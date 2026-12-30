// Device-side heterogeneous 3D null-scattering volume walker (8^3 brick DDA,
// delta/ratio tracking, dual-lobe HG phase, NEE, multi-scatter similarity
// scaling) and full volumetric path integrator (__raygen__volume).
// Mirrors src/linux/trace/medium_walk.h and src/linux/trace/integrate.c.
// Included by trace.cu.inc right after vol_air.cu.inc.

static __device__ float vol_f16_to_f32(uint16_t h) {
  float f;
  asm("cvt.f32.f16 %0, %1;" : "=f"(f) : "h"(h));
  return f;
}
static __device__ float3 vol_exp3(float3 v) {
  return make_float3(expf(v.x), expf(v.y), expf(v.z));
}
static __device__ void vol_to_local_ray(const RtDraw &o, float time, float3 origin, float3 dir,
                                        float3 &lo_out, float3 &ld_out) {
  PoseFrame pf = pose_frame(o, time);
  float3 rel = origin - pf.origin;
  lo_out = make_float3(dot(pf.dual_x, rel), dot(pf.dual_y, rel), dot(pf.dual_z, rel));
  ld_out = make_float3(dot(pf.dual_x, dir), dot(pf.dual_y, dir), dot(pf.dual_z, dir));
}
static __device__ bool vol_null_box_span(const RtNullVol &nv, float3 origin, float3 dir,
                                         float time, float t_min, float t_max,
                                         float &out0, float &out1) {
  float3 lp, ld;
  vol_to_local_ray(frame.draws[nv.inst], time, origin, dir, lp, ld);
  float enter = t_min, exit_t = t_max;
  float lpv[3] = {lp.x, lp.y, lp.z}, ldv[3] = {ld.x, ld.y, ld.z};
  float b0[3] = {nv.bmin.x, nv.bmin.y, nv.bmin.z}, b1[3] = {nv.bmax.x, nv.bmax.y, nv.bmax.z};
  for (int a = 0; a < 3; ++a) {
    if (fabsf(ldv[a]) < 1.e-12f) {
      if (lpv[a] <= b0[a] || lpv[a] >= b1[a]) return false;
      continue;
    }
    float inv = 1.f / ldv[a];
    float ta = (b0[a] - lpv[a]) * inv, tb = (b1[a] - lpv[a]) * inv;
    enter = fmaxf(enter, fminf(ta, tb));
    exit_t = fminf(exit_t, fmaxf(ta, tb));
  }
  if (!(exit_t > enter)) return false;
  out0 = enter; out1 = exit_t;
  return true;
}
static __device__ bool vol_next_null_box_seg(float3 origin, float3 dir, unsigned mask, float time,
                                             float cur_t, float t_end,
                                             unsigned &out_k, float &out_t0, float &out_t1) {
  if (!(t_end > cur_t) || !frame.null_vol_count) return false;
  unsigned n = frame.null_vol_count;
  if (n == 1u) {
    const RtNullVol &nv = frame.null_vols[0];
    if (mask == 1u && (nv.draw_mask & 1u) == 0u) return false;
    if (!vol_null_box_span(nv, origin, dir, time, cur_t, t_end, out_t0, out_t1)) return false;
    out_k = 0u;
    return true;
  }
  for (unsigned pass = 0u; pass < 2u; ++pass) {
    bool have = false;
    unsigned best_k = 0u;
    float best_enter = -1.f, best_exit = t_end, next_enter = t_end;
    for (unsigned k = 0u; k < n; ++k) {
      const RtNullVol &nv = frame.null_vols[k];
      if (mask == 1u && (nv.draw_mask & 1u) == 0u) continue;
      float s0, s1;
      if (!vol_null_box_span(nv, origin, dir, time, 0.f, t_end, s0, s1)) continue;
      if (s1 <= cur_t) continue;
      if (s0 <= cur_t) {
        if (!have || s0 >= best_enter) { have = true; best_k = k; best_enter = s0; best_exit = s1; }
      } else if (s0 < next_enter) {
        next_enter = s0;
      }
    }
    if (have) {
      out_k = best_k; out_t0 = cur_t; out_t1 = fminf(best_exit, next_enter);
      return out_t1 > out_t0;
    }
    if (!(next_enter < t_end)) return false;
    cur_t = next_enter;
  }
  return false;
}

static __device__ unsigned vol_shadow_key(float3 p, unsigned step, unsigned seed) {
  return hash32(__float_as_uint(p.x) ^ (__float_as_uint(p.y) * 0x9e3779b9u) ^
                (__float_as_uint(p.z) * 0x85ebca6bu) ^ (step * 0x27d4eb2fu) ^ seed);
}
static __device__ float4 vol3d_fetch(const RtVolGrid &v, unsigned x, unsigned y, unsigned z) {
  size_t idx = ((size_t)z * v.ny + y) * v.nx + x;
  if (v.f16) {
    unsigned a = v.data[2u * idx], b = v.data[2u * idx + 1u];
    return make_float4(vol_f16_to_f32((uint16_t)(a & 0xffffu)),
                       vol_f16_to_f32((uint16_t)(a >> 16u)),
                       vol_f16_to_f32((uint16_t)(b & 0xffffu)),
                       vol_f16_to_f32((uint16_t)(b >> 16u)));
  }
  unsigned w = v.data[idx];
  constexpr float inv = 1.f / 255.f;
  return make_float4((float)(w & 255u) * inv, (float)((w >> 8u) & 255u) * inv,
                     (float)((w >> 16u) & 255u) * inv, (float)((w >> 24u) & 255u) * inv);
}
static __device__ float4 vol3d_sample(const RtVolGrid &v, float3 uvw) {
  if (v.tex_obj)
    return tex3D<float4>((cudaTextureObject_t)v.tex_obj, saturate(uvw.x), saturate(uvw.y), saturate(uvw.z));
  float fx = fminf((float)(v.nx - 1u), fmaxf(0.f, saturate(uvw.x) * (float)v.nx - 0.5f));
  float fy = fminf((float)(v.ny - 1u), fmaxf(0.f, saturate(uvw.y) * (float)v.ny - 0.5f));
  float fz = fminf((float)(v.nz - 1u), fmaxf(0.f, saturate(uvw.z) * (float)v.nz - 0.5f));
  unsigned x0 = (unsigned)fx, y0 = (unsigned)fy, z0 = (unsigned)fz;
  unsigned x1 = x0 + 1u < v.nx ? x0 + 1u : x0;
  unsigned y1 = y0 + 1u < v.ny ? y0 + 1u : y0;
  unsigned z1 = z0 + 1u < v.nz ? z0 + 1u : z0;
  float tx = fx - (float)x0, ty = fy - (float)y0, tz = fz - (float)z0;
  auto lp = [](float4 a, float4 b, float t) -> float4 {
    return make_float4(a.x + (b.x - a.x) * t, a.y + (b.y - a.y) * t,
                       a.z + (b.z - a.z) * t, a.w + (b.w - a.w) * t);
  };
  float4 c00 = lp(vol3d_fetch(v, x0, y0, z0), vol3d_fetch(v, x1, y0, z0), tx);
  float4 c10 = lp(vol3d_fetch(v, x0, y1, z0), vol3d_fetch(v, x1, y1, z0), tx);
  float4 c01 = lp(vol3d_fetch(v, x0, y0, z1), vol3d_fetch(v, x1, y0, z1), tx);
  float4 c11 = lp(vol3d_fetch(v, x0, y1, z1), vol3d_fetch(v, x1, y1, z1), tx);
  return lp(lp(c00, c10, ty), lp(c01, c11, ty), tz);
}
struct VolHeteroSample { float s; float3 a, e; };
static __device__ VolHeteroSample vol_hetero_sample(const RtVolGrid &vol, const RtNullVol &nv, float3 local_pos) {
  float3 he = component_floor(xyz(nv.half_extent), 1.e-6f);
  float3 uvw = (local_pos - xyz(nv.center)) / (he * 2.f) + rgb(0.5f);
  float4 v = vol3d_sample(vol, uvw);
  float mask = saturate(v.w);
  return {fmaxf(v.x, 0.f) * mask * nv.sigma_s_scale,
          xyz(nv.sigma_a_base) + xyz(nv.sigma_a_scale) * (fmaxf(v.y, 0.f) * mask),
          xyz(nv.emit_color) * (fmaxf(v.z, 0.f) * mask * nv.emit_scale)};
}

struct VolPhaseLobe { float3 d; float g, back, share; };
static __device__ float vol_phase_hg(float mu, float g) {
  float d = fmaxf(1.e-6f, 1.f + g * g - 2.f * g * fminf(1.f, fmaxf(-1.f, mu)));
  return ((1.f - g * g) * (0.25f / PI)) / (d * sqrtf(d));
}
static __device__ float3 vol_phase_dir(float3 d, float g, float ux, float uy) {
  float mu;
  if (fabsf(g) < 0.001f) mu = 2.f * ux - 1.f;
  else {
    float q = (1.f - g * g) / (1.f - g + 2.f * g * ux);
    mu = (1.f + g * g - q * q) / (2.f * g);
  }
  float r = sqrtf(saturate(1.f - mu * mu)), ang = 2.f * PI * uy;
  float3 ax = basis_x(d), ay = cross(d, ax);
  return unit(ax * (cosf(ang) * r) + ay * (sinf(ang) * r) + d * mu);
}
static __device__ VolPhaseLobe vol_phase_lobe(const RtNullVol &nv, float3 d) {
  return {d, fminf(0.99f, fmaxf(-0.99f, nv.phase_g)),
          fminf(0.99f, (float)((nv.flags >> 16u) & 255u) / 255.f),
          (float)((nv.flags >> 8u) & 255u) / 255.f};
}
static __device__ float vol_phase_value(VolPhaseLobe m, float3 l) {
  float mu = dot(m.d, l), f = vol_phase_hg(mu, m.g);
  return m.share > 0.f ? (f + (vol_phase_hg(mu, -m.back) - f) * m.share) : f;
}
static __device__ float3 vol_phase_sample(VolPhaseLobe m, float ux, float uy, float uz) {
  return vol_phase_dir(m.d, uz < m.share ? -m.back : m.g, ux, uy);
}
static __device__ float vol_sim_scale(VolPhaseLobe m, unsigned scatters) {
  if (scatters < 6u) return 1.f;
  float g_eff = (1.f - m.share) * m.g - m.share * m.back;
  return g_eff > 0.05f ? fmaxf(1.f - g_eff, 0.05f) : 1.f;
}

struct VolDDA {
  int cell[3], stride[3], last[3];
  unsigned dim_x, dim_y;
  float next[3], delta[3];
  float t, end, rate, budget;
};
static __device__ VolDDA vol_dda_init(const RtVolGrid &vol, const RtNullVol &nv,
                                      float3 lp, float3 ld, float reach, unsigned steps) {
  int sz[3] = {(int)vol.nx, (int)vol.ny, (int)vol.nz};
  int high[3] = {(sz[0] - 1) / 8, (sz[1] - 1) / 8, (sz[2] - 1) / 8};
  float lpv[3] = {lp.x, lp.y, lp.z}, ldv[3] = {ld.x, ld.y, ld.z};
  float ctr[3] = {nv.center.x, nv.center.y, nv.center.z};
  float he[3] = {nv.half_extent.x, nv.half_extent.y, nv.half_extent.z};
  VolDDA d = {};
  d.budget = 0.25f * (float)steps / fmaxf(reach, 1.e-4f);
  d.dim_x = (unsigned)high[0] + 1u;
  d.dim_y = (unsigned)high[1] + 1u;
  for (int a = 0; a < 3; ++a) {
    float inv = 0.5f / fmaxf(he[a], 1.e-6f);
    float scale = (float)sz[a] * 0.125f;
    float org = ((lpv[a] - ctr[a]) * inv + 0.5f) * scale;
    float slope = ldv[a] * inv * scale;
    bool fwd = slope > 0.f;
    d.cell[a] = (int)fminf((float)high[a], fmaxf(0.f, org));
    d.last[a] = fwd ? high[a] : 0;
    d.stride[a] = fwd ? 1 : -1;
    float face = (float)d.cell[a] + (fwd ? 1.f : 0.f);
    float inv_slope = slope == 0.f ? 1.f : 1.f / slope;
    d.delta[a] = fabsf(inv_slope);
    d.next[a] = (d.cell[a] == d.last[a] || slope == 0.f) ? FLT_MAX : fmaxf((face - org) * inv_slope, 0.f);
  }
  return d;
}
static __device__ bool vol_dda_step(VolDDA &d, const RtVolGrid &vol, const RtNullVol &nv,
                                    float reach, float floor_rate, bool emission,
                                    float scatter_scale, float rate_mult, unsigned &key) {
  key = hash32(key + 0x9e3779b9u);
  float tau = -logf(1.f - ((float)(key >> 9u) + 0.5f) * 0x1p-23f);
  while (tau >= (d.end - d.t) * d.rate) {
    if (d.end >= reach) return false;
    tau = fmaxf(0.f, tau - (d.end - d.t) * d.rate);
    d.t = d.end;
    size_t bi = ((size_t)(unsigned)d.cell[2] * d.dim_y + (unsigned)d.cell[1]) * d.dim_x + (unsigned)d.cell[0];
    BsCamVec4 upper = vol.bounds[bi];
    float mask = saturate(upper.w);
    float scatter = upper.x * mask * nv.sigma_s_scale * scatter_scale;
    float3 absorption = xyz(nv.sigma_a_base) + xyz(nv.sigma_a_scale) * (upper.y * mask);
    float global = fmaxf(nv.majorant, 1.e-6f);
    float bnd = scatter + peak(absorption);
    float rate = fmaxf(1.002f * bnd, fminf(rate_mult * bnd, d.budget));
    if (emission && upper.z * mask > 0.f) rate = fmaxf(rate, d.budget);
    d.rate = rate > 0.f ? fmaxf(fminf(rate, global), scatter > 0.f ? floor_rate : 0.f) : 0.f;
    float edge = fminf(d.next[0], fminf(d.next[1], d.next[2]));
    d.end = fminf(edge, reach);
    for (int a = 0; a < 3; ++a) {
      if (d.next[a] <= d.end) {
        d.cell[a] += d.stride[a];
        d.next[a] = d.cell[a] == d.last[a] ? FLT_MAX : (d.next[a] + d.delta[a]);
      }
    }
  }
  if (!(d.rate > 0.f)) return false;
  d.t = fminf(d.end, d.t + tau / d.rate);
  return d.t < reach;
}
static __device__ float3 vol_hetero_tr_scaled(const RtNullVol &nv, float time, float3 origin,
                                              float3 dir, float dist, unsigned key,
                                              float scatter_scale, float rate_mult, float roulette) {
  if (!(dist > 0.f)) return rgb(1.f);
  const RtVolGrid &vol = frame.vol_grids[nv.vol_slot];
  float3 lp, ld;
  vol_to_local_ray(frame.draws[nv.inst], time, origin, dir, lp, ld);
  float3 tr = rgb(1.f);
  unsigned steps = (nv.flags & 1u) != 0u ? nv.max_steps : (nv.max_steps < 256u ? nv.max_steps : 256u);
  VolDDA d = vol_dda_init(vol, nv, lp, ld, dist, steps);
  for (unsigned i = 0u; i < steps; ++i) {
    if (!vol_dda_step(d, vol, nv, dist, 0.f, false, scatter_scale, rate_mult, key)) break;
    VolHeteroSample h = vol_hetero_sample(vol, nv, lp + ld * d.t);
    tr = tr * component_floor(rgb(1.f) - (rgb(h.s * scatter_scale) + h.a) / d.rate, 0.f);
    float best = peak(tr);
    if (best <= 0.f) return rgb(0.f);
    if (best < roulette) {
      key = hash32(key + 0x6a09e667u);
      if ((key & 3u) != 0u) return rgb(0.f);
      tr = tr * 4.f;
    }
  }
  return tr;
}
static __device__ float3 vol_analytic_null_tau(float3 p, float3 d, float t0, float t1, float time,
                                               unsigned step, unsigned seed, unsigned scaled_k,
                                               float scatter_scale, float rate_mult) {
  if (!frame.null_vol_count) return rgb(1.f);
  float3 tau = rgb(1.f);
  float cur_t = t0;
  unsigned cap = frame.null_vol_count == 1u ? 1u : 16u;
  for (unsigned seg = 0u; seg < cap; ++seg) {
    unsigned k = 0u;
    float s0 = 0.f, s1 = 0.f;
    if (!vol_next_null_box_seg(p, d, 2u, time, cur_t, t1, k, s0, s1)) break;
    const RtNullVol &nv = frame.null_vols[k];
    unsigned skey = vol_shadow_key(p, step + seg, seed);
    if (k == scaled_k)
      tau = tau * vol_hetero_tr_scaled(nv, time, p + d * s0, d, s1 - s0, skey, scatter_scale, rate_mult, 0.05f);
    else
      tau = tau * vol_hetero_tr_scaled(nv, time, p + d * s0, d, s1 - s0, skey, 1.f, 8.f, 0.025f);
    if (peak(tau) <= 0.f) return rgb(0.f);
    cur_t = s1;
  }
  return tau;
}
static __device__ float3 vol_medium_direct(unsigned box_k, float3 p, VolPhaseLobe lobe,
                                           float ux, float uy, float upick, float time,
                                           unsigned seed, float scatter_scale, float rate_mult,
                                           unsigned coverage, unsigned &group_out) {
  group_out = 0u;
  if (!frame.lights && !frame.sky) return rgb(0.f);
  float3 wi, emission;
  float pdf, end = FLT_MAX;
  bool delta = false;
  if (upick < frame.sky_pick || frame.sky_pick == 1.f) {
    emission = dome(ux, uy, wi, pdf);
  } else {
    if (!frame.lights) return rgb(0.f);
    unsigned left = 0u, right = frame.lights - 1u;
    float u = (upick - frame.sky_pick) / (1.f - frame.sky_pick);
    while (left < right) {
      unsigned mid = (left + right) >> 1u;
      if (frame.draws[frame.draws[mid].light].cdf > u) right = mid; else left = mid + 1u;
    }
    const RtDraw &o = frame.draws[frame.draws[left].light];
    group_out = o.group;
    emission = xyz(o.emit);
    pdf = (1.f - frame.sky_pick) * o.pmf;
    if (o.kind == BS_DRAW_DIRECTIONAL) {
      float k = o.cone.x; wi = -xyz(o.z); delta = k >= 1.f;
      if (!delta) {
        float3 x = basis_x(wi);
        float mu = 1.f - ux * (1.f - k);
        wi = wi * mu + (x * cosf(2.f * PI * uy) + cross(wi, x) * sinf(2.f * PI * uy)) * sqrtf(saturate(1.f - mu * mu));
        pdf /= 2.f * PI * (1.f - k);
        emission = emission / (PI * (1.f - k) * (1.f + k));
      }
    } else if (o.kind == BS_DRAW_POINT_LIGHT) {
      emission = point_light(o, p, ux, uy, wi, end);
      if (!(end > 0.f)) return rgb(0.f);
      delta = true;
    } else {
      float density = 1.f;
      float3 at = panel_sample(o, p, ux, uy, density), d = at - p;
      end = sqrtf(dot(d, d));
      if (end < 1.e-8f) return rgb(0.f);
      wi = d / end;
      if (o.one_sided && dot(wi, xyz(o.z)) >= 0.f) return rgb(0.f);
      emission = panel_emission(o, at, -wi);
      pdf = density * panel_area_pdf(o, wi, end);
      delta = !o.mask;
    }
  }
  if (!(pdf > 0.f) || !(peak(emission) > 0.f)) return rgb(0.f);
  float pv = vol_phase_value(lobe, wi);
  if (!(pv > 0.f)) return rgb(0.f);
  if (!visible<false>(p, wi, end, coverage, time)) return rgb(0.f);
  float balance = delta ? 1.f : mis(pdf, pv);
  float3 tau = vol_analytic_null_tau(p, wi, 0.f, end * (1.f - 0x1p-18f), time, 0u, seed, box_k, scatter_scale, rate_mult);
  if (peak(tau) <= 0.f) return rgb(0.f);
  if (frame.vol_fog.has_air) tau = tau * vol_air(p, wi, end, seed + 3u);
  if (frame.vol_fog.has_fire) tau = tau * vol_soot(p, wi, end, time, vol_u01(seed ^ 0x13af7u));
  return tau * emission * (pv * balance / pdf);
}

struct VolStretch {
  float stop, sum, at, mid, heft;
  float3 tr, part, lost, glow;
};
static __device__ VolStretch vol_walk_medium(const RtVolGrid &vol, const RtNullVol &nv,
                                             float3 lp, float3 ld, float reach, unsigned key,
                                             bool gather, bool terminal, bool apart,
                                             float3 &weight, float3 &sum, float scatter_scale,
                                             float3 &emit_sum) {
  VolStretch st = {};
  st.stop = -1.f; st.tr = weight;
  unsigned steps = nv.max_steps;
  VolDDA d = vol_dda_init(vol, nv, lp, ld, reach, steps);
  bool emit = nv.emit_scale > 0.f;
  float rate_mult = (gather || terminal || emit) ? 8.f : 1.f;
  if (!gather && !terminal && !emit) d.budget = 0.f;
  float faint = 1.e-3f * peak(weight);
  float floor_rate = gather ? fminf(16.f / fmaxf(reach, 1.e-4f), d.budget) : 0.f;
  for (unsigned i = 0u; i < steps; ++i) {
    if (!vol_dda_step(d, vol, nv, reach, floor_rate, emit, scatter_scale, rate_mult, key)) break;
    float t = d.t, maj = d.rate;
    VolHeteroSample h = vol_hetero_sample(vol, nv, lp + ld * t);
    h.s *= scatter_scale;
    if (gather) {
      float3 part = st.tr * (h.s / maj);
      float amount = peak(part);
      if (amount > 0.f) {
        key = hash32(key + 0x2545f491u);
        st.sum += amount;
        if (((float)(key >> 9u) + 0.5f) * 0x1p-23f * st.sum < amount) {
          st.part = part / amount; st.at = t;
        }
      }
      st.tr = st.tr * component_floor(rgb(1.f) - (rgb(h.s) + h.a) / maj, 0.f);
      if (st.stop >= 0.f) {
        if (peak(st.tr) <= faint) {
          key = hash32(key + 0x6a09e667u);
          if ((key >> 31u) != 0u) break;
          st.tr = st.tr * 2.f;
        }
        continue;
      }
    }
    if (emit) {
      float3 glow = weight * (h.e / maj);
      if (apart) { st.glow = st.glow + glow; st.mid += t * peak(glow); st.heft += peak(glow); }
      else { sum = sum + glow; emit_sum = emit_sum + glow; }
    }
    if (!terminal) {
      key = hash32(key + 0x85ebca6bu);
      if (((float)(key >> 9u) + 0.5f) * 0x1p-23f < saturate(h.s / maj)) {
        st.stop = t;
        if (gather) continue;
        break;
      }
    }
    float3 loss = terminal ? (rgb(h.s) + h.a) / maj : (maj > h.s ? h.a / (maj - h.s) : rgb(1.f));
    float3 keep = component_floor(rgb(1.f) - loss, 0.f);
    if (apart) {
      float3 gone = weight * (rgb(1.f) - keep);
      st.lost = st.lost + gone; st.mid += t * peak(gone); st.heft += peak(gone);
    }
    weight = weight * keep;
    if (peak(weight) <= 0.f) break;
  }
  return st;
}

// --- Full Volumetric Path Integrator (__raygen__volume) ---
struct VolSample { float3 total, diffuse, sky, eye_vol, eye_tr; RtGuide guide; };

static __device__ VolSample path_volume(Ray ray, float3 forward, unsigned pixel, Net net, BsCamVec4 *groups) {
  VolSample s = {};
  s.guide.id = miss; s.guide.tint = vec(rgb(1.f)); s.guide.z = 60000.f; s.guide.rough = -1.f;
  s.eye_tr = rgb(1.f);
  float3 weight = rgb(1.f), share = rgb(0.f), first = rgb(0.f), fire_share = rgb(1.f);
  unsigned limit = (unsigned)frame.camera.quality.y, scatters = 0u;
  Glass glass{};
  bool follow = !frame.camera.quality.z, fog_path = true;
  float apparent = 0.f, fog_dist = 0.f, fog_op = 0.f;
  float3 tint = rgb(1.f);
  unsigned coverage = hash32(net.seed + net.sample * 0x85ebca6bu);
  float time = net.time();
  float pdf = 0.f, width = 0.f, spread = 2.f * frame.camera.eye.w / (float)frame.height;
  const RtVolFog &vf = frame.vol_fog;
  for (unsigned depth = 0u; depth <= limit; ++depth) {
    bool terminal = depth == limit;
    unsigned key = 12u * depth;
    Hit hit = intersect<false>(ray, glass.mask, coverage, time, false);
    float hit_t = hit.id == miss ? FLT_MAX : hit.t;
    if (glass.inside == miss && vf.has_fire) {
      float3 before = s.total;
      vol_flame(ray, hit_t, time, net.draw(key + 12u), pdf > 0.f ? fire_share : rgb(1.f), weight, s.total);
      record_group(groups, 0u, s.total - before);
      if (!depth) s.eye_vol = s.eye_vol + (s.total - before);
    }
    if (glass.inside == miss && vf.has_air && !frame.null_vol_count)
      weight = weight * vol_air_world(ray.o, ray.d, hit_t, hash32(net.seed + net.sample * 53u + key));
    bool first_surf = depth == 0u;
    bool hazy = vf.has_fog && first_surf;
    // Analytic OBB heterogeneous Vol3D/Medium3D transport
    if (frame.null_vol_count && glass.inside == miss) {
      float cur_t = 0.f;
      unsigned cap = frame.null_vol_count == 1u ? 1u : 16u;
      unsigned rkey = hash32(net.seed + key + 0x9e3779b9u * net.sample);
      unsigned air_seed = hash32(net.seed + net.sample * 53u + key);
      int med_act = 0;
      for (unsigned seg = 0u; seg < cap; ++seg) {
        unsigned bk = 0u;
        float s0 = 0.f, s1 = 0.f;
        if (!vol_next_null_box_seg(ray.o, ray.d, glass.mask, time, cur_t, hit_t, bk, s0, s1)) break;
        if (vf.has_air && s0 > cur_t)
          weight = weight * vol_air_world(ray.o + ray.d * cur_t, ray.d, s0 - cur_t, air_seed + seg);
        const RtNullVol &nv = frame.null_vols[bk];
        const RtVolGrid &vol = frame.vol_grids[nv.vol_slot];
        VolPhaseLobe base_lobe = vol_phase_lobe(nv, ray.d), lobe = base_lobe;
        bool lit = (nv.flags & 1u) != 0u;
        bool gather = lit && !terminal && first_surf && glass.mask == 1u;
        bool can_sim = !gather && nv.emit_scale <= 0.f;
        float sim_sc = can_sim ? vol_sim_scale(base_lobe, scatters) : 1.f;
        if (sim_sc < 1.f) { lobe.g = 0.f; lobe.back = 0.f; lobe.share = 0.f; }
        float3 seg_org = ray.o + ray.d * s0;
        float3 lp, ld;
        vol_to_local_ray(frame.draws[nv.inst], time, seg_org, ray.d, lp, ld);
        unsigned wk = seg == 0u ? (rkey ^ 0x51a7c3e5u) : hash32(rkey ^ (seg * 0x9e3779b9u) ^ 0x51a7c3e5u);
        float3 med_emit = rgb(0.f);
        VolStretch st = vol_walk_medium(vol, nv, lp, ld, s1 - s0, wk, gather, terminal, hazy, weight, s.total, sim_sc, med_emit);
        record_group(groups, nv.group, med_emit);
        if (hazy && st.heft > 0.f) {
          float front = 0.f;
          float3 fog_in = vol_fog(ray.o, ray.d, s0 + st.mid / st.heft, 0.f, 0.f, front);
          float3 add = st.lost * (fog_in * front), gl = st.glow * (1.f - front);
          s.total = s.total + add + gl;
          record_group(groups, 0u, add); record_group(groups, nv.group, gl);
          if (glass.mask == 1u) s.eye_vol = s.eye_vol + add;
        }
        bool md_gather = st.sum > 0.f, md_scatter = st.stop >= 0.f && lit && !gather;
        if (st.stop >= 0.f && !gather && hazy)
          vol_fog_veil(ray, 0.f, s0 + st.stop, 0.f, glass.mask == 1u, weight, s.total, fog_op, s.eye_vol, s.eye_tr, groups);
        unsigned next_sc = scatters < nv.max_scatters ? (scatters + 1u) : scatters;
        if (md_gather || md_scatter) {
          float ux = seg == 0u ? net.draw(key + 5u) : vol_u01(wk ^ 0x1b873593u);
          float uy = seg == 0u ? net.draw(key + 6u) : vol_u01(wk ^ 0x85ebca6bu);
          float uz = seg == 0u ? net.draw(key + 7u) : vol_u01(wk ^ 0xc2b2ae35u);
          float3 md_scale = weight;
          if (md_gather) {
            float front = 0.f;
            if (hazy) (void)vol_fog(ray.o, ray.d, s0 + st.at, 0.f, 0.f, front);
            md_scale = st.part * ((1.f - front) * st.sum);
          }
          float3 md_pos = seg_org + ray.d * (md_gather ? st.at : st.stop);
          float md_sim = md_gather ? 1.f : (can_sim ? vol_sim_scale(base_lobe, next_sc) : 1.f);
          float md_rate = md_gather ? 8.f : 2.f;
          unsigned md_grp = 0u;
          float3 md = md_scale * vol_medium_direct(bk, md_pos, lobe, ux, uy, uz, time, hash32(wk ^ 0x7f4a7c15u), md_sim, md_rate, coverage, md_grp);
          s.total = s.total + md;
          record_group(groups, md_grp, md);
        }
        if (st.stop >= 0.f) {
          float t_stop = s0 + st.stop;
          if (gather && hazy)
            vol_fog_veil(ray, 0.f, t_stop, 0.f, glass.mask == 1u, weight, s.total, fog_op, s.eye_vol, s.eye_tr, groups);
          width += t_stop * spread; spread = fmaxf(spread, 0.35f);
          glass.mask = 4u;
          float3 np = seg_org + ray.d * st.stop;
          float3 nd = vol_phase_sample(lobe, net.draw(key + 8u), net.draw(key + 9u), net.draw(key + 10u));
          ray = {np, nd};
          pdf = lit ? vol_phase_value(lobe, nd) : 0.f;
          if (pdf > 0.f) fire_share = rgb(1.f);
          follow = false; fog_path = false;
          if (scatters < nv.max_scatters) { ++scatters; ++limit; }
          if (lit) {
            bool deep = scatters >= 8u;
            float keep = fminf(1.f, (deep ? 1.f : 4.f) * peak(weight));
            float urr = deep ? vol_u01(rkey ^ 0xbe5466cfu) : net.draw(key + 11u);
            if (urr >= keep) { med_act = 2; break; }
            weight = weight / keep;
          }
          med_act = 1; break;
        }
        cur_t = s1;
      }
      if (med_act == 1) continue;
      if (med_act == 2) break;
      if (vf.has_air && hit_t > cur_t)
        weight = weight * vol_air_world(ray.o + ray.d * cur_t, ray.d, hit_t - cur_t, air_seed + 17u);
    }
    if (first_surf && glass.mask == 1u) s.eye_tr = weight;
    if (hit.id == miss) {
      if (vf.has_fog && vf.fog3.x > 0.f) {
        if (hazy) vol_fog_veil(ray, 0.f, fmaxf(0.f, vf.fog3.x), 0.f, glass.mask == 1u, weight, s.total, fog_op, s.eye_vol, s.eye_tr, groups);
        else if (!terminal && fog_path && glass.inside == miss)
          vol_fog_veil(ray, 0.f, fmaxf(0.f, vf.fog3.x - fog_dist), fog_dist, false, weight, s.total, fog_op, s.eye_vol, s.eye_tr, groups);
      }
      float3 sky = weight * escaped<false>(ray.d, pdf, pixel, first_surf, terminal, groups, weight);
      s.total = s.total + sky;
      if (first_surf && glass.mask == 1u) s.sky = sky;
      break;
    }
    glass.attenuate(weight, hit.t);
    if (follow) {
      glass.attenuate(tint, hit.t);
      apparent += hit.t / (glass.inside == miss ? 1.f : frame.draws[glass.inside].material.medium.w);
    }
    const RtDraw &o = frame.draws[hit.id];
    if (first_surf) { s.guide.id = hit.id; s.guide.z = hit.t * dot(ray.d, forward); }
    if (depth == 1u) s.guide.second = hit.t;
    if (hazy) {
      vol_fog_veil(ray, 0.f, hit.t, 0.f, glass.mask == 1u, weight, s.total, fog_op, s.eye_vol, s.eye_tr, groups);
      fog_dist = hit.t;
    } else if (!terminal && fog_path && glass.inside == miss && vf.has_fog) {
      vol_fog_veil(ray, 0.f, hit.t, fog_dist, false, weight, s.total, fog_op, s.eye_vol, s.eye_tr, groups);
      fog_dist += hit.t;
    }
    if (o.kind || (!terminal && !o.maps.emission && peak(xyz(o.emit)) > 0.f)) {
      float ratio = pdf > 0.f && o.kind ? mis(pdf, panel_pdf<false>(o, ray.d, hit.t, ray.o)) : 1.f;
      if (!o.one_sided || dot(xyz(o.z), ray.d) < 0.f) {
        float3 emitted = weight * panel_emission(o, ray.o + ray.d * hit.t, -ray.d) * ratio;
        s.total = s.total + emitted;
        record_group(groups, o.group, emitted);
      }
      break;
    }
    if (terminal) break;
    float3 wo = -ray.d;
    PoseFrame pf = pose_frame(o, time);
    Surface f = surface<false>(o, pf, hit, wo, time);
    Shaded sh = {xyz(o.base), xyz(o.emit), o.base.w, o.emit.w, o.coat_rough, o.maps.water};
    width += spread * hit.t;
    float ao = texture_material(o, pf, sh, f, hit, wo, width, depth ? rgb(0.f) : forward, time);
    if (o.maps.emission) { float3 em = weight * sh.emit; s.total = s.total + em; record_group(groups, o.group, em); }
    float residual = net.draw(key + 11u);
    bool transmit = glass.select(o.material, residual);
    bool cover = follow && transmit && o.material.transmission >= 1.f && o.material.rough <= 0.06f &&
                 !(o.maps.normal && o.maps.normal_strength > 0.f);
    if (first_surf || (follow && !cover)) {
      if (depth) { s.guide.id = hit.id; s.guide.z = apparent; }
      s.guide.normal = vec(f.n); s.guide.local = vec(f.local);
      s.guide.tint = vec(component_floor(tint * clipped(sh.albedo) * (ao + (1.f - ao) * sh.metallic), 0.002f));
      s.guide.rough = sh.rough;
    }
    if (transmit) {
      if (first_surf || follow) { s.guide.tint = vec(rgb(1.f)); s.guide.rough = -0.5f; }
      if (!glass.step(o, f, hit.id, net, depth, limit, ray, weight, s.total, spread, groups)) break;
      if (cover && glass.mask != 1u) s.guide.id = reflected_guide;
      follow = cover && glass.mask == 1u;
      pdf = 0.f;
      continue;
    }
    follow = false; glass.mask = 4u;
    Bsdf b = closure(sh.albedo, sh.metallic, sh.rough, o.base_ior, o.coat, sh.coat_rough, o.coat_ior, o.coat_kr,
                     o.specular, dot(f.n, wo), (const float2 *)frame.energy, o.material.anisotropy, f.tangent, f.n, wo, ao, sh.water);
    bool last = depth + 1u == limit && !(depth && (frame.lights || frame.sky) && b.ps + b.pc > 0.f && !vf.has_fire);
    float water = 0.f, ct;
    if (sh.water > 0.f) water = sh.water * glass_fresnel(saturate(dot(wo, f.g)), 1.f / 1.333f, ct);
    DirectSample ds = direct_propose<false>(f, b, wo, net, key, last);
    float3 lamp_rad = rgb(0.f), lamp_diff = rgb(0.f);
    if (ds.ok && visible<false>(f.p, ds.wi, ds.end, coverage, time)) {
      float3 tr = rgb(1.f);
      unsigned sseed = hash32(net.seed + net.sample * 53u + key);
      if (frame.null_vol_count) tr = tr * vol_analytic_null_tau(f.p, ds.wi, 0.f, ds.end * (1.f - 0x1p-18f), time, 0u, sseed, ~0u, 1.f, 8.f);
      if (vf.has_air) tr = tr * vol_air(f.p, ds.wi, ds.end, sseed + 3u);
      if (vf.has_fire) tr = tr * vol_soot(f.p, ds.wi, ds.end, time, vol_u01(sseed ^ 0x13af7u));
      lamp_rad = ds.rad * tr; lamp_diff = ds.diff * tr;
    }
    float3 fire_diff = rgb(0.f), fire_rad = vf.has_fire ? vol_thermal(f, b, wo, net, depth, time, last, coverage, fire_diff) : rgb(0.f);
    float3 ws = weight * (1.f - water);
    s.total = s.total + ws * (lamp_rad + fire_rad);
    record_group(groups, ds.group, ws * lamp_rad);
    if (peak(fire_rad) > 0.f) record_group(groups, 0u, ws * fire_rad);
    if (first_surf) { s.diffuse = ws * (lamp_diff + fire_diff); first = s.total; }
    if (last) break;
    if (water > 0.f) {
      float p = fminf(0.95f, fmaxf(water, 0.56f * sh.water));
      if (residual < p) {
        weight = weight * (water / p);
        ray = {f.p, ray.d - f.g * (2.f * dot(ray.d, f.g))};
        pdf = 0.f; continue;
      }
      residual = (residual - p) / (1.f - p);
      weight = weight * ((1.f - water) / (1.f - p));
    }
    float z = net.draw(key + 10u);
    float3 wi = scatter(b, f.n, wo, net.draw(key + 8u), net.draw(key + 9u), z);
    if (dot(wi, f.g) <= 0.f) break;
    float3 diff;
    float3 value = evaluate(b, f.n, wo, wi, &pdf, &diff);
    if (!(pdf > 1.e-9f)) break;
    if (vf.has_fire) {
      float3 spec = value - diff;
      fire_share = (spec * vol_fire_cone(b, f.n, wo, wi)) / component_floor(value, 1.e-12f);
    }
    if (first_surf) share = diff / component_floor(value, 1.e-10f);
    weight = weight * (value / pdf);
    if (!(peak(weight) > 0.f)) break;
    if (depth >= 2u) {
      float survive = fminf(0.96f, sqrtf(peak(weight)));
      if (residual >= survive) break;
      weight = weight / survive;
    }
    float br = z < b.pc ? b.gloss : (z < b.pc + b.ps ? sh.rough * sh.rough : 1.f);
    fog_path = fog_path && z < b.pc + b.ps && br < 0.25f;
    spread = fmaxf(spread, 0.32f * br);
    ray = {f.p, wi};
  }
  s.diffuse = component_min(s.total, component_floor(s.diffuse + (s.total - first) * share, 0.f));
  return s;
}

extern "C" __global__ void __raygen__volume() {
  uint3 index = optixGetLaunchIndex();
  unsigned i = index.y * frame.width + index.x;
  const BsCamera &c = frame.camera;
  Net net = {hash32(i + (unsigned)c.temporal.x * 0x9e3779b9u), 0u};
  unsigned count = (unsigned)c.quality.x, seconds = 0u, guides = 0u;
  Moments diffuse = {}, glossy = {};
  RtGuide guide = {}; guide.id = reflected_guide;
  float3 sky = rgb(0.f), eye_vol = rgb(0.f), eye_tr = rgb(0.f), matte = rgb(0.f);
  BsCamVec4 *groups = frame.groups ? frame.groups + 8ull * i : nullptr;
  if (groups) for (unsigned k = 0u; k < 8u; ++k) groups[k] = vec(rgb(0.f));
  Contribution high[2] = {};
  float third = 0.f, mean = 0.f, m2 = 0.f;
  bool mixed = false;
  for (; net.sample < count; ++net.sample) {
    float3 forward;
    Ray ray = primary(index.x, index.y, net, forward);
    VolSample s = path_volume(ray, forward, i, net, groups);
    if (frame.media) { eye_vol = eye_vol + s.eye_vol; sky = sky + s.sky; eye_tr = eye_tr + s.eye_tr; }
    if (frame.matte && s.guide.id < frame.count) {
      unsigned g = frame.draws[s.guide.id].matte;
      matte = matte + make_float3(g == 1u, g == 2u, g == 3u);
    }
    float n = (float)(net.sample + 1u);
    if (guide.id == reflected_guide) {
      guide = s.guide; guides = 1u; seconds = guide.second > 0.f ? 1u : 0u;
    } else if (frame.guide && s.guide.id != reflected_guide) {
      float samples = (float)(++guides);
      mixed |= s.guide.id != guide.id;
      guide.normal = vec(xyz(guide.normal) + (xyz(s.guide.normal) - xyz(guide.normal)) / samples);
      guide.tint = vec(xyz(guide.tint) + (xyz(s.guide.tint) - xyz(guide.tint)) / samples);
      guide.z += (s.guide.z - guide.z) / samples;
      guide.rough += (s.guide.rough - guide.rough) / samples;
      if (s.guide.second > 0.f) guide.second += (s.guide.second - guide.second) / (float)(++seconds);
    }
    if (!frame.glossy) s.diffuse = s.total;
    diffuse.accumulate(s.diffuse);
    if (frame.glossy) glossy.accumulate(s.total - s.diffuse);
    if (c.limits.x && peak(s.total) > third) {
      Contribution next = {s.total, s.diffuse};
      for (unsigned j = 0u; j < 2u; ++j) if (peak(next.value) > peak(high[j].value)) {
        Contribution tmp = high[j]; high[j] = next; next = tmp;
      }
      third = peak(next.value);
    }
    if (c.tuning.z > 0.f && guide.rough >= 0.f) {
      float lum = dot(s.total, make_float3(0.2126f, 0.7152f, 0.0722f)), delta = lum - mean;
      mean += delta / n; m2 += delta * (lum - mean);
      float tol = c.tuning.z * fmaxf(0.004f, mean);
      if (n >= c.limits.w && (net.sample & 3u) == 3u && m2 <= (float)net.sample * n * tol * tol) {
        count = net.sample + 1u; break;
      }
    }
  }
  if (c.limits.x && count >= 4u) {
    float knee = fmaxf(c.limits.x, 4.f * third);
    for (unsigned j = 0u; j < 2u; ++j) if (peak(high[j].value) > knee) {
      float t = knee / peak(high[j].value), scale = t * (2.f - t);
      float3 d = high[j].diff, g = high[j].value - d;
      diffuse.accumulate(d, -1.f); diffuse.accumulate(d * scale);
      if (frame.glossy) { glossy.accumulate(g, -1.f); glossy.accumulate(g * scale); }
    }
  }
  float scale = c.quality.w / (float)count;
  if (frame.media) {
    frame.media[3u * i] = vec(eye_vol * scale);
    frame.media[3u * i + 1u] = vec(sky * scale);
    frame.media[3u * i + 2u] = vec(clipped(eye_tr / (float)count));
  }
  if (frame.matte) frame.matte[i] = vec(matte / (float)count);
  if (groups) for (unsigned k = 0u; k < 8u; ++k) groups[k] = vec(xyz(groups[k]) * scale);
  frame.output[i] = diffuse.resolve(count);
  if (frame.glossy) frame.glossy[i] = glossy.resolve(count);
  if (frame.guide) {
    if (mixed) { guide.id = miss - 1u; if (!frame.keep_tint) guide.tint = vec(rgb(1.f)); }
    frame.guide[i] = guide;
  }
}
