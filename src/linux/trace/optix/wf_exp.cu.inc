// Experimental wavefront kernels: barrier-free warp compaction, 16-bin hit-class/instance
// bucketing, 16-cone bounce-ray sorting, GPU ReSTIR-DI (M=8 RIS + analytic motion-vector
// temporal reservoir reuse), and 3D spatial-hash 8-bin directional path guiding.
// Included inside wavefront.cu.inc.

extern "C" { __constant__ WfTemporalParams g_temp; }

static __device__ unsigned wf_warp_alloc(bool want, unsigned *global_counter) {
  if (!want) return 0u;
  unsigned mask = __activemask();
  unsigned lane = threadIdx.x & 31u;
  unsigned leader = __ffs(mask) - 1u;
  unsigned rank = __popc(mask & ((1u << lane) - 1u));
  unsigned base = 0u;
  if (lane == leader) base = atomicAdd(global_counter, __popc(mask));
  return __shfl_sync(mask, base, leader) + rank;
}

static __device__ unsigned wf_hit_bin(unsigned hid) {
  if (hid == miss) return 0u;
  const RtDraw &o = frame.draws[hid];
  if (o.kind) return 1u;
  bool has_tex = (o.maps.albedo | o.maps.normal | o.maps.roughness | o.maps.metal_rough) != 0u;
  return has_tex ? (6u + (hid % 10u)) : (2u + (hid & 3u));
}

static __device__ unsigned wf_ray_bin(BsCamVec4 rd) {
  unsigned oct = (rd.x >= 0.f ? 1u : 0u) | (rd.y >= 0.f ? 2u : 0u) | (rd.z >= 0.f ? 4u : 0u);
  unsigned major = (fabsf(rd.y) > fmaxf(fabsf(rd.x), fabsf(rd.z))) ? 8u : 0u;
  return oct | major;
}

extern "C" __global__ void wf_sort_prefix(WfQueues q) {
  if (threadIdx.x == 0u) {
    unsigned sum = 0u;
    for (unsigned b = 0u; b < 16u; ++b) {
      unsigned c = q.sort_bins[b];
      q.sort_bins[16u + b] = sum;
      q.sort_bins[b] = 0u;
      sum += c;
    }
  }
}

extern "C" __global__ void wf_sort_hits_count(WfQueues q) {
  unsigned active = q.counters[WfCounterActive];
  if (blockIdx.x * blockDim.x >= active) return;
  __shared__ unsigned s_cnt[16];
  if (threadIdx.x < 16u) s_cnt[threadIdx.x] = 0u;
  __syncthreads();
  unsigned tid = blockIdx.x * blockDim.x + threadIdx.x;
  if (tid < active) atomicAdd(&s_cnt[wf_hit_bin(q.hit_id[tid])], 1u);
  __syncthreads();
  if (threadIdx.x < 16u && s_cnt[threadIdx.x])
    atomicAdd(&q.sort_bins[threadIdx.x], s_cnt[threadIdx.x]);
}

extern "C" __global__ void wf_sort_hits_scatter(WfQueues q) {
  unsigned active = q.counters[WfCounterActive];
  if (blockIdx.x * blockDim.x >= active) return;
  __shared__ unsigned s_cnt[16], s_base[16];
  if (threadIdx.x < 16u) s_cnt[threadIdx.x] = 0u;
  __syncthreads();
  unsigned tid = blockIdx.x * blockDim.x + threadIdx.x;
  unsigned b = 0u, my_off = 0u;
  bool valid = tid < active;
  if (valid) { b = wf_hit_bin(q.hit_id[tid]); my_off = atomicAdd(&s_cnt[b], 1u); }
  __syncthreads();
  if (threadIdx.x < 16u && s_cnt[threadIdx.x])
    s_base[threadIdx.x] = atomicAdd(&q.sort_bins[16u + threadIdx.x], s_cnt[threadIdx.x]);
  __syncthreads();
  if (valid) q.sort_idx[s_base[b] + my_off] = tid;
}

extern "C" __global__ void wf_sort_rays_count(WfQueues q, unsigned cbuf) {
  unsigned active = q.counters[WfCounterActive];
  if (blockIdx.x * blockDim.x >= active) return;
  __shared__ unsigned s_cnt[16];
  if (threadIdx.x < 16u) s_cnt[threadIdx.x] = 0u;
  __syncthreads();
  unsigned tid = blockIdx.x * blockDim.x + threadIdx.x;
  if (tid < active) atomicAdd(&s_cnt[wf_ray_bin(q.b_rd[cbuf][tid])], 1u);
  __syncthreads();
  if (threadIdx.x < 16u && s_cnt[threadIdx.x])
    atomicAdd(&q.sort_bins[threadIdx.x], s_cnt[threadIdx.x]);
}

extern "C" __global__ void wf_sort_rays_scatter(WfQueues q, unsigned cbuf) {
  unsigned active = q.counters[WfCounterActive];
  if (blockIdx.x * blockDim.x >= active) return;
  __shared__ unsigned s_cnt[16], s_base[16];
  if (threadIdx.x < 16u) s_cnt[threadIdx.x] = 0u;
  __syncthreads();
  unsigned tid = blockIdx.x * blockDim.x + threadIdx.x;
  unsigned b = 0u, my_off = 0u;
  bool valid = tid < active;
  if (valid) { b = wf_ray_bin(q.b_rd[cbuf][tid]); my_off = atomicAdd(&s_cnt[b], 1u); }
  __syncthreads();
  if (threadIdx.x < 16u && s_cnt[threadIdx.x])
    s_base[threadIdx.x] = atomicAdd(&q.sort_bins[16u + threadIdx.x], s_cnt[threadIdx.x]);
  __syncthreads();
  if (valid) q.sort_idx[s_base[b] + my_off] = tid;
}

// --- Analytic 3D motion-vector helpers (shared by ReSTIR-DI & temporal accum) ---
static __device__ uint32_t wf_pack_nrm(float3 n) {
  float inv = 1.f / fmaxf(1.e-8f, fabsf(n.x) + fabsf(n.y) + fabsf(n.z));
  float ox = n.x * inv, oy = n.y * inv;
  if (n.z < 0.f) {
    float tx = (1.f - fabsf(oy)) * (ox >= 0.f ? 1.f : -1.f);
    float ty = (1.f - fabsf(ox)) * (oy >= 0.f ? 1.f : -1.f);
    ox = tx; oy = ty;
  }
  int16_t ix = (int16_t)fminf(32767.f, fmaxf(-32767.f, ox * 32767.f));
  int16_t iy = (int16_t)fminf(32767.f, fmaxf(-32767.f, oy * 32767.f));
  return ((uint32_t)(uint16_t)ix) | (((uint32_t)(uint16_t)iy) << 16u);
}

static __device__ float3 wf_unpack_nrm(uint32_t p) {
  float ox = (float)(int16_t)(p & 0xFFFFu) * (1.f / 32767.f);
  float oy = (float)(int16_t)(p >> 16u) * (1.f / 32767.f);
  float oz = 1.f - fabsf(ox) - fabsf(oy);
  if (oz < 0.f) {
    float tx = (1.f - fabsf(oy)) * (ox >= 0.f ? 1.f : -1.f);
    float ty = (1.f - fabsf(ox)) * (oy >= 0.f ? 1.f : -1.f);
    ox = tx; oy = ty;
  }
  return unit(make_float3(ox, oy, oz));
}

static __device__ WfGuide wf_pack_guide(float3 n, float rough, float3 tint, float z, unsigned id) {
  __half2 a = __floats2half2_rn(n.x, n.y), b = __floats2half2_rn(n.z, rough);
  __half2 c = __floats2half2_rn(tint.x, tint.y), d = __floats2half2_rn(tint.z, 0.f);
  WfGuide g;
  g.nr0 = *reinterpret_cast<const uint32_t *>(&a); g.nr1 = *reinterpret_cast<const uint32_t *>(&b);
  g.tt0 = *reinterpret_cast<const uint32_t *>(&c); g.tt1 = *reinterpret_cast<const uint32_t *>(&d);
  g.z = z; g.id = id;
  return g;
}
static __device__ RtGuide wf_unpack_guide(const WfGuide &g, float sec) {
  float2 a = __half22float2(*reinterpret_cast<const __half2 *>(&g.nr0));
  float2 b = __half22float2(*reinterpret_cast<const __half2 *>(&g.nr1));
  float2 c = __half22float2(*reinterpret_cast<const __half2 *>(&g.tt0));
  float2 d = __half22float2(*reinterpret_cast<const __half2 *>(&g.tt1));
  RtGuide r = {};
  r.normal = {a.x, a.y, b.x, 0.f}; r.tint = {c.x, c.y, d.x, 0.f};
  r.z = g.z; r.rough = b.y; r.second = sec; r.id = g.id;
  return r;
}
static __device__ void wf_store_guide16(WfGuide16 *dst, unsigned slot, float3 n, float3 tint, float z, unsigned id) {
  uint32_t pn = dot(n, n) < 1e-8f ? 0x80008000u : wf_pack_nrm(n);
  __half2 a = __floats2half2_rn(tint.x, tint.y), b = __floats2half2_rn(tint.z, fminf(z, 65000.f));
  reinterpret_cast<uint4 *>(dst)[slot] = make_uint4(pn, *reinterpret_cast<const uint32_t *>(&a),
                                                    *reinterpret_cast<const uint32_t *>(&b), id);
}
static __device__ RtGuide wf_load_guide16(const WfGuide16 *src, unsigned slot) {
  uint4 u = reinterpret_cast<const uint4 *>(src)[slot];
  float3 n = u.x == 0x80008000u ? rgb(0.f) : wf_unpack_nrm(u.x);
  float2 a = __half22float2(*reinterpret_cast<const __half2 *>(&u.y));
  float2 b = __half22float2(*reinterpret_cast<const __half2 *>(&u.z));
  RtGuide r = {};
  r.normal = {n.x, n.y, n.z, 0.f}; r.tint = {a.x, a.y, b.x, 0.f}; r.z = b.y; r.id = u.w;
  return r;
}

static __device__ float3 wf_prev_world_pos(float3 pw, unsigned id, const WfTemporalParams &tp,
                                           float3 nrm, float3 &prev_nrm) {
  prev_nrm = nrm;
  if (id >= tp.draw_count || id >= tp.prev_draw_count || !tp.cur_draws || !tp.prev_draws)
    return pw;
  const RtDraw &cd = tp.cur_draws[id], &pd = tp.prev_draws[id];
  // Exact local coords via dual basis (dual_i . col_j = delta_ij * scale_i):
  float3 d = pw - xyz(cd.origin);
  float dx = dot(xyz(cd.x), xyz(cd.dual_x));
  float dy = dot(xyz(cd.y), xyz(cd.dual_y));
  float dz = dot(xyz(cd.z), xyz(cd.dual_z));
  if (fabsf(dx) < 1.e-12f || fabsf(dy) < 1.e-12f || fabsf(dz) < 1.e-12f) return pw;
  float3 loc = make_float3(dot(d, xyz(cd.dual_x)) / dx,
                           dot(d, xyz(cd.dual_y)) / dy,
                           dot(d, xyz(cd.dual_z)) / dz);
  float3 nl = make_float3(dot(nrm, xyz(cd.x)), dot(nrm, xyz(cd.y)), dot(nrm, xyz(cd.z)));
  prev_nrm = unit(xyz(pd.dual_x) * nl.x + xyz(pd.dual_y) * nl.y + xyz(pd.dual_z) * nl.z);
  return xyz(pd.origin) + xyz(pd.x) * loc.x + xyz(pd.y) * loc.y + xyz(pd.z) * loc.z;
}

static __device__ bool wf_project_cam(const BsCamera &c, uint32_t w, uint32_t h,
                                      float3 p, float &sx, float &sy, float &pz) {
  float3 eye = xyz(c.eye), target = xyz(c.target);
  float3 fwd = unit(target - eye);
  float3 q = p - eye;
  pz = dot(q, fwd);
  if (!(pz > 1.e-5f)) return false;
  float3 r = right_axis(fwd, c.bank.x);
  float3 up = cross(r, fwd);
  float inv_slope = (float)h / fmaxf(1.e-8f, 2.f * pz * c.eye.w);
  sx = 0.5f * (float)w + dot(q, r) * inv_slope;
  sy = 0.5f * (float)h - dot(q, up) * inv_slope;
  return sx >= 0.f && sx < (float)w && sy >= 0.f && sy < (float)h;
}

// --- GPU ReSTIR-DI: M=8 stratified RIS + analytic temporal reservoir reuse ---
static __device__ __noinline__ DirectSample wf_direct_eval_u(const Surface &s, const Bsdf &b, float3 wo,
                                                             float a, float v, float pick, bool last) {
  DirectSample out = {};
  float3 wi, emission;
  float pdf, end = FLT_MAX, specular = 1.f;
  bool delta = false;
  if (pick < frame.sky_pick || frame.sky_pick == 1.f) {
    emission = dome(a, v, wi, pdf);
  } else {
    if (!frame.lights) return out;
    float u = (pick - frame.sky_pick) / (1.f - frame.sky_pick);
    unsigned obj_id = 0u;
    float pick_pmf = 0.f;
    if (frame.light_tree) {
      if (!lt_sample_light(frame.light_tree, s.p, s.n, u, obj_id, pick_pmf)) return out;
    } else {
      unsigned left = 0u, right = frame.lights - 1u;
      while (left < right) {
        unsigned mid = (left + right) / 2u;
        if (frame.draws[frame.draws[mid].light].cdf > u) right = mid; else left = mid + 1u;
      }
      obj_id = frame.draws[left].light;
      pick_pmf = (1.f - frame.sky_pick) * frame.draws[obj_id].pmf;
    }
    const RtDraw &o = frame.draws[obj_id];
    out.group = o.group;
    emission = xyz(o.emit);
    pdf = pick_pmf;
    if (o.kind == BS_DRAW_DIRECTIONAL) {
      float k = o.cone.x;
      wi = -xyz(o.z);
      delta = k >= 1.f;
      if (!delta) {
        float3 x = basis_x(wi);
        float mu = 1.f - a * (1.f - k);
        wi = wi * mu + (x * cosf(2.f * PI * v) + cross(wi, x) * sinf(2.f * PI * v)) * sqrtf(saturate(1.f - mu * mu));
        pdf /= 2.f * PI * (1.f - k);
        emission = emission / (PI * (1.f - k) * (1.f + k));
      }
    } else if (o.kind == BS_DRAW_POINT_LIGHT) {
      emission = point_light(o, s.p, a, v, wi, end);
      if (!(end > 0.f)) return out;
      specular = o.specular;
      delta = true;
    } else {
      float density = 1.f;
      float3 at = panel_sample(o, s.p, a, v, density), d = at - s.p;
      end = sqrtf(dot(d, d));
      if (end < 1.e-8f) return out;
      wi = d / end;
      if (o.one_sided && dot(wi, xyz(o.z)) >= 0.f) return out;
      emission = panel_emission(o, at, -wi);
      pdf = density * panel_area_pdf_pick(o, pick_pmf, wi, end);
      delta = !o.mask;
      specular = o.specular;
    }
  }
  if (!(pdf > 0.f) || dot(wi, s.g) <= 0.f || dot(wi, s.n) <= 0.f) return out;
  float other;
  float3 diff;
  float3 response = evaluate(b, s.n, wo, wi, &other, &diff);
  if (specular != 1.f) response = diff + (response - diff) * specular;
  float3 flux = emission * ((last || delta ? 1.f : mis(pdf, other)) / pdf);
  float3 rad = response * flux;
  if (!(peak(rad) > 0.f)) return out;
  out.wi = wi; out.rad = rad; out.diff = diff * flux; out.end = end; out.ok = true;
  return out;
}

static __device__ float wf_u01(unsigned h) { return ((hash32(h) >> 9u) + 0.5f) * 0x1p-23f; }
static __device__ float wf_lum(float3 c) { return 0.2126f * c.x + 0.7152f * c.y + 0.0722f * c.z; }

// Pure non-temporal single-frame M-candidate RIS: zero temporal state, deterministic, unbiased.
static __device__ __noinline__ DirectSample wf_direct_ris(const Surface &f, const Bsdf &b, float3 wo,
                                                          Net net, unsigned key, bool last, unsigned ris_m) {
  unsigned M = ris_m >= 2u ? ris_m : 4u;
  unsigned rseed = hash32(net.seed ^ (net.sample * 0x9e3779b9u) ^ (key * 0x85ebca6bu) ^ 0x27d4eb2du);
  DirectSample best = {};
  float best_phat = 0.f, wsum = 0.f, inv_m = 1.f / (float)M;
  for (unsigned m = 0u; m < M; ++m) {
    float ua = wf_u01(rseed + m * 4u + 1u);
    float uv = wf_u01(rseed + m * 4u + 2u);
    float up = ((float)m + wf_u01(rseed + m * 4u + 3u)) * inv_m;
    DirectSample cand = wf_direct_eval_u(f, b, wo, ua, uv, up, last);
    float phat = cand.ok ? wf_lum(cand.rad) : 0.f;
    if (phat > 0.f) {
      wsum += phat;
      if (!best.ok || wf_u01(rseed + m * 4u + 4u) * wsum < phat) { best = cand; best_phat = phat; }
    }
  }
  if (!best.ok || !(best_phat > 0.f)) { best.ok = false; return best; }
  float w = wsum / ((float)M * best_phat);
  if (!(w > 0.f) || !isfinite(w)) { best.ok = false; return best; }
  best.rad = best.rad * w;
  best.diff = best.diff * w;
  return best;
}

static __device__ bool wf_restir_valid_nb(WfReservoir pr, unsigned hid, float pz,
                                          float3 pn, float rough, float alb_l,
                                          float3 &out_n, unsigned &out_m) {
  unsigned pm = pr.m_id & 0x3Fu;
  unsigned pr_r5 = (pr.m_id >> 6u) & 0x1Fu;
  unsigned pr_a5 = (pr.m_id >> 11u) & 0x1Fu;
  unsigned pid = pr.m_id >> 16u;
  if (!pm || pid != hid || !isfinite(pr.w)) return false;
  if (fabsf(pr.z - pz) > 0.045f * fmaxf(pz, 0.01f)) return false;
  if (fabsf((float)pr_r5 * (1.f / 31.f) - rough) > 0.16f) return false;
  float pa = (float)pr_a5 * (1.f / 31.f);
  if (fabsf(pa - sqrtf(saturate(alb_l))) > 0.16f) return false;
  out_n = wf_unpack_nrm(pr.n_pack);
  if (dot(out_n, pn) < 0.90f) return false;
  out_m = pm;
  return true;
}

static __device__ void wf_restir_spiral(unsigned idx, int &dx, int &dy) {
  int8_t ox = 0, oy = 0;
  switch (idx) {
    case 1u: ox = 1; oy = 0; break;
    case 2u: ox = -1; oy = 0; break;
    case 3u: ox = 0; oy = 1; break;
    case 4u: ox = 0; oy = -1; break;
    case 5u: ox = 2; oy = 1; break;
    case 6u: ox = -2; oy = -1; break;
    case 7u: ox = 1; oy = -2; break;
    case 8u: ox = -1; oy = 2; break;
    case 9u: ox = 2; oy = -2; break;
    case 10u: ox = -2; oy = 2; break;
    case 11u: ox = 0; oy = 3; break;
    default: break;
  }
  dx = (int)ox; dy = (int)oy;
}

static __device__ __noinline__ DirectSample wf_direct_restir(const Surface &f, const Bsdf &b, float3 wo,
                                                             float rough, float alb_l, Net net, unsigned pixel,
                                                             unsigned hid, float gz, bool last,
                                                             WfReservoir *cur_res, const WfReservoir *prev_res,
                                                             unsigned restir_m) {
  unsigned M = restir_m ? restir_m : 8u;
  unsigned rseed = hash32(net.seed ^ (net.sample * 0x9e3779b9u) ^ 0x51ed270bu);
  DirectSample best_ds = {};
  float best_ua = 0.f, best_uv = 0.f, best_up = 0.f, best_phat = 0.f, wsum = 0.f;
  float inv_m = 1.f / (float)M;
  // Probe temporal neighbor first so we know immediately whether to run M (temporal hit)
  // or 2*M (disocclusion / cut / frame-0 boost) fresh RIS candidates in ONE single loop!
  WfReservoir pr = {};
  float3 pp = f.point, prev_n = f.n;
  unsigned pm = 0u;
  bool found_nb = false;
  if (prev_res && g_temp.prev_draws && hid < 0xFFFFu) {
    float3 pn;
    pp = wf_prev_world_pos(f.point, hid, g_temp, f.n, pn);
    float sx, sy, pz;
    if (wf_project_cam(g_temp.prev_cam, frame.width, frame.height, pp, sx, sy, pz)) {
      int qx0 = (int)sx, qy0 = (int)sy;
      int w_i = (int)frame.width, h_i = (int)frame.height;
      unsigned primary_tap = net.sample == 0u ? 0u : (1u + ((net.sample + (rseed & 7u)) % 11u));
      unsigned n_taps = primary_tap == 0u ? 1u : 2u;
      for (unsigned ti = 0u; ti < n_taps && !found_nb; ++ti) {
        int dx = 0, dy = 0;
        wf_restir_spiral(ti == 0u ? primary_tap : 0u, dx, dy);
        int qx = qx0 + dx, qy = qy0 + dy;
        if (qx < 0 || qx >= w_i || qy < 0 || qy >= h_i) continue;
        WfReservoir cand_r = prev_res[(unsigned)qy * frame.width + (unsigned)qx];
        if (wf_restir_valid_nb(cand_r, hid, pz, pn, rough, alb_l, prev_n, pm)) {
          pr = cand_r;
          found_nb = true;
        }
      }
    }
  }
  unsigned n_fresh = found_nb ? M : (M * 2u);
  for (unsigned m = 0u; m < n_fresh; ++m) {
    unsigned stratum = m < M ? m : (m - M);
    float ua = wf_u01(rseed + m * 4u + 1u);
    float uv = wf_u01(rseed + m * 4u + 2u);
    float up = ((float)stratum + wf_u01(rseed + m * 4u + 3u)) * inv_m;
    DirectSample cand = wf_direct_eval_u(f, b, wo, ua, uv, up, last);
    float phat = cand.ok ? wf_lum(cand.rad) : 0.f;
    if (phat > 0.f) {
      wsum += phat;
      if (!best_ds.ok || wf_u01(rseed + m * 4u + 4u) * wsum < phat) {
        best_ds = cand; best_ua = ua; best_uv = uv; best_up = up; best_phat = phat;
      }
    }
  }
  float cur_w = (best_ds.ok && best_phat > 0.f) ? (wsum / ((float)n_fresh * best_phat)) : 0.f;
  unsigned total_m = n_fresh;
  // Exact Pairwise MIS temporal merge (including occluded pr.w <= 0 reservoirs as valid
  // zero-radiance samples with weight cm so visibility reuse introduces zero brightness bias).
  if (found_nb) {
    unsigned max_cm = rough < 0.12f ? 4u : (rough < 0.28f ? 6u : 8u);
    unsigned cm = pm > max_cm ? max_cm : pm;
    float pr_w = (pr.w > 0.f && pr.phat > 0.f) ? pr.w : 0.f;
    DirectSample pds = {};
    float p_c_of_q = 0.f;
    if (pr_w > 0.f) {
      pds = wf_direct_eval_u(f, b, wo, pr.ua, pr.uv, pr.upick, last);
      p_c_of_q = pds.ok ? wf_lum(pds.rad) : 0.f;
    }
    float p_q_of_c = best_phat;
    if (best_ds.ok && best_phat > 0.f) {
      Surface prev_s = {pp, prev_n, prev_n, f.local, f.tangent, pp, f.front};
      float3 prev_wo = unit(xyz(g_temp.prev_cam.eye) - pp);
      if (dot(prev_wo, prev_n) > 0.f) {
        DirectSample cds_p = wf_direct_eval_u(prev_s, b, prev_wo, best_ua, best_uv, best_up, last);
        p_q_of_c = cds_p.ok ? wf_lum(cds_p.rad) : 0.f;
      } else {
        p_q_of_c = 0.f;
      }
    }
    float mc_den = (float)M * best_phat + (float)cm * p_q_of_c;
    float mq_den = (float)M * p_c_of_q + (float)cm * pr.phat;
    float m_c = mc_den > 1.e-12f ? (((float)M * best_phat) / mc_den) : 1.f;
    float m_q = (pr_w > 0.f && mq_den > 1.e-12f) ? (((float)cm * pr.phat) / mq_den) : 0.f;
    float w_c = m_c * best_phat * cur_w;
    float w_q = m_q * p_c_of_q * pr_w;
    float w_tot = w_c + w_q;
    total_m = M + cm;
    if (w_tot > 0.f) {
      if (wf_u01(rseed + 61u) * w_tot < w_q) {
        best_ds = pds; best_ua = pr.ua; best_uv = pr.uv; best_up = pr.upick; best_phat = p_c_of_q;
      }
      cur_w = best_phat > 0.f ? (w_tot / best_phat) : 0.f;
    } else {
      best_ds.ok = false;
      cur_w = 0.f;
    }
  }
  if (cur_res && net.sample == 0u && hid < 0xFFFFu) {
    // Store negative w pending shadow visibility confirmation in wf_shadow_commit.
    // Occluded shadow rays leave w <= 0, which the next frame treats as a valid zero-weight
    // reservoir (pr_w = 0, pm > 0) so visibility filtering never biases direct illumination.
    unsigned r5 = (unsigned)fminf(31.f, fmaxf(0.f, rough * 31.f + 0.5f));
    unsigned a5 = (unsigned)fminf(31.f, fmaxf(0.f, sqrtf(saturate(alb_l)) * 31.f + 0.5f));
    unsigned m_cap = total_m > 16u ? 16u : total_m;
    WfReservoir out_r = {best_ua, best_uv, best_up, (best_ds.ok && cur_w > 0.f) ? -cur_w : 0.f,
                         best_phat, gz,
                         ((hid & 0xFFFFu) << 16u) | ((a5 & 0x1Fu) << 11u) |
                         ((r5 & 0x1Fu) << 6u) | (m_cap & 0x3Fu),
                         wf_pack_nrm(f.n)};
    cur_res[pixel] = out_r;
  }
  if (!best_ds.ok || !(cur_w > 0.f) || !isfinite(cur_w)) { best_ds.ok = false; return best_ds; }
  best_ds.rad = best_ds.rad * cur_w;
  best_ds.diff = best_ds.diff * cur_w;
  return best_ds;
}

// --- GPU 3D Spatial-Hash 8-Bin Directional Path Guide ---
static __device__ unsigned wf_guide_cell(float3 p, float cell) {
  float inv = 1.f / fmaxf(cell, 1.e-4f);
  uint32_t ix = (uint32_t)(int32_t)floorf(p.x * inv);
  uint32_t iy = (uint32_t)(int32_t)floorf(p.y * inv);
  uint32_t iz = (uint32_t)(int32_t)floorf(p.z * inv);
  return hash32(ix * 73856093u ^ iy * 19349663u ^ iz * 83492791u) & (WfGuideCells - 1u);
}

static __device__ unsigned wf_guide_bin(float3 d) {
  return (d.x >= 0.f ? 1u : 0u) | (d.y >= 0.f ? 2u : 0u) | (d.z >= 0.f ? 4u : 0u);
}

static __device__ void wf_guide_deposit(float *guide_write, float guide_cell, float3 p, float3 dir, float3 rad) {
  if (!guide_write) return;
  float l = wf_lum(rad);
  if (!(l > 1.e-5f) || !isfinite(l)) return;
  float capped = fminf(l, 25.f);
  unsigned c = wf_guide_cell(p, guide_cell);
  atomicAdd(&guide_write[c * WfGuideBins + wf_guide_bin(dir)], capped);
}

static __device__ bool wf_guide_scatter(const float *guide_read, float guide_cell, float3 p, float3 n,
                                        float u0, float u1, float u2,
                                        float3 &wi, float &guide_pdf) {
  if (!guide_read) return false;
  unsigned c = wf_guide_cell(p, guide_cell);
  const float *bins = guide_read + c * WfGuideBins;
  float w[8], sum = 0.f, mx = 0.f;
  for (unsigned b = 0u; b < 8u; ++b) {
    float3 ctr = make_float3((b & 1u) ? 0.577f : -0.577f,
                             (b & 2u) ? 0.577f : -0.577f,
                             (b & 4u) ? 0.577f : -0.577f);
    float v = (dot(ctr, n) > -0.25f) ? (bins[b] + 0.02f) : 0.f;
    w[b] = v; sum += v; if (v > mx) mx = v;
  }
  if (!(sum > 0.25f) || mx < 0.25f * sum) return false;
  // Pick octant proportional to learned irradiance, uniform solid angle within octant (PI/2 sr).
  float target = u2 * sum, acc = 0.f;
  unsigned pick = 0u;
  for (unsigned b = 0u; b < 8u; ++b) {
    acc += w[b];
    if (acc >= target) { pick = b; break; }
  }
  float z = u0, phi = 0.5f * PI * u1, r = sqrtf(fmaxf(0.f, 1.f - z * z));
  float sx = (pick & 1u) ? 1.f : -1.f;
  float sy = (pick & 2u) ? 1.f : -1.f;
  float sz = (pick & 4u) ? 1.f : -1.f;
  wi = unit(make_float3(sx * r * cosf(phi), sy * z, sz * r * sinf(phi)));
  guide_pdf = (w[pick] / sum) * (2.f / PI);
  return true;
}

static __device__ bool wf_guide_pdf_eval(const float *guide_read, float guide_cell, float3 p, float3 n,
                                         float3 wi, float &guide_pdf) {
  guide_pdf = 0.f;
  if (!guide_read) return false;
  unsigned c = wf_guide_cell(p, guide_cell);
  const float *bins = guide_read + c * WfGuideBins;
  float sum = 0.f, mx = 0.f, wb = 0.f;
  unsigned pick = wf_guide_bin(wi);
  for (unsigned b = 0u; b < 8u; ++b) {
    float3 ctr = make_float3((b & 1u) ? 0.577f : -0.577f,
                             (b & 2u) ? 0.577f : -0.577f,
                             (b & 4u) ? 0.577f : -0.577f);
    float v = (dot(ctr, n) > -0.25f) ? (bins[b] + 0.02f) : 0.f;
    sum += v; if (v > mx) mx = v;
    if (b == pick) wb = v;
  }
  if (!(sum > 0.25f) || mx < 0.25f * sum) return false;
  guide_pdf = (wb / sum) * (2.f / PI);
  return true;
}
