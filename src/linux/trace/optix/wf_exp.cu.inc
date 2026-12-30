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
  if (valid) {
    b = wf_hit_bin(q.hit_id[tid]);
    my_off = atomicAdd(&s_cnt[b], 1u);
  }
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
  if (valid) {
    b = wf_ray_bin(q.b_rd[cbuf][tid]);
    my_off = atomicAdd(&s_cnt[b], 1u);
  }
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
static __device__ DirectSample wf_direct_eval_u(const Surface &s, const Bsdf &b, float3 wo,
                                                float a, float v, float pick, bool last) {
  DirectSample out = {};
  float3 wi, emission;
  float pdf, end = FLT_MAX, specular = 1.f;
  bool delta = false;
  if (pick < frame.sky_pick || frame.sky_pick == 1.f) {
    emission = dome(a, v, wi, pdf);
  } else {
    if (!frame.lights) return out;
    unsigned left = 0u, right = frame.lights - 1u;
    float u = (pick - frame.sky_pick) / (1.f - frame.sky_pick);
    while (left < right) {
      unsigned mid = (left + right) / 2u;
      if (frame.draws[frame.draws[mid].light].cdf > u) right = mid; else left = mid + 1u;
    }
    const RtDraw &o = frame.draws[frame.draws[left].light];
    out.group = o.group;
    emission = xyz(o.emit);
    pdf = (1.f - frame.sky_pick) * o.pmf;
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
      pdf = density * panel_area_pdf(o, wi, end);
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

static __device__ DirectSample wf_direct_restir(const Surface &f, const Bsdf &b, float3 wo,
                                                Net net, unsigned pixel, unsigned hid, float gz,
                                                bool last, const WfQueues &q) {
  constexpr unsigned M = 8u;
  unsigned rseed = hash32(net.seed ^ (net.sample * 0x9e3779b9u) ^ 0x51ed270bu);
  DirectSample best_ds = {};
  float best_ua = 0.f, best_uv = 0.f, best_up = 0.f, best_phat = 0.f, wsum = 0.f;
  for (unsigned m = 0u; m < M; ++m) {
    float ua = wf_u01(rseed + m * 4u + 1u);
    float uv = wf_u01(rseed + m * 4u + 2u);
    float up = ((float)m + wf_u01(rseed + m * 4u + 3u)) * (1.f / (float)M);
    DirectSample cand = wf_direct_eval_u(f, b, wo, ua, uv, up, last);
    float phat = cand.ok ? wf_lum(cand.rad) : 0.f;
    if (phat > 0.f) {
      wsum += phat;
      if (!best_ds.ok || wf_u01(rseed + m * 4u + 4u) * wsum < phat) {
        best_ds = cand; best_ua = ua; best_uv = uv; best_up = up; best_phat = phat;
      }
    }
  }
  float cur_w = (best_ds.ok && best_phat > 0.f) ? (wsum / ((float)M * best_phat)) : 0.f;
  unsigned total_m = M;
  // Temporal reservoir reuse (visibility-verified: prev_res.w > 0 only if shadow ray passed).
  if (q.prev_res && g_temp.prev_draws) {
    float3 pn;
    float3 pp = wf_prev_world_pos(f.point, hid, g_temp, f.n, pn);
    float sx, sy, pz;
    if (wf_project_cam(g_temp.prev_cam, frame.width, frame.height, pp, sx, sy, pz)) {
      unsigned qx = (unsigned)sx, qy = (unsigned)sy;
      WfReservoir pr = q.prev_res[qy * frame.width + qx];
      unsigned pm = pr.m_id & 0xFFu, pid = pr.m_id >> 8u;
      if (pm > 0u && pid == hid && pr.w > 0.f && isfinite(pr.w) &&
          fabsf(pr.z - pz) <= 0.05f * fmaxf(pz, 0.01f) &&
          dot(wf_unpack_nrm(pr.n_pack), pn) >= 0.90f) {
        unsigned cm = pm > 16u ? 16u : pm;
        DirectSample pds = wf_direct_eval_u(f, b, wo, pr.ua, pr.uv, pr.upick, last);
        float p_phat = pds.ok ? wf_lum(pds.rad) : 0.f;
        float c_wt = cur_w * best_phat * (float)M;
        float p_wt = pr.w * p_phat * (float)cm;
        float sum_wt = c_wt + p_wt;
        total_m = M + cm;
        if (sum_wt > 0.f) {
          if (wf_u01(rseed + 61u) * sum_wt < p_wt) {
            best_ds = pds; best_ua = pr.ua; best_uv = pr.uv; best_up = pr.upick; best_phat = p_phat;
          }
          cur_w = best_phat > 0.f ? (sum_wt / ((float)total_m * best_phat)) : 0.f;
        }
      }
    }
  }
  if (q.cur_res && net.sample == 0u) {
    // Store negative w pending shadow visibility confirmation in wf_shadow_commit.
    WfReservoir out_r = {best_ua, best_uv, best_up, (best_ds.ok && cur_w > 0.f) ? -cur_w : 0.f,
                         best_phat, gz,
                         ((hid & 0x00FFFFFFu) << 8u) | (total_m > 24u ? 24u : total_m),
                         wf_pack_nrm(f.n)};
    q.cur_res[pixel] = out_r;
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

static __device__ void wf_guide_deposit(const WfQueues &q, float3 p, float3 dir, float3 rad) {
  if (!q.guide_write) return;
  float l = wf_lum(rad);
  if (!(l > 1.e-5f) || !isfinite(l)) return;
  float capped = fminf(l, 25.f);
  unsigned c = wf_guide_cell(p, q.guide_cell);
  atomicAdd(&q.guide_write[c * WfGuideBins + wf_guide_bin(dir)], capped);
}

static __device__ bool wf_guide_scatter(const WfQueues &q, float3 p, float3 n,
                                        float u0, float u1, float u2,
                                        float3 &wi, float &guide_pdf) {
  if (!q.guide_read) return false;
  unsigned c = wf_guide_cell(p, q.guide_cell);
  const float *bins = q.guide_read + c * WfGuideBins;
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

static __device__ bool wf_guide_pdf_eval(const WfQueues &q, float3 p, float3 n,
                                         float3 wi, float &guide_pdf) {
  guide_pdf = 0.f;
  if (!q.guide_read) return false;
  unsigned c = wf_guide_cell(p, q.guide_cell);
  const float *bins = q.guide_read + c * WfGuideBins;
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
