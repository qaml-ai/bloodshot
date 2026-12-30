// Pure CUDA staged wavefront path-tracing kernels (V3: L2-resident compact 24B guide,
// separate 4B path_second, direct0/indirect split, launch-bounds occupancy tuning).
#define BS_WAVEFRONT_CUDA 1
#include <cuda_fp16.h>
#include <float.h>
#include "wf_packet.h"

extern "C" { __constant__ RtLaunch frame; }

constexpr float PI = 3.14159265358979323846f;
constexpr unsigned miss = ~0u;
static constexpr unsigned reflected_guide = miss - 2u;
static constexpr unsigned wf_skipped = miss - 3u;

static __device__ float3 xyz(BsCamVec4 a) { return make_float3(a.x, a.y, a.z); }
static __device__ BsCamVec4 vec(float3 a, float w = 0.f) { return {a.x, a.y, a.z, w}; }
static __device__ float3 rgb(float a) { return make_float3(a, a, a); }
static __device__ float3 operator+(float3 a, float3 b) { return make_float3(a.x + b.x, a.y + b.y, a.z + b.z); }
static __device__ float3 operator-(float3 a, float3 b) { return make_float3(a.x - b.x, a.y - b.y, a.z - b.z); }
static __device__ float3 operator-(float3 a) { return make_float3(-a.x, -a.y, -a.z); }
static __device__ float3 operator*(float3 a, float3 b) { return make_float3(a.x * b.x, a.y * b.y, a.z * b.z); }
static __device__ float3 operator*(float3 a, float b) { return make_float3(a.x * b, a.y * b, a.z * b); }
static __device__ float3 operator/(float3 a, float b) { return a * (1.f / b); }
static __device__ float3 operator/(float3 a, float3 b) { return make_float3(a.x / b.x, a.y / b.y, a.z / b.z); }
static __device__ float dot(float3 a, float3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
static __device__ float3 cross(float3 a, float3 b) {
  return make_float3(a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x);
}
static __device__ float3 unit(float3 v) { return v * rsqrtf(fmaxf(1.e-32f, dot(v, v))); }
static __device__ float peak(float3 a) { return fmaxf(a.x, fmaxf(a.y, a.z)); }
static __device__ float saturate(float x) { return fminf(1.f, fmaxf(0.f, x)); }

static __device__ WfGuide wf_pack_guide(float3 n, float rough, float3 tint, float z, unsigned id) {
  __half2 a = __floats2half2_rn(n.x, n.y), b = __floats2half2_rn(n.z, rough);
  __half2 c = __floats2half2_rn(tint.x, tint.y), d = __floats2half2_rn(tint.z, 0.f);
  WfGuide g;
  g.nr0 = *reinterpret_cast<const uint32_t *>(&a);
  g.nr1 = *reinterpret_cast<const uint32_t *>(&b);
  g.tt0 = *reinterpret_cast<const uint32_t *>(&c);
  g.tt1 = *reinterpret_cast<const uint32_t *>(&d);
  g.z = z;
  g.id = id;
  return g;
}
static __device__ RtGuide wf_unpack_guide(const WfGuide &g, float sec) {
  float2 a = __half22float2(*reinterpret_cast<const __half2 *>(&g.nr0));
  float2 b = __half22float2(*reinterpret_cast<const __half2 *>(&g.nr1));
  float2 c = __half22float2(*reinterpret_cast<const __half2 *>(&g.tt0));
  float2 d = __half22float2(*reinterpret_cast<const __half2 *>(&g.tt1));
  RtGuide r = {};
  r.normal = {a.x, a.y, b.x, 0.f};
  r.tint = {c.x, c.y, d.x, 0.f};
  r.z = g.z;
  r.rough = b.y;
  r.second = sec;
  r.id = g.id;
  return r;
}

#include "sampling.cu.inc"
#include "bsdf.cu.inc"
#include "motion.h"

struct Hit { unsigned id, tri; float u, v, t; };

static __device__ float offset(float p, float n) {
  if (fabsf(p) < 0x1p-5f) return p + n * 0x1p-16f;
  return __uint_as_float(__float_as_uint(p) + (int)(256 * n) * (p < 0 ? -1 : 1));
}
static __device__ float3 load3(const float *v) { return make_float3(v[0], v[1], v[2]); }
static __device__ void load_vertex(const float *v, float3 &pos, float3 &nrm) {
  const float4 *q = reinterpret_cast<const float4 *>(v);
  float4 p0 = q[0], p1 = q[1];
  pos = make_float3(p0.x, p0.y, p0.z);
  nrm = make_float3(p0.w, p1.x, p1.y);
}
static __device__ float3 normal_xform(float3 dx, float3 dy, float3 dz, float3 v) {
  return unit(dx * v.x + dy * v.y + dz * v.z);
}
static __device__ float3 valid_reflection(float3 g, float3 wo, float3 n) {
  float3 r = n * (2.f * dot(wo, n)) - wo;
  float rng = dot(r, g), threshold = fminf(.08f, fmaxf(0.f, dot(wo, g)));
  if (rng >= threshold) return n;
  float3 proj = r - g * rng;
  float3 rn = dot(proj, proj) > 1.e-12f ? unit(proj) * sqrtf(1.f - threshold * threshold) + g * threshold : g;
  float3 h = wo + rn;
  return dot(h, h) > 1.e-8f ? unit(h) : g;
}
struct Surface { float3 p, g, n, local, tangent, point; bool front; };
template<bool rigid>
static __device__ Surface surface(const RtDraw &o, const PoseFrame &pf, Hit h, float3 wo, float time) {
  const unsigned *span = frame.spans + 4u * o.mesh;
  const unsigned *ix = frame.indices + span[2] + 3u * h.tri;
  const float *a = frame.vertices + 8ull * (span[0] + ix[0]);
  const float *b = frame.vertices + 8ull * (span[0] + ix[1]);
  const float *c = frame.vertices + 8ull * (span[0] + ix[2]);
  float3 va, na, vb, nb, vc, nc;
  if constexpr (rigid) {
    load_vertex(a, va, na);
    load_vertex(b, vb, nb);
    load_vertex(c, vc, nc);
  } else {
    unsigned count = span[1];
    if (!(count & BS_SPAN_MOVING)) {
      load_vertex(a, va, na);
      load_vertex(b, vb, nb);
      load_vertex(c, vc, nc);
    } else {
      va = vertex_at(a, count, time); na = vertex_at(a + 3, count, time);
      vb = vertex_at(b, count, time); nb = vertex_at(b + 3, count, time);
      vc = vertex_at(c, count, time); nc = vertex_at(c + 3, count, time);
    }
  }
  float3 ab = vb - va, ac = vc - va;
  float3 bx = rigid ? xyz(o.x) : pf.x;
  float3 by = rigid ? xyz(o.y) : pf.y;
  float3 bz = rigid ? xyz(o.z) : pf.z;
  float3 bo = rigid ? xyz(o.origin) : pf.origin;
  float3 edge = bx * ab.x + by * ab.y + bz * ab.z;
  float3 other = bx * ac.x + by * ac.y + bz * ac.z;
  float3 g = unit(cross(edge, other));
  float3 n = normal_xform(rigid ? xyz(o.dual_x) : pf.dual_x,
                          rigid ? xyz(o.dual_y) : pf.dual_y,
                          rigid ? xyz(o.dual_z) : pf.dual_z,
                          na + (nb - na) * h.u + (nc - na) * h.v);
  if (dot(n, n) < .5f) n = g;
  bool front = dot(n, wo) >= 0.f;
  if (!front) n = -n;
  if (dot(g, wo) < 0.f) g = -g;
  n = valid_reflection(g, wo, n);
  float3 tangent = !rigid && (o.material.anisotropy || o.maps.normal)
                     ? material_tangent(bx, by, bz, a, b, c, ab, ac, n) : rgb(0.f);
  float3 q = va + ab * h.u + ac * h.v;
  float3 p = bo + bx * q.x + by * q.y + bz * q.z;
  return {make_float3(offset(p.x, g.x), offset(p.y, g.y), offset(p.z, g.z)), g, n, q, tangent, p, front};
}

template<bool rigid>
static __device__ bool visible(float3, float3, float, unsigned, float) { return true; }

#include "texture.cu.inc"
#include "light.cu.inc"

static __device__ float wf_fresnel_water(float ci) {
  float eta = 1.f / 1.333f;
  ci = saturate(ci);
  float ct = sqrtf(saturate(1.f - eta * eta * (1.f - ci * ci)));
  if (ct <= 0.f) return 1.f;
  float s = (eta * ci - ct) / (eta * ci + ct), p = (eta * ct - ci) / (eta * ct + ci);
  return .5f * (s * s + p * p);
}

static __device__ unsigned wf_block_alloc(bool want, unsigned *shared_cnt, unsigned *shared_base,
                                          unsigned *global_counter) {
  if (threadIdx.x == 0u) *shared_cnt = 0u;
  __syncthreads();
  unsigned local_off = 0u;
  if (want) {
    unsigned mask = __activemask();
    unsigned lane = threadIdx.x & 31u;
    unsigned leader = __ffs(mask) - 1u;
    unsigned rank = __popc(mask & ((1u << lane) - 1u));
    unsigned wbase = 0u;
    if (lane == leader) wbase = atomicAdd(shared_cnt, __popc(mask));
    local_off = __shfl_sync(mask, wbase, leader) + rank;
  }
  __syncthreads();
  if (threadIdx.x == 0u) {
    unsigned total = *shared_cnt;
    *shared_base = total ? atomicAdd(global_counter, total) : 0u;
  }
  __syncthreads();
  return *shared_base + local_off;
}

#include "wf_exp.cu.inc"

extern "C" __global__ void wf_next_depth(WfQueues q) {
  if (threadIdx.x == 0u) {
    q.counters[WfCounterActive] = q.counters[WfCounterNext];
    q.counters[WfCounterNext] = 0u;
    q.counters[WfCounterShadow] = 0u;
  }
}

extern "C" __global__ void wf_init_tile(WfQueues q, unsigned tile_count) {
  unsigned lp = blockIdx.x * blockDim.x + threadIdx.x;
  if (lp >= tile_count) return;
  WfPixel p = {};
  p.guide.id = reflected_guide;
  q.pix[lp] = p;
  if (frame.groups) {
    BsCamVec4 *gp = q.pix_groups + 8ull * lp;
    for (unsigned k = 0u; k < 8u; ++k) gp[k] = vec(rgb(0.f));
  }
}

template<bool rigid, bool exp_mode>
static __device__ void wf_shade_d0_impl(WfQueues q, unsigned tile_x, unsigned tile_y,
                                        unsigned tw, unsigned th, unsigned sample_base,
                                        unsigned sample_batch) {
  __shared__ unsigned s_sh_cnt, s_sh_base, s_nx_cnt, s_nx_base;
  unsigned tile_count = tw * th;
  bool compact = exp_mode && ((q.wf_flags & WfFlagCompact) != 0u);
  unsigned stride = compact ? q.counters[WfCounterActivePix] : tile_count;
  if (compact && !stride) return;
  unsigned slot = blockIdx.x * blockDim.x + threadIdx.x;
  bool valid = slot < stride * sample_batch;
  bool want_sh = false, want_nx = false;

  float3 sh_p = rgb(0.f), sh_wi = rgb(0.f), sh_rad = rgb(0.f), sh_diff = rgb(0.f);
  float sh_end = 0.f, sh_time = 0.f;
  unsigned sh_grp = 0u, sh_cov = 0u;
  float3 nx_p = rgb(0.f), nx_d = rgb(0.f), nx_w = rgb(0.f);
  float nx_pdf = 0.f, nx_spread = 0.f, nx_width = 0.f;

  if (valid) {
    unsigned hid = q.hit_id[slot];
    if (hid != wf_skipped) {
      unsigned k = slot / stride;
      unsigned tid = slot - k * stride;
      unsigned lp = compact ? q.active_lp[tid] : tid;
      unsigned px = tile_x + (lp % tw), py = tile_y + (lp / tw);
      unsigned pixel = py * frame.width + px;
      unsigned limit = (unsigned)frame.camera.quality.y;
      Net net = {hash32(pixel + (unsigned)frame.camera.temporal.x * 0x9e3779b9u), sample_base + k};
      float3 fwd;
      Ray r = primary(px, py, net, fwd);
      float time = rigid ? 0.f : net.time();
      sh_time = time;
      sh_cov = rigid ? 0u : hash32(net.seed + net.sample * 0x85ebca6bu);
      BsCamVec4 *groups = frame.groups ? q.path_groups + 8ull * slot : nullptr;
      if (groups) for (unsigned j = 0u; j < 8u; ++j) groups[j] = vec(rgb(0.f));

      float3 gn = rgb(0.f), gt = rgb(1.f);
      float gz = 60000.f, gr = -1.f;
      unsigned gid = miss;
      float3 tot = rgb(0.f), shv = rgb(0.f), sky_v = rgb(0.f);

      if (hid == miss) {
        sky_v = escaped(r.d, 0.f, pixel, true, limit == 0u, groups, rgb(1.f));
        tot = sky_v;
      } else {
        Hit hit = {hid, q.hit_tri[slot], q.hit_u[slot], q.hit_v[slot], q.hit_t[slot]};
        const RtDraw &o = frame.draws[hid];
        gid = hid;
        gz = hit.t * dot(r.d, fwd);
        if (o.kind || (limit > 0u && (rigid || !o.maps.emission) && peak(xyz(o.emit)) > 0.f)) {
          if (!o.one_sided || dot(xyz(o.z), r.d) < 0.f) {
            tot = panel_emission(o, r.o + r.d * hit.t, -r.d);
            record_group(groups, o.group, tot);
          }
        } else if (limit > 0u) {
          float3 wo = -r.d;
          PoseFrame pf = {};
          if constexpr (!rigid) pf = pose_frame(o, time);
          Surface f = surface<rigid>(o, pf, hit, wo, time);
          Shaded sh = {xyz(o.base), xyz(o.emit), o.base.w, o.emit.w, o.coat_rough, rigid ? 0.f : o.maps.water};
          float ao = 1.f;
          float spread = rigid ? 0.f : 2.f * frame.camera.eye.w / (float)frame.height;
          float width = rigid ? 0.f : spread * hit.t;
          if constexpr (!rigid) {
            ao = texture_material(o, pf, sh, f, hit, wo, width, fwd, time);
            if (o.maps.emission) {
              tot = sh.emit;
              record_group(groups, o.group, tot);
            }
          }
          gn = f.n;
          gt = component_floor(clipped(sh.albedo) * (ao + (1.f - ao) * sh.metallic), .002f);
          gr = sh.rough;

          float residual = net.draw(11u);
          Bsdf b = closure(sh.albedo, sh.metallic, sh.rough, o.base_ior, o.coat, sh.coat_rough, o.coat_ior,
                           o.coat_kr, o.specular, dot(f.n, wo), (const float2 *)frame.energy,
                           rigid ? 0.f : o.material.anisotropy, f.tangent, f.n, wo, ao, rigid ? 0.f : sh.water);
          bool last = (1u == limit);
          float water = 0.f;
          if constexpr (!rigid) {
            if (sh.water > 0.f) water = sh.water * wf_fresnel_water(dot(wo, f.g));
          }
          DirectSample ds = {};
          if constexpr (exp_mode) {
            ds = (q.wf_flags & WfFlagRestir)
                   ? wf_direct_restir(f, b, wo, sh.rough, wf_lum(gt), net, pixel, hid, gz, last,
                                      q.cur_res, q.prev_res, q.restir_m)
                   : direct_propose(f, b, wo, net, 0u, last);
          } else {
            ds = direct_propose(f, b, wo, net, 0u, last);
          }
          if (ds.ok) {
            float3 rad = ds.rad * (1.f - water);
            if (peak(rad) > 0.f) {
              want_sh = true;
              sh_p = f.p; sh_wi = ds.wi; sh_end = ds.end;
              sh_rad = rad; sh_diff = ds.diff * (1.f - water); sh_grp = ds.group;
            }
          }
          if (!last) {
            bool bounced_water = false;
            float3 weight = rgb(1.f);
            if constexpr (!rigid) {
              if (water > 0.f) {
                float p = fminf(.95f, fmaxf(water, .56f * sh.water));
                if (residual < p) {
                  want_nx = true; bounced_water = true;
                  nx_p = f.p; nx_d = r.d - f.g * (2.f * dot(r.d, f.g));
                  nx_w = weight * (water / p); nx_pdf = 0.f; nx_spread = spread; nx_width = width;
                } else {
                  residual = (residual - p) / (1.f - p);
                  weight = weight * ((1.f - water) / (1.f - p));
                }
              }
            }
            if (!bounced_water) {
              float z = net.draw(10u), u8 = net.draw(8u), u9 = net.draw(9u);
              float3 wi;
              float gpdf = 0.f;
              bool guide_active = false;
              if constexpr (exp_mode) {
                if ((q.wf_flags & WfFlagGuide) && q.guide_read && sh.rough > 0.35f && b.ps + b.pc < 0.55f) {
                  if (z < 0.5f) {
                    guide_active = wf_guide_scatter(q.guide_read, q.guide_cell, f.point, f.n, u8, u9, z * 2.f, wi, gpdf);
                  } else {
                    wi = scatter(b, f.n, wo, u8, u9, (z - 0.5f) * 2.f);
                    guide_active = wf_guide_pdf_eval(q.guide_read, q.guide_cell, f.point, f.n, wi, gpdf);
                  }
                }
              }
              if (!guide_active) wi = scatter(b, f.n, wo, u8, u9, z);
              if (dot(wi, f.g) > 0.f) {
                float npdf = 0.f;
                float3 df = rgb(0.f);
                float3 val = evaluate(b, f.n, wo, wi, &npdf, &df);
                if (guide_active) npdf = 0.5f * npdf + 0.5f * gpdf;
                if (npdf > 1.e-9f) {
                  shv = df / component_floor(val, 1.e-10f);
                  weight = weight * (val / npdf);
                  if (peak(weight) > 0.f) {
                    if constexpr (!rigid) {
                      float br = z < b.pc ? b.gloss : z < b.pc + b.ps ? sh.rough * sh.rough : 1.f;
                      spread = fmaxf(spread, .32f * br);
                    }
                    want_nx = true;
                    nx_p = f.p; nx_d = wi; nx_w = weight;
                    nx_pdf = npdf; nx_spread = spread; nx_width = width;
                  }
                }
              }
            }
          }
        }
      }
      q.direct0[slot] = vec(tot);
      if (q.indirect != q.direct0) q.indirect[slot] = vec(rgb(0.f));
      if (q.diffuse) { q.diffuse[slot] = vec(rgb(0.f)); q.share[slot] = vec(shv); }
      if (q.sky) q.sky[slot] = vec(sky_v);
      if (q.path_guide16) wf_store_guide16(q.path_guide16, slot, gn, gt, gz, gid);
      else if (q.path_guide) q.path_guide[slot] = wf_pack_guide(gn, gr, gt, gz, gid);
      if (q.path_second) q.path_second[slot] = 0.f;
    }
  }
  unsigned limit = (unsigned)frame.camera.quality.y;
  if (limit > 0u) {
    bool warp_alloc = (q.wf_flags & WfFlagWarpAlloc) != 0u;
    unsigned spos = warp_alloc ? wf_warp_alloc(want_sh, q.counters + WfCounterShadow)
                               : wf_block_alloc(want_sh, &s_sh_cnt, &s_sh_base, q.counters + WfCounterShadow);
    if (want_sh) {
      q.sh_o[spos] = vec(sh_p, sh_end);
      q.sh_d[spos] = vec(sh_wi, sh_time);
      q.sh_rad[spos] = vec(sh_rad, __uint_as_float(sh_grp));
      if (q.sh_diff) q.sh_diff[spos] = vec(sh_diff);
      q.sh_slot[spos] = slot;
      if constexpr (!rigid) if (q.sh_cov) q.sh_cov[spos] = sh_cov;
    }
    unsigned npos = warp_alloc ? wf_warp_alloc(want_nx, q.counters + WfCounterNext)
                               : wf_block_alloc(want_nx, &s_nx_cnt, &s_nx_base, q.counters + WfCounterNext);
    if (want_nx) {
      q.b_ro[1][npos] = vec(nx_p, sh_time);
      q.b_rd[1][npos] = vec(nx_d, nx_pdf);
      q.b_w[1][npos] = vec(nx_w, nx_spread);
      q.b_slot[1][npos] = slot;
      if constexpr (!rigid) { q.b_width[1][npos] = nx_width; if (q.b_cov[1]) q.b_cov[1][npos] = sh_cov; }
    }
  }
}

template<bool rigid, bool exp_mode>
static __device__ void wf_shade_dn_impl(WfQueues q, unsigned tile_x, unsigned tile_y,
                                        unsigned tw, unsigned th, unsigned sample_base,
                                        unsigned depth, unsigned cur_buf) {
  unsigned active = q.counters[WfCounterActive];
  if (blockIdx.x * blockDim.x >= active) return;
  __shared__ unsigned s_sh_cnt, s_sh_base, s_nx_cnt, s_nx_base;
  unsigned tid = blockIdx.x * blockDim.x + threadIdx.x;
  bool valid = tid < active;
  unsigned idx = (valid && (q.wf_flags & WfFlagSorted)) ? q.sort_idx[tid] : tid;
  bool want_sh = false, want_nx = false;

  unsigned slot = 0u, sh_grp = 0u, sh_cov = 0u;
  float3 sh_p = rgb(0.f), sh_wi = rgb(0.f), sh_rad = rgb(0.f);
  float sh_end = 0.f, sh_time = 0.f;
  float3 nx_p = rgb(0.f), nx_d = rgb(0.f), nx_w = rgb(0.f);
  float nx_pdf = 0.f, nx_spread = 0.f, nx_width = 0.f;

  if (valid) {
    unsigned tile_count = tw * th;
    bool compact = exp_mode && ((q.wf_flags & WfFlagCompact) != 0u);
    unsigned stride = compact ? q.counters[WfCounterActivePix] : tile_count;
    slot = q.b_slot[cur_buf][idx];
    unsigned k = slot / stride;
    unsigned ltid = slot - k * stride;
    unsigned lp = compact ? q.active_lp[ltid] : ltid;
    unsigned px = tile_x + (lp % tw), py = tile_y + (lp / tw);
    unsigned pixel = py * frame.width + px;
    unsigned limit = (unsigned)frame.camera.quality.y;
    BsCamVec4 ro = q.b_ro[cur_buf][idx];
    BsCamVec4 rd = q.b_rd[cur_buf][idx];
    BsCamVec4 wv = q.b_w[cur_buf][idx];
    float3 ray_o = xyz(ro), ray_d = xyz(rd), weight = xyz(wv);
    float time = rigid ? 0.f : ro.w;
    float pdf = rd.w;
    sh_time = time;
    sh_cov = (rigid || !q.b_cov[cur_buf]) ? 0u : q.b_cov[cur_buf][idx];
    BsCamVec4 *groups = frame.groups ? q.path_groups + 8ull * slot : nullptr;

    unsigned hid = q.hit_id[idx];
    if (hid == miss) {
      float3 sky = weight * escaped(ray_d, pdf, pixel, false, depth == limit, groups, weight);
      BsCamVec4 ind = q.indirect[slot];
      q.indirect[slot] = vec(xyz(ind) + sky);
    } else {
      Hit hit = {hid, q.hit_tri[idx], q.hit_u[idx], q.hit_v[idx], q.hit_t[idx]};
      if (depth == 1u && q.path_second) q.path_second[slot] = hit.t;
      const RtDraw &o = frame.draws[hid];
      if (o.kind || (depth < limit && (rigid || !o.maps.emission) && peak(xyz(o.emit)) > 0.f)) {
        float ratio = pdf && o.kind ? mis(pdf, panel_pdf(o, ray_d, hit.t, ray_o)) : 1.f;
        if (!o.one_sided || dot(xyz(o.z), ray_d) < 0.f) {
          float3 emitted = weight * panel_emission(o, ray_o + ray_d * hit.t, -ray_d) * ratio;
          BsCamVec4 ind = q.indirect[slot];
          q.indirect[slot] = vec(xyz(ind) + emitted);
          record_group(groups, o.group, emitted);
        }
      } else if (depth < limit) {
        float3 wo = -ray_d;
        PoseFrame pf = {};
        if constexpr (!rigid) pf = pose_frame(o, time);
        Surface f = surface<rigid>(o, pf, hit, wo, time);
        Shaded sh = {xyz(o.base), xyz(o.emit), o.base.w, o.emit.w, o.coat_rough, rigid ? 0.f : o.maps.water};
        float ao = 1.f;
        float spread = rigid ? 0.f : wv.w;
        float width = rigid ? 0.f : q.b_width[cur_buf][idx];
        if constexpr (!rigid) {
          width += spread * hit.t;
          ao = texture_material(o, pf, sh, f, hit, wo, width, rgb(0.f), time);
          if (o.maps.emission) {
            float3 emitted = weight * sh.emit;
            BsCamVec4 ind = q.indirect[slot];
            q.indirect[slot] = vec(xyz(ind) + emitted);
            record_group(groups, o.group, emitted);
          }
        }
        Net net = {hash32(pixel + (unsigned)frame.camera.temporal.x * 0x9e3779b9u), sample_base + k};
        unsigned key = 12u * depth;
        float residual = net.draw(key + 11u);
        Bsdf b = closure(sh.albedo, sh.metallic, sh.rough, o.base_ior, o.coat, sh.coat_rough, o.coat_ior,
                         o.coat_kr, o.specular, dot(f.n, wo), (const float2 *)frame.energy,
                         rigid ? 0.f : o.material.anisotropy, f.tangent, f.n, wo, ao, rigid ? 0.f : sh.water);
        bool last = (depth + 1u == limit) && !((frame.lights || frame.sky) && b.ps + b.pc > 0.f);
        float water = 0.f;
        if constexpr (!rigid) {
          if (sh.water > 0.f) water = sh.water * wf_fresnel_water(dot(wo, f.g));
        }
        DirectSample ds = direct_propose(f, b, wo, net, key, last);
        if (ds.ok) {
          float3 rad = weight * (ds.rad * (1.f - water));
          if (peak(rad) > 0.f) {
            if constexpr (exp_mode) {
              if ((q.wf_flags & WfFlagGuide) && depth == 1u)
                wf_guide_deposit(q.guide_write, q.guide_cell, ray_o, ray_d, ds.rad);
            }
            want_sh = true;
            sh_p = f.p; sh_wi = ds.wi; sh_end = ds.end; sh_rad = rad; sh_grp = ds.group;
          }
        }
        if (!last) {
          bool bounced_water = false;
          if constexpr (!rigid) {
            if (water > 0.f) {
              float p = fminf(.95f, fmaxf(water, .56f * sh.water));
              if (residual < p) {
                want_nx = true; bounced_water = true;
                nx_p = f.p; nx_d = ray_d - f.g * (2.f * dot(ray_d, f.g));
                nx_w = weight * (water / p); nx_pdf = 0.f; nx_spread = spread; nx_width = width;
              } else {
                residual = (residual - p) / (1.f - p);
                weight = weight * ((1.f - water) / (1.f - p));
              }
            }
          }
          if (!bounced_water) {
            float z = net.draw(key + 10u);
            float3 wi = scatter(b, f.n, wo, net.draw(key + 8u), net.draw(key + 9u), z);
            if (dot(wi, f.g) > 0.f) {
              float npdf = 0.f;
              float3 df = rgb(0.f);
              float3 val = evaluate(b, f.n, wo, wi, &npdf, &df);
              if (npdf > 1.e-9f) {
                weight = weight * (val / npdf);
                if (peak(weight) > 0.f) {
                  bool alive = true;
                  if (depth >= 2u) {
                    float survive = fminf(.96f, sqrtf(peak(weight)));
                    if (residual >= survive) alive = false;
                    else weight = weight / survive;
                  }
                  if (alive) {
                    if constexpr (!rigid) {
                      float br = z < b.pc ? b.gloss : z < b.pc + b.ps ? sh.rough * sh.rough : 1.f;
                      spread = fmaxf(spread, .32f * br);
                    }
                    want_nx = true;
                    nx_p = f.p; nx_d = wi; nx_w = weight;
                    nx_pdf = npdf; nx_spread = spread; nx_width = width;
                  }
                }
              }
            }
          }
        }
      }
    }
  }
  if (depth < (unsigned)frame.camera.quality.y) {
    bool warp_alloc = (q.wf_flags & WfFlagWarpAlloc) != 0u;
    unsigned spos = warp_alloc ? wf_warp_alloc(want_sh, q.counters + WfCounterShadow)
                               : wf_block_alloc(want_sh, &s_sh_cnt, &s_sh_base, q.counters + WfCounterShadow);
    if (want_sh) {
      q.sh_o[spos] = vec(sh_p, sh_end);
      q.sh_d[spos] = vec(sh_wi, sh_time);
      q.sh_rad[spos] = vec(sh_rad, __uint_as_float(sh_grp));
      q.sh_slot[spos] = slot;
      if constexpr (!rigid) if (q.sh_cov) q.sh_cov[spos] = sh_cov;
    }
    unsigned nbuf = cur_buf ^ 1u;
    unsigned npos = warp_alloc ? wf_warp_alloc(want_nx, q.counters + WfCounterNext)
                               : wf_block_alloc(want_nx, &s_nx_cnt, &s_nx_base, q.counters + WfCounterNext);
    if (want_nx) {
      q.b_ro[nbuf][npos] = vec(nx_p, sh_time);
      q.b_rd[nbuf][npos] = vec(nx_d, nx_pdf);
      q.b_w[nbuf][npos] = vec(nx_w, nx_spread);
      q.b_slot[nbuf][npos] = slot;
      if constexpr (!rigid) { q.b_width[nbuf][npos] = nx_width; if (q.b_cov[nbuf]) q.b_cov[nbuf][npos] = sh_cov; }
    }
  }
}

extern "C" __global__ __launch_bounds__(256, 2)
void wf_shade_d0_rigid(WfQueues q, unsigned tx, unsigned ty, unsigned tw,
                       unsigned th, unsigned sbase, unsigned sbatch) {
  wf_shade_d0_impl<true, false>(q, tx, ty, tw, th, sbase, sbatch);
}
extern "C" __global__ __launch_bounds__(256, 2)
void wf_shade_d0_general(WfQueues q, unsigned tx, unsigned ty, unsigned tw,
                         unsigned th, unsigned sbase, unsigned sbatch) {
  wf_shade_d0_impl<false, false>(q, tx, ty, tw, th, sbase, sbatch);
}
extern "C" __global__ __launch_bounds__(256, 3)
void wf_shade_dn_rigid(WfQueues q, unsigned tx, unsigned ty, unsigned tw,
                       unsigned th, unsigned sbase, unsigned depth, unsigned cbuf) {
  wf_shade_dn_impl<true, false>(q, tx, ty, tw, th, sbase, depth, cbuf);
}
extern "C" __global__ __launch_bounds__(256, 2)
void wf_shade_dn_general(WfQueues q, unsigned tx, unsigned ty, unsigned tw,
                         unsigned th, unsigned sbase, unsigned depth, unsigned cbuf) {
  wf_shade_dn_impl<false, false>(q, tx, ty, tw, th, sbase, depth, cbuf);
}

static __device__ void wf_moment_add(BsCamVec4 &m, float3 c, float sign = 1.f) {
  float3 s = xyz(m) + c * sign;
  float3 lim = component_min(c, rgb(1.e16f));
  m = vec(s, m.w + sign * dot(lim, lim) / 3.f);
}
static __device__ BsCamVec4 wf_moment_resolve(BsCamVec4 m, unsigned count) {
  float3 mean = xyz(m) / (float)count;
  float variance = fmaxf(0.f, m.w / (float)count - dot(mean, mean) / 3.f) / fmaxf(1.f, (float)count - 1.f);
  float exposure = frame.camera.quality.w;
  return vec(mean * exposure, variance * exposure * exposure);
}

static __device__ void wf_fold_batch(WfPixel &p, BsCamVec4 *pg, const WfQueues &q, unsigned lp,
                                     unsigned tile_count, unsigned sbase, unsigned sbatch) {
  const BsCamera &c = frame.camera;
  bool mixed = (p.flags & 1u) != 0u;
  for (unsigned k = 0u; k < sbatch; ++k) {
    unsigned slot = k * tile_count + lp;
    float3 total = xyz(q.direct0[slot]);
    float3 dval = total;
    if (frame.glossy && q.diffuse) {
      float3 ind = xyz(q.indirect[slot]);
      total = total + ind;
      float3 diff = xyz(q.diffuse[slot]);
      float3 share = xyz(q.share[slot]);
      dval = component_min(total, component_floor(diff + ind * share, 0.f));
    }
    RtGuide sg = q.path_guide16 ? wf_load_guide16(q.path_guide16, slot)
                                : wf_unpack_guide(q.path_guide[slot], q.path_second ? q.path_second[slot] : 0.f);
    if (frame.media && q.sky) p.sky_acc = vec(xyz(p.sky_acc) + xyz(q.sky[slot]));
    if (frame.matte && sg.id < frame.count) {
      unsigned mg = frame.draws[sg.id].matte;
      p.matte_acc = vec(xyz(p.matte_acc) + make_float3(mg == 1u, mg == 2u, mg == 3u));
    }
    if (pg) {
      const BsCamVec4 *sgp = q.path_groups + 8ull * slot;
      for (unsigned j = 0u; j < 8u; ++j) pg[j] = vec(xyz(pg[j]) + xyz(sgp[j]));
    }
    unsigned sample = sbase + k;
    float n = (float)(sample + 1u);
    if (p.guide.id == reflected_guide) {
      p.guide = sg; p.guides = 1u; p.seconds = sg.second > 0.f ? 1u : 0u;
    } else if (frame.guide && sg.id != reflected_guide) {
      float samples = (float)(++p.guides);
      mixed |= sg.id != p.guide.id;
      p.guide.normal = vec(xyz(p.guide.normal) + (xyz(sg.normal) - xyz(p.guide.normal)) / samples);
      p.guide.tint = vec(xyz(p.guide.tint) + (xyz(sg.tint) - xyz(p.guide.tint)) / samples);
      p.guide.z += (sg.z - p.guide.z) / samples;
      p.guide.rough += (sg.rough - p.guide.rough) / samples;
      if (sg.second > 0.f) p.guide.second += (sg.second - p.guide.second) / (float)(++p.seconds);
    }
    wf_moment_add(p.diff_sum, dval);
    if (frame.glossy) wf_moment_add(p.gloss_sum, total - dval);
    if (c.limits.x && peak(total) > p.third) {
      float3 nv = total, nd = dval;
      if (peak(nv) > peak(xyz(p.high0_val))) {
        float3 tv = xyz(p.high0_val), td = xyz(p.high0_diff);
        p.high0_val = vec(nv); p.high0_diff = vec(nd); nv = tv; nd = td;
      }
      if (peak(nv) > peak(xyz(p.high1_val))) {
        float3 tv = xyz(p.high1_val), td = xyz(p.high1_diff);
        p.high1_val = vec(nv); p.high1_diff = vec(nd); nv = tv; nd = td;
      }
      p.third = peak(nv);
    }
    p.count = sample + 1u;
    if (c.tuning.z > 0.f && p.guide.rough >= 0.f) {
      float lum = dot(total, make_float3(.2126f, .7152f, .0722f));
      float delta = lum - p.mean;
      p.mean += delta / n;
      p.m2 += delta * (lum - p.mean);
      float tol = c.tuning.z * fmaxf(.004f, p.mean);
      if (n >= c.limits.w && (sample & 3u) == 3u && p.m2 <= (float)sample * n * tol * tol) {
        p.flags |= 2u;
        break;
      }
    }
  }
  if (mixed) p.flags |= 1u;
}

static __device__ void wf_write_pixel(WfPixel &p, const BsCamVec4 *pg, unsigned pixel) {
  const BsCamera &c = frame.camera;
  unsigned count = p.count ? p.count : 1u;
  if (c.limits.x && count >= 4u) {
    float knee = fmaxf(c.limits.x, 4.f * p.third);
    for (unsigned j = 0u; j < 2u; ++j) {
      float3 hv = xyz(j ? p.high1_val : p.high0_val);
      float3 hd = xyz(j ? p.high1_diff : p.high0_diff);
      if (peak(hv) > knee) {
        float t = knee / peak(hv), sc = t * (2.f - t);
        float3 g = hv - hd;
        wf_moment_add(p.diff_sum, hd, -1.f);
        wf_moment_add(p.diff_sum, hd * sc, 1.f);
        if (frame.glossy) {
          wf_moment_add(p.gloss_sum, g, -1.f);
          wf_moment_add(p.gloss_sum, g * sc, 1.f);
        }
      }
    }
  }
  float scale = c.quality.w / (float)count;
  if (frame.media) {
    frame.media[3u * pixel] = vec(rgb(0.f));
    frame.media[3u * pixel + 1u] = vec(xyz(p.sky_acc) * scale);
    frame.media[3u * pixel + 2u] = vec(rgb(1.f));
  }
  if (frame.matte) frame.matte[pixel] = vec(xyz(p.matte_acc) / (float)count);
  if (frame.groups && pg) {
    BsCamVec4 *dst = frame.groups + 8ull * pixel;
    for (unsigned k = 0u; k < 8u; ++k) dst[k] = vec(xyz(pg[k]) * scale);
  }
  frame.output[pixel] = wf_moment_resolve(p.diff_sum, count);
  if (frame.glossy) frame.glossy[pixel] = wf_moment_resolve(p.gloss_sum, count);
  if (frame.guide) {
    if (p.flags & 1u) {
      p.guide.id = miss - 1u;
      if (!frame.keep_tint) p.guide.tint = vec(rgb(1.f));
    }
    frame.guide[pixel] = p.guide;
  }
}

extern "C" __global__ void wf_resolve_single(WfQueues q, unsigned tx, unsigned ty,
                                             unsigned tw, unsigned th, unsigned spp) {
  unsigned tile_count = tw * th, lp = blockIdx.x * blockDim.x + threadIdx.x;
  if (lp >= tile_count) return;
  WfPixel p = {};
  p.guide.id = reflected_guide;
  wf_fold_batch(p, nullptr, q, lp, tile_count, 0u, spp);
  wf_write_pixel(p, nullptr, (ty + lp / tw) * frame.width + (tx + lp % tw));
}
extern "C" __global__ void wf_resolve_single_groups(WfQueues q, unsigned tx, unsigned ty,
                                                    unsigned tw, unsigned th, unsigned spp) {
  unsigned tile_count = tw * th, lp = blockIdx.x * blockDim.x + threadIdx.x;
  if (lp >= tile_count) return;
  WfPixel p = {};
  p.guide.id = reflected_guide;
  BsCamVec4 pg[8];
  for (unsigned j = 0u; j < 8u; ++j) pg[j] = vec(rgb(0.f));
  wf_fold_batch(p, pg, q, lp, tile_count, 0u, spp);
  wf_write_pixel(p, pg, (ty + lp / tw) * frame.width + (tx + lp % tw));
}

extern "C" __global__ void wf_accum(WfQueues q, unsigned tile_count, unsigned sbase, unsigned sbatch) {
  unsigned lp = blockIdx.x * blockDim.x + threadIdx.x;
  if (lp >= tile_count) return;
  WfPixel p = q.pix[lp];
  if (p.flags & 2u) return;
  BsCamVec4 *pg = frame.groups ? q.pix_groups + 8ull * lp : nullptr;
  wf_fold_batch(p, pg, q, lp, tile_count, sbase, sbatch);
  q.pix[lp] = p;
}

extern "C" __global__ void wf_resolve(WfQueues q, unsigned tx, unsigned ty, unsigned tw, unsigned th) {
  unsigned tile_count = tw * th;
  unsigned lp = blockIdx.x * blockDim.x + threadIdx.x;
  if (lp >= tile_count) return;
  WfPixel p = q.pix[lp];
  const BsCamVec4 *pg = frame.groups ? q.pix_groups + 8ull * lp : nullptr;
  unsigned pixel = (ty + lp / tw) * frame.width + (tx + lp % tw);
  wf_write_pixel(p, pg, pixel);
}

#include "wf_exp_post.cu.inc"
