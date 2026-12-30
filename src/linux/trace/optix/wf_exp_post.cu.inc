// Post-fold experimental kernels: experimental shade entry points (ReSTIR /
// path guiding / hit sorting / warp compaction), 2-pass compacting adaptive
// sparse wavefront, and GPU analytic 3D motion-vector linear HDR temporal
// accumulation (before OIDN). Included at the bottom of wavefront.cu.inc.

extern "C" __global__ __launch_bounds__(256, 2)
void wf_shade_d0_exp_rigid(WfQueues q, unsigned tx, unsigned ty, unsigned tw,
                           unsigned th, unsigned sbase, unsigned sbatch) {
  wf_shade_d0_impl<true, true>(q, tx, ty, tw, th, sbase, sbatch);
}
extern "C" __global__ __launch_bounds__(256, 2)
void wf_shade_d0_exp_general(WfQueues q, unsigned tx, unsigned ty, unsigned tw,
                             unsigned th, unsigned sbase, unsigned sbatch) {
  wf_shade_d0_impl<false, true>(q, tx, ty, tw, th, sbase, sbatch);
}
extern "C" __global__ __launch_bounds__(256, 2)
void wf_shade_dn_exp_rigid(WfQueues q, unsigned tx, unsigned ty, unsigned tw,
                           unsigned th, unsigned sbase, unsigned depth, unsigned cbuf) {
  wf_shade_dn_impl<true, true>(q, tx, ty, tw, th, sbase, depth, cbuf);
}
extern "C" __global__ __launch_bounds__(256, 2)
void wf_shade_dn_exp_general(WfQueues q, unsigned tx, unsigned ty, unsigned tw,
                             unsigned th, unsigned sbase, unsigned depth, unsigned cbuf) {
  wf_shade_dn_impl<false, true>(q, tx, ty, tw, th, sbase, depth, cbuf);
}

extern "C" __global__ void wf_pilot_compact(WfQueues q, unsigned tw, unsigned th,
                                            unsigned pilot_spp, float tol) {
  unsigned tile_count = tw * th;
  unsigned lp = blockIdx.x * blockDim.x + threadIdx.x;
  bool need_more = false;
  if (lp < tile_count) {
    WfPixel p = {};
    p.guide.id = reflected_guide;
    BsCamVec4 *pg = frame.groups ? q.pix_groups + 8ull * lp : nullptr;
    if (pg) for (unsigned j = 0u; j < 8u; ++j) pg[j] = vec(rgb(0.f));
    wf_fold_batch(p, pg, q, lp, tile_count, 0u, pilot_spp);
    // Converged if pure uniform sky (all misses, zero variance) OR relative std-error <= tol.
    bool pure_sky = (p.guide.id == miss) && !(p.flags & 1u);
    float n = (float)(p.count ? p.count : 1u);
    float var = (n > 1.f) ? (p.m2 / (n - 1.f)) : 0.f;
    float mean = fmaxf(0.015f, p.mean);
    bool low_var = (p.count >= 4u) && (var <= n * tol * tol * mean * mean);
    if (pure_sky || low_var) {
      p.flags |= 2u;
    } else {
      need_more = true;
    }
    q.pix[lp] = p;
  }
  unsigned pos = wf_warp_alloc(need_more, q.counters + WfCounterActivePix);
  if (need_more) q.active_lp[pos] = lp;
}

extern "C" __global__ void wf_resolve_compact(WfQueues q, unsigned tx, unsigned ty,
                                              unsigned tw, unsigned th,
                                              unsigned pilot_spp, unsigned rem_spp) {
  (void)tx; (void)ty; (void)tw; (void)th;
  unsigned na = q.counters[WfCounterActivePix];
  unsigned tid = blockIdx.x * blockDim.x + threadIdx.x;
  if (tid < na) {
    unsigned lp = q.active_lp[tid];
    WfPixel p = q.pix[lp];
    BsCamVec4 *pg = frame.groups ? q.pix_groups + 8ull * lp : nullptr;
    // Fold compacted Pass-2 slots (slot = k * na + tid) onto Pass-1 WfPixel.
    for (unsigned k = 0u; k < rem_spp; ++k) {
      unsigned slot = k * na + tid;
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
      if (frame.guide && sg.id != reflected_guide) {
        float samples = (float)(++p.guides);
        if (sg.id != p.guide.id) p.flags |= 1u;
        p.guide.normal = vec(xyz(p.guide.normal) + (xyz(sg.normal) - xyz(p.guide.normal)) / samples);
        p.guide.tint = vec(xyz(p.guide.tint) + (xyz(sg.tint) - xyz(p.guide.tint)) / samples);
        p.guide.z += (sg.z - p.guide.z) / samples;
        p.guide.rough += (sg.rough - p.guide.rough) / samples;
        if (sg.second > 0.f) p.guide.second += (sg.second - p.guide.second) / (float)(++p.seconds);
      }
      wf_moment_add(p.diff_sum, dval);
      if (frame.glossy) wf_moment_add(p.gloss_sum, total - dval);
      if (frame.camera.limits.x && peak(total) > p.third) {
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
      p.count = pilot_spp + k + 1u;
    }
    q.pix[lp] = p;
  }
}

extern "C" __global__ void wf_temporal_accum(WfTemporalParams tp) {
  unsigned x = blockIdx.x * blockDim.x + threadIdx.x;
  unsigned y = blockIdx.y * blockDim.y + threadIdx.y;
  if (x >= tp.width || y >= tp.height) return;
  unsigned p = y * tp.width + x;
  BsCamVec4 cur = tp.cur_out[p];
  float3 cc = xyz(cur);
  if (!tp.prev_out || !tp.prev_guide || !tp.cur_guide) {
    tp.save_out[p] = cur;
    tp.cur_hist[p] = 1u;
    return;
  }
  RtGuide cg = tp.cur_guide[p];
  float3 out_c = cc;
  uint16_t hist = 1u;
  // Reconstruct primary world point from (x+0.5, y+0.5) & camera depth cg.z.
  bool ok = false;
  float sx = (float)x, sy = (float)y, pz = cg.z;
  float3 exp_n = xyz(cg.normal);
  if (cg.id < tp.draw_count && cg.z > 0.f && cg.z < 50000.f) {
    const BsCamera &c = tp.cur_cam;
    float3 eye = xyz(c.eye), fwd = unit(xyz(c.target) - eye);
    float3 r = right_axis(fwd, c.bank.x), up = cross(r, fwd);
    float s = c.eye.w / (float)tp.height;
    float3 rd = unit(fwd + (r * (2.f * ((float)x + 0.5f) - (float)tp.width) +
                            up * ((float)tp.height - 2.f * ((float)y + 0.5f))) * s);
    float denom = fmaxf(1.e-5f, dot(rd, fwd));
    float3 pw = eye + rd * (cg.z / denom);
    float3 pp = wf_prev_world_pos(pw, cg.id, tp, xyz(cg.normal), exp_n);
    ok = wf_project_cam(tp.prev_cam, tp.width, tp.height, pp, sx, sy, pz);
  } else if (cg.id == miss) {
    // Sky pixel: project infinite direction through prev camera.
    const BsCamera &c = tp.cur_cam;
    float3 eye = xyz(c.eye), fwd = unit(xyz(c.target) - eye);
    float3 r = right_axis(fwd, c.bank.x), up = cross(r, fwd);
    float s = c.eye.w / (float)tp.height;
    float3 rd = unit(fwd + (r * (2.f * ((float)x + 0.5f) - (float)tp.width) +
                            up * ((float)tp.height - 2.f * ((float)y + 0.5f))) * s);
    ok = wf_project_cam(tp.prev_cam, tp.width, tp.height, xyz(tp.prev_cam.eye) + rd * 1000.f, sx, sy, pz);
  }
  if (ok) {
    float fx = sx - 0.5f, fy = sy - 0.5f;
    int x0 = (int)floorf(fx), y0 = (int)floorf(fy);
    float tx = fx - (float)x0, ty = fy - (float)y0;
    float3 psum = rgb(0.f);
    float wsum = 0.f, hsum = 0.f;
    for (int dy = 0; dy <= 1; ++dy) {
      int qy = y0 + dy;
      if (qy < 0 || qy >= (int)tp.height) continue;
      float wy = dy ? ty : (1.f - ty);
      for (int dx = 0; dx <= 1; ++dx) {
        int qx = x0 + dx;
        if (qx < 0 || qx >= (int)tp.width) continue;
        unsigned q = (unsigned)qy * tp.width + (unsigned)qx;
        RtGuide pg = tp.prev_guide[q];
        if (pg.id != cg.id) continue;
        if (cg.id != miss) {
          if (dot(xyz(pg.normal), exp_n) < 0.90f) continue;
          if (fabsf(pg.z - pz) > 0.05f * fmaxf(pz, 0.01f)) continue;
          float3 dt = xyz(cg.tint) - xyz(pg.tint);
          if (fmaxf(fabsf(dt.x), fmaxf(fabsf(dt.y), fabsf(dt.z))) > 0.16f) continue;
        }
        float w = (dx ? tx : (1.f - tx)) * wy;
        psum = psum + xyz(tp.prev_out[q]) * w;
        hsum += (float)tp.prev_hist[q] * w;
        wsum += w;
      }
    }
    if (wsum > 0.35f) {
      float3 prev_c = psum / wsum;
      // 3x3 neighborhood variance-clipping AABB clamp to prevent ghosting.
      float3 m1 = rgb(0.f), m2 = rgb(0.f);
      float cnt = 0.f;
      for (int dy = -1; dy <= 1; ++dy) {
        int ny = (int)y + dy;
        if (ny < 0 || ny >= (int)tp.height) continue;
        for (int dx = -1; dx <= 1; ++dx) {
          int nx = (int)x + dx;
          if (nx < 0 || nx >= (int)tp.width) continue;
          unsigned np = (unsigned)ny * tp.width + (unsigned)nx;
          if (tp.cur_guide[np].id != cg.id) continue;
          float3 v = xyz(tp.cur_out[np]);
          m1 = m1 + v; m2 = m2 + v * v; cnt += 1.f;
        }
      }
      if (cnt > 0.f) {
        float3 mean = m1 / cnt;
        float3 var = make_float3(fmaxf(0.f, m2.x / cnt - mean.x * mean.x),
                                 fmaxf(0.f, m2.y / cnt - mean.y * mean.y),
                                 fmaxf(0.f, m2.z / cnt - mean.z * mean.z));
        float3 sig = make_float3(sqrtf(var.x), sqrtf(var.y), sqrtf(var.z));
        float3 rad = sig * tp.gamma + rgb(0.005f) + mean * 0.04f;
        prev_c = make_float3(fminf(mean.x + rad.x, fmaxf(mean.x - rad.x, prev_c.x)),
                             fminf(mean.y + rad.y, fmaxf(mean.y - rad.y, prev_c.y)),
                             fminf(mean.z + rad.z, fmaxf(mean.z - rad.z, prev_c.z)));
      }
      float ph = hsum / wsum;
      uint16_t nh = (uint16_t)fminf(16.f, ph + 1.f);
      // Higher alpha on glossy/mirror surfaces (rough < 0.25) to avoid dragging specular highlights.
      float eff_min = (cg.id != miss && cg.rough >= 0.f && cg.rough < 0.25f)
                        ? fmaxf(tp.min_alpha, 0.65f) : tp.min_alpha;
      float alpha = fmaxf(eff_min, 1.f / (float)nh);
      out_c = prev_c + (cc - prev_c) * alpha;
      hist = nh;
    }
  }
  BsCamVec4 res = vec(out_c, cur.w);
  tp.cur_out[p] = res;
  tp.save_out[p] = res;
  tp.cur_hist[p] = hist;
}
