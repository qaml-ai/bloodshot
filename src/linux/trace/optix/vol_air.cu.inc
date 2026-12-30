// Device-side volumetric air, analytic/heterogeneous fog, classic Plume3D
// fire/soot, and OptiX hardware single-scattering god-rays (shafts.c).
// Mirrors src/linux/trace/air.c, src/linux/trace/fire/rays.c, and shafts.c.
// Included by trace.cu.inc (only referenced by __raygen__volume / __raygen__shafts).

static __device__ float vol_u01(unsigned k) {
  return ((hash32(k) >> 9u) + 0.5f) * 0x1p-23f;
}
static __device__ float vol_smooth(float a, float b, float t) {
  if (a == b) return t >= b ? 1.f : 0.f;
  t = saturate((t - a) / (b - a));
  return t * t * (3.f - 2.f * t);
}
static __device__ float vol_noise(float3 p) {
  float3 a = make_float3(floorf(p.x), floorf(p.y), floorf(p.z));
  float3 u = p - a;
  u = u * u * (rgb(3.f) - u * 2.f);
  int x = (int)fminf(2.e9f, fmaxf(-2.e9f, a.x));
  int y = (int)fminf(2.e9f, fmaxf(-2.e9f, a.y));
  int z = (int)fminf(2.e9f, fmaxf(-2.e9f, a.z));
  unsigned k = (unsigned)x + 379u * (unsigned)y + 104729u * (unsigned)z;
  float l0 = vol_u01(k), l1 = vol_u01(k + 1u), l2 = vol_u01(k + 379u), l3 = vol_u01(k + 380u);
  k += 104729u;
  float h0 = vol_u01(k), h1 = vol_u01(k + 1u), h2 = vol_u01(k + 379u), h3 = vol_u01(k + 380u);
  float q0 = l0 + u.z * (h0 - l0), q1 = l1 + u.z * (h1 - l1);
  float q2 = l2 + u.z * (h2 - l2), q3 = l3 + u.z * (h3 - l3);
  float r0 = q0 + u.x * (q1 - q0), r1 = q2 + u.x * (q3 - q2);
  return r0 + (r1 - r0) * u.y;
}

struct VolChord { float start, end; };
static __device__ VolChord vol_thermal_chord(Ray r, float end) {
  const BsCamera &c = frame.camera;
  VolChord h = {0.f, fminf(end, c.air.w)};
  if (c.aerosol.w != 0.f) {
    float3 q = xyz(c.aerosol) - r.o, sz = xyz(c.extent);
    float qv[3] = {q.x, q.y, q.z}, dv[3] = {r.d.x, r.d.y, r.d.z}, sv[3] = {sz.x, sz.y, sz.z};
    for (int k = 0; k < 3; ++k) {
      if (fabsf(dv[k]) < 1.e-24f) {
        if (fabsf(qv[k]) > sv[k]) return {0.f, 0.f};
        continue;
      }
      float a = (qv[k] - sv[k]) / dv[k], b = (qv[k] + sv[k]) / dv[k];
      h.start = fmaxf(h.start, fminf(a, b));
      h.end = fminf(h.end, fmaxf(a, b));
    }
  }
  return h;
}
static __device__ VolChord vol_chord(Ray r, float end) {
  if (frame.camera.aerosol.w < 0.f) return {0.f, fminf(end, frame.camera.air.w)};
  return vol_thermal_chord(r, end);
}

static __device__ float3 vol_vsin(float3 p) { return make_float3(sinf(p.x), sinf(p.y), sinf(p.z)); }
static __device__ float3 vol_vcos(float3 p) { return make_float3(cosf(p.x), cosf(p.y), cosf(p.z)); }
static __device__ float3 vol_billow(float3 q, float t) {
  float3 p = q * 1.51f + make_float3(0.19f, -0.14f, 0.11f) * t;
  float3 pyzx = make_float3(p.y, p.z, p.x), pzxy = make_float3(p.z, p.x, p.y);
  float3 v = vol_vcos(pyzx + vol_vsin(pzxy) * 0.73f) - vol_vsin(pzxy - vol_vcos(pyzx) * 0.57f);
  float3 b = q + v * 0.46f + make_float3(0.13f, -0.106f, 0.048f) * t;
  float3 bzxy = make_float3(b.z, b.x, b.y), byzx = make_float3(b.y, b.z, b.x);
  return b + vol_vsin(bzxy * 3.04f + vol_vcos(byzx * 2.37f + rgb(0.13f * t))) * 0.18f;
}
static __device__ float4 vol_loop_phase(float time_s, float loop_hz) {
  float period = 1.f / loop_hz, x = time_s * loop_hz;
  float u0 = x - floorf(x), u1 = u0 + 0.5f;
  u1 -= floorf(u1);
  float s = sinf(PI * u0), w0 = s * s;
  return make_float4(u0 * period, u1 * period, w0, 1.f - w0);
}
static __device__ float vol_billow_fbm(float3 q, float t) {
  float3 b = vol_billow(q, t);
  return 0.59f * vol_noise(b) + 0.275f * vol_noise(b * 2.71f) + 0.135f * vol_noise(b * 6.31f);
}
static __device__ float vol_density_base(float3 p) {
  const BsCamera &c = frame.camera;
  float fade = 1.f;
  if (c.aerosol.w > 0.f && c.extent.w > 0.f) {
    float3 d = p - xyz(c.aerosol), e = xyz(c.extent);
    fade *= vol_smooth(0.f, c.extent.w, 1.f - fabsf(d.x) / e.x);
    fade *= vol_smooth(0.f, c.extent.w, 1.f - fabsf(d.y) / e.y);
    fade *= vol_smooth(0.f, c.extent.w, 1.f - fabsf(d.z) / e.z);
  }
  if (c.dust.y == 0.f || fade == 0.f) return fade;
  float f = vol_billow_fbm(p * c.dust.z, c.dust.w);
  float smoke = 0.20f + 1.40f * vol_smooth(0.26f, 0.73f, f) + 0.42f * expf(-fabsf(f - 0.49f) * 24.f);
  return fade * (1.f + (smoke - 1.f) * c.dust.y);
}
static __device__ float vol_density_world(float3 p) {
  const RtVolFog &vf = frame.vol_fog;
  if (vf.air0.z == 0.f && vf.air1.x == 0.f) return vol_density_base(p);
  const BsCamera &c = frame.camera;
  float fade = 1.f;
  if (c.aerosol.w > 0.f && c.extent.w > 0.f) {
    float3 d = p - xyz(c.aerosol), e = xyz(c.extent);
    fade *= vol_smooth(0.f, c.extent.w, 1.f - fabsf(d.x) / e.x);
    fade *= vol_smooth(0.f, c.extent.w, 1.f - fabsf(d.y) / e.y);
    fade *= vol_smooth(0.f, c.extent.w, 1.f - fabsf(d.z) / e.z);
  }
  if (vf.air0.z > 0.f) {
    float e = -vf.air0.z * fmaxf(0.f, p.y - vf.air0.w);
    if (e < -80.f) return 0.f;
    fade *= expf(e);
  }
  if (c.dust.y == 0.f || fade <= 0.f) return fade;
  float3 q = p * c.dust.z;
  float f;
  if (vf.air1.x > 0.f) {
    float4 lp = vol_loop_phase(c.dust.w, vf.air1.x);
    float n0 = vol_billow_fbm(q, lp.x);
    float n1 = vol_billow_fbm(q + make_float3(17.3f, 5.7f, -11.9f), lp.y);
    f = saturate(0.5f + (lp.z * (n0 - 0.5f) + lp.w * (n1 - 0.5f)) * rsqrtf(lp.z * lp.z + lp.w * lp.w));
  } else {
    f = vol_billow_fbm(q, c.dust.w);
  }
  float smoke = 0.20f + 1.40f * vol_smooth(0.26f, 0.73f, f) + 0.42f * expf(-fabsf(f - 0.49f) * 24.f);
  return fade * (1.f + (smoke - 1.f) * c.dust.y);
}
static __device__ float vol_comb(float3 origin, float3 delta, float tau, unsigned seed, unsigned taps) {
  if (tau == 0.f) return 1.f;
  unsigned order = hash32(seed ^ 0x392c814bu);
  float ends = vol_density_base(origin + delta) - vol_density_base(origin);
  float survival = fminf(0.1f, fmaxf(1.f / 64.f, tau * 0.15f));
  bool correct = vol_u01(order) < survival;
  float pv[3] = {0.f, 0.f, 0.f}, pr[3] = {0.f, 0.f, 0.f}, sr[3] = {0.f, 0.f, 0.f};
  for (unsigned k = 0u; ; ++k) {
    float shift = vol_u01(seed + 0x9e3779b9u * (k + 1u));
    float sum = (0.5f - shift) * ends;
    for (unsigned j = 0u; j < taps; ++j)
      sum += vol_density_base(origin + delta * (((float)j + shift) / (float)taps));
    float y = sum != 0.f ? -tau * (sum / (float)taps) : 0.f;
    if (!correct) return expf(y);
    if (k < 2u) { pv[k] = y; continue; }
    if (k == 2u) {
      pv[2] = y;
      float scale = 0.5f / survival;
      for (int i = 0; i < 3; ++i) {
        float a = pv[(i + 1) % 3] - pv[i], b = pv[(i + 2) % 3] - pv[i];
        pr[i] = scale * a * b;
        sr[i] = 1.f + scale * (a + b) + pr[i];
      }
    } else {
      for (int i = 0; i < 3; ++i) {
        pr[i] *= 0.5f * (y - pv[i]);
        sr[i] += pr[i];
      }
    }
    if (vol_u01((order ^ 0x85ebca6bu) + k) * (float)(k + 1u) >= 2.f) break;
  }
  float out = 0.f;
  for (int i = 0; i < 3; ++i) { float e = expf(pv[i]); if (e > 0.f) out += e * sr[i]; }
  return out / 3.f;
}
static __device__ float vol_rim_integral(float3 p, float3 delta) {
  const BsCamera &c = frame.camera;
  float3 w = xyz(c.extent) * (1.f - c.extent.w), o = xyz(c.aerosol) - p;
  float dv[3] = {delta.x, delta.y, delta.z}, ov[3] = {o.x, o.y, o.z}, wv[3] = {w.x, w.y, w.z};
  float stop[8] = {0.f, 1.f};
  unsigned count = 2u;
  for (int i = 0; i < 3; ++i)
    if (fabsf(dv[i]) > 1.e-24f)
      for (int s = -1; s <= 1; s += 2) {
        float t = (ov[i] + (float)s * wv[i]) / dv[i];
        if (t <= 0.f || t >= 1.f) continue;
        unsigned j = count++;
        while (j > 0u && stop[j - 1u] > t) { stop[j] = stop[j - 1u]; --j; }
        stop[j] = t;
      }
  float total = 0.f;
  for (unsigned j = 1u; j < count; ++j) {
    float3 m = p + delta * ((stop[j] + stop[j - 1u]) * 0.5f);
    float arc = stop[j] - stop[j - 1u];
    float3 a = delta * (0.269234655f * arc), b = delta * (0.453089923f * arc);
    total += arc * (0.284444444f * vol_density_base(m) +
                    0.239314335f * (vol_density_base(m - a) + vol_density_base(m + a)) +
                    0.118463443f * (vol_density_base(m - b) + vol_density_base(m + b)));
  }
  return total;
}
static __device__ float vol_air(float3 p, float3 d, float length, unsigned seed) {
  const BsCamera &c = frame.camera;
  if (!(c.air.x + c.air.y > 0.f)) return 1.f;
  VolChord ch = vol_chord({p, d}, length);
  float span = ch.end - ch.start;
  if (!(span > 0.f)) return 1.f;
  float tau = (c.air.x + c.air.y) * span;
  if (c.dust.y == 0.f) {
    if (c.aerosol.w > 0.f && c.extent.w != 0.f)
      tau *= vol_rim_integral(p + d * ch.start, d * span);
    return expf(-tau);
  }
  float lim = fminf(span * c.dust.z, 22.f * tau * fmaxf(c.dust.y, c.extent.w));
  unsigned n = (unsigned)fminf(8.f, fmaxf(2.f, ceilf(lim)));
  return vol_comb(p + d * ch.start, d * span, tau, seed, n);
}
static __device__ float vol_air_exp_above_mean(float k, float a, float b) {
  float u0 = -k * a, u1 = -k * b, um = fmaxf(u0, u1);
  if (um < -80.f) return 0.f;
  float du = fabsf(u0 - u1);
  float phi = du < 1.e-4f ? (1.f - 0.5f * du + du * du * (1.f / 6.f)) : ((1.f - expf(-fminf(du, 80.f))) / du);
  return expf(um) * phi;
}
static __device__ float vol_air_height_mean(float k, float y0, float y1) {
  if (y0 <= 0.f && y1 <= 0.f) return 1.f;
  if (y0 >= 0.f && y1 >= 0.f) return vol_air_exp_above_mean(k, y0, y1);
  float s = -y0 / (y1 - y0);
  if (y0 < 0.f) return s + (1.f - s) * vol_air_exp_above_mean(k, 0.f, y1);
  return s * vol_air_exp_above_mean(k, y0, 0.f) + (1.f - s);
}
static __device__ float vol_air_world(float3 p, float3 d, float length, unsigned seed) {
  const RtVolFog &vf = frame.vol_fog;
  if (!vf.has_air) return 1.f;
  if (vf.air0.z == 0.f && vf.air1.x == 0.f && vf.air1.y == 0.f) return vol_air(p, d, length, seed);
  const BsCamera &c = frame.camera;
  VolChord ch = vol_chord({p, d}, length);
  float span = ch.end - ch.start;
  if (!(span > 0.f)) return 1.f;
  float tau = (c.air.x + c.air.y) * span;
  if (!(tau > 0.f)) return 1.f;
  float3 start = p + d * ch.start;
  if (c.dust.y == 0.f && !(c.aerosol.w > 0.f && c.extent.w != 0.f)) {
    if (vf.air0.z > 0.f)
      tau *= vol_air_height_mean(vf.air0.z, start.y - vf.air0.w, start.y + d.y * span - vf.air0.w);
    return expf(-fmaxf(0.f, tau));
  }
  float u = vf.air1.y > 0.f ? 0.5f : vol_u01(seed);
  float sum = 0.f;
  for (unsigned i = 0u; i < 8u; ++i)
    sum += vol_density_world(start + d * (span * (((float)i + u) * 0.125f)));
  return expf(-fmaxf(0.f, tau * (sum * 0.125f)));
}

// --- Analytic and 24-step heterogeneous drifting/looping Fog (air.c:pt_fog) ---
static __device__ float2 vol_fog_fbm_eval(float3 q, float t, float foot) {
  float3 d = q + make_float3(0.085f, -0.008f, 0.032f) * t;
  float3 dzxy = make_float3(d.z, d.x, d.y), dyzx = make_float3(d.y, d.z, d.x);
  d = d + (vol_vsin(dzxy * 1.15f + make_float3(0.04f, -0.03f, 0.025f) * t) +
           vol_vcos(dyzx * 1.9f - rgb(0.03f * t)) * 0.5f) * 0.46f;
  float vis0 = 1.f - vol_smooth(0.55f, 1.65f, foot);
  float vis1 = 1.f - vol_smooth(0.55f, 1.65f, foot * 2.13f);
  float vis2 = 1.f - vol_smooth(0.55f, 1.65f, foot * 4.37f);
  float o0 = vis0 > 0.f ? (0.5f + (vol_noise(d) - 0.5f) * vis0) : 0.5f;
  float o1 = vis1 > 0.f ? (0.5f + (vol_noise(d * 2.13f) - 0.5f) * vis1) : 0.5f;
  float o2 = vis2 > 0.f ? (0.5f + (vol_noise(d * 4.37f) - 0.5f) * vis2) : 0.5f;
  float ab0 = vis0 > 0.f ? (0.5f + (vol_noise(d + make_float3(0.f, 0.62f, 0.f)) - 0.5f) * vis0) : 0.5f;
  float ab1 = vis1 > 0.f ? (0.5f + (vol_noise(d * 2.13f + make_float3(0.f, 0.85f, 0.f)) - 0.5f) * vis1) : 0.5f;
  return make_float2(0.56f * o0 + 0.29f * o1 + 0.15f * o2, 0.68f * ab0 + 0.32f * ab1);
}
static __device__ float2 vol_fog_fbm(float3 q, float time_s, float loop_hz, float foot) {
  if (loop_hz <= 0.f) return vol_fog_fbm_eval(q, time_s, foot);
  float4 lp = vol_loop_phase(time_s, loop_hz);
  float2 n0 = vol_fog_fbm_eval(q, lp.x, foot);
  float2 n1 = vol_fog_fbm_eval(q + make_float3(17.3f, 5.7f, -11.9f), lp.y, foot);
  float inv = rsqrtf(lp.z * lp.z + lp.w * lp.w);
  return make_float2(saturate(0.5f + (lp.z * (n0.x - 0.5f) + lp.w * (n1.x - 0.5f)) * inv),
                     saturate(0.5f + (lp.z * (n0.y - 0.5f) + lp.w * (n1.y - 0.5f)) * inv));
}
static __device__ float vol_log1p(float x) {
  return fabsf(x) < 1.e-3f ? (x * (1.f - x * (0.5f - x * (1.f / 3.f)))) : logf(1.f + x);
}
static __device__ float vol_expm1(float x) {
  return fabsf(x) < 1.e-3f ? (x * (1.f + x * (0.5f + x * (1.f / 6.f)))) : (expf(x) - 1.f);
}
static __device__ float vol_fog_analytic_tau(float density, float falloff, float base_y,
                                             float3 origin, float3 dir, float ta, float tb) {
  float len = tb - ta;
  if (len <= 0.f) return 0.f;
  if (falloff <= 0.f) return fminf(density * len, 1.e30f);
  float u0 = -falloff * (origin.y + ta * dir.y - base_y);
  float u1 = -falloff * (origin.y + tb * dir.y - base_y);
  float um = fmaxf(u0, u1);
  if (um < -80.f) return 0.f;
  if (um > 80.f) return 1.e30f;
  float du = fabsf(u0 - u1);
  float phi = du < 1.e-4f ? (1.f - 0.5f * du + du * du * (1.f / 6.f)) : ((1.f - expf(-fminf(du, 80.f))) / du);
  float base = density * (len * phi);
  if (um > 0.f && base >= 1.e30f * expf(-um)) return 1.e30f;
  return fminf(base * expf(um), 1.e30f);
}
static __device__ float vol_fog_inv_tau(float density, float falloff, float base_y,
                                        float origin_y, float dir_y, float t0, float t1,
                                        float tau_total, float target) {
  if (target <= 0.f) return t0;
  if (target >= tau_total) return t1;
  if (falloff <= 0.f) return fminf(t1, fmaxf(t0, t0 + target / density));
  float u0 = -falloff * (origin_y + t0 * dir_y - base_y);
  float u1 = -falloff * (origin_y + t1 * dir_y - base_y);
  float a = -falloff * dir_y, du = fabsf(u1 - u0);
  if (du < 1.e-4f || fabsf(a) < 1.e-30f) {
    if (fmaxf(u0, u1) > 80.f || tau_total >= 1.e30f) return t0;
    return fminf(t1, fmaxf(t0, t0 + (target / tau_total) * (t1 - t0)));
  }
  if (a > 0.f) {
    if (target < 1.e-37f) return t0;
    float lc = logf(a) + logf(target) - logf(fmaxf(density, 1.e-37f));
    if (lc < u0) {
      float d = lc - u0;
      float du_t = d < -80.f ? 0.f : vol_log1p(expf(d));
      return fminf(t1, fmaxf(t0, t0 + du_t / a));
    }
    float d = u0 - lc;
    float u = lc + (d < -80.f ? 0.f : vol_log1p(expf(d)));
    float t = (u - u0 <= u1 - u) ? (t0 + (u - u0) / a) : (t1 + (u - u1) / a);
    return fminf(t1, fmaxf(t0, t));
  }
  float b = -a;
  if (u0 > 80.f || tau_total >= 1.e30f) {
    if (target < 1.e-37f) return t0;
    float d = logf(b) + logf(target) - logf(fmaxf(density, 1.e-37f)) - u0;
    if (d < -80.f) return t0;
    float r = fminf(expf(fminf(d, 0.f)), 1.f - 1.e-7f);
    return fminf(t1, fmaxf(t0, t0 - vol_log1p(-r) / b));
  }
  float f = saturate(target / tau_total);
  float em = du > 80.f ? 0.f : expf(-du);
  float one_minus_em = du > 80.f ? 1.f : -vol_expm1(-du);
  float r = f * one_minus_em;
  float du_t = r < 0.5f ? -vol_log1p(-r) : -logf(fmaxf((1.f - f) + f * em, 1.e-37f));
  return fminf(t1, fmaxf(t0, t0 + du_t / b));
}
static __device__ float3 vol_env_dir(float3 dir) {
  if (!frame.sky) return rgb(0.f);
  float u = 0.5f + (frame.camera.env.z - atan2f(dir.x, dir.z)) / (2.f * PI);
  float v = acosf(fminf(1.f, fmaxf(-1.f, dir.y))) / PI;
  u -= floorf(u);
  if (linear_sky() && u >= 1.f) u = 0.f;
  unsigned x = min(frame.sky_width - 1u, (unsigned)(u * (float)frame.sky_width));
  unsigned y = min(frame.sky_height - 1u, (unsigned)(v * (float)frame.sky_height));
  float p;
  return cell(y * frame.sky_width + x, p, u, v);
}
static __device__ float3 vol_fog_horizon_sky(float3 dir) {
  float3 hd = make_float3(dir.x, fmaxf(dir.y, 0.f), dir.z);
  float hl = sqrtf(dot(hd, hd));
  hd = hl > 1.e-6f ? (hd / hl) : make_float3(0.f, 1.f, 0.f);
  const BsCamera &c = frame.camera;
  float3 sky = xyz(c.sky);
  if (c.dome.x != 0.f || c.dome.y != 0.f || c.dome.z != 0.f)
    sky = sky + xyz(c.dome) * powf(saturate(hd.y), c.dome.w);
  if (frame.sky) {
    if (dir.y < 0.f && hl > 1.e-6f) {
      float sp = fminf(-dir.y * 1.8f, 0.36f);
      if (sp >= 1.e-4f) {
        constexpr float wt[5] = {0.06f, 0.24f, 0.40f, 0.24f, 0.06f};
        float step = sp * 0.5f;
        float3 acc = rgb(0.f);
        for (int i = 0; i < 5; ++i) {
          float a = (float)(i - 2) * step, ca = cosf(a), sa = sinf(a);
          acc = acc + vol_env_dir(make_float3(hd.x * ca - hd.z * sa, 0.f, hd.x * sa + hd.z * ca)) * wt[i];
        }
        return sky + acc;
      }
    }
    sky = sky + vol_env_dir(hd);
  }
  return sky;
}
static __device__ float3 vol_fog(float3 origin, float3 dir, float t_hit, float prior_dist,
                                 float prior_op, float &step_op) {
  step_op = 0.f;
  const RtVolFog &vf = frame.vol_fog;
  float density = vf.fog0.x, falloff = vf.fog0.y, base_y = vf.fog0.z;
  float t0 = fmaxf(0.f, vf.fog0.w - prior_dist), max_op = vf.fog1.w;
  if (density <= 0.f || max_op <= 0.f || prior_op >= max_op || t_hit <= t0) return rgb(0.f);
  float variation = vf.fog3.z, raw, mean_shade = 1.f;
  if (variation <= 0.f) {
    float len = t_hit - t0, tau;
    if (falloff <= 0.f) tau = density * len;
    else {
      float u0 = -falloff * (origin.y + t0 * dir.y - base_y);
      float u1 = -falloff * (origin.y + t_hit * dir.y - base_y);
      float um = fmaxf(u0, u1);
      if (um < -80.f) return rgb(0.f);
      float du = fabsf(u0 - u1);
      float phi = du < 1.e-4f ? (1.f - 0.5f * du + du * du * (1.f / 6.f)) : ((1.f - expf(-fminf(du, 80.f))) / du);
      tau = um > 80.f ? 1.e30f : (density * len * expf(um) * phi);
    }
    raw = tau > 80.f ? 1.f : (1.f - expf(-fmaxf(0.f, tau)));
  } else {
    float t1 = fminf(t_hit, 1.e20f);
    float tau_total = vol_fog_analytic_tau(density, falloff, base_y, origin, dir, t0, t1);
    if (!(tau_total > 0.f)) return rgb(0.f);
    if (tau_total <= 1.e-6f) raw = 1.f - expf(-tau_total);
    else {
      constexpr float tau_cap = 12.f, tau_scale = 0.75f;
      float tau_end = fminf(tau_total, tau_cap), L = vol_log1p(tau_end / tau_scale);
      float freq = vf.fog3.w, time_s = vf.fog4.x, loop_hz = vf.fog4.y;
      float tr = 1.f, shade_sum = 0.f, tau_a = 0.f, ta = t0;
      for (unsigned k = 0u; k < 24u; ++k) {
        float tau_b = k == 23u ? tau_end : (tau_scale * vol_expm1(((float)(k + 1u) * (1.f / 24.f)) * L));
        float dtau_base = fmaxf(0.f, tau_b - tau_a), tau_mid = 0.5f * (tau_a + tau_b);
        float tb = fmaxf(ta, vol_fog_inv_tau(density, falloff, base_y, origin.y, dir.y, t0, t1, tau_total, tau_b));
        float t_mid = fminf(tb, fmaxf(ta, vol_fog_inv_tau(density, falloff, base_y, origin.y, dir.y, t0, t1, tau_total, tau_mid)));
        float3 pm = origin + dir * t_mid;
        float dt_eff = tb - ta;
        if (falloff > 0.f) {
          float u_mid = -falloff * (pm.y - base_y);
          if (u_mid > 80.f) dt_eff = 0.f;
          else if (u_mid > -80.f) {
            float sigma_mid = density * expf(u_mid);
            if (sigma_mid > 1.e-30f) dt_eff = fminf(dt_eff, dtau_base / sigma_mid);
          }
        }
        float var_eff = variation * (1.f - vol_smooth(8.f, tau_cap, tau_mid));
        float2 ns = vol_fog_fbm(make_float3(pm.x, pm.y * 2.8f, pm.z) * freq, time_s, loop_hz, dt_eff * freq * 0.28f);
        float bank = 0.04f + 2.15f * vol_smooth(0.28f, 0.72f, ns.x);
        float dtau = fminf(80.f, fmaxf(0.f, dtau_base * (1.f + (bank - 1.f) * var_eff)));
        float step_tr = expf(-dtau), step_a = 1.f - step_tr;
        float shade = 0.42f + 1.16f * vol_smooth(0.22f, 0.78f, 1.f - ns.y);
        float lit = 1.f + (shade - 1.f) * (var_eff * 0.90f);
        shade_sum += tr * step_a * lit;
        tr *= step_tr; tau_a = tau_b; ta = tb;
        if (tr < 1.e-4f) break;
      }
      if (tau_total > tau_end && tr >= 1.e-4f) {
        float tau_tail = tau_total - tau_end;
        float tail_tr = tau_tail > 80.f ? 0.f : expf(-tau_tail);
        shade_sum += tr * (1.f - tail_tr);
        tr *= tail_tr;
      }
      raw = 1.f - tr;
      mean_shade = raw > 1.e-6f ? (shade_sum / raw) : 1.f;
    }
  }
  float rem = 1.f - prior_op;
  float total_op = fminf(max_op, prior_op + rem * raw);
  float op = rem > 1.e-6f ? fmaxf(0.f, (total_op - prior_op) / rem) : 0.f;
  step_op = op;
  if (op <= 0.f) return rgb(0.f);
  float3 base_col = xyz(vf.fog1);
  if (vf.fog3.y > 0.f) {
    float3 hs = vol_fog_horizon_sky(dir);
    base_col = base_col + (hs - base_col) * vf.fog3.y;
  }
  float3 inscatter = variation > 0.f ? (base_col * mean_shade) : base_col;
  if (vf.fog_sun_inscatter > 0.f) {
    float g = vf.fog_anisotropy, g2 = g * g;
    for (unsigned j = 0u; j < frame.lights; ++j) {
      const RtDraw &lm = frame.draws[frame.draws[j].light];
      if (lm.kind != BS_DRAW_DIRECTIONAL) continue;
      float mu = dot(dir, unit(-xyz(lm.z)));
      float denom = fmaxf(1.e-4f, 1.f + g2 - 2.f * g * mu);
      float hg = (1.f - g2) / (4.f * PI * denom * sqrtf(denom));
      inscatter = inscatter + xyz(lm.emit) * (vf.fog_sun_inscatter * hg);
    }
  }
  return inscatter;
}
static __device__ void vol_fog_veil(Ray r, float gone, float ahead, float prior_dist, bool seen,
                                    float3 &weight, float3 &sum, float &fog_op,
                                    float3 &eye_vol, float3 &eye_tr, BsCamVec4 *groups) {
  float step_op = 0.f;
  float3 fog_in = vol_fog(gone > 0.f ? (r.o - r.d * gone) : r.o, r.d, gone + ahead, prior_dist, fog_op, step_op);
  if (step_op <= 0.f) return;
  float3 add = weight * (fog_in * step_op);
  sum = sum + add;
  record_group(groups, 0u, add);
  weight = weight * (1.f - step_op);
  fog_op = fminf(frame.vol_fog.fog1.w, fog_op + (1.f - fog_op) * step_op);
  if (seen) { eye_vol = eye_vol + add; eye_tr = eye_tr * (1.f - step_op); }
}

// --- Classic Plume3D fire / soot / thermal clusters (fire/rays.c) ---
static __device__ float4 vol_fire_sample4(const BsCamVec4 *v, unsigned nx, unsigned ny, unsigned nz, float3 p) {
  float fx = fminf((float)(nx - 1u), fmaxf(0.f, p.x));
  float fy = fminf((float)(ny - 1u), fmaxf(0.f, p.y));
  float fz = fminf((float)(nz - 1u), fmaxf(0.f, p.z));
  unsigned x = (unsigned)fx, y = (unsigned)fy, z = (unsigned)fz;
  unsigned sx = x + 1u < nx ? 1u : 0u;
  unsigned sy = y + 1u < ny ? nx : 0u;
  unsigned sz = z + 1u < nz ? nx * ny : 0u;
  float tx = fx - (float)x, ty = fy - (float)y, tz = fz - (float)z;
  const BsCamVec4 *a = v + (z * ny + y) * nx + x, *b = a + sz;
  auto lerp4 = [](BsCamVec4 p0, BsCamVec4 p1, float t) -> float4 {
    return make_float4(p0.x + (p1.x - p0.x) * t, p0.y + (p1.y - p0.y) * t,
                       p0.z + (p1.z - p0.z) * t, p0.w + (p1.w - p0.w) * t);
  };
  auto lerp4f = [](float4 p0, float4 p1, float t) -> float4 {
    return make_float4(p0.x + (p1.x - p0.x) * t, p0.y + (p1.y - p0.y) * t,
                       p0.z + (p1.z - p0.z) * t, p0.w + (p1.w - p0.w) * t);
  };
  float4 lo = lerp4f(lerp4(a[0], a[sx], tx), lerp4(a[sy], a[sy + sx], tx), ty);
  float4 hi = lerp4f(lerp4(b[0], b[sx], tx), lerp4(b[sy], b[sy + sx], tx), ty);
  return lerp4f(lo, hi, tz);
}
static __device__ float4 vol_fire_field(float3 p, float t) {
  const RtVolFire &f = frame.vol_fire;
  float4 a, b;
  if (f.heat0_tex && f.heat1_tex) {
    float3 q = make_float3((p.x * 2.f + 1.f) / (float)(2u * f.nx),
                           (p.y * 2.f + 1.f) / (float)(2u * f.ny),
                           (p.z * 2.f + 1.f) / (float)(2u * f.nz));
    a = tex3D<float4>((cudaTextureObject_t)f.heat0_tex, q.x, q.y, q.z);
    b = tex3D<float4>((cudaTextureObject_t)f.heat1_tex, q.x, q.y, q.z);
  } else {
    float3 hp = p * 2.f + rgb(0.5f);
    a = vol_fire_sample4(f.heat0, 2u * f.nx, 2u * f.ny, 2u * f.nz, hp);
    b = vol_fire_sample4(f.heat1, 2u * f.nx, 2u * f.ny, 2u * f.nz, hp);
  }
  return make_float4(a.x + (b.x - a.x) * t, a.y + (b.y - a.y) * t,
                     a.z + (b.z - a.z) * t, a.w + (b.w - a.w) * t);
}
static __device__ float vol_soot(float3 p, float3 d, float end, float time, float phase) {
  if (!frame.vol_fog.has_fire) return 1.f;
  VolChord h = vol_thermal_chord({p, d}, end);
  if (h.end <= h.start) return 1.f;
  const RtVolFire &f = frame.vol_fire;
  float step = (h.end - h.start) / 9.f, mass = 0.f;
  float3 pitch = xyz(f.pitch), org = xyz(f.origin);
  float3 start = (p + d * (h.start + step * phase) - org) / pitch - rgb(0.5f);
  float3 delta = (d * step) / pitch;
  for (int i = 0; i < 9; ++i) mass += vol_fire_field(start + delta * (float)i, time).w;
  return expf(-mass * step);
}
static __device__ void vol_flame(Ray r, float end, float time, float phase, float3 share,
                                 float3 &weight, float3 &sum) {
  if (!frame.vol_fog.has_fire) return;
  VolChord h = vol_thermal_chord(r, end);
  if (h.end <= h.start) return;
  if (!(peak(share) > 0.f)) { weight = weight * vol_soot(r.o, r.d, end, time, phase); return; }
  const RtVolFire &f = frame.vol_fire;
  float length = h.end - h.start;
  float3 pitch = xyz(f.pitch), org = xyz(f.origin);
  float3 start = (r.o + r.d * h.start - org) / pitch - rgb(0.5f);
  float3 axis = (r.d * length) / pitch;
  float maxa = fmaxf(fabsf(axis.x), fmaxf(fabsf(axis.y), fabsf(axis.z)));
  unsigned n = (unsigned)fminf(144.f, fmaxf(1.f, ceilf(maxa * 1.62f)));
  float3 step = axis / (float)n, light = rgb(0.f);
  float ds = length / (float)n, t = 1.f;
  for (unsigned j = 0u; j < n; ++j) {
    float3 p = start + step * ((float)j + phase);
    float4 c = vol_fire_field(p, time);
    if (c.w > 0.0001f) {
      float4 sc = f.scatter_tex
          ? tex3D<float4>((cudaTextureObject_t)f.scatter_tex,
                          (p.x + 0.5f) / (float)f.nx, (p.y + 0.5f) / (float)f.ny, (p.z + 0.5f) / (float)f.nz)
          : vol_fire_sample4(f.scatter, f.nx, f.ny, f.nz, p);
      c.x += sc.x; c.y += sc.y; c.z += sc.z;
    }
    float tau = ds * c.w, tr = expf(-tau);
    float span = tau < 0.001f ? ds * (1.f - 0.5f * tau) : (1.f - tr) / fmaxf(1.e-8f, c.w);
    light = light + make_float3(c.x, c.y, c.z) * (t * span);
    t *= tr;
  }
  sum = sum + weight * (share * light);
  weight = weight * t;
}
static __device__ float vol_fire_cone(const Bsdf &b, float3 n, float3 view, float3 d) {
  float slope = fminf(b.slopes.x, b.slopes.y);
  if (b.coat > 0.f) slope = fminf(slope, b.gloss);
  float3 refl = n * (2.f * dot(view, n)) - view;
  return (1.f - vol_smooth(0.028f, 0.103f, slope)) * vol_smooth(0.813f, 0.956f, dot(refl, d));
}
static __device__ float3 vol_thermal(const Surface &s, const Bsdf &b, float3 view, Net net,
                                     unsigned depth, float time, bool last, unsigned coverage,
                                     float3 &diff_out) {
  diff_out = rgb(0.f);
  const RtVolFire &f = frame.vol_fire;
  if (!frame.vol_fog.has_fire || !f.lamps) return rgb(0.f);
  unsigned lo = 0u, hi = f.lamps - 1u, dim = 13u + depth * 12u;
  float total = f.coal[2u * hi + 1u].w;
  if (!(total > 0.f)) return rgb(0.f);
  float u = net.draw(dim) * total;
  while (lo < hi) {
    unsigned mid = (lo + hi) >> 1u;
    if (f.coal[2u * mid + 1u].w <= u) lo = mid + 1u; else hi = mid;
  }
  BsCamVec4 q0 = f.coal[2u * lo], q1 = f.coal[2u * lo + 1u];
  float3 power = xyz(q1);
  float3 flux = power * (total / fmaxf(1.e-20f, power.x + power.y + power.z));
  if (!(peak(flux) > 0.f)) return rgb(0.f);
  float3 d = xyz(q0) - s.point;
  float3 az = unit(d + make_float3(1.e-6f, 0.f, 0.f)), ax = basis_x(az), ay = cross(az, ax);
  float ang = 2.f * PI * net.draw(dim + 2u), rad = sqrtf(fmaxf(0.f, q0.w * net.draw(dim + 1u)));
  d = d + ax * (cosf(ang) * rad) + ay * (sinf(ang) * rad);
  float3 p = s.p;
  d = d + (s.point - p);
  float d2 = dot(d, d), length = sqrtf(d2);
  if (d2 < 1.e-10f) return rgb(0.f);
  d = d / length;
  if (dot(d, s.n) <= 0.f || dot(d, s.g) <= 0.f) return rgb(0.f);
  if (!visible<false>(p, d, length, coverage, time)) return rgb(0.f);
  float tr = vol_soot(p, d, length, time, net.draw(dim + 3u));
  if (frame.vol_fog.has_air)
    tr *= vol_air(p, d, length, hash32(net.seed + net.sample * 53u + dim));
  float other;
  float3 diff;
  float3 resp = evaluate(b, s.n, view, d, &other, &diff);
  float3 spec = resp - diff;
  float3 scale = flux * (tr / (d2 + q0.w));
  diff_out = diff * scale;
  return (diff + spec * (last ? 1.f : (1.f - vol_fire_cone(b, s.n, view, d)))) * scale;
}
