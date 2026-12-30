// GPU single-scattering air shafts + 5x5 bilateral upsample (exact port of
// src/linux/trace/shafts.c using OptiX hardware traversal).
// Included by trace.cu.inc right after vol_medium.cu.inc.

static __device__ float vol_shafts_phase(float mu, float g) {
  float a = fmaxf(1.e-10f, 1.f + g * g - 2.f * g * fminf(1.f, fmaxf(-1.f, mu)));
  return (1.f - g * g) / (4.f * PI * a * sqrtf(a));
}
static __device__ bool vol_clip_lamp_cone(const RtDraw &o, float3 eye, float3 dir, float &t0, float &t1) {
  bool is_spot = o.kind == BS_DRAW_SPOT;
  bool is_coned_point = o.kind == BS_DRAW_POINT_LIGHT && o.cone.y >= 0.f;
  if (!is_spot && !is_coned_point) return true;
  float cos_o = o.cone.y;
  if (cos_o > 0.99999f) return true;
  float r_ap = is_spot ? 0.5f * (sqrtf(dot(xyz(o.x), xyz(o.x))) + sqrtf(dot(xyz(o.y), xyz(o.y)))) * 1.001f : 0.f;
  float c = fmaxf(0.f, cos_o - 1.e-4f);
  float3 axis = unit(xyz(o.z));
  float h0 = dot(eye - xyz(o.origin), axis), hd = dot(dir, axis);
  if (fabsf(hd) < 1.e-9f) {
    if (h0 < 0.f) return false;
  } else {
    float tc = -h0 / hd;
    if (hd > 0.f) t0 = fmaxf(t0, tc); else t1 = fminf(t1, tc);
  }
  if (t1 <= t0) return false;
  if (c > 0.f) {
    float s_o = sqrtf(fmaxf(1.e-8f, 1.f - c * c));
    float3 apex = xyz(o.origin) - axis * (r_ap * c / s_o);
    float s_lo = 0.f, s_hi = t1 - t0;
    float3 co = (eye + dir * t0) - apex;
    float dv = hd, cv = dot(co, axis), c2 = c * c;
    float A = dv * dv - c2, B = cv * dv - c2 * dot(co, dir), C = cv * cv - c2 * dot(co, co);
    if (fabsf(A) < 1.e-7f) {
      if (fabsf(B) < 1.e-9f) { if (C < 0.f) return false; }
      else { float sr = -C / (2.f * B); if (B > 0.f) s_lo = fmaxf(s_lo, sr); else s_hi = fminf(s_hi, sr); }
    } else {
      float disc = B * B - A * C;
      if (A < 0.f) {
        if (disc <= 0.f) return false;
        float r = sqrtf(disc);
        s_lo = fmaxf(s_lo, (-B + r) / A); s_hi = fminf(s_hi, (-B - r) / A);
      } else if (disc > 0.f) {
        float r = sqrtf(disc);
        if (dv > 0.f) s_lo = fmaxf(s_lo, (-B + r) / A); else s_hi = fminf(s_hi, (-B - r) / A);
      }
    }
    t1 = t0 + s_hi; t0 = t0 + s_lo;
    if (t1 <= t0) return false;
  }
  return true;
}
static __device__ Ray vol_shafts_pinhole(float px, float py) {
  const BsCamera &c = frame.camera;
  float t = c.closeEye.w ? 0.5f : 0.f;
  float3 eye = xyz(c.eye) + (xyz(c.closeEye) - xyz(c.eye)) * t;
  float3 target = xyz(c.target) + (xyz(c.closeTarget) - xyz(c.target)) * t;
  float3 fwd = unit(target - eye);
  float spin = c.bank.y - c.bank.x;
  float3 r = right_axis(fwd, c.bank.x + t * (spin - 360.f * roundf(spin / 360.f)));
  float3 up = cross(r, fwd);
  float slope = c.eye.w + (c.closeEye.w - c.eye.w) * t;
  float3 d = fwd + (r * (2.f * px - (float)frame.width) + up * ((float)frame.height - 2.f * py)) * (slope / (float)frame.height);
  return {eye, unit(d)};
}
static __device__ float vol_shafts_hit_t(Ray r, float max_t) {
  unsigned id = miss, tri = 0u, u = 0u, v = 0u, t = __float_as_uint(max_t);
  optixTrace(frame.tree, r.o, r.d, 0.f, max_t, 0.5f, 1u, OPTIX_RAY_FLAG_NONE, 0, 1, 0, id, tri, u, v, t);
  float ht = id == miss ? max_t : __uint_as_float(t);
  for (unsigned k = 0u; k < frame.null_vol_count; ++k) {
    const RtNullVol &nv = frame.null_vols[k];
    if ((nv.draw_mask & 1u) == 0u) continue;
    float s0 = 0.f, s1 = 0.f;
    if (vol_null_box_span(nv, r.o, r.d, 0.5f, 0.f, ht, s0, s1)) {
      float hit_face = s0 > 0.f ? s0 : s1;
      if (hit_face > 0.f && hit_face < ht) ht = hit_face;
    }
  }
  return ht;
}
static __device__ float3 vol_shafts_scatter(Ray ray, VolChord chord, unsigned seed) {
  const BsCamera &c = frame.camera;
  const RtVolFog &vf = frame.vol_fog;
  unsigned n = (unsigned)c.dust.x;
  if (!n) return rgb(0.f);
  float3 sum = rgb(0.f);
  float shift = vol_u01(seed);
  for (unsigned j = 0u; j < frame.lights; ++j) {
    const RtDraw &o = frame.draws[frame.draws[j].light];
    if (!(o.air_scatter > 0.f) || o.kind == 4u) continue;
    bool sun = o.kind == BS_DRAW_DIRECTIONAL, point = o.kind == BS_DRAW_POINT_LIGHT;
    float t0 = chord.start, t1 = chord.end;
    if (c.shutter.y > 0.f && !vol_clip_lamp_cone(o, ray.o, ray.d, t0, t1)) continue;
    float3 to = xyz(o.origin) - ray.o;
    float mid = dot(ray.d, to);
    float radius = point ? sqrtf(fmaxf(0.f, o.cone.z)) : 0.35f * sqrtf(fmaxf(0.f, o.area));
    float3 perp = to - ray.d * mid;
    float d = fmaxf(sqrtf(dot(perp, perp)), fmaxf(0.001f, radius));
    float start = atanf((t0 - mid) / d), span = atanf((t1 - mid) / d) - start;
    unsigned key = hash32(seed + j * 13u);
    float bx = ((float)(key & 65535u) + 0.5f) / 65536.f, by = ((float)(key >> 16u) + 0.5f) / 65536.f;
    for (unsigned k = 0u; k < n; ++k) {
      float fr = shift + 0.618033989f * (float)k + 0.381966f * (float)j;
      fr -= floorf(fr);
      float u = ((float)k + fr) / (float)n;
      float jac = t1 - t0, t = t0 + jac * u;
      if (c.shutter.y > 0.f && !sun && span > 1.e-6f) {
        float a = tanf(start + u * span);
        t = fminf(t1, fmaxf(t0, mid + d * a));
        jac = span * d * (1.f + a * a);
      }
      float3 p = ray.o + ray.d * t, flux, direction;
      float distance;
      float x = bx + 0.754877666f * (float)k; x -= floorf(x);
      float y = by + 0.569840296f * (float)k; y -= floorf(y);
      if (sun) {
        float3 sd = -xyz(o.z), sx = basis_x(sd);
        float mu = 1.f - x * (1.f - o.cone.x);
        direction = sd * mu + (sx * cosf(2.f * PI * y) + cross(sd, sx) * sinf(2.f * PI * y)) * sqrtf(saturate(1.f - mu * mu));
        flux = xyz(o.emit) * (2.f / (1.f + o.cone.x));
        distance = FLT_MAX;
      } else {
        float3 at = xyz(o.origin);
        if (!point) at = at + xyz(o.x) * (x - 0.5f) + xyz(o.y) * (y - 0.5f);
        float3 delta = at - p;
        distance = sqrtf(dot(delta, delta));
        if (distance < 1.e-8f) continue;
        direction = delta / distance;
        if (point) {
          float end_p = 0.f;
          flux = point_light(o, p, x, y, direction, end_p);
          distance = end_p;
        } else {
          flux = panel_emission(o, at, -direction);
          flux = flux * fminf(2.f * PI, fabsf(dot(xyz(o.z), direction)) * o.area / (distance * distance));
        }
        if (!(peak(flux) > 0.f)) continue;
      }
      if (!visible<false>(p, direction, distance, 0u, vol_u01(key + k))) continue;
      unsigned path = hash32(key + k + 0x321au);
      if (frame.null_vol_count) {
        flux = flux * vol_analytic_null_tau(p, direction, 0.f, distance * (1.f - 0x1p-18f), 0.5f, 0u, path ^ 0x51a7u, ~0u, 1.f, 8.f);
        if (!(peak(flux) > 0.f)) continue;
      }
      float eye_t = vol_air_world(ray.o, ray.d, t, path);
      float mass = c.air.x * vol_density_world(p) * eye_t * jac / (float)n;
      float through = vol_air_world(p, direction, distance, path ^ 0x36184du);
      float mu = dot(direction, ray.d);
      float ph = vol_shafts_phase(mu, c.air.z);
      if (vf.air0.y > 0.f) ph = ph + (vol_shafts_phase(mu, vf.air0.x) - ph) * vf.air0.y;
      float3 contrib = flux * (o.air_scatter * ph * mass * through);
      if (vf.air1.y > 0.f) {
        float pk = peak(contrib) * (float)n;
        if (pk > vf.air1.y) contrib = contrib * (vf.air1.y / pk);
      }
      sum = sum + contrib;
    }
  }
  return sum;
}
extern "C" __global__ void __raygen__shafts() {
  uint3 idx = optixGetLaunchIndex();
  if (idx.x >= frame.shafts_w || idx.y >= frame.shafts_h) return;
  unsigned i = idx.y * frame.shafts_w + idx.x;
  Ray r = vol_shafts_pinhole((float)(idx.x * 2u) + 0.5f, (float)(idx.y * 2u) + 0.5f);
  float ht = vol_shafts_hit_t(r, frame.camera.air.w);
  VolChord ch = vol_chord(r, ht);
  float3 v = ch.start < ch.end
      ? vol_shafts_scatter(r, ch, hash32(i + (unsigned)frame.camera.temporal.x * 0x9e3779b9u))
      : rgb(0.f);
  frame.shafts_buf[i] = vec(v, ht);
}
extern "C" __global__ void __raygen__shafts_comp() {
  uint3 idx = optixGetLaunchIndex();
  if (idx.x >= frame.width || idx.y >= frame.height) return;
  unsigned x = idx.x, y = idx.y, p = y * frame.width + x;
  float3 sum = rgb(0.f);
  if (frame.camera.reuse.w == 0.f) {
    sum = xyz(frame.shafts_buf[(y / 2u) * frame.shafts_w + (x / 2u)]);
  } else {
    Ray r = vol_shafts_pinhole((float)x + 0.5f, (float)y + 0.5f);
    float ht = vol_shafts_hit_t(r, frame.camera.air.w);
    float mass = 0.f;
    for (int j = -2; j <= 2; ++j)
      for (int i = -2; i <= 2; ++i) {
        int a = (int)(x / 2u) + i, b = (int)(y / 2u) + j;
        if (a < 0 || b < 0 || a >= (int)frame.shafts_w || b >= (int)frame.shafts_h) continue;
        BsCamVec4 val = frame.shafts_buf[(unsigned)b * frame.shafts_w + (unsigned)a];
        float range = fmaxf(0.001f, 0.035f * ht);
        float dx = (float)a - 0.5f * (float)x, dy = (float)b - 0.5f * (float)y;
        float dz = (ht - val.w) / range;
        float k = exp2f(-0.44f * (dx * dx + dy * dy) - dz * dz);
        sum = sum + xyz(val) * k;
        mass += k;
      }
    if (mass > 1.e-7f) sum = sum / mass;
    else {
      VolChord ch = vol_chord(r, ht);
      if (ch.start < ch.end) sum = vol_shafts_scatter(r, ch, hash32(p));
    }
  }
  float3 add = sum * frame.camera.quality.w;
  BsCamVec4 cur = frame.output[p];
  frame.output[p] = vec(xyz(cur) + add, cur.w);
  if (frame.media) frame.media[3u * p] = vec(xyz(frame.media[3u * p]) + add);
}
