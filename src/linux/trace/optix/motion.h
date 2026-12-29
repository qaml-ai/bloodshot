// Resolve shading geometry at the same ray time as OptiX traversal.
#pragma once
static __device__ float3 load3(const float *v);
static __device__ float3 vertex_at(const float *p,unsigned count,float time) {
  float3 open=load3(p);
  if (!(count&BS_SPAN_MOVING)) return open;
  return open+(load3(p+8ull*(count&BS_SPAN_COUNT_MASK))-open)*time;
}
static __device__ float3 column(const RtMatrix &m,unsigned i) {
  return make_float3(m.row[i],m.row[i+4],m.row[i+8]);
}
static __device__ float3 axis_at(const RtMatrix *m,unsigned i,float t) {
  float3 a=column(m[0],i);
  return a+(column(m[1],i)-a)*t;
}
struct PoseFrame {
  float3 x,y,z,origin,dual_x,dual_y,dual_z;
};
static __device__ PoseFrame pose_frame(const RtDraw &o,float time) {
  if (!o.motion_keys)
    return {xyz(o.x),xyz(o.y),xyz(o.z),xyz(o.origin),xyz(o.dual_x),xyz(o.dual_y),xyz(o.dual_z)};
  // The IAS and shading both interpolate the same matrix keys, including
  // the eight equal segments of moving_instance_trs. Rebuild the inverse
  // transpose after interpolation so nonuniform scale transforms normals.
  unsigned last=o.motion_keys-1;
  float u=saturate(time)*last;
  unsigned k=(unsigned)u;
  if (k==last) --k;
  const RtMatrix *m=frame.motion+o.motion_offset+k;
  float3 x=axis_at(m,0,u-k),y=axis_at(m,1,u-k),z=axis_at(m,2,u-k);
  float3 a=cross(y,z);
  float inv=1.f/dot(a,x);
  return {x,y,z,axis_at(m,3,u-k),a*inv,cross(z,x)*inv,cross(x,y)*inv};
}

#ifndef BS_WAVEFRONT_CUDA
// The cloud GAS uses conservative swept boxes. Resolve the shape at ray
// time, returning the same global primitive index as pt_spheres_hit. Tint,
// UV orientation and normals stay with the CPU surface evaluator.
extern "C" __global__ void __intersection__sphere() {
  const RtSphere &s=frame.spheres[optixGetPrimitiveIndex()];
  if (!(s.center.w>0)) return;
  float3 center=xyz(s.center)+xyz(s.velocity)*(optixGetRayTime()-.5f);
  float3 f=optixGetWorldRayOrigin()-center,d=optixGetWorldRayDirection();
  if (s.velocity.w!=1.f) {
    // Undo the axial stretch without normalizing d, preserving world t.
    float3 axis=xyz(s.axis);
    float scale=1.f/s.velocity.w-1.f;
    f=f+axis*(scale*dot(f,axis));
    d=d+axis*(scale*dot(d,axis));
  }
  // Match spheres_shade.h: closest-approach discriminant, stable roots,
  // and a strict lower bound so a surface ray can find the far wall.
  float a=dot(d,d);
  if (!(a>0)) return;
  float inv=1.f/a,b=-dot(f,d),r2=s.center.w*s.center.w;
  float3 near=f+d*(b*inv);
  float disc=r2-dot(near,near);
  if (!(disc>=0)) return;
  float q=b+copysignf(sqrtf(a*disc),b);
  float t0=q==0 ? -sqrtf(disc*inv) : (dot(f,f)-r2)/q;
  float t1=q==0 ? -t0 : q*inv;
  float lo=fminf(t0,t1),hi=fmaxf(t0,t1);
  float t=lo>optixGetRayTmin() ? lo : hi;
  if (t>optixGetRayTmin() && t<=optixGetRayTmax()) optixReportIntersection(t,0);
}

extern "C" __global__ void __closesthit__sphere() {
  optixSetPayload_0(optixGetInstanceId());
  optixSetPayload_1(optixGetPrimitiveIndex());
  optixSetPayload_2(0);
  optixSetPayload_3(0);
  optixSetPayload_4(__float_as_uint(optixGetRayTmax()));
}
#endif
