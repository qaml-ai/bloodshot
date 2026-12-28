// OptiX device program. Primary, visibility and indirect rays traverse the
// same instanced hardware hierarchy. Only raygen calls trace (stack depth 1).
#include <optix.h>
#include <float.h>
#include "packet.h"
extern "C" { __constant__ RtLaunch frame; }

constexpr float PI=3.14159265358979323846f;
constexpr unsigned miss=~0u;
static __device__ float3 xyz(BsCamVec4 a) { return make_float3(a.x,a.y,a.z); }
static __device__ BsCamVec4 vec(float3 a,float w=0) { return {a.x,a.y,a.z,w}; }
static __device__ float3 rgb(float a) { return make_float3(a,a,a); }
static __device__ float3 operator+(float3 a,float3 b) { return make_float3(a.x+b.x,a.y+b.y,a.z+b.z); }
static __device__ float3 operator-(float3 a,float3 b) { return make_float3(a.x-b.x,a.y-b.y,a.z-b.z); }
static __device__ float3 operator-(float3 a) { return make_float3(-a.x,-a.y,-a.z); }
static __device__ float3 operator*(float3 a,float3 b) { return make_float3(a.x*b.x,a.y*b.y,a.z*b.z); }
static __device__ float3 operator*(float3 a,float b) { return make_float3(a.x*b,a.y*b,a.z*b); }
static __device__ float3 operator/(float3 a,float b) { return a*(1.f/b); }
static __device__ float3 operator/(float3 a,float3 b) { return make_float3(a.x/b.x,a.y/b.y,a.z/b.z); }
static __device__ float dot(float3 a,float3 b) { return a.x*b.x+a.y*b.y+a.z*b.z; }
static __device__ float3 cross(float3 a,float3 b) {
  return make_float3(a.y*b.z-a.z*b.y,a.z*b.x-a.x*b.z,a.x*b.y-a.y*b.x);
}
static __device__ float3 unit(float3 v) { return v*rsqrtf(fmaxf(1.e-32f,dot(v,v))); }
static __device__ float peak(float3 a) { return fmaxf(a.x,fmaxf(a.y,a.z)); }
static __device__ float saturate(float x) { return fminf(1.f,fmaxf(0.f,x)); }
#include "sampling.cu.inc"
#include "bsdf.cu.inc"

extern "C" __global__ void __miss__sky() { optixSetPayload_0(miss); }
extern "C" __global__ void __closesthit__triangle() {
  float2 uv=optixGetTriangleBarycentrics();
  optixSetPayload_0(optixGetInstanceId());
  optixSetPayload_1(optixGetPrimitiveIndex());
  optixSetPayload_2(__float_as_uint(uv.x));
  optixSetPayload_3(__float_as_uint(uv.y));
  optixSetPayload_4(__float_as_uint(optixGetRayTmax()));
}
struct Hit { unsigned id,tri; float u,v,t; };
static __device__ Hit intersect(Ray ray,unsigned mask) {
  unsigned id=miss,tri=0,u=0,v=0,t=0;
  optixTrace(frame.tree,ray.o,ray.d,0.f,FLT_MAX,0.f,mask,OPTIX_RAY_FLAG_DISABLE_ANYHIT,
             0,1,0,id,tri,u,v,t);
  return {id,tri,__uint_as_float(u),__uint_as_float(v),__uint_as_float(t)};
}
static __device__ bool visible(float3 p,float3 dir,float end) {
  unsigned id=0;
  optixTrace(frame.tree,p,dir,0.f,end*(1.f-0x1p-18f),0.f,2,
    OPTIX_RAY_FLAG_DISABLE_ANYHIT|OPTIX_RAY_FLAG_TERMINATE_ON_FIRST_HIT|OPTIX_RAY_FLAG_DISABLE_CLOSESTHIT,
    0,1,0,id);
  return id==miss;
}
static __device__ float offset(float p,float n) {
  if (fabsf(p)<0x1p-5f) return p+n*0x1p-16f;
  return __uint_as_float(__float_as_uint(p)+(int)(256*n)*(p<0 ? -1 : 1));
}
static __device__ float3 load3(const float *v) { return make_float3(v[0],v[1],v[2]); }
static __device__ float3 normal(const RtDraw &o,float3 v) {
  return unit(xyz(o.dual_x)*v.x+xyz(o.dual_y)*v.y+xyz(o.dual_z)*v.z);
}
static __device__ float3 valid_reflection(float3 g,float3 wo,float3 n) {
  float3 r=n*(2*dot(wo,n))-wo;
  float rng=dot(r,g),threshold=fminf(.08f,fmaxf(0.f,dot(wo,g)));
  if (rng>=threshold) return n;
  float3 proj=r-g*rng;
  float3 rn=dot(proj,proj)>1.e-12f ? unit(proj)*sqrtf(1-threshold*threshold)+g*threshold : g;
  float3 h=wo+rn;
  return dot(h,h)>1.e-8f ? unit(h) : g;
}
struct Surface { float3 p,g,n,local; };
static __device__ Surface surface(const RtDraw &o,Hit h,float3 wo) {
  const unsigned *span=frame.spans+4*o.mesh;
  const unsigned *ix=frame.indices+span[2]+3*h.tri;
  const float *a=frame.vertices+8*(span[0]+ix[0]);
  const float *b=frame.vertices+8*(span[0]+ix[1]);
  const float *c=frame.vertices+8*(span[0]+ix[2]);
  float3 ab=load3(b)-load3(a),ac=load3(c)-load3(a),na=load3(a+3);
  float3 g=normal(o,cross(ab,ac));
  float3 n=normal(o,na+(load3(b+3)-na)*h.u+(load3(c+3)-na)*h.v);
  if (dot(g,wo)<0) g=-g;
  // Match surface.c when vertex normals are absent or cancel.
  if (dot(n,n)<.5f) n=g;
  if (dot(n,wo)<0) n=-n;
  float3 q=load3(a)+ab*h.u+ac*h.v;
  float3 p=xyz(o.origin)+xyz(o.x)*q.x+xyz(o.y)*q.y+xyz(o.z)*q.z;
  return {make_float3(offset(p.x,g.x),offset(p.y,g.y),offset(p.z,g.z)),g,valid_reflection(g,wo,n),q};
}

#include "light.cu.inc"

struct Sample {
  float3 total,diffuse;
  RtGuide guide;
};
static __device__ Sample path(Ray ray,float3 forward,unsigned pixel,Net net) {
  Sample s={};
  s.guide.id=miss;
  s.guide.tint=vec(rgb(1));
  s.guide.z=60000;
  s.guide.rough=-1;
  float3 weight=rgb(1),share=rgb(0),first=rgb(0);
  unsigned limit=(unsigned)frame.camera.quality.y;
  float pdf=0;
  for (unsigned depth=0;depth<=limit;depth++) {
    unsigned key=12*depth;
    Hit hit=intersect(ray,depth ? 4 : 1);
    if (hit.id==miss) {
      s.total=s.total+weight*escaped(ray.d,pdf,pixel,depth==0,depth==limit);
      break;
    }
    const RtDraw &o=frame.draws[hit.id];
    if (!depth) { s.guide.id=hit.id; s.guide.z=hit.t*dot(ray.d,forward); }
    if (depth==1) s.guide.second=hit.t;
    if (o.kind || (depth<limit && peak(xyz(o.emit))>0)) {
      float ratio=pdf && o.kind ? mis(pdf,panel_pdf(o,ray.d,hit.t)) : 1.f;
      if (!o.one_sided || dot(xyz(o.z),ray.d)<0)
        s.total=s.total+weight*xyz(o.emit)*ratio;
      break;
    }
    if (depth==limit) break;
    float3 wo=-ray.d;
    Surface f=surface(o,hit,wo);
    if (!depth) {
      s.guide.normal=vec(f.n);
      s.guide.local=vec(f.local);
      s.guide.tint=vec(component_floor(clipped(xyz(o.base)),.002f));
      s.guide.rough=o.base.w;
    }
    Bsdf b=closure(xyz(o.base),o.emit.w,o.base.w,o.base_ior,o.coat,o.coat_rough,o.coat_ior,
                   o.specular,dot(f.n,wo),(const float2 *)frame.energy);
    bool last=depth+1==limit && !(depth && (frame.lights || frame.sky) && b.ps+b.pc>0);
    float3 diff=rgb(0);
    s.total=s.total+weight*direct(f,b,wo,net,key,last,diff);
    if (!depth) { s.diffuse=diff; first=s.total; }
    if (last) break;
    float3 wi=scatter(b,f.n,wo,net.draw(key+8),net.draw(key+9),net.draw(key+10));
    if (dot(wi,f.g)<=0) break;
    float3 value=evaluate(b,f.n,wo,wi,&pdf,&diff);
    if (!(pdf>1.e-9f)) break;
    if (!depth) share=diff/component_floor(value,1.e-10f);
    weight=weight*(value/pdf);
    if (!(peak(weight)>0)) break;
    if (depth>=2) {
      float survive=fminf(.96f,sqrtf(peak(weight)));
      if (net.draw(key+11)>=survive) break;
      weight=weight/survive;
    }
    ray={f.p,wi};
  }
  s.diffuse=component_min(s.total,component_floor(s.diffuse+(s.total-first)*share,0.f));
  return s;
}

#include "film.cu.inc"
