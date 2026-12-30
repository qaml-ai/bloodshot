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
#include "motion.h"

extern "C" __global__ void __miss__sky() { optixSetPayload_0(miss); }
extern "C" __global__ void __miss__nop() {}
extern "C" __global__ void __closesthit__nop() {}
extern "C" __global__ void __closesthit__triangle() {
  float2 uv=optixGetTriangleBarycentrics();
  optixSetPayload_0(optixGetInstanceId());
  optixSetPayload_1(optixGetPrimitiveIndex());
  optixSetPayload_2(__float_as_uint(uv.x));
  optixSetPayload_3(__float_as_uint(uv.y));
  optixSetPayload_4(__float_as_uint(optixGetRayTmax()));
}
struct Hit { unsigned id,tri; float u,v,t; };
static __device__ void query_ray(unsigned i) {
  const RtRay &q=frame.rays[i];
  unsigned id=miss,tri=q.coverage,u=0,v=0,t=__float_as_uint(q.direction.w);
  optixTrace((q.mask&512u) ? frame.solid_tree : frame.tree,xyz(q.origin),xyz(q.direction),
             q.origin.w,q.direction.w,q.time,q.mask&255u,OPTIX_RAY_FLAG_NONE,0,1,0,id,tri,u,v,t);
  frame.hits[i]={__uint_as_float(t),__uint_as_float(u),__uint_as_float(v),id,id==miss ? miss : tri};
}
template<bool rigid>
static __device__ Hit intersect(Ray ray,unsigned mask,unsigned coverage,float time,bool reorder=true) {
  if constexpr (rigid) {
    optixTraverse(frame.tree,ray.o,ray.d,0.f,FLT_MAX,0.f,mask,
                  OPTIX_RAY_FLAG_DISABLE_ANYHIT,0,1,0);
    if (reorder && frame.use_ser) {
      unsigned hint=15u,bits=4u;
      if (frame.use_ser==3u) {
        bits=6u;
        if (!optixHitObjectIsHit()) hint=0u;
        else {
          unsigned hid=optixHitObjectGetInstanceId();
          const RtDraw &o=frame.draws[hid];
          unsigned cls=o.kind ? 1u : (o.maps.albedo|o.maps.normal|o.maps.roughness|o.maps.metal_rough) ? 3u : 2u;
          hint=(cls<<4u)|(hid&15u);
        }
      } else {
        hint=optixHitObjectIsHit() ? (optixHitObjectGetInstanceId()&15u) : 15u;
      }
      optixReorder(hint,bits);
    }
    if (!optixHitObjectIsHit()) return {miss,miss,0.f,0.f,0.f};
    float2 uv=optixHitObjectGetTriangleBarycentrics();
    return {optixHitObjectGetInstanceId(),optixHitObjectGetPrimitiveIndex(),
            uv.x,uv.y,optixHitObjectGetRayTmax()};
  } else {
    unsigned id=miss,tri=coverage,u=0,v=0,t=0;
    optixTraverse(frame.tree,ray.o,ray.d,0.f,FLT_MAX,time,mask,OPTIX_RAY_FLAG_NONE,
                  0,1,0,id,tri,u,v,t);
    if (reorder && frame.use_ser) {
      unsigned hint=15u,bits=4u;
      if (frame.use_ser==3u) {
        bits=6u;
        if (!optixHitObjectIsHit()) hint=0u;
        else {
          unsigned hid=optixHitObjectGetInstanceId();
          const RtDraw &o=frame.draws[hid];
          unsigned cls=o.kind ? 1u : (o.maps.albedo|o.maps.normal|o.maps.roughness|o.maps.metal_rough) ? 3u : 2u;
          hint=(cls<<4u)|(hid&15u);
        }
      } else {
        hint=optixHitObjectIsHit() ? (optixHitObjectGetInstanceId()&15u) : 15u;
      }
      optixReorder(hint,bits);
    }
    optixInvoke(id,tri,u,v,t);
    return {id,tri,__uint_as_float(u),__uint_as_float(v),__uint_as_float(t)};
  }
}
template<bool rigid>
static __device__ bool visible(float3 p,float3 dir,float end,unsigned coverage,float time) {
  if constexpr (rigid) {
    optixTraverse(frame.tree,p,dir,0.f,end*(1.f-0x1p-18f),0.f,2,
      OPTIX_RAY_FLAG_TERMINATE_ON_FIRST_HIT|OPTIX_RAY_FLAG_DISABLE_ANYHIT|
      OPTIX_RAY_FLAG_DISABLE_CLOSESTHIT,0,1,0);
    return !optixHitObjectIsHit();
  } else {
    unsigned id=0;
    optixTrace(frame.tree,p,dir,0.f,end*(1.f-0x1p-18f),time,2,
      OPTIX_RAY_FLAG_TERMINATE_ON_FIRST_HIT|OPTIX_RAY_FLAG_DISABLE_CLOSESTHIT,
      0,1,0,id,coverage);
    return id==miss;
  }
}
static __device__ float offset(float p,float n) {
  if (fabsf(p)<0x1p-5f) return p+n*0x1p-16f;
  return __uint_as_float(__float_as_uint(p)+(int)(256*n)*(p<0 ? -1 : 1));
}
static __device__ float3 load3(const float *v) { return make_float3(v[0],v[1],v[2]); }
static __device__ void load_vertex(const float *v,float3 &pos,float3 &nrm) {
  const float4 *q=reinterpret_cast<const float4 *>(v);
  float4 p0=q[0],p1=q[1];
  pos=make_float3(p0.x,p0.y,p0.z);
  nrm=make_float3(p0.w,p1.x,p1.y);
}
static __device__ float3 normal_xform(float3 dx,float3 dy,float3 dz,float3 v) {
  return unit(dx*v.x+dy*v.y+dz*v.z);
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
struct Surface { float3 p,g,n,local,tangent,point; bool front; };
template<bool rigid>
static __device__ Surface surface(const RtDraw &o,const PoseFrame &pf,Hit h,float3 wo,float time) {
  const unsigned *span=frame.spans+4*o.mesh;
  const unsigned *ix=frame.indices+span[2]+3*h.tri;
  const float *a=frame.vertices+8ull*(span[0]+ix[0]);
  const float *b=frame.vertices+8ull*(span[0]+ix[1]);
  const float *c=frame.vertices+8ull*(span[0]+ix[2]);
  float3 va,na,vb,nb,vc,nc;
  if constexpr (rigid) {
    load_vertex(a,va,na);
    load_vertex(b,vb,nb);
    load_vertex(c,vc,nc);
  } else {
    unsigned count=span[1];
    if (!(count&BS_SPAN_MOVING)) {
      load_vertex(a,va,na);
      load_vertex(b,vb,nb);
      load_vertex(c,vc,nc);
    } else {
      va=vertex_at(a,count,time); na=vertex_at(a+3,count,time);
      vb=vertex_at(b,count,time); nb=vertex_at(b+3,count,time);
      vc=vertex_at(c,count,time); nc=vertex_at(c+3,count,time);
    }
  }
  float3 ab=vb-va,ac=vc-va;
  float3 bx=rigid ? xyz(o.x) : pf.x;
  float3 by=rigid ? xyz(o.y) : pf.y;
  float3 bz=rigid ? xyz(o.z) : pf.z;
  float3 bo=rigid ? xyz(o.origin) : pf.origin;
  float3 edge=bx*ab.x+by*ab.y+bz*ab.z;
  float3 other=bx*ac.x+by*ac.y+bz*ac.z;
  float3 g=unit(cross(edge,other));
  float3 n=normal_xform(rigid ? xyz(o.dual_x) : pf.dual_x,
                        rigid ? xyz(o.dual_y) : pf.dual_y,
                        rigid ? xyz(o.dual_z) : pf.dual_z,
                        na+(nb-na)*h.u+(nc-na)*h.v);
  // Match surface.c when vertex normals are absent or cancel.
  if (dot(n,n)<.5f) n=g;
  bool front=dot(n,wo)>=0;
  if (!front) n=-n;
  if (dot(g,wo)<0) g=-g;
  if (rigid || o.material.medium.w<=1) n=valid_reflection(g,wo,n);
  float3 tangent=!rigid && (o.material.anisotropy || o.maps.normal) ? material_tangent(bx,by,bz,a,b,c,ab,ac,n) : rgb(0);
  float3 q=va+ab*h.u+ac*h.v;
  float3 p=bo+bx*q.x+by*q.y+bz*q.z;
  return {make_float3(offset(p.x,g.x),offset(p.y,g.y),offset(p.z,g.z)),g,n,q,tangent,p,front};
}

#include "texture.cu.inc"
#include "light.cu.inc"
#include "glass.cu.inc"

static constexpr unsigned reflected_guide=miss-2;
struct Sample {
  float3 total,diffuse,sky;
  RtGuide guide;
};
template<bool rigid>
static __device__ Sample path(Ray ray,float3 forward,unsigned pixel,Net net,BsCamVec4 *groups) {
  Sample s={};
  s.guide.id=miss;
  s.guide.tint=vec(rgb(1));
  s.guide.z=60000;
  s.guide.rough=-1;
  float3 weight=rgb(1),share=rgb(0),first=rgb(0);
  unsigned limit=(unsigned)frame.camera.quality.y;
  Glass glass{};
  // See pt_guide_smooth_cover. Follow transmitted camera paths to the
  // first textured surface, ignoring reflected samples in the AOV mean.
  bool follow=!rigid && !frame.camera.quality.z;
  float apparent=0;
  float3 tint=rgb(1);
  unsigned coverage=rigid ? 0 : hash32(net.seed+net.sample*0x85ebca6bu);
  float time=rigid ? 0.f : net.time();
  float pdf=0,width=0,spread=rigid ? 0.f : 2*frame.camera.eye.w/frame.height;
  float3 last_lt_n=rgb(0);
  for (unsigned depth=0;depth<=limit;depth++) {
    unsigned key=12*depth;
    unsigned sf=frame.ser_freq ? frame.ser_freq : 1u;
    bool do_ser=frame.use_ser==1u || ((frame.use_ser==2u || frame.use_ser==3u) && depth>0u && ((depth-1u)%sf)==0u);
    Hit hit=intersect<rigid>(ray,rigid ? (depth ? 4u : 1u) : glass.mask,coverage,time,do_ser);
    if (hit.id==miss) {
      float3 sky=weight*escaped(ray.d,pdf,pixel,depth==0,depth==limit,groups,weight);
      s.total=s.total+sky;
      if (!depth) s.sky=sky;
      break;
    }
    if constexpr (!rigid) {
      glass.attenuate(weight,hit.t);
      if (follow) {
        glass.attenuate(tint,hit.t);
        apparent+=hit.t/(glass.inside==miss ? 1.f : frame.draws[glass.inside].material.medium.w);
      }
    }
    const RtDraw &o=frame.draws[hit.id];
    if (!depth) { s.guide.id=hit.id; s.guide.z=hit.t*dot(ray.d,forward); }
    if (depth==1) s.guide.second=hit.t;
    if (o.kind || (depth<limit && (rigid || !o.maps.emission) && peak(xyz(o.emit))>0)) {
      float ratio=pdf && o.kind ? mis(pdf,panel_pdf(o,ray.d,hit.t,ray.o,last_lt_n,hit.id)) : 1.f;
      if (!o.one_sided || dot(xyz(o.z),ray.d)<0) {
        float3 emitted=weight*panel_emission(o,ray.o+ray.d*hit.t,-ray.d)*ratio;
        s.total=s.total+emitted;
        record_group(groups,o.group,emitted);
      }
      break;
    }
    if (depth==limit) break;
    float3 wo=-ray.d;
    PoseFrame pf={};
    if constexpr (!rigid) pf=pose_frame(o,time);
    Surface f=surface<rigid>(o,pf,hit,wo,time);
    Shaded sh={xyz(o.base),xyz(o.emit),o.base.w,o.emit.w,o.coat_rough,rigid ? 0.f : o.maps.water};
    float ao=1.f;
    if constexpr (!rigid) {
      width+=spread*hit.t;
      ao=texture_material(o,pf,sh,f,hit,wo,width,depth ? rgb(0) : forward,time);
      if (o.maps.emission) {
        float3 emitted=weight*sh.emit;
        s.total=s.total+emitted;
        record_group(groups,o.group,emitted);
      }
    }
    float residual=net.draw(key+11);
    bool transmit=false,cover=false;
    if constexpr (!rigid) {
      transmit=glass.select(o.material,residual);
      cover=follow && transmit && o.material.transmission>=1.f && o.material.rough<=.06f &&
            !(o.maps.normal && o.maps.normal_strength>0.f);
    }
    if (!depth || (follow && !cover)) {
      if (depth) { s.guide.id=hit.id; s.guide.z=apparent; }
      s.guide.normal=vec(f.n);
      s.guide.local=vec(f.local);
      s.guide.tint=vec(component_floor(tint*clipped(sh.albedo)*(ao+(1-ao)*sh.metallic),.002f));
      s.guide.rough=sh.rough;
    }
    if constexpr (!rigid) {
      if (transmit) {
        if (!depth || follow) { s.guide.tint=vec(rgb(1)); s.guide.rough=-.5f; }
        if (!glass.step(o,f,hit.id,net,depth,limit,ray,weight,s.total,spread,groups)) break;
        if (cover && glass.mask!=1) s.guide.id=reflected_guide;
        follow=cover && glass.mask==1;
        pdf=0;
        continue;
      }
      follow=false;
      glass.mask=4;
    }
    Bsdf b=closure(sh.albedo,sh.metallic,sh.rough,o.base_ior,o.coat,sh.coat_rough,o.coat_ior,o.coat_kr,
                   o.specular,dot(f.n,wo),(const float2 *)frame.energy,
                   rigid ? 0.f : o.material.anisotropy,f.tangent,f.n,wo,ao,rigid ? 0.f : sh.water);
    bool last=depth+1==limit && !(depth && (frame.lights || frame.sky) && b.ps+b.pc>0);
    float3 diff=rgb(0);
    float water=0,ct;
    if constexpr (!rigid) {
      if (sh.water>0) water=sh.water*glass_fresnel(saturate(dot(wo,f.g)),1.f/1.333f,ct);
    }
    unsigned group=0;
    float3 lit=weight*(1-water)*direct<rigid>(f,b,wo,net,key,last,diff,group,coverage,time);
    s.total=s.total+lit;
    record_group(groups,group,lit);
    if (!depth) { s.diffuse=diff*(1-water); first=s.total; }
    if (last) break;
    if constexpr (!rigid) {
      if (water>0) {
        float p=fminf(.95f,fmaxf(water,.56f*sh.water));
        if (residual<p) {
          weight=weight*(water/p);
          ray={f.p,ray.d-f.g*(2*dot(ray.d,f.g))};
          pdf=0;
          continue;
        }
        residual=(residual-p)/(1-p);
        weight=weight*((1-water)/(1-p));
      }
    }
    float z=net.draw(key+10);
    float3 wi=scatter(b,f.n,wo,net.draw(key+8),net.draw(key+9),z);
    if (dot(wi,f.g)<=0) break;
    float3 value=evaluate(b,f.n,wo,wi,&pdf,&diff);
    if (!(pdf>1.e-9f)) break;
    if (!depth) share=diff/component_floor(value,1.e-10f);
    weight=weight*(value/pdf);
    if (!(peak(weight)>0)) break;
    if (depth>=2) {
      float survive=fminf(.96f,sqrtf(peak(weight)));
      if (residual>=survive) break;
      weight=weight/survive;
    }
    if constexpr (!rigid) {
      float br=z<b.pc ? b.gloss : z<b.pc+b.ps ? sh.rough*sh.rough : 1.f;
      spread=fmaxf(spread,.32f*br);
    }
    ray={f.p,wi};
    last_lt_n=f.n;
  }
  s.diffuse=component_min(s.total,component_floor(s.diffuse+(s.total-first)*share,0.f));
  return s;
}

#include "film.cu.inc"
#include "vol_air.cu.inc"
#include "vol_medium.cu.inc"
#include "vol_shafts.cu.inc"
