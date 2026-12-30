// Match the CPU's ceil-halved mips, including odd image extents.
#include <cuda_fp16.h>
static __device__ int wrap_texel(int i,int n,unsigned mode) {
  if ((unsigned)i<(unsigned)n) return i;
  if (mode==1) return i<0 ? 0 : n-1;
  int period=mode==2 ? 2*n : n;
  i%=period;
  if (i<0) i+=period;
  return i>=n ? period-1-i : i;
}
static __device__ float map_coord(float x,unsigned mode) {
  if (fabsf(x)<=16000.f) return x;
  return mode==1 ? saturate(x) : fmodf(x,2.f);
}
static __device__ float3 texel_mix(float3 a,float3 b,float f) {
  return a+(b-a)*f;
}
static __device__ float3 texel_f16(const uint2 *p,int idx) {
  uint2 raw=p[idx];
  float2 rg=__half22float2(*reinterpret_cast<const __half2 *>(&raw.x));
  float2 ba=__half22float2(*reinterpret_cast<const __half2 *>(&raw.y));
  return make_float3(rg.x,rg.y,ba.x);
}
static __device__ float3 texel_at(const RtImage &im,unsigned level,int idx) {
  if (im.f16) return texel_f16(reinterpret_cast<const uint2 *>(im.level[level]),idx);
  return xyz(reinterpret_cast<const BsCamVec4 *>(im.level[level])[idx]);
}
static __device__ float3 bilinear(const BsCamVec4 *p,int w,int h,unsigned mode,float2 uv) {
  float x=uv.x*w-.5f,y=uv.y*h-.5f;
  int i=(int)floorf(x),j=(int)floorf(y);
  int u=wrap_texel(i,w,mode%3),a=wrap_texel(i+1,w,mode%3);
  int v=wrap_texel(j,h,mode/3)*w,b=wrap_texel(j+1,h,mode/3)*w;
  return texel_mix(texel_mix(xyz(p[v+u]),xyz(p[v+a]),x-i),texel_mix(xyz(p[b+u]),xyz(p[b+a]),x-i),y-j);
}
static __device__ float3 bilinear_f16(const uint2 *p,int w,int h,unsigned mode,float2 uv) {
  float x=uv.x*w-.5f,y=uv.y*h-.5f;
  int i=(int)floorf(x),j=(int)floorf(y);
  int u=wrap_texel(i,w,mode%3),a=wrap_texel(i+1,w,mode%3);
  int v=wrap_texel(j,h,mode/3)*w,b=wrap_texel(j+1,h,mode/3)*w;
  return texel_mix(texel_mix(texel_f16(p,v+u),texel_f16(p,v+a),x-i),
                   texel_mix(texel_f16(p,b+u),texel_f16(p,b+a),x-i),y-j);
}
static __device__ float3 bilinear(const RtImage &im,unsigned mode,float2 uv,unsigned level) {
  int w=(im.width+(1u<<level)-1)>>level,h=(im.height+(1u<<level)-1)>>level;
  if (im.f16) return bilinear_f16(reinterpret_cast<const uint2 *>(im.level[level]),w,h,mode,uv);
  return bilinear(reinterpret_cast<const BsCamVec4 *>(im.level[level]),w,h,mode,uv);
}
// Coverage and IES are always evaluated at level zero in linear light.
static __device__ float map_red(unsigned binding,float2 uv) {
  const RtImage &im=frame.images[rt_image_index(binding,false)];
  unsigned mode=binding>>BS_MAP_BIND_SHIFT;
  if (!isfinite(uv.x) || !isfinite(uv.y)) return texel_at(im,im.levels-1,0).x;
  uv=make_float2(map_coord(uv.x,mode%3),map_coord(uv.y,mode/3));
  return bilinear(im,mode,uv,0).x;
}
struct MapFace {
  const float *a,*b,*c;
  float2 st,u,v;
};
static __device__ MapFace map_face(const RtDraw &o,unsigned tri,float2 bary) {
  const unsigned *span=frame.spans+4*o.mesh;
  const unsigned *ix=frame.indices+span[2]+3*tri;
  const float *a=frame.vertices+8ull*(span[0]+ix[0]);
  const float *b=frame.vertices+8ull*(span[0]+ix[1]);
  const float *c=frame.vertices+8ull*(span[0]+ix[2]);
  float2 u=make_float2(b[6]-a[6],b[7]-a[7]),v=make_float2(c[6]-a[6],c[7]-a[7]);
  float2 st=make_float2(a[6]+u.x*bary.x+v.x*bary.y,a[7]+u.y*bary.x+v.y*bary.y);
  return {a,b,c,make_float2(st.x*o.maps.scale,1.f-st.y*o.maps.scale),u,v};
}

// Payload 1 holds the CPU's per-sample coverage seed until closest-hit
// replaces it with the primitive ID. Repeated any-hit invocations and
// visitation order never advance a random stream (see ../bvh.c).
#ifndef BS_WAVEFRONT_CUDA
extern "C" __global__ void __anyhit__coverage() {
  unsigned id=optixGetInstanceId(),tri=optixGetPrimitiveIndex();
  const RtDraw &o=frame.draws[id];
  if (!o.maps.alpha) return;
  MapFace f=map_face(o,tri,optixGetTriangleBarycentrics());
  float alpha=saturate(map_red(o.maps.alpha,f.st));
  if (o.maps.cutoff>0.f) {
    if (alpha<o.maps.cutoff) optixIgnoreIntersection();
    return;
  }
  float3 p=optixGetWorldRayOrigin(),d=optixGetWorldRayDirection();
  unsigned x=__float_as_uint(p.x)*0x9e3779b9u^__float_as_uint(d.x)*0x27d4eb2du;
  unsigned y=__float_as_uint(p.y)*0x85ebca6bu^__float_as_uint(d.y)*0x94d049bbu;
  unsigned z=__float_as_uint(p.z)*0xc2b2ae35u^__float_as_uint(d.z)*0x369dea0fu;
  unsigned key=optixGetPayload_1()^hash32(x^y^z);
  unsigned bits=hash32(key^hash32(id+0x1cc3u)^hash32(tri+0x2351u));
  if (alpha<=((bits>>9)+.5f)*0x1p-23f) optixIgnoreIntersection();
}
#endif

struct MapUV { float2 st,dx,dy; };
static __device__ float3 map_edge(const PoseFrame &pf,float3 e) {
  return pf.x*e.x+pf.y*e.y+pf.z*e.z;
}
static __device__ float2 map_step(const MapFace &f,float x,float y,float k) {
  return make_float2(k*(f.u.x*x+f.v.x*y),-k*(f.u.y*x+f.v.y*y));
}
static __device__ MapUV map_footprint(const MapFace &f,float3 ab,float3 ac,float3 ray,
                                      float3 forward,float width,float scale) {
  MapUV uv={f.st,{},{}};
  float3 x=cross(ac,ray),y=cross(ray,ab);
  float det=dot(ab,x);
  if (fabsf(det)<=1.e-24f) return uv;
  float3 axis=ray;
  if (dot(forward,forward)>.5f) {
    axis=forward;
    float spp=frame.camera.quality.x;
    if (frame.camera.tuning.z) spp=fminf(spp,frame.camera.limits.w);
    width*=saturate(2.f*rsqrtf(spp)*dot(ray,axis));
  }
  float3 right=basis_x(axis),up=cross(axis,right);
  float k=scale*width/det;
  uv.dx=map_step(f,dot(x,right),dot(y,right),k);
  uv.dy=map_step(f,dot(x,up),dot(y,up),k);
  return uv;
}

// Integrate along the projected footprint's major axis, filtering the
// minor one trilinearly. Limit anisotropy to 16 as in ../maps.c.
static __device__ __noinline__ float3 map_sample(unsigned binding,bool color,MapUV uv) {
  const RtImage &im=frame.images[rt_image_index(binding,color)];
  unsigned mode=binding>>BS_MAP_BIND_SHIFT;
  if (im.levels==1) return texel_at(im,0,0);
  if (im.tex && mode==0u) {
    if (!isfinite(uv.st.x) || !isfinite(uv.st.y) || !isfinite(uv.dx.x) || !isfinite(uv.dx.y) ||
        !isfinite(uv.dy.x) || !isfinite(uv.dy.y))
      return texel_at(im,im.levels-1,0);
    float4 t=tex2DGrad<float4>(im.tex,uv.st.x,uv.st.y,uv.dx,uv.dy);
    return make_float3(t.x,t.y,t.z);
  }
  float ax=uv.dx.x*im.width,ay=uv.dx.y*im.height,bx=uv.dy.x*im.width,by=uv.dy.y*im.height;
  float xx=ax*ax+bx*bx,xy=ax*ay+bx*by,yy=ay*ay+by*by;
  float d=sqrtf((xx-yy)*(xx-yy)+4*xy*xy),large=.5f*(xx+yy+d);
  float major=sqrtf(large);
  if (!isfinite(major) || !isfinite(uv.st.x) || !isfinite(uv.st.y))
    return texel_at(im,im.levels-1,0);
  float2 st=make_float2(map_coord(uv.st.x,mode%3),map_coord(uv.st.y,mode/3));
  if (major<=1.f) return bilinear(im,mode,st,0);
  float minor=fmaxf(fmaxf(1.f,major/16.f),sqrtf(fmaxf(0.f,.5f*(xx+yy-d))));
  float lod=log2f(minor);
  if (lod>=im.levels-1) return texel_at(im,im.levels-1,0);
  unsigned l=(unsigned)lod,n=(unsigned)fminf(16.f,fmaxf(1.f,ceilf(major/minor-.05f)));
  float2 axis=xx>yy ? make_float2(large-yy,xy) : make_float2(xy,large-xx);
  float norm=fmaxf(1.e-15f,sqrtf(axis.x*axis.x+axis.y*axis.y));
  axis.x*=major/(norm*im.width);
  axis.y*=major/(norm*im.height);
  float3 sum=rgb(0.f);
  for (unsigned i=0;i<n;i++) {
    float t=(i+.5f)/n-.5f;
    float2 q=make_float2(st.x+t*axis.x,st.y+t*axis.y);
    float3 a=bilinear(im,mode,q,l);
    sum=sum+(lod==l ? a : texel_mix(a,bilinear(im,mode,q,l+1),lod-l));
  }
  return sum/(float)n;
}

struct Shaded {
  float3 albedo,emit;
  float rough,metallic,coat_rough,water;
};

static __device__ float texture_material(const RtDraw &o,const PoseFrame &pf,Shaded &sh,
                                         Surface &s,Hit hit,float3 wo,float width,float3 forward,float time) {
  const RtMaps &t=o.maps;
  unsigned span=frame.spans[4*o.mesh+1];
  if (!(t.albedo|t.normal|t.roughness|t.metal_rough|t.emission|t.metal|t.coat_rough|t.ao|t.wetness|(span&BS_SPAN_PAINT)))
    return 1.f;
  MapFace f=map_face(o,hit.tri,make_float2(hit.u,hit.v));
  float3 a0=vertex_at(f.a,span,time);
  float3 ab=vertex_at(f.b,span,time)-a0,ac=vertex_at(f.c,span,time)-a0;
  float3 edge=map_edge(pf,ab),other=map_edge(pf,ac);
  MapUV uv=map_footprint(f,edge,other,-wo,forward,width,t.scale);
  if (t.albedo) sh.albedo=sh.albedo*map_sample(t.albedo,true,uv);
  if (t.roughness) sh.rough*=map_sample(t.roughness,false,uv).x;
  if (t.metal_rough) {
    float3 mr=map_sample(t.metal_rough,false,uv);
    sh.rough*=mr.y;
    sh.metallic*=mr.z;
  }
  if (t.emission) sh.emit=sh.emit*map_sample(t.emission,true,uv);
  if (t.metal) sh.metallic*=map_sample(t.metal,false,uv).x;
  if (t.coat_rough) sh.coat_rough=saturate(sh.coat_rough*map_sample(t.coat_rough,false,uv).x);
  if (span&BS_SPAN_PAINT) {
    // The paint plane follows all positions. Tint multiplies albedo,
    // while paint's roughness and metalness channels are signed deltas.
    unsigned offset=8*(span&BS_SPAN_COUNT_MASK)*(span&BS_SPAN_MOVING ? 2 : 1);
    const float *a=f.a+offset,*b=f.b+offset,*c=f.c+offset;
    float3 tint=load3(a);
    tint=tint+(load3(b)-tint)*hit.u+(load3(c)-tint)*hit.v;
    float dr=a[6]+(b[6]-a[6])*hit.u+(c[6]-a[6])*hit.v;
    float dm=a[7]+(b[7]-a[7])*hit.u+(c[7]-a[7])*hit.v;
    sh.albedo=sh.albedo*tint;
    sh.rough=saturate(sh.rough+dr);
    sh.metallic=saturate(sh.metallic+dm);
  }
  if (t.normal) {
    float det=f.u.x*f.v.y-f.u.y*f.v.x;
    float3 ty=(other*f.u.x-edge*f.v.x)*det;
    float3 y=cross(s.n,s.tangent);
    if (dot(y,ty)<0.f) y=-y;
    float3 q=map_sample(t.normal,false,uv)*2.f-rgb(1.f);
    float3 bump=(s.tangent*q.x+y*(q.y*t.flip_y))*(t.normal_strength/fmaxf(.1f,q.z));
    float len=sqrtf(dot(q,q));
    if (len>.05f && len<.999f) {
      float k=fminf(t.normal_strength,1.5f),variance=(1.f-len)/len*k*k;
      sh.rough=sqrtf(saturate(sh.rough*sh.rough+variance));
      sh.coat_rough=sqrtf(saturate(sh.coat_rough*sh.coat_rough+variance));
    }
    float3 tilted=unit(s.n+bump);
    if (dot(tilted,wo)>1.e-5f) {
      s.n=o.material.medium.w>1.f ? tilted : valid_reflection(s.g,wo,tilted);
      s.tangent=material_tangent(pf.x,pf.y,pf.z,f.a,f.b,f.c,ab,ac,s.n);
    }
  }
  if (t.wetness) {
    float water=t.water*map_sample(t.wetness,false,uv).x;
    sh.water=water;
    if (water>0.f) {
      sh.albedo=sh.albedo*(1.f-.6f*water);
      sh.rough=sh.rough+(.39f-sh.rough)*water;
    }
  }
  if (!t.ao) return 1.f;
  float ao=saturate(map_sample(t.ao,false,uv).x);
  return 1.f+t.ao_strength*(ao-1.f);
}
