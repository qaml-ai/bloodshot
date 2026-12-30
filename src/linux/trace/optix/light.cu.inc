// Power-heuristic MIS between analytic light picks and BSDF continuations.
// The host has already built the linear sky pixels and solid-angle CDF.
#include "light_tree.cu.inc"

static __device__ float mis(float a,float b) {
  float r=b/fmaxf(a,1.e-30f);
  return 1.f/(1.f+r*r);
}
static __device__ float panel_area_pdf_pick(const RtDraw &o,float pick,float3 d,float distance) {
  return pick*distance*distance/fmaxf(1.e-15f,fabsf(dot(d,xyz(o.z)))*o.area);
}
static __device__ float panel_area_pdf(const RtDraw &o,float3 d,float distance) {
  return panel_area_pdf_pick(o,(1-frame.sky_pick)*o.pmf,d,distance);
}

// Near-field angular warp from ../aperture.h. The MIS path that hits a
// panel and the direct sampler must use the same two strip Jacobians.
struct Portal {
  float3 u,v;
  float width,height,x,y,z,warp;
};
static __device__ bool portal(const RtDraw &o,float3 p,Portal &l) {
  float r2=o.portal_r2;
  if (!(r2>0.f)) return false;
  float3 d=xyz(o.origin)-p;
  float z=fabsf(dot(xyz(o.z),d));
  if (z*z>=r2) return false;
  float3 u=xyz(o.x)*o.portal_inv_w,v=xyz(o.y)*o.portal_inv_h;
  float a=dot(u,d),b=dot(v,d);
  float dx=fmaxf(0.f,fabsf(a)-.5f*o.portal_w),dy=fmaxf(0.f,fabsf(b)-.5f*o.portal_h);
  float d2=z*z+dx*dx+dy*dy;
  if (d2>=r2) return false;
  l={u,v,o.portal_w,o.portal_h,a,b,z,fminf(1.f,1.5f*(1.f-d2/r2))};
  return true;
}
static __device__ float strip_x(const Portal &l) {
  float y=fmaxf(0.f,fabsf(l.y)-.5f*l.height);
  return l.warp/fmaxf(.02f*l.width,sqrtf(l.z*l.z+y*y));
}
static __device__ float strip_y(const Portal &l,float x) {
  return l.warp/fmaxf(.02f*l.height,sqrtf(l.z*l.z+x*x));
}
static __device__ float interval(float x,float w,float k,float u,float &density) {
  float a=x-.5f*w,b=x+.5f*w,A=1.f+k*fabsf(a),B=1.f+k*fabsf(b);
  if (a>=0 || b<=0) {
    float t=B+u*(A-B);
    density*=t*t/(A*B);
    return a+u*w*(A/t);
  }
  float low=a/A,delta=b/B-low,q=low+u*delta,den=1.f-k*fabsf(q);
  density*=w*den*den/delta;
  return fminf(b,fmaxf(a,q/den));
}
static __device__ float strip_density(float x,float w,float k,float v) {
  float a=x-.5f*w,b=x+.5f*w,A=1.f+k*fabsf(a),B=1.f+k*fabsf(b);
  float jac=(a>=0 || b<=0) ? A*B : w/(b/B-a/A),scale=1.f+k*fabsf(v);
  return jac/(scale*scale);
}
template <bool UseLt = true>
static __device__ float panel_pdf(const RtDraw &o,float3 d,float distance,float3 p,
                                  float3 lt_n={0.f,0.f,0.f},unsigned obj_id=0u) {
  float pick=(UseLt && frame.light_tree) ? lt_pmf_light(frame.light_tree,p,lt_n,obj_id)
                                         : (1.f-frame.sky_pick)*o.pmf;
  float pdf=panel_area_pdf_pick(o,pick,d,distance);
  Portal l;
  if (!portal(o,p,l)) return pdf;
  float x=dot(d*distance,l.u),y=dot(d*distance,l.v);
  return pdf*strip_density(l.x,l.width,strip_x(l),x)*strip_density(l.y,l.height,strip_y(l,x),y);
}
static __device__ float3 panel_sample(const RtDraw &o,float3 p,float a,float b,float &density) {
  Portal l;
  if (!portal(o,p,l)) return xyz(o.origin)+xyz(o.x)*(a-.5f)+xyz(o.y)*(b-.5f);
  float x=interval(l.x,l.width,strip_x(l),a,density);
  float y=interval(l.y,l.height,strip_y(l,x),b,density);
  return xyz(o.origin)+l.u*(x-l.x)+l.v*(y-l.y);
}
static __device__ float feather(float x) {
  float t=saturate(x);
  return t*t*(3.f-2.f*t);
}
static __device__ float barn_door(float width,float x) {
  if (width<=0.f) return 1.f;
  float edge=fminf(.012f,width*.1f);
  return feather((width-fabsf(x))/edge);
}
static __device__ float3 panel_emission(const RtDraw &o,float3 p,float3 outgoing) {
  if (o.kind==BS_DRAW_SPOT) {
    float z=dot(xyz(o.z),outgoing);
    if (z<=o.cone.y) return rgb(0.f);
    float x=dot(unit(xyz(o.x)),outgoing)/z,y=dot(unit(xyz(o.y)),outgoing)/z;
    float beam=feather((z-o.cone.y)/(o.cone.x-o.cone.y));
    beam*=barn_door(o.cone.z,x)*barn_door(o.cone.w,y);
    if (o.maps.profile) {
      float scale=.5f*o.cone.y/sqrtf(1.f-o.cone.y*o.cone.y);
      beam*=map_red(o.maps.profile,make_float2(.5f+x*scale,.5f-y*scale));
    }
    return xyz(o.emit)*beam;
  }
  if (o.kind==BS_DRAW_DIFFUSER || o.kind==BS_DRAW_SILK) {
    float3 d=p-xyz(o.origin);
    float a=cosf(PI*dot(xyz(o.dual_x),d))*cosf(PI*dot(xyz(o.dual_y),d));
    return xyz(o.emit)*(a*a);
  }
  return xyz(o.emit);
}

static __device__ bool linear_sky() {
  float source=frame.camera.env.x;
  return source>0.f && source!=floorf(source);
}
static __device__ float3 cell(unsigned i,float &pdf,float u,float v) {
  pdf=frame.sky_pick*frame.sky_pdf[i];
  // Bilinear RGBE uses repeat in longitude and clamp in latitude. The
  // selection probability is still that of the original discrete cell.
  if (linear_sky())
    return bilinear(frame.sky,frame.sky_width,frame.sky_height,3,make_float2(u,v))*frame.camera.env.y;
  return xyz(frame.sky[i])*frame.camera.env.y;
}
// One raygen invocation owns the entire pixel. Optional AOVs never
// participate in the beauty reduction or require cross-thread atomics.
static __device__ void record_group(BsCamVec4 *groups,unsigned index,float3 value) {
  if (groups) groups[index]=vec(xyz(groups[index])+value);
}
template <bool UseLt = true>
static __device__ float3 escaped(float3 dir,float pdf,unsigned pixel,bool first,bool terminal,
                                 BsCamVec4 *groups=nullptr,float3 weight={}) {
  const BsCamera &c=frame.camera;
  bool plate=first && frame.backdrop;
  float3 sky=plate ? xyz(frame.backdrop[pixel]) : terminal ? rgb(0)
             : xyz(c.sky)+xyz(c.dome)*powf(saturate(dir.y),c.dome.w);
  record_group(groups,0,sky*weight);
  if (frame.finite_suns) {
    if (UseLt && frame.light_tree) {
      const LtHeader &hdr=*reinterpret_cast<const LtHeader *>(frame.light_tree);
      const LtDistant *dist=reinterpret_cast<const LtDistant *>(frame.light_tree+hdr.distant_offset);
      for (unsigned j=0;j<hdr.distant_count;j++) {
        const RtDraw &o=frame.draws[dist[j].light_idx];
        float k=o.cone.x;
        if (o.kind!=BS_DRAW_DIRECTIONAL || k>=1 || -dot(dir,xyz(o.z))<k) continue;
        float p=(1-frame.sky_pick)*o.pmf/(2*PI*(1-k));
        float3 sun=xyz(o.emit)*((pdf>0 ? mis(pdf,p) : 1.f)/(PI*(1-k)*(1+k)));
        record_group(groups,o.group,weight*sun);
        sky=sky+sun;
      }
    } else {
      for (unsigned j=0;j<frame.lights;j++) {
        const RtDraw &o=frame.draws[frame.draws[j].light];
        float k=o.cone.x;
        if (o.kind!=BS_DRAW_DIRECTIONAL || k>=1 || -dot(dir,xyz(o.z))<k) continue;
        float p=(1-frame.sky_pick)*o.pmf/(2*PI*(1-k));
        float3 sun=xyz(o.emit)*((pdf>0 ? mis(pdf,p) : 1.f)/(PI*(1-k)*(1+k)));
        record_group(groups,o.group,weight*sun);
        sky=sky+sun;
      }
    }
  }
  if (plate || !frame.sky) return sky;
  float u=.5f+(c.env.z-atan2f(dir.x,dir.z))/(2*PI);
  float v=acosf(fminf(1.f,fmaxf(-1.f,dir.y)))/PI;
  u-=floorf(u);
  if (linear_sky() && u>=1.f) u=0.f;
  unsigned x=min(frame.sky_width-1,(unsigned)(u*frame.sky_width));
  unsigned y=min(frame.sky_height-1,(unsigned)(v*frame.sky_height));
  float p;
  float3 flux=cell(y*frame.sky_width+x,p,u,v);
  float3 hdri=flux*(pdf>0 ? mis(pdf,p) : 1.f);
  record_group(groups,0,hdri*weight);
  return sky+hdri;
}
static __device__ float3 dome(float a,float b,float3 &dir,float &pdf) {
  unsigned y=0,yend=frame.sky_height;
  while (y+1<yend) {
    unsigned mid=(y+yend)>>1;
    if (frame.row_cdf[mid]<=a) y=mid; else yend=mid;
  }
  unsigned base=y*frame.sky_width,i=base,end=base+frame.sky_width;
  while (i+1<end) {
    unsigned mid=(i+end)>>1;
    if (frame.cdf[mid]<=a) i=mid; else end=mid;
  }
  double span=frame.cdf[i+1]-frame.cdf[i];
  float u=span>0 ? saturate((float)((a-frame.cdf[i])/span)) : 0.f;
  unsigned x=i-base;
  float phi=2*PI*(.5f-(x+u)/frame.sky_width)+frame.camera.env.z;
  float mu=frame.row_cos[y]*(1-b)+frame.row_cos[y+1]*b;
  float r=sqrtf(saturate(1-mu*mu));
  float sp,cp;
  sincosf(phi,&sp,&cp);
  dir=make_float3(r*sp,mu,r*cp);
  return cell(i,pdf,(x+u)/frame.sky_width,linear_sky() ? acosf(fminf(1.f,fmaxf(-1.f,mu)))/PI : 0.f);
}
// A finite point samples the subtended spherical cap from outside, or
// a point on the whole sphere from inside. Its falloff uses the distance
// to the centre. The shadow ends at the sampled surface (../light.c).
static __device__ float3 point_light(const RtDraw &o,float3 p,float a,float v,float3 &wi,float &end) {
  float3 d=xyz(o.origin)-p;
  float d2=dot(d,d),r=o.maps.radius,r2=r*r,gain=1.f;
  if (r>0.f && d2>r2) {
    float s2=saturate(r2/d2),h=s2/(1.f+sqrtf(1.f-s2)),k=a*h;
    float3 n=d/sqrtf(d2),x=basis_x(n);
    wi=n*(1.f-k)+(x*cosf(2*PI*v)+cross(n,x)*sinf(2*PI*v))*sqrtf(fmaxf(0.f,k*(2.f-k)));
    float along=dot(d,wi);
    float3 lateral=d-wi*along;
    end=fmaxf(0.f,along-sqrtf(fmaxf(0.f,r2-dot(lateral,lateral))));
    gain=2.f/(2.f-h);
  } else {
    if (r>0.f) {
      float z=1.f-2.f*a,ring=sqrtf(saturate(1.f-z*z));
      d=d+make_float3(cosf(2*PI*v)*ring,sinf(2*PI*v)*ring,z)*r;
    }
    float length2=dot(d,d);
    if (length2<=(r>0.f ? 1.e-12f : 0.f)) { end=0.f; return rgb(0.f); }
    end=sqrtf(length2);
    wi=d/end;
  }
  float z=-dot(wi,xyz(o.z)),outer=o.cone.y,inner=o.cone.x;
  float beam=outer<0.f ? 1.f : feather((z-outer)/(inner-outer));
  if (o.maps.profile) {
    float lx=-dot(wi,xyz(o.x)),ly=-dot(wi,xyz(o.y));
    float phi=lx*lx+ly*ly>1.e-12f ? atan2f(ly,lx) : 0.f;
    float u=phi/(2*PI)+(phi<0.f ? 1.f : 0.f);
    float theta=acosf(fminf(1.f,fmaxf(-1.f,z)))/PI;
    beam*=fmaxf(0.f,map_red(o.maps.profile,make_float2(u,theta)));
  }
  return xyz(o.emit)*(beam/(d2+o.cone.z))*gain;
}
struct DirectSample {
  float3 wi,rad,diff;
  float end;
  unsigned group;
  bool ok;
};
template <bool UseLt = true>
static __device__ DirectSample direct_propose(const Surface &s,const Bsdf &b,float3 wo,
                                              Net net,unsigned key,bool last) {
  DirectSample out={};
  float a=net.draw(key+5),v=net.draw(key+6),pick=net.draw(key+7);
  float3 wi,emission;
  float pdf,end=FLT_MAX,specular=1;
  bool delta=false;
  if (pick<frame.sky_pick || frame.sky_pick==1) {
    emission=dome(a,v,wi,pdf);
  } else {
    if (!frame.lights) return out;
    float u=(pick-frame.sky_pick)/(1-frame.sky_pick);
    unsigned obj_id=0u;
    float pick_pmf=0.f;
    if (UseLt && frame.light_tree) {
      if (!lt_sample_light(frame.light_tree,s.p,s.n,u,obj_id,pick_pmf)) return out;
    } else {
      unsigned left=0,right=frame.lights-1;
      while (left<right) {
        unsigned mid=(left+right)/2;
        if (frame.draws[frame.draws[mid].light].cdf>u) right=mid; else left=mid+1;
      }
      obj_id=frame.draws[left].light;
      pick_pmf=(1-frame.sky_pick)*frame.draws[obj_id].pmf;
    }
    const RtDraw &o=frame.draws[obj_id];
    out.group=o.group;
    emission=xyz(o.emit);
    pdf=pick_pmf;
    if (o.kind==BS_DRAW_DIRECTIONAL) {
      float k=o.cone.x;
      wi=-xyz(o.z);
      delta=k>=1;
      if (!delta) {
        float3 x=basis_x(wi);
        float mu=1-a*(1-k);
        wi=wi*mu+(x*cosf(2*PI*v)+cross(wi,x)*sinf(2*PI*v))*sqrtf(saturate(1-mu*mu));
        pdf/=2*PI*(1-k);
        emission=emission/(PI*(1-k)*(1+k));
      }
    } else if (o.kind==BS_DRAW_POINT_LIGHT) {
      emission=point_light(o,s.p,a,v,wi,end);
      if (!(end>0.f)) return out;
      specular=o.specular;
      delta=true;
    } else {
      float density=1.f;
      float3 at=panel_sample(o,s.p,a,v,density),d=at-s.p;
      end=sqrtf(dot(d,d));
      if (end<1.e-8f) return out;
      wi=d/end;
      if (o.one_sided && dot(wi,xyz(o.z))>=0) return out;
      emission=panel_emission(o,at,-wi);
      pdf=density*panel_area_pdf_pick(o,pick_pmf,wi,end);
      delta=!o.mask;
      specular=o.specular;
    }
  }
  if (!(pdf>0) || dot(wi,s.g)<=0 || dot(wi,s.n)<=0) return out;
  float other;
  float3 diff;
  float3 response=evaluate(b,s.n,wo,wi,&other,&diff);
  if (specular!=1) response=diff+(response-diff)*specular;
  float3 flux=emission*((last || delta ? 1.f : mis(pdf,other))/pdf);
  float3 rad=response*flux;
  if (!(peak(rad)>0.f)) return out;
  out.wi=wi;
  out.rad=rad;
  out.diff=diff*flux;
  out.end=end;
  out.ok=true;
  return out;
}
template<bool rigid>
static __device__ float3 direct(const Surface &s,const Bsdf &b,float3 wo,Net net,unsigned key,
                                 bool last,float3 &diffuse,unsigned &group,unsigned coverage,float time) {
  DirectSample ds=direct_propose(s,b,wo,net,key,last);
  group=ds.group;
  if (!ds.ok || !visible<rigid>(s.p,ds.wi,ds.end,coverage,time)) return rgb(0);
  diffuse=ds.diff;
  return ds.rad;
}
