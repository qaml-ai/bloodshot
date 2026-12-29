// Single dielectric transport from ../integrate_medium.h. Nested priority,
// volume scatter/emission, transparent shadow estimators and a second path
// branch for thin glass are handled by the shared transport instead.
static __device__ float glass_fresnel(float ci,float eta,float &ct) {
  ct=sqrtf(saturate(1.f-eta*eta*(1.f-ci*ci)));
  if (ct<=0.f) return 1.f;
  float s=(eta*ci-ct)/(eta*ci+ct),p=(eta*ct-ci)/(eta*ct+ci);
  return .5f*(s*s+p*p);
}
static __device__ float3 beer(BsCamVec4 medium,float distance) {
  return make_float3(expf(-medium.x*distance),expf(-medium.y*distance),expf(-medium.z*distance));
}
static __device__ float3 opposite(const Surface &s) {
  return make_float3(offset(s.point.x,-s.g.x),offset(s.point.y,-s.g.y),offset(s.point.z,-s.g.z));
}

// Resolve the reflected branch exactly only for a known terminal. This
// preserves highlights from small panels without tracing two full paths.
static __device__ bool glint(Ray ray,Net net,float3 &light,BsCamVec4 *groups,float3 scale) {
  Hit h=intersect<false>(ray,4,hash32(net.seed+net.sample*0x85ebca6bu),net.time());
  if (h.id==miss) {
    if (!frame.camera.shutter.z) return false;
    light=escaped(ray.d,0.f,0,false,false,groups,scale);
    return true;
  }
  const RtDraw &o=frame.draws[h.id];
  if (o.kind==BS_DRAW_DIRECTIONAL || o.maps.emission || (!o.kind && peak(xyz(o.emit))<=0.f))
    return false;
  light=o.one_sided && dot(xyz(o.z),ray.d)>=0.f ? rgb(0.f)
        : panel_emission(o,ray.o+ray.d*h.t,-ray.d)*(o.kind ? o.specular : 1.f);
  record_group(groups,o.group,scale*light);
  return true;
}

// A thin slab sums repeated internal reflections. The sample continues
// parallel to the incident ray on transmission and does not enter a medium.
static __device__ bool thin_slab(const RtDraw &o,const Surface &s,Ray &ray,Net net,float chance,
                                 bool split,float3 &weight,float3 &sum,bool &transmit,BsCamVec4 *groups) {
  const RtMaterial &m=o.material;
  float ci=saturate(fabsf(dot(ray.d,s.n))),ct;
  float r=glass_fresnel(ci,1.f/m.medium.w,ct)*saturate(o.specular);
  float3 t=beer(m.medium,m.thickness/fmaxf(ct,.1f));
  float3 factor=rgb((1.f-r)*(1.f-r))/component_floor(rgb(1.f)-t*t*(r*r),1.e-6f);
  float3 reflected=rgb(r)+factor*t*t*r,through=factor*t;
  float3 d=ray.d-s.n*(2.f*dot(ray.d,s.n)),light;
  if (split && peak(reflected)>1.e-7f && glint({s.p,d},net,light,groups,weight*reflected)) {
    sum=sum+weight*reflected*light;
    reflected=rgb(0.f);
  }
  float rr=peak(reflected),tt=peak(through),rt=rr+tt;
  if (rt<=1.e-12f) return false;
  transmit=rr==0.f || (tt>0.f && chance*rt>=rr);
  weight=weight*(transmit ? through/tt : reflected/rr)*rt;
  ray=transmit ? Ray{opposite(s),ray.d} : Ray{s.p,d};
  return true;
}

// Sample the visible microfacets before Fresnel roulette. The VNDF cancels
// the incident-side masking term in the ratio of response to probability.
static __device__ bool rough_glass(const Surface &s,Ray &ray,float eta,float alpha,Net net,
                                   unsigned depth,float chance,float3 &weight,bool &transmit) {
  float3 wo=-ray.d;
  if (dot(wo,s.n)<=1.e-6f) return false;
  float sine,cosine;
  sincosf(2.f*PI*net.draw(depth*12+8),&sine,&cosine);
  float radius=sqrtf(net.draw(depth*12+9));
  float3 x=dot(s.tangent,s.tangent)>.5f ? s.tangent : basis_x(s.n);
  float3 h=microfacet(s.n,x,wo,make_float2(alpha,alpha),cosine*radius,sine*radius);
  float ci=saturate(dot(wo,h)),ct;
  if (ci<=1.e-6f) return false;
  float f=glass_fresnel(ci,eta,ct);
  float p=depth<4 ? fmaxf(f,.15f) : f;
  if (f<=1.e-6f) p=0.f;
  else if (f>=1.f-1.e-6f || ct<=0.f) p=1.f;
  transmit=chance>=p;
  float3 d=transmit ? unit(ray.d*eta+h*(eta*ci-ct)) : unit(ray.d+h*(2.f*ci));
  float nl=dot(d,s.n),ng=dot(d,s.g);
  if (transmit ? (nl>=0.f || ng>=0.f || dot(d,h)>=0.f) : (nl<=0.f || ng<=0.f)) return false;
  float correction=transmit ? (1.f-f)/fmaxf(1.f-p,1.e-6f) : f/p;
  weight=weight*(smith(fabsf(nl),alpha)*correction);
  ray={transmit ? opposite(s) : s.p,d};
  return peak(weight)>0.f;
}

struct Glass {
  unsigned inside=miss,mask=1,crossings=0;
  float wavelength=0.f;

  __device__ void attenuate(float3 &weight,float distance) const {
    if (inside!=miss) weight=weight*beer(frame.draws[inside].material.medium,distance);
  }
  __device__ bool select(const RtMaterial &m,float &residual) const {
    if (m.medium.w<=1.f) return false;
    if (inside!=miss || residual<m.transmission) return true;
    // Roulette shares this sample dimension with the opacity decision.
    if (m.transmission>0.f) residual=(residual-m.transmission)/(1.f-m.transmission);
    return false;
  }
  __device__ bool step(const RtDraw &o,const Surface &s,unsigned id,Net net,unsigned depth,
                       unsigned &limit,Ray &ray,float3 &weight,float3 &sum,float &spread,BsCamVec4 *groups) {
    const RtMaterial &m=o.material;
    float chance=net.draw(depth*12+7);
    bool split=inside==miss && depth+1<limit && depth<4;
    bool transmit=false;
    if (m.thickness>0.f) {
      if (!thin_slab(o,s,ray,net,chance,split,weight,sum,transmit,groups)) return false;
      if (!transmit) mask=4;
      else if (crossings<16) { ++crossings; ++limit; }
      return true;
    }

    // Draw one hero wavelength on the first dispersive transmission. The
    // same wavelength follows all internal reflections and the exit ray.
    float ior=m.medium.w;
    bool spectral=m.cauchy>0.f && wavelength==0.f;
    unsigned band=(net.sample+hash32(net.seed+31)%3)%3;
    if (m.cauchy>0.f) {
      if (spectral) {
        float u=((hash32(net.seed+47*(net.sample/3))>>9)+.5f)*0x1p-23f;
        wavelength=band==0 ? .600f+.070f*u : band==1 ? .510f+.090f*u : .425f+.085f*u;
      }
      ior+=m.cauchy*(1.f/(wavelength*wavelength)-1.f/(.5876f*.5876f));
    }
    float eta=s.front ? 1.f/ior : ior;
    if (m.rough>0.f) {
      float alpha=fmaxf(1.e-4f,m.rough*m.rough);
      if (!rough_glass(s,ray,eta,alpha,net,depth,chance,weight,transmit)) return false;
      spread=fmaxf(transmit ? spread*eta : spread,alpha);
    } else {
      float ci=saturate(-dot(ray.d,s.n)),ct;
      float f=glass_fresnel(ci,eta,ct),p=f;
      float3 d=ray.d-s.n*(2.f*dot(ray.d,s.n)),light;
      if (ct>0.f && split && glint({s.p,d},net,light,groups,weight*f)) {
        sum=sum+weight*light*f;
        p=0.f;
      }
      if (ct>0.f && chance>=p) {
        transmit=true;
        weight=weight*((1.f-f)/(1.f-p));
        d=unit(ray.d*eta+s.n*(eta*ci-ct));
        spread*=eta;
      }
      ray={transmit ? opposite(s) : s.p,d};
    }
    if (transmit) {
      if (spectral) weight=weight*make_float3(band==0 ? 3.f : 0.f,band==1 ? 3.f : 0.f,band==2 ? 3.f : 0.f);
      inside=s.front ? id : miss;
    } else {
      mask=4;
      if (spectral) wavelength=0.f;
    }
    return peak(weight)>0.f;
  }
};
