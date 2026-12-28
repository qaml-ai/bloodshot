// Opaque lobes from ../bsdf.c. The LUT, visible-normal sampler and MIS
// density use the same axes, including the sign of OpenPBR anisotropy.
struct Bsdf {
  float3 kd,f0,remaining,boost,transmission;
  float dielectric,tail,tail_diel,alpha;
  float coat,coat_ior,coat_boost,gloss;
  float ps,pc;
  float3 tangent;
  float2 slopes;
};

static __device__ float3 basis_x(float3 n) {
  return unit(fabsf(n.y)<.99f ? make_float3(n.z,0.f,-n.x) : make_float3(0.f,n.z,-n.y));
}
// Derive the brushed axis from position and UV differentials. This is
// well-defined even for a mesh without UVs or a degenerate UV triangle.
static __device__ float3 material_tangent(const RtDraw &o,const float *a,const float *b,const float *c,
                                          float3 ab,float3 ac,float3 n) {
  float3 edge=xyz(o.x)*ab.x+xyz(o.y)*ab.y+xyz(o.z)*ab.z;
  float3 other=xyz(o.x)*ac.x+xyz(o.y)*ac.y+xyz(o.z)*ac.z;
  float u=b[7]-a[7],v=c[7]-a[7];
  float det=(b[6]-a[6])*v-u*(c[6]-a[6]);
  float3 x=(edge*v-other*u)*copysignf(1.f,det);
  x=x-n*dot(x,n);
  return dot(x,x)>1.e-16f ? unit(x) : basis_x(n);
}
static __device__ float3 clipped(float3 x) {
  return make_float3(saturate(x.x),saturate(x.y),saturate(x.z));
}
static __device__ float3 component_min(float3 x,float3 y) {
  return make_float3(fminf(x.x,y.x),fminf(x.y,y.y),fminf(x.z,y.z));
}
static __device__ float3 component_floor(float3 x,float y) {
  return make_float3(fmaxf(x.x,y),fmaxf(x.y,y),fmaxf(x.z,y));
}
static __device__ float normal_reflectance(float n) {
  float r=(1.f-n)/(1.f+n);
  return r*r;
}
static __device__ float coat_fresnel(float mu,float n) {
  float ci=fmaxf(1.e-5f,saturate(mu));
  float ct=sqrtf(saturate(1.f-(1.f-ci*ci)/(n*n)));
  if (ct<=0.f) return 1.f;
  float rs=(ci-n*ct)/(ci+n*ct),rp=(ct-n*ci)/(ct+n*ci);
  return .5f*(rs*rs+rp*rp);
}
static __device__ float2 energy_mix(float2 a,float2 b,float t) {
  return make_float2(a.x+(b.x-a.x)*t,a.y+(b.y-a.y)*t);
}
static __device__ float2 directional_energy(const float2 *lut,float nv,float rough,unsigned slice=0) {
  float x=sqrtf(saturate(nv))*(RtRows-1),y=saturate(rough)*(RtRows-1);
  int i=(int)fminf(x,RtRows-2.f),j=(int)fminf(y,RtRows-2.f);
  const float2 *p=lut+(slice*RtRows+j)*RtRows+i;
  return energy_mix(energy_mix(p[0],p[1],x-i),energy_mix(p[RtRows],p[RtRows+1],x-i),y-j);
}
static __device__ float2 stretched_energy(const float2 *lut,float nv,float rough,float aspect,
                                          float vx,float vy) {
  float s=saturate((1.f-aspect)/(1.f-sqrtf(.08f)))*(RtStretch-1);
  float t=saturate(vx*vx/fmaxf(1.e-7f,vx*vx+vy*vy))*(RtHeadings-1);
  unsigned i=(unsigned)fminf(s,RtStretch-2.f),j=(unsigned)fminf(t,RtHeadings-2.f);
  unsigned k=i*RtHeadings+j;
  float2 a=energy_mix(directional_energy(lut,nv,rough,k),
                      directional_energy(lut,nv,rough,k+1),t-j);
  float2 b=energy_mix(directional_energy(lut,nv,rough,k+RtHeadings),
                      directional_energy(lut,nv,rough,k+RtHeadings+1),t-j);
  return energy_mix(a,b,s-i);
}
static __device__ Bsdf closure(float3 albedo,float metallic,float roughness,float base_ior,
                               float coat,float coat_roughness,float coat_ior,
                               float specular,float nv,const float2 *energy,float anisotropy,
                               float3 tangent,float3 normal,float3 wo,float ao,float water) {
  Bsdf b={};
  albedo=clipped(albedo);
  b.kd=albedo*((1.f-metallic)*ao);
  b.remaining=b.transmission=rgb(1.f);
  b.coat=coat;
  b.coat_ior=coat_ior;
  float alpha=roughness*roughness;
  b.dielectric=normal_reflectance(base_ior);
  if (coat>0.f) {
    float gloss=coat_roughness*coat_roughness;
    b.gloss=fmaxf(.0004f,gloss);
    alpha=sqrtf(fminf(1.f,alpha*alpha+2.f*coat*gloss*gloss));
    b.dielectric+=coat*(normal_reflectance(base_ior/coat_ior)-b.dielectric);
  }
  b.alpha=fmaxf(.0004f,alpha);
  b.tail_diel=saturate(specular*saturate(25.f*b.dielectric));
  b.dielectric=saturate(specular*b.dielectric);
  b.f0=rgb(b.dielectric)+(albedo-rgb(b.dielectric))*metallic;
  b.f0=b.f0*(1.f-.94f*water);
  b.dielectric*=1.f-.94f*water;
  b.tail=b.tail_diel+(1.f-b.tail_diel)*metallic;
  if (!coat && !peak(b.f0) && !b.tail) return b;

  nv=fmaxf(nv,.00001f);
  float rough=sqrtf(alpha);
  float2 e;
  if (anisotropy!=0.f) {
    float aspect=sqrtf(1.f-.92f*fabsf(anisotropy));
    float3 x=dot(tangent,tangent)>.5f ? tangent : basis_x(normal);
    b.tangent=x;
    float along=fmaxf(.0004f,alpha/aspect),across=fmaxf(.0004f,alpha*aspect);
    b.slopes=anisotropy<0.f ? make_float2(across,along) : make_float2(along,across);
    float vx=dot(wo,x),vy=dot(wo,cross(normal,x));
    e=stretched_energy(energy,nv,rough,aspect,anisotropy<0.f ? vy : vx,anisotropy<0.f ? vx : vy);
  } else e=directional_energy(energy,nv,rough);
  float loss=(1.f-e.x)/fmaxf(.0001f,e.x);
  b.boost=rgb(1.f)+b.f0*loss;
  float3 spec=b.boost*(b.f0*e.x+(rgb(1.f)-b.f0)*(b.tail*e.y));
  float diel=(1.f+b.dielectric*loss)*(b.dielectric*e.x+(1.f-b.dielectric)*b.tail_diel*e.y);
  b.remaining=rgb(saturate(1.f-diel));
  if (metallic>0.f && metallic<1.f)
    b.remaining=component_min(b.remaining,clipped((rgb(1.f)-spec)/(1.f-metallic)));

  float wc=0.f;
  if (coat>0.f) {
    float2 ec=directional_energy(energy,nv,coat_roughness);
    float fc=normal_reflectance(coat_ior);
    b.coat_boost=1.f+fc*((1.f-ec.x)/fmaxf(.0001f,ec.x));
    float refl=saturate(b.coat_boost*(fc*ec.x+(1.f-fc)*ec.y));
    wc=coat*refl;
    // Internal returns under an untinted dielectric coating.
    float3 base=clipped(spec+b.remaining*b.kd);
    float3 fraction=clipped(spec/component_floor(base,1.e-6f))*(1.f-alpha);
    float n=coat_ior;
    float hemi=fmaxf(0.f,logf((10893.f*n-1438.2f)/(-774.4f*n*n+10212.f*n+1.f)));
    float kr=1.f-(1.f-hemi)/(n*n),ks=coat_fresnel(nv,n);
    float3 k=rgb(kr)+fraction*(ks-kr);
    float3 path=(rgb(1.f)-k)/component_floor(rgb(1.f)-k*base,1.e-6f);
    b.transmission=rgb(1.f-coat)+path*(coat*(1.f-refl));
  }
  float ws=peak(b.transmission*spec),wd=peak(b.transmission*b.remaining*b.kd);
  float wt=wc+ws+wd;
  if (wt>1.e-6f) {
    if (coat>0.f) b.pc=fminf(.95f,fmaxf(wc/wt,coat*(.25f-.2f*coat_roughness)));
    if (ws>1.e-6f)
      b.ps=(1.f-b.pc)*(wd<=1.e-6f ? 1.f : fminf(.98f,fmaxf(ws/(ws+wd),.25f-.2f*rough)));
  }
  return b;
}

static __device__ float smith(float mu,float alpha) {
  return 2.f*mu/fmaxf(1.e-7f,mu+sqrtf(mu*mu+alpha*alpha*saturate(1.f-mu*mu)));
}
static __device__ float smith(float mu,float3 d,float3 x,float3 y,float2 slopes) {
  float a=dot(x,d)*slopes.x,b=dot(y,d)*slopes.y;
  return 2.f*mu/fmaxf(1.e-7f,mu+sqrtf(a*a+b*b+mu*mu));
}
// Visible-normal density after reflection, in solid angle. Measure the
// tangent projection directly to preserve narrow peaks at near-normal incidence.
static __device__ float ggx_density(float nv,float nh,float ht2,float alpha) {
  float a2=alpha*alpha,d=ht2+a2*nh*nh;
  return (a2/(PI*d*d))*smith(nv,alpha)/(4.f*nv);
}
static __device__ float3 evaluate(const Bsdf &b,float3 normal,float3 wo,float3 wi,
                                  float *pdf,float3 *diffuse=nullptr) {
  float nl=dot(normal,wi),nv=fmaxf(.00001f,dot(normal,wo));
  if (nl<=0.f) {
    *pdf=0.f;
    if (diffuse) *diffuse=rgb(0.f);
    return rgb(0.f);
  }
  *pdf=fmaxf(0.f,1.f-b.ps-b.pc)*(nl/PI);
  float3 gloss=rgb(0.f),remaining=b.remaining;
  if (b.ps>0.f || b.pc>0.f) {
    float3 h=unit(wo+wi),t=cross(h,normal);
    float nh=dot(normal,h),ht2=dot(t,t),vh=saturate(dot(wo,h));
    if (b.ps>0.f) {
      float x=1.f-vh,p5=x*x*x*x*x;
      float3 f=b.f0+(rgb(1.f)-b.f0)*(b.tail*p5);
      float fd=b.dielectric+(1.f-b.dielectric)*b.tail_diel*p5;
      remaining=component_min(remaining,rgb(1.f-fd));
      float p,shadow;
      if (b.slopes.x>0.f) {
        float3 tx=b.tangent,ty=cross(normal,tx);
        float hx=dot(h,tx)/b.slopes.x,hy=dot(h,ty)/b.slopes.y;
        float d=hx*hx+hy*hy+nh*nh;
        p=smith(nv,wo,tx,ty,b.slopes)/(4.f*nv*PI*b.slopes.x*b.slopes.y*d*d);
        shadow=smith(nl,wi,tx,ty,b.slopes);
      } else {
        p=ggx_density(nv,nh,ht2,b.alpha);
        shadow=smith(nl,b.alpha);
      }
      gloss=f*b.boost*b.transmission*(p*shadow);
      *pdf+=b.ps*p;
    }
    if (b.coat>0.f) {
      float p=ggx_density(nv,nh,ht2,b.gloss);
      gloss=gloss+rgb(p*b.coat*coat_fresnel(vh,b.coat_ior)*smith(nl,b.gloss)*b.coat_boost);
      *pdf+=b.pc*p;
    }
  }
  float3 matte=b.kd*remaining*b.transmission*(nl/PI);
  if (diffuse) *diffuse=matte;
  return matte+gloss;
}

// Heitz visible-normal sampling in the local tangent frame. Both rough
// glass and stretched base reflections sample this same distribution.
static __device__ float3 microfacet(float3 normal,float3 x,float3 wo,float2 slopes,float px,float py) {
  float3 y=cross(normal,x);
  float3 view=unit(make_float3(dot(wo,x)*slopes.x,dot(wo,y)*slopes.y,dot(wo,normal)));
  float3 t=view.z<.99999f ? unit(make_float3(-view.y,view.x,0.f)) : make_float3(1.f,0.f,0.f);
  float edge=sqrtf(saturate(1.f-px*px));
  py=edge+(py-edge)*(.5f*(1.f+view.z));
  float3 h=t*px+cross(view,t)*py+view*sqrtf(saturate(1.f-px*px-py*py));
  return unit(x*(h.x*slopes.x)+y*(h.y*slopes.y)+normal*fmaxf(0.f,h.z));
}
static __device__ float3 scatter(const Bsdf &b,float3 normal,float3 wo,float u,float v,float choice) {
  float3 x=b.slopes.x>0.f ? b.tangent : basis_x(normal);
  float sine,cosine;
  sincosf(2.f*PI*u,&sine,&cosine);
  float px=cosine*sqrtf(v),py=sine*sqrtf(v);
  if (choice>=b.ps+b.pc)
    return x*px+cross(normal,x)*py+normal*sqrtf(1.f-v);
  if (b.slopes.x>0.f && choice>=b.pc) {
    float3 h=microfacet(normal,x,wo,b.slopes,px,py);
    float3 wi=h*(2.f*dot(wo,h))-wo;
    return dot(normal,wi)>0.f ? wi : rgb(0.f);
  }

  // Isotropic Heitz VNDF warp in world space. A sample reflected below
  // the surface contributes zero and must retain its probability mass.
  float a=choice<b.pc ? b.gloss : b.alpha;
  float nv=dot(normal,wo);
  float3 view=unit((wo-normal*nv)*a+normal*fmaxf(.00001f,nv));
  float z=dot(normal,view);
  float3 t=z<.99999f ? unit(cross(normal,view)) : x;
  float edge=sqrtf(saturate(1.f-px*px));
  py=edge+(py-edge)*(.5f*(1.f+z));
  float3 h=t*px+cross(view,t)*py+view*sqrtf(saturate(1.f-px*px-py*py));
  float nh=dot(normal,h);
  h=unit((h-normal*nh)*a+normal*fmaxf(0.f,nh));
  float3 wi=h*(2.f*dot(wo,h))-wo;
  return dot(normal,wi)>0.f ? wi : rgb(0.f);
}
