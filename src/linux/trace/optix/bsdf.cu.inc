// Opaque, isotropic subset of ../bsdf.c. Use the reference directional
// albedo integral for multiple scattering, layer attenuation and lobe choice.
struct Bsdf {
  float3 kd,f0,remaining,boost,transmission;
  float dielectric,tail,tail_diel,alpha;
  float coat,coat_ior,coat_boost,gloss;
  float ps,pc;
};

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
// The first 28 x 28 slice from pt_energy has unit aspect ratio.
static __device__ float2 directional_energy(const float2 *lut,float nv,float rough) {
  float x=sqrtf(saturate(nv))*27.f,y=saturate(rough)*27.f;
  int i=(int)fminf(x,26.f),j=(int)fminf(y,26.f);
  const float2 *p=lut+28*j+i;
  return energy_mix(energy_mix(p[0],p[1],x-i),energy_mix(p[28],p[29],x-i),y-j);
}
static __device__ Bsdf closure(float3 albedo,float metallic,float roughness,float base_ior,
                               float coat,float coat_roughness,float coat_ior,
                               float specular,float nv,const float2 *energy) {
  Bsdf b={};
  albedo=clipped(albedo);
  b.kd=albedo*(1.f-metallic);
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
  b.tail=b.tail_diel+(1.f-b.tail_diel)*metallic;
  if (!coat && !peak(b.f0) && !b.tail) return b;

  nv=fmaxf(nv,.00001f);
  float rough=sqrtf(alpha);
  float2 e=directional_energy(energy,nv,rough);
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
      float p=ggx_density(nv,nh,ht2,b.alpha);
      gloss=f*b.boost*b.transmission*(p*smith(nl,b.alpha));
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

static __device__ float3 scatter(const Bsdf &b,float3 normal,float3 wo,float u,float v,float choice) {
  float3 x=unit(fabsf(normal.y)<.99f ? make_float3(normal.z,0.f,-normal.x)
                                    : make_float3(0.f,normal.z,-normal.y));
  float sine,cosine;
  sincosf(2.f*PI*u,&sine,&cosine);
  float px=cosine*sqrtf(v),py=sine*sqrtf(v);
  if (choice>=b.ps+b.pc)
    return x*px+cross(normal,x)*py+normal*sqrtf(1.f-v);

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
