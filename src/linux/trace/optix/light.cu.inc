// Power-heuristic MIS between analytic light picks and BSDF continuations.
// The host has already built the linear sky pixels and solid-angle CDF.
static __device__ float mis(float a,float b) {
  float r=b/fmaxf(a,1.e-30f);
  return 1.f/(1.f+r*r);
}
static __device__ float panel_pdf(const RtDraw &o,float3 d,float distance) {
  return (1-frame.sky_pick)*o.pmf*distance*distance/fmaxf(1.e-15f,fabsf(dot(d,xyz(o.z)))*o.area);
}
static __device__ float3 cell(unsigned i,float &pdf) {
  unsigned y=i/frame.sky_width;
  float area=4*PI*sinf(PI*(y+.5f)/frame.sky_height)*sinf(.5f*PI/frame.sky_height)/frame.sky_width;
  pdf=frame.sky_pick*(frame.cdf[i+1]-frame.cdf[i])/area;
  return xyz(frame.sky[i])*frame.camera.env.y;
}
static __device__ float3 escaped(float3 dir,float pdf,unsigned pixel,bool first,bool terminal) {
  const BsCamera &c=frame.camera;
  bool plate=first && frame.backdrop;
  float3 sky=plate ? xyz(frame.backdrop[pixel]) : terminal ? rgb(0)
             : xyz(c.sky)+xyz(c.dome)*powf(saturate(dir.y),c.dome.w);
  for (unsigned j=0;j<frame.lights;j++) {
    const RtDraw &o=frame.draws[frame.draws[j].light];
    float k=o.cone.x;
    if (o.kind!=BS_DRAW_DIRECTIONAL || k>=1 || -dot(dir,xyz(o.z))<k) continue;
    float p=(1-frame.sky_pick)*o.pmf/(2*PI*(1-k));
    sky=sky+xyz(o.emit)*((pdf>0 ? mis(pdf,p) : 1.f)/(PI*(1-k)*(1+k)));
  }
  if (plate || !frame.sky) return sky;
  float u=.5f+(c.env.z-atan2f(dir.x,dir.z))/(2*PI);
  float v=acosf(fminf(1.f,fmaxf(-1.f,dir.y)))/PI;
  unsigned x=min(frame.sky_width-1,(unsigned)((u-floorf(u))*frame.sky_width));
  unsigned y=min(frame.sky_height-1,(unsigned)(v*frame.sky_height));
  float p;
  float3 flux=cell(y*frame.sky_width+x,p);
  return sky+flux*(pdf>0 ? mis(pdf,p) : 1.f);
}
static __device__ float3 dome(float a,float b,float3 &dir,float &pdf) {
  unsigned i=0,end=frame.sky_width*frame.sky_height;
  while (i+1<end) {
    unsigned mid=i+(end-i)/2;
    if (frame.cdf[mid]<=a) i=mid; else end=mid;
  }
  double span=frame.cdf[i+1]-frame.cdf[i];
  float u=span>0 ? saturate((a-frame.cdf[i])/span) : 0;
  unsigned x=i%frame.sky_width,y=i/frame.sky_width;
  float phi=2*PI*(.5f-(x+u)/frame.sky_width)+frame.camera.env.z;
  float mu=cosf(PI*y/frame.sky_height)*(1-b)+cosf(PI*(y+1)/frame.sky_height)*b;
  float r=sqrtf(saturate(1-mu*mu));
  dir=make_float3(r*sinf(phi),mu,r*cosf(phi));
  return cell(i,pdf);
}
static __device__ float3 direct(const Surface &s,const Bsdf &b,float3 wo,Net net,unsigned key,
                                 bool last,float3 &diffuse) {
  float a=net.draw(key+5),v=net.draw(key+6),pick=net.draw(key+7);
  float3 wi,emission;
  float pdf,end=FLT_MAX,specular=1;
  bool delta=false;
  if (pick<frame.sky_pick || frame.sky_pick==1) {
    emission=dome(a,v,wi,pdf);
  } else {
    if (!frame.lights) return rgb(0);
    unsigned left=0,right=frame.lights-1;
    float u=(pick-frame.sky_pick)/(1-frame.sky_pick);
    while (left<right) {
      unsigned mid=(left+right)/2;
      if (frame.draws[frame.draws[mid].light].cdf>u) right=mid; else left=mid+1;
    }
    const RtDraw &o=frame.draws[frame.draws[left].light];
    emission=xyz(o.emit);
    pdf=(1-frame.sky_pick)*o.pmf;
    if (o.kind==BS_DRAW_DIRECTIONAL) {
      float k=o.cone.x;
      wi=-xyz(o.z);
      delta=k>=1;
      if (!delta) {
        float3 x=unit(fabsf(wi.y)<.99f ? make_float3(wi.z,0,-wi.x) : make_float3(0,wi.z,-wi.y));
        float mu=1-a*(1-k);
        wi=wi*mu+(x*cosf(2*PI*v)+cross(wi,x)*sinf(2*PI*v))*sqrtf(saturate(1-mu*mu));
        pdf/=2*PI*(1-k);
        emission=emission/(PI*(1-k)*(1+k));
      }
    } else if (o.kind==BS_DRAW_POINT_LIGHT) {
      float3 d=xyz(o.origin)-s.p;
      float d2=dot(d,d);
      if (!(d2>0)) return rgb(0);
      end=sqrtf(d2);
      wi=d/end;
      float z=-dot(wi,xyz(o.z)),outer=o.cone.y,inner=o.cone.x;
      float t=outer<0 ? 1.f : inner==outer ? float(z>=outer) : saturate((z-outer)/(inner-outer));
      emission=emission*(t*t*(3-2*t)/(d2+o.cone.z));
      specular=o.specular;
      delta=true;
    } else {
      float3 d=xyz(o.origin)+xyz(o.x)*(a-.5f)+xyz(o.y)*(v-.5f)-s.p;
      end=sqrtf(dot(d,d));
      if (end<1.e-8f) return rgb(0);
      wi=d/end;
      if (o.one_sided && dot(wi,xyz(o.z))>=0) return rgb(0);
      pdf=panel_pdf(o,wi,end);
    }
  }
  if (!(pdf>0) || dot(wi,s.g)<=0 || dot(wi,s.n)<=0 || !visible(s.p,wi,end)) return rgb(0);
  float other;
  float3 response=evaluate(b,s.n,wo,wi,&other,&diffuse);
  if (specular!=1) response=diffuse+(response-diffuse)*specular;
  float3 flux=emission*((last || delta ? 1.f : mis(pdf,other))/pdf);
  diffuse=diffuse*flux;
  return response*flux;
}
