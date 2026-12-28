// One independent path sequence per pixel. The two lobe moments and
// footprint guides go back to the same spatial filter as the CPU tracer.
struct Moments {
  float3 sum;
  float square;
  __device__ void accumulate(float3 c,float sign=1.f) {
    sum=sum+c*sign;
    float3 limited=component_min(c,rgb(1.e16f));
    square+=sign*dot(limited,limited)/3;
  }
  __device__ BsCamVec4 resolve(unsigned count) const {
    float3 mean=sum/(float)count;
    float variance=fmaxf(0.f,square/count-dot(mean,mean)/3)/fmaxf(1.f,count-1.f);
    float exposure=frame.camera.quality.w;
    return vec(mean*exposure,variance*exposure*exposure);
  }
};
struct Contribution { float3 value,diff; };

extern "C" __global__ void __raygen__paths() {
  uint3 index=optixGetLaunchIndex();
  unsigned i=index.y*frame.width+index.x;
  const BsCamera &c=frame.camera;
  Net net={hash32(i+(unsigned)c.temporal.x*0x9e3779b9u),0};
  unsigned count=(unsigned)c.quality.x,seconds=0;
  Moments diffuse={},glossy={};
  RtGuide guide={};
  Contribution high[2]={};
  float third=0,mean=0,m2=0;
  bool mixed=false;
  for (;net.sample<count;net.sample++) {
    float3 forward;
    Ray ray=primary(index.x,index.y,net,forward);
    Sample s=path(ray,forward,i,net);
    float n=net.sample+1;
    if (!net.sample) {
      guide=s.guide;
      seconds=guide.second>0;
    } else if (frame.guide) {
      mixed|=s.guide.id!=guide.id;
      guide.normal=vec(xyz(guide.normal)+(xyz(s.guide.normal)-xyz(guide.normal))/n);
      guide.tint=vec(xyz(guide.tint)+(xyz(s.guide.tint)-xyz(guide.tint))/n);
      guide.z+=(s.guide.z-guide.z)/n;
      guide.rough+=(s.guide.rough-guide.rough)/n;
      if (s.guide.second>0) guide.second+=(s.guide.second-guide.second)/(float)++seconds;
    }
    if (!frame.glossy) s.diffuse=s.total;
    diffuse.accumulate(s.diffuse);
    if (frame.glossy) glossy.accumulate(s.total-s.diffuse);
    if (c.limits.x && peak(s.total)>third) {
      Contribution next={s.total,s.diffuse};
      for (unsigned j=0;j<2;j++) if (peak(next.value)>peak(high[j].value)) {
        Contribution tmp=high[j]; high[j]=next; next=tmp;
      }
      third=peak(next.value);
    }
    if (c.tuning.z>0 && guide.rough>=0) {
      float lum=dot(s.total,make_float3(.2126f,.7152f,.0722f)),delta=lum-mean;
      mean+=delta/n;
      m2+=delta*(lum-mean);
      float tolerance=c.tuning.z*fmaxf(.004f,mean);
      if (n>=c.limits.w && net.sample%4==3 && m2<=net.sample*n*tolerance*tolerance) {
        count=net.sample+1;
        break;
      }
    }
  }
  if (c.limits.x && count>=4) {
    float knee=fmaxf(c.limits.x,4*third);
    for (unsigned j=0;j<2;j++) if (peak(high[j].value)>knee) {
      float t=knee/peak(high[j].value),scale=t*(2-t);
      float3 d=high[j].diff,g=high[j].value-d;
      diffuse.accumulate(d,-1); diffuse.accumulate(d*scale);
      if (frame.glossy) { glossy.accumulate(g,-1); glossy.accumulate(g*scale); }
    }
  }
  frame.output[i]=diffuse.resolve(count);
  if (frame.glossy) frame.glossy[i]=glossy.resolve(count);
  if (frame.guide) {
    if (mixed) { guide.id=miss-1; guide.tint=vec(rgb(1)); }
    frame.guide[i]=guide;
  }
}
