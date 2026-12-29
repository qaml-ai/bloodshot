// The Linux camera, dimensions and Owen permutation from ../sampling.h.
// Film jitter, aperture, time and each bounce have fixed sample addresses.
static __device__ unsigned hash32(unsigned k) {
  k^=k>>16; k*=0x7feb352du;
  k^=k>>15; k*=0x846ca68bu;
  return k^(k>>16);
}
struct Net {
  unsigned seed,sample;
  __device__ float draw(unsigned axis) const {
    unsigned key=seed+axis;
    if (frame.white || axis>=96)
      return ((hash32(key+sample*0x9e3779b9u)>>9)+.5f)*0x1p-23f;
    unsigned scramble=hash32(key),x=frame.sobol[128*sample+axis];
    x^=x*0x3d20adeau;
    x+=scramble;
    x*=(scramble>>16)|1u;
    x^=x*0x05526c56u; x^=x*0x53a22864u;
    return ((__brev(x)>>9)+.5f)*0x1p-23f;
  }
  __device__ float time() const {
    // Meshes can move even when the camera has no closing pose.
    return draw(frame.camera.sky.w || frame.camera.shutter.x ? 4 : 2);
  }
};
static __device__ float3 right_axis(float3 f,float roll) {
  float3 r=make_float3(-f.z,0,f.x);
  r=dot(r,r)>1.e-12f ? unit(r) : make_float3(1,0,0);
  float angle=roll*(PI/180.f);
  return roll ? r*cosf(angle)-cross(r,f)*sinf(angle) : r;
}
struct Ray { float3 o,d; };
static __device__ Ray primary(unsigned x,unsigned y,Net net,float3 &forward) {
  const BsCamera &c=frame.camera;
  float t=c.closeEye.w ? net.draw(c.sky.w || c.shutter.x ? 4 : 2) : 0;
  float3 eye=xyz(c.eye)+(xyz(c.closeEye)-xyz(c.eye))*t;
  float3 target=xyz(c.target)+(xyz(c.closeTarget)-xyz(c.target))*t;
  forward=unit(target-eye);
  float spin=c.bank.y-c.bank.x;
  float3 r=right_axis(forward,c.bank.x+t*(spin-360*roundf(spin/360)));
  float3 start=unit(xyz(c.target)-xyz(c.eye));
  if (t>0 && fmaxf(fabsf(start.y),fabsf(forward.y))>.997f) {
    float3 end=unit(xyz(c.closeTarget)-xyz(c.closeEye));
    float3 q=right_axis(start,c.bank.x)*(1-t)+right_axis(end,c.bank.y)*t;
    if (dot(q,q)>1.e-9f) r=unit(q-forward*dot(q,forward));
  }
  float3 up=cross(r,forward);
  float slope=c.eye.w+(c.closeEye.w-c.eye.w)*t;
  float3 d=forward+(r*(2*(x+net.draw(0))-frame.width)+up*(frame.height-2*(y+net.draw(1))))*(slope/frame.height);
  float radius=c.sky.w+(c.shutter.x-c.sky.w)*t;
  if (!radius) return {eye,unit(d)};
  float a=net.draw(2),b=net.draw(3),blades=c.bank.z;
  float angle=2*PI*(blades<3 ? a : floorf(a*blades)/blades+c.bank.w/360);
  float3 pupil=r*cosf(angle)+up*sinf(angle);
  if (blades>=3) {
    angle+=2*PI/blades;
    pupil=pupil+(r*cosf(angle)+up*sinf(angle)-pupil)*(a*blades-floorf(a*blades));
  }
  float3 offset=pupil*(radius*sqrtf(b));
  return {eye+offset,unit(d*(c.target.w+(c.closeTarget.w-c.target.w)*t)-offset)};
}
