// Optical droplet fields, shared by the CPU and OptiX ray queue. Included
// by fire/rays.c so a hot grid and cold fields can share one Beer integral.
#pragma once
#include "mat_ext.h"

typedef struct {
  const Material *m;
  Box box;
  V axis,bend,shift;
  float growth;
  bool shell;
} CryoField;
typedef struct CryoSet {
  Box box;
  unsigned count;
  CryoField fields[32];
} CryoSet;

const char *pt_cryo_add(World *w,const Material *m) {
  // An inactive record must leave even the thermal quadrature unchanged.
  if (!m->medium.x && !m->medium.y) return NULL;
  if (!w->cryo) {
    w->cryo=calloc(1,sizeof *w->cryo);
    if (!w->cryo) return "cannot allocate Scene3D cryo fields";
    w->cryo->box=empty_box();
  }
  CryoSet *set=w->cryo;
  if (set->count>=32) return "Scene3D supports up to 32 active cryo fields";
  V a=m->origin.xyz,b=m->cone.xyz,axis=b-a,bend=4*m->lamp.xyz;
  Box box={vmin(a,b),vmax(a,b)};
  float growth=0;
  bool shell=m->scatter.w==2;
  if (shell) {
    // Cylinder ends stay planar as the frost lifts off the hull.
    V n=unit(axis);
    V pad=(m->cone.w+m->lamp.w*(2+5*m->scatter.y))*sqrt3(vmax(rgb(0),1-n*n));
    box.min-=pad;
    box.max+=pad;
  } else {
    V mid=.5f*axis+m->lamp.xyz;
    growth=m->medium.z*(norm(mid)+norm(axis-mid));
    // Bound both sides of the expanding quadratic independently.
    for (int side=-1;side<=1;side+=2) {
      float scale=1.5f*side;
      for (int k=0;k<3;k++) {
        float d=axis[k]+scale*growth;
        float t=bend[k] ? sat(.5f*(1+d/bend[k])) : 0;
        float edge=a[k]+scale*m->lamp.w;
        float v=edge+t*(d+(1-t)*bend[k]);
        if (side<0) box.min[k]=lo(v,lo(edge,edge+d));
        else box.max[k]=hi(v,hi(edge,edge+d));
      }
    }
  }
  V seed=m->scatter.z*v3(.618034f,.414214f,.732051f);
  V shift=97*(seed-__builtin_elementwise_floor(seed))-m->media.w*m->scatter.x*m->media.xyz;
  if (!isfinite(growth) || !finite3(bend) || !finite3(shift) || !finite3(vabs(box.min)+vabs(box.max)))
    return "Scene3D cryo bounds or advection overflow";
  set->fields[set->count++]=(CryoField){m,box,axis,bend,shift,growth,shell};
  set->box=include(include(set->box,box.min),box.max);
  return NULL;
}

static Chord cryo_clip(Box b,Ray r,float end,float pitch,float width) {
  // Bound the maximum footprint at the farthest corner of a jet.
  float pad=0;
  if (width || pitch) {
    float farthest=norm(vmax(vabs(b.min-r.o),vabs(b.max-r.o)));
    pad=1.5f*(width+pitch*farthest)/hi(.05f,1-1.5f*pitch);
  }
  V d=vabs(r.d)<1.e-24f ? rgb(1.e-24f) : r.d;
  V a=(b.min-r.o-pad)/d,c=(b.max-r.o+pad)/d;
  return (Chord){hi(0,peak(vmin(a,c))),lo(end,-peak(-vmax(a,c)))};
}

// Newton steps on squared distance to the sweep. Initialize from the
// nearer half so an arm bent back past its outlet is still continuous.
static V4 cryo_coord(const CryoField *f,V p) {
  V v=p-f->m->origin.xyz,d=f->axis,b=f->bend;
  float t=dot(v,d)/dot(d,d);
  if (f->shell) return v4(v-t*d,t);
  if (peak(vabs(b))>0) {
    V m=.5f*d+.25f*b,n=d-m;
    float u=.5f*sat(dot(v,m)/hi(dot(m,m),1.e-12f));
    float w=.5f+.5f*sat(dot(v-m,n)/hi(dot(n,n),1.e-12f));
    V a0=v-u*(d+(1-u)*b),a1=v-w*(d+(1-w)*b);
    t=dot(a0,a0)<dot(a1,a1) ? u : w;
    for (int k=0;k<3;k++) {
      V tangent=d+(1-2*t)*b,r=v-t*(d+(1-t)*b);
      float h=dot(tangent,tangent)+2*dot(r,b);
      if (h>1.e-12f) t=sat(t+bound(dot(r,tangent)/h,-.25f,.25f));
    }
  } else t=sat(t);
  return v4(v-t*(d+(1-t)*b),t);
}

static float cryo_step(const CryoSet *set,uint32_t mask,V p,float fp,float ds) {
  for (;mask;mask&=mask-1) {
    const CryoField *f=set->fields+__builtin_ctz(mask);
    const Material *m=f->m;
    float gap=peak(vmax(f->box.min-p,p-f->box.max))-1.5f*fp;
    if (gap>ds) continue;
    if (gap>1.e-5f) { ds=gap; continue; }
    V4 c=cryo_coord(f,p);
    float h=norm(c.xyz),radius=hi(fp,m->cone.w+.18f*c.w*f->growth);
    if (f->shell) {
      h=hi(0,fabsf(h-m->cone.w)-m->lamp.w*(1+5*m->scatter.y));
      radius=m->lamp.w;
    }
    ds=lo(ds,hi(gap,.4f*hi(radius,h)));
  }
  return ds;
}

static float cryo_density(const CryoField *f,V p,V4 c,float fp,bool detail) {
  const Material *m=f->m;
  float h=norm(c.xyz),u=c.w,turb=m->base.w,tear=m->scatter.y;
  float growth=f->growth*u,outer=m->lamp.w+growth,r=m->cone.w+.18f*growth;
  if (f->shell) {
    h-=r;
    if (u<0 || u>1 || h<0 || h>outer*(2+5*tear)) return 0;
  } else if (h>=1.5f*hi(outer,fp)) return 0;
  float n=0,fine=0;
  if (detail && (turb>0 || tear>0)) {
    V q=(f->shell ? p-m->origin.xyz : p)*m->scatter.x+f->shift;
    V b=pt_billow(q,.63f*m->media.w);
    float scale=fp*m->scatter.x;
    n=(2*pt_plasma_noise(b)-1)*(1-smooth(.25f,.65f,scale));
    fine=(2*pt_plasma_noise(b*3.14f+1.8f*n)-1)*(1-smooth(.09f,.21f,scale));
  }
  if (f->shell) {
    float x=h/outer,lip=1+.45f*turb*n;
    float shard=smooth(-.18f,.32f,n+.56f*fine);
    float attached=(1-smooth(.05f,lip,x))*(1-tear*shard);
    float lift=.85f+.54f*n+tear*(1.4f+3.5f*shard);
    float thread=(.36f*turb+.62f*tear)*smooth(.03f,.52f,n-.47f*fine);
    float strand=thread*expf(-sq((x-lift)*3.4f));
    return m->medium.x*(attached+strand)*hi(0,1+turb*(.57f*n+.36f*fine));
  }
  // Widen subpixel cores while conserving the transverse optical depth.
  float rc=hi(r,fp),rs=hi(outer,fp),in=smooth(0,.25f,u);
  float roll=in*turb*(.7f*n+.3f*fine);
  float core=m->medium.x*(r/rc)*(1-smooth(.1f,1,h/(rc*(1+.16f*roll))));
  float sheath=m->medium.y*(outer/rs)*(1-smooth(.12f,1,h/(rs*(1+.5f*roll))));
  sheath*=lerp(.16f,1,in)*hi(0,1+roll+tear*in*fine);
  return core*(1-smooth(.4f,1,u))+sheath*(1-smooth(.72f,1,u));
}

// Every light connection gets its own low-frequency chord integral.
float pt_cryo_tau(const World *w,V p,V d,float end) {
  const CryoSet *set=w->cryo;
  Ray r={p,d};
  if (set->count>1) {
    Chord root=cryo_clip(set->box,r,end,0,0);
    if (root.end<=root.start) return 0;
  }
  float tau=0;
  for (unsigned i=0;i<set->count;i++) {
    const CryoField *f=set->fields+i;
    Chord chord=cryo_clip(f->box,r,end,0,0);
    float t=chord.start,column=0,radius=f->shell ? f->m->lamp.w : f->m->cone.w;
    for (int k=0;k<16 && t<chord.end;k++) {
      float h=norm(cryo_coord(f,p+t*d).xyz);
      if (f->shell) h=fabsf(h-f->m->cone.w-.5f*radius);
      float rest=chord.end-t,ds=lo(rest,hi(.72f*hi(radius,h),rest/(16-k)));
      V mid=p+(t+.5f*ds)*d;
      column+=ds*cryo_density(f,mid,cryo_coord(f,mid),0,false);
      if (tau+column>=10) return 10;
      t+=ds;
    }
    tau+=column;
  }
  return tau;
}

static float cryo_hg(float mu,float g) {
  float d=hi(1.e-6f,1+g*g-2*g*bound(mu,-1,1));
  return ((1-g*g)*(.25f/PI))/(d*sqrtf(d));
}
static float cryo_phase(float mu,float g,float tau) {
  float primary=.88f*cryo_hg(mu,g)+.12f*cryo_hg(mu,-.23f);
  float tr=expf(-tau),t2=sqrtf(tr),t4=sqrtf(t2);
  return primary*tr+(1-tr)*(.5f*cryo_hg(mu,.5f*g)*t2+.25f*cryo_hg(mu,.25f*g)*t4);
}
static V cryo_incident(const World *w,V p,V rd,float time,float g) {
  V sum=rgb(0);
  for (unsigned i=0;i<w->light_count;i++) {
    const Material *m=&w->objects[w->lights[i]].m;
    bool sun=m->finish.w==BS_DRAW_DIRECTIONAL;
    if ((!sun && m->finish.w!=BS_DRAW_POINT_LIGHT) || m->lamp.x<=0) continue;
    V v=sun ? -m->z.xyz : m->origin.xyz-p;
    float d2=dot(v,v);
    if (d2<1.e-12f) continue;
    V to=v/sqrtf(d2);
    float dist=sun ? FLT_MAX : sqrtf(d2);
    V flux=m->lamp.x*(sun ? m->emit.xyz*(2/(1+m->cone.x)) : pt_point_flux(w->maps,m,-to,d2));
    if (peak(flux)<=1.e-6f) continue;
    flux*=pt_visibility_from(w,p,to,dist,time,0,sun ? 0u : (unsigned)m->cone.w);
    if (peak(flux)<=0) continue;
    if (w->fire) flux*=pt_soot(w,p,to,dist,time,.5f);
    sum+=flux*cryo_phase(dot(rd,to),g,pt_cryo_tau(w,p,to,dist));
  }
  V sky=load3(w->c+BS_CAM_SKY_R)+.5f*load3(w->c+BS_CAM_ZENITH_R)/(1+w->c[BS_CAM_DOME_POWER]);
  if (peak(sky)>0) {
    V up=v3(0,1,0);
    sky=vmax(sky,rgb(0))*pt_visibility(w,p,up,FLT_MAX,time);
    if (w->fire) sky*=pt_soot(w,p,up,FLT_MAX,time,.5f);
    sum+=sky*expf(-.55f*pt_cryo_tau(w,p,up,FLT_MAX));
  }
  return sum;
}

typedef struct { V incident; float until,g; } CryoLight;
static V4 cryo_sample(const World *w,uint32_t mask,Ray ray,float t,float time,float fp,CryoLight *cache) {
  V p=ray.o+t*ray.d,coeff=rgb(0);
  float sigma=0,g=0,width=FLT_MAX;
  for (;mask;mask&=mask-1) {
    const CryoField *f=w->cryo->fields+__builtin_ctz(mask);
    const Material *m=f->m;
    float pad=f->shell ? 0 : 1.5f*fp;
    if (peak(vmax(f->box.min-p,p-f->box.max))>pad) continue;
    V4 c=cryo_coord(f,p);
    float a=cryo_density(f,p,c,fp,true);
    if (a<=0) continue;
    sigma+=a;
    coeff+=a*m->base.xyz;
    g=sigma==a ? m->detail.z : lerp(g,m->detail.z,a/sigma);
    width=lo(width,f->shell ? m->lamp.w : hi(fp,m->cone.w+.18f*c.w*f->growth));
  }
  if (sigma<=1.e-6f) return (V4){0};
  if (peak(coeff)<=0) return v4(rgb(0),sigma);
  // Only incident radiance is reusable over a local radius. Reevaluate
  // extinction and how the overlapping fields mix at every sample.
  if (t>=cache->until || fabsf(g-cache->g)>.02f) {
    cache->incident=cryo_incident(w,p,ray.d,time,g);
    cache->until=t+.77f*width;
    cache->g=g;
  }
  return v4(coeff*cache->incident,sigma);
}

// Return false on a cold miss so the original thermal integrator keeps
// its exact sampling schedule. A shared sample inside both domains adds
// their sources and extinction before integrating the step.
static bool cryo_segment(const World *w,Ray r,float end,float time,float phase,V share,
                         float pitch,float width,Chord gas,V *weight,V *sum) {
  if (peak(share)<=0) {
    *weight*=expf(-pt_cryo_tau(w,r.o,r.d,end));
    return false;
  }
  const CryoSet *set=w->cryo;
  if (set->count>1) {
    Chord root=cryo_clip(set->box,r,end,pitch,width);
    if (root.end<=root.start) return false;
  }
  Chord cold={end,0};
  uint32_t mask=0;
  for (unsigned i=0;i<set->count;i++) {
    const CryoField *f=set->fields+i;
    Chord h=cryo_clip(f->box,r,end,f->shell ? 0 : pitch,f->shell ? 0 : width);
    if (h.end<=h.start) continue;
    cold.start=lo(cold.start,h.start);
    cold.end=hi(cold.end,h.end);
    mask|=1u<<i;
  }
  if (!mask) return false;
  float t=cold.start,stop=cold.end,gas_step=FLT_MAX;
  if (gas.end>gas.start) {
    t=lo(t,gas.start);
    stop=hi(stop,gas.end);
    float length=gas.end-gas.start;
    V axis=length*r.d/w->fire->box.pitch;
    gas_step=length/bound(ceilf(peak(vabs(axis))*1.62f),1,144);
  } else gas=(Chord){0};
  CryoLight cache={0};
  V light=rgb(0);
  float tr=1;
  // Split at box faces, skipping the gap for disjoint chords.
  while (t<stop && tr>1.e-6f) {
    bool hot=t>=gas.start && t<gas.end;
    bool wet=t>=cold.start && t<cold.end;
    float next=lo(t<gas.start ? gas.start : hot ? gas.end : stop,
                  t<cold.start ? cold.start : wet ? cold.end : stop);
    for (unsigned j=0;j<384 && t<next && tr>1.e-6f && (hot || wet);j++) {
      float rest=next-t,ds=lo(rest,gas_step);
      if (wet) ds=cryo_step(set,mask,r.o+t*r.d,width+t*pitch,hot ? ds : rest);
      // Spend half the budget on thin cores before enforcing progress
      // to the far face. The lower bound advances even at large depths.
      float floor_ds=j<192 ? hi(1.e-8f,t*1.2e-7f) : rest/(384-j);
      ds=lo(rest,hi(ds,floor_ds));
      phase+=.754877666f;
      phase-=floorf(phase);
      float mid=t+ds*(.25f+.5f*phase);
      V4 c=wet ? cryo_sample(w,mask,r,mid,time,width+mid*pitch,&cache) : (V4){0};
      if (hot) {
        V p=r.o+mid*r.d;
        V4 thermal=thermal_sample(w->fire,grid(w->fire->box,p),time);
        if (w->exclusion_count) thermal*=pt_exclude(w,p);
        c+=thermal;
      }
      float tau=ds*c.w,pass=expf(-tau);
      float span=tau<.001f ? ds*(1-.5f*tau) : (1-pass)/c.w;
      light+=c.xyz*(tr*span);
      tr*=pass;
      t+=ds;
    }
    t=next;
  }
  *sum+=*weight*(share*light);
  *weight*=tr;
  return true;
}
