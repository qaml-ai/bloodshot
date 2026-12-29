// Forward transport from explicitly tagged apertures. Keep the caustic
// outside both the history and the outlier filter. Quantize once, *after*
// camera projection: Q28 addition with saturation commutes, float splats do not.
#include "air.h"
#include "mat_ext.h"
#include "spheres.h"
#include <stdatomic.h>

typedef _Atomic uint64_t Bin;
typedef _Atomic uint32_t Count;
typedef struct {
  V center,scene_mid,scene_half;
  float radius,pad;
} Sun;
typedef struct {
  Exposure *e;
  Bin *bins;
  Count *counts;
  V4 *geo;
  V4 *horizontal;
  V4 *scratch;
  unsigned source,axis;
  bool dispersive;
  Sun sun;
  float diameter;
} Focus;

// Aim parallel rays through the dielectric bounds. Opaque casters outside
// this disk's bounding sphere still matter when choosing the launch plane.
static bool sun_bounds(const World *w,Sun *sun) {
  Box scene=empty_box(),glass=empty_box();
  for (unsigned i=0;i<w->count+w->sphere_clouds;i++) {
    const Object *o=w->objects+i;
    const Material *m=&o->m;
    if (!(o->mask&Shadow)) continue;
    Box box=empty_box();
    if (pt_is_sphere_hit(w,i)) {
      const PtSpheres *sp=w->spheres;
      PtSphereCloud cloud=sp->clouds[i-w->count];
      for (unsigned j=cloud.first;j<cloud.first+cloud.count;j++) {
        V4 p=sp->pos_r[j];
        if (!(p.w>0)) continue;
        V half=sp->has_ext ? .5f*vabs(sp->ext0[j].xyz)+p.w*hi(1.f,sp->ext0[j].w) : rgb(p.w);
        box=include(include(box,p.xyz-half),p.xyz+half);
      }
      if (box.min.x>box.max.x) continue;
    } else {
      const Mesh *mesh=o->canopy ? o->canopy : &w->bank->meshes[o->mesh];
      Box local=mesh->bounds;
      V mid=.5f*(local.max+local.min),half=.5f*(local.max-local.min);
      unsigned keys=!o->moves ? 1u : o->m.close_origin.w==BS_MOTION_SRT ? BS_MOTION_SRT_KEYS : 2u;
      for (unsigned k=0;k<keys;k++) {
        Pose p=keys==1 ? o->open : keys==2 ? (k ? o->close : o->open)
               : srt_pose_key(o->open,o->close,(float)k/(keys-1));
        V c=point(p,mid),h=half.x*vabs(p.b.x)+half.y*vabs(p.b.y)+half.z*vabs(p.b.z);
        box=include(include(box,c-h),c+h);
      }
    }
    scene=include(include(scene,box.min),box.max);
    if (m->finish.w==BS_DRAW_INSTANCE && m->medium.w>1 && m->lamp.w>0)
      glass=include(include(glass,box.min),box.max);
  }
  if (glass.min.x>glass.max.x) return false;
  sun->center=.5f*(glass.min+glass.max);
  sun->radius=.5f*norm(glass.max-glass.min);
  sun->scene_mid=.5f*(scene.min+scene.max);
  sun->scene_half=.5f*(scene.max-scene.min);
  sun->pad=hi(.05f,.02f*norm(sun->scene_half));
  return sun->radius>0.f && isfinite(sun->radius) && isfinite(sun->pad);
}
// A shared offset in four 80 nm strata. Keep the emitter position, shutter,
// and visibility draws common so coincident rays add back to the input colour
// even in a pixel reached by a single packet.
typedef struct {
  float lambda[4],red[4],green[4],blue[4];
} PhotonSpectrum;
// Wyman, Sloan & Shirley (2013), analytic CIE 1931 2-degree observer.
static float photon_lobe(float nm,float center,float left,float right) {
  float t=(nm-center)*(nm>=center ? right : left);
  return expf(-.5f*t*t);
}
// Smooth positive part for out-of-gamut primaries, relative to the local
// response so the dim ends of the spectrum stay dim. Each primary forms a
// nonnegative partition of unity over the packet (the common PDF cancels).
static void photon_primary(const float ch[4],const float scale[4],float out[4]) {
  float sum=0.f;
  for (int k=0;k<4;k++) {
    out[k]=hi(ch[k]+sqrtf(ch[k]*ch[k]+.0025f*scale[k]*scale[k]),0.f);
    sum+=out[k];
  }
  float inv=1.f/hi(sum,1.e-8f);
  for (int k=0;k<4;k++) out[k]*=inv;
}
static PhotonSpectrum photon_spectrum(unsigned id,unsigned source,unsigned key) {
  // Stratify the offset independently of the aperture's Weyl sequence.
  unsigned stratum=(id^hash32((id>>6u)+source*0x9e3779b9u))&63u;
  float u=((float)stratum+uniform(key+19u))*(1.f/64.f);
  const float interval=1.f/sq(.48613f)-1.f/sq(.65627f);
  const float anchor=1.f/sq(.5876f),d_line=1.f/sq(.58756f);
  float r[4],g[4],b[4],scale[4];
  PhotonSpectrum sp;
  for (int k=0;k<4;k++) {
    float nm=380.f+80.f*((float)k+u);
    float x=.362f*photon_lobe(nm,442.f,.0624f,.0374f)
           +1.056f*photon_lobe(nm,599.8f,.0264f,.0323f)
           -.065f*photon_lobe(nm,501.1f,.0490f,.0382f);
    float y=.821f*photon_lobe(nm,568.8f,.0213f,.0247f)
           +.286f*photon_lobe(nm,530.9f,.0613f,.0322f);
    float z=1.217f*photon_lobe(nm,437.f,.0845f,.0278f)
           +.681f*photon_lobe(nm,459.f,.0385f,.0725f);
    scale[k]=hi(hi(x,y),z);
    // Express the precise F/d/C lines in the shared Cauchy convention
    // (B packed with the rounded F-C interval and anchored at .5876 um).
    float um=nm*.001f;
    float shift=(1.f/(um*um)-d_line)*(1.9103885f/interval);
    sp.lambda[k]=1.f/sqrtf(anchor+shift);
    r[k]=3.2404542f*x-1.5371385f*y-.4985314f*z;
    g[k]=-.9692660f*x+1.8760108f*y+.0415560f*z;
    b[k]=.0556434f*x-.2040259f*y+1.0572252f*z;
  }
  photon_primary(r,scale,sp.red);
  photon_primary(g,scale,sp.green);
  photon_primary(b,scale,sp.blue);
  return sp;
}
static void deposit(Bin *p,float value) {
  const uint64_t limit=1ull<<60;
  if (!(value>0)) return;
  uint64_t n=(uint64_t)((double)lo(value,0x1p32f)*0x1p28+.5);
  uint64_t old=atomic_load_explicit(p,memory_order_relaxed);
  while (old<limit && n && !atomic_compare_exchange_weak_explicit(p,&old,
      old+n>limit ? limit : old+n,memory_order_relaxed,memory_order_relaxed)) {}
}
static void connect(Focus *f,Hit h,const Surface *s,V incident,float time,unsigned key,V flux,bool spectral) {
  Exposure *e=f->e;
  const World *w=e->world;
  const float *c=w->c;
  Lens lens=pt_lens(w,time);
  V eye=lens.eye;
  V2 aperture={0};
  if (lens.radius) {
    // The sensor location is unknown until projection. Sample the full
    // pupil here, then test the second stop at the resulting pixel.
    aperture=pt_aperture(c,(Net){key+411,0,true});
    eye+=(lens.right*(aperture.x*w->pupil.y)+lens.up*aperture.y)*lens.radius;
  }
  V delta=s->p-eye,n=s->frame.z,view=-unit(delta);
  float z=dot(delta,lens.fwd),nv=dot(n,view),nl=dot(n,incident);
  if (z<=0 || nv<=0 || nl<=0) return;
  // Project through the sampled pupil to the focus plane, then back to
  // the virtual sensor. Camera-side visibility is at the *same* time.
  V image=delta;
  if (lens.radius) {
    V offset=eye-lens.eye;
    float scale=z/lens.focus;
    if (w->pupil.z || w->pupil.w) {
      V tilt=lens.right*w->pupil.z+lens.up*w->pupil.w;
      float denom=lens.focus+dot(offset,tilt);
      if (!denom) return;
      scale=(z-dot(delta,tilt))/denom;
    }
    image+=offset*scale;
  }
  float pitch=2*lens.slope*z/e->height;
  float x=(.5f-lens.shift.x)*e->width+dot(image,lens.right)/pitch;
  float y=(.5f-lens.shift.y)*e->height-dot(image,lens.up)/pitch;
  if (!(x>=0 && x<e->width && y>=0 && y<e->height)) return;
  if (lens.radius && w->pupil.x) {
    V2 q=aperture+barrel_stop(lens,w->pupil.x,x,y,e->width,e->height);
    if (sq(q.x)+sq(q.y)>1) return;
  }
  Hit seen=pt_hit(w,(Ray){eye,-view},time,Primary,0,FLT_MAX);
  if (seen.id!=h.id || fabsf(seen.t-norm(delta))>.0005f*seen.t) return;
  if (haze(c)) flux*=pt_air(c,eye,-view,seen.t,key+233);
  Lobes l=pt_finish(&w->objects[h.id].m,s,view);
  Response response=pt_eval(&l,incident);
  // pt_eval includes nl, already present in the density of arrivals.
  float area=sq(pitch)*dot(-view,lens.fwd)/nv;
  V result=(response.diffuse+response.spec)*flux*(c[BS_CAM_EXPOSURE]/(hi(.002f,nl)*area));
  unsigned pixel=(unsigned)y*e->width+(unsigned)x;
  Bin *bin=f->bins+3*pixel;
  for (int i=0;i<3;i++)
    deposit(bin+i,result[i]);
  if (f->counts && spectral)
    atomic_fetch_add_explicit(f->counts+pixel,1u,memory_order_relaxed);
}
static void trace_photon(Focus *f,unsigned id,unsigned key,float time,float spread,
                         Ray ray,V flux,unsigned lane,PhotonSpectrum *spectrum) {
  const World *w=f->e->world;
  const Material *inside=NULL;
  PtMediumStack media={0};
  bool through=false;
  float lambda=0.f;
  for (unsigned depth=0,limit=12,skips=0;depth<limit && peak(flux)>0;depth++) {
    if (w->alpha) pt_set_coverage_key(key+depth*0x1323u);
    Hit h=pt_hit(w,ray,time,NearestShadow,0,FLT_MAX);
    if (!found(h)) return;
    const Object *o=w->objects+h.id;
    const Material *m=&o->m;
    if (m->finish.w>0) return;
    if (inside) {
      V ss=(inside->scatter.x==inside->scatter.y && inside->scatter.y==inside->scatter.z) ? rgb(pt_scatter_rate(inside)) : inside->scatter.xyz;
      flux*=exp3(-(inside->medium.xyz+ss)*h.t);
    }
    else if (haze(w->c)) flux*=pt_air(w->c,ray.o,ray.d,h.t,key+541*depth);
    Surface s=pt_surface(w,h,ray,time,f->diameter+h.t*spread,basis(ray.d),false,false);
    uint8_t prio=w->nested_prio ? pt_obj_prio(o) : 0u;
    bool solid=w->nested_prio ? pt_obj_is_dielectric(o,prio) : m->medium.w>1;
    if (solid && w->nested_prio && m->media.w==0.f &&
        pt_medium_false_boundary(&media,(int32_t)h.id,prio,s.front)) {
      inside=pt_medium_step(w->objects,&media,(int32_t)h.id,prio,s.front);
      if (skips<16u) { ++skips; ++limit; }
      ray=(Ray){offset(s.p,-s.geometric),ray.d};
      continue;
    }
    if (!solid || m->lamp.w<=0) {
      if (through && !inside) connect(f,h,&s,-ray.d,time,key,flux,lambda>0.f);
      return;
    }
    bool trans_shadow=m->finish.w==BS_DRAW_INSTANCE &&
                      ((uint32_t)m->origin.w&BS_DRAW_TRANSPARENT_SHADOWS_BIT)!=0u;
    if (m->finish.w==BS_DRAW_INSTANCE && m->media.w>0.f) {
      float ci=sat(-dot(s.frame.z,ray.d)),ct_raw;
      float bare=fresnel(ci,1.f/m->medium.w,&ct_raw),ct=hi(ct_raw,.1f);
      V R=(m->film.x>0.f ? pt_film(m,ci) : rgb(bare))*sat(m->surface.z);
      V T=exp3(-m->medium.xyz*(m->media.w/ct));
      V omR=rgb(1)-R;
      V denom=vmax(rgb(1)-(R*R)*(T*T),rgb(1.e-6f));
      V r_slab=R+(omR*omR*R)*(T*T)/denom;
      V t_slab=(omR*omR)*T/denom;
      if (!inside) flux*=m->lamp.w;
      float rr=peak(r_slab),tt=peak(t_slab),sum=rr+tt;
      if (sum<=1.e-12f) return;
      float choice=uniform(key+depth*0x27d4eb2du+31u);
      if (rr>0.f && (tt<=0.f || choice*sum<rr)) {
        flux*=(r_slab/rr)*sum;
        ray=(Ray){offset(s.p,s.geometric),reflect(ray.d,s.frame.z)};
        through=true;
      } else {
        flux*=(t_slab/tt)*sum;
        ray=(Ray){offset(s.p,-s.geometric),ray.d};
        if (!trans_shadow) through=true;
        if (skips<16u) { ++skips; ++limit; }
      }
      continue;
    }
    int32_t hit_id=(int32_t)h.id;
    if (w->nested_prio && !s.front && m->finish.w==BS_DRAW_PANE) {
      // Pane3D emits each face as a separate instance; pop the entered pane face.
      for (int k=media.n-1;k>=0;k--)
        if (w->objects[media.id[k]].m.finish.w==BS_DRAW_PANE) { hit_id=media.id[k]; break; }
    }
    if (lambda==0.f && m->optic.z>0) {
      if (lane==0) *spectrum=photon_spectrum(id,f->source,key);
      lambda=spectrum->lambda[lane];
      // Beer attenuation commutes with this diagonal Rec.709 split: for fixed
      // path length L, sum_i(w_i * E * exp(-sigma L)) = E * exp(-sigma L).
      flux*=v3(spectrum->red[lane],spectrum->green[lane],spectrum->blue[lane]);
    }
    float ior=m->optic.z>0 ? m->medium.w+m->optic.z*(1/sq(lambda)-1/sq(.5876f)) : m->medium.w;
    float eta=w->nested_prio ? pt_medium_eta(w->objects,&media,hit_id,prio,ior,s.front,lambda)
                              : (s.front ? 1/ior : ior);
    float ci=sat(-dot(s.frame.z,ray.d)),ct;
    float loss=fresnel(ci,eta,&ct);
    bool is_cover=m->finish.w==BS_DRAW_PANE || m->finish.w==BS_DRAW_OPTICAL_SHELL;
    if (ct<=0) ray=(Ray){offset(s.p,s.geometric),reflect(ray.d,s.frame.z)};
    else {
      flux*=(1-loss)*(s.front ? m->lamp.w : 1);
      ray=(Ray){offset(s.p,-s.geometric),unit(eta*ray.d+(eta*ci-ct)*s.frame.z)};
      // visibility() already transmits panes, optical shells, and
      // transparent_shadows dielectrics along straight shadow rays.
      if (!is_cover && !trans_shadow) through=true;
      inside=w->nested_prio ? pt_medium_step(w->objects,&media,hit_id,prio,s.front)
                            : (s.front ? m : NULL);
    }
  }
}
static void photon(Focus *f,unsigned id) {
  const World *w=f->e->world;
  const Object *o=w->objects+f->source;
  const Material *lamp=&o->m;
  unsigned key=hash32(id+f->source*0x9e3779b9u+(unsigned)w->c[BS_CAM_SAMPLE_TICK]*0x805f6fabu);
  float time=uniform(key+3),count=w->c[BS_CAM_PHOTONS];
  float a=(id+.5f)/count,b=(((id*0x9e3779b9u+f->source*0x21ac7315u)>>9)+.5f)*0x1p-23f;
  V flux,axis=lamp->z.xyz;
  Ray ray;
  float spread=0;
  if (lamp->finish.w==BS_DRAW_DIRECTIONAL) {
    const Sun *s=&f->sun;
    float cosine=lamp->cone.x;
    V d=cosine<1 ? sphere_cap(unit(axis),cosine,uniform(key),uniform(key+1)) : unit(axis);
    V2 q=disk(b,a)*s->radius;
    V target=s->center+mul(basis(d),v3(q.x,q.y,0));
    // Project the scene box along the actual sampled solar direction.
    float back=dot(s->center-s->scene_mid,d)+dot(s->scene_half,vabs(d));
    ray=(Ray){target-d*(hi(s->radius,back)+s->radius+s->pad),d};
    // Irradiance times disk area, corrected for uniform solid-angle picks.
    // At zero angular radius this reduces to E * area / photon count.
    flux=lamp->emit.xyz*((PI*s->radius*s->radius/count)*(2.f/(1.f+cosine)));
  } else {
    V p=point(o->open,v3(uniform(key)-.5f,uniform(key+1)-.5f,0));
    float cosine=lamp->cone.y,solid=TAU*(1-cosine),r=sqrtf(1-sq(cosine))/cosine;
    float x=lamp->cone.z>0 ? lo(r,lamp->cone.z) : r,y=lamp->cone.w>0 ? lo(r,lamp->cone.w) : r;
    V d;
    if (cosine>0 && 4*x*y<solid) {
      d=unit(axis+unit(lamp->x.xyz)*((2*a-1)*x)+unit(lamp->y.xyz)*((2*b-1)*y));
      solid=4*x*y*sq(dot(axis,d))*dot(axis,d);
    } else d=sphere_cap(axis,cosine,a,b);
    flux=pt_emitted(w,o,p,d)*(o->area*dot(axis,d)*solid/count);
    ray=(Ray){offset(p,axis),d};
    spread=sqrtf(solid/count);
  }
  if (!(peak(flux)>0)) return;
  // Replay the same emission only if it reached a dispersive interface.
  // A miss, absorption, or TIR on the first lane must not drop its siblings.
  PhotonSpectrum spectrum={0};
  for (unsigned lane=0;lane<4;lane++) {
    trace_photon(f,id,key,time,spread,ray,flux,lane,&spectrum);
    if (spectrum.lambda[0]==0.f) break;
  }
}
static void launch(void *ptr,unsigned group) {
  Focus *f=ptr;
  unsigned stop=lo(group*128+128,f->e->world->c[BS_CAM_PHOTONS]);
  for (unsigned j=group*128;j<stop;j++)
    photon(f,j);
}
static void guide(void *ptr,unsigned y) {
  Focus *f=ptr;
  Exposure *e=f->e;
  Lens l=pt_lens(e->world,.5f);
  for (unsigned x=0;x<e->width;x++) {
    Ray r={l.eye,unit(axis_ray(l,x+.5f,y+.5f,e->width,e->height))};
    Hit h=pt_hit(e->world,r,.5f,Primary,0,FLT_MAX);
    V4 g={0,0,0,60000};
    if (found(h)) {
      g.xyz=pt_surface(e->world,h,r,.5f,0,basis(r.d),false,false).frame.z;
      g.w=h.t*dot(r.d,l.fwd);
    }
    f->geo[y*e->width+x]=g;
  }
}
static void gather(void *ptr,unsigned y) {
  Focus *f=ptr;
  Exposure *e=f->e;
  for (unsigned x=0;x<e->width;x++) {
    unsigned p=y*e->width+x;
    V4 g=f->geo[p];
    V sum=rgb(0);
    float total=0,density=0;
    for (int i=-5;i<=5;i++) {
      unsigned a=f->axis ? x : x+i,b=f->axis ? y+i : y;
      if (a>=e->width || b>=e->height) continue;
      unsigned q=b*e->width+a;
      V4 h=f->geo[q];
      V d=h.xyz-g.xyz;
      float weight=exp2f(-.209f*i*i-lo(30,fabsf(h.w-g.w)/hi(.0001f,.009f*g.w)+12*dot(d,d)));
      if (f->axis) {
        sum+=weight*f->horizontal[q].xyz;
        if (f->dispersive) density+=weight*f->horizontal[q].w;
      } else {
        Bin *bin=f->bins+3*q;
        sum+=(weight*0x1p-28f)*v3(bin[0],bin[1],bin[2]);
        if (f->dispersive) density+=weight*(float)atomic_load_explicit(f->counts+q,memory_order_relaxed);
      }
      total+=weight;
    }
    V avg=sum/total;
    if (!f->axis) f->horizontal[p]=(V4){avg.x,avg.y,avg.z,f->dispersive ? density/total : 0.f};
    else if (f->dispersive) f->scratch[p]=(V4){avg.x,avg.y,avg.z,density/total};
    else e->output[p].xyz+=avg;
  }
}
// Exchange chroma between sparse spectral estimates only. Each pair contributes
// opposite RGB deltas and zero change in Rec.709 luminance at either pixel.
// The sum of outgoing weights is bounded by one, so no channel goes negative.
static void chroma(void *ptr,unsigned y) {
  Focus *f=ptr;
  Exposure *e=f->e;
  const V4 *src=f->axis ? f->horizontal : f->scratch;
  for (unsigned x=0;x<e->width;x++) {
    unsigned p=y*e->width+x;
    V4 a=src[p];
    // Fade out at two arrivals per pixel (about 40 across the density
    // footprint). Dense prismatic fringes keep their full colour resolution.
    if (a.w>0.f && a.w<2.f) {
      V4 center=f->geo[p];
      float ya=lum(a.xyz);
      V delta=rgb(0);
      // The dilated Gaussian reaches 12 px; eight taps sum to < 0.921.
      for (int i=-4;i<=4;i++) {
        if (!i) continue;
        unsigned ax=f->axis ? x : x+(unsigned)(3*i),by=f->axis ? y+(unsigned)(3*i) : y;
        if (ax>=e->width || by>=e->height) continue;
        unsigned q=by*e->width+ax;
        V4 b=src[q];
        if (!(b.w>0.f && b.w<2.f)) continue;
        V4 g=f->geo[q];
        V d=g.xyz-center.xyz;
        float edge=fabsf(g.w-center.w)/hi(.0001f,.009f*lo(g.w,center.w))+8.f*dot(d,d);
        float w=.18f*exp2f(-.10f*i*i-edge)*(1.f-smooth(.1f,2.f,hi(a.w,b.w)));
        float yb=lum(b.xyz);
        delta+=w*(ya*b.xyz-yb*a.xyz)/hi(1.e-8f,hi(ya,yb));
      }
      a.xyz+=delta;
    }
    if (f->axis) e->output[p].xyz+=a.xyz;
    else f->horizontal[p]=a;
  }
}
const char *pt_photons(Exposure *e) {
  const World *w=e->world;
  if (!w->c[BS_CAM_PHOTONS] || !w->glass) return NULL;
  const char *berr=pt_ensure_bvh((World *)w);
  if (berr) return berr;
  bool dispersive=false;
  if (w->dispersion) {
    for (unsigned j=0;j<w->count;j++) {
      const Material *m=&w->objects[j].m;
      if (m->finish.w<=0 && m->medium.w>1 && m->lamp.w>0 && m->optic.z>0) {
        dispersive=true;
        break;
      }
    }
  }
  Focus f={.e=e,.dispersive=dispersive};
  size_t n=(size_t)e->width*e->height;
  const char *err=NULL;
  bool checked_sun=false,have_sun=false;
  for (unsigned j=0;j<w->light_count;j++) {
    f.source=w->lights[j];
    const Material *m=&w->objects[f.source].m;
    if (m->lamp.z<=0) continue;
    if (m->finish.w==BS_DRAW_DIRECTIONAL) {
      if (!checked_sun) { checked_sun=true; have_sun=sun_bounds(w,&f.sun); }
      if (!have_sun) continue;
      f.diameter=2.f*f.sun.radius/sqrtf(w->c[BS_CAM_PHOTONS]);
    } else if (m->finish.w==BS_DRAW_SPOT) f.diameter=0.f;
    else continue;
    if (!f.bins) {
      f.bins=calloc(n,3*sizeof(Bin));
      f.geo=malloc(n*sizeof(V4));
      f.horizontal=malloc(n*sizeof(V4));
      if (dispersive) {
        f.counts=calloc(n,sizeof(Count));
        f.scratch=malloc(n*sizeof(V4));
      }
      if (!f.bins || !f.geo || !f.horizontal || (dispersive && (!f.counts || !f.scratch))) {
        err="cannot allocate Scene3D photon grid";
        break;
      }
    }
    bs_rows(((unsigned)w->c[BS_CAM_PHOTONS]+127)/128,launch,&f);
  }
  if (!err && f.bins) {
    bs_rows(e->height,guide,&f);
    for (f.axis=0;f.axis<2;f.axis++)
      bs_rows(e->height,gather,&f);
    if (dispersive)
      for (f.axis=0;f.axis<2;f.axis++)
        bs_rows(e->height,chroma,&f);
  }
  free(f.scratch);
  free(f.counts);
  free(f.geo);
  free(f.horizontal);
  free(f.bins);
  return err;
}
