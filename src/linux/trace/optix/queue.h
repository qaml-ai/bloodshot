// Reuse the reference closures and volume integrators without replacing
// intersection with a CPU BVH walk. Each lane owns one complete pixel.
// At pt_hit it yields to a per-thread scheduler, which sends all waiting
// primary, shadow and continuation rays to one OptiX launch. Lanes never
// migrate between threads. No context or path survives the exposure.
#pragma once
#include "../../rows.h"
#include <stdatomic.h>
#include <ucontext.h>
#include <sys/mman.h>
#include <unistd.h>

typedef struct {
  Exposure *exposure;
  RtSubmit *submit;
  void *context;
  unsigned pixels,lanes;
  atomic_uint next;
  atomic_bool failed;
} RtQueue;

typedef struct {
  RtQueue *queue;
  ucontext_t scheduler,paths[RtBatchSize];
  RtRay rays[RtBatchSize];
  RtHit hits[RtBatchSize];
  unsigned lane,waiting;
  bool done[RtBatchSize];
} RtWorker;

static _Thread_local RtWorker *worker;

static Hit query(Ray ray,float time,uint32_t mask,float start,float end,uint32_t *coverage) {
  RtWorker *w=worker;
  if (!(start<end) || !(mask&255u) || w->queue->failed) return miss(end);
  unsigned slot=w->waiting++,key=*coverage;
  w->rays[slot]=(RtRay){
    {ray.o.x,ray.o.y,ray.o.z,start},{ray.d.x,ray.d.y,ray.d.z,end},time,mask,key
  };
  if (swapcontext(w->paths+w->lane,&w->scheduler)<0) w->queue->failed=true;
  *coverage=key;
  if (w->queue->failed) return miss(end);
  RtHit h=w->hits[slot];
  return (Hit){h.t,h.u,h.v,h.id,h.tri};
}

static void shade_lane(void) {
  RtQueue *q=worker->queue;
  Exposure *e=q->exposure;
  while (!q->failed) {
    unsigned p=atomic_fetch_add_explicit(&q->next,1,memory_order_relaxed);
    if (p>=q->pixels) break;
    pt_pixel(e,e->roi_x+p%e->roi_w,e->roi_y+p/e->roi_w);
  }
  worker->done[worker->lane]=true;
}

static void shade_worker(void *ptr,unsigned index) {
  (void)index;
  RtQueue *q=ptr;
  if (q->failed) return;
  // Reserve the address space lazily, separating stacks with guard pages.
  size_t guard=(size_t)sysconf(_SC_PAGESIZE),stride=guard+(128u<<10);
  size_t bytes=stride*q->lanes;
  char *stacks=mmap(NULL,bytes,PROT_READ|PROT_WRITE,MAP_PRIVATE|MAP_ANONYMOUS,-1,0);
  RtWorker *w=calloc(1,sizeof *w),*prior=worker;
  if (!w || stacks==MAP_FAILED) { q->failed=true; goto done; }
  w->queue=q;
  worker=w;
  for (unsigned i=0;i<q->lanes;i++) {
    ucontext_t *path=w->paths+i;
    char *base=stacks+i*stride;
    if (mprotect(base,guard,PROT_NONE) || getcontext(path)) { q->failed=true; goto done; }
    path->uc_link=&w->scheduler;
    path->uc_stack=(stack_t){.ss_sp=base+guard,.ss_size=stride-guard};
    makecontext(path,shade_lane,0);
  }
  do {
    w->waiting=0;
    for (unsigned i=0;i<q->lanes;i++) {
      if (w->done[i]) continue;
      w->lane=i;
      if (swapcontext(&w->scheduler,w->paths+i)<0) { q->failed=true; goto done; }
    }
    if (w->waiting && !q->failed && !q->submit(q->context,w->rays,w->hits,w->waiting))
      q->failed=true;
    // On failure let all suspended C calls return before releasing stacks.
  } while (w->waiting);
done:
  worker=prior;
  free(w);
  if (stacks!=MAP_FAILED) munmap(stacks,bytes);
}

static const char *ray_queue(Exposure *e,void *context) {
  RtQueue *q=context;
  q->pixels=e->roi_w*e->roi_h;
  q->lanes=q->pixels<RtBatchSize ? q->pixels : RtBatchSize;
  unsigned teams=(q->pixels+RtBatchSize-1)/RtBatchSize;
  e->world->intersect=query;
  bs_rows(teams>16 ? 16 : teams,shade_worker,q);
  e->world->intersect=NULL;
  return q->failed ? "OptiX ray queue failed" : NULL;
}

static const char *shade(void *host,RtSubmit *submit,void *context) {
  RtQueue q={.exposure=host,.submit=submit,.context=context};
  return pt_transport(host,ray_queue,&q);
}
