// One last scene per CUDA context, protected by the driver's request lock.
// Keys are owned bytes. Staging may mutate a mesh in place, recycle an
// address or provide equal geometry at a new address on the next exposure.
#pragma once

typedef struct { CUdeviceptr ptr; size_t size; } Allocation;
typedef struct { Allocation *slots; size_t used,capacity; } Pool;
typedef struct { void *bytes; size_t size; } Snapshot;
typedef struct {
  Pool model,placement,frame;
  Snapshot vertices,indices,spans,spheres,motion,instances;
  OptixTraversableHandle *meshes;
  uint64_t tree,solid_tree;
  const float *positions;
  const uint32_t *triangles,*ranges;
  const RtSphere *clouds;
  CUdeviceptr sobol,energy;
  Allocation scratch;
} Resident;

static bool matches(Snapshot s,const void *p,size_t bytes) {
  return s.size==bytes && (!bytes || !memcmp(s.bytes,p,bytes));
}
static bool save(Snapshot *s,const void *p,size_t bytes) {
  if (bytes!=s->size) {
    free(s->bytes);
    s->bytes=bytes ? malloc(bytes) : NULL;
    s->size=bytes;
    if (bytes && !s->bytes) return false;
  }
  if (bytes) memcpy(s->bytes,p,bytes);
  return true;
}

// Drop unused slots after a change of scene or requested passes. Regular
// frames reuse the same allocations, including the output planes.
static void trim(Pool *p) {
  for (size_t i=p->used;i<p->capacity && p->slots[i].ptr;i++) {
    cuMemFree(p->slots[i].ptr);
    p->slots[i]=(Allocation){0};
  }
}
static void clear_pool(Pool *p) {
  for (size_t i=0;i<p->capacity;i++) if (p->slots[i].ptr) cuMemFree(p->slots[i].ptr);
  free(p->slots);
}
static void release_scene(Resident *s) {
  clear_pool(&s->frame);
  clear_pool(&s->placement);
  clear_pool(&s->model);
  if (s->scratch.ptr) cuMemFree(s->scratch.ptr);
  if (s->sobol) cuMemFree(s->sobol);
  if (s->energy) cuMemFree(s->energy);
  free(s->vertices.bytes);
  free(s->indices.bytes);
  free(s->spans.bytes);
  free(s->spheres.bytes);
  free(s->motion.bytes);
  free(s->instances.bytes);
  free(s->meshes);
  *s=(Resident){0};
}
