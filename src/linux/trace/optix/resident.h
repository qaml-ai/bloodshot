// One last scene per CUDA context, protected by the driver's request lock.
// Geometry reuse keys on monotonic (bank_id, bank_version) from scene.c, which
// already compares packed bytes before reusing a Bank; no duplicate host byte
// snapshots of vertices, indices or spans are kept here.
#pragma once

typedef struct { CUdeviceptr ptr; size_t size; } Allocation;
typedef struct { Allocation *slots; size_t used,capacity; } Pool;
typedef struct { void *bytes; size_t size; } Snapshot;
typedef struct {
  Pool model,placement;
  Snapshot spheres,motion,instances;
  uint64_t bank_id,bank_version;
  uint32_t nv,ni,ns;
  OptixTraversableHandle *meshes;
  uint64_t tree,solid_tree;
  const float *positions;
  const uint32_t *triangles,*ranges;
  const RtSphere *clouds;
  CUdeviceptr sobol,energy,compact_size;
  Allocation scratch;
  // Cached texture and dome device state (keyed by maps_key / dome_id).
  uint64_t maps_key,dome_id;
  uint32_t cached_images;
  Allocation images_buf,texels_buf;
  CUmipmappedArray *hw_arrays;
  CUtexObject *hw_tex;
  uint32_t hw_tex_count;
  uint64_t hw_tex_key;
  Allocation sky_buf,cdf_buf,row_cdf_buf,row_cos_buf,sky_pdf_buf,light_tree_buf;
  // Named per-frame buffers so toggling optional passes never shifts slots.
  Allocation draws_buf,motion_buf,backdrop_buf,rays_buf,hits_buf,params_buf;
  Allocation out_buf,glossy_buf,guide_buf,media_buf,matte_buf,groups_buf,filter_tmp_buf;
  Allocation wf_arena,wf_tparams;
  uint32_t wf_tile_cap,wf_wave_cap;
  bool wf_has_groups;
  // Experimental temporal / ReSTIR-DI / spatial-hash path-guide history across sequential frames.
  Allocation temp_out,temp_guide,temp_draws,temp_hist[2];
  Allocation restir_buf[2],guide_grid[2];
  BsCamera temp_cam;
  uint32_t temp_w,temp_h,temp_draws_n,temp_hist_idx,temp_frame_seq;
  uint64_t temp_bank_id,temp_bank_ver;
  float temp_prev_tick;
  bool temp_valid,restir_valid,guide_valid,temp_has_tick;
  // Opt-in GPU volumetric transport resident buffers (keyed by vol_key / fire_key).
  uint64_t vol_key,fire_key;
  uint32_t vol_grid_count;
  Allocation vol_data_buf,vol_bounds_buf,vol_grids_buf,null_vols_buf;
  CUarray *vol_arrays;
  CUtexObject *vol_tex;
  uint32_t vol_tex_count;
  Allocation fire_heat0_buf,fire_heat1_buf,fire_scatter_buf,fire_coal_buf,shafts_buf;
  Allocation grade_up_tmp,grade_glow,grade_ap,grade_kern,grade_stats;
  CUarray fire_arr[3];
  CUtexObject fire_tex[3];
  uint32_t fire_tex_dim[3];
  RtLaunch last_vol_launch;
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

static void drop_alloc(Allocation *a) {
  if (a->ptr) cuMemFree(a->ptr);
  *a=(Allocation){0};
}

// Drop unused slots after a change of scene or geometry topology.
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
  clear_pool(&s->placement);
  clear_pool(&s->model);
  drop_alloc(&s->scratch);
  drop_alloc(&s->images_buf);
  drop_alloc(&s->texels_buf);
  for (uint32_t i=0;i<s->hw_tex_count;i++) {
    if (s->hw_tex && s->hw_tex[i]) cuTexObjectDestroy(s->hw_tex[i]);
    if (s->hw_arrays && s->hw_arrays[i]) cuMipmappedArrayDestroy(s->hw_arrays[i]);
  }
  free(s->hw_tex);
  free(s->hw_arrays);
  drop_alloc(&s->sky_buf);
  drop_alloc(&s->cdf_buf);
  drop_alloc(&s->row_cdf_buf);
  drop_alloc(&s->row_cos_buf);
  drop_alloc(&s->sky_pdf_buf);
  drop_alloc(&s->light_tree_buf);
  drop_alloc(&s->draws_buf);
  drop_alloc(&s->motion_buf);
  drop_alloc(&s->backdrop_buf);
  drop_alloc(&s->rays_buf);
  drop_alloc(&s->hits_buf);
  drop_alloc(&s->params_buf);
  drop_alloc(&s->out_buf);
  drop_alloc(&s->glossy_buf);
  drop_alloc(&s->guide_buf);
  drop_alloc(&s->media_buf);
  drop_alloc(&s->matte_buf);
  drop_alloc(&s->groups_buf);
  drop_alloc(&s->filter_tmp_buf);
  drop_alloc(&s->wf_arena);
  drop_alloc(&s->wf_tparams);
  drop_alloc(&s->temp_out);
  drop_alloc(&s->temp_guide);
  drop_alloc(&s->temp_draws);
  drop_alloc(&s->temp_hist[0]);
  drop_alloc(&s->temp_hist[1]);
  drop_alloc(&s->restir_buf[0]);
  drop_alloc(&s->restir_buf[1]);
  drop_alloc(&s->guide_grid[0]);
  drop_alloc(&s->guide_grid[1]);
  drop_alloc(&s->vol_data_buf);
  drop_alloc(&s->vol_bounds_buf);
  drop_alloc(&s->vol_grids_buf);
  drop_alloc(&s->null_vols_buf);
  for (uint32_t i=0;i<s->vol_tex_count;i++) {
    if (s->vol_tex && s->vol_tex[i]) cuTexObjectDestroy(s->vol_tex[i]);
    if (s->vol_arrays && s->vol_arrays[i]) cuArrayDestroy(s->vol_arrays[i]);
  }
  free(s->vol_tex); free(s->vol_arrays);
  for (int i=0;i<3;i++) {
    if (s->fire_tex[i]) cuTexObjectDestroy(s->fire_tex[i]);
    if (s->fire_arr[i]) cuArrayDestroy(s->fire_arr[i]);
  }
  drop_alloc(&s->fire_heat0_buf);
  drop_alloc(&s->fire_heat1_buf);
  drop_alloc(&s->fire_scatter_buf);
  drop_alloc(&s->fire_coal_buf);
  drop_alloc(&s->shafts_buf);
  drop_alloc(&s->grade_up_tmp);
  drop_alloc(&s->grade_glow);
  drop_alloc(&s->grade_ap);
  drop_alloc(&s->grade_kern);
  drop_alloc(&s->grade_stats);
  if (s->compact_size) cuMemFree(s->compact_size);
  if (s->sobol) cuMemFree(s->sobol);
  if (s->energy) cuMemFree(s->energy);
  free(s->spheres.bytes);
  free(s->motion.bytes);
  free(s->instances.bytes);
  free(s->meshes);
  *s=(Resident){0};
}
