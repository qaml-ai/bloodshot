// Shared POD layout between host wavefront driver, slim OptiX traversal module,
// and pure CUDA wavefront shade/resolve kernels (V3: L2-resident compact guides,
// separate 4-byte path_second, direct0/indirect split, launch-bounds occupancy).
#pragma once
#include "packet.h"

enum {
  WfCounterActive = 0,
  WfCounterNext = 1,
  WfCounterShadow = 2,
  WfCounterActivePix = 3,
  WfCounterTotal = 4,
};

enum {
  WfFlagWarpAlloc = 1u,
  WfFlagSorted = 2u,
  WfFlagRestir = 4u,
  WfFlagGuide = 8u,
  WfFlagCompact = 16u,
  WfFlagRis = 32u,
};

// Compact 32-byte per-pixel direct-light reservoir for GPU ReSTIR-DI.
typedef struct {
  float ua, uv, upick, w;      // selected light proposal coords + UCW
  float phat, z;
  uint32_t m_id;               // bits 0..5 = M (<= 16), 6..10 = rough_u5, 11..15 = alb_u5, 16..31 = draw id
  uint32_t n_pack;             // oct-encoded normal (2 x int16)
} WfReservoir;

// Parameters for GPU analytic 3D motion-vector temporal accumulation / TAAU.
typedef struct {
  BsCamera cur_cam, prev_cam;
  const RtDraw *cur_draws, *prev_draws;
  const BsCamVec4 *prev_out;
  const RtGuide *cur_guide, *prev_guide;
  const uint16_t *prev_hist;
  BsCamVec4 *cur_out, *save_out;
  uint16_t *cur_hist;
  uint32_t width, height, draw_count, prev_draw_count;
  float min_alpha, gamma;
} WfTemporalParams;

enum { WfGuideCells = 4096, WfGuideBins = 8 };

// Compact 24-byte per-sample primary guide (normal+rough and tint stored in FP16;
// depth-1 bounce distance lives in a separate 4-byte path_second array).
typedef struct {
  uint32_t nr0, nr1;   // half4(nx, ny, nz, rough)
  uint32_t tt0, tt1;   // half4(tx, ty, tz, 0)
  float z;
  uint32_t id;
} WfGuide;

// 16-byte 128-bit coalesced guide for OIDN path (keep_tint=1): oct normal, half3 tint + half z, id.
typedef struct {
  uint32_t oct_n, tt0, tt1, id;
} WfGuide16;

typedef struct {
  BsCamVec4 diff_sum;   // xyz = sum, w = square
  BsCamVec4 gloss_sum;  // xyz = sum, w = square
  BsCamVec4 high0_val, high0_diff;
  BsCamVec4 high1_val, high1_diff;
  RtGuide guide;
  BsCamVec4 sky_acc, matte_acc;
  float third, mean, m2;
  uint32_t guides, seconds, count, flags; // bit0=mixed, bit1=converged
} WfPixel;

typedef struct {
  uint32_t *counters;
  // Compact coalesced ping-pong bounce state (indexed sequentially [0..active_cur)):
  BsCamVec4 *b_ro[2];   // xyz = origin, w = time
  BsCamVec4 *b_rd[2];   // xyz = dir, w = pdf
  BsCamVec4 *b_w[2];    // xyz = weight, w = spread
  uint32_t *b_slot[2];  // sample-major slot = k * tile_count + lp
  float *b_width[2];    // mip footprint width (general)
  uint32_t *b_cov[2];   // stochastic coverage hash (general)
  uint32_t *b_lt_n[2];  // oct-packed receiver normal for light-tree MIS (NULL when !light_tree)
  // Per-slot sample outputs (indexed by slot = k * tile_count + lp):
  BsCamVec4 *direct0;   // xyz = depth-0 emission + depth-0 direct light
  BsCamVec4 *indirect;  // xyz = all radiance from depth >= 1
  BsCamVec4 *diffuse;   // xyz = depth-0 direct diffuse (NULL when !frame.glossy)
  BsCamVec4 *share;     // xyz = depth-0 diffuse share (NULL when !frame.glossy)
  BsCamVec4 *sky;       // xyz = depth-0 sky (NULL when !frame.media)
  WfGuide *path_guide;  // 24 B/slot, written once at depth 0 (non-OIDN)
  WfGuide16 *path_guide16; // 16 B/slot, 128-bit coalesced guide for OIDN (keep_tint=1)
  float *path_second;   // 4 B/slot, written at depth 1 (NULL when OIDN & !glossy)
  BsCamVec4 *path_groups; // 8 per slot when frame.groups != NULL
  // Compacted hits (indexed by idx in [0, active_cur), or slot at depth 0):
  uint32_t *hit_id;
  uint32_t *hit_tri;
  float *hit_u, *hit_v, *hit_t;
  // Compacted shadow queue (indexed by idx in [0, shadow_count)):
  BsCamVec4 *sh_o;      // xyz = origin, w = end
  BsCamVec4 *sh_d;      // xyz = dir, w = time
  BsCamVec4 *sh_rad;    // xyz = lit total, w = as_float(group)
  BsCamVec4 *sh_diff;   // xyz = lit diffuse (depth 0, NULL when !frame.glossy)
  uint32_t *sh_slot;
  uint32_t *sh_cov;
  // Per-tile pixel accumulator (used only in multi-batch / adaptive mode):
  WfPixel *pix;
  BsCamVec4 *pix_groups;
  // Experimental hit/ray sorting, compacting adaptive, ReSTIR-DI & path-guide state:
  uint32_t *sort_idx;
  uint32_t *sort_bins;
  uint32_t *active_lp;
  WfReservoir *cur_res;
  const WfReservoir *prev_res;
  const float *guide_read;
  float *guide_write;
  float guide_cell;
  uint32_t wf_flags;
  uint32_t restir_m;
} WfQueues;

// Slim launch params for the OptiX traversal module.
typedef struct {
  BsCamera camera;
  uint64_t tree;
  const RtDraw *draws;
  const float *vertices;
  const uint32_t *indices, *spans;
  const RtImage *images;
  const uint16_t *sobol;
  WfQueues q;
  uint32_t width, height, white;
  uint32_t tile_x, tile_y, tw, th, sample_base;
  uint32_t depth, cur_buf, has_groups, has_glossy, check_conv, use_ray_sort, use_compact;
  float jitter_x, jitter_y;
} WfTraceParams;
