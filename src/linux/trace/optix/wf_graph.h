// Experimental wavefront execution helpers: multi-stream concurrent tile execution,
// warp-only compaction toggle, and hit/ray sorting toggle.
// (Note: OptiX 9 optixLaunch cannot be captured inside CUDA Graphs; cuStreamBeginCapture
// fails with OPTIX_ERROR_CUDA_ERROR on driver 580.173.02 / CUDA 13.0.)
// Included inside wavefront.h.
#pragma once

enum { WfMaxStreams = 4 };

typedef struct {
  CUstream streams[WfMaxStreams];
  CUevent fork_ev, join_ev[WfMaxStreams];
  uint32_t ready_streams;
} WfExecState;

static WfExecState g_wf_exec;

static bool wf_env_eq1(const char *name) {
  const char *s = getenv(name);
  return s && strcmp(s, "1") == 0;
}

static uint32_t wf_sort_mode(void) {
  const char *s = getenv("BLOODSHOT_OPTIX_WF_SORT");
  if (s && *s) {
    long v = strtol(s, NULL, 10);
    if (v >= 0 && v <= 4) return (uint32_t)v;
  }
  return 0u;
}

static uint32_t wf_stream_count(bool rigid) {
  const char *s = getenv("BLOODSHOT_OPTIX_WF_STREAMS");
  if (s && *s) {
    if (strcmp(s, "auto") == 0) return rigid ? 2u : 4u;
    long v = strtol(s, NULL, 10);
    if (v >= 1 && v <= WfMaxStreams) return (uint32_t)v;
  }
  return rigid ? 2u : 4u;
}

static void wf_exec_teardown(void) {
  if (g_wf_exec.fork_ev) cuEventDestroy(g_wf_exec.fork_ev);
  for (uint32_t i = 0; i < g_wf_exec.ready_streams; ++i) {
    if (g_wf_exec.join_ev[i]) cuEventDestroy(g_wf_exec.join_ev[i]);
    if (g_wf_exec.streams[i]) cuStreamDestroy(g_wf_exec.streams[i]);
  }
  g_wf_exec = (WfExecState){0};
}

static bool wf_ensure_streams(Request *r, uint32_t n_streams) {
  if (n_streams <= 1u) return true;
  if (!g_wf_exec.fork_ev) CUDA(cuEventCreate(&g_wf_exec.fork_ev, CU_EVENT_DISABLE_TIMING));
  while (g_wf_exec.ready_streams < n_streams) {
    uint32_t i = g_wf_exec.ready_streams;
    CUDA(cuStreamCreate(&g_wf_exec.streams[i], CU_STREAM_NON_BLOCKING));
    CUDA(cuEventCreate(&g_wf_exec.join_ev[i], CU_EVENT_DISABLE_TIMING));
    ++g_wf_exec.ready_streams;
  }
  return true;
}
