// Optional wall times at the real submission and completion boundaries.
// Nothing in the renderer consults these values for scheduling or sampling.
#pragma once
#include <stdlib.h>
#include <stdio.h>
#include <time.h>

static inline double pt_clock_ms(void) {
#ifdef __linux__
  struct timespec t;
  if (clock_gettime(CLOCK_MONOTONIC,&t)==0) return t.tv_sec*1.e3+t.tv_nsec*1.e-6;
#endif
  return 0;
}

static inline double pt_timer(void) {
  return getenv("BLOODSHOT_TRACE_TIMING") ? pt_clock_ms() : 0;
}

static inline void pt_elapsed(double *start,const char *pass) {
  if (!*start) return;
  double end=pt_clock_ms();
  fprintf(stderr,"trace timing: %s %.3f ms\n",pass,end-*start);
  *start=end;
}
