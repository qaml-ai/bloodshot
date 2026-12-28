// Private geometry ABI shared between the film, driver and device program.
#pragma once
typedef struct {
  BsCamVec4 center,velocity,axis; // center.w = radius, velocity.w = axial stretch
} RtSphere;

// Host-only transforms are row-major 3x4 matrices for both static instances
// and piecewise-linear motion. Static instances need no motion allocation.
typedef struct { float row[12]; } RtMatrix;
typedef struct {
  RtMatrix transform;
  const RtMatrix *motion;
  uint32_t keys,mesh,mask,alpha,null_medium;
  uint32_t first_sphere,sphere_count;
} RtInstance;
