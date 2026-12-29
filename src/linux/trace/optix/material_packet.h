// Plain data shared by the C host and CUDA material programs.
#pragma once
#include "../../../gpu/pathtrace_camera_abi.h"

typedef struct {
  BsCamVec4 medium;  // absorption coefficient (RGB / world unit), refractive index
  float transmission,rough,thickness,anisotropy,cauchy;
} RtMaterial;

// Keep the shape of pt_energy in ../bsdf.c. A slice is a 2D grid of
// (directional albedo, Fresnel tail) at a fixed aspect ratio and heading.
enum { RtRows=28, RtStretch=10, RtHeadings=5 };
#define BS_OPTIX_ENERGY_BYTES (RtStretch*RtHeadings*RtRows*RtRows*2*sizeof(float))
