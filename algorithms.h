#pragma once
// algorithms.h : General numeric helpers shared by the projects.
#include <Layer.h>

// Direct (not FFT) correlation of m with the kernel h.  The matrices can be any size and
// are lined up on their centers.  Points outside of m and h count as zero.
void LinearCorrelate3( Matrix& m, Matrix& h, Matrix& out );
