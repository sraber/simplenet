#pragma once
#include <Layer.h>

// True if x is a power of 2.  (std::has_single_bit in C++20.)
inline bool is_pow_2(unsigned x) { return x > 0 && !(x & (x - 1)); }

void fft2convolve(const Matrix& m, const Matrix& h, Matrix& o, int con_cor, 
                  bool force_row_pad = false, bool force_col_pad = false,
                  bool sum_into_output = false );

void fft1convolve(const ColVector& m, const ColVector& h, ColVector& o, int con_cor,
   bool force_row_pad = false,
   bool sum_into_output = false);

