#pragma once
// MNISTUtil.h : Helpers for MNIST samples, shared by the projects.
#include <Layer.h>
#include <cassert>

// Turns an MNIST sample (784 values) into a 28x28 matrix.
inline void TrasformMNISTtoMatrix(Matrix& m, ColVector& x)
{
   int i = 0;
   for (int r = 27; r >= 0; r--) {
      for (int c = 0; c < 28; c++) {
         m(r, c) = x(i);
         i++;
      }
   }
}

// Returns the digit of a one-hot label.
inline int GetLabel(ColVector& lv)
{
   for (int i = 0; i < 10; i++) {
      if (lv(i) > 0.5) {
         return i;
      }
   }
   assert(false);
   return 0;
}
