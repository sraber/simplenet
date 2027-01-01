#include <algorithms.h>

static double MultiplyBlock1( Matrix& m, int mr, int mc, Matrix& h, int hr, int hc, int size_r, int size_c )
{
   double sum = (m.array().block(mr, mc, size_r, size_c) * h.array().block(hr, hc, size_r, size_c)).sum();

   return sum;
}

void LinearCorrelate3( Matrix& m, Matrix& h, Matrix& out )
{
   const int mrows = (int)m.rows();
   const int mcols = (int)m.cols();
   const int hrows = (int)h.rows();
   const int hcols = (int)h.cols();
   const int orows = (int)out.rows();
   const int ocols = (int)out.cols();
   int mr2 = mrows >> 1; if (!(mrows % 2)) { mr2--; } 
   int mc2 = mcols >> 1; if (!(mcols % 2)) { mc2--; } 
   int hr2 = hrows >> 1; if (!(hrows % 2)) { hr2--; } 
   int hc2 = hcols >> 1; if (!(hcols % 2)) { hc2--; } 
   int or2 = orows >> 1; if (!(orows % 2)) { or2--; } 
   int oc2 = ocols >> 1; if (!(ocols % 2)) { oc2--; } 

   for (int r = 0; r < orows; r++) {     // Scan through the Correlation surface.
      for (int c = 0; c < ocols; c++) {
         int h1r, h1c;
         int m1r, m1c;
         m1r = r + mr2 - or2 - hr2;
         m1c = c + mc2 - oc2 - hc2;

         int shr = hrows;
         if (m1r < 0) {
            shr += m1r;
            m1r = 0;
            h1r = hrows - shr;
         }
         else {
            h1r = 0;
            shr = hrows;
         }
         if (m1r + shr > mrows) {
            shr = mrows - m1r;
         }

         int shc = hcols;
         if (m1c < 0) {
            shc += m1c;
            m1c = 0;
            h1c = hcols - shc;
         }
         else {
            h1c = 0;
            shc = hcols;
         }
         if (m1c + shc > mcols) {
            shc = mcols - m1c;
         }

         if (shr <= 0 || shc <= 0) {
            out(r, c) = 0.0;
         }
         else {
            //cout << m1r << "," << m1c << "," << h1r << "," << h1c << "," << shr << "," << shc << "," << endl;
            out(r, c) = MultiplyBlock1(m, m1r, m1c, h, h1r, h1c, shr, shc);
         }
      }
   }
}
