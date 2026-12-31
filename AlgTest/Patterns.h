#pragma once
// Patterns.h : Simple shapes used as targets and kernels in the correlation experiments.
#include <Layer.h>
#define _USE_MATH_DEFINES
#include <math.h>

//---------------------------------------------------------------------------------
// From SmartCor.  SmartCor keeps its own copies.

// Scale to unit length (the squares of the elements sum to one).
inline void Normalize(Matrix& m)
{
   m.normalize();

   //double u = m.array().mean();
   //m.array() = m.array() - u;

   //double std = 0;
   //for (int r = 0; r < m.rows(); r++) {
   //   for (int c = 0; c < m.cols(); c++) {
   //      std += m(r, c) * m(r, c);
   //   }
   //}
   //std = sqrt( std / (double)m.size()-1);

   //m.array() /= std;
}

// NOTE: SmartCor's version does not clear the matrix first, so the points outside of the
//       cone are whatever was in memory.  The setZero was added here.
inline void CreateCone(Matrix& m, double ro2, double co2, double radius)
{
   m.setZero();
   for (int r = 0; r < m.rows(); r++) {
      double rc = r - ro2 + 1.0; // -1 accounts for zero offset matrix index.
      double r2 = rc * rc;
      for (int c = 0; c < m.cols(); c++) {
         double cc = c - co2 + 1.0;
         double c2 = cc * cc;
         double cur_radius = sqrt((double)(r2 + c2));
         if (cur_radius < radius) {
            // Amplitude of 0 at radius rising to 1 at center.  It's a cone.
            m(r, c) = 1.0 - cur_radius / radius;
         }
      }
   }
}

// Solid disk.
inline void CreateCylinder(Matrix& m, double ro2, double co2, double radius)
{
   m.setZero();
   double pass_rad2 = radius * radius;
   for (int r = 0; r < m.rows(); r++) {
      double rc = r - ro2 + 1.0;;
      double r2 = rc * rc;
      for (int c = 0; c < m.cols(); c++) {
         double cc = c - co2 + 1.0;
         double c2 = cc * cc;
         if ((r2 + c2) < pass_rad2) {

            m(r, c) = 1.0;
         }
      }
   }
}

inline void CreateNormalDistribution(Matrix& m, double ro2, double co2, double std)
{
   const double den = 0.39894;  // 1/sqrt(2 pi)  need more sig digites
   double a = den / std;
   m.setZero();
   for (int r = 0; r < m.rows(); r++) {
      double rc = r - ro2 + 1.0;
      double r2 = rc * rc;
      for (int c = 0; c < m.cols(); c++) {
         double cc = c - co2 + 1.0;
         double c2 = cc * cc;
         double cur_radius = sqrt((double)(r2 + c2));
         double b = cur_radius / std;
         m(r, c) = 10.0 * a * exp(-0.5 * b * b);
      }
   }
}

// Circular ripples around the center.
// REVIEW: radius is not used.
inline void CreateWave(Matrix& m, double ro2, double co2, double radius)
{
   m.setZero();
   for (int r = 0; r < m.rows(); r++) {
      double rc = r - ro2 + 1.0;;
      double r2 = rc * rc;
      for (int c = 0; c < m.cols(); c++) {
         double cc = c - co2 + 1.0;
         double c2 = cc * cc;
         double rad = sqrt(r2 + c2);
         m(r, c) = 0.0001 * sin(6.283185307 * 4.0 * rad / 32.0);
      }
   }
}

//---------------------------------------------------------------------------------
// From SNCVMNIST.

// Ring from radius 3 out to the given radius.
// NOTE: This was called CreateCylinder in SNCVMNIST.  Renamed because the SmartCor
//       CreateCylinder above makes a solid disk.
inline void CreateRing(Matrix& m, double ro2, double co2, double radius)
{
   m.setZero();
   double stop_rad2 = radius * radius;
   double pass_rad2 = 3 * 3;
   for (int r = 0; r < m.rows(); r++) {
      double rc = r - ro2 + 1.0;;
      double r2 = rc * rc;
      for (int c = 0; c < m.cols(); c++) {
         double cc = c - co2 + 1.0;
         double c2 = cc * cc;
         double rad2 = (r2 + c2);
         if ( rad2 < stop_rad2 && rad2 > pass_rad2) {

            m(r, c) = 1.0;
         }
      }
   }
}

// 28x28 ring, radius 5 to 9.  qtr 1 to 4 makes just that quarter, anything else the whole ring.
// REVIEW: scale is not used.
inline Matrix MakeDoughnut(float scale, int qtr)
{
	if (qtr < 1 || qtr > 4) {
		qtr = 0;
	}

	Matrix img(28,28);

	for (int i = 0; i < 28; i++) {
		for (int j = 0; j < 28; j++) {
			int x = i - 14;
			int y = j - 14;
			float ang = atan2f((float)y, (float)x);
			if (ang < 0.0f) { ang += (2.0f * M_PI); }

         bool in = false;
			if (qtr == 1 && (ang >= 0.0f && ang < M_PI_2) ) {
				in = true;
			}
			else if (qtr == 2 && ( ang >= M_PI_2 && ang < M_PI) ) {
				in = true;
			}
			else if (qtr == 3 && (ang >= M_PI && ang < (3.0 * M_PI / 2.0)) ) {
				in = true;
			}
			else if (qtr == 4 && (ang >= (3.0 * M_PI / 2.0) && ang < (2.0 * M_PI )) ) {
				in = true;
			}
         else if (qtr == 0) {
            in = true;
         }

         double p = sqrt(x * x + y * y);
			if( in  && (p>5.0 && p<=9.0) ){
				img(j, i) = 1.0;
			}
			else {
				img(j, i) = 0;
			}
		}
	}

   return img;
}
