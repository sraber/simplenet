#pragma once
// ExperimentalLayers.h : Convolution layers that were tried in SNCVMNIST models.
// No model uses them now.
#include <Layer.h>
#include <fft1.h>
#include <fft2convo.h>
#include <cassert>
#include <map>
#define _USE_MATH_DEFINES
#include <math.h>

// ---------------------------------------------------
// Special layer to remove mean.
//
class RemMeanLayer2D : 
   public iConvoLayer {
public:
   Size InputSize;
   Size KernelSize;
   int KernelPerChannel;
   int Channels;
   // Vector of input matrix.  One per channel.
   vector_of_matrix X;

   // Vector of activation complementary matrix.  There are KernelPerChannel * input channels.
   // The values may be the convolution prior to activation or something else.  The activation
   // objects use the fly-weight pattern and this is the storage for that.
   vector_of_matrix Z;
   unique_ptr<iActive> pActive;

private:
   shared_ptr<iCallBackSink> EvalPreActivationCallBack;
   shared_ptr<iCallBackSink> EvalPostActivationCallBack;
   shared_ptr<iCallBackSink> BackpropCallBack;

   inline void callback(shared_ptr<iCallBackSink> icb, int id)
   {
      if (icb != nullptr) {
         map<string, CBObj> props;   
         props.insert({ "ID", CBObj(id) });
         props.insert({ "X", CBObj(X) });
         props.insert({ "Z", CBObj(Z) });
         EvalPreActivationCallBack->Properties( props );
      }
   }

public:

   RemMeanLayer2D(Size input_size, int input_channels, unique_ptr<iActive> _pActive ) :
      X(input_channels), 
      Z(input_channels),

      pActive(move(_pActive)),
      InputSize(input_size),
      Channels(input_channels)
   {
      pActive->Resize(input_size.rows * input_size.cols); 

      for (Matrix& m : X) { 
         m.resize(input_size.rows, input_size.cols ); 
         m.setZero();
      }

      for (Matrix& m : Z) { m.resize(input_size.rows,input_size.cols); }
   }

   ~RemMeanLayer2D() {}

   vector_of_matrix Eval(const vector_of_matrix& _x) 
   {
      {
         vector_of_matrix::const_iterator _ix = _x.begin();
         vector_of_matrix::iterator ix = X.begin();
         vector_of_matrix::iterator iz = Z.begin();
         for (; ix != X.end(); ++ix, ++_ix, iz++) {
            // Copy from matrix of source (_x) to matrix of target (X).
            *ix = *_ix;
            double avg = ix->array().mean();
            *iz = ix->array() - avg;
         }
      }

      vector_of_matrix vecOut(Z.size());

      callback(EvalPreActivationCallBack, 1);

      for (Matrix& mm : vecOut) { mm.resize(InputSize.rows, InputSize.cols); }
      vector_of_matrix::iterator iz = Z.begin();
      vector_of_matrix::iterator iv = vecOut.begin();
      for (; iz != Z.end(); ++iz, ++iv) {
         Eigen::Map<ColVector> z(iz->data(), iz->size());
         Eigen::Map<ColVector> v(iv->data(), iv->size());
         v = pActive->Eval(z);
      }

      callback(EvalPostActivationCallBack, 2);

      return vecOut;
   }

   // Figure out how many output gradiens there are.  There will be the same or less out going 
   // than in-comming.  Accumulate in-comming gradients into outgoing.
   // There is input_channels*kernel_number in-comming.
   // There are input_channels out-going.
   vector_of_matrix BackProp(vector_of_matrix& child_grad, bool want_backprop_grad = true ) 
   {
      assert(child_grad.size() == Channels);

      // child_grad * Jacobian is stored in m_delta_grad.  The computation is made on
      // a row vector map onto m_delta_grad.
      Matrix m_delta_grad(InputSize.rows, InputSize.cols);
      Eigen::Map<RowVector> rv_delta_grad(m_delta_grad.data(), m_delta_grad.size());

      // Allocate the vector of matrix for the return.
      vector_of_matrix vm_backprop_grad(Channels);

      for (Matrix& mm : vm_backprop_grad) { 
         mm.resize(InputSize.rows, InputSize.cols); 
      }

      int i = 0;
      for (Matrix& mm : child_grad ) {
         Eigen::Map<RowVector> rv_child_grad(mm.data(), mm.size());
         Eigen::Map<ColVector> cv_z(Z[i].data(), Z[i].size());
         rv_delta_grad = rv_child_grad * pActive->Jacobian(cv_z);

         double grad_avg = m_delta_grad.array().mean();
         vm_backprop_grad[i] = m_delta_grad.array() - grad_avg;

         i++;
      }
      callback(BackpropCallBack,3);
      return vm_backprop_grad;
   }

   void Update(double eta) {}

   void Save(shared_ptr<iPutWeights> _pOut) {}

   void SetEvalPreActivationCallBack(shared_ptr<iCallBackSink> icb) {  EvalPreActivationCallBack = icb; }
   void SetEvalPostActivationCallBack(shared_ptr<iCallBackSink> icb) {  EvalPostActivationCallBack = icb; }
   void SetBackpropCallBack(shared_ptr<iCallBackSink> icb) {  BackpropCallBack = icb; }
};

//----------------------------------------------------
// Spectral XForm Layer
//
class poolColSpec : public iConvoLayer {
   shared_ptr<iCallBackSink> EvalPostActivationCallBack;
   shared_ptr<iCallBackSink> BackpropCallBack;
   shared_ptr<iCallBackSink> JacobianCallBack;

   Size InputSize;
   Size OutputSize;
   int Channels;
   // Vector of input matrix.  One per channel.
   vector_of_matrix F;
   vector_of_matrix X;

   // Used for output.
   vector_of_matrix Z;

   // Work.
   Matrix J;
public:
   poolColSpec(Size input_size, int input_channels ) :
      F(input_channels),
      X(input_channels),
      Z(input_channels),
      Channels(input_channels)
   {
      runtime_assert(is_pow_2(input_size.rows))
      // This restriction could be relaxed with the proper provisions.
      runtime_assert( input_size.cols==1 )

      InputSize = input_size;
      OutputSize.rows = input_size.rows >> 1;
      OutputSize.cols = input_size.cols;

      J.resize(InputSize.rows, OutputSize.rows);

      for (Matrix& m : F) { m.resize(input_size.rows, input_size.cols); }
      for (Matrix& m : X) { m.resize(input_size.rows, input_size.cols); }
      for (Matrix& m : Z) { m.resize(OutputSize.rows, OutputSize.cols); }
   }
   ~poolColSpec() {
   }

   void ColSpecPool(Matrix& x, Matrix& out)
   {
      int in_rows = x.rows();
      int out_rows = out.rows();

      // out_rows = in_rows/2
      runtime_assert( out_rows==(in_rows>>1) )
      /*
      // This is ugly.  The Matrix is stored Row major to conform with
      // native C matricies.  If there are multiple columns in the matrix
      // this code wants to do 1D transforms on each column which cuts across
      // the rows.  Hows that work?  Eigen would have to return a copy of the
      // slice to do this correctly.  Yuck!
      for (int col = 0; col < x.cols(); col++) {
         rfftsine(x.col(col).data(), x.cols(), 1);
      }
      */

      // For now enforce 1 column.
      runtime_assert( x.cols()==1 )

      // NOTE: If the above constraint is removed then the
      //       input parameters below need to change.
      rfftsine(x.data(), in_rows, 1);
      x.array() /= (double)out_rows;  // !!!!!          REVIEW:  in_rows or out_rows...    not sure

      // Real valued 1st and last complex pair.
      out(0, 0) = fabs(x(0, 0));
      //out(out_rows - 1, 0) = fabs(x(1, 0));
      //for (int c = 1; c < out_rows - 1; c++) {
      // Ignore Nyquist frequency.
      for (int c = 1; c < out_rows; c++) {
         int p = c << 1;
         double r = x(p, 0);
         double i = x(p + 1, 0);
         out(c, 0) = sqrt(r * r + i * i);
      }

   }

   // The xout parameter is an in/out parameter.
   void BackPool(Matrix& xout, Matrix& f, Matrix& z, const Matrix& dw)
   {
      runtime_assert(xout.cols() == 1);
      runtime_assert(dw.cols() == 1);
      runtime_assert(xout.rows() == InputSize.rows);
      runtime_assert(dw.rows() == OutputSize.rows);
      const double Q = 2.0 * M_PI / InputSize.rows;
      /*
      {
         int r = 0;
         for (int c = 0; c < J.cols(); c++) {
            int k = r; // k the number of input values
            int n = c; // n frequency components
            // double w = Q * k * n; // k is zero so cos(w) is 1.

            J(r, c) = f(2 * n, 0) / (z(n, 0) + std::numeric_limits<double>::min() );
         }
      }
      {
         int r = J.rows() - 1;
         for (int c = 0; c < J.cols(); c++) {
            int k = r; // k the number of input values
            int n = c; // n frequency components
            double w = Q * k * n;

            J(r, c) = f(2 * n, 0) * cos(w) / (z(n, 0) + std::numeric_limits<double>::min() );
         }
      }
      for (int r = 1; r < (J.rows() - 1); r++) {
         for (int c = 0; c < J.cols(); c++) {
            int k = r; // k the number of input values
            int n = c; // n frequency components
            double w = Q * k * n - f(2 * n + 1, 0);

            J(r, c) = f(2 * n, 0) * cos(w) / (z(n,0) + std::numeric_limits<double>::min() );
         }
      }
      */

/*

      {
         int c = 0;
         for (int r = 0; r < J.rows(); r++) {
            int k = r; // k the number of input values
            int n = c; // n frequency components
            // double w = Q * k * n; // n is zero so cos(w) is 1.

            // f uses fft of real function compact packing.  Real valued 1st and last are
            // packed into the 0 and 1 index.
            J(r, c) = 1.0 / InputSize.rows;
         }
      }
    
      {
         int c = J.cols() - 1;
         for (int r = 0; r < J.rows(); r++) {
            int k = r; // k the number of input values
            //int n = c; // n frequency components
            //double w = Q * k * n;

            // f uses fft of real function compact packing.  Real valued 1st and last are
            // packed into the 0 and 1 index.
            J(r, c) = ((k % 2) ? 1.0 : -1.0) / InputSize.rows;
         }
      }
 
      // Ignore Nyquist frequency.
      for (int c = 1; c < J.cols(); c++) {
         for (int r = 0; r < J.rows(); r++) {
            int k = r; // k the number of input values
            int n = c; // n frequency components
            double a = f(2 * n, 0);
            double b = f(2 * n + 1, 0);
            double w = Q * k * n;

            J(r, c) = (a * cos(w) + b * sin(w)) / (InputSize.rows * sqrt(a * a + b * b));  // could replace sqrt with z(n,0)
         }
      }



      xout = J * dw;
      */

      xout(0,0) = std::signbit(f(0, 0)) * dw(0,0);
      xout(1,0) = 0.0;
      for (int n = 1; n < OutputSize.rows; n++) {
         int r = n << 1;
         int i = r + 1;
         double a = f(r, 0);
         double b = f(i, 0);

         xout(r,0) =  a * dw(n,0) / z(n, 0);
         xout(i,0) = -b * dw(n,0) / z(n, 0);
      }

      if (JacobianCallBack != nullptr) {
         map<string, CBObj> props;
         int id = 4;
         props.insert({ "ID", CBObj(id) });
         props.insert({ "J", CBObj(J) });
         JacobianCallBack->Properties(props);
      }

      rfftsine(xout.data(), InputSize.rows, -1);
   }

   vector_of_matrix Eval(const vector_of_matrix& _x)
   {
      assert(_x.size() == Channels);
      for (int c = 0; c < Channels; c++) { 
         F[c] = _x[c];
         X[c] = _x[c];
         // The output Z will contain the 1D spectra.
         ColSpecPool(F[c], Z[c]); 
      }

      if (EvalPostActivationCallBack != nullptr) {
         map<string, CBObj> props;
         int id = 1;
         props.insert({ "ID", CBObj(id) });
         props.insert({ "X", CBObj(_x) });
         props.insert({ "Z", CBObj(Z) });
         EvalPostActivationCallBack->Properties(props);
      }
      return Z;
   }

   vector_of_matrix BackProp(vector_of_matrix& child_grad, bool want_backprop_grad = true)
   {
      for (int c = 0; c < Channels; c++)
      {
         BackPool(X[c], F[c], Z[c], child_grad[c]);
      }
      if (BackpropCallBack != nullptr) {
         map<string, CBObj> props;
         int id = 3;
         props.insert({ "ID", CBObj(id) });
         props.insert({ "G", CBObj(child_grad) });
         props.insert({ "X", CBObj(X) });
         BackpropCallBack->Properties(props);
      }
      return X;
   }
   void Update(double eta)
   {
   }
   void Save(shared_ptr<iPutWeights> _pOut)
   {
   }
   void SetEvalPostActivationCallBack(shared_ptr<iCallBackSink> icb) { EvalPostActivationCallBack = icb; }
   void SetBackpropCallBack(shared_ptr<iCallBackSink> icb) { BackpropCallBack = icb; }
   void SetJacobianCallBack(shared_ptr<iCallBackSink> icb) { JacobianCallBack = icb; }
};
