// SNCVMNIST.cpp : This file contains the 'main' function. Program execution begins and ends there.
//
// Convolutional networks on MNIST.  The models are in the models folder; pick
// one with --model=<name> (see RegisterModels and the list command).
#include <Eigen>
#include <iostream>
#include <iomanip>
#include <MNISTReader.h>
#include <Layer.h>
#include <bmp.h>
#include <chrono>

#include <opencv2/core.hpp>
#include <opencv2/highgui.hpp>
#include <opencv2/imgproc.hpp>

#define _USE_MATH_DEFINES
#include <math.h>
#include <fft2convo.h>
#include <fft1.h>

#include <map>
#include <filesystem>

#include <utility.h>
#ifdef _WIN32
#include <conio.h>
#else
#include <sys/select.h>
#include <unistd.h>
#endif

#include <LogPolar.h>
#include "models/callbacks.h"


// Project folder.  The build sets PROJECT_DIR (Visual Studio: $(ProjectDir) in SNCVMNIST.vcxproj;
// g++/clang: -DPROJECT_DIR='R"(/path/to/SNCVMNIST)"').
// Without it, paths are relative to the working directory.
#ifdef PROJECT_DIR
const std::filesystem::path project_dir = PROJECT_DIR;
#else
const std::filesystem::path project_dir = ".";
#endif

// Weights folder.  Can be changed on the command line.
string path = (project_dir / "weights").string();
// Default MNIST data folder, relative to the project folder.  Can be changed on the command line.
const string default_dataroot = (project_dir / ".." / "data" / "MNIST").string();

// Returns the key pressed, or -1 if none is waiting.
// On Linux and macOS the terminal is line buffered, so type the key and press Enter.
int getch_noblock() {
#ifdef _WIN32
   if (_kbhit())
      return _getch();
   else
      return -1;
#else
   fd_set fds;
   FD_ZERO(&fds);
   FD_SET(STDIN_FILENO, &fds);
   timeval tv = { 0, 0 };
   char c;
   if (select(STDIN_FILENO + 1, &fds, nullptr, nullptr, &tv) > 0 && read(STDIN_FILENO, &c, 1) == 1)
      return c;
   return -1;
#endif
}

// The debug callback sinks (myAveFlattenCallBack, MCB, ...) are in models/callbacks.h.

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

//----------------------------------------------------

double MultiplyBlock1( Matrix& m, int mr, int mc, Matrix& h, int hr, int hc, int size_r, int size_c )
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



class GradOutput
{
   ofstream owf;
public:
   GradOutput(string name) : owf(path + "/"  + name + ".csv", ios::trunc){}
   GradOutput() {}
   void Init(string name) {
      owf.open(path + "/" + name + ".csv", ios::trunc);
   }
   void Write(RowVector& g)
   {
      assert(owf.is_open());
      owf << g.blueNorm() << endl;
   }
   void Write(ColVector& g)
   {
      assert(owf.is_open());
      owf << g.blueNorm() << endl;
   }
   void Write(vector_of_matrix& vg)
   {
      assert(owf.is_open());

      for (int i = 0; i < vg.size();i++) {
         owf << vg[i].blueNorm();
         if (i < vg.size() - 1) {
            owf << ",";
         }
      }
      owf << endl;
   }
};

void ScalePerLeNet98(double* pdata, int size)
{
   // According to LeCun's 1998 paper, map the extrema of the image
   // to the range -0.1 to 1.175.
   const double y1 = -0.1;
   const double y2 = 1.175;
   double x2 = 0.0;
   double x1 = 0.0;
   double* pd = pdata;
   double* pde = pd + size;
   for (; pd < pde; pd++) {
      if (x2 < *pd) { x2 = *pd; }
      if (x1 > * pd) { x1 = *pd; }
   }

   double m = (y2 - y1) / (x2 - x1);
   double b = y1 - m * x1;

   for (pd = pdata; pd < pde; pd++) {
      *pd = *pd * m + b;
   }
}



void TrasformMNISTtoMatrix(Matrix& m, ColVector& x)
{
   int i = 0;
   for (int r = 27; r >= 0; r--) {
      for (int c = 0; c < 28; c++) {
         m(r, c) = x(i);
         i++;
      }
   }
}

int GetLabel(ColVector& lv)
{
   for (int i = 0; i < 10; i++) {
      if (lv(i) > 0.5) {
         return i;
      }
   }
   assert(false);
   return 0;
}

//---------------------------------------------------------------------------------
// Big Kernel Method code removed.  See an earlier version of this file (before
// the model factory change, issues #12 and #13) to review that code.
// The LeNet5, LPSpec and TestSpec models were removed at the same time.
//---------------------------------------------------------------------------------

//---------------------------------------------------------------------------------
//                         Models
//
// Each model lives in its own header in the models folder and implements
// iModelFactory (models/iModelFactory.h).  To add a model, write its header,
// include it here, and add one Register line to RegisterModels.
// Pick a model on the command line with --model=<name>.
//
#include "models/LeNet5A.h"
#include "models/LPModel.h"

std::map<string, shared_ptr<iModelFactory>> Models;
void Register(shared_ptr<iModelFactory> f) { Models[f->Name()] = f; }

void RegisterModels()
{
   Register(make_shared<LeNet5AModel>());
   Register(make_shared<LPModel>("LP2", "LP2/LP2C1", 2, 16,
               []() -> unique_ptr<iActive> { return make_unique<actSigmoid>(); }, true));
   Register(make_shared<LPModel>("LP3", "LP3/LP3C1", 3, 32,
               []() -> unique_ptr<iActive> { return make_unique<actLeakyReLU>(0.01); }));
}

// The model used when --model is not given on the command line.
string model_key = "LeNet5A";

iModelFactory& GetModel()
{
   auto it = Models.find(model_key);
   if (it == Models.end()) {
      throw runtime_error("Unknown model: " + model_key + ".  Use the list command to see the models.");
   }
   return *it->second;
}

void ListModels()
{
   cout << "Models (--model=<name>):" << endl;
   for (auto& m : Models) {
      ModelConfig c = m.second->Config();
      cout << "   " << m.first << (m.first == model_key ? " (default)" : "")
           << "\tinput: " << (c.input == InputFormat::LogPolar ? "log-polar " : "Cartesian ") << c.rows << "x" << c.cols
           << "\tcorrelation: " << (c.method == CorrMethod::FFT ? "FFT" : "discrete")
           << (c.type == CorrType::CyclicY ? ", cyclic Y" : ", flat")
           << "\tweights: " << m.second->FileName() << endl;
   }
}

// Prints the active model and options.
void PrintModelInfo(iModelFactory& M)
{
   ModelConfig c = M.Config();
   cout << "Model: " << M.Name() << "  (weights: " << M.FileName() << ")" << endl;
   cout << "Input: " << (c.input == InputFormat::LogPolar ? "log-polar " : "Cartesian ") << c.rows << "x" << c.cols << endl;
   cout << "Correlation: " << (c.method == CorrMethod::FFT ? "FFT" : "discrete")
        << (c.type == CorrType::CyclicY ? ", cyclic in the row (Y) direction" : ", flat") << endl;
}

//---------------------------------------------------------------------------------
// Turns an MNIST sample into the network input, according to the model's
// input format.  Used by every function that feeds the network.
class InputPreparer
{
   ModelConfig cfg;
   LogPolarSupportMatrix lpsm;
   Matrix temp;
public:
   InputPreparer(const ModelConfig& _cfg) : cfg(_cfg), temp(28, 28)
   {
      if (cfg.input == InputFormat::LogPolar) {
         lpsm = PrecomputeLogPolarSupportMatrix(28, 28, cfg.rows, cfg.cols);
      }
      else {
         runtime_assert(cfg.rows == 28 && cfg.cols == 28);
      }
   }
   // The 28x28 image, scaled to [0,1].
   const Matrix& Cartesian(ColVector& x)
   {
      TrasformMNISTtoMatrix(temp, x);
      ScaleToOne(temp.data(), (int)(temp.rows() * temp.cols()));
      return temp;
   }
   void Prepare(ColVector& x, Matrix& out)
   {
      Cartesian(x);
      if (cfg.input == InputFormat::LogPolar) {
         out.resize(cfg.rows, cfg.cols);
         ConvertToLogPolar(temp, out, lpsm);
      }
      else {
         out = temp;
      }
   }
};

//---------------------------------------------------------------------------------
// DAG list helpers.

// Forward pass.  Returns the network output.  The loss is in M.Loss().
ColVector Forward(iModelFactory& M, dag_list& L, const Matrix& in, const ColVector& y)
{
   DAGContext& C = M.Context();
   C.Reset();
   C.m[0] = in;
   M.Label() = y;
   for (auto& d : L) { d->Eval(); }
   return C.v;
}

// Backward pass.  Call after Forward.
void Backward(dag_list& L)
{
   for (auto it = L.rbegin(); it != L.rend(); ++it) { (*it)->BackProp(); }
}

void UpdateAll(dag_list& L, double eta)
{
   for (auto& d : L) { d->Update(eta); }
}

void StashAll(dag_list& L)
{
   for (auto& d : L) { d->StashWeights(); }
}

void ApplyStashAll(dag_list& L)
{
   for (auto& d : L) { d->ApplyStash(); }
}

// Returns the nth layer of type T in the list (FilterLayer2D, Layer, ...),
// or null.  If pid is given it gets the DAG ID of that layer.
template<class T>
shared_ptr<T> FindLayer(dag_list& L, int nth = 0, int* pid = nullptr)
{
   for (auto& d : L) {
      shared_ptr<T> p;
      if (auto c = dynamic_pointer_cast<DAGConvoLayer>(d)) { p = dynamic_pointer_cast<T>(c->GetLayer()); }
      else if (auto f = dynamic_pointer_cast<DAGFlatten>(d)) { p = dynamic_pointer_cast<T>(f->GetLayer()); }
      else if (auto l = dynamic_pointer_cast<DAGLayer>(d)) { p = dynamic_pointer_cast<T>(l->GetLayer()); }
      if (p && nth-- == 0) {
         if (pid) { *pid = d->GetID(); }
         return p;
      }
   }
   return nullptr;
}

template<class T>
void SaveLayer(iModelFactory& M, shared_ptr<T> pl, int id)
{
   string name = M.FileName() + "." + to_string(id);
   pl->Save(make_shared<OWeightsCSVFile>(path, name));
   pl->Save(make_shared<OMultiWeightsBMP>(path, name));
   pl->Save(make_shared<IOWeightsBinaryFile>(path, name));
}

void SaveModelWeights(iModelFactory& M, dag_list& L)
{
   for (auto& d : L) {
      string name = M.FileName() + "." + to_string(d->GetID());
      d->Save(make_shared<OWeightsCSVFile>(path, name));
      d->Save(make_shared<OMultiWeightsBMP>(path, name));
      d->Save(make_shared<IOWeightsBinaryFile>(path, name));
   }
}

void MakeBiasErrorFunction( string outroot, string dataroot )
{
   ofstream owf(outroot + ".0.csv", ios::trunc);
   ofstream odwf(outroot + ".0.dB.csv", ios::trunc);

   assert(owf.is_open());
   assert(odwf.is_open());

   ColVector w0(1000);
   w0.setLinSpaced( -0.2 , 1.2 );

   ColVector f(1000);
   ColVector df(1000);
   MNISTReader reader(  dataroot + "/train/train-images-idx3-ubyte",
                        dataroot + "/train/train-labels-idx1-ubyte");

   iModelFactory& M = GetModel();
   dag_list L = M.Build(false, path);
   InputPreparer prep(M.Config());

   Matrix data;

   MNISTReader::MNIST_list dl = reader.read_batch(10);

   int n = 0;
   const int kn = 0;

   ColVector Y;
   Y = dl[n].y;
   prep.Prepare(dl[n].x, data);

   // NOTE: This is a blind downcast to FilterLayer2D.  We only do this in testing.
   //       The result of the downcast could be tested for null.
   auto ipcl = FindLayer<FilterLayer2D>(L);
   runtime_assert(ipcl);

   for (int i = 0; i < 1000; ++i) {
      ipcl->B[kn] = w0[i];
      Forward(M, L, data, Y);
      f(i) = M.Loss();

      // REVIEW: Optomizer was put into Layer, this might change how this test works.
      Backward(L);
      df(i) = ipcl->dB[kn];
   }

   // octave file format
   const static Eigen::IOFormat OctaveFmt(6, 0, ", ", "\n", "", "", "", "");
   owf << f.format(OctaveFmt);
   owf.close();
   odwf << df.format(OctaveFmt);
   odwf.close();
}

// REVIEW: Optomizer breaks this test.  Need to figure out how to fix it.
void TestGradComp(string dataroot)
{
   iModelFactory& M = GetModel();
   dag_list L = M.Build(false, path);
   const ModelConfig cfg = M.Config();

   Matrix data;
   ColVector Y(10);
   Y.setZero();
   Y[5] = 1.0;
   data.resize(cfg.rows, cfg.cols);
   data.setRandom();

   // NOTE: This is a blind downcast to FilterLayer2D.  Normally is will resolve to a FilterLayer2D object because
   //       we are working with the top layer.  The assert will make sure the downcast is valid.
   shared_ptr<FilterLayer2D> ipcl = FindLayer<FilterLayer2D>(L);
   runtime_assert(ipcl);
   int kpc = (int)ipcl->W.size();
   int ksr = ipcl->KernelSize.rows;
   int ksc = ipcl->KernelSize.cols;

   Matrix dif(ksr, ksc);

   for (int kn = 0; kn < kpc; kn++) {
      dif.setZero();
      for (int r = 0; r < ksr; r++) {
         cout << ".";
         for (int c = 0; c < ksc; c++) {
            double f1, f2;
            double eta = 1.0e-5;

            double w1 = ipcl->W[kn](r, c);
            //----- Eval ------
            ipcl->W[kn](r, c) = w1 - eta;
            Forward(M, L, data, Y);
            f1 = M.Loss();

            ipcl->W[kn](r, c) = w1 + eta;
            Forward(M, L, data, Y);
            f2 = M.Loss();

            ipcl->W[kn](r, c) = w1;
            Forward(M, L, data, Y);
            Backward(L);

            // double grad1 = pOptomizer-> ??  kn](r, c);
            //-------------------------

            double grad = (f2 - f1) / (2.0 * eta);

            //cout << f1 << ", " << grad1 << ", " << grad << ", " << abs(grad - grad1) << endl;

            // dif(r, c) = abs(grad - grad1);
         }
      }

      OMultiWeightsBMP lpbmp(path, "et");
      OWeightsCSVFile lpcsv(path, "et");
      lpbmp.Write(dif, 0);
      lpcsv.Write(dif, 0);

      cout << "\ndW[" << kn << "] Max error: " << dif.maxCoeff() << endl;// << dif << endl;


      if (!ipcl->NoBias) {
         // Test the bias value.
         double f1, f2;
         double eta = 1.0e-5;

         double b = ipcl->B[kn];
         //----- Eval ------
         ipcl->B[kn] = b - eta;
         Forward(M, L, data, Y);
         f1 = M.Loss();

         ipcl->B[kn] = b + eta;
         Forward(M, L, data, Y);
         f2 = M.Loss();

         ipcl->B[kn] = b;
         Forward(M, L, data, Y);
         Backward(L);

         double grad1 = ipcl->dB[kn];
         //-------------------------

         double grad = (f2 - f1) / (2.0 * eta);
         double b_dif = abs(grad - grad1);
         cout << "dB[" << kn << "] = " << grad1 << " Estimate: " << grad << " Error: " << b_dif << endl;
      }
   }

   cout << "enter a key and press Enter" << endl;
   char c;
   cin >> c;
}

// Gaussian kernel used by FilterTop and FilterFC.
Matrix MakeGaussianKernel(int ksr, int ksc, double sig)
{
   double r_c = ((double)ksr) / 2.0;
   double c_c = ((double)ksr) / 2.0;

   double norm = 1.0 / (2.0 * M_PI * sig);

   Matrix h(ksr, ksc);
   for (int r = 0; r < ksr; r++) {
      for (int c = 0; c < ksc; c++) {
         double rr = r - r_c;
         double cc = c - c_c;
         //double e = std::pow(rr * rr + cc * cc, 2.0) / (2.0 * sig);
         double e = (rr * rr + cc * cc) / (2.0 * sig);
         h(r, c) = norm * std::exp(-e);
      }
   }
   return h;
}

void FilterTop(double sig)
{
   iModelFactory& M = GetModel();
   dag_list L = M.Build(true, path);

   // The first FilterLayer2D (the top layer).
   int cid = 0;
   shared_ptr<FilterLayer2D> ipcl = FindLayer<FilterLayer2D>(L, 0, &cid);
   runtime_assert(ipcl);
   int kpc = (int)ipcl->W.size();
   int ksr = ipcl->KernelSize.rows;
   int ksc = ipcl->KernelSize.cols;

   Matrix h = MakeGaussianKernel(ksr, ksc, sig);

   for (int kn = 0; kn < kpc; kn++) {
      Matrix fw(ksr, ksc);
      LinearCorrelate3(ipcl->W[kn], h, fw);
      ipcl->W[kn] = fw;
    }

   SaveLayer(M, ipcl, cid);

   // The first fully connected layer.
   int lid = 0;
   shared_ptr<Layer> pl0 = FindLayer<Layer>(L, 0, &lid);
   runtime_assert(pl0);
   int l0rows = pl0->W.rows();
   int l0cols = pl0->W.cols();

   Matrix l0(l0rows, l0cols-1);
   Matrix fl0(l0rows, l0cols-1);
   l0 = pl0->W.block(0, 0, l0rows, l0cols - 1);
   LinearCorrelate3(l0, h, fl0);
   pl0->W.block(0, 0, l0rows, l0cols - 1) = fl0;

   SaveLayer(M, pl0, lid);

   cout << "enter a key and press Enter" << endl;
   char c;
   cin >> c;
}

// Filter the FC matrix.
// REVIEW: not complete.
// The dims are pow of 2 but the bias column makes it non pow 2
// so need to do a bit of work to seperate.
void FilterFC(double sig)
{
   iModelFactory& M = GetModel();
   dag_list L = M.Build(true, path);

   int cid = 0;
   shared_ptr<FilterLayer2D> ipcl = FindLayer<FilterLayer2D>(L, 0, &cid);
   runtime_assert(ipcl);
   int kpc = (int)ipcl->W.size();
   int ksr = ipcl->KernelSize.rows;
   int ksc = ipcl->KernelSize.cols;

   Matrix h = MakeGaussianKernel(ksr, ksc, sig);

   for (int kn = 0; kn < kpc; kn++) {
      Matrix fw(ksr, ksc);
      LinearCorrelate3(ipcl->W[kn], h, fw);
      ipcl->W[kn] = fw;
    }

   SaveLayer(M, ipcl, cid);

   cout << "enter a key and press Enter" << endl;
   char c;
   cin >> c;
}

// Grows the LP1C model (4 kernels) into LP1C1 (5 kernels) by copying weights.
void NetGrowthExp()
{
   // Log-polar input size used by the LP models.
   const int lp_rows = 32;
   const int lp_cols = 32;
   clSize size_in(lp_rows, lp_cols);
   clSize size_out(lp_rows, 4);
   clSize size_kern(lp_rows, lp_cols);

   // NOTE: !!! this is the thing that changes. !!!!!
   int kern_per_chn = 4;
   
   int chn_in = 1;
   int chn_out = kern_per_chn * chn_in;

   string local_model_name = "LP1C/LP1C";
   FilterLayer2D src(size_in, chn_in, size_out, size_kern, kern_per_chn,
      make_unique<actReLU>(),
      dynamic_pointer_cast<iGetWeights>(make_shared<IOWeightsBinaryFile>(path, local_model_name + "." + to_string(1))), make_shared<optoAverage>(),
      true);

   int len_in = (lp_rows>>1) * kern_per_chn;
   int src_len_in = len_in;
   int len_out = 32;
   Layer lsrc(len_in, len_out, make_unique<actLeakyReLU>(0.01), 
                           dynamic_pointer_cast<iGetWeights>( make_shared<IOWeightsBinaryFile>(path, local_model_name + "." + to_string(4)) ) );

   // NOTE: !!! this is the thing that changes. !!!!!
   kern_per_chn = 5;
   
   chn_in = 1;
   chn_out = kern_per_chn * chn_in;

   local_model_name = "LP1C1/LP1C1";
   FilterLayer2D tar(size_in, chn_in, size_out, size_kern, kern_per_chn,
      make_unique<actReLU>(),
      dynamic_pointer_cast<iGetWeights>(make_shared<IOWeightsBinaryFile>(path, local_model_name + "." + to_string(1))), make_shared<optoAverage>(),
      true);

   len_in = (lp_rows>>1) * kern_per_chn;
   len_out = 32;
   Layer ltar(len_in, len_out, make_unique<actLeakyReLU>(0.01), 
                           dynamic_pointer_cast<iGetWeights>( make_shared<IOWeightsBinaryFile>(path, local_model_name + "." + to_string(4)) ) );

   tar.W[0] = src.W[0];
   tar.W[1] = src.W[1];
   tar.W[2] = src.W[2];
   tar.W[3] = src.W[3];

   ltar.W.block(0, 0, len_out, src_len_in) = lsrc.W.block(0, 0, len_out, src_len_in);
   int half_col = lp_rows >> 2;
   ltar.W.block(0, src_len_in,len_out,half_col) = -ltar.W.block(0, src_len_in+half_col,len_out,half_col);

   // This copies the bias vector from the source to the target.
   ltar.W.col(len_in) = lsrc.W.col(src_len_in);

   tar.Save(make_shared<OWeightsCSVFile>(path, local_model_name + "." + to_string(1) ));
   tar.Save(make_shared<OMultiWeightsBMP>(path, local_model_name + "." + to_string(1) ));
   tar.Save(make_shared<IOWeightsBinaryFile>(path, local_model_name + "." + to_string(1) ));

   ltar.Save(make_shared<OWeightsCSVFile>(path, local_model_name + "." + to_string(4) ));
   ltar.Save(make_shared<OMultiWeightsBMP>(path, local_model_name + "." + to_string(4) ));
   ltar.Save(make_shared<IOWeightsBinaryFile>(path, local_model_name + "." + to_string(4) ));


}

// Saves a model with random weights, reads it back, and compares the weights
// of every FilterLayer2D and Layer.
void TestSave()
{
   iModelFactory& M = GetModel();
   // Initialize the model to random values.
   dag_list list1 = M.Build(false, path);

   //----------- save ----------------------------------------
   SaveModelWeights(M, list1);
   //---------------------------------------------------------

   dag_list list2 = M.Build(true, path);

   for (int i = 0; ; i++) {
      int id = 0;
      auto ipc0 = FindLayer<FilterLayer2D>(list2, i, &id);
      auto ipc1 = FindLayer<FilterLayer2D>(list1, i);
      if (!ipc0 || !ipc1) { break; }
      cout << "Convo Layer: " << id << endl;
      for (int k = 0; k < (int)ipc1->W.size(); k++) {
         Matrix kdif = (ipc0->W[k] - ipc1->W[k]).cwiseAbs();
         cout << "W[" << k << "] diff: " << kdif.maxCoeff() << endl;
      }
   }
   for (int i = 0; ; i++) {
      int id = 0;
      auto pl0 = FindLayer<Layer>(list2, i, &id);
      auto pl1 = FindLayer<Layer>(list1, i);
      if (!pl0 || !pl1) { break; }
      cout << "Layer: " << id << endl;
      Matrix l1dif = (pl0->W - pl1->W).cwiseAbs();
      cout << "W diff: " << l1dif.maxCoeff() << endl;
   }
}

void CreateCylinder(Matrix& m, double ro2, double co2, double radius)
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

Matrix MakeDoughnut(float scale, int qtr)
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

Matrix ReadImage(string name)
{
   cv::Mat image = imread(path + "/" + name, cv::IMREAD_GRAYSCALE );
   Matrix out(image.rows, image.cols);
   //imshow("resize", image);
   //char c = cv::waitKey(0);
   for (int r = 0; r < image.rows; r++) {
      for (int c = 0; c < image.cols; c++) {
         out(r, c) = image.at<unsigned char>(image.rows - r - 1, c);
      }
   }
   return out;
}

void MakeCorrelations(string dataroot, int label)
{
   /*
   const double da = 2.0 * M_PI / (double)28;
   for (int i = 0; i < 28; i++) {
      double a = (double)i * da;
      double x = cos(a);
      double y = sin(a);
      double aa = atan2(y, x);
      if (aa < 0) {
         aa = 2.0 * M_PI + aa;
      }
      cout << x << " , " << y << " | " << a << " , " << aa << endl;
   }
   exit(0);
   */

   //InitModel(true);

   MNISTReader reader(dataroot + "/train/train-images-idx3-ubyte",
                     dataroot + "/train/train-labels-idx1-ubyte");
   MNISTReader::MNIST_list dl = reader.read_batch(1000);

   Matrix origional(28, 28);
   Matrix m(32, 32);  // Log-polar size used by the LP models.
   LogPolarSupportMatrixCenter lpsmc;
   LogPolarSupportMatrix lpsm = PrecomputeLogPolarSupportMatrix(origional.rows(), origional.cols(), m.rows(), m.cols(), &lpsmc );
   MNISTReader::MNIST_list::iterator idl = dl.begin();

   //int k = 0;
   for (int k = 0; k < 10; k++) {

      for (; idl != dl.end(); idl++) {
         MNISTReader::MNIST_Pair& mp = *idl;
         if (GetLabel(mp.y) == label) {
            TrasformMNISTtoMatrix(origional, mp.x);
            ScaleToOne(origional.data(), (int)(origional.rows() * origional.cols()));
            ConvertToLogPolar(origional, m, lpsm);
            idl++;
            break;
         }
      }


      //origional = MakeDoughnut(0.0, label);
      //ConvertToLogPolar(origional, m, lpsm);

      OMultiWeightsBMP lpbmp(path, to_string(label) + "_LP");
      OWeightsCSVFile lpcsv(path, to_string(label) + "_LP");
      lpbmp.Write(m, k);
      lpcsv.Write(m, k);


      /*
      Matrix o(28,28);
      LinearCorrelate3(m, m, o);
      OWeightsCSVFile of(path, "autocor_" + to_string(label));
      of.Write(o, 0);
      */

      Matrix o(28, 28);
      ConvertLogPolarToCart(m, o, lpsmc);
      OMultiWeightsBMP of(path, "LP_recover_resize" + to_string(label));
      of.Write(o, k);
      OMultiWeightsBMP oo(path, to_string(label) +  "_orig");
      oo.Write(origional, k);
   }
   /*
   // Shift columns of m to the left.
   m.block(0, 0, m.rows(), m.cols()-3) = m.block(0, 3, m.rows(), m.cols() - 3);
   m.col(m.cols() - 1).setZero();
   m.col(m.cols() - 2).setZero();
   m.col(m.cols() - 3).setZero();
   OMultiWeightsBMP lpos(path, "LPS_" + to_string(label));
   lpos.Write(m, 0);
   ConvertLogPolarToCart(m, o, 14, 14, 13);
   OMultiWeightsBMP ofs(path, "LP_recover_shift" + to_string(label));
   ofs.Write(o, 0);
   */
   
   /*
   shared_ptr<FilterLayer2D> ipcl = dynamic_pointer_cast<FilterLayer2D>(ConvoLayerList[0]);
   assert(ipcl);
   int kpc = (int)ipcl->W.size();
   int ks = ipcl->KernelSize.rows;
   assert( ks == ipcl->KernelSize.cols);

   Matrix dif(ks, ks);

   //Matrix o(ipcl->OutputSize.rows, ipcl->OutputSize.cols);
   Matrix o(28,28);
   
   OWeightsCSVFile of(path, "cor_" + to_string(label));
   
   for (int kn = 0; kn < kpc; kn++) {
      LinearCorrelate3(m, ipcl->W[kn], o);
      of.Write(o, kn);
   }
   */

}

class MatrixManipulator
{
   // Set N=0 and M=1 to produce just the origional.
   // 
   // The number of shifts plus the origional.  This number
   // can only be changed in conjunction with work on the shift method.
   const int N = 1;
   //const int N = 5;  
   // The number of rotations plus zero rotation.
   // This number should be odd.
   const int M = 1;
   //const int M = 3;
   // How much to shift the image left or right.
   const int SHIFT = 1;
   const int LpRows;
   const int LpCols;
   int S;
   int A;
   int C;
   Matrix Base;
   Matrix ShiftState;
   Matrix LPState;
   LogPolarSupportMatrix lpsm;
public:
   MatrixManipulator(Matrix m, int lprows, int lpcols) : 
         Base(m), 
         LPState(lprows,lpcols), 
         LpRows(lprows), 
         LpCols(lpcols), 
         S(0), 
         A(0),
         C(0)
   {
      ShiftState.resize(Base.rows(), Base.cols());
      lpsm = PrecomputeLogPolarSupportMatrix(28, 28, lprows, lpcols);
      begin();
   }

   bool isDone()
   {
      //return (S == N && A == M);
      //return (S == N );
      return C == 1;
   }

   void begin()
   {
      A = 0;
      S = 0;
      shift();
      computeLP();
      prerotate(M);
   }

   void next()
   {
      C++;
      if (S==0 && A < M) {
      //if (A < M) {
         rotate();
         A++;
      }
      else {
         A = 0;
         shift();
         computeLP();
         // Uncomment if you want to rotate every shift.
         //prerotate(M);
         S++;
      }
   }

   const Matrix& get() {
      return LPState;
   }

private:
   void shift()
   {
      const int rows = Base.rows();
      const int cols = Base.cols();
      const int r2 = rows - SHIFT;
      const int c2 = cols - SHIFT;
      ShiftState.setZero();
      switch (S) {
         case 0:
            ShiftState = Base;
            break;
         case 1:
            ShiftState.block(0, 0, r2, c2) = Base.block(SHIFT, SHIFT, r2, c2);
            break;
         case 2:
            ShiftState.block(SHIFT, 0, r2, c2) = Base.block(0, SHIFT, r2, c2);
            break;
         case 3:
            ShiftState.block(0, SHIFT, r2, c2) = Base.block(SHIFT, 0, r2, c2);
            break;
         case 4:
            ShiftState.block(SHIFT, SHIFT, r2, c2) = Base.block(0, 0, r2, c2);
            break;
         default:
            cout << "Something wrong." << endl;
            exit(0);
      }

      //MakeMatrixImage(path + "/shift_trace.bmp", ShiftState);
   }

   void computeLP()
   {
      ConvertToLogPolar(ShiftState, LPState, lpsm);
   }

   // m should be odd.
   void prerotate(int m)
   {
      // bottom to top
      int mrows = m >> 1;
      if (mrows > 0) {
         Matrix temp = LPState.block(0, 0, mrows, LpCols);
         // Shift the matrix down.
         LPState.block(0, 0, LpRows - mrows, LpCols) = LPState.block(mrows, 0, LpRows - mrows, LpCols);
         LPState.block(LpRows - mrows, 0, mrows, LpCols) = temp;
      }
   }

   void rotate()
   {
      // Rotate top to bottom.
      RowVector row(LpCols);
      // Save the top
      row = LPState.row(LpRows - 1);
      // Shift the matrix up.
      Matrix temp;
      temp = LPState.block(0, 0, LpRows - 1, LpCols);
      LPState.block(1, 0, LpRows - 1, LpCols) = temp;
      // Put the top at the bottom
      LPState.row(0) = row;
   }
};

// Training settings that are not part of a model.
struct TrainConfig {
   int reader_batch = 1000;  // Samples read from MNIST at a time.  Should divide into 60K.
   int batch = 100;          // Random samples drawn per block.  Should divide evenly into reader_batch.
   int batch_loop = 11;      // Blocks per reader_batch.
   // true: update the weights after every sample (was the SGD define).
   // false: update once per block of batch samples.
   bool per_sample_update = true;
};

// Runs every sample of the reader through the network and counts the
// correct and incorrect answers in stat_class.
void Evaluate(iModelFactory& M, dag_list& L, InputPreparer& prep, MNISTReader& reader, ClassifierStats& stat_class)
{
   Matrix in;
   while (reader.read_next()) {
      ColVector X = reader.data();
      ColVector Y = reader.label();
      prep.Prepare(X, in);
      ColVector cv = Forward(M, L, in, Y);
      stat_class.Eval(cv, Y);
   }
}

void Train(int nloop, string dataroot, double eta, int load)
{
   TrainConfig tc;
   iModelFactory& M = GetModel();

   cout << dataroot << endl;
   PrintModelInfo(M);
   if (tc.per_sample_update) {
      cout << "Weights are updated after every sample." << endl;
   }
   else {
      cout << "Weights are updated once per batch of " << tc.batch << " samples." << endl;
   }

   {
      char s;
      cout << "hit a key to continue";
      cin >> s;
   }

   MNISTReader reader(dataroot + "/train/train-images-idx3-ubyte",
                      dataroot + "/train/train-labels-idx1-ubyte");

   dag_list L = M.Build(load > 0, path);
   InputPreparer prep(M.Config());

   StashAll(L);

   ErrorOutput err_out(path, M.FileName());
   ClassifierStats stat_class;

   std::random_device rd;     // only used once to initialise (seed) engine
   std::mt19937 rng(rd());    // random-number engine used (Mersenne-Twister in this case)
   std::uniform_int_distribution<int> uni(0, tc.reader_batch - 1); // guaranteed unbiased

   Matrix in;
   double e = 0;
   int avg_n;
   for (int loop = 0; loop < nloop; loop++) {
      MNISTReader::MNIST_list dl = reader.read_batch(tc.reader_batch);
      for (int bl = 0; bl < tc.batch_loop; bl++) {
         //--------------------------------------------------------
         // Stash once per batch.  This is to try
         // to be many ittereations away from where
         // the solution may blow up.
         // 
         // REVIEW: There are some faults in this plan.  I suppose
         //         if the solution blows up early in the batch then there
         //         is not a good recording of a stable state.
         //         One good thing is that the value of eta is adjusted outside of
         //         this loop.
         //
         StashAll(L);
         //----------------------------------------------------------
         e = 0;
         avg_n = 1;
         for (int b = 0; b < tc.batch; b++) {
            int n = uni(rng); // Select a random entry out of the batch.
            myAveFlattenCallBack::label = GetLabel(dl[n].y);

            prep.Prepare(dl[n].x, in);
            ColVector cv = Forward(M, L, in, dl[n].y);
            stat_class.Eval(cv, dl[n].y);

            double le = M.Loss();
            if (isnan(le)) {
               ApplyStashAll(L);
               eta /= 10.0;
               if (eta <= numeric_limits<double>::epsilon()) {
                  cout << "eta limit reached.  Jumping out of training loop." << endl;
                  goto TESTJMP;
               }
               cout << "eta reset: " << eta << endl;
               continue;
            }
            // NOTE: The reset will just pick up in the middile  of the batch.

            double a = 1.0 / (double)(avg_n);
            avg_n++;
            double d = 1.0 - a;
            e = a * le + d * e;

            Backward(L);

            if (tc.per_sample_update) {
               UpdateAll(L, eta);
            }
         }

         if (!tc.per_sample_update) {
            UpdateAll(L, eta);
         }

         err_out.Write(stat_class.Correct);
         cout << "count: " << loop << "\terror:" << left << setw(9) << std::setprecision(4) << e << "\tcorrect: " << stat_class.Correct << "\tincorrect: " << stat_class.Incorrect << endl;
         stat_class.Reset();

         char c = getch_noblock();
         if (c == 'x' || c == 'X') {
            goto TESTJMP;
         }
      }
      // This is %10 down per epoc.
      //const double dec_per_loop = 1.0 - (0.1 / 60.0);
      //eta *= dec_per_loop;
      // The idea is to keep pushing the step larger by %10 per epoc.
      // When the step inevidebly gets too large it will be knocked back
      // an order of magnitude.
      //const double inc_per_loop = 1.0 + (0.1 / 60.0);
      //eta *= inc_per_loop;
      cout << "eta: " << eta << endl;
   }

   TESTJMP:

   {
      MNISTReader reader1(dataroot + "/test/t10k-images-idx3-ubyte",
                          dataroot + "/test/t10k-labels-idx1-ubyte");
      stat_class.Reset();
      Evaluate(M, L, prep, reader1, stat_class);
   }

   std::cout << " correct/incorrect " << stat_class.Correct << " , " << stat_class.Incorrect << endl;
   std::cout << "Save? y/n:  ";
   char c;
   std::cin >> c;
   if (c == 'y') {
      SaveModelWeights(M, L);
   }
}

// Collects the training samples the model gets wrong into ml.
void OutputIncorrects(string dataroot, MNISTReader::MNIST_list& ml)
{
   iModelFactory& M = GetModel();
   dag_list L = M.Build(true, path);
   InputPreparer prep(M.Config());

   cout << "Getting data from: " << dataroot << endl;
   MNISTReader reader(dataroot + "/train/train-images-idx3-ubyte",
                      dataroot + "/train/train-labels-idx1-ubyte");

   ClassifierStats stat_class;

   ColVector X;
   ColVector Y;
   Matrix in;

   while (reader.read_next()) {
      X = reader.data();
      Y = reader.label();
      prep.Prepare(X, in);
      ColVector cv = Forward(M, L, in, Y);

      if (!stat_class.Eval(cv, Y)) {
         ml.emplace_back(MNISTReader::MNIST_Pair(X, Y));
      }
   }
   std::cout << " correct/incorrect " << stat_class.Correct << " , " << stat_class.Incorrect << endl;
}

// Writes the network outputs of the first 10 correct and 10 incorrect
// samples of one label to correct_<label>.csv and incorrect_<label>.csv.
void OutputIncorrects1(string dataroot)
{
   iModelFactory& M = GetModel();
   dag_list L = M.Build(true, path);
   InputPreparer prep(M.Config());

   int label = 2;
   Matrix correct(10, 10);
   Matrix incorrect(10, 10);

   cout << "Getting data from: " << dataroot << endl;
   MNISTReader reader(dataroot + "/train/train-images-idx3-ubyte",
                      dataroot + "/train/train-labels-idx1-ubyte");

   ClassifierStats stat_class;

   ColVector X;
   ColVector Y;
   Matrix in;

   int cc = 0;
   int ic = 0;

   while (reader.read_next()) {
      X = reader.data();
      Y = reader.label();
      if (GetLabel(Y) != label) {
         continue;
      }
      prep.Prepare(X, in);
      ColVector cv = Forward(M, L, in, Y);

      if (stat_class.Eval(cv, Y)) {
         if (cc < 10) {
            correct.col(cc) = cv;
            cc++;
         }
      }
      else {
         if (ic < 10) {
            incorrect.col(ic) = cv;
            ic++;
         }
      }
      
      if (cc==10 && ic==10) {
         OWeightsCSVFile occf(path, "correct_" + to_string(label));
         OWeightsCSVFile oicf(path, "incorrect_" + to_string(label));
         occf.Write(correct, 0);
         oicf.Write(incorrect, 0);
         return;
      }
   }
}

/*
void Train1(int nloop, string dataroot, double eta, int load)
{
   cout << dataroot << endl;
   cout << "Train1 running." << endl;
   cout << "NOTE: There is auto-repeate code running!" << endl;
   cout << "NOTE: Only operating on incorrect samples!" << endl;
   {
      char s;
      cout << "hit a key to continue";
      cin >> s;
   }

   InitModel(load > 0 ? true : false);

   for ( auto cli : ConvoLayerList ) {
      auto ist = dynamic_pointer_cast<iStash>(cli);
      if (ist) { ist->StashWeights(); }
   }

   for (auto lli : LayerList) {
      auto ist = dynamic_pointer_cast<iStash>(lli);
      if (ist) { ist->StashWeights(); }
   }

//#define STATS
#ifdef STATS
   vector<GradOutput> lveo(LayerList.size());
   for (int i = 0; i < lveo.size(); i++) {
      lveo[i].Init("leval" + to_string(i));
   }
   vector<GradOutput> clveo(ConvoLayerList.size());
   for (int i = 0; i < clveo.size(); i++) {
      clveo[i].Init("cleval" + to_string(i));
   }

   vector<GradOutput> lvgo(LayerList.size()+1);
   for (int i = 0; i < lvgo.size(); i++) {
      lvgo[i].Init("lgrad" + to_string(i));
   }
   vector<GradOutput> clvgo(ConvoLayerList.size());
   for (int i = 0; i < clvgo.size(); i++) {
      clvgo[i].Init("clgrad" + to_string(i));
   }

   #define clveo_write(I,M) clveo[I].Write(M)
   #define lveo_write(I,M) lveo[I].Write(M)
   #define clvgo_write(I,M) clvgo[I].Write(M)
   #define lvgo_write(I,M) lvgo[I].Write(M)
#else
   #define clveo_write(I,M) ((void)0)
   #define lveo_write(I,M) ((void)0)
   #define clvgo_write(I,M) ((void)0)
   #define lvgo_write(I,M) ((void)0)
#endif
   ErrorOutput err_out(path, model_name);
   ClassifierStats stat_class;
   
   double e = 0;
   int avg_n;
   for (int loop = 0; loop < nloop; loop++) {
      MNISTReader::MNIST_list ml;
      OutputIncorrects(dataroot, ml);
      cout << "Incorrect: " << ml.size() << endl;
      for (int t = 1; t <= 10; t++) {
         e = 0;
         avg_n = 1;
         int nn = 0;
         for (MNISTReader::MNIST_Pair& dl : ml) {

            vector_of_matrix m(1);
            m[0].resize(28, 28);
            TrasformMNISTtoMatrix(m[0], dl.x);
            ScaleToOne(m[0].data(), (int)(m[0].rows() * m[0].cols()));

            //Matrix temp(28, 28);
            //ConvertToLogPolar(m[0], temp);
            //m[0] = temp;

            for (int i = 0; i < ConvoLayerList.size(); i++) {
               m = ConvoLayerList[i]->Eval(m);
            }

            ColVector cv;
            cv = LayerList[0]->Eval(m[0].col(0));
            lveo_write(0, cv);
            for (int i = 1; i < LayerList.size(); i++) {
               cv = LayerList[i]->Eval(cv);
               lveo_write(i, cv);
            }

            stat_class.Eval(cv, dl.y);
            double le = loss->Eval(cv, dl.y);

            if (isnan(le)) {
               for (auto cli : ConvoLayerList) {
                  auto ist = dynamic_pointer_cast<iStash>(cli);
                  if (ist) { ist->ApplyStash(); }
               }

               for (auto lli : LayerList) {
                  auto ist = dynamic_pointer_cast<iStash>(lli);
                  if (ist) { ist->ApplyStash(); }
               }

               eta /= 10.0;
               if (eta <= numeric_limits<double>::epsilon()) {
                  cout << "eta limit reached.  Jumping out of training loop." << endl;
                  goto TESTJMP;
               }
               cout << "eta reset: " << eta << endl;
               continue;
            }
            // NOTE: The reset will just pick up in the middile  of the batch.
            //err_out.Write(le);

            //if (le > e) { e = le; }
            double a = 1.0 / (double)(avg_n);
            double d = 1.0 - a;
            e = a * le + d * e;

            vector_of_matrix vm_backprop(1);
            RowVector g = loss->LossGradient();
            lvgo_write(LayerList.size(), g);
            for (int i = (int)LayerList.size() - 1; i >= 0; --i) {
               if (i == 0) {
                  vm_backprop[0] = LayerList[i]->BackProp(g);
                  clvgo_write(i, vm_backprop); // Debug
               }
               else {
                  // REVIEW: Add a visitor interface to BackProp that can be used
                  //         to produce metric's such as scale of dW.
                  g = LayerList[i]->BackProp(g);
                  lvgo_write(i, g); // Debug
               }
            }

            for (int i = (int)ConvoLayerList.size() - 1; i >= 0; --i) {
               if (i == 0) {
                  ConvoLayerList[i]->BackProp(vm_backprop, false);
                  clvgo_write(i, dynamic_pointer_cast<FilterLayer2D>(ConvoLayerList[i])->dW);  // Debug
               }
               else {
                  vm_backprop = ConvoLayerList[i]->BackProp(vm_backprop);
                  clvgo_write(i, vm_backprop); // Debug
               }
            }

            // This is stoastic descent here.  It is inside the batch loop.
            //eta = (1.0 / (1.0 + 0.001 * loop)) * eta;
            for (auto lli : ConvoLayerList) {
               lli->Update(eta);
            }
            for (auto lit : LayerList) {
               lit->Update(eta);
            }

            // This is to try
            // to be many ittereations away from where
            // the solution blew up.
            if (!(nn++ % 20)) {
               //cout << "Cache at " << nn << endl;
               for (auto cli : ConvoLayerList) {
                  auto ist = dynamic_pointer_cast<iStash>(cli);
                  if (ist) { ist->StashWeights(); }
               }

               for (auto lli : LayerList) {
                  auto ist = dynamic_pointer_cast<iStash>(lli);
                  if (ist) { ist->StashWeights(); }
               }
            }
         }
         err_out.Write(e);
         cout << "count: " << loop << "\terror:" << left << setw(9) << std::setprecision(4) << e << "\tcorrect: " << stat_class.Correct << "\tincorrect: " << stat_class.Incorrect << endl;
         stat_class.Reset();
      }
   }

   TESTJMP:

   MNISTReader reader1( dataroot + "/test/t10k-images-idx3-ubyte",
                        dataroot + "/test/t10k-labels-idx1-ubyte");

   stat_class.Reset();

   ColVector X;
   ColVector Y;

   double avg_e = 0.0;
   int count = 0;

   while (reader1.read_next()) {
      X = reader1.data();
      Y = reader1.label();
      vector_of_matrix m(1);
      m[0].resize(28, 28);
      TrasformMNISTtoMatrix(m[0], X);
      ScaleToOne(m[0].data(), (int)(m[0].rows() * m[0].cols()));

            //Matrix temp(28, 28);
            //ConvertToLogPolar(m[0], temp);
            //m[0] = temp;

      for (auto lli : ConvoLayerList) {
         m = lli->Eval(m);
      }

      ColVector cv;
      cv = LayerList[0]->Eval(m[0].col(0));
      for (int i = 1; i < LayerList.size(); i++) {
         cv = LayerList[i]->Eval(cv);
      }
      
      stat_class.Eval(cv, Y);
      
   }

   std::cout << " correct/incorrect " << stat_class.Correct << " , " << stat_class.Incorrect << endl;
   std::cout << "Save? y/n:  ";
   char c;
   std::cin >> c;
   if (c == 'y') {
      SaveModelWeights();
   }
}
*/

void Test(string dataroot)
{
   iModelFactory& M = GetModel();
   PrintModelInfo(M);
   dag_list L = M.Build(true, path);
   InputPreparer prep(M.Config());

   MNISTReader reader(dataroot + "/test/t10k-images-idx3-ubyte",
                      dataroot + "/test/t10k-labels-idx1-ubyte");

   ClassifierStats stat_class;
   Evaluate(M, L, prep, reader, stat_class);

   std::cout << " correct/incorrect " << stat_class.Correct << " , " << stat_class.Incorrect << endl;
}

void MakeLogPolar(string name1, string name_out)
{
   Matrix m = ReadImage( name1 );
   ScaleToOne(m.data(), (int)(m.rows() * m.cols()));

   Matrix lp1(32, 32);

   LogPolarSupportMatrix lpsm = PrecomputeLogPolarSupportMatrix(m.rows(), m.cols(), lp1.rows(), lp1.cols());

   ConvertToLogPolar(m, lp1, lpsm);

   OMultiWeightsBMP oo(path, name_out);
   oo.Write(lp1,0);

   ofstream oof(path + "//" + name_out + ".0.csv");
   oof << lp1;
   oof.close();

   lpsm = PrecomputeLogPolarSupportMatrix1(m.rows(), m.cols(), lp1.rows(), lp1.cols());



   ConvertToLogPolar(m, lp1, lpsm);
   oo.Write(lp1, 1);

   oof.open(path + "//" + name_out + ".1.csv");
   oof << lp1;
   oof.close();
}

void CompareLogPolar(string name1, string name2, string name_out)
{
   Matrix m = ReadImage( name1 );
   ScaleToOne(m.data(), (int)(m.rows() * m.cols()));

   Matrix lp1(128, 128);

   LogPolarSupportMatrix lpsm = PrecomputeLogPolarSupportMatrix(m.rows(), m.cols(), lp1.rows(), lp1.cols());

   ConvertToLogPolar(m, lp1, lpsm);

   m.setZero(); // Sanity check.

   m = ReadImage( name2 );
   ScaleToOne(m.data(), (int)(m.rows() * m.cols()));

   Matrix lp2(128, 128);
   ConvertToLogPolar(m, lp2, lpsm);

   Matrix cr(128, 128);
   LinearCorrelate3(lp1, lp2, cr);

   OMultiWeightsBMP oo(path, name_out);
   oo.Write(cr, 0);
   OWeightsCSVFile ocsv(path, name_out);
   ocsv.Write(cr, 0);

}

void Correlate(string name1, string name2, string name_out)
{
   Matrix m1 = ReadImage( name1 );
   ScaleToOne(m1.data(), (int)(m1.rows() * m1.cols()));

   Matrix m2 = ReadImage( name2 );
   ScaleToOne(m2.data(), (int)(m2.rows() * m2.cols()));

   Matrix cr(m1.rows(), m1.cols());

   //LinearCorrelate3(m1, m2, cr);
   
   int cols = m1.cols();
   int rows = m1.rows();
   runtime_assert(rows == m2.rows() && cols == m2.cols());

   Matrix m1p(rows, 2 * cols);
   Matrix m2p(rows, 2 * cols);
   m1p.setZero();
   m2p.setZero();

   m1p.block(0, 0, rows, cols) = m1;
   m2p.block(0, 0, rows, cols) = m2;

   fft2convolve(m1p, m2p, cr, -1);
   
   OMultiWeightsBMP oo(path, name_out);
   oo.Write(cr, 0);
   OWeightsCSVFile ocsv(path, name_out);
   ocsv.Write(cr, 0);
}

void MakeSpectrum(ColVector& x, ColVector& s)
{
   const int N = (const int)x.size();
   const int N2 = N >> 1;

   rfftsine(x.data(), N, 1);
   x.array() /= (double)(N2);

   // Real valued 1st and last complex pair.
   s(0) = fabs(x(0));
   // Ignore Nyquist frequency.
   for (int c = 1; c < N2; c++) {
      int p = c << 1;
      double r = x(p);
      double i = x(p + 1);
      s(c) = sqrt(r * r + i * i);
   }
}

void MakeGrad(ColVector& x, ColVector& s)
{
   ColVector d(s.size());

   MakeSpectrum(x, s);
/*
   // Gradient
   d(0) = x(0) / s(0);
   X(1) = 0.0;
   // Ignore Nyquist frequency.
   for (int n = 1; n < (N >> 1); n++) {
      int p = n << 1;
      double r = F(p);
      double i = F(p + 1);
      X(p) = r / S(n);
      X(p + 1) = -i / S(n);
   } */
}

void TestFourierLayer()
{
   // Test computation of dS/dX
   // 1. Generate a signal X.
   // 2. Perturb each of the elements of X.
   // 3. Compute a spectrum S from each of these perturbations.  
   //    This will be used to compute the estimate of the derivitive dS/dX.
   //    Save the Fourier coefficients.
   // 4. Compute the estimate for dX/dS.
   // 5. Compute the gradient based on S, F, and the inverse Fourier transform.

   const int N = 32;
   const int N2 = N >> 1;
   ColVector X(N);
   Matrix J(N2, N);

   //X.setRandom(); // Sets in the range of -1 to 1
   
   double q = 2.0 * M_PI / N;
   for (int i = 0; i < N; i++) {
      X(i) = sin(2 * q * i);
      //X(i) = i / 15;
   }

   ColVector S(N2);
   ColVector S1(N2);
   ColVector F(N);
   double eta = 5.0E-5;
   for (int d = 0; d < N; d++) {
      double v = X[d];
      X[d] = v + eta;
      F = X;
      MakeSpectrum(F, S);

      X[d] = v - eta;
      F = X;
      MakeSpectrum(F, S1);

      S -= S1;
      S /= (2 * eta);

      J.col(d) = S;
   }



   rfftsine(X.data(), (const int)X.size(), -1);

   ofstream os(path + "/spec.csv");
   for (int i = 0; i < S.size(); i++) {
      os << S[i];
      if (i < S.size() - 1) {
         os << "," << endl;
      }
   }
   ofstream o(path + "/dsdx.csv");
   for (int i = 0; i < X.size(); i++) {
      o << X[i];
      if (i < X.size() - 1) {
         o << "," << endl;
      }
   }

   ofstream os1(path + "/dsdx.csv");
   os1 << J;
}

int main(int argc_in, char* argv_in[])
{
   try {
      std::cout << "Starting Convolution MNIST\n";
      string dataroot = default_dataroot;

      RegisterModels();

      // Take --model=<name> out of the arguments (it can be anywhere), so the
      // commands below see only their own parameters.
      vector<char*> args;
      const string model_opt = "--model=";
      for (int i = 0; i < argc_in; i++) {
         string a = argv_in[i];
         if (a.compare(0, model_opt.size(), model_opt) == 0) {
            model_key = a.substr(model_opt.size());
         }
         else {
            args.push_back(argv_in[i]);
         }
      }
      int argc = (int)args.size();
      char** argv = args.data();
      GetModel();  // Fails here if the model name is unknown.
      //TestSave(); ;
      //TestGradComp(dataroot);
      //TestFourierLayer();
      //exit(0);
      /*
      vector_of_matrix vmx(1);
      vector_of_matrix vmy(1);
      vmx[0].resize(16, 1);

      double q = 2.0 * M_PI / 16;
      for (int i = 0; i < 16; i++) {
         //vmx[0](i, 0) = sin(2 * q * i);
         vmx[0](i, 0) = i / 15;
      }

      //vmx[0].setConstant(1.0);

      cout << "x:" << endl << vmx[0] << endl;

      //poolColSpec pcs(clSize(16, 1), 1);
      //pcs.SetJacobianCallBack(MCB);

      //vmy = pcs.Eval(vmx);

      //cout << "s:" << endl << vmy[0] << endl;
      ColVector f(16);
      f = vmx[0].col(0);
      rfftsine(f.data(), 16, 1);

      ColVector dfy(16);
      dfy.setZero();

      /////////////////////////////////////////////////////////
      //   The discrete foruier transform
      // 
      // The factor is q = 2 * M_PI / N;
      // 
      // n = 0
      // Here the sin term is always sin(0), which is 0.
      for (int k = 0; k < 16; k++) {
         dfy[0] += vmx[0](k, 0);
      }
      // n = 8
      // Here the sin term is always sin(PI * k), which is multiples of PI, which is always 0.
      for (int k = 0; k < 16; k++) {
         dfy[1] += vmx[0](k, 0) * ( (k%2) ? 1.0 : -1.0 );
      }
      for (int n = 1; n < 8; n++) {
         for (int k = 0; k < 16; k++) {
            dfy[2 * n] += vmx[0](k, 0) * cos(q * k * n);
            dfy[2 * n + 1] += vmx[0](k, 0) * sin(q * k * n);
         }
      }

      for (int i = 0; i < 16; i++) {
         cout << dfy[i] << "," << f[i] << endl;
      }
      */

      /*
      vmy[0].setConstant(1.0);
      vmy[0](0, 0) = 0.0;

      cout << "g:" << endl << vmy[0] << endl;

      vmx = pcs.BackProp(vmy);

      cout << "g out:" << endl << vmx[0] << endl;
      exit(0);
      */
      

      //MakeBiasErrorFunction(path + "/bias_error");
      /*
         MNISTReader reader(dataroot + "/train/train-images-idx3-ubyte",
                      dataroot + "/train/train-labels-idx1-ubyte");
         MNISTReader::MNIST_list dl = reader.read_batch(100);

         MNISTReader::MNIST_Pair d;
         for (auto p : dl) {
            if (GetLabel(p.y) == 2) {
               d = p;
               break;
            }
         }
         
         LogPolarSupportMatrixCenter lpsmc;
         LogPolarSupportMatrix lpsm = PrecomputeLogPolarSupportMatrix(28, 28, INPUT_ROWS, INPUT_COLS, &lpsmc);
         Matrix temp(28, 28);

         TrasformMNISTtoMatrix(temp, d.x);
         ScaleToOne(temp.data(), (int)(temp.rows() * temp.cols()));
         OMultiWeightsBMP ow(path, "manip.rc");
         int cnt = 0;
         for (MatrixManipulator mm(temp, INPUT_ROWS, INPUT_COLS); !mm.isDone(); mm.next())
         {
            ConvertLogPolarToCart(mm.get(), temp, lpsmc);
            ow.Write(temp, cnt);
            cnt++;
         }
      */
      
      if (argc > 1 && string(argv[1]) == "list") {
         ListModels();
      }
      else if (argc > 1 && string(argv[1]) == "train") {
         if (argc < 4) {
            cout << "Not enough parameters.  Parameters: train | epochs | eta | read stored coefs (0|1) [optional] | dataroot [optional] | path [optional]" << endl;
            return 0;
         }
         double eta = atof(argv[3]);
         int load = 0;
         if (argc > 4) { load = atoi(argv[4]); }
         if (argc > 5) { dataroot = argv[5]; }
         if (argc > 6) { path = argv[6]; }

         Train(atoi(argv[2]), dataroot, eta, load);
         //Train1(atoi(argv[2]), dataroot, eta, load);
      }
      else if(argc > 1 && string(argv[1]) == "findbad") {

         if (argc < 1) {
            cout << "Not enough parameters.  Parameters: findbad | dataroot [optional] | path [optional]" << endl;
            return 0;
         }

         if (argc > 2) { dataroot = argv[2]; }
         if (argc > 3) { path = argv[3]; }

         OutputIncorrects1(dataroot);
      }
      else if(argc > 1 && string(argv[1]) == "smooth") {

         if (argc < 1) {
            cout << "Not enough parameters.  Parameters: smooth | sigma [optional] | path [optional]" << endl;
            return 0;
         }
         
         double sigma = 2.0;
         if (argc > 2) { sigma = atof(argv[2]); }
         if (argc > 3) { path = argv[3]; }

         FilterTop(sigma);
      }
      else if(argc > 1 && string(argv[1]) == "blp") {

         if (argc < 3) {
            cout << "Not enough parameters.  Parameters: blp | label | dataroot [optional] | path [optional]" << endl;
            return 0;
         }
         int label = atoi(argv[2]);
         if (argc > 3) { dataroot = argv[3]; }
         if (argc > 4) { path = argv[4]; }

         MakeCorrelations(dataroot,label);
      }
      else if(argc > 1 && string(argv[1]) == "lp") {

         if (argc < 4) {
            cout << "Not enough parameters.  Parameters: lp |  name 1 | name 2 | path [optional]" << endl;
            return 0;
         }
         string name1, name2;
         name1 = argv[2];
         name2 = argv[3];
         if (argc > 4) { path = argv[4]; }

         MakeLogPolar(name1,name2);
      }
      else if(argc > 1 && string(argv[1]) == "corlp") {

         if (argc < 5) {
            cout << "Not enough parameters.  Parameters: corlp |  name 1 | name 2  |  name 3 | path [optional]" << endl;
            return 0;
         }
         string name1, name2, name3;
         name1 = argv[2];
         name2 = argv[3];
         name3 = argv[4];
         if (argc > 5) { path = argv[5]; }

         CompareLogPolar(name1,name2,name3);
      }
      else if(argc > 1 && string(argv[1]) == "cor") {

         if (argc < 5) {
            cout << "Not enough parameters.  Parameters: cor |  name 1 | name 2 |  name 3 | path [optional]" << endl;
            return 0;
         }
         string name1, name2, name3;
         name1 = argv[2];
         name2 = argv[3];
         name3 = argv[4];
         if (argc > 5) { path = argv[5]; }

         Correlate(name1,name2,name3);
      }
      else if(argc > 1 && string(argv[1]) == "test") {

         if (argc < 1) {
            cout << "Not enough parameters.  Parameters: test | dataroot [optional] | path [optional]" << endl;
            return 0;
         }

         if (argc > 2) { dataroot = argv[2]; }
         if (argc > 3) { path = argv[3]; }

         Test(dataroot);
      }
      else if(argc > 1 && string(argv[1]) == "exp") {

         NetGrowthExp();
      }
      else {
         cout << "Enter a command: train | test | findbad | smooth | blp | lp | corlp | cor | exp | list" << endl;
         cout << "Add --model=<name> to pick the model (default " << model_key << ").  The list command shows the models." << endl;
      }
   }
   catch (const std::exception& ex) {
      cout << "Error:\n" << ex.what() << endl;
   }
}
