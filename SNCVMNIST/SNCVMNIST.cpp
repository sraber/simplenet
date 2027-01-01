// SNCVMNIST.cpp : This file contains the 'main' function. Program execution begins and ends there.
//
// Convolutional networks on MNIST.  The models are in the models folder; pick
// one with --model <name> (see RegisterModels and the list command).
// Command line parsing uses CLI11 (CLI11.hpp, header only, at the repo root).
// Run with --help, or <command> --help, to see the commands and options.
#include <Eigen>
#include <iostream>
#include <iomanip>
#include <MNISTReader.h>
#include <Layer.h>
#include <bmp.h>
#include <chrono>

#define _USE_MATH_DEFINES
#include <math.h>

#include <map>
#include <filesystem>

#include <utility.h>
#include <algorithms.h>
#include <MNISTUtil.h>
#ifdef _WIN32
#include <conio.h>
#else
#include <sys/select.h>
#include <unistd.h>
#endif

#include <LogPolar.h>
#include "models/callbacks.h"

#include <CLI11.hpp>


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
// Pick a model on the command line with --model <name>.
//
#include "models/LeNet5A.h"
#include "models/LPModel.h"

std::map<string, shared_ptr<iModelFactory>> Models;
void Register(shared_ptr<iModelFactory> f) { Models[f->Name()] = f; }

void RegisterModels()
{
   Register(make_shared<LeNet5AModel>());
   Register(make_shared<LPModel>("LP2", "LP2/LP2C1", 2, 16,
               []() -> unique_ptr<iActive> { return make_unique<actReLU>(); }, true));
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
   cout << "Models (--model <name>):" << endl;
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

// Training settings that are not part of a model.
// Each one can be set on the train command line (see main).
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

void Train(int nloop, string dataroot, double eta, bool load, const TrainConfig& tc)
{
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

   dag_list L = M.Build(load, path);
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

int main(int argc, char* argv[])
{
   try {
      std::cout << "Starting Convolution MNIST\n";
      string dataroot = default_dataroot;

      RegisterModels();

      vector<string> model_names;
      for (auto& m : Models) { model_names.push_back(m.first); }

      CLI::App app{ "Convolutional networks on MNIST." };
      app.require_subcommand(1);

      // Every value is a named option (no positional arguments), so command lines
      // document themselves.  These options apply to every command and can go
      // before or after it.
      app.add_option("-m,--model", model_key, "Model to use.  The list command shows the models.")
         ->check(CLI::IsMember(model_names))
         ->capture_default_str();
      app.add_option("-p,--path", path, "Weights folder")->capture_default_str();
      app.add_option("-d,--dataroot", dataroot, "MNIST data folder")->capture_default_str();

      app.add_subcommand("list", "List the models")
         ->callback([]() { ListModels(); });

      // train
      int epochs = 0;
      double eta = 0.0;
      bool load = false;
      TrainConfig tc;
      CLI::App* train = app.add_subcommand("train", "Train the model");
      train->add_option("-e,--epochs", epochs, "Number of passes over the training set")->required();
      train->add_option("--eta", eta, "Learning rate")->required();
      train->add_flag("-l,--load", load, "Start from the stored weights");
      train->add_option("--reader-batch", tc.reader_batch, "Samples read from MNIST at a time.  Should divide into 60K.")->capture_default_str();
      train->add_option("--batch", tc.batch, "Random samples drawn per block")->capture_default_str();
      train->add_option("--batch-loop", tc.batch_loop, "Blocks per reader batch")->capture_default_str();
      train->add_flag("--per-sample,!--per-batch", tc.per_sample_update,
                      "Update the weights after every sample (default), or once per block with --per-batch");
      train->callback([&]() { Train(epochs, dataroot, eta, load, tc); });

      app.add_subcommand("test", "Test the model on the MNIST test set")
         ->callback([&]() { Test(dataroot); });

      app.add_subcommand("findbad", "Write out the training samples the model gets wrong")
         ->callback([&]() { OutputIncorrects1(dataroot); });

      double sigma = 2.0;
      CLI::App* smooth = app.add_subcommand("smooth", "Smooth the first layer kernels");
      smooth->add_option("-s,--sigma", sigma, "Gaussian sigma")->capture_default_str();
      smooth->callback([&]() { FilterTop(sigma); });

      app.add_subcommand("exp", "Net growth experiment")
         ->callback([]() { NetGrowthExp(); });

      // Let the global options (--model, --path, --dataroot) follow the command.
      for (CLI::App* sub : app.get_subcommands({})) { sub->fallthrough(); }

      try {
         app.parse(argc, argv);
      }
      catch (const CLI::ParseError& e) {
         return app.exit(e);
      }
   }
   catch (const std::exception& ex) {
      cout << "Error:\n" << ex.what() << endl;
   }
}
