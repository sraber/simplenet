// SNMNIST.cpp : This file contains the 'main' function. Program execution begins and ends there.
//
#include <Eigen>
#include <iostream>
#include <sstream>
#include <iomanip>
#include <MNISTReader.h>
#include <Layer.h>
#include <chrono>
// Command line parsing uses CLI11 (CLI11.hpp, header only, at the repo root).
// NOTE: Keep it ahead of windows.h, which defines min and max macros.
#include <CLI11.hpp>
#ifdef _WIN32
#include <windows.h>
#endif

typedef vector< shared_ptr<Layer> > layer_list;
layer_list LayerList;
shared_ptr<iLossLayer> loss;

// Project folder.  The build sets PROJECT_DIR (Visual Studio: $(ProjectDir) in SNMNIST.vcxproj;
// g++/clang: -DPROJECT_DIR='R"(/path/to/SNMNIST)"').
// Without it, paths are relative to the working directory.
#ifdef PROJECT_DIR
const string project_dir = PROJECT_DIR;
#else
const string project_dir = ".";
#endif

// Weights folder.  Can be changed on the command line.
// NOTE: The forward slash on 'weights' is not a type-o, it is needed for corss-compile compatibility.
string path = project_dir + "/weights";
// Default MNIST data folder, relative to the project folder.  Can be changed on the command line.
const string default_dataroot = project_dir + "/../data/MNIST";
string model_name = "layer";

void SaveModelWeights()
{
   int l = 1;
   for (const auto& lit : LayerList) {
      lit->Save(make_shared<OWeightsCSVFile>(path, model_name + "." + to_string(l) ));
      lit->Save(make_shared<IOWeightsBinaryFile>(path, model_name + "." + to_string(l++) ));
   }
}

//----------------------------------------------
//     CallBackSink implementation for debugging
class myCallBack : public iCallBackSink
{
public:
   // Inherited via iCallBackSink
   void Properties(std::map<string, CallBackObj>& props) override
   {
      stringstream sstr;
      sstr << "Norm idW , dw: " << //props["dG"].rv.get().norm() << "," <<
                               //props["X"].cv.get().norm() << "," <<
                               props["idW"].m.get().norm() << "," <<
                               props["dW"].m.get().norm() << "\n" << ends;
#ifdef _WIN32
      OutputDebugString(sstr.str().c_str());
#else
      std::cerr << sstr.str();
#endif
   }
};
shared_ptr<iCallBackSink> MCB = make_shared<myCallBack>();
//------------------------------------------------

void InitFCModel(bool restore)
{
   model_name = "FC32";
   LayerList.clear();

   // FC Layer 1 -----------------------------------------
   // Type: FC Layer
   int size_in  = MNISTReader::DIM;
   int size_out = 84;

   int l = 1; // Layer counter
   LayerList.push_back(make_shared<Layer>(size_in, size_out, make_unique<actReLU>(size_out),
                 restore ? dynamic_pointer_cast<iGetWeights>( make_shared<IOWeightsBinaryFile>(path, model_name + "." + to_string(l))) : 
                           dynamic_pointer_cast<iGetWeights>( make_shared<IWeightsToNormDist>(IWeightsToNormDist::Kaiming, 1))) );
            LayerList.back()->SetBackpropCallBack( MCB  );
   l++;

   // FC Layer 2 -----------------------------------------
   // Type: FC Layer
   size_in  = size_out;
   size_out = 10;
   LayerList.push_back(make_shared<Layer>(size_in, size_out, make_unique<actSoftMax>(size_out),
                 restore ? dynamic_pointer_cast<iGetWeights>( make_shared<IOWeightsBinaryFile>(path, model_name + "." + to_string(l))) : 
                           dynamic_pointer_cast<iGetWeights>( make_shared<IWeightsToNormDist>(IWeightsToNormDist::Xavier, 1))) );
            LayerList.back()->SetBackpropCallBack( MCB  );

   l++;

   loss = make_shared<LossL2>(size_out, 1);   
}

typedef void (*InitModelFunction)(bool);

InitModelFunction InitModel = InitFCModel;

#define COMPUTE_LOSS {\
   cv = dl[n].x;\
   for (auto lli : LayerList) {\
      cv = lli->Eval(cv);\
   }\
   e = loss->Eval(cv, dl[n].y);\
}

// Compare the back-propagated gradient of the first layer weights to a central
// difference.  step is the change made to each weight.
//
// NOTE: A smaller step is not always better.  Two errors compete:
//          error ~ rounding / step  +  curvature term * step^2
//       The central difference formula ignores the curve of the loss.  That error
//       shrinks with the step.  But the two losses are nearly equal, and a double
//       only carries about 16 digits, so their difference has a rounding error of
//       about 1e-16 times the loss.  Dividing by the step magnifies it.
//       Typical max error measured with this network:
//          step  1e-4    1e-6    1e-8    1e-10   1e-12
//          error 2e-8%   4e-7%   4e-5%   4e-3%   0.2%
//       Rounding dominates over this whole range because the loss curves very little
//       here.  1e-6 is a safe default if the curvature is larger.
void TestGradComp( string dataroot, double step )
{
   MNISTReader reader(dataroot + "/train/train-images-idx3-ubyte",
                      dataroot + "/train/train-labels-idx1-ubyte");

   InitModel(false);

   double e;

   MNISTReader::MNIST_list dl = reader.read_batch(10);
   int rows = (int)LayerList[0]->W.rows();
   int cols = (int)LayerList[0]->W.cols();
   Matrix dif(rows,cols);
   ColVector cv;
   int n = 0;
   double max = 0.0;
   for (int r = 0; r < rows; r++) {
      for (int c = 0; c < cols; c++) {
         double f1, f2;
         double w1 = LayerList[0]->W(r, c);
         //----- Eval ------
         LayerList[0]->W(r, c) = w1 - step;
         COMPUTE_LOSS
         f1 = e;

         LayerList[0]->W(r, c) = w1 + step;
         COMPUTE_LOSS
         f2 = e;

         LayerList[0]->W(r, c) = w1;
         COMPUTE_LOSS
         RowVector g = loss->LossGradient();
         for (layer_list::reverse_iterator riter = LayerList.rbegin();
             riter != LayerList.rend();
             riter++) {
             g = (*riter)->BackProp(g);
         }

         double grad1 = LayerList[0]->pOptomizer->WeightGrad().transpose()(r, c);
         if (grad1 > max) {
            max = grad1;
         }
         //-------------------------

         double grad = (f2 - f1) / (2.0*step);
         dif(r, c) = abs(grad - grad1);
      } 
   }

   cout << "dW Max error: " << dif.maxCoeff() << " Max error percent: " << 100.0 * dif.maxCoeff() / max << endl;
}

// Sweep one first layer weight, W(r,c), and write the loss and its gradient to
// <fileroot>.<r>.<c>.f.csv and <fileroot>.<r>.<c>.df.csv
void MakeTrendErrorFunction( string dataroot, int r, int c, string fileroot )
{
   InitModel(false);

   if (r < 0 || r >= LayerList[0]->W.rows() || c < 0 || c >= LayerList[0]->W.cols()) {
      throw runtime_error("The weight is out of range.  The first layer has " +
                          to_string(LayerList[0]->W.rows()) + " rows and " +
                          to_string(LayerList[0]->W.cols()) + " columns.");
   }

   string sr = to_string(r);
   string sc = to_string(c);
   ofstream owf(fileroot + "." + sr + "." + sc + ".f.csv", ios::trunc);
   ofstream odwf(fileroot + "." + sr + "." + sc + ".df.csv", ios::trunc);

   if (!owf.is_open() || !odwf.is_open()) {
      throw runtime_error("Could not open the trend files: " + fileroot + "." + sr + "." + sc + ".*.csv");
   }

   ColVector w0(1000);
   w0.setLinSpaced( -0.2 , 1.2 );

   ColVector f(1000);
   ColVector df(1000);
   MNISTReader reader(dataroot + "/train/train-images-idx3-ubyte",
                      dataroot + "/train/train-labels-idx1-ubyte");

   double e;

   MNISTReader::MNIST_list dl = reader.read_batch(10);

   ColVector cv;
   int n = 0;

   /*
   for (int i = 0; i < MNISTReader::DIM; i++) {
      cout << i << " , " << dl[n].x(i) << endl;
   }

   char cc;
   cin >> cc;
   return;
   */

   double f1;
   int pos = 0;
   for (int i = 0; i < 1000; ++i) {
      LayerList[0]->W(r,c) = w0[i];
      cv = dl[n].x;
      for (auto lli : LayerList) { cv = lli->Eval(cv); }
      f(i) = loss->Eval(cv, dl[n].y);

      // NOTE: The optimizer averages gradients until the count is reset.
      //       Reset it so that df is the gradient at this weight alone.
      LayerList[0]->pOptomizer->ResetCount();
      RowVector g = loss->LossGradient();
      for (layer_list::reverse_iterator riter = LayerList.rbegin();
          riter != LayerList.rend();
          riter++) {
          g = (*riter)->BackProp(g);
      }
      df(i) = LayerList[0]->pOptomizer->WeightGrad()(c,r);
   }

   // octave file format
   const static Eigen::IOFormat OctaveFmt(6, 0, ", ", "\n", "", "", "", "");
   owf << f.format(OctaveFmt);
   owf.close();
   odwf << df.format(OctaveFmt);
   odwf.close();
}

void Train( int nloop, string dataroot, double eta, bool load )
{
   MNISTReader reader(dataroot + "/train/train-images-idx3-ubyte",
                      dataroot + "/train/train-labels-idx1-ubyte");

   InitModel(load);
   ErrorOutput err_out(path, model_name);
   ClassifierStats stat_class;

   ColVector X;
   ColVector Y;
   double avg_e = 0.0;

   for (int loop = 1; loop <= nloop; loop++) {
      MNISTReader::MNIST_list dl = reader.read_batch(60);
      auto start = chrono::steady_clock::now();
      for (auto& dli : dl) {
         X = dli.x;
         for (const auto& lit : LayerList) {
            X = lit->Eval(X);
         }
         double error = loss->Eval(X, dli.y);
         stat_class.Eval(X, dli.y);
         double a = 1.0 / (double)loop;
         double b = 1 - a;
         avg_e = a * error + b * avg_e;

         //cout << "------ Error: " << error << "------------" << endl;
         RowVector g = loss->LossGradient();

         for (layer_list::reverse_iterator riter = LayerList.rbegin();
            riter != LayerList.rend();
            riter++) {
            g = (*riter)->BackProp(g);
         }
      }

      for (const auto& lit : LayerList) {
         lit->Update(eta);
      }
      
      err_out.Write(avg_e);
      auto end = chrono::steady_clock::now();
      auto diff = end - start;
      //std::cout << std::setprecision(3) << avg_e << endl;
      std::cout << "avg error: " << std::setprecision(3) << avg_e << " correct/incorrect " << stat_class.Correct << " , " << stat_class.Incorrect << " Compute time: " << chrono::duration <double, milli>(diff).count() << " ms" << endl;
      int l = 1;
      for (const auto& lit : LayerList) {
         cout << "L " << l++ << "W: " << lit->W.cwiseAbs().maxCoeff() << endl;
      }
      stat_class.Reset();
   }
   
   std::cout << "Save? y/n:  ";
   char c;
   std::cin >> c;
   if (c == 'y') {
      SaveModelWeights();
   }
   
}

void Test(string dataroot)
{
   InitModel(true);

   MNISTReader reader(dataroot + "/test/t10k-images-idx3-ubyte",
                      dataroot + "/test/t10k-labels-idx1-ubyte");

   ClassifierStats stat_class;   ColVector X;

   ColVector Y;
   double avg_e = 0.0;
   int count = 0;

   while (reader.read_next()) {
      X = reader.data();
      Y = reader.label();
      for (const auto& lit : LayerList) {
         X = lit->Eval(X);
      }
      double error = loss->Eval(X, Y);
      stat_class.Eval(X, Y);
   }
   std::cout << " correct/incorrect " << stat_class.Correct << " , " << stat_class.Incorrect << endl;
}

int main(int argc, char* argv[])
{
   std::cout << "Starting simpleMNIST\n";
   try{
      string dataroot = default_dataroot;

      CLI::App app{ "Fully connected network on MNIST." };
      app.require_subcommand(1);

      // Every value is a named option (no positional arguments), so command lines
      // document themselves.  These options apply to every command and can go
      // before or after it.
      app.add_option("-p,--path", path, "Weights folder")->capture_default_str();
      app.add_option("-d,--dataroot", dataroot, "MNIST data folder")->capture_default_str();

      // train
      int batches = 0;
      double eta = 0.0;
      bool load = false;
      CLI::App* train = app.add_subcommand("train", "Train the model");
      train->add_option("-b,--batches", batches, "Number of 60 sample batches to train on")->required();
      train->add_option("--eta", eta, "Learning rate")->required();
      train->add_flag("-l,--load", load, "Start from the stored weights");
      train->callback([&]() { Train(batches, dataroot, eta, load); });

      app.add_subcommand("test", "Test the model on the MNIST test set")
         ->callback([&]() { Test(dataroot); });

      // gradcheck
      double step = 1.0e-6;
      CLI::App* gradcheck = app.add_subcommand("gradcheck", "Compare the first layer gradient to a finite difference");
      gradcheck->add_option("--step", step, "Change made to each weight")
         ->check(CLI::PositiveNumber)
         ->capture_default_str();
      gradcheck->callback([&]() { TestGradComp(dataroot, step); });

      // trend
      int row = 11;
      int col = 156;
      string out = "trend";
      CLI::App* trend = app.add_subcommand("trend", "Write the loss and gradient as one first layer weight is swept");
      trend->add_option("--row", row, "Row of the weight (node)")->capture_default_str();
      trend->add_option("--col", col, "Column of the weight (input pixel, 784 is the bias)")->capture_default_str();
      trend->add_option("--out", out, "Output name, written to the weights folder")->capture_default_str();
      trend->callback([&]() { MakeTrendErrorFunction(dataroot, row, col, path + "/" + out); });

      // Let the global options (--path, --dataroot) follow the command.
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

