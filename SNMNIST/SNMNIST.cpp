// SNMNIST.cpp : This file contains the 'main' function. Program execution begins and ends there.
//
#include <Eigen>
#include <iostream>
#include <sstream>
#include <iomanip>
#include <MNISTReader.h>
#include <Layer.h>
#include <chrono>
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

void TestGradComp()
{
   MNISTReader reader(default_dataroot + "/train/train-images-idx3-ubyte",
                      default_dataroot + "/train/train-labels-idx1-ubyte");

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
         double eta = 1.0e-12;
         double w1 = LayerList[0]->W(r, c);
         //----- Eval ------
         LayerList[0]->W(r, c) = w1 - eta;
         COMPUTE_LOSS
         f1 = e;

         LayerList[0]->W(r, c) = w1 + eta;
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

         double grad = (f2 - f1) / (2.0*eta);
         dif(r, c) = abs(grad - grad1);
      } 
   }

   cout << "dW Max error: " << dif.maxCoeff() << " Max error percent: " << 100.0 * dif.maxCoeff() / max << endl;

   cout << "enter a key and press Enter" << endl;
   char c;
   cin >> c;
}

void MakeTrendErrorFunction( int r, int c, string fileroot )
{
   string sr = to_string(r);
   string sc = to_string(c);
   ofstream owf(fileroot + "." + sr + "." + sc + ".f.csv", ios::trunc);
   ofstream odwf(fileroot + "." + sr + "." + sc + ".df.csv", ios::trunc);

   assert(owf.is_open());
   assert(odwf.is_open());

   ColVector w0(1000);
   w0.setLinSpaced( -0.2 , 1.2 );

   ColVector f(1000);
   ColVector df(1000);
   MNISTReader reader(default_dataroot + "/train/train-images-idx3-ubyte",
                      default_dataroot + "/train/train-labels-idx1-ubyte");

   InitModel(false);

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

void Train( int nloop, string dataroot, double eta, int load )
{
   MNISTReader reader(dataroot + "/train/train-images-idx3-ubyte",
                      dataroot + "/train/train-labels-idx1-ubyte");

   InitModel(load > 0 ? true : false);
   ErrorOutput err_out(path, model_name);
   ClassifierStats stat_class;

   ColVector X;
   ColVector Y;
   double avg_e = 0.0;

   for (int loop = 1; loop < nloop; loop++) {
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
         double eta = 1.0;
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

      //TestGradComp();
      //MakeTrendErrorFunction(11, 156, path + "/trend");
      //exit(0);

      if (argc > 1 && string(argv[1]) == "train") {
         if (argc < 4) {
            cout << "Not enough parameters.  Parameters: train | batches | eta | read stored coefs (0|1) [optional] | dataroot [optional] | path [optional]" << endl;
            return 0;
         }
         double eta = atof(argv[3]);
         int load = 0;
         if (argc > 4) { load = atoi(argv[4]); }
         if (argc > 5) { dataroot = argv[5]; }
         if (argc > 6) { path = argv[6]; }

         Train(atoi(argv[2]), dataroot, eta, load);
      }
      else {
         if (argc > 1) { dataroot = argv[1]; }
         if (argc > 2) { path = argv[2]; }
         Test(dataroot);
      }
   }
   catch (const std::exception& ex) {
      cout << "Error:\n" << ex.what() << endl;
   }
}

