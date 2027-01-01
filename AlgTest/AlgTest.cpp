// AlgTest.cpp : This file contains the 'main' function. Program execution begins and ends there.
//
// Experiments with correlation using large kernels, in Cartesian and log-polar space.
// The code was moved here from SNCVMNIST, plus the pattern makers from SmartCor (Patterns.h).
// NOTE: What the code here calls a convolution filter actually computes a correlation.
//
// Command line parsing uses CLI11 (CLI11.hpp, header only, at the repo root).
// Run with --help, or <command> --help, to see the commands and options.
#include <Eigen>
#include <iostream>
#include <MNISTReader.h>
#include <Layer.h>
#include <bmp.h>

#include <opencv2/core.hpp>
#include <opencv2/highgui.hpp>
#include <opencv2/imgproc.hpp>

#include <fft2convo.h>
#include <filesystem>

#include <utility.h>
#include <algorithms.h>
#include <LogPolar.h>
#include <MNISTUtil.h>
#include "Patterns.h"
#include "ExperimentalLayers.h"

#include <CLI11.hpp>

// Project folder.  The build sets PROJECT_DIR (Visual Studio: $(ProjectDir) in AlgTest.vcxproj;
// g++/clang: -DPROJECT_DIR='R"(/path/to/AlgTest)"').
// Without it, paths are relative to the working directory.
#ifdef PROJECT_DIR
const std::filesystem::path project_dir = PROJECT_DIR;
#else
const std::filesystem::path project_dir = ".";
#endif

// Folder for the input images and the results.  main() creates it if it is missing.
// Can be changed on the command line.
string path = (project_dir / "results").string();
// Default MNIST data folder, relative to the project folder.  Can be changed on the command line.
const string default_dataroot = (project_dir / ".." / "data" / "MNIST").string();

Matrix ReadImage(string name)
{
   cv::Mat image = imread(path + "/" + name, cv::IMREAD_GRAYSCALE );
   if (image.empty()) {
      throw runtime_error("Could not read image: " + path + "/" + name);
   }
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

int main(int argc, char* argv[])
{
   try {
      string dataroot = default_dataroot;

      CLI::App app{ "Correlation experiments." };
      app.require_subcommand(1);

      // Every value is a named option (no positional arguments), so command lines
      // document themselves.  These options apply to every command and can go
      // before or after it.
      app.add_option("-p,--path", path, "Folder for the input images and the results")->capture_default_str();
      app.add_option("-d,--dataroot", dataroot, "MNIST data folder")->capture_default_str();
      // Runs once the options are parsed, before the command.
      app.parse_complete_callback([]() { std::filesystem::create_directories(path); });

      int label = 0;
      CLI::App* blp = app.add_subcommand("blp", "Make log-polar correlations for one digit");
      blp->add_option("--label", label, "Digit label")->required()->check(CLI::Range(0, 9));
      blp->callback([&]() { MakeCorrelations(dataroot, label); });

      string name1, name2, name3;
      CLI::App* lp = app.add_subcommand("lp", "Make a log-polar image");
      lp->add_option("--image", name1, "Input image name")->required();
      lp->add_option("--out", name2, "Output name")->required();
      lp->callback([&]() { MakeLogPolar(name1, name2); });

      CLI::App* corlp = app.add_subcommand("corlp", "Correlate two images in log-polar space");
      corlp->add_option("--image1", name1, "First input image name")->required();
      corlp->add_option("--image2", name2, "Second input image name")->required();
      corlp->add_option("--out", name3, "Output name")->required();
      corlp->callback([&]() { CompareLogPolar(name1, name2, name3); });

      CLI::App* cor = app.add_subcommand("cor", "Correlate two images");
      cor->add_option("--image1", name1, "First input image name")->required();
      cor->add_option("--image2", name2, "Second input image name")->required();
      cor->add_option("--out", name3, "Output name")->required();
      cor->callback([&]() { Correlate(name1, name2, name3); });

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
