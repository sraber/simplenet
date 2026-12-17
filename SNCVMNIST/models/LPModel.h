#pragma once
// LPModel.h : Log-polar models LP2 and LP3.
//
// The 28x28 image is converted to a 32x32 log-polar image (rows are angle,
// columns are log radius).  One full-size kernel per channel is correlated
// with it, giving a 32x4 output per channel.
//
//  1 FilterLayer2D  32x32 -> kern_per_chn x 32x4, 32x32 kernels, ReLU, no bias
//  2 poolAvg2D      -> 16x1
//  3 Flatten2D      -> 16 * kern_per_chn
//  4 Layer          -> hidden, hidden activation
//  5 Layer          -> 10, softmax
//  6 Error layer    cross entropy
//
// The numbers are the DAG IDs, which are also the weight file numbers.
//
// LP2 and LP3 are the same network with different settings, given to the
// constructor (see the Register lines in SNCVMNIST.cpp):
//    LP2: kern_per_chn 2, hidden 16, sigmoid,          softmax callback MCB1
//    LP3: kern_per_chn 3, hidden 32, leaky ReLU (0.01), no softmax callback

#include "iModelFactory.h"
#include "callbacks.h"
#include <functional>

class LPModel : public ModelBase {
   string name;
   string file_name;
   int kern_per_chn;
   int hidden;
   std::function<unique_ptr<iActive>()> hidden_act;
   bool softmax_callback;
public:
   LPModel(string _name, string _file_name, int _kern_per_chn, int _hidden,
           std::function<unique_ptr<iActive>()> _hidden_act, bool _softmax_callback = false) :
      name(_name),
      file_name(_file_name),
      kern_per_chn(_kern_per_chn),
      hidden(_hidden),
      hidden_act(_hidden_act),
      softmax_callback(_softmax_callback)
   {}

   string Name() override { return name; }
   string FileName() override { return file_name; }
   ModelConfig Config() override {
      ModelConfig c;
      c.input = InputFormat::LogPolar;  // Cartesian, LogPolar
      c.method = CorrMethod::FFT;       // Discrete, FFT
      c.type = CorrType::CyclicY;       // options: Flat, CyclicY

      // NOTE: Set the rows and columns to 32 when the input type is LogPolar
      //       and to 28 when the input type is Cartesian.
      //       This isn't a hard and fast rule.  This is what I was
      //       doing two years ago and now I can't remember why.  I need
      //       to check my notes.  For now I'll just follow what I was
      //       doing back then in 2023.

      c.rows = 32;
      c.cols = 32;
      return c;
   }

   dag_list Build(bool restore, const string& path) override
   {
      dag_list L;
      const ModelConfig cfg = Config();

      optoADAM::B1 = 0.9;
      optoADAM::B2 = 0.999;
      optoLowPass::Momentum = 0.8;

      //typedef optoLowPass OPTO;
      typedef optoADAM OPTO;

      // Convolution Layer 1 -----------------------------------------
      // Type: FilterLayer2D
      clSize size_in(cfg.rows, cfg.cols);
      clSize size_out(cfg.rows, 4);
      clSize size_kern(cfg.rows, cfg.cols);
      int chn_in = 1;
      int chn_out = kern_per_chn * chn_in;
      int l = 1; // Layer counter (DAG ID and weight file number)
      {
         auto pl = make_shared<FilterLayer2D>(size_in, chn_in, size_out, size_kern, kern_per_chn,
                              //make_unique<actLeakyReLU>(0.04),
                              make_unique<actReLU>(),
                              //make_unique<actLinear>(),
                              Weights(restore, path, l, IWeightsToNormDist::Kaiming, chn_in),
                              make_shared<OPTO>(),
                              true); // No bias. true/false  - REVIEW: Should flip the meaning of this switch.
         if (cfg.type == CorrType::Flat) {
             pl->SetConvolutionParameters(FilterLayer2D::ConvolutionType::CART, false, false);
         }
         else {
             pl->SetConvolutionParameters(FilterLayer2D::ConvolutionType::FFT, false, true);
         }
         ApplyConvolution(pl);
         pl->SetBackpropCallBack(MCB);
         // First layer: no need for the gradient with respect to the input.
         L.push_back(make_shared<DAGConvoLayer>(l, pl, C, false));
      }
      l++;
      //---------------------------------------------------------------
      // Pooling Layer 2 ----------------------------------------------
      // Type: poolAvg2D
      size_in = size_out;
      size_out.Resize(cfg.rows >> 1, 1);
      chn_in = chn_out;

      assert(!(size_in.rows % size_out.rows));
      assert(!(size_in.cols % size_out.cols));
      L.push_back(make_shared<DAGConvoLayer>(l, make_shared<poolAvg2D>(size_in, chn_in, size_out), C));
      l++;
      //---------------------------------------------------------------
      // Flattening Layer 3 -------------------------------------------
      // Type: Flatten2D
      size_in = size_out;
      chn_in = chn_out;
      int len_out = size_in.rows * size_in.cols * chn_in;
      chn_out = 1;
      {
         auto pl = make_shared<Flatten2D>(size_in, chn_in);
         pl->SetEvalPostActivationCallBack(ACB);
         L.push_back(make_shared<DAGFlatten>(l, pl, C));
      }
      l++;
      //---------------------------------------------------------------
      //
      //--------- setup the fully connected network -------------------------------------------------------------------------
      //
      // Fully Connected Layer 4 ---------------------------------------
      int len_in = len_out;
      len_out = hidden;
      L.push_back(make_shared<DAGLayer>(l, make_shared<Layer>(len_in, len_out, hidden_act(),
                              Weights(restore, path, l, IWeightsToNormDist::Kaiming, 1),
                              make_shared<OPTO>()), C));
      l++;
      //---------------------------------------------------------------
      // Fully Connected Layer 5 ---------------------------------------
      // Type: SoftMAX
      len_in = len_out;
      len_out = 10;
      {
         auto pl = make_shared<Layer>(len_in, len_out, make_unique<actSoftMax>(),
                              Weights(restore, path, l, IWeightsToNormDist::Kaiming, 1),
                              make_shared<OPTO>());
         if (softmax_callback) {
            pl->SetEvalPostActivationCallBack(MCB1);
         }
         L.push_back(make_shared<DAGLayer>(l, pl, C));
      }
      l++;
      //---------------------------------------------------------------

      // Error Layer 6 ------------------------------------------------
      // Type: LossCrossEntropy
      AddErrorLayer(L, l, make_shared<LossCrossEntropy>(len_out, 1));
      //--------------------------------------------------------------

      return L;
   }
};
