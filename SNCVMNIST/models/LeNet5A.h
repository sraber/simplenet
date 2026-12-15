#pragma once
// LeNet5A.h : LeNet-5 style network on 28x28 Cartesian input.
//
//  1 FilterLayer2D  28x28 -> 6 x 28x28, 5x5 kernels, tanh
//  2 poolAvg2D      -> 14x14
//  3 FilterLayer2D  -> 16 x 10x10, 5x5 kernels, tanh
//  4 poolAvg2D      -> 5x5
//  5 FilterLayer2D  -> 120 x 1x1, 5x5 kernels, ReLU
//  6 Flatten2D      -> 120
//  7 Layer          -> 84, ReLU
//  8 Layer          -> 10, softmax
//  9 Error layer    cross entropy
//
// The numbers are the DAG IDs, which are also the weight file numbers.

#include "iModelFactory.h"
#include "callbacks.h"

class LeNet5AModel : public ModelBase {
public:
   string Name() override { return "LeNet5A"; }
   string FileName() override { return "LeNet5/LeNet5A"; }
   ModelConfig Config() override {
      ModelConfig c;
      c.input = InputFormat::Cartesian;
      c.method = CorrMethod::FFT;
      c.type = CorrType::Flat;
      c.rows = 28;
      c.cols = 28;
      return c;
   }

   dag_list Build(bool restore, const string& path) override
   {
      dag_list L;

      optoADAM::B1 = 0.9;
      optoADAM::B2 = 0.999;
      optoLowPass::Momentum = 0.8;

      //typedef optoLowPass OPTO;
      typedef optoADAM OPTO;

      int l = 1; // Layer counter (DAG ID and weight file number)

      // Convolution Layer 1 -----------------------------------------
      // Type: FilterLayer2D
      int size_in  = Config().rows;
      int size_out = 28;
      int kern = 5;
      int chn_in = 1;
      int chn_out = 6;
      {
         auto pl = make_shared<FilterLayer2D>(clSize(size_in, size_in), chn_in, clSize(size_out, size_out), clSize(kern, kern), chn_out,
                              make_unique<actTanh>(),
                              Weights(restore, path, l, IWeightsToNormDist::Xavier, chn_in),
                              make_shared<OPTO>(),
                              false); // No bias - false -> use bias
         ApplyConvolution(pl);
         // First layer: no need for the gradient with respect to the input.
         L.push_back(make_shared<DAGConvoLayer>(l, pl, C, false));
      }
      l++;
      //---------------------------------------------------------------
      //
      // Pooling Layer 2 ----------------------------------------------
      // Type: poolAvg2D
      size_in  = size_out;
      size_out = 14;
      chn_in = chn_out;

      assert(!(size_in % size_out));
      L.push_back(make_shared<DAGConvoLayer>(l, make_shared<poolAvg2D>(clSize(size_in, size_in), chn_in, clSize(size_out, size_out)), C));
      l++;  //Need to account for each layer when restoring.
      //---------------------------------------------------------------

      // Convolution Layer 3 -----------------------------------------
      // Type: FilterLayer2D
      size_in  = size_out;
      size_out = 10;
      kern = 5;
      chn_in = chn_out;
      chn_out = 16;
      {
         auto pl = make_shared<FilterLayer2D>(clSize(size_in, size_in), chn_in, clSize(size_out, size_out), clSize(kern, kern), chn_out,
                              make_unique<actTanh>(),
                              Weights(restore, path, l, IWeightsToNormDist::Xavier, chn_in),
                              make_shared<OPTO>());
         ApplyConvolution(pl);
         L.push_back(make_shared<DAGConvoLayer>(l, pl, C));
      }
      l++;
      //---------------------------------------------------------------
      //
      // Pooling Layer 4 ----------------------------------------------
      // Type: poolAvg2D
      size_in  = size_out;
      size_out = 5;
      chn_in = chn_out;

      assert(!(size_in % size_out));
      L.push_back(make_shared<DAGConvoLayer>(l, make_shared<poolAvg2D>(clSize(size_in, size_in), chn_in, clSize(size_out, size_out)), C));
      l++;  //Need to account for each layer when restoring.
      //---------------------------------------------------------------

      // Convolution Layer 5 -----------------------------------------
      // Type: FilterLayer2D
      size_in = size_out;
      size_out = 1;
      kern = 5;
      chn_in = chn_out;
      chn_out = 120;
      {
         auto pl = make_shared<FilterLayer2D>(clSize(size_in, size_in), chn_in, clSize(size_out, size_out), clSize(kern, kern), chn_out,
                              make_unique<actReLU>(),
                              Weights(restore, path, l, IWeightsToNormDist::Xavier, chn_in),
                              make_shared<OPTO>());
         ApplyConvolution(pl);
         L.push_back(make_shared<DAGConvoLayer>(l, pl, C));
      }
      l++;
      //---------------------------------------------------------------

      // Flattening Layer 6 -------------------------------------------
      // Type: Flatten2D
      size_in  = size_out;
      chn_in = chn_out;
      size_out = size_in * size_in * chn_in;
      chn_out = 1;
      L.push_back(make_shared<DAGFlatten>(l, make_shared<Flatten2D>(clSize(size_in, size_in), chn_in), C));
      l++;
      //---------------------------------------------------------------

      //--------- setup the fully connected network -------------------------------------------------------------------------

      // Fully Connected Layer 7 ---------------------------------------
      // Type: ReLU
      size_in = size_out;
      size_out = 84;
      L.push_back(make_shared<DAGLayer>(l, make_shared<Layer>(size_in, size_out, make_unique<actReLU>(),
                              Weights(restore, path, l, IWeightsToNormDist::Kaiming, chn_in),
                              make_shared<OPTO>()), C));
      l++;
      //---------------------------------------------------------------
      // Fully Connected Layer 8 ---------------------------------------
      // Type: SoftMAX
      size_in = size_out;
      size_out = 10;
      L.push_back(make_shared<DAGLayer>(l, make_shared<Layer>(size_in, size_out, make_unique<actSoftMax>(),
                              Weights(restore, path, l, IWeightsToNormDist::Kaiming, chn_in),
                              make_shared<OPTO>()), C));
      l++;
      //---------------------------------------------------------------

      // Error Layer 9 ------------------------------------------------
      // Type: LossCrossEntropy
      AddErrorLayer(L, l, make_shared<LossCrossEntropy>(size_out, 1));
      //--------------------------------------------------------------

      return L;
   }
};
