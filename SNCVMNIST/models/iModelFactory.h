#pragma once
// iModelFactory.h : Interface that every SNCVMNIST model implements.
//
// Each model lives in its own header in this folder.  A model says how its
// input is prepared (Config) and builds one DAG list (Build).  SNCVMNIST.cpp
// registers the models by name and picks one from the command line
// (--model=<name>).
//
// The DAG objects in the list hold references to the model's DAGContext and
// label, so the model object must outlive the list it builds.  The model
// objects live in the registry for the whole run.

#include <Layer.h>
#include <DAG.h>
#include <string>
#include <memory>
#include <vector>

// How the 28x28 MNIST image is turned into the network input.
enum class InputFormat { Cartesian, LogPolar };
// How FilterLayer2D computes its correlations.
enum class CorrMethod { Discrete, FFT };
// Flat: ordinary linear correlation.  CyclicY: cyclic in the row direction
// (for log-polar input, where a row shift is a rotation of the image).
enum class CorrType { Flat, CyclicY };

struct ModelConfig {
   InputFormat input = InputFormat::Cartesian;
   CorrMethod method = CorrMethod::FFT;
   CorrType type = CorrType::Flat;
   int rows = 28;   // Network input size.
   int cols = 28;
};

typedef std::vector< shared_ptr<iDAG> > dag_list;

class iModelFactory {
public:
   virtual ~iModelFactory() = 0;
   // Short name used on the command line, e.g. "LP3".
   virtual string Name() = 0;
   // Prefix of the weight files in the weights folder, e.g. "LP3/LP3C1".
   virtual string FileName() = 0;
   virtual ModelConfig Config() = 0;
   // Build the network.  restore = true reads the weights from path.
   virtual dag_list Build(bool restore, const string& path) = 0;
   // The input image goes in Context().m[0].  After Eval the network
   // output is in Context().v.
   virtual DAGContext& Context() = 0;
   // The label read by the error layer.  Set it before Eval.
   virtual ColVector& Label() = 0;
   // Loss of the last Eval.
   virtual double Loss() = 0;
};
inline iModelFactory::~iModelFactory() {}

// Holds what the DAG objects reference, plus helpers for Build.
// A model derives from this and writes Name, FileName, Config and Build.
class ModelBase : public iModelFactory {
protected:
   DAGContext C;
   ColVector label;
   shared_ptr<DAGErrorLayer> pErr;

   // Read the weights from file, or initialize new ones.
   shared_ptr<iGetWeights> Weights(bool restore, const string& path, int id,
                                   IWeightsToNormDist::InitType init, int channels) {
      if (restore) {
         return make_shared<IOWeightsBinaryFile>(path, FileName() + "." + to_string(id));
      }
      return make_shared<IWeightsToNormDist>(init, channels);
   }

   // Set the correlation method and type from Config().
   void ApplyConvolution(shared_ptr<FilterLayer2D> pl) {
      ModelConfig cfg = Config();
      pl->SetConvolutionParameters(cfg.method == CorrMethod::FFT ? FilterLayer2D::FFT : FilterLayer2D::CART,
                                   cfg.type == CorrType::CyclicY, false);
   }

   // Add the error (loss) layer at the end of the list.
   void AddErrorLayer(dag_list& L, int id, shared_ptr<iLossLayer> loss) {
      pErr = make_shared<DAGErrorLayer>(id, loss, C, label);
      L.push_back(pErr);
   }

public:
   DAGContext& Context() override { return C; }
   ColVector& Label() override { return label; }
   double Loss() override { return pErr ? pErr->GetLoss() : 0.0; }
};
