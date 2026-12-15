#pragma once
// DAG.h : Header-only directed acyclic graph (DAG) objects.
//
// A model is built as a list of iDAG.  Eval is called on each object in
// list order for the forward pass, and BackProp in reverse order for the
// backward pass.  Objects pass data to each other through DAGContext objects
// that are shared between them.
//
// Moved from SNBranchMNIST.cpp (issue #19).  Model-specific DAG objects and
// contexts (ErrorContext, ExitContext, DAGErrorStatsLayer, DAGExitTest, ...)
// stay in SNBranchMNIST.cpp.

#include <Layer.h>
#include <cassert>
#include <functional>
#include <memory>

// Data shared between DAG objects.
//    v : forward vector (fully connected side).
//    g : gradient row vector (fully connected side).
//    m : forward and backward matrices (convolution side).
class DAGContext
{
public:
   ColVector v;
   RowVector g;
   vector_of_matrix m;
   DAGContext() : m(1) {}
   void Reset() {
      m.resize(1);
      v.resize(0);
      g.resize(0);
   }
};

class iDAG {
public:
   virtual ~iDAG() = 0;
   virtual void Eval() = 0;
   virtual void BackProp() = 0;
   virtual void Update(double eta) = 0;
   virtual void Save(shared_ptr<iPutWeights> _pOut) = 0;
   virtual void StashWeights() = 0;
   virtual void ApplyStash() = 0;
   virtual  int GetID() = 0;
};
inline iDAG::~iDAG() {}

// Wraps an iConvoLayer (convolution or pooling).  Works on Context.m.
class DAGConvoLayer : public iDAG
{
public:
   unsigned int ID;
   shared_ptr<iConvoLayer> pLayer;
   DAGContext& Context;
   // Set false on the first layer of a network to skip computing the
   // gradient with respect to the input, which nothing uses.
   bool WantBackpropGrad;

   DAGConvoLayer(unsigned int id, shared_ptr<iConvoLayer> _pLayer, DAGContext& _pContext, bool want_backprop_grad = true) :
      ID(id),
      pLayer(std::move(_pLayer)),
      Context(_pContext),
      WantBackpropGrad(want_backprop_grad)
   {}

   shared_ptr<iConvoLayer> GetLayer() { return pLayer; }

   // iDAG implementation
   void Eval() {
      Context.m = pLayer->Eval(Context.m);
   }
   void BackProp() {
      Context.m = pLayer->BackProp(Context.m, WantBackpropGrad);
   }
   void Update(double eta) { pLayer->Update(eta); }
   void Save(shared_ptr<iPutWeights> _pOut) { pLayer->Save(_pOut); }
   void StashWeights() {
      auto ist = dynamic_pointer_cast<iStash>(pLayer);
      if (ist) { ist->StashWeights(); }
   }
   void ApplyStash() {
      auto ist = dynamic_pointer_cast<iStash>(pLayer);
      if (ist) { ist->ApplyStash(); }
   }
   int GetID() { return ID; }
   //--------------------------------------
};

// Wraps Flatten2D.  Eval: Context.m -> Context.v.  BackProp: Context.g -> Context.m.
class DAGFlatten : public iDAG
{
   shared_ptr<iConvoLayer> pLayer;
   DAGContext& Context;
public:
   unsigned int ID;
   DAGFlatten(unsigned int id, shared_ptr<iConvoLayer> _pLayer, DAGContext& _pContext1 ) :
      ID(id),
      pLayer(std::move(_pLayer)),
      Context(_pContext1)
   {}
   shared_ptr<iConvoLayer> GetLayer() { return pLayer; }
   void Eval() {
      Context.v = pLayer->Eval(Context.m)[0].col(0);
   }
   void BackProp() {
      vector_of_matrix t(1);
      t[0] = Context.g;
      // REVIEW: Note here that I am trying to use the VOM of the forward
      //         pass for the backward pass as well.
      Context.m = pLayer->BackProp(t);
   }
   void Update(double eta) { pLayer->Update(eta); }
   void Save(shared_ptr<iPutWeights> _pOut) { pLayer->Save(_pOut); }
   void StashWeights() {}
   void ApplyStash() {}
   int GetID() { return ID; }
};

// Wraps an iLayer (fully connected).  Works on Context.v and Context.g.
class DAGLayer : public iDAG
{
   shared_ptr<iLayer> pLayer;
   DAGContext& Context;
public:
   unsigned int ID;
   DAGLayer(unsigned int id, shared_ptr<iLayer> _pLayer, DAGContext& _pContext) :
      ID(id),
      pLayer( std::move(_pLayer) ),
      Context( _pContext)
   {}
   shared_ptr<iLayer> GetLayer() { return pLayer; }
   void Eval() {
      Context.v = pLayer->Eval(Context.v);
   }
   void BackProp() {
      Context.g = pLayer->BackProp(Context.g);
   }
   void Update(double eta) { pLayer->Update(eta); }
   void Save(shared_ptr<iPutWeights> _pOut) { pLayer->Save(_pOut); }
   void StashWeights() {
      auto ist = dynamic_pointer_cast<iStash>(pLayer);
      if (ist) { ist->StashWeights(); }
   }
   void ApplyStash() {
      auto ist = dynamic_pointer_cast<iStash>(pLayer);
      if (ist) { ist->ApplyStash(); }
   }
   int GetID() { return ID; }
};

// REVIEW: Maybe make something called a stash object or context.  It holds a reference to the
//         input data.  Then make a CopyStash object.  This DAG object can be place right after
//         an exit test so the copy to context only happens if needed.

// Copies Context1.m to Context2.m on Eval.
class DAGConvoContextCopy : public iDAG
{
   DAGContext& Context1;
   DAGContext& Context2;
public:
   unsigned int ID;
   DAGConvoContextCopy(unsigned int id, DAGContext& _pContext1, DAGContext& _pContext2) :
      ID(id),
      Context1(_pContext1),
      Context2(_pContext2)
   {}
   void Eval() {
      Context2.m = Context1.m;
   }
   void BackProp() {}
   void Update(double eta) { }
   void Save(shared_ptr<iPutWeights> _pOut) {}
   void StashWeights() {}
   void ApplyStash() {}
   int GetID() { return ID; }
};

// Copies Context1.v to Context2.v on Eval.
class DAGContextCopy : public iDAG
{
   DAGContext& Context1;
   DAGContext& Context2;
public:
   unsigned int ID;
   DAGContextCopy(unsigned int id, DAGContext& _pContext1, DAGContext& _pContext2) :
      ID(id),
      Context1(_pContext1),
      Context2(_pContext2)
   {}
   void Eval() {
      Context2.v = Context1.v;
   }
   void BackProp() {}
   void Update(double eta) { }
   void Save(shared_ptr<iPutWeights> _pOut) {}
   void StashWeights() {}
   void ApplyStash() {}
   int GetID() { return ID; }
};

// Eval: Context2.v += Context1.v.  BackProp: gradient is split equally.
class DAGAdd : public iDAG
{
   DAGContext& Context1;
   DAGContext& Context2;
public:
   unsigned int ID;
   // Note: The contexts are assigned at creation time.  They can't be accessed until
   //       Eval is called.
   DAGAdd(unsigned int id, DAGContext& _pContext1, DAGContext& _pContext2) :
      ID(id),
      Context1(_pContext1),
      Context2(_pContext2)
   {}
   void Eval() {
      assert( static_cast<int>(Context1.v.size()) == static_cast<int>(Context2.v.size()) );
      Context2.v += Context1.v;
   }
   void BackProp() {
      assert(static_cast<int>(Context1.g.size()) == static_cast<int>(Context2.g.size()));
      Context2.g /= 2.0;
      Context1.g = Context2.g;
   }
   void Update(double eta) { }
   void Save(shared_ptr<iPutWeights> _pOut) {}
   void StashWeights() {}
   void ApplyStash() {}
   int GetID() { return ID; }
};

// Running average of Context1.v into ContextAvg.v.  The count N is shared by
// all DAGCompAvg objects and is reset on BackProp.
class DAGCompAvg : public iDAG
{
   DAGContext& Context1;
   DAGContext& ContextAvg;
   inline static unsigned int N = 0;
public:
   unsigned int ID;
   // Note: The contexts are assigned at creation time.  They can't be accessed until
   //       Eval is called.
   DAGCompAvg(unsigned int id, DAGContext& _pContext1, DAGContext& _pContextAvg) :
      ID(id),
      Context1(_pContext1),
      ContextAvg(_pContextAvg)
   {}
   void Eval() {
      N++;
      int s = static_cast<int>(Context1.v.size());
      runtime_assert( s == static_cast<int>(ContextAvg.v.size()));
      double a = 1.0 / (double)(N);
      double b = 1.0 - a;

      ContextAvg.v = a * Context1.v + b * ContextAvg.v;
   }
   void BackProp() {
      N = 0;
      Context1.g = ContextAvg.g;
   }
   void Update(double eta) { }
   void Save(shared_ptr<iPutWeights> _pOut) {}
   void StashWeights() {}
   void ApplyStash() {}
   int GetID() { return ID; }
};

// Eval and BackProp are supplied as lambdas.
class DAGLambdaLayer : public iDAG
{
   std::function<void()> EvalLambda;
   std::function<void()> BackPropLambda;
public:
   unsigned int ID;
   DAGLambdaLayer(unsigned int id, std::function<void()> eval_lambda, std::function<void()> bd_lambda ) :
      ID(id),
      EvalLambda(eval_lambda),
      BackPropLambda(bd_lambda)
   {}

   void Eval() {
      EvalLambda();
   }
   void BackProp() {
      BackPropLambda();
   }
   void Update(double eta) { }
   void Save(shared_ptr<iPutWeights> _pOut) {}
   void StashWeights() {}
   void ApplyStash() {}
   int GetID() { return ID; }
};

// Wraps an iLossLayer.  Eval computes the loss of Context.v against Label and
// keeps it (see GetLoss).  BackProp puts the loss gradient in Context.g.
// Label is held by reference so the caller can change it between samples.
// For per-output accuracy statistics use DAGErrorStatsLayer (SNBranchMNIST).
class DAGErrorLayer : public iDAG
{
   shared_ptr<iLossLayer> pLossLayer;
   DAGContext& Context;
   const ColVector& Label;
   double Loss;
public:
   unsigned int ID;
   DAGErrorLayer(unsigned int id, shared_ptr<iLossLayer> _pLayer, DAGContext& _pContext, const ColVector& _label) :
      pLossLayer(std::move(_pLayer)),
      Context(_pContext),
      Label(_label),
      Loss(0.0),
      ID(id)
   {}
   void Eval() {
      assert(Context.v.size() == Label.size());
      Loss = pLossLayer->Eval(Context.v, Label);
   }
   void BackProp() {
      Context.g = pLossLayer->LossGradient();
   }
   double GetLoss() { return Loss; }
   void Update(double eta) { }
   void Save(shared_ptr<iPutWeights> _pOut) {}
   void StashWeights() {}
   void ApplyStash() {}
   int GetID() { return ID; }
};
