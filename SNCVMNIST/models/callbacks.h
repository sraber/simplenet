#pragma once
// callbacks.h : Debug callback sinks for SNCVMNIST models.
//
// Layers in Layer.h call an iCallBackSink at points in Eval and BackProp
// (see SetEvalPostActivationCallBack, SetBackpropCallBack, ...).  The sinks
// below pick properties out of the map they are given and print or save them.
//
// The global sink pointers are null by default, so nothing fires.  To turn
// one on, uncomment its make_shared.  A model can also create its own sink
// and hook it to a layer in its Build function.

#include <Layer.h>
#include <iostream>
#include <map>
#include <memory>
#include <string>

class myAveFlattenCallBack : public iCallBackSink
{
   Matrix avg;
   bool bFirst = true;
   iColVector counts;
   string file_path;  // Need this becuse the global is gone by the time destructor is called.
public:
   inline static int label = 0;
   myAveFlattenCallBack( string fp ) : counts(10), file_path(fp) {
      counts.setConstant(1);
   }
   ~myAveFlattenCallBack() {
      OWeightsCSVFile o(file_path, "avg");
      o.Write(avg, 0);
   }
   // Inherited via iCallBackSink
   void Properties(std::map<string, CallBackObj>& props) override
   {
      const vector_of_matrix& z = props["Z"].vm.get();
      if (bFirst) {
         bFirst = false;
         int rows = z[0].rows();
         avg.resize(rows, 10);
         avg.setZero();
      }
      // REVIEW: One problem now is that all patterns are averaged, even ones that don't lead to
      //         a correct answer.  Hard to stop this using this debugging mechanism becuse here
      //         we do not yet know if the answer is correct or not.
      double a = 1.0 / counts[label];
      double b = 1.0 - a;
      counts[label] += 1;

      avg.col(label) = a * z[0].col(0) + b * avg.col(label);
   }
};
inline shared_ptr<iCallBackSink> ACB;// = make_shared<myAveFlattenCallBack>(path);

class myVMCallBack : public iCallBackSink
{
   string w;
public:
   myVMCallBack(string what) { w = what; }
   // Inherited via iCallBackSink
   void Properties(std::map<string, CallBackObj>& props) override
   {
      if (props["ID"].i == FilterLayer2D::Backprop1) {
         const vector_of_matrix& z = props[w].vm.get();
         cout << w << ":" << endl;
         int count = 0;
         for (auto m : z) {
            cout << count++ << ": " << m.norm() << " | " << endl;
         }
         // For examining the Jacobian of the Spectral Pool.
         //cout << "Norm J:" << endl << props["J"].m.get() << endl;
      }
   }
};

class myMCallBack : public iCallBackSink
{
   string w;
public:
   myMCallBack(string what) { w = what; }
   // Inherited via iCallBackSink
   void Properties(std::map<string, CallBackObj>& props) override
   {
      const ColVector& z = props[w].cv.get();
      //cout << w << ":" << endl;

         cout << z.transpose() << endl;

      // For examining the Jacobian of the Spectral Pool.
      //cout << "Norm J:" << endl << props["J"].m.get() << endl;
   }
};

inline shared_ptr<iCallBackSink> MCB; // = make_shared<myVMCallBack>("dW");
inline shared_ptr<iCallBackSink> MCB1;// = make_shared<myMCallBack>("Z");
inline shared_ptr<iCallBackSink> MCB2;// = make_shared<myMCallBack>("J");
