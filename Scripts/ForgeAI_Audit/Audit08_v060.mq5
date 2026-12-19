//+------------------------------------------------------------------+
//|                                                  Audit08_v060.mq5|
//|                         ForgeAI Deep Learning Framework for MQL5 |
//|                          https://github.com/ikhode/forgeai           |
//|     Dual AGPL-3.0-only / Commercial      |
//+------------------------------------------------------------------+
#property copyright "ForgeAI Contributors"
#property link      "https://github.com/ikhode/forgeai"
#property version   "1.00"

#include <ForgeAI/ForgeAI.mqh>
#include "AuditHarness.mqh"

void OnStart() {
   AuditBegin("Audit08_v060_Features");

   //==================================================================
   // SECTION A: Layer Normalization (CLayerNorm)
   //==================================================================
   AuditSection("A. Layer Normalization (CLayerNorm)");

   CLayerNorm ln(1e-5, "test_ln");
   ln.Build(4);

   vector inLN; inLN.Init(4);
   inLN[0] = 10.0; inLN[1] = 20.0; inLN[2] = 30.0; inLN[3] = 40.0;

   vector outLN;
   ln.Forward(inLN, outLN, true);

   AuditCheck("CLayerNorm output size is 4", (int)outLN.Size() == 4);

   double meanLN = 0.0;
   for(int i = 0; i < 4; i++) meanLN += outLN[i];
   meanLN /= 4.0;
   AuditNear("CLayerNorm output mean close to 0.0", meanLN, 0.0, 1e-6);

   double varLN = 0.0;
   for(int i = 0; i < 4; i++) {
      double diff = outLN[i] - meanLN;
      varLN += diff * diff;
   }
   varLN /= 4.0;
   AuditNear("CLayerNorm output variance close to 1.0", varLN, 1.0, 1e-4);

   vector gradOutLN; gradOutLN.Init(4);
   gradOutLN[0] = 0.5; gradOutLN[1] = -0.2; gradOutLN[2] = 0.8; gradOutLN[3] = -0.1;

   vector gradInLN;
   ln.Backward(inLN, gradOutLN, gradInLN);
   AuditCheck("CLayerNorm grad_in size is 4", (int)gradInLN.Size() == 4);

   double hStep = 1e-6;
   for(int i = 0; i < 4; i++) {
      vector inPlus = inLN;  inPlus[i] += hStep;
      vector inMinus = inLN; inMinus[i] -= hStep;
      vector outPlus, outMinus;
      ln.Forward(inPlus, outPlus);
      ln.Forward(inMinus, outMinus);

      double numGrad = 0.0;
      for(int j = 0; j < 4; j++) {
         numGrad += gradOutLN[j] * ((outPlus[j] - outMinus[j]) / (2.0 * hStep));
      }
      double relErr = AuditRelErr(gradInLN[i], numGrad);
      AuditCheck(StringFormat("CLayerNorm Grad_in[%d] finite-diff match", i), relErr < 1e-4,
                 StringFormat("analytic=%.8f numeric=%.8f err=%.6f", gradInLN[i], numGrad, relErr));
   }

   //==================================================================
   // SECTION B: 1D Temporal Self-Attention (CAttentionLayer)
   //==================================================================
   AuditSection("B. 1D Temporal Self-Attention (CAttentionLayer)");

   CAttentionLayer attn("test_attn");
   attn.Build(4);

   vector inAttn; inAttn.Init(4);
   inAttn[0] = 0.5; inAttn[1] = -1.2; inAttn[2] = 0.8; inAttn[3] = 2.1;

   vector outAttn;
   attn.Forward(inAttn, outAttn, true);
   AuditCheck("CAttentionLayer output size is 4", (int)outAttn.Size() == 4);
   AuditFinite("CAttentionLayer out[0] is finite", outAttn[0]);

   // Verificación de gradientes por diferencias finitas
   vector gradOutAttn; gradOutAttn.Init(4);
   gradOutAttn[0] = 1.0; gradOutAttn[1] = -0.5; gradOutAttn[2] = 0.2; gradOutAttn[3] = -0.8;

   vector gradInAttn;
   attn.Backward(inAttn, gradOutAttn, gradInAttn);

   for(int i = 0; i < 4; i++) {
      vector inPlus = inAttn;  inPlus[i] += hStep;
      vector inMinus = inAttn; inMinus[i] -= hStep;
      vector outPlus, outMinus;
      attn.Forward(inPlus, outPlus);
      attn.Forward(inMinus, outMinus);

      double numGrad = 0.0;
      for(int j = 0; j < 4; j++) {
         numGrad += gradOutAttn[j] * ((outPlus[j] - outMinus[j]) / (2.0 * hStep));
      }
      double relErr = AuditRelErr(gradInAttn[i], numGrad);
      AuditCheck(StringFormat("CAttentionLayer Grad_in[%d] finite-diff match", i), relErr < 1e-4,
                 StringFormat("analytic=%.8f numeric=%.8f err=%.6f", gradInAttn[i], numGrad, relErr));
   }

   //==================================================================
   // SECTION B: 1D Temporal Self-Attention (CAttentionLayer)
   //==================================================================
   /*
   AuditSection("B. 1D Temporal Self-Attention (CAttentionLayer)");
   CAttentionLayer attn("test_attn");
   attn.Build(4);
   */

   AuditEnd();
}
