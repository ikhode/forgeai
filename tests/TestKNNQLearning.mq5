//+------------------------------------------------------------------+
//|                                        TestKNNQLearning.mq5      |
//|                         ForgeAI Deep Learning Framework for MQL5 |
//|                          https://github.com/ikhode/forgeai       |
//|     Dual AGPL-3.0-only / Commercial      |
//+------------------------------------------------------------------+
//  Suite for rl/KNNQLearning.mqh: non-parametric continuous Q-Learning.
//  Deterministic checks: no assertions depend on MathRand().
#include <ForgeAI/rl/KNNQLearning.mqh>

int g_pass = 0;
int g_fail = 0;

void Check(const string name, const bool ok)
{
   Print("Test ", name, ": ", ok ? "PASS" : "FAIL");
   if(ok) g_pass++;
   else   g_fail++;
}

void RunKNNQLearningSuite()
{
   //--- 1. Init rejects invalid configuration
   CKNNQLearning bad;
   bool ok1 = (!bad.Init(0, 2) && !bad.Init(2, 0) && !bad.Init(2, 2, 0) && !bad.Init(2, 2, 3, 0));
   Check("[1] Init rejects invalid dims/capacity", ok1);

   //--- 2. Init accepts a valid configuration
   CKNNQLearning agent;
   bool ok2 = (agent.Init(3, 2, 3, 100)
               && agent.GetStateDim() == 3
               && agent.GetNumActions() == 2
               && agent.GetNodeCount() == 0);
   Check("[2] Init valid configuration", ok2);

   //--- 3. Empty memory returns zero Q-values for every action
   double s3[3] = {0.0, 0.0, 0.0};
   double q3[];
   agent.GetQValues(s3, q3);
   bool ok3 = (ArraySize(q3) == 2 && q3[0] == 0.0 && q3[1] == 0.0);
   Check("[3] Empty memory -> zero Q-values", ok3);

   //--- 4. A single prototype reproduces its stored Q-values exactly
   double init_q[2] = {0.25, -0.5};
   int idx4 = agent.AddStateNode(s3, init_q);
   double q4[];
   agent.GetQValues(s3, q4);
   bool ok4 = (idx4 == 0 && agent.GetNodeCount() == 1
               && MathAbs(q4[0] - 0.25) < 1e-12
               && MathAbs(q4[1] + 0.5) < 1e-12);
   Check("[4] Single node interpolation is exact", ok4);

   //--- 5. Two more prototypes; kernel weights must be normalised
   double s5a[3] = {1.0, 0.0, 0.0};
   double s5b[3] = {0.0, 1.0, 0.0};
   double q5[2] = {0.1, 0.9};
   agent.AddStateNode(s5a, q5);
   agent.AddStateNode(s5b, q5);
   double probe[3] = {0.4, 0.4, 0.2};
   SKNNQueryResult res5[];
   int k5 = agent.QueryKNN(probe, res5);
   double wsum = 0.0;
   for(int i = 0; i < k5; i++) wsum += res5[i].weight;
   bool ok5 = (k5 == 3 && MathAbs(wsum - 1.0) < 1e-12 && agent.GetNodeCount() == 3);
   Check("[5] QueryKNN returns K and normalised weights", ok5);

   //--- 6. Greedy policy picks the argmax action
   int a6 = agent.SelectAction(s5a, RL_POLICY_GREEDY);
   bool ok6 = (a6 == 1 && agent.GetPolicy() == RL_POLICY_EPSILON_GREEDY);
   Check("[6] Greedy policy selects argmax", ok6);

   //--- 7. Softmax policy returns a valid action index
   int a7 = agent.SelectAction(probe, RL_POLICY_SOFTMAX);
   bool ok7 = (a7 >= 0 && a7 < agent.GetNumActions());
   Check("[7] Softmax policy in action range", ok7);

   //--- 8. Terminal update: no bootstrap, Q stays within [reward]
   CKNNQLearning term;
   term.Init(2, 2, 3, 50);
   double s8[2] = {0.0, 0.0};
   for(int i = 0; i < 40; i++) term.Update(s8, 0, 1.0, s8, true);
   double q8[];
   term.GetQValues(s8, q8);
   bool ok8 = (q8[0] >= 0.9 && q8[0] <= 1.0 + 1e-9 && q8[1] == 0.0);
   Check("[8] Terminal update bounded by reward", ok8);

   //--- 9. Non-terminal update bootstraps beyond the raw reward
   CKNNQLearning boot;
   boot.Init(2, 2, 3, 50);
   for(int i = 0; i < 60; i++) boot.Update(s8, 0, 1.0, s8, false);
   double q9[];
   boot.GetQValues(s8, q9);
   bool ok9 = (q9[0] > 1.5 && boot.GetTotalUpdates() == 60);
   Check("[9] Non-terminal update bootstraps", ok9);

   //--- 10. Distant state beyond the novelty threshold creates a prototype
   CKNNQLearning nov;
   nov.Init(2, 2, 3, 50);
   double near_s[2] = {0.0, 0.0};
   double far_s[2]  = {5.0, 5.0};
   nov.Update(near_s, 0, 1.0, near_s, false);
   int nodes_before = nov.GetNodeCount();
   nov.Update(far_s, 0, 1.0, far_s, false);
   bool ok10 = (nodes_before == 1 && nov.GetNodeCount() == 2);
   Check("[10] Novelty threshold creates node", ok10);

   //--- 11. Binary persistence round-trip is exact
   agent.Save("Temp/knq_test.bin");
   CKNNQLearning clone;
   clone.Init(3, 2, 3, 100);
   bool ok11 = (clone.Load("Temp/knq_test.bin") && clone.GetNodeCount() == agent.GetNodeCount());
   if(ok11) {
      double qa[], qb[];
      clone.GetQValues(s3, qa);
      agent.GetQValues(s3, qb);
      ok11 = (ArraySize(qa) == 2
              && qa[0] == qb[0] && qa[1] == qb[1]
              && MathAbs(clone.GetEpsilon() - agent.GetEpsilon()) < 1e-12);
   }
   Check("[11] Save/Load preserves memory", ok11);
   FileDelete("Temp/knq_test.bin");

   //--- 12. Memory is capped by LRU eviction
   CKNNQLearning capped;
   capped.Init(2, 2, 3, 10);
   double q12[2] = {0.0, 0.0};
   for(int i = 0; i < 15; i++) {
      double st[2] = {(double)i, (double)(i * 2)};
      capped.AddStateNode(st, q12);
   }
   bool ok12 = (capped.GetNodeCount() == 10 && capped.GetNodeCount() <= 10);
   Check("[12] Capacity capped by eviction", ok12);

   //--- 13. Epsilon decays towards epsilon_min and never below it
   CKNNQLearning eps;
   eps.Init(2, 2, 3, 50);
   eps.SetEpsilon(0.9);
   eps.SetEpsilonMin(0.1);
   eps.SetEpsilonDecay(0.5);
   for(int i = 0; i < 10; i++) eps.Update(s8, 0, 1.0, s8, false);
   bool ok13 = (MathAbs(eps.GetEpsilon() - 0.1) < 1e-12);
   Check("[13] Epsilon decays to epsilon_min", ok13);

   PrintFormat("Results: %d passed, %d failed.", g_pass, g_fail);
}

//+------------------------------------------------------------------+
//| Script entry point (tests/ convention)                           |
//| Define FORGEAI_TEST_NO_ENTRY before including this file to reuse  |
//| the suite from an EA/indicator harness.                          |
//+------------------------------------------------------------------+
#ifndef FORGEAI_TEST_NO_ENTRY
void OnStart()
{
   RunKNNQLearningSuite();
}
#endif
