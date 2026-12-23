import unittest,numpy as np
from engine import demo,run,evaluate,worlds,forecast
class DomainTests(unittest.TestCase):
 def test_demo_reproducibility(self):
  r=run(demo());self.assertEqual(r,run(demo()));self.assertIn(r['status'],('Validated','Needs review'));self.assertTrue(0<=r['metrics']['Holdout fill rate %']<=100)
 def test_inventory_accounting(self):
  c=demo();c.update(initial_stock=10,holding_cost=1,shortage_cost=10,order_cost=0,capacity=1,lead_time=1)
  r=evaluate(1,np.array([[5,7]]),np.array([[False,False]]),c)
  self.assertAlmostEqual(r['mean_cost'],25);self.assertAlmostEqual(r['fill_rate_pct'],83.333,places=3)
 def test_independent_random_worlds(self):
  c=demo();m,sd,*_=forecast(c['history'],c['horizon']);a,b=worlds(m,sd,c,2),worlds(m,sd,c,3);self.assertFalse(np.array_equal(a[0],b[0]))
 def test_budget_bounds(self):
  c=demo();c['budget']=5;r=run(c);self.assertLessEqual(len(r['tables']['Search candidates']),5)
 def test_invalid(self):
  for change in [{'history':[1]*5},{'scenarios':0},{'lead_time':0},{'disruption_probability':2},{'seed':True}]:
   with self.assertRaises(ValueError):run(dict(demo(),**change))

 def test_tail_mean_discrete(self):
  from engine import upper_tail_mean
  self.assertAlmostEqual(upper_tail_mean([0,0,0,0,100],.7),100/1.5)
  self.assertAlmostEqual(upper_tail_mean([0,0,0,100],.9),100)
