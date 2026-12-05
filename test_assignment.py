import math
import unittest
import numpy as np
import market as m
from task3_mc import improve
from task1_vi import solve as vi
from task2_pi import solve as pi

class Checks(unittest.TestCase):
    def test_settlement(self):
        self.assertEqual(m.settle(25,-1600), (23,-math.expm1(-.05*23.4)))
        self.assertEqual(m.settle(29,2000)[0],m.HIGH)
        self.assertEqual(m.settle(20,-800)[0],m.LOW)
        self.assertEqual(m.settle(22,-2000)[0],20)
        self.assertEqual(len(m.PAIRS),29)
        self.assertNotIn(2,m.ACTIONS[23])

    def test_kernel(self):
        r, p = m.kernel()
        for x,a in m.PAIRS:
            self.assertAlmostEqual(p[x-m.L,a].sum(),1,places=12)
        self.assertAlmostEqual(p[0,0,-2],.55)
        self.assertAlmostEqual(p[29-m.L,1,-1],.63)
        self.assertAlmostEqual(r[0,0],.45*(-math.expm1(-.05*21))+.55*(-math.expm1(-.05*19.2)))

    def test_first_visit(self):
        q, counts = dict.fromkeys(m.PAIRS,0.), dict.fromkeys(m.PAIRS,0)
        policy = [1]*len(m.GRID)
        improve([(25,0,.2),(26,1,.3),(25,0,.4)],q,counts,policy)
        self.assertAlmostEqual(q[25,0],.2+m.GAMMA*.3+m.GAMMA**2*.4)
        self.assertEqual(counts[25,0],1)
        self.assertEqual(policy[0],1)

    def test_epsilon_evaluation(self):
        policy = [0]*len(m.GRID)
        v = m.evaluate(policy,.20)
        q = m.q_values(v)
        for x in m.GRID:
            row = q[x-m.L,list(m.ACTIONS[x])]
            self.assertAlmostEqual(v[x-m.L],.8*row[0]+.2*row.mean(),places=11)

    def test_optimality(self):
        one,two = vi(),pi()
        self.assertLess(max(abs(np.subtract(one["values"],two["values"]))),2e-9)
        self.assertEqual(one["policy"],two["policies"][-1])
        self.assertTrue(np.all(np.diff(two["trace"]) >= -1e-12))

if __name__ == "__main__":
    unittest.main()
