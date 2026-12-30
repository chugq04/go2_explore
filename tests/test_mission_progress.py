import unittest
from exploration.mission_progress import MissionProgress

class ProgressTests(unittest.TestCase):
    def test_repeat_is_diagnostic_not_completion(self):
        p=MissionProgress({'min_repeat_cells_per_m':120})
        for i in range(250):
            reason=p.update(i*.2,(abs(i%80-40)*.1,0,0),i)
            if reason:break
        self.assertIsNone(reason)
        self.assertGreater(p.repeated,0.)
        self.assertGreaterEqual(p.distance,12.)
        self.assertEqual(p.update(99,(0,0,0),99999),reason)
    def test_new_area_and_useful_revisit(self):
        for useful in (False,True):
            p=MissionProgress({'min_repeat_cells_per_m':120})
            for i in range(240):
                x=abs(i%80-40) if useful else i
                self.assertIsNone(p.update(i*.2,(x*.1,0,0),i*30 if useful else i))
    def test_budget_independent_of_votes(self):
        p=MissionProgress({'exploration_distance_limit_m':2.})
        for i in range(21):reason=p.update(i,(i*.1,0,0),i*10000)
        self.assertEqual(reason,'exploration_distance_budget')
    def test_long_lap_does_not_trigger_return(self):
        p=MissionProgress({'stop_on_long_loop':True})
        for i in range(120):self.assertIsNone(p.update(i,(i*.1,0.,0.),i*100))
        for i in range(120):reason=p.update(120+i,(11.9-i*.1,0.,0.),12000+i*100)
        self.assertIsNone(reason)

    def test_u_turn_on_parallel_aisle_is_not_a_new_leg(self):
        from exploration.mission_progress import doubles_back
        h=[[i,i/10.,0.,0.] for i in range(41)];p=(4.,0.,0.)
        self.assertTrue(doubles_back(h,p,[p,(4.,0.,3.14),(1.,.5,3.14)]))
        self.assertFalse(doubles_back(h,p,[p,(4.,3.,1.57)]))
        self.assertFalse(doubles_back(h,p,[p,(6.,0.,0.)]))

    def test_turn_jitter_not_distance(self):
        p=MissionProgress({'exploration_distance_limit_m':1.})
        for i in range(1000):p.update(i,(.01*(-1)**i,0,i*.1),i)
        self.assertEqual(p.distance,0.)
