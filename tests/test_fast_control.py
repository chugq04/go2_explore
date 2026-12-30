import unittest
from exploration.search import PathFollower
from mapping.drive import constrain_command

class FastTests(unittest.TestCase):
    def command(self,x,valid,guard=lambda p:True):
        f=PathFollower(.5,.2,horizon=1.12,separate_turns=True)
        f.set_path([(0.,0.,0.),(3.,0.,0.)])
        return f.command((x,0.,0.),valid,cruise_ok=guard)
    def test_brake_before_corner(self):
        valid=lambda a,b:True
        self.assertEqual([self.command(x,valid)[0] for x in [0.,2.1,2.7,2.98]],[.5,.25,.15,0.])
        self.assertEqual(self.command(0.,valid,lambda p:False)[0],.15)
    def test_three_sweeps(self):
        checked=[]
        def valid(a,b):checked.append(b);return True
        self.assertEqual(self.command(0.,valid)[0],.5)
        self.assertEqual(len(checked),3)
        self.assertTrue(all(b[0]>=.8 for b in checked))
        self.assertEqual({b[1] for b in checked},{0.,.045,-.045})
    def test_blocked_fast_respects_lower_speed_checks(self):
        for bound,speed in ((.4,.25),(.2,.15),(.1,0.)):
            self.assertEqual(self.command(0.,lambda a,b:b[0]<=bound)[0],speed)
        self.assertEqual(self.command(0.,lambda a,b:b[1]<=0.)[0],.25)
    def test_prism_never_ignores_new_hit_or_unknown(self):
        from exploration.envelope_map import EnvelopeVoxelMap
        m=EnvelopeVoxelMap((-2.,-2.,-.2),.05,(80,80,54),profile='general_fast')
        m.free.fill(1);m.support_hits.fill(3);a=(0.,0.,0.);b=(.8,0.,0.)
        self.assertTrue(m.check_segment(a,b).details['continuous_free_prism'])
        cell=tuple(m.world_to_grid([.6,0.,.3]));m.free[cell]=0
        self.assertFalse(m.check_segment(a,b))
        m.free[cell]=1;m.hits[cell]=1
        self.assertFalse(m.check_segment(a,b))
    def test_separate_commands(self):
        self.assertEqual(constrain_command((.6,0.,0.),'general_fast'),(.5,0.,0.))
        self.assertEqual(constrain_command((.5,0.,.3),'general_fast'),(0.,0.,.2))
        self.assertEqual(constrain_command((.5,0.,0.),'general_cruise'),(.25,0.,0.))
