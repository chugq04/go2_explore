import math
import unittest
from exploration.search import astar,PathFollower


class SearchTests(unittest.TestCase):
    def test_corridor(self):
        def valid(p,q):return all(abs(a[1])<.2 and -.5<a[0]<2 for a in (p,q))
        path,info=astar((0,0,0),(1,0,0),valid)
        self.assertTrue(path,info)
        self.assertLess(abs(path[-1][0]-1),.17)
        self.assertTrue(all(valid(p,q) for p,q in zip(path,path[1:])))

    def test_barrier(self):
        def valid(p,q):return all(abs(a[1])<.2 and -.5<a[0]<.5 for a in (p,q))
        path,_=astar((0,0,0),(1,0,None),valid,max_expansions=2000)
        self.assertFalse(path)

    def test_exact_start_heading_can_leave_a_narrow_rotated_corridor(self):
        yaw=-.37324;c,s=math.cos(yaw),math.sin(yaw)
        def valid(p,q):
            # Only straight poses at the exact current heading fit. Requiring
            # a 21-degree initial in-place snap would incorrectly reject all goals.
            return all(abs(-s*a[0]+c*a[1])<.04 and -.3<c*a[0]+s*a[1]<1.5
                       and abs((a[2]-yaw+math.pi)%(2*math.pi)-math.pi)<1e-7 for a in (p,q))
        path,info=astar((0,0,yaw),(c,s,yaw),valid,resolution=.1)
        self.assertTrue(path,info)
        self.assertTrue(all(valid(a,b) for a,b in zip(path,path[1:])))
        self.assertEqual(path[0],(0.,0.,yaw))

    def test_unsafe_start_is_not_called_unreachable_goal(self):
        path,info=astar((0,0,.2),(1,0,None),lambda p,q:False)
        self.assertEqual(path,[]);self.assertEqual(info['reason'],'unsafe_start')
        self.assertEqual(info['expanded'],0)

    def test_exhausted_compute_budget_is_not_unreachability(self):
        path,info=astar((0,0,0),(10,10,0),lambda p,q:True,max_seconds=0.)
        self.assertFalse(path)
        self.assertEqual(info['reason'],'search_budget')

    def test_follower_stop(self):
        f=PathFollower();f.set_path([(0,0,0),(.2,0,0)])
        self.assertGreater(f.command((0,0,0),lambda p,q:True)[0],0)
        self.assertEqual(f.command((0,0,0),lambda p,q:False),(0.,0.,0.))

    def test_turn_primitive_does_not_chase_position_drift(self):
        f=PathFollower(.15,.2,separate_turns=True)
        f.set_path([(0,0,0),(0,0,math.pi/2),(0,.4,math.pi/2)])
        v,_,w=f.command((.08,0,.4),lambda p,q:True)
        self.assertEqual(v,0.);self.assertGreater(w,0.)
        v,_,w=f.command((.08,0,math.pi/2),lambda p,q:True)
        self.assertGreater(f.index,1)
        self.assertNotEqual(f.reason,'path_tracking_deviation')

    def test_translation_endpoint_heading_settles_without_chasing_xy(self):
        f=PathFollower(.15,.2,separate_turns=True)
        f.set_path([(0,0,0),(1,0,0)])
        v,_,w=f.command((.93,0,.3),lambda a,b:True)
        self.assertEqual(v,0.);self.assertLess(w,0.)
        # Small foot-placement drift after entering the arrival neighbourhood
        # must not make the controller spin towards a stale point behind it.
        v,_,w=f.command((.91,.035,.15),lambda a,b:True)
        self.assertEqual(v,0.);self.assertLess(w,0.)
        self.assertEqual(f.command((.91,.035,.05),lambda a,b:True),(0.,0.,0.))
        self.assertEqual(f.reason,'arrived')

    def test_large_turn_drift_stops_for_replanning(self):
        f=PathFollower();f.set_path([(0,0,0),(0,0,1.)])
        self.assertEqual(f.command((.3,0,0),lambda p,q:True),(0.,0.,0.))
        self.assertEqual(f.reason,'path_tracking_deviation')

    def test_reverse_disabled_by_default(self):
        f=PathFollower();f.set_path([(0,0,0),(-.2,0,0)])
        self.assertEqual(f.command((0,0,0),lambda p,q:True),(0.,0.,0.))
        self.assertEqual(f.reason,'reverse_primitive_requires_replan')

    def test_reverse_can_be_enabled_explicitly(self):
        f=PathFollower(allow_reverse=True);f.set_path([(0,0,0),(-.2,0,0)])
        self.assertLess(f.command((0,0,0),lambda p,q:True)[0],0)


if __name__=='__main__':unittest.main()
