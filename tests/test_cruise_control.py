"""Pure geometry/control checks for opt-in measured forward cruise."""
from pathlib import Path
import sys,json,unittest,math
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from exploration.cruise import CruiseEnvelope
from exploration.body_envelope import BodyEnvelope
from exploration.search import PathFollower
from mapping.drive import constrain_command
from exploration.view_coverage import _aggregate_sum


class CruiseTests(unittest.TestCase):
    def follower(self):
        f=PathFollower(.25,.2,horizon=1.12,separate_turns=True,allow_reverse=False,
                       heading_tolerance=.035,turn_threshold=.075,turn_release=.025)
        f.set_path([(0.,0.,0.),(3.,0.,0.)]);return f

    def test_measured_cruise_keeps_all_margins_and_legacy_expansion(self):
        e=CruiseEnvelope();old=BodyEnvelope('general_slow')
        self.assertEqual(vars(e.margins),vars(old.margins))
        self.assertGreater(e.summary()['width_m'],old.summary()['width_m'])
        self.assertGreater(e.summary()['width_m'],.514)
        for lo,hi in old.primitives:
            self.assertTrue(np.any((e.primitives[:,0]<=lo+1e-12).all(1)&(e.primitives[:,1]>=hi-1e-12).all(1)))
        record=json.loads((ROOT/'exploration/cruise_tiles.json').read_text())
        self.assertTrue(record['validated']);self.assertGreater(record['holdout_aabbs'],2000000)

    def test_fast_is_explicit_guarded_and_exact_endpoint_checked(self):
        f=self.follower();edges=[]
        def valid(a,b):edges.append((a,b));return True
        self.assertEqual(f.command((0.,0.,0.),valid,cruise_ok=lambda p:True),(.25,0.,0.))
        self.assertAlmostEqual(edges[-1][1][0],.30)
        self.assertEqual(f.last_speed_mode,'cruise')

    def test_near_a_bend_or_not_open_uses_slow_command(self):
        f=self.follower()
        self.assertEqual(f.command((0.,0.,0.),lambda a,b:True,cruise_ok=lambda p:False),(.15,0.,0.))
        f=self.follower()
        self.assertEqual(f.command((2.6,0.,0.),lambda a,b:True,cruise_ok=lambda p:True),(.15,0.,0.))

    def test_blocked_fast_sweep_may_fall_back_to_verified_slow(self):
        f=self.follower();edges=[]
        def valid(a,b):edges.append(b);return b[0]<=.20
        self.assertEqual(f.command((0.,0.,0.),valid,cruise_ok=lambda p:True),(.15,0.,0.))
        self.assertAlmostEqual(edges[0][0],.30);self.assertAlmostEqual(edges[1][0],.168)
        self.assertEqual(f.last_speed_mode,'slow_guard')

    def test_both_stopping_sweeps_blocked_means_stop(self):
        f=self.follower()
        self.assertEqual(f.command((0.,0.,0.),lambda a,b:b[0]<.10,cruise_ok=lambda p:True),(0.,0.,0.))
        self.assertEqual(f.reason,'unsafe_swept_horizon')

    def test_turn_must_reach_measured_heading_before_fast_leg(self):
        f=self.follower();f.set_path([(0,0,0),(0,0,math.pi/2),(0,3,math.pi/2)])
        v,_,w=f.command((0,0,math.pi/2-.07),lambda a,b:True,cruise_ok=lambda p:True)
        self.assertEqual(v,0.);self.assertGreater(w,0.)
        v,_,w=f.command((0,0,math.pi/2-.02),lambda a,b:True,cruise_ok=lambda p:True)
        self.assertEqual(v,.25);self.assertEqual(w,0.)

    def test_new_path_clears_old_blocked_state(self):
        f=self.follower();f.command((0,0,0),lambda a,b:False)
        self.assertEqual(f.reason,'unsafe_swept_horizon')
        f.set_path([(0,0,0),(1,0,0)])
        self.assertEqual(f.reason,'tracking')
        self.assertGreater(f.command((0,0,0),lambda a,b:True)[0],0.)

    def test_motor_modes_never_accelerate_old_profile_or_mix_axes(self):
        self.assertEqual(constrain_command((.4,0.,0.),'general_cruise'),(.25,0.,0.))
        self.assertEqual(constrain_command((.4,0.,0.),'general_slow'),(.15,0.,0.))
        self.assertEqual(constrain_command((.25,.1,.2),'general_cruise'),(0.,0.,.2))

    def test_pooled_integer_counts_cannot_overflow_16bit(self):
        for dtype in (np.uint8,np.uint16,np.uint32,np.int32):
            a=np.full((4,6,8),np.iinfo(dtype).max//2,dtype=dtype)
            expected=a.reshape(2,2,3,2,4,2).sum(axis=(1,3,5))
            np.testing.assert_array_equal(_aggregate_sum(a,2),expected)


if __name__=='__main__':unittest.main()
