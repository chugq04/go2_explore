import unittest
from types import SimpleNamespace

import numpy as np

from exploration.local_motion import MotionGuard, changes, ZERO
from exploration.voxel import VoxelMap


def sample():
    return VoxelMap((-3,-3,-.2),.05,(120,120,54))


def column(x,y):
    z = np.linspace(.14,1.35,18)
    return np.column_stack((z*0+x,z*0+y,z))


def explorer():
    return SimpleNamespace(pose=np.zeros(3),map=SimpleNamespace(radius=.57),corners=None,
                           valid=lambda p,q: True, follower=SimpleNamespace(horizon=1.12))


class MotionTests(unittest.TestCase):
    def test_unknown_and_static_are_not_motion(self):
        m = sample()
        sensor = np.array([0.,0.,.4])
        p = column(1.,0.)
        self.assertFalse(changes(m,p,sensor))
        m.free_scan_counts.fill(4)
        self.assertEqual(len(changes(m,p,sensor)),1)
        m.raw_hit_history[tuple(m.world_to_grid(p).T)] = 4
        self.assertFalse(changes(m,p,sensor))

    def test_sensor_to_hold_and_mask(self):
        m = sample()
        m.free_scan_counts.fill(8)
        guard = MotionGuard()
        for i in range(5):
            p = column(1.,-.85+i*.08)
            guard.observe(m,p,np.array([0.,0.,.4]),i*.1)
        self.assertEqual(len(guard.tracks),1)
        self.assertTrue(guard.tracks[0].moving)
        self.assertEqual(guard.filter(explorer(),(.5,0.,0.),.4,.48),ZERO)
        self.assertEqual(guard.status,'yield')
        self.assertFalse(guard.camera_mask(p,.4).any())
        self.assertTrue(guard.camera_mask(column(1.7,0.),.4).all())
        guard.observe(m,np.empty((0,3)),np.zeros(3),1.1)
        self.assertFalse(guard.tracks)
        self.assertEqual(guard.filter(explorer(),(.5,0.,0.),1.1,1.2),(.5,0.,0.))

    def test_stationary_and_association(self):
        guard=MotionGuard()
        for i in range(8):
            rows=[(np.array([1.,.5]),.26),(np.array([1.+.07*i,-.5]),.26)]
            guard.associate(rows[::1 if i%2 else -1],i*.1)
        self.assertEqual(len(guard.tracks),2)
        self.assertEqual(sum(a.moving for a in guard.tracks),1)

    def test_stale_never_releases(self):
        guard=MotionGuard()
        guard.last=.4
        for t,clock in ((.4,.90),(.7,.7),(.2,.25)):
            self.assertEqual(guard.filter(explorer(),(0.,0.,.2),t,clock),ZERO)
            self.assertEqual(guard.status,'stale_stop')

    def test_slow_requires_independent_sweep(self):
        guard=MotionGuard()
        guard.last=.5
        guard.conflict=lambda e,c: 1 if c[0]>.15 else None
        e=explorer()
        self.assertEqual(guard.filter(e,(.5,0.,0.),.5,.5),(.15,0.,0.))
        e.valid=lambda p,q: False
        self.assertEqual(guard.filter(e,(.5,0.,0.),.5,.5),ZERO)
        guard.conflict=lambda e,c: None
        self.assertEqual(guard.filter(e,(.15,0.,0.),.6,.6),ZERO)


class EvidenceTests(unittest.TestCase):
    def setUp(self):
        from exploration.transient import TransientLayer
        self.layer=TransientLayer()
        self.m=VoxelMap((-1,-1,-.2),.05,(60,60,40),outlier_cleanup=True)
        self.hit=np.array([[.025,.025,.375]])
        self.cell=tuple(self.m.world_to_grid(self.hit)[0])
        self.sensor=np.array([-.5,.025,.375])
        self.track=SimpleNamespace(born=.6,last=1.,moving=True,number=1,radius=.26,
                                   x=np.array([.025,.025,.1,.5]))
        self.m.support_hits[self.cell[:2]]=3
        for i in range(4):
            self.beam(.1*i)

    def scan(self,p,t,tracks=()):
        self.m.update(p,self.sensor,stamp=t)
        self.layer.reconcile(self.m,p,self.sensor,t,tracks)

    def beam(self,t,dy=0.):
        self.scan(self.hit+[.7,dy,0.],t)

    def test_real_counterevidence_only(self):
        self.scan(self.hit,1.,[self.track])
        self.assertTrue(self.m.hits[self.cell])
        for i in range(6):
            self.beam(1.3+i*.1,.09)
        self.assertTrue(self.m.hits[self.cell])
        for i in range(3):
            self.beam(2.+.1*i)
        self.beam(2.2)
        self.assertTrue(self.m.hits[self.cell])
        self.beam(2.3)
        self.assertFalse(self.m.hits[self.cell])
        self.assertEqual(self.m.raw_hit_history[self.cell],1)
        self.assertEqual(self.layer.cleared[0]['counterframes'],4)
        self.scan(self.hit,2.4)
        self.assertTrue(self.m.hits[self.cell])

    def test_four_tenths_between_nanosecond_stamps(self):
        # Two integer-ns stamps exactly 400 ms apart subtract to slightly
        # more than .4 in binary seconds. All four through beams still apply.
        begin = 10098000000*1.e-9
        end = 10498000000*1.e-9
        self.assertGreater(end-begin,.4)
        self.track.born = 9.9
        self.scan(self.hit,begin)
        self.track.last=end
        self.scan(self.hit,end,[self.track])
        self.assertEqual(len(self.layer.pending),1)
        for i in range(3):
            self.beam(12.+i*.1)
        self.assertTrue(self.m.hits[self.cell])
        self.beam(12.3)
        self.assertFalse(self.m.hits[self.cell])

    def test_longer_hit_span_remains_occupied(self):
        self.track.born=9.9
        self.scan(self.hit,10.098)
        self.track.last=10.49801
        self.scan(self.hit,self.track.last,[self.track])
        self.assertFalse(self.layer.pending)
        for i in range(8):
            self.beam(12.+i*.1)
        self.assertTrue(self.m.hits[self.cell])

    def test_no_age_eviction(self):
        self.scan(self.hit,1.,[self.track])
        self.scan(np.empty((0,3)),100.)
        self.assertTrue(self.m.hits[self.cell])

    def test_existing_structure_protected(self):
        self.scan(self.hit,.5)
        self.scan(self.hit,1.,[self.track])
        for i in range(8):
            self.beam(2.+.1*i)
        self.assertTrue(self.m.hits[self.cell])

    def test_measured_onset_waits_for_motion_and_new_through_beams(self):
        from exploration.local_motion import Track
        track=Track(4,self.hit[0,:2],.26,1.)
        self.scan(self.hit,1.,[track])
        self.assertFalse(self.layer.pending)
        track.predict(1.1)
        track.update(self.hit[0,:2]+[0.,.07],.26)
        self.scan(self.hit,1.1,[track])
        self.assertFalse(self.layer.pending)
        track.predict(1.2)
        track.update(self.hit[0,:2]+[0.,.14],.26)
        self.assertTrue(track.moving)
        self.scan(self.hit+[0.,.14,0.],1.2,[track])
        self.assertEqual(self.layer.onset_registered,1)
        self.assertTrue(self.m.hits[self.cell])
        for i in range(3):
            self.beam(2.+.1*i)
        self.assertTrue(self.m.hits[self.cell])
        self.beam(2.3)
        self.assertFalse(self.m.hits[self.cell])
        self.assertEqual(self.m.raw_hit_history[self.cell],2)
        self.assertEqual(self.layer.cleared[0]['track'],4)

    def test_unassociated_late_or_predicted_onset_stays_occupied(self):
        from exploration.local_motion import Track
        for reason in ('different_number','missing_detection','too_late','distant'):
            with self.subTest(reason=reason):
                m=VoxelMap((-1,-1,-.2),.05,(60,60,40),outlier_cleanup=True)
                m.free_scan_counts.fill(5)
                m.support_hits.fill(3)
                layer=type(self.layer)()
                xy=self.hit[0,:2]+[0.,.5 if reason=='distant' else 0.]
                track=Track(2 if reason=='different_number' else 1,xy,.26,
                            .9 if reason=='missing_detection' else 1.)
                m.update(self.hit,self.sensor,stamp=1.)
                layer.reconcile(m,self.hit,self.sensor,1.,[track])
                self.track.born=.9
                self.track.last=1.4 if reason=='too_late' else 1.2
                through=self.hit+[.7,0.,0.]
                for t in [self.track.last,2.,2.1,2.2,2.3,2.4]:
                    m.update(through,self.sensor,stamp=t)
                    layer.reconcile(m,through,self.sensor,t,[self.track] if t==self.track.last else [])
                self.assertEqual(layer.onset_registered,0)
                self.assertTrue(m.hits[self.cell])

    def test_fresh_static_hit_cancels_removal(self):
        self.scan(self.hit,1.,[self.track])
        self.scan(self.hit,1.5)
        for i in range(8):
            self.beam(2.+.1*i)
        self.assertTrue(self.m.hits[self.cell])

    def test_unknown_cannot_be_supplied_by_prediction(self):
        self.m.free_scan_counts.fill(0)
        self.m.free.fill(0)
        self.scan(self.hit,1.,[self.track])
        for i in range(8):
            self.beam(2.+.1*i)
        self.assertTrue(self.m.hits[self.cell])


class RestartTests(unittest.TestCase):
    def test_traffic_mid_turn_checks_outgoing_lane_from_first_translation(self):
        e=explorer()
        e.goal=np.array([0.,2.,1.57])
        g=MotionGuard()
        g.conflict=lambda e,c: 1
        g.last=1.
        self.assertEqual(g.filter(e,(0.,0.,.2),1.,1.),ZERO)
        g.conflict=lambda e,c: None
        g.last=2.
        self.assertEqual(g.filter(e,(0.,0.,.2),2.,2.),(0.,0.,.2))
        e.pose[2]=np.pi/2
        ends=[]
        def occupied(a,b):
            ends.append(b)
            return False
        e.valid=occupied
        g.last=8.
        self.assertEqual(g.filter(e,(.15,0.,0.),8.,8.),ZERO)
        self.assertEqual(g.status,'recheck')
        np.testing.assert_allclose(ends[-1],[0.,.72,np.pi/2],atol=1.e-8)
        e.valid=lambda p,q: True
        g.last=8.1
        self.assertEqual(g.filter(e,(.15,0.,0.),8.1,8.1),(.15,0.,0.))
        self.assertIsNone(g.restart)

    def test_arc_cannot_skip_the_restart_check(self):
        g=MotionGuard()
        g.restart=(1.,0.)
        g.last=2.
        self.assertEqual(g.filter(explorer(),(.12,0.,.18),2.,2.),ZERO)
        self.assertIsNotNone(g.restart)

    def test_track_timeout_does_not_release_occupied_lane(self):
        e=explorer()
        e.goal=np.array([2.,0.,0.])
        e.valid=lambda p,q: False
        g=MotionGuard()
        g.restart=(1.,0.)
        g.last=2.
        self.assertEqual(g.filter(e,(.15,0.,0.),2.,2.),ZERO)
        self.assertEqual(g.status,'recheck')
        g.last=5.
        self.assertEqual(g.filter(e,(.15,0.,0.),5.,5.),ZERO)
        self.assertEqual(e.follower.reason,'unsafe_swept_horizon')
        self.assertEqual(g.status,'reselect')

    def test_return_guard_requests_replan(self):
        e=explorer()
        e.valid=lambda p,q: False
        g=MotionGuard()
        g.restart=(1.,0.)
        g.last=5.
        replans=[]
        home=SimpleNamespace(obstructed=replans.append)
        self.assertEqual(g.filter(e,(.15,0.,0.),5.,5.,home),ZERO)
        self.assertEqual(replans,[5.])

    def test_neighbouring_wall_still_occupied(self):
        m=sample()
        m.free_scan_counts.fill(4)
        p=column(1.,0.)
        cells=m.world_to_grid(p)+[1,0,0]
        m.raw_hit_history[tuple(cells.T)]=5
        m.hits[tuple(cells.T)]=5
        self.assertFalse(changes(m,p,np.array([0.,0.,.3])))
        self.assertTrue((m.hits[tuple(cells.T)]==5).all())

    def test_new_goal_same_bearing_still_requires_measured_clearance(self):
        e=explorer()
        e._route_epoch=4
        e.valid=lambda p,q: False
        g=MotionGuard()
        g.restart=(1.,0.)
        g.last=2.
        self.assertEqual(g.filter(e,(.15,0.,0.),2.,2.),ZERO)
        self.assertEqual(g.status,'recheck')
        e.valid=lambda p,q: True
        self.assertEqual(g.filter(e,(.15,0.,0.),2.1,2.1),(.15,0.,0.))
        self.assertIsNone(g.restart)


class BlockedReturnTests(unittest.TestCase):
    def test_only_late_persistent_occupancy_requests_early_return(self):
        for reason,duration,request in (('unknown',10.,False),('occupied',90.,False),
                                        ('occupied',10.,True)):
            with self.subTest(reason=reason,duration=duration):
                e=explorer()
                e.pose[0]=.8
                e.began=0.
                e.start=np.zeros(3)
                e.goal=np.array([2.,0.,0.])
                e.cfg=dict(max_duration_s=duration)
                e.camera_objective=object()
                e.follower.yaw_speed=.2
                e.valid=lambda a,b:False
                e.last_rejection=dict(reason=reason)
                g=MotionGuard()
                g.restart=(1.,0.)
                for t in (2.,5.):
                    g.last=e.now=t
                    self.assertEqual(g.filter(e,(.15,0.,0.),t,t),ZERO)
                    self.assertEqual(getattr(e,'_blocked_return',False),request and t==5.)
