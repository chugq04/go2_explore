import json
from pathlib import Path
import tempfile
import unittest
import numpy as np

from tests.check_stage1 import (CASES, REPEATS, complete, encounter, home_ok,
                                incomplete_runs, recovery_motion, revision_folders)


class RegressionEvidence(unittest.TestCase):
    def setUp(self):
        self.row = dict(traffic='cross', actor=dict(trigger_s=1.), yield_s=[1.3])
        self.evidence = dict(first_zero_sample_after_trigger_s=1.5,
                             first_forward_sample_after_zero_s=4., return_started_s=12.)
        self.track = np.array([[4., 0., 0., np.pi/2], [8., 0., .6, np.pi/2]])

    def test_progress_along_resumed_heading(self):
        self.assertFalse(encounter(self.row, self.evidence, self.track))
        self.track[-1, 1:3] = [.6, 0.]
        self.assertTrue(encounter(self.row, self.evidence, self.track))

    def test_report_excludes_return_and_nonfinite_motion(self):
        path=np.vstack([self.track,[10.,0.,3.,0.]])
        self.assertEqual(recovery_motion(self.evidence,path),(2.5,.6))
        path[1,2]=np.nan
        self.assertIsNone(recovery_motion(self.evidence,path)[1])
        self.assertTrue(encounter(self.row,self.evidence,path))

    def test_revision_scan_includes_failures_from_every_tree(self):
        with tempfile.TemporaryDirectory() as d:
            roots=[Path(d)/name for name in ('a','b')]
            for root,name,commit,home in ((roots[0],'02','new',True),(roots[1],'01','new',False),
                                         (roots[1],'00','old',True)):
                (root/name).mkdir(parents=True)
                (root/name/'local_trial.json').write_text(json.dumps(dict(commit=commit,home=home)))
            self.assertEqual(revision_folders(roots,'new'),[roots[1]/'01',roots[0]/'02'])
            with self.assertRaises(ValueError):
                revision_folders(roots,'absent')
            with self.assertRaises(ValueError):
                revision_folders(roots+[Path(d)/'missing'],'new')

    def test_return_does_not_count_toward_recovery(self):
        self.evidence['return_started_s'] = 7.
        self.assertTrue(encounter(self.row, self.evidence, self.track))

    def test_missing_receipt_is_separate_from_completed_sample(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            for name,source in (('finished','a'),('interrupted','a'),('earlier','b')):
                (root/name).mkdir()
                (root/name/'launch.json').write_text(json.dumps({'source_hashes':{'file':source}}))
            (root/'finished'/'local_trial.json').write_text('{"commit":"current"}')
            folders=revision_folders([root],'current')
            self.assertEqual(folders,[root/'finished'])
            self.assertEqual(incomplete_runs([root],folders),[root/'interrupted'])

    def test_untriggered_or_unconfirmed_encounter(self):
        self.row['actor']['trigger_s'] = None
        self.assertTrue(encounter(self.row, self.evidence, self.track))
        self.row['actor']['trigger_s'] = 1.
        self.row['yield_s'] = []
        self.assertTrue(encounter(self.row, self.evidence, self.track))

    def test_no_resume_required_into_blocked_lane(self):
        self.evidence['first_forward_sample_after_zero_s'] = None
        self.assertTrue(encounter(self.row, self.evidence, self.track))
        self.row['traffic'] = 'block'
        self.assertFalse(encounter(self.row, self.evidence, self.track))

    def test_arrival_requires_settling_evidence(self):
        row = dict(home=True, home_error_m=.15)
        home = dict(success=True, done=True, phase='succeeded', acceptance_radius_m=.15,
                    required_stopped_s=.6, events=[dict(reason='home_reached_and_stopped')])
        self.assertTrue(home_ok(row, home))
        self.assertFalse(home_ok(dict(row, home_error_m=.151), home))
        self.assertFalse(home_ok(row, dict(home, required_stopped_s=.59)))
        self.assertFalse(home_ok(row, dict(home, events=[])))

    def test_missing_case_and_failed_extra_run_both_prevent_approval(self):
        passed = dict.fromkeys(CASES, REPEATS)
        self.assertTrue(complete(passed, passed))
        missing = {**passed, CASES[0]: 0}
        self.assertFalse(complete(missing, missing))
        self.assertFalse(complete(passed, {**passed, CASES[1]: REPEATS+1}))


class Dwell(unittest.TestCase):
    def test_near_home_visits_are_diagnostic_and_exclude_return(self):
        from tests.dwell import measure
        t=np.arange(0,30.01,.1)
        track=np.column_stack((t,np.where(((t<5)|(t>=12)&(t<15)|(t>=25)),3.,5.),t*0))
        result=measure(track,24.,home=(3.,0.,1.))
        home=result.pop('near_home')
        self.assertEqual(result,measure(track,24.))
        self.assertEqual(len(home['visits']),2)
        self.assertAlmostEqual(home['total_s'],8.,delta=.2)

    def test_spin_is_dwell_even_after_leaving_home(self):
        from tests.dwell import measure
        t=np.arange(0,50.01,.1)
        track=np.column_stack((t,np.minimum(.5*t,5.),np.zeros(len(t)),.2*t))
        d=measure(track,50.,[dict(t=12.,event='yield'),dict(t=13.,event='clear')])
        self.assertFalse(d['passed'])
        self.assertGreaterEqual(d['longest']['seconds'],40.)
        self.assertAlmostEqual(d['longest']['guard_stop_s'],1.)
        self.assertTrue(measure(track,20.)['passed'])

    def test_repeated_visits_add_up_but_distant_return_does_not(self):
        from tests.dwell import measure
        t=np.arange(0,50.01,.1)
        x=np.where((t>19)&(t<25),2.,0.)
        result=measure(np.column_stack((t,x,x)),44.)
        self.assertLess(result['longest']['seconds'],25.)
        self.assertGreater(result['most']['seconds'],32.)
        self.assertFalse(result['passed'])
        self.assertTrue(measure(np.column_stack((t,.3*t,x)),45.)['passed'])

    def test_missing_track_does_not_pass(self):
        from tests.dwell import measure
        with self.assertRaises(ValueError):
            measure([[0.,1.,2.],[6.,1.,2.]],6.)

    def test_gui_only_receipt_filter(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            for name,kind in [('desk','gui_trial.json'),('quick','local_trial.json')]:
                (root/name).mkdir()
                (root/name/kind).write_text('{"commit":"new"}')
            self.assertEqual(revision_folders([root],'new','gui_trial.json'),[root/'desk'])


class AppliedMotion(unittest.TestCase):
    def test_pivot_effort_retains_counterturns_and_stops_at_side_steps(self):
        from tests.departure_study import largest_pivot
        from tests.route_metrics import command_intervals
        t=np.arange(1,101)/10.
        yaw=np.where((t<=3.)|(t>7.),.2,np.where(t>4.,-.2,0.))
        side=.15*((t>7.)&(t<=8.))
        commands=np.column_stack((t,t*0,side,np.where(side,0.,yaw)))
        track=np.column_stack((t,t*0,t*0,np.angle(np.exp(1j*(3.+np.cumsum(commands[:,3])*.1)))))
        pivot=largest_pivot(track,command_intervals(commands,.1,10.))
        self.assertAlmostEqual(pivot['end_s'],7.)
        self.assertAlmostEqual(pivot['pivot_s'],5.9)
        self.assertAlmostEqual(pivot['command_abs_rad'],1.18)
        self.assertAlmostEqual(pivot['lio_net_rad'],-.02)
        self.assertIsNone(largest_pivot(track,command_intervals(commands,7.,8.)))

    def test_unwrap_one_direction_turn_over_pi(self):
        from tests.departure_study import largest_pivot
        from tests.route_metrics import command_intervals
        t=np.arange(0,32.01,.1)
        track=np.column_stack((t,t*0,t*0,np.angle(np.exp(1j*.2*t))))
        commands=np.column_stack((t,t*0,t*0,t*0+.2))[1:]
        pivot=largest_pivot(track,command_intervals(commands,0.,31.))
        self.assertAlmostEqual(pivot['lio_net_rad'],6.2)
        self.assertAlmostEqual(pivot['command_abs_rad'],6.2)

    def test_goal_alone_or_checkpoint_after_stopping_is_not_side_evidence(self):
        from tests.departure_study import lateral_evidence
        for sign in (-1,1):
            goal=dict(time=1.,search=dict(lateral=dict(distance_m=sign*.4,
                                                       end_s=4.5,result='reached')))
            t=np.arange(1,61)/10.
            cmd=np.column_stack((t,np.zeros(len(t)),sign*.15*((t>=1.8)&(t<4.5)),np.zeros(len(t))))
            # At yaw pi/2 the local left axis points along negative world X.
            x=-sign*.15*np.clip(t-1.8,0.,2.7)
            track=np.column_stack((t,x,np.zeros(len(t)),np.full(len(t),np.pi/2)))
            rows=[dict(t=s,cells=k,planner=dict(active_search='lateral_observation'))
                  for s,k in [(1.2,10),(4.2,12),(5.4,50)]]
            def audit():
                return lateral_evidence([goal],cmd,track,rows,6.)[0]
            step=audit()
            self.assertTrue(step['verified'])
            self.assertAlmostEqual(step['measured_m'],sign*.405)
            self.assertEqual(step['confirmed_delta'],2)
            rows[1]['cells']=10
            self.assertFalse(audit()['verified'])
            rows[1]['cells']=12
            cmd[:,2]*=-1
            with self.assertRaises(ValueError):
                audit()
            cmd[:,2]=0.
            self.assertFalse(audit()['verified'])

    def test_exit_delay_opposite_turns_and_return_cutoff(self):
        from tests.departure_study import side_exits
        t=np.arange(1,141)/10.
        x=.25*np.maximum(0.,t-5.)
        track=np.column_stack((t,x,t*0,t*0))
        cmd=np.column_stack((t,.25*(t>=5.),.15*(t<=2.),
                             .2*((t>2.)&(t<=3.))-.2*((t>3.)&(t<=4.))))
        rows=[dict(t=s,cells=2*s) for s in range(1,14)]
        moves=[dict(applied_samples=20,last_applied_s=2.)]
        def audit(end):
            return side_exits(moves,cmd,track,rows,end)[0]
        row=audit(12.)
        self.assertAlmostEqual(row['delay_s'],3.)
        self.assertAlmostEqual(row['command_abs_rad'],.4)
        self.assertAlmostEqual(row['command_net_rad'],0.)
        self.assertAlmostEqual(row['net_6s_m'],1.5)
        self.assertAlmostEqual(row['clear_half_m_s'],5.)
        self.assertEqual(row['confirmed_delta'],12)
        self.assertIsNone(audit(5.)['first_forward_s'])
        self.assertIsNone(audit(6.)['net_6s_m'])
        self.assertIsNone(audit(6.)['clear_half_m_s'])
        self.assertIsNone(audit(6.)['confirmed_delta'])
        moves.append(dict(selected_s=4.,applied_samples=0))
        self.assertIsNone(audit(12.)['delay_s'])

    def test_require_contiguous_physical_samples_from_start_to_exit(self):
        from tests.departure_study import check_applied_commands
        commands=np.zeros((6,4))
        commands[:,0]=np.arange(1,7)/10
        check_applied_commands(commands,.68,False)
        for k in (0,3,5):
            with self.assertRaises(ValueError):
                check_applied_commands(np.delete(commands,k,0),.6,False)

    def test_reject_unauthorized_or_combined_side_commands(self):
        from tests.departure_study import check_applied_commands
        for sign in (-1,1):
            check_applied_commands([[.1,0.,sign*.15,0.]],.1,True)
        for cmd,enabled in [((0.,.15,0.),False),((.1,.15,0.),True),
                            ((0.,-.15,.2),True),((0.,.1,0.),True)]:
            with self.assertRaises(ValueError):
                check_applied_commands([[.1,*cmd]],.1,enabled)
