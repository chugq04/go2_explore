"""Run with the MuJoCo Python; no simulation or renderer is started."""
from pathlib import Path
import sys,unittest
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from mapping.drive import constrain_command
from exploration.search import PathFollower


class CommandTests(unittest.TestCase):
    def test_general_never_combines_turn_and_translation(self):
        self.assertEqual(constrain_command((.3,.2,.8),'general_slow'),(0.,0.,.2))
        self.assertEqual(constrain_command((.3,.2,0),'general_slow'),(0.,.15,0.))
        self.assertEqual(constrain_command((-.3,0,0),'general_slow'),(-.15,0.,0.))

    def test_low_is_straight_only(self):
        self.assertEqual(constrain_command((.3,.2,.8),'low_speed_straight'),(.15,0.,0.))

    def test_original_keyboard_commands_are_unchanged(self):
        self.assertEqual(constrain_command((.3,.18,.45),'rectangular'),(.3,.18,.45))

    def test_follower_separates_modes(self):
        f=PathFollower(.15,.2,separate_turns=True)
        f.set_path([(0,0,0),(1.,.25,0)])
        v,_,w=f.command((0,0,0),lambda a,b:True)
        self.assertEqual(v,0.);self.assertGreater(w,0)
        v,_,w=f.command((0,0,.245),lambda a,b:True)
        self.assertGreater(v,0);self.assertEqual(w,0.)

    def test_arrival_and_turn_threshold_do_not_leave_a_dead_zone(self):
        f=PathFollower(.15,.2)
        f.set_path([(0,0,0),(.067,0,0)])
        self.assertGreater(f.command((0,0,0),lambda a,b:True)[0],0.)
        self.assertEqual(f.reason,'tracking')
        self.assertEqual(f.command((.04,0,0),lambda a,b:True),(0.,0.,0.))
        self.assertEqual(f.reason,'arrived')


class GuardedDriveTests(unittest.TestCase):
    def test_side_step_requires_explicit_mode_and_two_stops(self):
        from mapping.drive import GuardedDrive,ZERO
        left=(0.,.15,0.)
        right=(0.,-.15,0.)
        for cmd in (left,right):
            self.assertEqual(GuardedDrive().command(cmd,1.),ZERO)
            driver=GuardedDrive(lateral=True)
            driver.command(ZERO,0.)
            self.assertEqual(driver.command(cmd,.5),ZERO)
            self.assertEqual(driver.command(cmd,.85),cmd)
            self.assertEqual(driver.command(cmd,1.2),cmd)
            self.assertEqual(driver.command(ZERO,1.3),ZERO)
            self.assertEqual(driver.command((.5,0.,0.),1.6),ZERO)
            self.assertEqual(driver.command((.5,0.,0.),2.2),(.5,0.,0.))
            driver.command(ZERO,2.3)
            self.assertEqual(driver.command(cmd,3.2),cmd)
            self.assertEqual(driver.command(cmd,7.8),ZERO)
        for bad in ((.15,.15,0.),(0.,.15,.2),(0.,.17,0.),(0.,-.07,0.)):
            driver=GuardedDrive(lateral=True)
            driver.command(ZERO,0.)
            self.assertEqual(driver.command(bad,1.),ZERO)

    def test_guarded_arcs_are_whitelisted_and_sequenced(self):
        from mapping.drive import GuardedDrive,ZERO
        driver=GuardedDrive()
        arc=(.12,0.,-.18)
        slow=(.15,0.,0.)
        self.assertEqual(driver.command(arc,1.),ZERO)
        self.assertEqual(driver.command(slow,2.),slow)
        self.assertEqual(driver.command(arc,2.5),arc)
        self.assertEqual(driver.command(arc,2.51),arc)
        self.assertEqual(driver.command((.5,0.,0.),2.52),ZERO)
        self.assertEqual(driver.command(slow,2.53),slow)
        self.assertEqual(driver.command((.5,0.,0.),3.3),(.5,0.,0.))
        for invalid in ((.5,0.,.18),(.12,0.,.17),(.12,.1,.18),(-.12,0.,.18)):
            driver=GuardedDrive()
            driver.command(slow,1.)
            self.assertEqual(driver.command(invalid,2.),ZERO)


if __name__=='__main__':unittest.main()
