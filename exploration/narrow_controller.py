"""Candidate-only isolated normalization / narrow requests for simulated CTS.

No planner switch is enabled here. The caller must verify stopped/grounded,
contact-free and a clear fixed entry workspace BEFORE constructing Normalizer,
monitor the whole transition, then remeasure pose and alignment. These helpers
never interpret zero speed as an unoccupied volume or grant motion permission.
"""
import math
import numpy as np


class Normalizer:
    """Run a 3 s joint hold-target interpolation and 1 s settling, at 500 Hz.

    Pass a ready, idle Locomotion instance and its original 12 standing joint
    angles (copied before motion). Each step() performs exactly one CTS step;
    the last call returns True. No rounding or writing of the free joint.
    """
    INTERPOLATE = 1500
    TOTAL = 2000

    def __init__(self, ctrl, home_joints):
        if abs(ctrl.model.opt.timestep-.002)>1e-12 or not ctrl.ready or not ctrl._idle:
            raise ValueError('Normalization requires a ready, idle 500 Hz CTS')
        self.ctrl = ctrl
        self.home = np.array(home_joints,dtype=float,copy=True)
        self.start = ctrl._hold_target.copy()
        if self.home.shape!=(12,) or not np.isfinite(self.home).all() or not np.isfinite(self.start).all():
            raise ValueError('Expected 12 finite standing joint angles')
        expected=ctrl.model.key('home').qpos[7:]
        if not np.allclose(self.home,expected,atol=1e-10,rtol=0.):
            raise ValueError('Use the original home keyframe joint angles')
        self.ticks=0

    @property
    def done(self):return self.ticks==self.TOTAL

    @property
    def phase(self):
        if self.done:return 'done'
        return 'interpolate' if self.ticks<self.INTERPOLATE else 'settle'

    def step(self):
        if self.done:raise RuntimeError('Normalization has already finished')
        c=self.ctrl
        if not c._idle or not c.ready:raise RuntimeError('CTS left idle hold during normalization')
        if self.ticks<self.INTERPOLATE:
            alpha=(self.ticks+1)/self.INTERPOLATE
            c._hold_target[:]=(1.-alpha)*self.start+alpha*self.home
        c.step(0.,0.,0.)
        self.ticks+=1
        if self.done:
            for a in (c._policy.history,c._action,c._trim,c.command):a.fill(0.)
        return self.done


def narrow_command(heading_error_rad,advance=True):
    """Clip a signed target-minus-estimated yaw error; invalid data stops.

    Unit proportional gain in 1/s. No reverse, sideslip or stationary turn.
    Caller is responsible for alignment, live swept checks and data freshness.
    """
    if not advance or not math.isfinite(heading_error_rad):return (0.,0.,0.)
    return (.12,0.,min(.02,max(-.02,float(heading_error_rad))))


def step_narrow(ctrl,heading_error_rad,advance=True):
    """Issue one narrow request and advance exactly one 2 ms physics step."""
    command=narrow_command(heading_error_rad,advance)
    ctrl.step(*command)
    return command
