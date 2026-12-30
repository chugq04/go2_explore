"""Joint-torque locomotion for the simulated, sensor-equipped Go2 office model.

    m, d = run_office.load()
    ctrl = Locomotion(m, d)
    ctrl.step(vx, vy, wz)  # one 2 ms simulation step; do not step twice

No hardware interfaces, external forces, free-joint writes, or ROS dependencies.
The policy's source, conversion and license are in locomotion_assets/.
"""
from pathlib import Path

import mujoco as mj
import numpy as np


_MODEL = Path(__file__).resolve().parent / 'locomotion_assets' / 'go2_cts_150k.npz'
_LEGS = ('FL', 'FR', 'RL', 'RR')
_DEFAULT = np.array([.1, .8, -1.5, -.1, .8, -1.5, .1, 1., -1.5, -.1, 1., -1.5])


def _mlp(layers, x):
    for i, (weight, bias) in enumerate(layers):
        # Single-sample matrix-vector product without multithreaded BLAS dispatch.
        x = np.einsum('ij,j->i', weight, x) + bias
        if i + 1 < len(layers):
            np.expm1(x, out=x, where=x < 0)  # ELU, alpha=1
    return x


class _Policy:
    """Float32 reconstruction of go2_cts_150k's student encoder and actor."""
    def __init__(self):
        with np.load(_MODEL, allow_pickle=False) as model:
            def layers(prefix, n):
                return [(model[f'{prefix}.{i}.weight'], model[f'{prefix}.{i}.bias'])
                        for i in range(0, n * 2, 2)]
            self.encoder = layers('student_encoder', 3)
            self.actor = layers('actor', 4)
        self.history = np.zeros((5, 45), dtype=np.float32)

    def __call__(self, obs):
        self.history[:-1] = self.history[1:]
        self.history[-1] = obs
        latent = _mlp(self.encoder, self.history.ravel())
        latent /= max(np.linalg.norm(latent), 1e-12)
        return _mlp(self.actor, np.concatenate((latent, self.history[-1])))


class Locomotion:
    """500 Hz torque servo, 50 Hz velocity policy; hold still for 4 s on startup.

    Commands are body-frame forward and left in m/s and left turn in rad/s.
    Start from run_office.load() or an equivalent forward-evaluated standing state.
    This low-level controller does not plan routes, avoid obstacles or recover falls.
    """
    DT = .002
    STARTUP_SECONDS = 4.
    LOWER = (-.35, -.30, -.80)
    UPPER = (.50, .30, .80)

    def __init__(self, model, data):
        if abs(model.opt.timestep - self.DT) > 1e-10:
            raise ValueError('Go2 CTS requires a 0.002 s MuJoCo physics timestep')
        order = [f'{leg}_{joint}_joint' for leg in _LEGS for joint in ('hip', 'thigh', 'calf')]
        if ((model.nq, model.nv, model.nu) != (19, 18, 12)
                or [model.joint(i).name for i in range(1, 13)] != order
                or not np.array_equal(model.actuator_trnid[:, 0], np.arange(1, 13))):
            raise ValueError('Expected run_office Go2 with FL/FR/RL/RR joint and motor order')
        self.model, self.data = model, data
        self._feet = [model.geom(name).id for name in _LEGS]
        self._base = model.body('base_link').id
        self._jac = np.empty((3, model.nv))
        self._rotation = np.empty(9)
        self._policy = _Policy()
        self.reset()

    def reset(self):
        """Clear controller state after the caller resets to home and runs mj_forward."""
        self._tick = 0
        self._previous_time = float(self.data.time)
        self._hold_target = self.data.qpos[7:].copy()
        self._hold_torque = np.zeros(12)
        self._idle = True
        self._stopping = 0
        self._policy.history.fill(0.)
        self._action = np.zeros(12)
        self.command = np.zeros(3)
        self._trim = np.zeros(3)
        self._target = _DEFAULT.copy()

    @property
    def ready(self):
        """True once the startup hold has completed, even if still standing."""
        return self._tick >= round(self.STARTUP_SECONDS / self.DT)

    def _update(self, cmd):
        d = self.data
        # MuJoCo free-joint angular velocity is local. Row 3 of R is world up in base.
        obs = np.concatenate((d.qvel[3:6] * .25, -self._rotation[6:], cmd * [2., 2., .25],
                              d.qpos[7:] - _DEFAULT, d.qvel[6:] * .05, self._action))
        self._action = np.clip(self._policy(obs), -8., 8.)
        self._target = _DEFAULT + self._action * .25

    def _balance(self):
        """Estimate static support forces; only apply the resulting *joint* torques."""
        m, d = self.model, self.data
        # Balance total weight with zero net roll/pitch moment around the robot COM.
        offsets = d.geom_xpos[self._feet, :2] - d.subtree_com[self._base, :2]
        A = np.vstack((np.ones(4), offsets.T))
        weight = -m.body_subtreemass[self._base] * m.opt.gravity[2]
        normal = np.linalg.lstsq(A, [weight, 0, 0], rcond=None)[0]
        self._hold_torque[:] = d.qfrc_bias[6:]
        for force, geom in zip(normal, self._feet):
            mj.mj_jacGeom(m, d, self._jac, None, geom)
            self._hold_torque -= self._jac[2, 6:] * force

    def _track(self, request):
        # Rate-limited reference; compensate the policy's low-speed deadband, then
        # integrate residual body-frame error using the simulated state, not FAST-LIO.
        d = self.data
        self.command += np.clip(request - self.command, [-.04, -.03, -.08], [.04, .03, .08])
        vx, vy, wz = self.command
        norm = np.sqrt(vx * vx + vy * vy + (.3 * wz)**2 + .065**2)
        gain = np.array([.105 if vx > 0 else .13, .095 if vy > 0 else .122, .104])
        feedforward = self.command * gain / norm
        local = self._rotation.reshape(3, 3).T @ d.qvel[:3]
        error = self.command - [local[0], local[1], d.qvel[5]]
        limit = np.array([.1, .1, .26])
        self._trim = np.clip(self._trim + error * [.024, .024, .034], -limit, limit)
        return self.command + feedforward + self._trim

    def _control(self, request):
        mj.mju_quat2Mat(self._rotation, self.data.qpos[3:7])
        if self.ready and np.all(np.isfinite(request)) and np.max(np.abs(request)) > .01:
            self._idle = False
            self._stopping = 0
            self._update(self._track(np.clip(request, self.LOWER, self.UPPER)))
        elif not self._idle:
            # Let the learned policy brake and plant its feet before switching to
            # a static joint hold. Never reapply a stale command after key release.
            self._stopping += 1
            self.command.fill(0.)
            self._trim.fill(0.)
            if self._stopping >= 25:
                self._idle = True
                self._hold_target = self.data.qpos[7:].copy()
                self._action.fill(0.)
                self._policy.history.fill(0.)
            else:
                self._update(self.command)
        if self._idle:
            self._balance()

    def step(self, vx=0., vy=0., wz=0.):
        """Set joint torques and call mj_step exactly once. Repeat at 500 Hz."""
        m, d = self.model, self.data
        if d.time < self._previous_time:
            self.reset()
        if self._tick % 10 == 0:
            self._control((vx, vy, wz))
        if self._idle:
            tau = self._hold_torque + (self._hold_target - d.qpos[7:]) * 65 - 2.4 * d.qvel[6:]
        else:
            tau = (self._target - d.qpos[7:]) * 20 - .5 * d.qvel[6:]
        d.ctrl[:] = np.clip(tau, *m.actuator_ctrlrange.T)
        mj.mj_step(m, d)
        self._previous_time = float(d.time)
        self._tick += 1
