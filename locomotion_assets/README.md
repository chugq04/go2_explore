# Go2 office walking policy (simulation only)

`go2_cts_150k.npz` contains the 14 float32 weights and biases of the local
Go2 RL Gym `deploy/pre_train/go2/go2_cts_150k.pt` TorchScript checkpoint.
Source on this machine: `/home/chudy/go2_rl_gym` (Wu Tianyang, 2025).
The upstream license and attribution are retained in [LICENSE](LICENSE).
The conversion simply serialized every state_dict entry by name with
`np.savez_compressed`; no fine tuning, optimizer or Python pickle is involved.

- Original SHA-256: `3e102d0d5e69aebd25e071bcdd87637596561111f924b160ed5ceb0d5c70f400`
- Converted SHA-256: `82707bbf5e39fc295a5d87f39a4166df3eaa8aff0225c3a153983b35b62a1101`

The NumPy inference in [locomotion.py](../locomotion.py) uses the original
identity normalization, five 45-component observations, an ELU MLP with a
32-component L2-normalized latent, and an ELU actor. Its maximum absolute
action discrepancy vs. the local CPU TorchScript export was 1.91e-5 on a
100-observation sequence (NumPy default_rng(1), standard normal, float32).
Observation and motor conventions follow `deploy/deploy_mujoco/deploy_go2.py`
and the `go2_explore/control/go2_rl_gym/deploy/deploy_mujoco/configs/go2.yaml`
configuration (command scaling 2, 2, 0.25). The office controller adds
rate limiting, slow-speed compensation, limited integral feedback using
simulated base velocity, and a separate balanced four-foot standing mode.

Call `ctrl = Locomotion(m, d)` after `m, d = run_office.load()`. Each
`ctrl.step(vx, vy, wz)` applies only 12 joint torques and advances exactly
one 0.002 s physics step. Sample commands at every call; the policy updates
every ten steps. There is no second `mj_step` to call. Use `mj_forward`
if the newest kinematics are needed for a subsequent sensor reading.
`ctrl.ready` becomes true after 4 simulation seconds; earlier commands are
ignored. For a reset use `mj_resetDataKeyframe`, then `mj_forward`, then
`ctrl.reset()`. The controller is not an obstacle avoidance system.

The command frame is +X forward, +Y left, +yaw left. Input limits are
[-0.35, 0.50] m/s, [-0.30, 0.30] m/s, and [-0.80, 0.80] rad/s; recommend
0.25–0.30 forward, 0.18 sideways and 0.4–0.45 yaw for office navigation.
Send zero on key release; after braking for about 0.5 s it holds the static
stance. The startup home height is about 0.288 m, walking about 0.35–0.37 m.
Allow extra vertical clearance above the original static map projection.

To smoke-test on the office model from the project root:

```python
from run_office import load
from locomotion import Locomotion
import numpy as np

m, d = load()
ctrl = Locomotion(m, d)
for _ in range(2000):
    ctrl.step(0, 0, 0)
assert ctrl.ready
start = d.qpos[:2].copy()
for _ in range(5000):
    ctrl.step(.30, 0, 0)
print('10 s displacement, m:', d.qpos[:2] - start)
for _ in range(500):
    ctrl.step(0, 0, 0)
stop = d.qpos[:2].copy()
for _ in range(5000):
    ctrl.step(0, 0, 0)
print('10 s stationary drift, mm:', 1000 * np.linalg.norm(d.qpos[:2] - stop))
```
