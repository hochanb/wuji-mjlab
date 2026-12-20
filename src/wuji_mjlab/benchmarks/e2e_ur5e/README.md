# E2E UR5e benchmark (`e2e_ur5e-v0`)

A UR5e arm with the Wuji Hand 2 over a table. Each episode places one
articulated object (stapler, spray, cutter, tongs or syringe) on the table
with the hand in a pre-grasp near it. The policy must pick the object up,
bring it to a goal pose in the robot's base frame, and press its articulated
part there.

The benchmark is a fixed env, a fixed set of episodes, and metrics computed
from the sim state alone. It does not depend on any training pipeline: no
module here imports `wuji_mjlab.tasks`, `wuji_mjlab.rl` or `rsl_rl`
(`tests/test_e2e_ur5e_bench.py` checks this). Rewards, observations and
curricula used for training can change freely without changing the
benchmark. Whenever `spec.py` or the episode sets change, bump
`spec.VERSION`. Compare results only within one version.

## Files

| file | contents |
|---|---|
| `spec.py` | robot, objects, physics, action layout, episode length, terminations, success criteria |
| `episodes.py` | episode sets (`assets/benchmarks/e2e_ur5e/<object>_{train,test}.npz`) |
| `env.py` | the mjlab env: resets from the episode set, `state` / `hint` observations, no reward, no auto-reset |
| `metrics.py` | per-episode metrics and the summary |
| `evaluate.py` | runs a policy on a split and writes JSON |

## Episodes

- **`train`**: 2048 episodes per object, for methods to learn from.
- **`test`**: 256 episodes per object, for reporting.

Each episode stores:

- the robot's joints: the arm in a reachable pre-grasp and the hand at its default shape;
- the object's pose, resting on the table;
- the object's goal pose;
- a reference goal grasp.

The goal grasp is a **hint**: a grasp with which the arm reaches that goal and
the press finger sits on the part. It is not part of success; a method may
grasp however it likes.

The sets were generated once by `src/tools/make_e2e_bench_episodes.py` from
the e2e training env's pre-grasp resets. The generating commit is recorded
in each file's `meta.source`.

Caveats:

- The pre-grasp IK table and the goal IK table are shared pools, so train and
  test draw different combinations from the same pools.
- Goals are filtered to those the arm reaches with the reference grasp.

## Interface

**Action.** 26 absolute joint position targets [rad], clamped to the soft
limits: the 6 arm joints (shoulder_pan .. wrist_3), then the 20 finger joints
(thumb joints 1-4, then index, middle, ring, pinky). Control runs at 50 Hz
(timestep 0.01 s, decimation 2). A method with another action space converts
to this on its side.

**Observations.** The observation is a dict of flat tensors. Layouts are in
`env.STATE_LAYOUT` and `env.HINT_LAYOUT`. All poses are in the robot's base
frame.

- `state` (99 values):
  - robot joint positions and velocities
  - object pose and velocity
  - press depth (0 at rest .. 1 pressed)
  - goal pose
  - last action
- `hint` (57 values), from the reference grasp:
  - palm target pose
  - fingertip target points and normals
  - finger joint goals

A method may read more from the sim (`env.scene`) but must not write to it.

**Episode end.** An episode ends on:

- the 10 s time limit;
- the object dropping below 0.15 m (off the table);
- an arm link touching the table (collision);
- a solver blow-up.

Hand-table forces are recorded, not ended on.

## Metrics (per episode, then summarized)

| metric | definition |
|---|---|
| `success` | held (no object-table contact), within 3 cm and 0.3 rad of the goal, and pressed to depth ≥ 0.8, all at once for 25 steps (0.5 s) in a row |
| `pose_success` | the same without the press |
| `lifted` | off the table and 3 cm above its start for 10 steps in a row |
| `success_time_s` | when the success hold completed |
| `final_pos_error`, `final_ori_error`, `final_press_depth` | averaged over the episode's last 50 steps (1 s) |
| `min_*`, `max_press_depth`, `max_press_depth_at_pose`, `max_hand_table_force` | over the episode |
| `final_tip_error_to_hint` | fingertip sites to the reference grasp's targets (diagnostic only) |
| `end` | how the episode ended |

## Running

```bash
# the floor: hold the starting pose
python -m wuji_mjlab.benchmarks.e2e_ur5e.evaluate --object stapler_pd --policy hold

# any policy: package.module:factory returning an object with
#   reset(env_ids), act(obs) -> [N, 26]
#   (optional) bind(env), extend_env_cfg(cfg)
python -m wuji_mjlab.benchmarks.e2e_ur5e.evaluate --object stapler_pd \
    --policy my_pkg.my_policy:make --policy-arg key=value --out result.json
```

In Python, `evaluate(policy, object_name, split)` returns the summary and
per-episode records. To train on the benchmark env, use
`env.make_env(object, EpisodeSet.load(spec.episodes_path(object, "train")),
num_envs, mode="train")`. It plays a random train episode on each reset; call
`env.reset(env_ids=...)` for done envs (no auto-reset), with your own reward.

`extend_env_cfg(cfg)` may only add things that read the state: observation
groups, commands that do not write the sim, and sensors. Physics, actions,
resets and terminations stay the benchmark's. Our own rsl_rl e2e policies run
through such an adapter, `wuji_mjlab.tasks.reorient.e2e.bench_policy:load`
(`--policy-arg checkpoint=<run>/model_N.pt`).

Note: `import mjlab` loads every installed task package through mjlab's entry
points, `wuji_mjlab.tasks` included. That package installs sync-free resets
(same semantics as mjlab's) and, with `WUJI_SIM_CHUNK_SIZE` set, chunked
physics (same results, bounded memory). Neither changes the benchmark's
outcomes.
