# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Wuji Technology Co., Ltd.
"""SimToolReal's rewards (Lum et al. 2026, arXiv 2602.16863) for the
table_to_align task (pick the object up from the table in any grasp, bring it
to its goal pose): every shaping term pays only the improvement over the best
value so far in the episode, ``max(d* - d, 0)``, plus one-off bonuses, so
standing still earns nothing and no term can be farmed.

Before the object is lifted (LIFT_HEIGHT above its spawn; a grasp alone does
not count):

- approach: ``50 * sum_tips max(d*_tip - d_tip, 0)``, the fingertips'
  distances to the object surface;
- lift: ``20 * clip(z - z_spawn, 0, 0.5)`` per step, and 300 once on
  lifting (SimToolReal's +0.05 offset dropped: it paid the object at rest).

Afterwards:

- goal: ``200 * max(d* - d, 0)``, d the largest distance between the
  object's keypoints and the goal's (4 corners of its bounding box, 1.5x);
- success: within the tolerance of the goal pays 100 per step; 10 steps
  within it, not necessarily in a row, reach the goal (1000 in all: the
  count is kept on leaving, as SimToolReal's default
  forceConsecutiveNearGoalSteps False; counting only consecutive steps while
  paying per step let a policy step out every 9 steps and collect the bonus
  without ever reaching the goal) and a new one is drawn near
  it (SimToolReal's delta goals, from the reachable-goal table: within
  0.1 m per axis and 90 deg), the goal tracker and the time limit restarted;
  the 50th goal ends the episode. The tolerance follows SimToolReal's
  curriculum: from 10 cm, x0.9 whenever the recent episodes reached 3 goals
  on average, down to 2 cm.

Smoothness: ``-0.03 |qdot_arm|_1 - 0.003 |qdot_hand|_1`` per step.

The rewards depend on the episode's best values so far: the critic also sees
them (``critic_*`` terms: the trackers, the keypoint errors, object and palm
velocities, the episode's progress and the last reward).
"""

from __future__ import annotations

import functools

import numpy as np
import torch
from mjlab.utils.lab_api.math import quat_apply, quat_apply_inverse

from wuji_mjlab.tasks.reorient.e2e.mdp import _base_pose, _cmd, object_corners

APPROACH = 50.0
LIFT = 20.0
LIFT_CLIP = 0.5
LIFT_BONUS = 300.0
LIFT_HEIGHT = 0.10  # above the spawn: the only way to count as lifted
GOAL = 200.0
SUCCESS_BONUS = 1000.0
SUCCESS_STEPS = 10
KEYPOINT_SCALE = 1.5
ARM_VEL = 0.03
HAND_VEL = 0.003
# The success tolerance on the keypoint distance (curriculum).
TOL_START = 0.10
TOL_MIN = 0.02
TOL_DECAY = 0.9
TOL_INTERVAL = 3000  # env steps between checks
# Shrink when the episodes ended since the last check reached this many goals
# on average (SimToolReal's tolerance_curriculum_success_threshold).
TOL_MEAN_SUCCESSES = 3.0
MAX_SUCCESSES = 50
NEXT_GOAL_DISTANCE = 0.1
NEXT_GOAL_DEGREES = 90.0
TERMS = ("approach", "lift", "lift_bonus", "goal", "success")

_KEYPOINT_SIGNS = ((1, 1, 1), (1, 1, -1), (-1, -1, 1), (-1, -1, -1))


def object_keypoints(compound: str, scale: float = KEYPOINT_SCALE) -> np.ndarray:
  """[4, 3] keypoints in the object's body frame: corners of its bounding
  box (all joints at rest), ``scale`` times as far from its centre."""
  c = np.asarray(object_corners(compound))
  lo, hi = c.min(0), c.max(0)
  centre, half = (lo + hi) / 2, (hi - lo) / 2
  return centre + np.asarray(_KEYPOINT_SIGNS) * half * scale


class ProgressState:
  """Per-env trackers of the rewards (see the module docstring); updated
  once per step by whichever term reads it first."""

  def __init__(self, env, command_name: str, arm_joints):
    cmd = _cmd(env, command_name)
    self.env, self.cmd, dev = env, cmd, env.device
    n = env.num_envs
    self.keypoints = torch.as_tensor(
      object_keypoints(cmd.cfg.compound), dtype=torch.float32, device=dev
    )
    self.arm_ids = torch.tensor(cmd.robot.find_joints(arm_joints)[0], device=dev)
    self.hand_ids = cmd.finger_joint_ids
    inf = float("inf")
    self.tip_best = torch.full((n, 5), inf, device=dev)
    self.kp_best = torch.full((n,), inf, device=dev)
    self.lifted = torch.zeros(n, dtype=torch.bool, device=dev)
    self.lifted_now = torch.zeros(n, dtype=torch.bool, device=dev)
    self.near_steps = torch.zeros(n, dtype=torch.long, device=dev)
    self.success = torch.zeros(n, dtype=torch.bool, device=dev)
    self.successes = torch.zeros(n, dtype=torch.long, device=dev)
    self.mean_successes = torch.zeros((), device=dev)
    self.tolerance = torch.tensor(TOL_START, device=dev)
    self.terms: dict[str, torch.Tensor] = {}
    self.kp_dist = torch.zeros(n, device=dev)
    self.kp_rel_goal = torch.zeros(n, 4, 3, device=dev)
    self._step = -1
    # Tolerance curriculum counters (tensors: no host sync on resets).
    self._ended = torch.zeros((), device=dev)
    self._succeeded = torch.zeros((), device=dev)  # goals reached
    self._last_check = 0

  def reset(self, env_ids: torch.Tensor) -> None:
    inf = float("inf")
    self.tip_best[env_ids] = inf
    self.kp_best[env_ids] = inf
    self.lifted[env_ids] = False
    self.lifted_now[env_ids] = False
    self.near_steps[env_ids] = 0
    self.success[env_ids] = False
    self.successes[env_ids] = 0

  def _keypoint_errors(self) -> torch.Tensor:
    """[N, 4, 3] object keypoints minus the goal's, base frame."""
    pos, quat = self.cmd.object_pose_b()
    kp = self.keypoints.expand(pos.shape[0], -1, -1)
    q = quat[:, None].expand(-1, 4, -1)
    gq = self.cmd.goal_quat_b[:, None].expand(-1, 4, -1)
    obj = pos[:, None] + quat_apply(q, kp)
    goal = self.cmd.goal_pos_b[:, None] + quat_apply(gq, kp)
    return obj - goal

  def update(self) -> None:
    step = int(self.env.common_step_counter)
    if step == self._step:
      return
    self._step = step
    cmd = self.cmd
    pu = cmd.pickup
    pu.update()
    obj = cmd.object

    # Before the lift: fingertips to the object surface, height.
    tip = pu.sdf[:, -5:].clamp_min(0.0)
    rise = obj.data.root_link_pos_w[:, 2] - pu.spawn_pos[:, 2]
    was = self.lifted
    lifted = was | (rise > LIFT_HEIGHT)
    self.lifted_now = lifted & ~was
    self.lifted = lifted
    before = ~was
    best = torch.where(torch.isinf(self.tip_best), tip, self.tip_best)
    approach = (best - tip).clamp_min(0.0).sum(-1) * before
    self.tip_best = torch.where(before[:, None], torch.minimum(best, tip), best)
    lift = rise.clamp(0.0, LIFT_CLIP) * before

    # After: keypoints to the goal (the tracker starts where the object is
    # when it is lifted).
    rel = self._keypoint_errors()
    kp = rel.norm(dim=-1).amax(-1)
    self.kp_rel_goal, self.kp_dist = rel, kp
    kb = torch.where(torch.isinf(self.kp_best), kp, self.kp_best)
    goal = (kb - kp).clamp_min(0.0) * lifted
    self.kp_best = torch.where(lifted, torch.minimum(kb, kp), self.kp_best)

    near = lifted & (kp <= self.tolerance)
    self.near_steps = self.near_steps + near.long()  # kept on leaving (see above)
    reached = self.near_steps >= SUCCESS_STEPS
    self.successes = self.successes + reached.long()
    self.success = self.successes >= MAX_SUCCESSES  # ends the episode
    ids = (reached & ~self.success).nonzero().squeeze(-1)
    if ids.numel():
      self._next_goal(ids)

    self.terms = {
      "approach": APPROACH * approach,
      "lift": LIFT * lift,
      "lift_bonus": LIFT_BONUS * self.lifted_now.float(),
      "goal": GOAL * goal,
      "success": (SUCCESS_BONUS / SUCCESS_STEPS) * near.float(),
    }

  def _next_goal(self, ids: torch.Tensor) -> None:
    """A new goal for ``ids`` near the reached one (the reachable-goal
    table's rows of the same goal grasp); the goal tracker restarts and so
    does the episode's time limit (SimToolReal resets progress_buf)."""
    cmd = self.cmd
    pos, quat, grasp = cmd._goal_table()  # [G, 3], [G, 4], [G]
    gp, gq = cmd.goal_pos_b[ids], cmd.goal_quat_b[ids]
    dp = (pos[None] - gp[:, None]).abs()  # [n, G, 3]
    dot = (quat[None] * gq[:, None]).sum(-1).abs().clamp(max=1.0)
    angle = 2.0 * torch.acos(dot)  # [n, G]
    same = grasp[None] == cmd.grasp_index[ids][:, None]
    moved = (dp.amax(-1) > 1e-4) | (angle > 1e-3)
    ok = (
      same
      & moved
      & (dp.amax(-1) <= NEXT_GOAL_DISTANCE)
      & (angle <= np.radians(NEXT_GOAL_DEGREES))
    )
    # Uniform among the rows in range; without one, the nearest other row of
    # the same grasp (metres + radians / 10).
    score = torch.where(ok, torch.rand_like(angle), -1.0)
    near = -(dp.norm(dim=-1) + angle / 10.0)
    near = torch.where(same & moved, near, -1e9)
    k = torch.where(ok.any(-1), score.argmax(-1), near.argmax(-1))
    cmd.goal_pos_b[ids], cmd.goal_quat_b[ids] = pos[k], quat[k]
    self.kp_best[ids] = float("inf")
    self.near_steps[ids] = 0
    self.env.episode_length_buf[ids] = 0

  def count_episodes(self, env_ids: torch.Tensor) -> dict[str, torch.Tensor]:
    """Count the episodes ending at ``env_ids`` and, every TOL_INTERVAL env
    steps, shrink the tolerance if enough of them succeeded; returns it."""
    ended = self.env.episode_length_buf[env_ids] > 0
    self._ended += ended.sum()
    self._succeeded += (self.successes[env_ids] * ended).sum()
    step = int(self.env.common_step_counter)
    if step - self._last_check >= TOL_INTERVAL:
      mean = self._succeeded / self._ended.clamp_min(1.0)
      self.mean_successes = torch.where(self._ended > 0, mean, self.mean_successes)
      shrink = (self._ended > 0) & (mean >= TOL_MEAN_SUCCESSES)
      self.tolerance = torch.where(
        shrink, (self.tolerance * TOL_DECAY).clamp_min(TOL_MIN), self.tolerance
      )
      self._ended.zero_()
      self._succeeded.zero_()
      self._last_check = step
    return {"tolerance": self.tolerance, "mean_successes": self.mean_successes}


RESET_EVENT = "reset_simtoolreal"
_KEY = "_e2e_simtoolreal"


def _state(env, command_name: str = "object_goal") -> ProgressState:
  """The env's ProgressState (built on first use from the reset event's
  params), updated for this step."""
  s = env.__dict__.get(_KEY)
  if s is None:
    params = dict(env.cfg.events[RESET_EVENT].params)
    s = ProgressState(
      env, params.get("command_name", command_name), params["arm_joints"]
    )
    env.__dict__[_KEY] = s
  s.update()
  return s


# -- event / curriculum -------------------------------------------------------------


def reset_progress(env, env_ids, arm_joints, command_name: str = "object_goal") -> None:
  """Reset event (register as RESET_EVENT): clear the trackers of
  ``env_ids``."""
  s = env.__dict__.get(_KEY)
  if s is None:
    s = ProgressState(env, command_name, arm_joints)
    env.__dict__[_KEY] = s
  if env_ids is None:
    env_ids = torch.arange(env.num_envs, device=env.device)
  s.reset(env_ids)


def tolerance_curriculum(env, env_ids, command_name: str = "object_goal"):
  """Curriculum term: the success tolerance (see ProgressState)."""
  s = env.__dict__.get(_KEY)
  if s is None or env_ids is None:
    return {"tolerance": torch.tensor(TOL_START), "mean_successes": torch.tensor(0.0)}
  return s.count_episodes(env_ids)


# -- rewards ------------------------------------------------------------------------


def progress_term(env, name: str, command_name: str = "object_goal") -> torch.Tensor:
  """One of ProgressState.terms (already scaled: use weight 1)."""
  return _state(env, command_name).terms[name]


def joint_velocity_l1(env, command_name: str = "object_goal") -> torch.Tensor:
  """-(0.03 |qdot_arm|_1 + 0.003 |qdot_hand|_1) (use weight 1)."""
  s = _state(env, command_name)
  qd = s.cmd.robot.data.joint_vel
  return -(
    ARM_VEL * qd[:, s.arm_ids].abs().sum(-1)
    + HAND_VEL * qd[:, s.hand_ids].abs().sum(-1)
  )


def crash_terminated(env, command_name: str = "object_goal") -> torch.Tensor:
  """-1 when the episode ends this step on anything but success or the time
  limit (the rewards above are never negative, so without it ending early
  costs nothing). Off by default (weight 0; ``env.rewards.
  termination_penalty.weight=100``)."""
  tm = env.termination_manager
  crashed = tm.terminated
  if "success" in tm.active_terms:
    crashed = crashed & ~tm.get_term("success")
  return -crashed.float()


# -- terminations -------------------------------------------------------------------


def success(env, command_name: str = "object_goal") -> torch.Tensor:
  """MAX_SUCCESSES goals reached."""
  return _state(env, command_name).success


def dropped_after_lift(env, command_name: str = "object_goal") -> torch.Tensor:
  """Lifted, then back on the table."""
  s = _state(env, command_name)
  return s.lifted & ~s.lifted_now & (env.scene["object_table"].data.found > 0).any(-1)


# -- critic observations ------------------------------------------------------------

CRITIC_CLIP = 100.0


def _finite(best: torch.Tensor, current: torch.Tensor) -> torch.Tensor:
  return torch.where(torch.isinf(best), current, best)


def _sanitized(func):
  """A world whose physics blew up (NaN) is reset by the nan guard, but the
  trackers computed from it that step reach the critic before they are
  refreshed (rsl_rl stops on any NaN observation): zero non-finite values
  and clip the rest, without a host sync."""

  @functools.wraps(func)
  def wrapped(*args, **kwargs):
    out = func(*args, **kwargs)
    return torch.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0).clamp(
      -CRITIC_CLIP, CRITIC_CLIP
    )

  return wrapped


@_sanitized
def critic_trackers(env, command_name: str = "object_goal") -> torch.Tensor:
  """[N, 11] best fingertip-surface distances (5), best keypoint distance,
  lifted, near-goal steps / 10, the current keypoint distance, tolerance,
  goals reached / 10."""
  s = _state(env, command_name)
  tip = s.cmd.pickup.sdf[:, -5:].clamp_min(0.0)
  return torch.cat(
    (
      _finite(s.tip_best, tip),
      _finite(s.kp_best, s.kp_dist)[:, None],
      s.lifted.float()[:, None],
      (s.near_steps.float() / SUCCESS_STEPS)[:, None],
      s.kp_dist[:, None],
      s.tolerance.expand(env.num_envs)[:, None],
      (s.successes.float() / 10.0)[:, None],
    ),
    -1,
  )


@_sanitized
def critic_keypoints_rel_goal(env, command_name: str = "object_goal") -> torch.Tensor:
  """[N, 12] object keypoints minus the goal's (base frame)."""
  return _state(env, command_name).kp_rel_goal.flatten(1)


@_sanitized
def critic_velocities(env, command_name: str = "object_goal") -> torch.Tensor:
  """[N, 12] the object's and the palm's linear and angular velocities, base
  frame."""
  cmd = _cmd(env, command_name)
  _, bq = _base_pose(env)
  obj, rob = cmd.object.data, cmd.robot.data
  vs = (
    obj.root_link_lin_vel_w,
    obj.root_link_ang_vel_w,
    rob.body_link_lin_vel_w[:, cmd.palm_body],
    rob.body_link_ang_vel_w[:, cmd.palm_body],
  )
  return torch.cat([quat_apply_inverse(bq, v) for v in vs], -1)


@_sanitized
def critic_progress(env, command_name: str = "object_goal") -> torch.Tensor:
  """[N, 2] episode progress (0..1) and the last step's reward / 100."""
  t = env.episode_length_buf.float() / float(env.max_episode_length)
  r = env.__dict__.get("reward_buf")
  r = torch.zeros_like(t) if r is None else r
  return torch.stack((t, r / 100.0), -1)
