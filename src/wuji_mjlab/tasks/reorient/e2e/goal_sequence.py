# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Wuji Technology Co., Ltd.
"""A sequence of goals per episode (SimToolReal's delta goals) for the
table_to_align task with our rewards: once the object has been within the
benchmark's success tolerance of its goal (3 cm, 0.3 rad) for HOLD_STEPS
steps (counted per goal, not only in a row: leaving and coming back cannot
collect more), a new goal is drawn near the reached one (draw_next_goal) and
the episode's time limit restarts; the MAX_GOALS-th goal ends the episode
(as a time-out: no penalty for finishing).

The goal bonus pays BONUS / HOLD_STEPS per step within the tolerance while
the count runs (BONUS per goal in all): it has to outweigh what the dense
goal-pose rewards lose while the object moves to the next goal, else
hovering just outside the tolerance pays more than reaching it.
"""

from __future__ import annotations

import numpy as np
import torch

from wuji_mjlab.tasks.reorient.e2e.mdp import _cmd

POS_TOL = 0.03  # m (the benchmark's SUCCESS_POS)
ORI_TOL = 0.3  # rad (SUCCESS_ORI)
HOLD_STEPS = 25  # 0.5 s (SUCCESS_HOLD_STEPS)
MAX_GOALS = 20
# Per goal, in reward-weight units (x dt by the reward manager): the object
# pose terms pay up to 2 x 20 per step and ~ half that ~15 cm / 45 deg off,
# so ~1 s to the next goal costs ~1000.
BONUS = 2000.0
NEXT_GOAL_DISTANCE = 0.1  # m per axis
NEXT_GOAL_DEGREES = 90.0


def draw_next_goal(
  cmd,
  ids: torch.Tensor,
  distance: float = NEXT_GOAL_DISTANCE,
  degrees: float = NEXT_GOAL_DEGREES,
) -> None:
  """A new goal for ``ids`` near the current one (SimToolReal's delta goals,
  from the command's reachable-goal table: rows of the same goal grasp
  within ``distance`` per axis and ``degrees``, uniformly; without one, the
  nearest other row of the same grasp (metres + radians / 10))."""
  pos, quat, grasp = cmd._goal_table()  # [G, 3], [G, 4], [G]
  gp, gq = cmd.goal_pos_b[ids], cmd.goal_quat_b[ids]
  dp = (pos[None] - gp[:, None]).abs()  # [n, G, 3]
  dot = (quat[None] * gq[:, None]).sum(-1).abs().clamp(max=1.0)
  angle = 2.0 * torch.acos(dot)  # [n, G]
  same = grasp[None] == cmd.grasp_index[ids][:, None]
  moved = (dp.amax(-1) > 1e-4) | (angle > 1e-3)
  ok = same & moved & (dp.amax(-1) <= distance) & (angle <= np.radians(degrees))
  score = torch.where(ok, torch.rand_like(angle), -1.0)
  near = -(dp.norm(dim=-1) + angle / 10.0)
  near = torch.where(same & moved, near, -1e9)
  k = torch.where(ok.any(-1), score.argmax(-1), near.argmax(-1))
  cmd.goal_pos_b[ids], cmd.goal_quat_b[ids] = pos[k], quat[k]


class GoalSequence:
  """Per-env goal counters (see the module docstring); updated once per step
  by whichever term reads it first."""

  def __init__(self, env, command_name: str):
    self.env, self.cmd = env, _cmd(env, command_name)
    n, dev = env.num_envs, env.device
    self.near_steps = torch.zeros(n, dtype=torch.long, device=dev)
    self.goals = torch.zeros(n, dtype=torch.long, device=dev)  # reached
    self.counting = torch.zeros(n, dtype=torch.bool, device=dev)
    self.done = torch.zeros(n, dtype=torch.bool, device=dev)
    self._step = -1
    self._ended = torch.zeros((), device=dev)
    self._reached = torch.zeros((), device=dev)
    self.mean_goals = torch.zeros((), device=dev)

  def reset(self, env_ids: torch.Tensor) -> None:
    self.near_steps[env_ids] = 0
    self.goals[env_ids] = 0
    self.counting[env_ids] = False
    self.done[env_ids] = False

  def update(self) -> None:
    step = int(self.env.common_step_counter)
    if step == self._step:
      return
    self._step = step
    cmd = self.cmd
    pos, quat = cmd.object_pose_b()
    pos_err = (cmd.goal_pos_b - pos).norm(dim=-1)
    dot = (quat * cmd.goal_quat_b).sum(-1).abs().clamp(max=1.0)
    ori_err = 2.0 * torch.acos(dot)
    near = (pos_err <= POS_TOL) & (ori_err <= ORI_TOL) & cmd.pickup.grasped
    # Pays while the count runs (at most HOLD_STEPS steps per goal).
    self.counting = near & (self.near_steps < HOLD_STEPS)
    self.near_steps = self.near_steps + near.long()
    reached = self.near_steps >= HOLD_STEPS
    self.goals = self.goals + reached.long()
    self.done = self.goals >= MAX_GOALS  # ends the episode
    ids = (reached & ~self.done).nonzero().squeeze(-1)
    if ids.numel():
      draw_next_goal(cmd, ids)
      self.near_steps[ids] = 0
      self.env.episode_length_buf[ids] = 0
      cmd._update_metrics()  # the pose terms read the new goal's errors

  def count_episodes(self, env_ids: torch.Tensor) -> dict[str, torch.Tensor]:
    """Goals reached per episode, the mean over every num_envs episodes
    ended (``env_ids`` the ones ending now)."""
    ended = self.env.episode_length_buf[env_ids] > 0
    self._ended += ended.sum()
    self._reached += (self.goals[env_ids] * ended).sum()
    full = self._ended >= self.env.num_envs
    self.mean_goals = torch.where(
      full, self._reached / self._ended.clamp_min(1.0), self.mean_goals
    )
    self._ended.masked_fill_(full, 0.0)
    self._reached.masked_fill_(full, 0.0)
    return {"mean_goals": self.mean_goals}


RESET_EVENT = "reset_goal_sequence"
_KEY = "_e2e_goal_sequence"


def _state(env, command_name: str = "object_goal") -> GoalSequence:
  s = env.__dict__.get(_KEY)
  if s is None:
    s = GoalSequence(env, command_name)
    env.__dict__[_KEY] = s
  s.update()
  return s


def reset_goal_sequence(env, env_ids, command_name: str = "object_goal") -> None:
  """Reset event (register as RESET_EVENT): clear the counters of
  ``env_ids``."""
  s = env.__dict__.get(_KEY)
  if s is None:
    s = GoalSequence(env, command_name)
    env.__dict__[_KEY] = s
  if env_ids is None:
    env_ids = torch.arange(env.num_envs, device=env.device)
  s.reset(env_ids)


def goal_bonus(env, command_name: str = "object_goal") -> torch.Tensor:
  """1 / HOLD_STEPS per step within the tolerance while the goal's count runs
  (use weight BONUS: BONUS per goal)."""
  return _state(env, command_name).counting.float() / HOLD_STEPS


def all_goals_reached(env, command_name: str = "object_goal") -> torch.Tensor:
  """MAX_GOALS goals reached (register as a time-out)."""
  return _state(env, command_name).done


def goals_reached_log(env, env_ids, command_name: str = "object_goal"):
  """Curriculum term (logging only): goals reached per episode."""
  s = env.__dict__.get(_KEY)
  if s is None or env_ids is None:
    return {"mean_goals": torch.tensor(0.0)}
  return s.count_episodes(env_ids)


def critic_goal_sequence(env, command_name: str = "object_goal") -> torch.Tensor:
  """[N, 2] the goal's count / HOLD_STEPS, goals reached / MAX_GOALS."""
  s = _state(env, command_name)
  return torch.stack(
    (s.near_steps.float() / HOLD_STEPS, s.goals.float() / MAX_GOALS), -1
  )
