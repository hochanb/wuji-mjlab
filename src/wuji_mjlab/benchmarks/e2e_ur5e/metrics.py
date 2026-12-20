# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Wuji Technology Co., Ltd.
"""Per-episode metrics from the sim state alone (no reward, no method
internals), accumulated over each env's first episode."""

from __future__ import annotations

import torch

from wuji_mjlab.benchmarks.e2e_ur5e import spec
from wuji_mjlab.benchmarks.e2e_ur5e.env import TERMINATIONS, bench_state


class EpisodeTracker:
  """Call ``update(env)`` after every step (before resetting the done envs);
  ``done`` marks the envs whose first episode has ended."""

  def __init__(self, env):
    n, dev = env.num_envs, env.device
    self.env = env
    z = lambda dtype=torch.float32: torch.zeros(n, device=dev, dtype=dtype)  # noqa: E731
    self.done = z(torch.bool)
    self.length = z(torch.long)
    self.end_reason = torch.full((n,), -1, device=dev, dtype=torch.long)
    # Streaks and the first step they reached their hold.
    self.success_run, self.pose_run, self.lift_run = (
      z(torch.long),
      z(torch.long),
      z(torch.long),
    )
    self.success_step = torch.full((n,), -1, device=dev, dtype=torch.long)
    self.pose_step = torch.full((n,), -1, device=dev, dtype=torch.long)
    self.lift_step = torch.full((n,), -1, device=dev, dtype=torch.long)
    self.min_pos, self.min_ori = z() + float("inf"), z() + float("inf")
    self.max_press, self.max_press_at_pose = z(), z()
    self.max_hand_table_force = z()
    # The last FINAL_STEPS steps' errors (ring buffers).
    k = spec.FINAL_STEPS
    self._ring_pos = torch.full((n, k), float("nan"), device=dev)
    self._ring_ori = torch.full((n, k), float("nan"), device=dev)
    self._ring_tip = torch.full((n, k, 5), float("nan"), device=dev)
    self._ring_press = torch.full((n, k), float("nan"), device=dev)

  def update(self, env) -> None:
    st = bench_state(env)
    live = ~self.done
    pos_err, ori_err = st.goal_errors()
    depth = st.press_depth()
    off_table = ~(env.scene["object_table"].data.found > 0).any(-1)
    obj_z = st.object_pose_b()[0][:, 2]
    lifted = off_table & (obj_z - st.start_pos_b[:, 2] > spec.LIFT_HEIGHT)
    at_pose = off_table & (pos_err < spec.SUCCESS_POS) & (ori_err < spec.SUCCESS_ORI)
    success = at_pose & (depth >= spec.SUCCESS_PRESS)
    tips = (st.fingertips_w() - st.tip_targets_w()[0]).norm(dim=-1)  # [N, 5]
    force = env.scene["hand_table"].data.force
    force = force.norm(dim=-1).amax(-1) if force.dim() == 3 else force.norm(dim=-1)

    t = env.episode_length_buf  # steps taken in this episode
    self.length = torch.where(live, t, self.length)
    for run, step, cond, hold in (
      (self.success_run, self.success_step, success, spec.SUCCESS_HOLD_STEPS),
      (self.pose_run, self.pose_step, at_pose, spec.SUCCESS_HOLD_STEPS),
      (self.lift_run, self.lift_step, lifted, spec.LIFT_HOLD_STEPS),
    ):
      run.copy_(torch.where(live, torch.where(cond, run + 1, 0), run))
      step.copy_(torch.where(live & (step < 0) & (run >= hold), t, step))
    self.min_pos = torch.where(live, torch.minimum(self.min_pos, pos_err), self.min_pos)
    self.min_ori = torch.where(live, torch.minimum(self.min_ori, ori_err), self.min_ori)
    self.max_press = torch.where(
      live, torch.maximum(self.max_press, depth), self.max_press
    )
    self.max_press_at_pose = torch.where(
      live & at_pose,
      torch.maximum(self.max_press_at_pose, depth),
      self.max_press_at_pose,
    )
    self.max_hand_table_force = torch.where(
      live, torch.maximum(self.max_hand_table_force, force), self.max_hand_table_force
    )
    slot = (t - 1).clamp_min(0) % spec.FINAL_STEPS
    rows = live.nonzero().squeeze(-1)
    s = slot[rows]
    self._ring_pos[rows, s] = pos_err[rows]
    self._ring_ori[rows, s] = ori_err[rows]
    self._ring_tip[rows, s] = tips[rows]
    self._ring_press[rows, s] = depth[rows]

    # Episode ends (the first termination that fired, in TERMINATIONS order).
    tm = env.termination_manager
    ended = live & env.reset_buf
    reason = torch.full_like(self.end_reason, -1)
    for k, name in reversed(list(enumerate(TERMINATIONS))):
      reason = torch.where(tm.get_term(name), k, reason)
    self.end_reason = torch.where(ended, reason, self.end_reason)
    self.done |= ended

  def results(self) -> list[dict]:
    """One record per env (its first episode)."""
    st = bench_state(self.env)
    dt = self.env.step_dt
    nanmean = lambda x: torch.nanmean(x, dim=1)  # noqa: E731
    final_pos, final_ori = nanmean(self._ring_pos), nanmean(self._ring_ori)
    final_tip = torch.nanmean(self._ring_tip, dim=1)
    final_press = nanmean(self._ring_press)
    cols = {
      "episode": st.episode,
      "length_steps": self.length,
      "success": self.success_step >= 0,
      "success_time_s": self.success_step.float() * dt,
      "pose_success": self.pose_step >= 0,
      "lifted": self.lift_step >= 0,
      "lift_time_s": self.lift_step.float() * dt,
      "final_pos_error": final_pos,
      "final_ori_error": final_ori,
      "min_pos_error": self.min_pos,
      "min_ori_error": self.min_ori,
      "final_press_depth": final_press,
      "max_press_depth": self.max_press,
      "max_press_depth_at_pose": self.max_press_at_pose,
      "max_hand_table_force": self.max_hand_table_force,
    }
    host = {k: v.cpu().tolist() for k, v in cols.items()}
    tips = final_tip.cpu().tolist()
    reasons = self.end_reason.cpu().tolist()
    out = []
    for i in range(self.env.num_envs):
      r = {k: v[i] for k, v in host.items()}
      for k in ("success_time_s", "lift_time_s"):
        if r[k] < 0:
          r[k] = None
      r["final_tip_error_to_hint"] = tips[i]
      r["end"] = TERMINATIONS[reasons[i]] if reasons[i] >= 0 else "running"
      out.append(r)
    return out


def summarize(records: list[dict]) -> dict:
  """Rates and means over episodes (times over the successful ones)."""
  import numpy as np

  n = len(records)
  if n == 0:
    return {"episodes": 0}
  col = lambda k: np.array([r[k] for r in records], dtype=float)  # noqa: E731
  rate = lambda k: float(col(k).mean())  # noqa: E731
  times = [r["success_time_s"] for r in records if r["success_time_s"] is not None]
  ends = {
    k: sum(r["end"] == k for r in records) / n for k in (*TERMINATIONS, "running")
  }
  tips = np.array([r["final_tip_error_to_hint"] for r in records], dtype=float)
  return {
    "episodes": n,
    "success_rate": rate("success"),
    "pose_success_rate": rate("pose_success"),
    "lift_rate": rate("lifted"),
    "success_time_s_mean": float(np.mean(times)) if times else None,
    "final_pos_error_mean": float(np.nanmean(col("final_pos_error"))),
    "final_pos_error_median": float(np.nanmedian(col("final_pos_error"))),
    "final_ori_error_mean": float(np.nanmean(col("final_ori_error"))),
    "final_ori_error_median": float(np.nanmedian(col("final_ori_error"))),
    "final_press_depth_mean": float(np.nanmean(col("final_press_depth"))),
    "max_press_depth_at_pose_mean": float(np.mean(col("max_press_depth_at_pose"))),
    "max_hand_table_force_mean": float(np.mean(col("max_hand_table_force"))),
    "final_tip_error_to_hint_mean": np.nanmean(tips, axis=0).round(4).tolist(),
    "end": ends,
  }
