# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Wuji Technology Co., Ltd.
"""What the policy knows of the object: an estimate of its bodies' poses
under a perception model, read by every observation of the object (its pose,
its part boxes, the goal error, the fingertip errors, the wrist target).

Modes (``mode``):

- ``"full"``: tracked every step (the true poses).
- ``"tracked"``: tracked with lapses, as a camera-based pose tracker under
  occlusion: the estimate lags by a delay drawn per episode (0 to
  ``max_delay`` steps) and, at each step, is not updated with a probability
  drawn per episode (uniform in ``dropout``), keeping the last estimate.
- ``"initial"``: seen once, at the episode's start (before the grasp); the
  estimate stays there.

On top, where ``group``'s observations are corrupted (training), one error a
step moves the whole estimate (``object_pose_error``: a shift and a turn
about the root), so every observation of the object sees the same error.
The state lives on the goal command, which marks reset envs and counts the
steps.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from mjlab.utils.lab_api.math import quat_apply, quat_from_angle_axis, quat_mul

MODES = ("full", "tracked", "initial")


def perturb(pos, quat, root, error):
  """Poses (``pos``, ``quat``, world) of object bodies moved with the object
  by ``error`` = (dp, dq): its root (``root``) shifted by dp and the object
  turned by dq (world frame) about it. None: unchanged."""
  if error is None:
    return pos, quat
  dp, dq = error
  dq = dq.expand(*quat.shape[:-1], 4)
  return root + dp + quat_apply(dq, pos - root), quat_mul(dq, quat)


def object_pose_error(
  env, pos_noise: float, rot_noise: float, group: str
) -> tuple[torch.Tensor, torch.Tensor] | None:
  """This step's error of the object's estimate: a shift (uniform in
  +-pos_noise per world axis [m]) and a turn (axis-angle uniform in
  +-rot_noise per axis [rad]), [N, 3] and [N, 4]; None where ``group``'s
  observations are not corrupted (play, the benchmark)."""
  if pos_noise <= 0.0 and rot_noise <= 0.0:
    return None
  manager = getattr(env, "observation_manager", None)
  group_cfg = manager.cfg.get(group) if manager is not None else None
  if group_cfg is None or not group_cfg.enable_corruption:
    return None
  key = int(getattr(env, "common_step_counter", 0))
  cached = env.__dict__.get("_wuji_object_pose_error")
  if cached is not None and cached[0] == key:
    return cached[1]
  n, dev = env.num_envs, env.device
  dp = (torch.rand(n, 3, device=dev) * 2 - 1) * pos_noise
  aa = (torch.rand(n, 3, device=dev) * 2 - 1) * rot_noise
  angle = aa.norm(dim=-1)
  axis = aa / angle.clamp_min(1e-9)[:, None]
  error = (dp, quat_from_angle_axis(angle, axis))
  env.__dict__["_wuji_object_pose_error"] = (key, error)
  return error


@dataclass
class _Estimate:
  ring: torch.Tensor  # [D + 1, N, B, 7] the last true poses, newest first
  est: torch.Tensor  # [N, B, 7] the estimate
  delay: torch.Tensor  # [N] steps
  drop: torch.Tensor  # [N] the chance a step leaves the estimate as it was
  tick: int


def _draw(st: _Estimate, ids: torch.Tensor, max_delay: int, dropout) -> None:
  n = len(ids)
  st.delay[ids] = torch.randint(0, max_delay + 1, (n,), device=ids.device)
  lo, hi = dropout
  st.drop[ids] = lo + (hi - lo) * torch.rand(n, device=ids.device)


def estimated_bodies(
  env,
  command_name: str = "object_goal",
  mode: str = "full",
  pos_noise: float = 0.0,
  rot_noise: float = 0.0,
  group: str = "policy",
  max_delay: int = 0,
  dropout: tuple[float, float] = (0.0, 0.0),
) -> tuple[torch.Tensor, torch.Tensor]:
  """The object's bodies as the policy knows them: positions [N, B, 3] and
  orientations [N, B, 4] (world; body 0 the root)."""
  if mode not in MODES:
    raise ValueError(f"perception mode {mode!r} not in {MODES}")
  cmd = env.command_manager.get_term(command_name)
  obj = cmd.object
  pose = torch.cat((obj.data.body_link_pos_w, obj.data.body_link_quat_w), -1)
  if mode == "full":
    est = pose
  else:
    st: _Estimate | None = cmd.__dict__.get("_perception_estimate")
    if st is None:
      n, dev = env.num_envs, env.device
      st = _Estimate(
        ring=pose[None].repeat(max_delay + 1, 1, 1, 1),
        est=pose.clone(),
        delay=torch.zeros(n, dtype=torch.long, device=dev),
        drop=torch.zeros(n, device=dev),
        tick=cmd.perception_tick,
      )
      _draw(st, torch.arange(n, device=dev), max_delay, dropout)
      cmd.__dict__["_perception_estimate"] = st
    stepped = st.tick != cmd.perception_tick
    if stepped:
      st.ring = torch.roll(st.ring, 1, 0)
      st.ring[0] = pose
      st.tick = cmd.perception_tick
    new = cmd.perception_new
    if stepped and mode == "tracked":
      rows = torch.arange(env.num_envs, device=env.device)
      seen = torch.rand(env.num_envs, device=env.device) >= st.drop
      st.est = torch.where(seen[:, None, None], st.ring[st.delay, rows], st.est)
    if new.any():
      ids = new.nonzero().squeeze(-1)
      st.ring[:, ids] = pose[ids]
      st.est[ids] = pose[ids]
      _draw(st, ids, max_delay, dropout)
      new[ids] = False
    est = st.est
  pos, quat = est[..., :3], est[..., 3:]
  error = object_pose_error(env, pos_noise, rot_noise, group)
  if error is None:
    return pos, quat
  return perturb(pos, quat, pos[:, :1], tuple(e[:, None] for e in error))
