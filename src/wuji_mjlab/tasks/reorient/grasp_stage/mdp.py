# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Wuji Technology Co., Ltd.
"""Grasp-stage MDP terms: reset to an initial grasp, grasp observations,
grasp rewards and the object speed limit."""

from __future__ import annotations

import math

import mujoco
import numpy as np
import torch
from mjlab.entity import Entity
from mjlab.managers.event_manager import requires_model_fields
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.utils.lab_api.math import quat_apply, quat_error_magnitude, quat_mul

from wuji_mjlab.tasks.reorient.grasp_stage.schema import load_grasp_sets
from wuji_mjlab.tasks.reorient.mdp import state_cache
from wuji_mjlab.tasks.reorient.mdp._env_utils import resolve_env_ids
from wuji_mjlab.tasks.reorient.mdp.cage import read_cage_penalty_counter
from wuji_mjlab.tasks.reorient.mdp.observations import (
  goal_pos_err_in_tag,
  goal_rot_err_6d,
)
from wuji_mjlab.tasks.reorient.mdp.rewards import (
  orientation_alignment,
  position_alignment,
  tolerance,
)

_ROBOT = SceneEntityCfg("robot")
_OBJECT = SceneEntityCfg("object")
_FINGERS = ".*_finger.*_joint.*"


def _mocap_to_palm(env, robot: Entity, palm_pattern: str):
  """Palm pose in the mocap (mount) body frame with the wrist joints at zero."""
  cache = getattr(env, "_grasp_stage_mocap_to_palm", None)
  if cache is not None:
    return cache
  m = env.sim.mj_model
  d = mujoco.MjData(m)
  mujoco.mj_kinematics(m, d)
  palm = int(robot.indexing.body_ids[robot.find_bodies(palm_pattern)[0][0]])
  root = robot.indexing.root_body_id
  rr = d.xmat[root].reshape(3, 3)
  pos = rr.T @ (d.xpos[palm] - d.xpos[root])
  quat = np.zeros(4)
  mujoco.mju_mat2Quat(quat, (rr.T @ d.xmat[palm].reshape(3, 3)).ravel())
  cache = (
    torch.tensor(pos, dtype=torch.float32, device=env.device),
    torch.tensor(quat, dtype=torch.float32, device=env.device),
  )
  env._grasp_stage_mocap_to_palm = cache
  return cache


def _cached(env, key, build):
  """Per-env memo for values derived from term parameters (built once)."""
  cache = env.__dict__.setdefault("_grasp_stage_cache", {})
  if key not in cache:
    cache[key] = build()
  return cache[key]


def host_tensor(array: np.ndarray) -> torch.Tensor:
  """A CPU tensor sharing memory with ``array`` (float32, contiguous)."""
  return torch.from_numpy(np.ascontiguousarray(array, dtype=np.float32))


def gather_rows(tables: tuple[torch.Tensor, ...], idx: torch.Tensor, device):
  """Rows ``idx`` of CPU tables of equal length, gathered on the CPU and sent
  to ``device`` in one copy; each table's rows flattened, in table order."""
  rows = [t[idx].reshape(len(idx), -1) for t in tables]
  sent = torch.cat(rows, dim=1).to(device)
  return sent.split([r.shape[1] for r in rows], dim=1)


def sample_rows(tables: tuple[torch.Tensor, ...], n: int, device):
  """Draw n rows (with replacement) of CPU tables; returns the CPU indices and
  the rows on ``device`` (see ``gather_rows``)."""
  idx = torch.randint(0, tables[0].shape[0], (n,))
  return idx, gather_rows(tables, idx, device)


def _init_grasp_tables(env, grasp_sets: tuple[str, ...], hand: str):
  """The initial grasp sets' object poses and joint angles as CPU tensors over
  the loaded arrays (no copy); only drawn rows go to the device."""

  def build():
    grasps = load_grasp_sets(grasp_sets, hand)
    return tuple(
      host_tensor(a) for a in (grasps.object_pos, grasps.object_quat, grasps.joint_q)
    )

  return _cached(env, ("init_grasps", tuple(grasp_sets), hand), build)


def reset_to_init_grasp(
  env,
  env_ids,
  grasp_sets: tuple[str, ...],
  hand: str = "wuji_hand2_right",
  palm_pattern: str = ".*_palm_link",
  finger_joint_pattern: str = _FINGERS,
  robot_cfg: SceneEntityCfg = _ROBOT,
  object_cfg: SceneEntityCfg = _OBJECT,
) -> None:
  """Put the fingers and the object in an initial grasp drawn per env from
  the ``grasp_sets`` folders.

  The object pose is in the hand base (palm) frame. The palm pose comes from
  the mount (mocap) pose just written by the robot reset with the wrist at
  zero, as body kinematics are stale on the reset path; run after it.
  """
  env_ids = resolve_env_ids(env, env_ids)
  if env_ids.numel() == 0:
    return
  robot: Entity = env.scene[robot_cfg.name]
  obj: Entity = env.scene[object_cfg.name]
  dev, n = env.device, env_ids.numel()
  idx, (pos, quat, q) = sample_rows(_init_grasp_tables(env, grasp_sets, hand), n, dev)
  # Row drawn per env, for goals chosen near the initial grasp
  # (GraspGoalCommandCfg.goal_neighbors; the command resets after the events).
  init_index = env.__dict__.setdefault(
    "_init_grasp_index", torch.zeros(env.num_envs, dtype=torch.long, device=dev)
  )
  init_index[env_ids] = idx.to(dev)

  joint_ids = _cached(
    env,
    ("joints", finger_joint_pattern),
    lambda: robot.find_joints(finger_joint_pattern)[0],
  )
  robot.write_joint_state_to_sim(
    q, torch.zeros_like(q), joint_ids=joint_ids, env_ids=env_ids
  )

  mocap = robot.indexing.mocap_id
  mount_pos = env.sim.data.mocap_pos[env_ids, mocap]
  mount_quat = env.sim.data.mocap_quat[env_ids, mocap]
  off_pos, off_quat = _mocap_to_palm(env, robot, palm_pattern)
  palm_pos = mount_pos + quat_apply(mount_quat, off_pos.expand(n, 3))
  palm_quat = quat_mul(mount_quat, off_quat.expand(n, 4))
  pos_w = palm_pos + quat_apply(palm_quat, pos)
  quat_w = quat_mul(palm_quat, quat)
  obj.write_root_link_pose_to_sim(torch.cat((pos_w, quat_w), -1), env_ids=env_ids)
  obj.write_root_link_velocity_to_sim(torch.zeros(n, 6, device=dev), env_ids=env_ids)


# -- observations ------------------------------------------------------------
def grasp_tip_error(
  env, command_name: str = "reorient_command", noise=None
) -> torch.Tensor:
  """[N, F*3] tip offsets from their contact points, object frame; exactly
  zero for fingers with w_tip = 0 (``noise`` is added before the mask)."""
  cmd = env.command_manager.get_term(command_name)
  offset = cmd.tip_offset_b()
  if noise is not None:
    offset = noise.apply(offset)
  return (offset * (cmd.tip_weights > 0).unsqueeze(-1)).flatten(1)


def grasp_weights(env, command_name: str = "reorient_command") -> torch.Tensor:
  """[N, 2 + 2F] the goal grasp's (w_pos, w_rot), w_tip and w_joint."""
  cmd = env.command_manager.get_term(command_name)
  return torch.cat((cmd.pose_weights, cmd.tip_weights, cmd.joint_weights), dim=-1)


def grasp_rot_err_6d(
  env, command_name: str = "reorient_command", noise=None, **kwargs
) -> torch.Tensor:
  """``goal_rot_err_6d`` (same parameters), exactly zero for goals with
  w_rot = 0: ``noise`` (the term's sensor noise) is added before the mask."""
  cmd = env.command_manager.get_term(command_name)
  obs = goal_rot_err_6d(env, command_name, **kwargs)
  if noise is not None:
    obs = noise.apply(obs)
  return obs * (cmd.pose_weights[:, 1:2] > 0).float()


def grasp_pos_err(
  env, command_name: str = "reorient_command", noise=None, **kwargs
) -> torch.Tensor:
  """``goal_pos_err_in_tag`` (same parameters), exactly zero for goals with
  w_pos = 0: ``noise`` is added before the mask."""
  cmd = env.command_manager.get_term(command_name)
  obs = goal_pos_err_in_tag(env, command_name, **kwargs)
  if noise is not None:
    obs = noise.apply(obs)
  return obs * (cmd.pose_weights[:, 0:1] > 0).float()


# Observation groups are ordered [env obs, condition]: terms measured from the
# environment (they carry the sensor noise) first, then the goal condition,
# never noised.
CONDITION_TERMS = ("grasp_weights", "grasp_joint_goal", "object_encoding")


def _object_joints(env, joint_names: str) -> torch.Tensor:
  """The object's joints as a device index tensor (a Python list would be
  copied to the device on every call, which CUDA graph capture forbids)."""
  obj: Entity = env.scene[_OBJECT.name]
  return _cached(
    env,
    ("object_joints", joint_names),
    lambda: torch.tensor(obj.find_joints(joint_names)[0], device=env.device),
  )


@requires_model_fields("jnt_stiffness")
def randomize_articulation_stiffness(
  env, env_ids, joint_names: str, scale_range: tuple[float, float] = (1.0, 1.0)
) -> None:
  """Scale the object's articulation spring stiffness per env (one draw per
  env for all its joints): e.g. (1.6, 2.4) presses about twice as hard, +-20%.
  The preload against the rest stop (springref) scales with it."""
  env_ids = resolve_env_ids(env, env_ids)
  if env_ids.numel() == 0:
    return
  obj: Entity = env.scene[_OBJECT.name]
  joints = obj.indexing.joint_ids[_object_joints(env, joint_names)].long()
  default = env.sim.get_default_field("jnt_stiffness")[joints]
  scale = torch.empty(env_ids.numel(), 1, device=env.device).uniform_(*scale_range)
  grid_env, grid_joint = torch.meshgrid(env_ids.long(), joints, indexing="ij")
  env.sim.model.jnt_stiffness[grid_env, grid_joint] = default.unsqueeze(0) * scale


def articulation_joint_pos(
  env, joint_names: str, rest: float, pressed: float
) -> torch.Tensor:
  """[N, J] the object's articulation joints, 1 at ``rest`` (released) to -1
  at ``pressed`` (e.g. the spray trigger at the bottom, the stapler closed)."""
  obj: Entity = env.scene[_OBJECT.name]
  q = obj.data.joint_pos[:, _object_joints(env, joint_names)]
  return (2.0 * (q - pressed) / (rest - pressed) - 1.0).clamp(-1.0, 1.0)


def articulation_press(
  env,
  joint_names: str,
  rest: float,
  pressed: float,
  command_name: str = "reorient_command",
  finger: int = 1,
  pos_bound: float = 0.015,
  ori_bound: float = 0.3,
  tip_bound: float = 0.01,
) -> torch.Tensor:
  """How far the object's articulation is pressed from ``rest`` towards
  ``pressed`` (0..1, mean over its joints), paid only once the object is near
  its goal pose (position within ``pos_bound`` [m], orientation within
  ``ori_bound`` [rad]) and ``finger``'s tip (1: index) within ``tip_bound``
  [m] of its target, which rides on the pressed part."""
  cmd = env.command_manager.get_term(command_name)
  obj: Entity = env.scene[_OBJECT.name]
  q = obj.data.joint_pos[:, _object_joints(env, joint_names)]
  depth = ((q - rest) / (pressed - rest)).clamp(0.0, 1.0).mean(-1)
  ori = quat_error_magnitude(obj.data.root_link_quat_w, cmd.goal_quat_w)
  tip = cmd.tip_offset_b()[:, finger].norm(dim=-1)
  gate = (cmd.pos_error() < pos_bound) & (ori < ori_bound) & (tip < tip_bound)
  return gate.float() * depth


def observation_layout(env) -> dict[str, list[dict]]:
  """Per observation group, each term's slice, kind and noise, in order."""
  om, layout = env.observation_manager, {}
  for group, names in om.active_terms.items():
    cfg, start, rows = om.cfg[group], 0, []
    for name, dims in zip(names, om.group_obs_term_dim[group], strict=True):
      size = int(np.prod(dims))
      term = cfg.terms[name]
      noise = term.noise or term.params.get("noise")
      rows.append(
        {
          "term": name,
          "slice": [start, start + size],
          "kind": "condition" if name in CONDITION_TERMS else "env",
          "history": term.history_length,
          "noise": type(noise).__name__ if noise is not None else None,
        }
      )
      start += size
    layout[group] = rows
  return layout


def grasp_joint_goal(
  env, command_name: str = "reorient_command", asset_cfg: SceneEntityCfg = _ROBOT
) -> torch.Tensor:
  """[N, F*J] goal finger joint angles, normalised like the joint observation
  (soft limits to [-1, 1])."""
  cmd = env.command_manager.get_term(command_name)
  robot: Entity = env.scene[asset_cfg.name]
  limits = robot.data.soft_joint_pos_limits[:, cmd.finger_joint_index]
  center = 0.5 * (limits[..., 0] + limits[..., 1])
  half = 0.5 * (limits[..., 1] - limits[..., 0])
  return ((cmd.joint_goal - center) / (half + 1e-6)).clamp(-1.0, 1.0)


def object_encoding(env, encoding: tuple[float, ...]) -> torch.Tensor:
  """[N, D] the object's preprocessed shape encoding (one object per stage)."""
  e = _cached(
    env,
    ("encoding", tuple(encoding)),
    lambda: torch.tensor(encoding, dtype=torch.float32, device=env.device),
  )
  return e.expand(env.num_envs, -1)


# -- rewards -----------------------------------------------------------------
def _pose_gate(cmd, ori_bound, ori_margin, pos_bound, pos_margin) -> torch.Tensor:
  """Closeness to the goal pose; a part weighted 0 does not gate."""
  ori_err = quat_error_magnitude(cmd.object.data.root_link_quat_w, cmd.goal_quat_w)
  ori = tolerance(ori_err, bounds=(0.0, ori_bound), margin=ori_margin)
  pos = tolerance(cmd.pos_error(), bounds=(0.0, pos_bound), margin=pos_margin)
  w = cmd.pose_weights
  return torch.where(w[:, 1] > 0, ori, 1.0) * torch.where(w[:, 0] > 0, pos, 1.0)


def grasp_orientation_alignment(
  env, command_name: str = "reorient_command", **kwargs
) -> torch.Tensor:
  """``orientation_alignment`` scaled by the goal's w_rot."""
  cmd = env.command_manager.get_term(command_name)
  return cmd.pose_weights[:, 1] * orientation_alignment(env, command_name, **kwargs)


def grasp_position_alignment(
  env, command_name: str = "reorient_command", **kwargs
) -> torch.Tensor:
  """``position_alignment`` scaled by the goal's w_pos."""
  cmd = env.command_manager.get_term(command_name)
  return cmd.pose_weights[:, 0] * position_alignment(env, command_name, **kwargs)


def _weighted_mean(values: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
  return (values * weights).sum(-1) / weights.sum(-1).clamp_min(1e-6)


def grasp_tip_proximity(
  env,
  command_name: str = "reorient_command",
  scale: float = 0.02,
  angle_power: float = 2.0,
  ori_bound: float = 0.2,
  ori_margin: float = 0.3,
  pos_bound: float = 0.01,
  pos_margin: float = 0.02,
  gate_floor: float = 0.0,
) -> torch.Tensor:
  """w_tip-weighted mean over fingers of exp(-d / scale) (1 - theta/pi)^p, d
  the tip's distance from its contact point and theta its angle off the
  normal, scaled by how close the object is to its goal pose (see
  ``fingertip_target_proximity``). Zero when every w_tip is 0."""
  cmd = env.command_manager.get_term(command_name)
  d = cmd.tip_offset_b().norm(dim=-1)
  facing = (1.0 - torch.acos(cmd.tip_cos().clamp(-1.0, 1.0)) / math.pi).pow(angle_power)
  per_finger = torch.exp(-d / scale) * facing
  gate = _pose_gate(cmd, ori_bound, ori_margin, pos_bound, pos_margin)
  gate = gate_floor + (1.0 - gate_floor) * gate
  return gate * _weighted_mean(per_finger, cmd.tip_weights)


def grasp_joint_proximity(
  env,
  command_name: str = "reorient_command",
  scale: float = 0.2,
  ori_bound: float = 0.2,
  ori_margin: float = 0.3,
  pos_bound: float = 0.01,
  pos_margin: float = 0.02,
  gate_floor: float = 0.0,
  joint_importance: tuple[float, ...] | None = None,
  joint_reduce: str = "max",
) -> torch.Tensor:
  """Hand-shape reward with the same goal-pose gate; zero when every w_joint
  is 0.

  Without ``joint_importance``: the w_joint-weighted mean over fingers of
  exp(-e / scale), e the finger's largest joint error [rad]. With it (one
  value per finger joint, base first), errors near the base, which the
  finger's kinematics amplify towards the tip, count more than those near the
  tip:

  - ``joint_reduce="max"``: e = the finger's largest importance * joint
    error, then the w_joint-weighted mean over fingers. No joint can be left
    far off cheaply.
  - ``joint_reduce="mean"``: the weighted mean over every finger joint of
    exp(-e / scale), weight w_joint(finger) * importance(joint)."""
  cmd = env.command_manager.get_term(command_name)
  gate = _pose_gate(cmd, ori_bound, ori_margin, pos_bound, pos_margin)
  gate = gate_floor + (1.0 - gate_floor) * gate
  if joint_importance is None:
    per_finger = torch.exp(-cmd.joint_error() / scale)
    return gate * _weighted_mean(per_finger, cmd.joint_weights)
  err = cmd.joint_errors()  # [N, F, J]
  importance = state_cache.constant(
    cmd,
    f"joint_importance{tuple(joint_importance)}",
    lambda: torch.tensor(joint_importance, dtype=err.dtype, device=err.device),
  )
  if importance.shape[0] != err.shape[-1]:
    raise ValueError(
      f"joint_importance has {importance.shape[0]} values, fingers have "
      f"{err.shape[-1]} joints"
    )
  if joint_reduce == "max":
    per_finger = torch.exp(-(err * importance).amax(-1) / scale)
    return gate * _weighted_mean(per_finger, cmd.joint_weights)
  if joint_reduce != "mean":
    raise ValueError(f"joint_reduce must be 'max' or 'mean', got {joint_reduce!r}")
  weights = cmd.joint_weights.unsqueeze(-1) * importance
  per_joint = torch.exp(-err / scale)
  return gate * _weighted_mean(per_joint.flatten(1), weights.flatten(1))


def speed_limit_drop_penalty(
  env,
  term_name: str = "object_speed_limit",
  max_outside_steps: int = 10,
  drop_scale: float = 4.0,
) -> torch.Tensor:
  """[N] at an object-speed-limit termination, the cage-escape penalty a drop
  would still have cost; 0 otherwise. Weight it like cage_escape.

  A drop costs cage_escape's escalation ``k / M * drop_scale`` on each of
  its ``M = max_outside_steps`` steps outside the cage (k = 1..M) before
  cage_drop ends the episode. The speed limit ends it at once, which a
  policy can trigger on purpose (flick the object) to escape that cost; this
  charges the remaining steps ``k = c+1..M`` (c: the cage counter so far).
  Terminations are computed before rewards, so this reads this step's."""
  ended = env.termination_manager.get_term(term_name).float()
  counter = read_cage_penalty_counter(env)
  m = float(max(int(max_outside_steps), 1))
  c = torch.zeros_like(ended) if counter is None else counter.clamp(0.0, m)
  remaining = drop_scale / m * (m * (m + 1) - c * (c + 1)) / 2
  return ended * remaining


# -- terminations ------------------------------------------------------------
def object_speed_limit(
  env,
  max_lin_vel: float = 3.0,
  max_ang_vel: float = 20.0,
  max_ang_vel_in_cage: float = 50.0,
  asset_cfg: SceneEntityCfg = _OBJECT,
) -> torch.Tensor:
  """End the episode once the object moves implausibly fast [m/s, rad/s].

  mujoco-warp's implicitfast integrates a free body's gyroscopic term
  explicitly, so an object leaving the hand spinning at a few tens of rad/s
  spins up by itself and is flung away. The angular limit is ``max_ang_vel``
  outside the cage (dropping) and ``max_ang_vel_in_cage`` in the hand.
  """
  data = env.scene[asset_cfg.name].data
  ang = data.root_link_ang_vel_w.norm(dim=-1)
  counter = read_cage_penalty_counter(env)
  if counter is None:
    limit = torch.full_like(ang, max_ang_vel)
  else:
    limit = torch.where(counter > 0, max_ang_vel, max_ang_vel_in_cage)
  return (data.root_link_lin_vel_w.norm(dim=-1) > max_lin_vel) | (ang > limit)
