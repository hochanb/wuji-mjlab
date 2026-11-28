# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Wuji Technology Co., Ltd.
"""E2E task terms (observations, rewards, terminations, events, commands).

The UR5e env (``config/wuji_hand2/e2e_ur5e.py``): the object starts on the
table (``reset_object_on_table``) and a goal pose is drawn in the robot's base
frame (``ObjectPoseGoalCommand``). The base frame is the robot entity's root
(the mocap body mjlab puts at the env origin; the UR5e's ``base`` link sits on
it, turned 180 deg about z).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import mujoco
import numpy as np
import torch
from mjlab.entity import Entity
from mjlab.envs.mdp.events import resolve_env_ids
from mjlab.managers.command_manager import CommandTerm, CommandTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.utils.lab_api.math import (
  quat_apply,
  quat_apply_inverse,
  quat_error_magnitude,
  quat_from_euler_xyz,
  quat_inv,
  quat_mul,
  sample_uniform,
)

if TYPE_CHECKING:
  from mjlab.envs.manager_based_rl_env import ManagerBasedRlEnv
  from mjlab.viewer.debug_visualizer import DebugVisualizer

_ROBOT = SceneEntityCfg("robot")
_OBJECT = SceneEntityCfg("object")


def object_corners(compound: str) -> list[list[float]]:
  """Corners of every geom's bounding box in the compound's body frame (at
  the parts' COM, all joints at 0): the lowest of them, turned by an
  orientation, is how far the object reaches below its origin."""
  from wuji_mjlab.assets.objects.inhand_object.compound_objects import compound_spec

  model = compound_spec(compound).compile()
  data = mujoco.MjData(model)
  mujoco.mj_forward(model, data)
  signs = np.array(np.meshgrid([-1, 1], [-1, 1], [-1, 1])).reshape(3, -1).T
  corners = []
  for g in range(model.ngeom):
    center, half = model.geom_aabb[g, :3], model.geom_aabb[g, 3:]
    rot = data.geom_xmat[g].reshape(3, 3)
    corners.append(data.geom_xpos[g] + (center + signs * half) @ rot.T)
  return (np.concatenate(corners) - data.xpos[1]).round(5).tolist()


def _base_pose(env: ManagerBasedRlEnv) -> tuple[torch.Tensor, torch.Tensor]:
  robot: Entity = env.scene[_ROBOT.name]
  return robot.data.root_link_pos_w, robot.data.root_link_quat_w


def reset_object_on_table(
  env: ManagerBasedRlEnv,
  env_ids: torch.Tensor | None,
  x_range: tuple[float, float],
  y_range: tuple[float, float],
  bottom_z_range: tuple[float, float],
  yaw_range: tuple[float, float],
  corners: list[list[float]],
  roll_range: tuple[float, float] = (0.0, 0.0),
  pitch_range: tuple[float, float] = (0.0, 0.0),
  object_cfg: SceneEntityCfg = _OBJECT,
) -> None:
  """Drop the object over the table: x, y in the base frame, a random
  roll / pitch / yaw, its lowest point (of ``corners``, body-frame points
  bounding it, turned by that orientation) at a height in
  ``bottom_z_range``, at rest."""
  env_ids = resolve_env_ids(env, env_ids)
  n = len(env_ids)
  dev = env.device
  lo = torch.tensor([x_range[0], y_range[0], bottom_z_range[0]], device=dev)
  hi = torch.tensor([x_range[1], y_range[1], bottom_z_range[1]], device=dev)
  pos_b = sample_uniform(lo, hi, (n, 3), device=dev)
  roll = sample_uniform(roll_range[0], roll_range[1], (n,), device=dev)
  pitch = sample_uniform(pitch_range[0], pitch_range[1], (n,), device=dev)
  yaw = sample_uniform(yaw_range[0], yaw_range[1], (n,), device=dev)
  quat_b = quat_from_euler_xyz(roll, pitch, yaw)
  pts = torch.tensor(corners, device=dev)  # [K, 3]
  turned = quat_apply(
    quat_b[:, None].expand(n, pts.shape[0], 4).reshape(-1, 4),
    pts.repeat(n, 1),
  ).reshape(n, -1, 3)
  pos_b[:, 2] -= turned[..., 2].min(dim=1).values
  # The base where the reset puts it (its default pose at the env origin):
  # the robot's data still holds the pre-reset pose here.
  robot: Entity = env.scene[_ROBOT.name]
  root = robot.data.default_root_state[env_ids]
  base_pos = root[:, :3] + env.scene.env_origins[env_ids]
  base_quat = root[:, 3:7]
  pos_w = base_pos + quat_apply(base_quat, pos_b)
  quat_w = quat_mul(base_quat, quat_b)
  obj: Entity = env.scene[object_cfg.name]
  obj.write_root_link_pose_to_sim(torch.cat((pos_w, quat_w), -1), env_ids=env_ids)
  obj.write_root_link_velocity_to_sim(torch.zeros(n, 6, device=dev), env_ids=env_ids)


def _random_quat(n: int, device) -> torch.Tensor:
  """Uniform random unit quaternions (wxyz), w >= 0."""
  q = torch.randn(n, 4, device=device)
  q = q / q.norm(dim=-1, keepdim=True)
  return q * torch.where(q[:, :1] < 0, -1.0, 1.0)


def _cone_quat(n: int, cone: float, twist: float, device) -> torch.Tensor:
  """Unit quaternions (wxyz) whose local x axis lies within ``cone`` [rad] of
  the frame's x axis (direction uniform over that cap), turned about that
  local x axis by a twist uniform in [-twist, twist]: q = swing * twist, the
  swing being the shortest rotation taking x to the drawn direction."""
  cos_a = sample_uniform(np.cos(cone), 1.0, (n,), device=device)
  sin_a = torch.sqrt((1.0 - cos_a**2).clamp_min(0.0))
  phi = sample_uniform(-np.pi, np.pi, (n,), device=device)
  # Swing x -> d = (cos a, sin a cos phi, sin a sin phi): angle a about the
  # unit axis x cross d = (0, -sin phi, cos phi).
  half = torch.atan2(sin_a, cos_a) / 2
  axis = torch.stack((torch.zeros_like(phi), -torch.sin(phi), torch.cos(phi)), -1)
  swing = torch.cat((torch.cos(half)[:, None], torch.sin(half)[:, None] * axis), -1)
  t = sample_uniform(-twist, twist, (n,), device=device) / 2
  zero = torch.zeros_like(t)
  tw = torch.stack((torch.cos(t), torch.sin(t), zero, zero), -1)
  return quat_mul(swing, tw)


class ObjectPoseGoalCommand(CommandTerm):
  """A goal pose of the object in the robot's base frame, drawn per episode:
  position uniform in a box, orientation uniform over SO(3) (``orientation =
  "random"``), a random yaw from upright (``"yaw"``), or (``"cone"``) the
  object's x axis within ``cone_deg`` of the base x axis turned by
  ``cone_yaw_deg`` about z (180: the base -x axis) and its roll about that
  axis within +-``twist_deg``. ``command`` is the
  base-frame goal [N, 7] (position, wxyz quaternion)."""

  cfg: ObjectPoseGoalCommandCfg

  def __init__(self, cfg: ObjectPoseGoalCommandCfg, env: ManagerBasedRlEnv):
    super().__init__(cfg, env)
    self.object: Entity = env.scene[cfg.object_name]
    self.goal_pos_b = torch.zeros(self.num_envs, 3, device=self.device)
    self.goal_quat_b = torch.zeros(self.num_envs, 4, device=self.device)
    self.goal_quat_b[:, 0] = 1.0
    self.metrics["pos_error"] = torch.zeros(self.num_envs, device=self.device)
    self.metrics["ori_error"] = torch.zeros(self.num_envs, device=self.device)
    self._ghost_model = None

  @property
  def command(self) -> torch.Tensor:
    return torch.cat((self.goal_pos_b, self.goal_quat_b), -1)

  def goal_pose_w(self) -> tuple[torch.Tensor, torch.Tensor]:
    base_pos, base_quat = _base_pose(self._env)
    return (
      base_pos + quat_apply(base_quat, self.goal_pos_b),
      quat_mul(base_quat, self.goal_quat_b),
    )

  def object_pose_b(self) -> tuple[torch.Tensor, torch.Tensor]:
    """The object's pose in the base frame."""
    base_pos, base_quat = _base_pose(self._env)
    pos = quat_apply_inverse(base_quat, self.object.data.root_link_pos_w - base_pos)
    return pos, quat_mul(quat_inv(base_quat), self.object.data.root_link_quat_w)

  def _update_metrics(self) -> None:
    pos, quat = self.object_pose_b()
    self.metrics["pos_error"] = (pos - self.goal_pos_b).norm(dim=-1)
    self.metrics["ori_error"] = quat_error_magnitude(quat, self.goal_quat_b)

  def _resample_command(self, env_ids: torch.Tensor) -> None:
    n, r = len(env_ids), self.cfg.goal_range
    lo = torch.tensor([r.x[0], r.y[0], r.z[0]], device=self.device)
    hi = torch.tensor([r.x[1], r.y[1], r.z[1]], device=self.device)
    self.goal_pos_b[env_ids] = sample_uniform(lo, hi, (n, 3), device=self.device)
    if self.cfg.orientation == "random":
      self.goal_quat_b[env_ids] = _random_quat(n, self.device)
    elif self.cfg.orientation == "cone":
      cone = _cone_quat(
        n, np.radians(self.cfg.cone_deg), np.radians(self.cfg.twist_deg), self.device
      )
      half = np.radians(self.cfg.cone_yaw_deg) / 2  # the cone's axis turned about z
      center = torch.tensor(
        [np.cos(half), 0.0, 0.0, np.sin(half)],
        dtype=torch.float32,
        device=self.device,
      ).expand(n, 4)
      self.goal_quat_b[env_ids] = quat_mul(center, cone)
    else:
      yaw = sample_uniform(-np.pi, np.pi, (n,), device=self.device)
      zero = torch.zeros(n, device=self.device)
      self.goal_quat_b[env_ids] = quat_from_euler_xyz(zero, zero, yaw)

  def _update_command(self, env_ids: torch.Tensor | None = None) -> None:
    del env_ids  # the goal stays put within an episode

  def _debug_vis_impl(self, visualizer: DebugVisualizer) -> None:
    # The viewer's ghost uses the scene model's qpos layout: a copy of the
    # scene model with only the object's visual geoms shown (green), the
    # object's free joint at the goal pose.
    if self._ghost_model is None:
      import copy

      self._ghost_model = copy.deepcopy(self._env.sim.mj_model)
      object_geoms = set(self.object.indexing.geom_ids.cpu().tolist())
      for g in range(self._ghost_model.ngeom):
        visual = not (
          self._ghost_model.geom_contype[g] or self._ghost_model.geom_conaffinity[g]
        )
        if g in object_geoms and visual:
          self._ghost_model.geom_rgba[g] = (0.2, 0.85, 0.3, 0.4)
        else:
          self._ghost_model.geom_rgba[g, 3] = 0.0
    free = self.object.indexing.free_joint_q_adr.cpu().numpy()
    pos_w, quat_w = self.goal_pose_w()
    pos_w, quat_w = pos_w.cpu().numpy(), quat_w.cpu().numpy()
    for i in visualizer.get_env_indices(self.num_envs):
      qpos = np.zeros(self._ghost_model.nq)
      qpos[free[0:3]], qpos[free[3:7]] = pos_w[i], quat_w[i]
      visualizer.add_ghost_mesh(qpos, self._ghost_model, alpha=0.4, label=f"goal_{i}")
      rot = np.empty(9)
      mujoco.mju_quat2Mat(rot, quat_w[i].astype(np.float64))
      visualizer.add_frame(
        pos_w[i], rot.reshape(3, 3), scale=0.08, label=f"goal_frame_{i}"
      )


@dataclass(kw_only=True)
class ObjectPoseGoalCommandCfg(CommandTermCfg):
  @dataclass
  class GoalRangeCfg:
    x: tuple[float, float] = (-0.775, -0.425)
    y: tuple[float, float] = (-0.35, 0.05)
    z: tuple[float, float] = (0.40, 0.70)

  object_name: str = "object"
  compound: str = "stapler_pd"  # the object's compound (goal ghost)
  goal_range: GoalRangeCfg = field(default_factory=GoalRangeCfg)
  orientation: str = "random"  # "random" (SO(3)) | "yaw" | "cone"
  cone_deg: float = 60.0  # "cone": the x axis within this of the base x axis
  twist_deg: float = 60.0  # "cone": the roll about that x axis within +-this
  cone_yaw_deg: float = 0.0  # "cone": the cone axis, base x turned about z

  def build(self, env: ManagerBasedRlEnv) -> ObjectPoseGoalCommand:
    return ObjectPoseGoalCommand(self, env)


def object_pose_b(
  env: ManagerBasedRlEnv, command_name: str = "object_goal"
) -> torch.Tensor:
  """[N, 7] the object's pose in the base frame (position, wxyz quaternion)."""
  pos, quat = env.command_manager.get_term(command_name).object_pose_b()
  return torch.cat((pos, quat), -1)


def object_goal_distance(
  env: ManagerBasedRlEnv, command_name: str = "object_goal", std: float = 0.1
) -> torch.Tensor:
  """exp(-|object - goal position| / std)."""
  return torch.exp(
    -env.command_manager.get_term(command_name).metrics["pos_error"] / std
  )


def object_below(
  env: ManagerBasedRlEnv, height: float, object_cfg: SceneEntityCfg = _OBJECT
) -> torch.Tensor:
  """The object's origin below ``height`` [m] in the base frame (off the table)."""
  base_pos, base_quat = _base_pose(env)
  obj: Entity = env.scene[object_cfg.name]
  pos = quat_apply_inverse(base_quat, obj.data.root_link_pos_w - base_pos)
  return pos[:, 2] < height
