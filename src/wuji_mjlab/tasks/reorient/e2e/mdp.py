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

import math
import re
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import mujoco
import numpy as np
import torch
from mjlab.entity import Entity
from mjlab.envs.mdp.events import resolve_env_ids
from mjlab.managers.command_manager import CommandTerm, CommandTermCfg
from mjlab.managers.event_manager import RecomputeLevel, requires_model_fields
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.utils.lab_api.math import (
  axis_angle_from_quat,
  matrix_from_quat,
  quat_apply,
  quat_apply_inverse,
  quat_error_magnitude,
  quat_from_euler_xyz,
  quat_inv,
  quat_mul,
  sample_uniform,
)

from wuji_mjlab.tasks.reorient.e2e import perception as perception_model
from wuji_mjlab.tasks.reorient.mdp.rewards import tolerance, tolerance_linear

if TYPE_CHECKING:
  from mjlab.envs.manager_based_rl_env import ManagerBasedRlEnv
  from mjlab.viewer.debug_visualizer import DebugVisualizer

_ROBOT = SceneEntityCfg("robot")
# The palm body of either hand (``right_palm_link`` / ``left_palm_link``; the
# robot carries one), as an entity body regex.
PALM_BODY = r"(right|left)_palm_link"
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
    # The perception model's (e2e.perception) marks: reset envs, steps.
    self.perception_new = torch.ones(
      self.num_envs, dtype=torch.bool, device=self.device
    )
    self.perception_tick = 0

  def reset(self, env_ids: torch.Tensor | slice | None) -> dict[str, float]:
    self.perception_new[slice(None) if env_ids is None else env_ids] = True
    return super().reset(env_ids)

  @property
  def command(self) -> torch.Tensor:
    return torch.cat((self.goal_pos_b, self.goal_quat_b), -1)

  def goal_pose_w(self) -> tuple[torch.Tensor, torch.Tensor]:
    base_pos, base_quat = _base_pose(self._env)
    return (
      base_pos + quat_apply(base_quat, self.goal_pos_b),
      quat_mul(base_quat, self.goal_quat_b),
    )

  def object_root_w(self, bodies=None) -> tuple[torch.Tensor, torch.Tensor]:
    """The object's root pose, world (``bodies``: from these body poses, an
    estimate, e2e.perception)."""
    if bodies is None:
      return self.object.data.root_link_pos_w, self.object.data.root_link_quat_w
    return bodies[0][:, 0], bodies[1][:, 0]

  def object_pose_b(self, bodies=None) -> tuple[torch.Tensor, torch.Tensor]:
    """The object's pose in the base frame (``bodies``: as estimated)."""
    base_pos, base_quat = _base_pose(self._env)
    pos, quat = self.object_root_w(bodies)
    return quat_apply_inverse(base_quat, pos - base_pos), quat_mul(
      quat_inv(base_quat), quat
    )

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
    self.perception_tick += 1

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
        pos_w[i],
        rot.reshape(3, 3),
        scale=0.12,
        axis_radius=0.004,
        label=f"goal_frame_{i}",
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


def _bodies(env, command_name: str, perception: dict | None):
  """The object's body poses as the policy knows them (``perception``:
  e2e.perception.estimated_bodies' arguments), or None (the true ones)."""
  if perception is None:
    return None
  return perception_model.estimated_bodies(env, command_name, **perception)


def object_pose_b(
  env: ManagerBasedRlEnv,
  command_name: str = "object_goal",
  perception: dict | None = None,
) -> torch.Tensor:
  """[N, 7] the object's pose in the base frame (position, wxyz quaternion);
  ``perception``: as the policy knows it (e2e.perception)."""
  pos, quat = env.command_manager.get_term(command_name).object_pose_b(
    _bodies(env, command_name, perception)
  )
  return torch.cat((pos, quat), -1)


def object_goal_error(
  env: ManagerBasedRlEnv,
  command_name: str = "object_goal",
  perception: dict | None = None,
) -> torch.Tensor:
  """[N, 6] what is left to the object's goal pose, base frame: the goal
  position minus the object's, and the rotation from the object's
  orientation to the goal's as an axis-angle vector (``perception``: from
  the object as the policy knows it)."""
  cmd = env.command_manager.get_term(command_name)
  pos, quat = cmd.object_pose_b(_bodies(env, command_name, perception))
  rot = axis_angle_from_quat(quat_mul(cmd.goal_quat_b, quat_inv(quat)))
  return torch.cat((cmd.goal_pos_b - pos, rot), -1)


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


# -- staged grasp goal: wrist pose -> hand shape -> object pose -> press -------


class E2EGoalCommand(ObjectPoseGoalCommand):
  """The object goal pose plus a goal grasp from ``grasp_folder`` (a
  grasp-stage set: the object pose in the palm frame, fingertip targets in
  the object frame, finger joint goals), one row per env, drawn per episode.

  The wrist (palm) target follows the object: the palm pose that puts the
  object where the grasp has it. Fingertip targets ride on the object body
  carrying their part (an articulated lid or trigger moves them)."""

  cfg: E2EGoalCommandCfg

  def __init__(self, cfg: E2EGoalCommandCfg, env: ManagerBasedRlEnv):
    super().__init__(cfg, env)
    from wuji_mjlab.assets.objects.inhand_object.compound_objects import (
      articulated_body,
    )
    from wuji_mjlab.assets.robots.wuji_hand2.hand2_geometry import (
      HAND2_TIP_PAD_DEPTH,
      HAND2_TIP_PAD_POINTS,
    )
    from wuji_mjlab.tasks.reorient.grasp_stage.schema import (
      hand_joint_limits,
      load_grasp_set,
    )

    dev = self.device
    self.robot: Entity = env.scene[cfg.robot_name]
    g = load_grasp_set(cfg.grasp_folder, cfg.hand)
    t = lambda a: torch.as_tensor(np.asarray(a), dtype=torch.float32, device=dev)  # noqa: E731
    self._g_obj_pos, self._g_obj_quat = t(g.object_pos), t(g.object_quat)
    self._g_tip_pts, self._g_tip_nrm = t(g.tip_points), t(g.tip_normals)
    self._g_tip_w = t(g.tip_weights).clamp_min(cfg.min_tip_weight)
    self._g_joint_q = t(g.joint_q)
    self._g_joint_w = t(g.joint_weights)
    names = self.object.body_names
    self._g_tip_body = torch.tensor(
      [
        [names.index(articulated_body(cfg.compound, p)) for p in row]
        for row in g.tip_points
      ],
      dtype=torch.long,
      device=dev,
    )
    self.grasp_index = torch.zeros(self.num_envs, dtype=torch.long, device=dev)
    joints, _, _ = hand_joint_limits(cfg.hand)
    self.finger_joint_ids = torch.tensor(
      [self.robot.find_joints(n)[0][0] for n in joints], dtype=torch.long, device=dev
    )
    self.palm_body = self.robot.find_bodies(cfg.palm_body)[0][0]
    self.tip_sites = torch.tensor(
      self.robot.find_sites(cfg.tip_site_pattern)[0], dtype=torch.long, device=dev
    )
    self._pad = t(HAND2_TIP_PAD_POINTS)
    self._pad_depth = HAND2_TIP_PAD_DEPTH
    for k in ("wrist_pos_error", "wrist_ori_error", "tip_error", "joint_error"):
      self.metrics[k] = torch.zeros(self.num_envs, device=dev)
    self.metrics["grasped"] = torch.zeros(self.num_envs, device=dev)
    self.pickup = PickupState(self, cfg.start_grasped)

  def reset(self, env_ids: torch.Tensor | slice | None) -> dict[str, float]:
    extras = super().reset(env_ids)
    self.pickup.reset(env_ids)
    return extras

  def grasped_gate(self) -> torch.Tensor:
    """1 where the object is grasped (the goal-grasp / pose / press terms
    count from then on), else 0."""
    self.pickup.update()
    return self.pickup.grasped.float()

  def _resample_command(self, env_ids: torch.Tensor) -> None:
    super()._resample_command(env_ids)
    rows = self._g_obj_pos.shape[0]
    self.grasp_index[env_ids] = torch.randint(
      0, rows, (len(env_ids),), device=self.device
    )
    if self.cfg.reachable_goals is not None:
      pos, quat, grasp = self._goal_table()
      k = torch.randint(0, pos.shape[0], (len(env_ids),), device=self.device)
      self.goal_pos_b[env_ids], self.goal_quat_b[env_ids] = pos[k], quat[k]
      self.grasp_index[env_ids] = grasp[k]

  def _goal_table(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """(goal position, quaternion (base frame), goal grasp row) rows the arm
    reaches (``cfg.reachable_goals``); solved once, then cached."""
    if getattr(self, "_goal_table_cache", None) is not None:
      return self._goal_table_cache
    p = self.cfg.reachable_goals
    count, seed = int(p.get("count", 2048)), int(p.get("seed", 0))
    clearance, palm_box = float(p.get("clearance", 0.01)), p.get("palm_box")
    env, robot, obj = self._env, self.robot, self.object
    m = env.sim.mj_model
    d = mujoco.MjData(m)
    d.qpos[robot.indexing.joint_q_adr.cpu().numpy()] = (
      robot.data.default_joint_pos[0].cpu().numpy()
    )
    free = obj.indexing.free_joint_q_adr.cpu().numpy()
    d.qpos[free[:3]] = (5.0, 5.0, 5.0)  # the object out of the way
    arm = [robot.find_joints(n)[0][0] for n in p["arm_joints"]]
    qadr = robot.indexing.joint_q_adr.cpu().numpy()[arm]
    dadr = robot.indexing.joint_v_adr.cpu().numpy()[arm]
    lo = m.jnt_range[[m.dof_jntid[a] for a in dadr], 0]
    hi = m.jnt_range[[m.dof_jntid[a] for a in dadr], 1]
    palm = int(robot.indexing.body_ids[self.palm_body])
    table = m.geom("robot/table").id
    robot_geoms = _robot_collision_geoms(m, robot, table)
    q_home = d.qpos[qadr].copy()
    mujoco.mj_forward(m, d)
    base_contacts = int(d.ncon)
    # Candidates from the goal sampling (into the first envs' slots, restored).
    ids = torch.arange(min(count, self.num_envs), device=self.device)
    saved = self.goal_pos_b[ids].clone(), self.goal_quat_b[ids].clone()
    cand_p, cand_q = [], []
    for _ in range((count + len(ids) - 1) // len(ids)):
      ObjectPoseGoalCommand._resample_command(self, ids)
      cand_p.append(self.goal_pos_b[ids].clone())
      cand_q.append(self.goal_quat_b[ids].clone())
    self.goal_pos_b[ids], self.goal_quat_b[ids] = saved
    cand_p = torch.cat(cand_p)[:count].cpu().numpy().astype(np.float64)
    cand_q = torch.cat(cand_q)[:count].cpu().numpy().astype(np.float64)
    rng = np.random.default_rng(seed)
    gp = self._g_obj_pos.cpu().numpy().astype(np.float64)
    gq = self._g_obj_quat.cpu().numpy().astype(np.float64)
    keep_p, keep_q, keep_g = [], [], []
    for pos, quat in zip(cand_p, cand_q, strict=True):
      i = int(rng.integers(len(gp)))
      # palm = goal * (object in palm)^-1
      gqi = np.empty(4)
      mujoco.mju_negQuat(gqi, gq[i])
      palm_quat = np.empty(4)
      mujoco.mju_mulQuat(palm_quat, quat, gqi)
      off = np.empty(3)
      mujoco.mju_rotVecQuat(off, gp[i], palm_quat)
      d.qpos[qadr] = q_home
      err_p, err_r = _palm_ik(m, d, palm, qadr, dadr, lo, hi, pos - off, palm_quat)
      if err_p > 0.005 or err_r > 0.05:
        continue
      if not _clear_of_table(m, d, table, robot_geoms, base_contacts, clearance):
        continue
      if palm_box is not None and any(
        not a <= v <= b for v, (a, b) in zip(d.xpos[palm], palm_box, strict=True)
      ):
        continue
      keep_p.append(pos)
      keep_q.append(quat)
      keep_g.append(i)
    if not keep_p:
      raise RuntimeError("e2e: no reachable goal")
    print(f"[e2e] goal table: {len(keep_p)} of {count} goals reachable", flush=True)
    dev = self.device
    self._goal_table_cache = (
      torch.tensor(np.array(keep_p), dtype=torch.float32, device=dev),
      torch.tensor(np.array(keep_q), dtype=torch.float32, device=dev),
      torch.tensor(keep_g, dtype=torch.long, device=dev),
    )
    return self._goal_table_cache

  # -- wrist ---------------------------------------------------------------
  def palm_pose_w(self) -> tuple[torch.Tensor, torch.Tensor]:
    return (
      self.robot.data.body_link_pos_w[:, self.palm_body],
      self.robot.data.body_link_quat_w[:, self.palm_body],
    )

  def palm_target_w(self, bodies=None) -> tuple[torch.Tensor, torch.Tensor]:
    """The palm pose that puts the object at the grasp's palm-frame pose
    (``bodies``: the object as estimated)."""
    i = self.grasp_index
    obj_pos, obj_quat = self.object_root_w(bodies)
    quat = quat_mul(obj_quat, quat_inv(self._g_obj_quat[i]))
    return obj_pos - quat_apply(quat, self._g_obj_pos[i]), quat

  def wrist_errors(self) -> tuple[torch.Tensor, torch.Tensor]:
    pos, quat = self.palm_pose_w()
    tpos, tquat = self.palm_target_w()
    return (pos - tpos).norm(dim=-1), quat_error_magnitude(quat, tquat)

  def wrist_target_in_palm(self, bodies=None) -> torch.Tensor:
    """[N, 7] the palm target in the palm frame (position, wxyz)."""
    pos, quat = self.palm_pose_w()
    tpos, tquat = self.palm_target_w(bodies)
    return torch.cat(
      (quat_apply_inverse(quat, tpos - pos), quat_mul(quat_inv(quat), tquat)), -1
    )

  # -- hand ----------------------------------------------------------------
  @property
  def tip_weights(self) -> torch.Tensor:
    return self._g_tip_w[self.grasp_index]

  @property
  def joint_weights(self) -> torch.Tensor:
    return self._g_joint_w[self.grasp_index]

  @property
  def joint_goal(self) -> torch.Tensor:
    return self._g_joint_q[self.grasp_index]

  def tip_errors(self, bodies=None) -> tuple[torch.Tensor, torch.Tensor]:
    """[N, F, 3] fingertip pad point minus its touching position (target +
    pad depth along the normal), object frame; [N, F] cosine of (tip -
    target) with the normal. ``bodies``: the object's body poses as
    estimated (e2e.perception)."""
    i = self.grasp_index
    site_pos = self.robot.data.site_pos_w[:, self.tip_sites]
    site_quat = self.robot.data.site_quat_w[:, self.tip_sites]
    tip = site_pos + quat_apply(site_quat, self._pad.expand(self.num_envs, -1, -1))
    body = self._g_tip_body[i]  # [N, F]
    if bodies is None:
      bodies = (self.object.data.body_link_pos_w, self.object.data.body_link_quat_w)
    bpos = torch.gather(bodies[0], 1, body[..., None].expand(-1, -1, 3))
    bquat = torch.gather(bodies[1], 1, body[..., None].expand(-1, -1, 4))
    target = bpos + quat_apply(bquat, self._g_tip_pts[i])
    normal = quat_apply(bquat, self._g_tip_nrm[i])
    offset = tip - (target + self._pad_depth * normal)
    rel = tip - target
    cos = (rel * normal).sum(-1) / rel.norm(dim=-1).clamp_min(1e-6)
    return quat_apply_inverse(bquat, offset), cos

  def joint_errors(self) -> torch.Tensor:
    """[N, F, J] |q - q_goal| per finger joint."""
    q = self.robot.data.joint_pos[:, self.finger_joint_ids]
    return (q - self.joint_goal).abs().view(self.num_envs, 5, -1)

  def _update_metrics(self) -> None:
    super()._update_metrics()
    wp, wo = self.wrist_errors()
    self.metrics["wrist_pos_error"], self.metrics["wrist_ori_error"] = wp, wo
    d = self.tip_errors()[0].norm(dim=-1)
    self.metrics["tip_error"] = _weighted_mean(d, self.tip_weights)
    self.metrics["joint_error"] = _weighted_mean(
      self.joint_errors().amax(-1), self.joint_weights
    )
    self.metrics["grasped"] = self.pickup.grasped.float()

  def create_gui(self, name, server, get_env_idx, on_change=None, request_action=None):
    super().create_gui(name, server, get_env_idx, on_change, request_action)
    cage = self.cfg.wrist_cage
    if cage is None:
      return
    lo = np.array([c[0] for c in cage])
    hi = np.array([c[1] for c in cage])
    # Base frame = the tracked robot root, which the viewer centres on.
    box = server.scene.add_box(
      "/e2e/wrist_cage",
      color=(255, 215, 0),
      dimensions=tuple(hi - lo),
      position=tuple((hi + lo) / 2),
      opacity=0.2,
      side="double",
      cast_shadow=False,
      receive_shadow=False,
    )
    with server.gui.add_folder("Wrist cage"):
      show = server.gui.add_checkbox(
        "Show wrist cage",
        initial_value=True,
        hint="The box the palm must stay in (the episode ends outside it).",
      )

    @show.on_update
    def _(_) -> None:
      box.visible = show.value

  def palm_pos_b(self) -> torch.Tensor:
    """[N, 3] the palm position in the base frame."""
    base_pos, base_quat = _base_pose(self._env)
    pos, _ = self.palm_pose_w()
    return quat_apply_inverse(base_quat, pos - base_pos)

  def _grasp_ghost(self) -> mujoco.MjModel:
    """A copy of the scene model showing only the hand's and the object's
    visual geoms (light blue): the goal grasp relative to the wrist."""
    if getattr(self, "_grasp_ghost_model", None) is None:
      import copy

      from wuji_mjlab.assets.robots.ur5e.ur5e_hand2 import HAND_PREFIX

      m = copy.deepcopy(self._env.sim.mj_model)
      robot_geoms = set(self.robot.indexing.geom_ids.cpu().tolist())
      object_geoms = set(self.object.indexing.geom_ids.cpu().tolist())
      for g in range(m.ngeom):
        # Visual (no contacts) and drawn (not the 2.2 hand's disabled meshes).
        visual = not (m.geom_contype[g] or m.geom_conaffinity[g])
        visual = visual and m.geom_rgba[g, 3] > 0.0
        hand = g in robot_geoms and HAND_PREFIX in m.body(m.geom_bodyid[g]).name
        if visual and (hand or g in object_geoms):
          m.geom_rgba[g] = (0.55, 0.75, 1.0, 0.3)
        else:
          m.geom_rgba[g, 3] = 0.0
      self._grasp_ghost_model = m
    return self._grasp_ghost_model

  def _debug_vis_impl(self, visualizer: DebugVisualizer) -> None:
    super()._debug_vis_impl(visualizer)
    # The goal grasp on the wrist as it is now (light blue ghost): the
    # fingers in the goal grasp's joints and the object at the grasp's pose
    # in the palm frame. And the object's own frame (12 cm, thin, like the
    # goal's).
    ppos, pquat = self.palm_pose_w()
    i_g = self.grasp_index
    qpos = self._env.sim.data.qpos.clone()
    qpos[:, self.robot.indexing.joint_q_adr[self.finger_joint_ids]] = self.joint_goal
    free = self.object.indexing.free_joint_q_adr
    qpos[:, free[0:3]] = ppos + quat_apply(pquat, self._g_obj_pos[i_g])
    qpos[:, free[3:7]] = quat_mul(pquat, self._g_obj_quat[i_g])
    qpos = qpos.cpu().numpy()
    mpos = self._env.sim.data.mocap_pos.cpu().numpy()
    mquat = self._env.sim.data.mocap_quat.cpu().numpy()
    ghost = self._grasp_ghost()
    opos = self.object.data.root_link_pos_w.cpu().numpy()
    oquat = self.object.data.root_link_quat_w.cpu().numpy()
    for i in visualizer.get_env_indices(self.num_envs):
      visualizer.add_ghost_mesh(
        qpos[i],
        ghost,
        mocap_pos=mpos[i],
        mocap_quat=mquat[i],
        alpha=0.3,
        label=f"grasp_target_{i}",
      )
      rot = np.empty(9)
      mujoco.mju_quat2Mat(rot, oquat[i].astype(np.float64))
      visualizer.add_frame(
        opos[i], rot.reshape(3, 3), scale=0.12, axis_radius=0.004, label=f"object_{i}"
      )


@dataclass(kw_only=True)
class E2EGoalCommandCfg(ObjectPoseGoalCommandCfg):
  grasp_folder: str = ""
  hand: str = "wuji_hand2_left"
  robot_name: str = "robot"
  palm_body: str = PALM_BODY
  tip_site_pattern: str = ".*_finger[1-5]_tip"
  # The episode starts with the object held (the goal terms count at once)
  # or on the table (they wait for the pick-up's grasped latch).
  start_grasped: bool = True
  # The box the palm (wrist end effector) must stay in, base frame
  # ((x lo, x hi), (y lo, y hi), (z lo, z hi)) [m]; None: no cage. Leaving it
  # ends the episode (wrist_out_of_cage); the viewer draws it (yellow).
  wrist_cage: tuple[tuple[float, float], ...] | None = None
  # Fingertip target weights raised to at least this (the goal grasps weight
  # a press finger 1 and the others 0.1; 1.0: every finger counts).
  min_tip_weight: float = 0.0
  # Goals drawn only from a table of reachable ones (None: any goal of the
  # range): candidates from the goal sampling, each with a goal grasp, kept
  # where arm IK (CPU, solved once at the first resample) puts the palm at
  # the grasp's pose for that object goal within 5 mm / 0.05 rad, the robot
  # clear of the table and the palm in ``palm_box``. Keys: arm_joints,
  # count, seed, clearance, palm_box.
  reachable_goals: dict | None = None

  def build(self, env: ManagerBasedRlEnv) -> E2EGoalCommand:
    return E2EGoalCommand(self, env)


def _weighted_mean(values: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
  return (values * weights).sum(-1) / weights.sum(-1).clamp_min(1e-6)


def _cmd(env, command_name: str) -> E2EGoalCommand:
  return env.command_manager.get_term(command_name)


def _wrist_gate(cmd: E2EGoalCommand, pos_bound, pos_margin, ori_bound, ori_margin):
  wp, wo = cmd.wrist_errors()
  pos = tolerance(wp, bounds=(0.0, pos_bound), margin=pos_margin)
  ori = tolerance(wo, bounds=(0.0, ori_bound), margin=ori_margin)
  return pos, ori


# The fingertip facing term counts from FACING_NEAR[1] [m] (pad point to its
# touching point) out and fades to 1 within FACING_NEAR[0]: it tells a
# fingertip on the far side of a thin part, but near the target the few-mm
# vector's direction is noise (a pad pressed onto the surface, 2-3 mm
# sideways, scored ~0.1 at the reference grasp itself and held the min gate
# at its floor).
FACING_NEAR = (0.01, 0.02)


def _tip_scores(
  cmd: E2EGoalCommand,
  scale: float = 0.02,
  angle_power: float = 2.0,
  wide: dict | None = None,
) -> torch.Tensor:
  """Each fingertip's score [N, 5]: exp(-offset / scale) x facing^power
  (facing faded to 1 near the target: FACING_NEAR); with ``wide`` ({"sigma",
  "margin"}) the offset's linear + exp mix instead (_linear_exp), so a
  fingertip far off its target is still pulled back."""
  offset, cos = cmd.tip_errors()
  facing = (1.0 - torch.acos(cos.clamp(-1.0, 1.0)) / math.pi).pow(angle_power)
  # |tip - target| (object frame): the offset plus the pad depth on the normal.
  rel = offset + cmd._pad_depth * cmd._g_tip_nrm[cmd.grasp_index]
  near, far = FACING_NEAR
  w = ((rel.norm(dim=-1) - near) / (far - near)).clamp(0.0, 1.0)
  w = w * w * (3.0 - 2.0 * w)  # smoothstep
  facing = 1.0 - w * (1.0 - facing)
  d = offset.norm(dim=-1)
  if wide is None:
    return torch.exp(-d / scale) * facing
  return _linear_exp(d, 0.0, wide["margin"], wide["sigma"]) * facing


def _tip_score(
  cmd: E2EGoalCommand,
  scale: float = 0.02,
  angle_power: float = 2.0,
  wide: dict | None = None,
):
  return _weighted_mean(_tip_scores(cmd, scale, angle_power, wide), cmd.tip_weights)


def _tip_score_min(cmd: E2EGoalCommand, wide: dict | None = None) -> torch.Tensor:
  """The worst fingertip's score (fingers weighted > 0): lifting any one
  finger off its target costs the whole gate."""
  scores = _tip_scores(cmd, wide=wide).masked_fill(cmd.tip_weights <= 0.0, 1.0)
  return scores.amin(-1)


# Gates between the stages: (bound, margin) of the previous stage's error.
_WRIST_POS_GATE = (0.02, 0.05)  # m
_WRIST_ORI_GATE = (0.2, 0.3)  # rad


def _linear_exp(
  err: torch.Tensor,
  bound: float,
  margin: float,
  sigma: float | tuple[float, ...] | None,
) -> torch.Tensor:
  """The linear tolerance (1 within ``bound``, 0 at ``bound + margin``), or
  with ``sigma`` its mean with exp(-err / sigma): the linear part pulls from
  afar, the exponential sharpens it near the goal (both 1 at zero error).
  Several sigmas: the mean of their exponentials (a wide one pulls hard from
  further out, a narrow one sharpens the end)."""
  lin = tolerance_linear(err, bounds=(0.0, bound), margin=margin)
  if sigma is None:
    return lin
  sigmas = (sigma,) if isinstance(sigma, float | int) else tuple(sigma)
  exp = sum(torch.exp(-err / s) for s in sigmas) / len(sigmas)
  return 0.5 * lin + 0.5 * exp


def wrist_position(
  env,
  command_name: str = "object_goal",
  bound: float = 0.02,
  margin: float = 0.5,
  sigma: float | None = None,
) -> torch.Tensor:
  """Stage 1: the palm towards its grasp pose (linear tolerance, or linear +
  exp with ``sigma``)."""
  cmd = _cmd(env, command_name)
  wp, _ = cmd.wrist_errors()
  return cmd.grasped_gate() * _linear_exp(wp, bound, margin, sigma)


def wrist_orientation(
  env,
  command_name: str = "object_goal",
  bound: float = 0.2,
  margin: float = math.pi,
  sigma: float | None = None,
) -> torch.Tensor:
  """Stage 2: the palm orientation (linear, or linear + exp with ``sigma``),
  gated by the palm position."""
  cmd = _cmd(env, command_name)
  pos_gate, _ = _wrist_gate(cmd, *_WRIST_POS_GATE, *_WRIST_ORI_GATE)
  _, wo = cmd.wrist_errors()
  r = pos_gate * _linear_exp(wo, bound, margin, sigma)
  return cmd.grasped_gate() * r


def grasp_tip(
  env,
  command_name: str = "object_goal",
  gate_floor: float = 0.0,
  tip_wide: dict | None = None,
) -> torch.Tensor:
  """Stage 3a: fingertips on their targets, gated by the wrist pose
  (``gate_floor`` always paid); ``tip_wide``: see _tip_scores."""
  cmd = _cmd(env, command_name)
  pos_gate, ori_gate = _wrist_gate(cmd, *_WRIST_POS_GATE, *_WRIST_ORI_GATE)
  gate = gate_floor + (1.0 - gate_floor) * pos_gate * ori_gate
  return cmd.grasped_gate() * gate * _tip_score(cmd, wide=tip_wide)


def grasp_joint(
  env,
  command_name: str = "object_goal",
  scale: float = 0.6,
  gate_floor: float = 0.3,
  joint_importance: tuple[float, ...] = (1.0, 1.0, 0.5, 0.3),
  joint_reduce: str = "max",
  joint_wide: dict | None = None,
) -> torch.Tensor:
  """Stage 3a: the hand shape, gated by the wrist pose (``gate_floor`` always
  paid). As the grasp stage's ``grasp_joint_proximity``: joint errors scaled
  by ``joint_importance`` (base first); ``"max"``: per finger exp(-max /
  scale), w_joint-weighted mean over fingers; ``"mean"``: the
  w_joint * importance weighted mean over every joint of exp(-e / scale).
  ``joint_wide`` ({"sigma", "margin"}, "max" only): each finger's max error
  through _linear_exp instead of exp(-max / scale) (a finger far off its
  shape still pulled back)."""
  cmd = _cmd(env, command_name)
  pos_gate, ori_gate = _wrist_gate(cmd, *_WRIST_POS_GATE, *_WRIST_ORI_GATE)
  gate = gate_floor + (1.0 - gate_floor) * pos_gate * ori_gate
  err = cmd.joint_errors()  # [N, F, J]
  importance = torch.tensor(joint_importance, dtype=err.dtype, device=err.device)
  if importance.shape[0] != err.shape[-1]:
    raise ValueError(
      f"joint_importance has {importance.shape[0]} values, fingers have "
      f"{err.shape[-1]} joints"
    )
  gate = gate * cmd.grasped_gate()
  if joint_reduce == "max":
    e = (err * importance).amax(-1)
    if joint_wide is None:
      per_finger = torch.exp(-e / scale)
    else:
      per_finger = _linear_exp(e, 0.0, joint_wide["margin"], joint_wide["sigma"])
    return gate * _weighted_mean(per_finger, cmd.joint_weights)
  if joint_reduce != "mean":
    raise ValueError(f"joint_reduce must be 'max' or 'mean', got {joint_reduce!r}")
  weights = cmd.joint_weights.unsqueeze(-1) * importance
  per_joint = torch.exp(-err / scale)
  return gate * _weighted_mean(per_joint.flatten(1), weights.flatten(1))


def _wrist_gate_product(cmd: E2EGoalCommand) -> torch.Tensor:
  """How close the palm is to the goal grasp's pose relative to the object
  (position x orientation gates, _WRIST_POS_GATE / _WRIST_ORI_GATE)."""
  pos_gate, ori_gate = _wrist_gate(cmd, *_WRIST_POS_GATE, *_WRIST_ORI_GATE)
  return pos_gate * ori_gate


def _pose_gate(
  cmd: E2EGoalCommand, floor: float, tip_gated: bool, tip_wide: dict | None = None
) -> torch.Tensor:
  """The object-pose terms' gate: floor + (1 - floor) x the wrist gate (x the
  worst fingertip's score with ``tip_gated``, ``tip_wide``: see _tip_scores)."""
  gate = _wrist_gate_product(cmd)
  if tip_gated:
    gate = gate * _tip_score_min(cmd, tip_wide)
  return floor + (1.0 - floor) * gate


def _grasp_gate(cmd: E2EGoalCommand) -> torch.Tensor:
  pos_gate, ori_gate = _wrist_gate(cmd, *_WRIST_POS_GATE, *_WRIST_ORI_GATE)
  return pos_gate * ori_gate * _tip_score(cmd)


def object_goal_position(
  env,
  command_name: str = "object_goal",
  bound: float = 0.01,
  margin: float = 0.3,
  gated: bool = False,
  wrist_gated: bool = False,
  wrist_gate_floor: float = 0.0,
  sigma: float | None = None,
  tip_gated: bool = False,
  tip_wide: dict | None = None,
) -> torch.Tensor:
  """The object at its base-frame goal position; ``gated``: only as far as
  the grasp holds (wrist pose x fingertips); ``wrist_gated``: only as far as
  the palm sits at the goal grasp's pose relative to the object (and with
  ``tip_gated`` every fingertip on its target: the worst one counts), with
  ``wrist_gate_floor`` always paid."""
  cmd = _cmd(env, command_name)
  r = _linear_exp(cmd.metrics["pos_error"], bound, margin, sigma)
  r = r * cmd.grasped_gate()
  if wrist_gated:
    r = r * _pose_gate(cmd, wrist_gate_floor, tip_gated, tip_wide)
  return _grasp_gate(cmd) * r if gated else r


def object_goal_orientation(
  env,
  command_name: str = "object_goal",
  bound: float = 0.2,
  margin: float = math.pi,
  gated: bool = False,
  wrist_gated: bool = False,
  wrist_gate_floor: float = 0.0,
  sigma: float | None = None,
  tip_gated: bool = False,
  tip_wide: dict | None = None,
) -> torch.Tensor:
  """The object at its base-frame goal orientation (``gated``,
  ``wrist_gated`` as above)."""
  cmd = _cmd(env, command_name)
  r = _linear_exp(cmd.metrics["ori_error"], bound, margin, sigma)
  r = r * cmd.grasped_gate()
  if wrist_gated:
    r = r * _pose_gate(cmd, wrist_gate_floor, tip_gated, tip_wide)
  return _grasp_gate(cmd) * r if gated else r


def press(
  env,
  joint_names: str,
  rest: float,
  pressed: float,
  finger: int,
  command_name: str = "object_goal",
  pos_bound: float = 0.015,
  ori_bound: float = 0.3,
  tip_bound: float = 0.01,
  gate_floor: float = 0.0,
) -> torch.Tensor:
  """Stage 4: how far the articulation is pressed (0..1), as far as the
  object is at its base-frame goal pose (within ``pos_bound`` [m] /
  ``ori_bound`` [rad], smooth past them), the palm at the goal grasp's pose
  relative to it, the fingertips on their targets and ``finger``'s tip on its
  (moving) target (within ``tip_bound``); ``gate_floor`` always paid. No
  penalty below the gate: a signed one made the policies lift the press
  finger off rather than risk a press."""
  from wuji_mjlab.tasks.reorient.grasp_stage.mdp import _object_joints

  cmd = _cmd(env, command_name)
  q = cmd.object.data.joint_pos[:, _object_joints(env, joint_names)]
  depth = ((q - rest) / (pressed - rest)).clamp(0.0, 1.0).mean(-1)
  tip = cmd.tip_errors()[0][:, finger].norm(dim=-1)
  pose = tolerance(
    cmd.metrics["pos_error"], bounds=(0.0, pos_bound), margin=pos_bound
  ) * tolerance(cmd.metrics["ori_error"], bounds=(0.0, ori_bound), margin=ori_bound)
  finger_on = tolerance(tip, bounds=(0.0, tip_bound), margin=tip_bound)
  gate = pose * _wrist_gate_product(cmd) * _tip_score(cmd) * finger_on
  gate = gate_floor + (1.0 - gate_floor) * gate
  return gate * depth * cmd.grasped_gate()


def wrist_target(
  env, command_name: str = "object_goal", perception: dict | None = None
) -> torch.Tensor:
  """[N, 7] the palm target in the palm frame (``perception``: for the
  object as the policy knows it)."""
  return _cmd(env, command_name).wrist_target_in_palm(
    _bodies(env, command_name, perception)
  )


def tip_error(
  env, command_name: str = "object_goal", perception: dict | None = None
) -> torch.Tensor:
  """[N, 15] fingertip offsets from their touching positions, object frame
  (``perception``: on the object as the policy knows it)."""
  return (
    _cmd(env, command_name)
    .tip_errors(_bodies(env, command_name, perception))[0]
    .flatten(1)
  )


def joint_goal(env, command_name: str = "object_goal") -> torch.Tensor:
  """[N, 20] the finger joint goals."""
  return _cmd(env, command_name).joint_goal


# -- table contacts --------------------------------------------------------


def _contact_force(env, sensor_name: str) -> torch.Tensor:
  """[N] the sensor's contact force magnitude, summed over its primaries."""
  return env.scene[sensor_name].data.force.norm(dim=-1).sum(-1)


def table_contact(env, sensor_name: str) -> torch.Tensor:
  """1 where the sensor's primaries touch the table (e.g. the arm links)."""
  return (env.scene[sensor_name].data.found > 0).any(-1).float()


def table_force_excess(env, sensor_name: str, free_force: float = 5.0) -> torch.Tensor:
  """Contact force on the table above ``free_force`` [N] (the hand may rest
  on it lightly, not press into it)."""
  return (_contact_force(env, sensor_name) - free_force).clamp_min(0.0)


def table_force_above(env, sensor_name: str, force: float) -> torch.Tensor:
  """The sensor's contact force on the table above ``force`` [N]."""
  return _contact_force(env, sensor_name) > force


def table_touched(env, sensor_name: str) -> torch.Tensor:
  """The sensor's primaries touch the table (termination)."""
  return (env.scene[sensor_name].data.found > 0).any(-1)


# -- start: held at the home pose -----------------------------------------


def _palm_at_default(env, robot: Entity, palm_body: str):
  """The palm pose in the robot's root (mocap) frame with every joint at its
  default (the arm at home): the reset path's body kinematics are stale."""
  cache = env.__dict__.get("_e2e_palm_at_default")
  if cache is not None:
    return cache
  m = env.sim.mj_model
  d = mujoco.MjData(m)
  q = robot.data.default_joint_pos[0].cpu().numpy()
  d.qpos[robot.indexing.joint_q_adr.cpu().numpy()] = q
  mujoco.mj_kinematics(m, d)
  palm = int(robot.indexing.body_ids[robot.find_bodies(palm_body)[0][0]])
  root = robot.indexing.root_body_id
  rr = d.xmat[root].reshape(3, 3)
  pos = rr.T @ (d.xpos[palm] - d.xpos[root])
  quat = np.zeros(4)
  mujoco.mju_mat2Quat(quat, (rr.T @ d.xmat[palm].reshape(3, 3)).ravel())
  cache = (
    torch.tensor(pos, dtype=torch.float32, device=env.device),
    torch.tensor(quat, dtype=torch.float32, device=env.device),
  )
  env._e2e_palm_at_default = cache
  return cache


def reset_held_at_home(
  env: ManagerBasedRlEnv,
  env_ids: torch.Tensor | None,
  grasp_sets: tuple[str, ...],
  hand: str = "wuji_hand2_left",
  palm_body: str = PALM_BODY,
  robot_cfg: SceneEntityCfg = _ROBOT,
  object_cfg: SceneEntityCfg = _OBJECT,
) -> None:
  """The arm at its default (home) pose holding the object in a grasp drawn
  per env from ``grasp_sets`` (grasp-stage sets: finger joints and the
  object pose in the palm frame). Run after the robot joint reset."""
  from wuji_mjlab.tasks.reorient.grasp_stage.mdp import (
    _init_grasp_tables,
    sample_rows,
  )
  from wuji_mjlab.tasks.reorient.grasp_stage.schema import hand_joint_limits

  env_ids = resolve_env_ids(env, env_ids)
  n = len(env_ids)
  if n == 0:
    return
  dev = env.device
  robot: Entity = env.scene[robot_cfg.name]
  obj: Entity = env.scene[object_cfg.name]
  _, (gpos, gquat, q) = sample_rows(_init_grasp_tables(env, grasp_sets, hand), n, dev)
  joints = env.__dict__.get("_e2e_finger_joint_ids")
  if joints is None:
    names, _, _ = hand_joint_limits(hand)
    joints = [robot.find_joints(name)[0][0] for name in names]
    env._e2e_finger_joint_ids = joints
  robot.write_joint_state_to_sim(
    q, torch.zeros_like(q), joint_ids=joints, env_ids=env_ids
  )
  root = robot.data.default_root_state[env_ids]
  base_pos = root[:, :3] + env.scene.env_origins[env_ids]
  base_quat = root[:, 3:7]
  ppos, pquat = _palm_at_default(env, robot, palm_body)
  palm_pos = base_pos + quat_apply(base_quat, ppos.expand(n, 3))
  palm_quat = quat_mul(base_quat, pquat.expand(n, 4))
  pos = palm_pos + quat_apply(palm_quat, gpos)
  quat = quat_mul(palm_quat, gquat)
  obj.write_root_link_pose_to_sim(torch.cat((pos, quat), -1), env_ids=env_ids)
  obj.write_root_link_velocity_to_sim(torch.zeros(n, 6, device=dev), env_ids=env_ids)


def object_too_fast(
  env,
  max_lin_vel: float = 3.0,
  max_ang_vel: float = 50.0,
  object_cfg: SceneEntityCfg = _OBJECT,
) -> torch.Tensor:
  """The object moving implausibly fast [m/s, rad/s] (a solver blow-up)."""
  obj: Entity = env.scene[object_cfg.name]
  lin = obj.data.root_link_lin_vel_w.norm(dim=-1)
  ang = obj.data.root_link_ang_vel_w.norm(dim=-1)
  return (lin > max_lin_vel) | (ang > max_ang_vel) | ~torch.isfinite(lin + ang)


# -- start: the hand near the object on the table (pre-grasp) --------------

_BOX_SIGNS = np.array(np.meshgrid([-1, 1], [-1, 1], [-1, 1])).reshape(3, -1).T
# Palm frame: the palm faces +y, the fingers point along -z (the Dexonomy
# grasps put the object at (0.01, 0.075, -0.074) on average: 7.5 cm in front
# of the palm, 7.4 cm along the fingers). The grasp centre on the palm:
PALM_GRASP_POINT = (0.0, 0.0, -0.074)


def _frame_from_facing(facing: np.ndarray, yaw: float) -> np.ndarray:
  """A palm rotation whose +y axis (the palm normal) is ``facing`` (unit),
  turned by ``yaw`` about it."""
  y = facing / np.linalg.norm(facing)
  ref = np.array([1.0, 0.0, 0.0]) if abs(y[0]) < 0.9 else np.array([0.0, 0.0, 1.0])
  z = np.cross(ref, y)
  z /= np.linalg.norm(z)
  x = np.cross(y, z)
  c, s = np.cos(yaw), np.sin(yaw)
  return np.column_stack((c * x + s * z, y, -s * x + c * z))


def _robot_collision_geoms(m: mujoco.MjModel, robot: Entity, table: int) -> np.ndarray:
  """The robot's collision geoms (for the table clearance)."""
  bodies = set(robot.indexing.body_ids.cpu().tolist())
  return np.array(
    [
      g
      for g in range(m.ngeom)
      if g != table
      and m.geom_bodyid[g] in bodies
      and (m.geom_contype[g] or m.geom_conaffinity[g])
    ]
  )


def _palm_ik(m, d, palm, qadr, dadr, lo, hi, palm_pos, palm_quat, iters: int = 150):
  """Damped least squares on the arm joints (from ``d.qpos``) towards the
  palm pose; returns the remaining position [m] and orientation [rad] error."""
  jacp, jacr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
  err_p = err_r = np.inf
  for _ in range(iters):
    mujoco.mj_kinematics(m, d)
    mujoco.mj_comPos(m, d)
    e_pos = palm_pos - d.xpos[palm]
    e_loc = np.empty(3)
    mujoco.mju_subQuat(e_loc, palm_quat, d.xquat[palm])
    e_rot = d.xmat[palm].reshape(3, 3) @ e_loc
    err_p, err_r = np.linalg.norm(e_pos), np.linalg.norm(e_rot)
    if err_p < 1e-3 and err_r < 1e-2:
      break
    mujoco.mj_jacBody(m, d, jacp, jacr, palm)
    jac = np.vstack((jacp, jacr))[:, dadr]
    e = np.concatenate((e_pos, e_rot))
    dq = jac.T @ np.linalg.solve(jac @ jac.T + 0.05**2 * np.eye(6), e)
    d.qpos[qadr] = np.clip(d.qpos[qadr] + np.clip(dq, -0.2, 0.2), lo, hi)
  return err_p, err_r


def _clear_of_table(m, d, table, robot_geoms, base_contacts, clearance) -> bool:
  """At ``d.qpos``: the robot off the table, no contacts beyond
  ``base_contacts``, and every robot collision geom over the table clear of
  its top by ``clearance`` [m] (the arm's base stands beside it, on the
  floor)."""
  mujoco.mj_forward(m, d)
  if any(table in (d.contact[i].geom1, d.contact[i].geom2) for i in range(d.ncon)):
    return False
  if d.ncon > base_contacts:
    return False
  table_top = float(m.geom_pos[table][2] + m.geom_size[table][2])
  table_xy, table_half = m.geom_pos[table][:2], m.geom_size[table][:2]
  rot = d.geom_xmat[robot_geoms].reshape(-1, 3, 3)
  aabb = m.geom_aabb[robot_geoms]  # (centre, half extents), geom frame
  corners = d.geom_xpos[robot_geoms, None] + np.einsum(
    "gij,gkj->gki", rot, aabb[:, None, :3] + _BOX_SIGNS * aabb[:, None, 3:]
  )
  over = np.all(
    (corners[..., :2].max(1) > table_xy - table_half)
    & (corners[..., :2].min(1) < table_xy + table_half),
    axis=1,
  )
  low = corners[over, :, 2].min() if over.any() else np.inf
  return low >= table_top + clearance


def pregrasp_table(
  env,
  arm_joints: tuple[str, ...],
  x_range: tuple[float, float],
  y_range: tuple[float, float],
  target_z: float,
  distance: tuple[float, float],
  cone_deg: float,
  count: int = 2048,
  seed: int = 0,
  clearance: float = 0.01,
  palm_box: tuple[tuple[float, float], ...] | None = None,
  palm_body: str = PALM_BODY,
  robot_cfg: SceneEntityCfg = _ROBOT,
  object_cfg: SceneEntityCfg = _OBJECT,
  palm_normal: float = 1.0,
) -> dict[str, torch.Tensor]:
  """Arm configurations putting the hand in a pre-grasp over the table,
  solved once (CPU, damped least squares from the default pose) and cached:
  a target point drawn over the table (x, y in the ranges, ``target_z``), the
  palm (its normal, +y) facing it within ``cone_deg`` of straight down, any
  turn about that direction, ``distance`` [m] between the target and the
  palm's grasp centre (PALM_GRASP_POINT) along the normal. Rows that miss the pose (>5 mm, >0.05 rad), touch the table, add
  contacts, bring a robot collision geom over the table (its bounding box)
  within ``clearance`` [m] of its top, or put the palm outside ``palm_box``
  (base frame) are dropped. ``palm_normal``: the palm faces +y (1) or -y
  (-1) of the palm frame. Returns ``arm_q`` [K, 6] and ``target`` [K, 3]
  (base frame)."""
  key = (
    "e2e_pregrasp",
    arm_joints,
    x_range,
    y_range,
    target_z,
    distance,
    cone_deg,
    count,
    seed,
    clearance,
    palm_box,
    palm_normal,
  )
  cache = env.__dict__.setdefault("_e2e_cache", {})
  if key in cache:
    return cache[key]
  m = env.sim.mj_model
  robot: Entity = env.scene[robot_cfg.name]
  obj: Entity = env.scene[object_cfg.name]
  d = mujoco.MjData(m)
  d.qpos[robot.indexing.joint_q_adr.cpu().numpy()] = (
    robot.data.default_joint_pos[0].cpu().numpy()
  )
  free = obj.indexing.free_joint_q_adr.cpu().numpy()
  d.qpos[free[:3]] = (5.0, 5.0, 5.0)  # the object out of the way
  arm = [robot.find_joints(n)[0][0] for n in arm_joints]
  qadr = robot.indexing.joint_q_adr.cpu().numpy()[arm]
  dadr = robot.indexing.joint_v_adr.cpu().numpy()[arm]
  lo = m.jnt_range[[m.dof_jntid[a] for a in dadr], 0]
  hi = m.jnt_range[[m.dof_jntid[a] for a in dadr], 1]
  palm = int(robot.indexing.body_ids[robot.find_bodies(palm_body)[0][0]])
  table = m.geom("robot/table").id
  robot_geoms = _robot_collision_geoms(m, robot, table)
  q_home = d.qpos[qadr].copy()
  mujoco.mj_forward(m, d)
  base_contacts = int(d.ncon)
  rng = np.random.default_rng(seed)
  grasp_pt = np.asarray(PALM_GRASP_POINT)
  rows_q, rows_t = [], []
  for _ in range(count):
    target = np.array([rng.uniform(*x_range), rng.uniform(*y_range), target_z])
    # The facing direction: within the cone around straight down.
    cos_a = rng.uniform(np.cos(np.radians(cone_deg)), 1.0)
    phi = rng.uniform(-np.pi, np.pi)
    sin_a = np.sqrt(1.0 - cos_a**2)
    facing = np.array([sin_a * np.cos(phi), sin_a * np.sin(phi), -cos_a])
    rot = _frame_from_facing(palm_normal * facing, rng.uniform(-np.pi, np.pi))
    dist = rng.uniform(*distance)
    # target = palm + R (grasp_pt + (0, +-dist, 0)): dist in front of the palm.
    palm_pos = target - rot @ (grasp_pt + np.array([0.0, palm_normal * dist, 0.0]))
    palm_quat = np.empty(4)
    mujoco.mju_mat2Quat(palm_quat, rot.ravel())
    d.qpos[qadr] = q_home
    err_p, err_r = _palm_ik(m, d, palm, qadr, dadr, lo, hi, palm_pos, palm_quat)
    if err_p > 0.005 or err_r > 0.05:
      continue
    if not _clear_of_table(m, d, table, robot_geoms, base_contacts, clearance):
      continue
    if palm_box is not None and any(
      not lo_ <= v <= hi_ for v, (lo_, hi_) in zip(d.xpos[palm], palm_box, strict=True)
    ):
      continue
    rows_q.append(d.qpos[qadr].copy())
    rows_t.append(target)
  if not rows_q:
    raise RuntimeError("e2e pre-grasp: no reachable pre-grasp pose")
  out = {
    "arm_q": torch.tensor(np.array(rows_q), dtype=torch.float32, device=env.device),
    "target": torch.tensor(np.array(rows_t), dtype=torch.float32, device=env.device),
    "arm_ids": arm,
  }
  print(f"[e2e] pre-grasp table: {len(rows_q)} of {count} poses reachable", flush=True)
  cache[key] = out
  return out


def reset_pregrasp(
  env: ManagerBasedRlEnv,
  env_ids: torch.Tensor | None,
  table_params: dict,
  corners: list[list[float]],
  table_top: float,
  roll_range: tuple[float, float] = (-math.pi, math.pi),
  yaw_range: tuple[float, float] = (-math.pi, math.pi),
  drop_height: float = 0.005,
  robot_cfg: SceneEntityCfg = _ROBOT,
  object_cfg: SceneEntityCfg = _OBJECT,
  command_name: str = "object_goal",
) -> None:
  """The object resting on the table at a pre-grasp table row's target
  (x, y; random roll and yaw, its lowest point ``drop_height`` above the
  top) and the arm in that row's pre-grasp; the fingers stay at the robot's
  default (run after the robot joint reset). The palm faces the side of the
  palm frame (+-y) the goal grasps hold the object on."""
  env_ids = resolve_env_ids(env, env_ids)
  n = len(env_ids)
  if n == 0:
    return
  dev = env.device
  robot: Entity = env.scene[robot_cfg.name]
  obj: Entity = env.scene[object_cfg.name]
  side = _cmd(env, command_name)._g_obj_pos[:, 1].mean()
  tab = pregrasp_table(
    env, **{"palm_normal": 1.0 if side >= 0 else -1.0, **table_params}
  )
  rows = torch.randint(0, tab["arm_q"].shape[0], (n,), device=dev)
  q = tab["arm_q"][rows]
  robot.write_joint_state_to_sim(
    q, torch.zeros_like(q), joint_ids=tab["arm_ids"], env_ids=env_ids
  )
  roll = sample_uniform(roll_range[0], roll_range[1], (n,), device=dev)
  yaw = sample_uniform(yaw_range[0], yaw_range[1], (n,), device=dev)
  quat_b = quat_from_euler_xyz(roll, torch.zeros_like(roll), yaw)
  pts = torch.tensor(corners, device=dev)
  turned = quat_apply(
    quat_b[:, None].expand(n, pts.shape[0], 4).reshape(-1, 4), pts.repeat(n, 1)
  ).reshape(n, -1, 3)
  pos_b = tab["target"][rows].clone()
  pos_b[:, 2] = table_top + drop_height - turned[..., 2].min(dim=1).values
  root = robot.data.default_root_state[env_ids]
  base_pos = root[:, :3] + env.scene.env_origins[env_ids]
  base_quat = root[:, 3:7]
  pos_w = base_pos + quat_apply(base_quat, pos_b)
  quat_w = quat_mul(base_quat, quat_b)
  obj.write_root_link_pose_to_sim(torch.cat((pos_w, quat_w), -1), env_ids=env_ids)
  obj.write_root_link_velocity_to_sim(torch.zeros(n, 6, device=dev), env_ids=env_ids)
  # Where it starts (the pick-up's push penalty and lift).
  spawn = env.__dict__.setdefault(
    "_e2e_spawn_pos", torch.zeros(env.num_envs, 3, device=dev)
  )
  spawn[env_ids] = pos_w


# -- pick-up phase (RobustDexGrasp-style rewards) --------------------------
#
# From a pre-grasp start the episode first has to pick the object up:
# shape-aware distances from hand keypoints to the object surface, finger
# contacts, a table-height penalty, a push penalty and a lift term. The
# object counts as grasped once it is off the table (no object-table
# contact) held by the thumb and another finger for GRASP_HOLD_STEPS; from
# then on the goal-grasp / goal-pose / press rewards take over (gated by
# ``grasped``) and the distance terms freeze at their last value.

# Hand keypoints: (body, offset in the body frame, weight); fingertips (pad
# points on the tip sites) weigh 2.0 as in RobustDexGrasp, the rest 0.5.
HAND_KEYPOINT_BODIES = (
  (PALM_BODY, (0.0, 0.0, -0.04), 0.5),
  (PALM_BODY, (0.0, 0.0, -0.08), 0.5),
  *(
    (f".*_finger{f}_link{k}", (0.0, 0.0, 0.0), 0.5)
    for f in range(1, 6)
    for k in (2, 3, 4)
  ),
)
TIP_KEYPOINT_WEIGHT = 2.0
GRASP_HOLD_STEPS = 10  # 0.2 s at 50 Hz
# Desired-contact weights per hand body (RobustDexGrasp: fingertip 6.0,
# other links 1.5).
TIP_LINK_CONTACT_WEIGHT = 6.0
LINK_CONTACT_WEIGHT = 1.5


def _sdf_box(p: torch.Tensor, half: torch.Tensor) -> torch.Tensor:
  q = p.abs() - half
  return q.clamp_min(0.0).norm(dim=-1) + q.amax(-1).clamp_max(0.0)


def _sdf_cylinder(p: torch.Tensor, size: torch.Tensor) -> torch.Tensor:
  d = torch.stack(
    (p[..., :2].norm(dim=-1) - size[..., 0], p[..., 2].abs() - size[..., 1]), -1
  )
  return d.clamp_min(0.0).norm(dim=-1) + d.amax(-1).clamp_max(0.0)


class PickupState:
  """Per-env pick-up bookkeeping for an E2EGoalCommand: hand keypoints, the
  object's part SDF, the grasped latch, the spawn position, frozen
  distances."""

  def __init__(self, cmd: "E2EGoalCommand", start_grasped: bool):
    from wuji_mjlab.assets.objects.inhand_object.compound_objects import (
      ARTICULATIONS,
      COMPOUND_OBJECTS,
      _parts_com,
    )
    from wuji_mjlab.assets.robots.wuji_hand2.hand2_geometry import (
      HAND2_TIP_PAD_POINTS,
    )

    self.cmd, dev = cmd, cmd.device
    self.start_grasped = start_grasped
    robot, obj = cmd.robot, cmd.object
    t = lambda a: torch.as_tensor(np.asarray(a, dtype=np.float32), device=dev)  # noqa: E731
    self.kp_body = torch.tensor(
      [robot.find_bodies(b)[0][0] for b, _, _ in HAND_KEYPOINT_BODIES], device=dev
    )
    self.kp_offset = t([o for _, o, _ in HAND_KEYPOINT_BODIES])
    self.tip_pad = t(HAND2_TIP_PAD_POINTS)
    self.kp_weight = t(
      [w for _, _, w in HAND_KEYPOINT_BODIES] + [TIP_KEYPOINT_WEIGHT] * 5
    )
    # Object parts in their body's frame (the env bodies sit at the parts' COM;
    # moving parts on child bodies at the same rest frame).
    parts = COMPOUND_OBJECTS[cmd.cfg.compound]()
    com = _parts_com(parts)
    owner = {}
    for joint in ARTICULATIONS.get(cmd.cfg.compound, ()):
      for k in joint.parts:
        owner[k] = f"cube_{joint.name}"
    names = obj.body_names
    self.part_body = torch.tensor(
      [names.index(owner.get(i, "cube")) for i in range(len(parts))], device=dev
    )
    self.part_pos = t([np.asarray(p.pos) - com for p in parts])
    self.part_rot_t = matrix_from_quat(t([p.quat for p in parts])).transpose(-1, -2)
    self.part_box = torch.tensor([p.kind == "box" for p in parts], device=dev)
    self.part_size = t([(list(p.size) + [0.0, 0.0, 0.0])[:3] for p in parts])
    n = cmd.num_envs
    self.grasped = torch.full((n,), start_grasped, dtype=torch.bool, device=dev)
    self.grasped_now = torch.zeros(n, dtype=torch.bool, device=dev)
    self.hold = torch.zeros(n, dtype=torch.long, device=dev)
    self.since_grasp = torch.zeros(n, dtype=torch.long, device=dev)
    self.spawn_pos = torch.zeros(n, 3, device=dev)
    self.sdf = torch.zeros(n, self.kp_weight.shape[0], device=dev)
    self._step = -1

  def reset(self, env_ids: torch.Tensor) -> None:
    self.grasped[env_ids] = self.start_grasped
    self.grasped_now[env_ids] = False
    self.hold[env_ids] = 0
    self.since_grasp[env_ids] = 0
    spawn = self.cmd._env.__dict__.get("_e2e_spawn_pos")
    self.spawn_pos[env_ids] = (
      spawn[env_ids]
      if spawn is not None
      else self.cmd.object.data.root_link_pos_w[env_ids]
    )
    self.sdf[env_ids] = 0.0

  # -- geometry ------------------------------------------------------------
  def keypoints_w(self) -> torch.Tensor:
    """[N, K, 3] hand keypoints (palm and finger links, then fingertips)."""
    robot = self.cmd.robot
    bpos = robot.data.body_link_pos_w[:, self.kp_body]
    bquat = robot.data.body_link_quat_w[:, self.kp_body]
    links = bpos + quat_apply(bquat, self.kp_offset.expand(bpos.shape[0], -1, -1))
    spos = robot.data.site_pos_w[:, self.cmd.tip_sites]
    squat = robot.data.site_quat_w[:, self.cmd.tip_sites]
    tips = spos + quat_apply(squat, self.tip_pad.expand(spos.shape[0], -1, -1))
    return torch.cat((links, tips), 1)

  def _sdf(self, ids: torch.Tensor) -> torch.Tensor:
    """[n, K] signed distance of each keypoint to the object surface."""
    kp = self.keypoints_w()[ids]  # [n, K, 3]
    obj = self.cmd.object
    bpos = obj.data.body_link_pos_w[ids][:, self.part_body]  # [n, P, 3]
    brot = matrix_from_quat(obj.data.body_link_quat_w[ids][:, self.part_body])
    rel = kp[:, :, None] - bpos[:, None]  # [n, K, P, 3]
    p_body = torch.einsum("npji,nkpj->nkpi", brot, rel)
    p = torch.einsum("pij,nkpj->nkpi", self.part_rot_t, p_body - self.part_pos)
    d = torch.where(
      self.part_box, _sdf_box(p, self.part_size), _sdf_cylinder(p, self.part_size)
    )
    return d.amin(-1)

  # -- per step ------------------------------------------------------------
  def update(self) -> None:
    """Once per step: the grasp latch and the keypoint distances (only for
    envs not yet grasped; the others keep their last values)."""
    env = self.cmd._env
    step = int(env.common_step_counter)
    if step == self._step:
      return
    self._step = step
    touching_table = (env.scene["object_table"].data.found > 0).any(-1)
    held = self.thumb_and_finger()
    self.hold = torch.where(~touching_table & held, self.hold + 1, 0)
    newly = ~self.grasped & (self.hold >= GRASP_HOLD_STEPS)
    self.grasped_now = newly
    self.since_grasp = torch.where(self.grasped, self.since_grasp + 1, 0)
    self.grasped |= newly
    ids = (~self.grasped).nonzero().squeeze(-1)
    if ids.numel():
      self.sdf[ids] = self._sdf(ids)

  def finger_contacts(self) -> torch.Tensor:
    """[N, B] hand bodies (finger_object sensor order) touching the object."""
    return env_sensor_found(self.cmd._env, "finger_object") > 0

  def thumb_and_finger(self) -> torch.Tensor:
    found = self.finger_contacts()
    names = self.cmd._env.scene["finger_object"].primary_names
    thumb = torch.tensor(["finger1" in n for n in names], device=found.device)
    other = torch.tensor(
      ["finger" in n and "finger1" not in n for n in names], device=found.device
    )
    return (found & thumb).any(-1) & (found & other).any(-1)


def env_sensor_found(env, name: str) -> torch.Tensor:
  return env.scene[name].data.found


def _pickup(env, command_name: str) -> PickupState:
  cmd = _cmd(env, command_name)
  cmd.pickup.update()
  return cmd.pickup


def reach_distance(env, command_name: str = "object_goal") -> torch.Tensor:
  """Weighted mean over hand keypoints of (distance to the object surface)^2
  [m^2] (a penalty; frozen once grasped)."""
  pu = _pickup(env, command_name)
  d2 = pu.sdf.clamp_min(0.0).square()
  return (d2 * pu.kp_weight).sum(-1) / pu.kp_weight.sum()


def desired_contact(env, command_name: str = "object_goal") -> torch.Tensor:
  """Weighted share of hand bodies touching the object (the fingertip links
  and pads 6.0, other links and the palm 1.5); 1 once grasped."""
  pu = _pickup(env, command_name)
  found = pu.finger_contacts().float()
  names = env.scene["finger_object"].primary_names
  w = torch.tensor(
    [
      TIP_LINK_CONTACT_WEIGHT
      if n.endswith(("link4", "tip_sensor"))
      else LINK_CONTACT_WEIGHT
      for n in names
    ],
    device=found.device,
  )
  r = (found * w).sum(-1) / w.sum()
  return torch.where(pu.grasped, torch.ones_like(r), r)


def lift(env, command_name: str = "object_goal", height: float = 0.1) -> torch.Tensor:
  """Object height above its spawn / ``height`` (0..1) while the thumb and
  another finger hold it; 1 once grasped."""
  pu = _pickup(env, command_name)
  z = pu.cmd.object.data.root_link_pos_w[:, 2] - pu.spawn_pos[:, 2]
  r = (z / height).clamp(0.0, 1.0) * pu.thumb_and_finger().float()
  return torch.where(pu.grasped, torch.ones_like(r), r)


def grasp_bonus(env, command_name: str = "object_goal") -> torch.Tensor:
  """1 on the step the object becomes grasped."""
  return _pickup(env, command_name).grasped_now.float()


def table_height(
  env, command_name: str = "object_goal", table_top: float = 0.2, margin: float = 0.02
) -> torch.Tensor:
  """-log(lowest hand keypoint height over the table / margin), 0 above
  ``margin`` (a penalty, log(20) at 1 mm)."""
  pu = _pickup(env, command_name)
  base_pos, base_quat = _base_pose(env)
  kp = pu.keypoints_w()
  h = quat_apply_inverse(
    base_quat[:, None].expand(-1, kp.shape[1], -1), kp - base_pos[:, None]
  )[..., 2]
  low = (h.amin(-1) - table_top).clamp(1e-3, margin)
  return -torch.log(low / margin)


def object_push(
  env, command_name: str = "object_goal", dead_band: float = 0.03
) -> torch.Tensor:
  """Horizontal distance [m] the object moved from its spawn beyond
  ``dead_band`` (it settles a little on its own) before it is grasped (a
  penalty)."""
  pu = _pickup(env, command_name)
  moved = (pu.cmd.object.data.root_link_pos_w[:, :2] - pu.spawn_pos[:, :2]).norm(dim=-1)
  moved = (moved - dead_band).clamp_min(0.0)
  return torch.where(pu.grasped, torch.zeros_like(moved), moved)


PART_BOX_SLOTS = 4  # box slots in the observation (compound_objects.PART_BOXES)
PART_BOX_DIM = 13  # per slot: centre (3), the three half-axis vectors (9), present


def object_part_boxes(
  env: ManagerBasedRlEnv,
  compound: str,
  num_slots: int = PART_BOX_SLOTS,
  perception: dict | None = None,
  command_name: str = "object_goal",
) -> torch.Tensor:
  """[N, num_slots * 13] the object's part boxes (compound_objects.PART_BOXES)
  in the base frame, slot by slot: the centre, the box's three axes scaled by
  its half extents (x, y, z of the box), and 1; slots the object has no box
  for are all zeros. ``perception``: the object as the policy knows it
  (e2e.perception)."""
  from wuji_mjlab.assets.objects.inhand_object.compound_objects import part_boxes

  obj: Entity = env.scene[_OBJECT.name]
  cache = env.__dict__.setdefault("_wuji_part_boxes", {})
  if compound not in cache:
    boxes = part_boxes(compound)
    if len(boxes) > num_slots:
      raise ValueError(f"{compound}: {len(boxes)} part boxes, {num_slots} slots")
    bodies = [obj.find_bodies(b.body, preserve_order=True)[0][0] for b in boxes]
    dev = env.device
    cache[compound] = (
      torch.tensor(bodies, device=dev, dtype=torch.long),
      torch.tensor([b.center for b in boxes], device=dev, dtype=torch.float32),
      # [S, 3, 3]: columns the box axes times the half extents (body frame).
      torch.tensor(
        [np.asarray(b.axes) * np.asarray(b.half) for b in boxes],
        device=dev,
        dtype=torch.float32,
      ),
    )
  bodies, center, axes = cache[compound]
  n, s = env.num_envs, len(bodies)
  base_pos, base_quat = _base_pose(env)
  known = _bodies(env, command_name, perception)
  if known is None:
    known = (obj.data.body_link_pos_w, obj.data.body_link_quat_w)
  pos = known[0][:, bodies]  # [N, S, 3]
  quat = known[1][:, bodies]  # [N, S, 4]
  bq = base_quat[:, None].expand(n, s, 4)
  q_b = quat_mul(quat_inv(bq), quat)  # body orientations, base frame
  p_b = quat_apply_inverse(bq, pos - base_pos[:, None])
  r = matrix_from_quat(q_b)  # [N, S, 3, 3]
  c = p_b + (r @ center[None, :, :, None]).squeeze(-1)
  ax = (r @ axes[None]).transpose(-1, -2)  # [N, S, 3 axes, 3]
  out = torch.zeros(n, num_slots, PART_BOX_DIM, device=env.device)
  out[:, :s, :3] = c
  out[:, :s, 3:12] = ax.reshape(n, s, 9)
  out[:, :s, 12] = 1.0
  return out.reshape(n, -1)


def grasped_flag(env, command_name: str = "object_goal") -> torch.Tensor:
  """[N, 1] the grasped latch (observation)."""
  return _pickup(env, command_name).grasped.float()[:, None]


def keypoint_distance(env, command_name: str = "object_goal") -> torch.Tensor:
  """[N, K] hand keypoint distances to the object surface (observation;
  frozen once grasped)."""
  return _pickup(env, command_name).sdf


def dropped_after_grasp(env, command_name: str = "object_goal") -> torch.Tensor:
  """Grasped, then back on the table."""
  pu = _pickup(env, command_name)
  return pu.grasped & (env.scene["object_table"].data.found > 0).any(-1)


def hand_far(
  env, command_name: str = "object_goal", max_distance: float = 0.4
) -> torch.Tensor:
  """Not grasped and the nearest hand keypoint more than ``max_distance``
  [m] from the object."""
  pu = _pickup(env, command_name)
  return ~pu.grasped & (pu.sdf.amin(-1) > max_distance)


def pickup_success(
  env, command_name: str = "object_goal", hold_steps: int = 50
) -> torch.Tensor:
  """Grasped and still held (not back on the table: that ends the episode as
  dropped_after_grasp) for ``hold_steps`` more steps (pick-up-only task)."""
  pu = _pickup(env, command_name)
  return pu.grasped & (pu.since_grasp >= hold_steps)


def wrist_out_of_cage(env, command_name: str = "object_goal") -> torch.Tensor:
  """The palm left the command's wrist cage (base frame box)."""
  cmd = _cmd(env, command_name)
  cage = torch.tensor(cmd.cfg.wrist_cage, device=env.device)  # [3, 2]
  p = cmd.palm_pos_b()
  return ((p < cage[:, 0]) | (p > cage[:, 1])).any(-1)


def joint_below(
  env, joint_names: str, limit: float, robot_cfg: SceneEntityCfg = _ROBOT
) -> torch.Tensor:
  """Summed amount [rad] the joints matching ``joint_names`` sit below
  ``limit`` (a penalty, e.g. on finger hyperextension)."""
  robot: Entity = env.scene[robot_cfg.name]
  ids = env.__dict__.setdefault("_e2e_joint_ids", {})
  if joint_names not in ids:
    ids[joint_names] = robot.find_joints(joint_names)[0]
  q = robot.data.joint_pos[:, ids[joint_names]]
  return (limit - q).clamp_min(0.0).sum(-1)


# -- physics randomization (teacher's privileged parameters) ----------------

# One draw per env and parameter (startup); the privileged observation
# reports them as below (0 at the nominal model).
PHYSICS_PARAMS = (
  "object_mass",  # scale - 1, every object body (inertia scaled alike)
  "object_com_x",  # root body COM offset [cm]
  "object_com_y",
  "object_com_z",
  "object_friction",  # scale - 1, every object collision geom
  "hand_friction",  # scale - 1, the hand's collision geoms
  "joint_stiffness",  # scale - 1, the articulation's spring
  "joint_damping",  # scale - 1
  "joint_frictionloss",  # scale - 1
  "arm_kp",  # scale - 1, the arm's position actuators
  "arm_kd",
  "hand_kp",  # scale - 1, the hand's position actuators
  "hand_kd",
)
_PHYS = {name: i for i, name in enumerate(PHYSICS_PARAMS)}
PHYSICS_RANGES = {
  "object_mass": (0.5, 1.5),
  "object_com": (-0.005, 0.005),  # [m] per axis
  "object_friction": (0.6, 1.4),
  "hand_friction": (0.7, 1.3),
  "joint_stiffness": (0.7, 1.3),
  "joint_damping": (0.7, 1.3),
  "joint_frictionloss": (0.7, 1.3),
  "arm_kp": (0.8, 1.25),
  "arm_kd": (0.7, 1.4),
  "hand_kp": (0.8, 1.25),
  "hand_kd": (0.7, 1.4),
}


def _physics_buffer(env) -> torch.Tensor:
  buf = env.__dict__.get("_wuji_physics")
  if buf is None:
    buf = torch.zeros(env.num_envs, len(PHYSICS_PARAMS), device=env.device)
    env.__dict__["_wuji_physics"] = buf
  return buf


@requires_model_fields(
  "body_mass",
  "body_inertia",
  "body_ipos",
  "geom_friction",
  "jnt_stiffness",
  "dof_damping",
  "dof_frictionloss",
  "actuator_gainprm",
  "actuator_biasprm",
  recompute=RecomputeLevel.set_const,
)
def randomize_physics(
  env: ManagerBasedRlEnv,
  env_ids: torch.Tensor | None,
  arm_actuators: tuple[str, ...],
  hand_actuators: tuple[str, ...],
  hand_geoms: str = r".*_col(lision)?$",
  ranges: dict[str, tuple[float, float]] | None = None,
  log_uniform: tuple[str, ...] = (),
) -> None:
  """Draw the PHYSICS_PARAMS per env (uniform in ``ranges``, default
  PHYSICS_RANGES, or log-uniform for the ``log_uniform`` ones; a parameter
  whose range is (1, 1) or (0, 0) stays nominal) and write them into the
  model; the draws are kept for physics_params."""
  env_ids = resolve_env_ids(env, env_ids).long()
  if env_ids.numel() == 0:
    return
  r = {**PHYSICS_RANGES, **(ranges or {})}
  n, dev = env_ids.numel(), env.device
  m, default = env.sim.model, env.sim.get_default_field
  obj: Entity = env.scene[_OBJECT.name]
  robot: Entity = env.scene[_ROBOT.name]
  buf = _physics_buffer(env)

  def draw(key: str, shape=(1,)) -> torch.Tensor:
    lo, hi = r[key]
    if key in log_uniform:
      u = torch.empty(n, *shape, device=dev).uniform_(math.log(lo), math.log(hi))
      return u.exp()
    return torch.empty(n, *shape, device=dev).uniform_(float(lo), float(hi))

  def grid(ids: torch.Tensor):
    return torch.meshgrid(env_ids, ids.long(), indexing="ij")

  # Object mass and inertia, its root's COM.
  bodies = obj.indexing.body_ids.long()
  s = draw("object_mass")
  e, b = grid(bodies)
  m.body_mass[e, b] = default("body_mass")[bodies] * s
  m.body_inertia[e, b] = default("body_inertia")[bodies] * s[..., None]
  buf[env_ids, _PHYS["object_mass"]] = s[:, 0] - 1.0
  com = draw("object_com", (3,))
  root = bodies[:1]
  m.body_ipos[env_ids, root[0]] = default("body_ipos")[root[0]] + com
  buf[env_ids, _PHYS["object_com_x"] : _PHYS["object_com_z"] + 1] = com * 100.0

  # Friction: the object's and the hand's collision geoms.
  model = env.sim.mj_model
  obj_geoms = torch.tensor(
    [
      g
      for g in obj.indexing.geom_ids.tolist()
      if model.geom_contype[g] or model.geom_conaffinity[g]
    ],
    device=dev,
  )
  hand = [
    g
    for g, name in zip(robot.indexing.geom_ids.tolist(), robot.geom_names, strict=True)
    if (model.geom_contype[g] or model.geom_conaffinity[g])
    and "hand" in model.geom(g).name
    and re.fullmatch(hand_geoms, name)
  ]
  hand_geom_ids = torch.tensor(hand, device=dev)
  for key, ids in (("object_friction", obj_geoms), ("hand_friction", hand_geom_ids)):
    s = draw(key)
    e, g = grid(ids)
    m.geom_friction[e, g, 0] = default("geom_friction")[ids, 0] * s
    buf[env_ids, _PHYS[key]] = s[:, 0] - 1.0

  # The articulation's spring, damper and dry friction.
  joints = obj.indexing.joint_ids.long()
  hinge = torch.tensor(
    [j for j in joints.tolist() if model.jnt_type[j] != mujoco.mjtJoint.mjJNT_FREE],
    device=dev,
  )
  dofs = torch.tensor([int(model.jnt_dofadr[j]) for j in hinge.tolist()], device=dev)
  for key, fld, ids in (
    ("joint_stiffness", "jnt_stiffness", hinge),
    ("joint_damping", "dof_damping", dofs),
    ("joint_frictionloss", "dof_frictionloss", dofs),
  ):
    s = draw(key)
    e, j = grid(ids)
    getattr(m, fld)[e, j] = default(fld)[ids] * s
    buf[env_ids, _PHYS[key]] = s[:, 0] - 1.0

  # Position actuators: kp (gain, bias 1) and kd (bias 2).
  for part, names in (("arm", arm_actuators), ("hand", hand_actuators)):
    idx, _ = robot.find_actuators(names, preserve_order=True)
    ctrl = robot.indexing.ctrl_ids[torch.tensor(idx, device=dev)].long()
    kp, kd = draw(f"{part}_kp"), draw(f"{part}_kd")
    e, c = grid(ctrl)
    m.actuator_gainprm[e, c, 0] = default("actuator_gainprm")[ctrl, 0] * kp
    m.actuator_biasprm[e, c, 1] = default("actuator_biasprm")[ctrl, 1] * kp
    m.actuator_biasprm[e, c, 2] = default("actuator_biasprm")[ctrl, 2] * kd
    buf[env_ids, _PHYS[f"{part}_kp"]] = kp[:, 0] - 1.0
    buf[env_ids, _PHYS[f"{part}_kd"]] = kd[:, 0] - 1.0


def physics_params(env: ManagerBasedRlEnv) -> torch.Tensor:
  """[N, 13] this env's randomized physics (PHYSICS_PARAMS; zeros where
  nothing was randomized)."""
  return _physics_buffer(env)


def object_velocity_b(env: ManagerBasedRlEnv) -> torch.Tensor:
  """[N, 6] the object's linear and angular velocity, base frame."""
  obj: Entity = env.scene[_OBJECT.name]
  _, base_quat = _base_pose(env)
  return torch.cat(
    (
      quat_apply_inverse(base_quat, obj.data.root_link_lin_vel_w),
      quat_apply_inverse(base_quat, obj.data.root_link_ang_vel_w),
    ),
    -1,
  )


def contact_found(env: ManagerBasedRlEnv, sensor_name: str) -> torch.Tensor:
  """[N, P] 1 where each of the sensor's primaries is in contact."""
  return (env.scene[sensor_name].data.found > 0).float().reshape(env.num_envs, -1)


def training_progress(
  env, env_ids, warmup_frac: float = 0.05, rampup_frac: float = 0.25
) -> float:
  """0 until ``warmup_frac`` of the training's steps, rising linearly to 1 at
  ``rampup_frac`` (upstream wuji-mjlab's ``linear_progress_curriculum``); 1
  outside training (no ``max_common_steps``: viewers, evaluation)."""
  del env_ids
  total = getattr(env, "max_common_steps", None)
  if total is None:
    return 1.0
  step = float(getattr(env, "common_step_counter", 0))
  warmup, rampup = (
    warmup_frac * max(float(total), 1.0),
    rampup_frac * max(float(total), 1.0),
  )
  return float(min(max((step - warmup) / max(rampup - warmup, 1.0), 0.0), 1.0))
