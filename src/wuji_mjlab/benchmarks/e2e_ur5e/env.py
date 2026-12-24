# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Wuji Technology Co., Ltd.
"""The benchmark env: the UR5e with the Wuji Hand 2 over a table, one
articulated object, episodes from a fixed episode set (spec.py, episodes.py).

No rewards and no auto-reset: a method brings its own reward (or none), and
the evaluator (evaluate.py) reads every episode's terminal state.

Observation groups (flat tensors, layouts in STATE_LAYOUT / HINT_LAYOUT):
``state`` the robot, the object and the goal; ``hint`` the episode's reference
goal grasp. Methods may also read the sim directly (``env.scene``), as long as
they do not write to it.
"""

from __future__ import annotations

import torch
from mjlab.entity import Entity
from mjlab.envs import ManagerBasedRlEnv, ManagerBasedRlEnvCfg
from mjlab.envs.mdp import events as mjlab_events
from mjlab.envs.mdp.actions import JointPositionActionCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.scene import SceneCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg
from mjlab.sim import MujocoCfg, SimulationCfg
from mjlab.terrains import TerrainEntityCfg
from mjlab.utils.lab_api.math import (
  quat_apply,
  quat_apply_inverse,
  quat_inv,
  quat_mul,
)
from mjlab.viewer import ViewerConfig

from wuji_mjlab.assets.objects.inhand_object.compound_objects import (
  get_compound_object_cfg,
)
from wuji_mjlab.assets.robots.ur5e.ur5e_hand2 import (
  UR5E_TABLE_POS,
  UR5E_TABLE_SIZE,
  get_ur5e_hand2_cfg,
)
from wuji_mjlab.benchmarks.e2e_ur5e import spec
from wuji_mjlab.benchmarks.e2e_ur5e.episodes import EpisodeSet

TABLE_TOP = UR5E_TABLE_POS[2] + UR5E_TABLE_SIZE[2]

STATE_LAYOUT = (
  ("robot_joint_pos", 26),  # absolute [rad], entity order (arm, then hand)
  ("robot_joint_vel", 26),
  ("object_pos", 3),  # the object's root, base frame
  ("object_quat", 4),  # wxyz
  ("object_lin_vel", 3),  # base frame
  ("object_ang_vel", 3),
  ("press_depth", 1),  # 0 at rest .. 1 pressed (mean over its joints)
  ("goal_pos", 3),  # base frame
  ("goal_quat", 4),
  ("last_action", 26),  # the joint targets sent last step
)
HINT_LAYOUT = (
  ("palm_target_pos", 3),  # the palm pose that puts the object in the
  ("palm_target_quat", 4),  # reference grasp, base frame
  ("tip_target_pos", 15),  # fingertip targets (thumb .. pinky), base frame
  ("tip_target_normal", 15),  # outward surface normals there
  ("finger_joint_goal", 20),
)


class BenchState:
  """The episode set on the device and which episode each env plays.

  ``mode`` "eval": env i plays episode ``offset + i`` (every reset replays
  it); "train": a random episode per reset."""

  def __init__(self, env: ManagerBasedRlEnv, episodes: EpisodeSet, mode: str):
    if mode not in ("eval", "train"):
      raise ValueError(f"bench: mode {mode!r} not in ('eval', 'train')")
    dev = env.device
    self.env, self.episodes, self.mode = env, episodes, mode
    self.offset = 0
    a = {k: torch.as_tensor(v, device=dev) for k, v in episodes.arrays.items()}
    f = lambda k: a[k].float()  # noqa: E731
    self.robot_q, self.object_pos_b, self.object_quat_b = (
      f("robot_q"),
      f("object_pos_b"),
      f("object_quat_b"),
    )
    self.goal_pos_all, self.goal_quat_all = f("goal_pos_b"), f("goal_quat_b")
    self.grasp_index_all = a["grasp_index"].long()
    self.g_obj_pos, self.g_obj_quat = f("grasp_object_pos"), f("grasp_object_quat")
    self.g_tip_pts, self.g_tip_nrm = f("grasp_tip_points"), f("grasp_tip_normals")
    self.g_joint_q = f("grasp_joint_q")
    meta = episodes.meta
    robot: Entity = env.scene["robot"]
    obj: Entity = env.scene["object"]
    if list(robot.joint_names) != list(meta.robot_joint_names):
      raise ValueError(
        "bench: the robot's joints differ from the episode set's "
        f"({robot.joint_names} vs {meta.robot_joint_names})"
      )
    names = list(obj.body_names)
    body_of = torch.tensor(
      [names.index(n) for n in meta.tip_body_names], dtype=torch.long, device=dev
    )
    self.g_tip_body = body_of[a["grasp_tip_body"].long()]  # [G, 5] object body ids
    self.press_joints = torch.tensor(
      [obj.find_joints(n)[0][0] for n in meta.press_joints], device=dev
    )
    self.press_rest, self.press_pressed = meta.press_rest, meta.press_pressed
    self.finger_joints = torch.tensor(
      robot.find_joints(spec.FINGER_JOINTS)[0], dtype=torch.long, device=dev
    )
    self.tip_sites = torch.tensor(
      robot.find_sites(spec.FINGERTIP_SITES)[0], dtype=torch.long, device=dev
    )
    self.episode = torch.zeros(env.num_envs, dtype=torch.long, device=dev)

  # -- per env -----------------------------------------------------------
  def assign(self, env_ids: torch.Tensor) -> None:
    n = len(self.episodes)
    if self.mode == "eval":
      self.episode[env_ids] = (self.offset + env_ids) % n
    else:
      self.episode[env_ids] = torch.randint(
        0, n, (len(env_ids),), device=self.env.device
      )

  @property
  def goal_pos_b(self) -> torch.Tensor:
    return self.goal_pos_all[self.episode]

  @property
  def goal_quat_b(self) -> torch.Tensor:
    return self.goal_quat_all[self.episode]

  @property
  def grasp_index(self) -> torch.Tensor:
    return self.grasp_index_all[self.episode]

  @property
  def start_pos_b(self) -> torch.Tensor:
    return self.object_pos_b[self.episode]

  # -- state ---------------------------------------------------------------
  def base_pose(self) -> tuple[torch.Tensor, torch.Tensor]:
    robot: Entity = self.env.scene["robot"]
    return robot.data.root_link_pos_w, robot.data.root_link_quat_w

  def to_base(self, pos_w, quat_w=None):
    bpos, bquat = self.base_pose()
    if pos_w.dim() == 3:
      bpos, bquat = bpos[:, None], bquat[:, None].expand(-1, pos_w.shape[1], -1)
    pos = quat_apply_inverse(bquat, pos_w - bpos)
    if quat_w is None:
      return pos
    return pos, quat_mul(quat_inv(bquat), quat_w)

  def object_pose_b(self) -> tuple[torch.Tensor, torch.Tensor]:
    obj: Entity = self.env.scene["object"]
    return self.to_base(obj.data.root_link_pos_w, obj.data.root_link_quat_w)

  def press_depth(self) -> torch.Tensor:
    """[N] mean over the articulation joints, 0 at rest .. 1 pressed."""
    obj: Entity = self.env.scene["object"]
    q = obj.data.joint_pos[:, self.press_joints]
    d = (q - self.press_rest) / (self.press_pressed - self.press_rest)
    return d.clamp(0.0, 1.0).mean(-1)

  def goal_errors(self) -> tuple[torch.Tensor, torch.Tensor]:
    """[N] the object's position [m] and orientation [rad] error to its goal."""
    pos, quat = self.object_pose_b()
    pos_err = (pos - self.goal_pos_b).norm(dim=-1)
    q = quat_mul(quat_inv(self.goal_quat_b), quat)
    ori_err = 2.0 * torch.atan2(q[:, 1:].norm(dim=-1), q[:, 0].abs())
    return pos_err, ori_err

  def tip_targets_w(self) -> tuple[torch.Tensor, torch.Tensor]:
    """[N, 5, 3] the reference grasp's fingertip targets and normals, world."""
    obj: Entity = self.env.scene["object"]
    i = self.grasp_index
    body = self.g_tip_body[i]
    bpos = torch.gather(obj.data.body_link_pos_w, 1, body[..., None].expand(-1, -1, 3))
    bquat = torch.gather(
      obj.data.body_link_quat_w, 1, body[..., None].expand(-1, -1, 4)
    )
    return (
      bpos + quat_apply(bquat, self.g_tip_pts[i]),
      quat_apply(bquat, self.g_tip_nrm[i]),
    )

  def fingertips_w(self) -> torch.Tensor:
    """[N, 5, 3] the fingertip sites (thumb .. pinky), world."""
    return self.env.scene["robot"].data.site_pos_w[:, self.tip_sites]


def bench_state(env: ManagerBasedRlEnv) -> BenchState:
  st = env.__dict__.get("_bench_state")
  if st is None:
    raise RuntimeError("bench: no episode set on this env (build it with make_env)")
  return st


# -- reset ---------------------------------------------------------------------
def reset_to_episode(env: ManagerBasedRlEnv, env_ids: torch.Tensor | None) -> None:
  """Each env's episode: the robot's joints and the object's pose (at rest),
  after the scene's reset to its defaults (the robot base at the env origin,
  the object's joints at rest)."""
  st = bench_state(env)
  if env_ids is None:
    env_ids = torch.arange(env.num_envs, device=env.device)
  if len(env_ids) == 0:
    return
  st.assign(env_ids)
  ep = st.episode[env_ids]
  robot: Entity = env.scene["robot"]
  obj: Entity = env.scene["object"]
  q = st.robot_q[ep]
  robot.write_joint_state_to_sim(q, torch.zeros_like(q), env_ids=env_ids)
  root = robot.data.default_root_state[env_ids]
  base_pos = root[:, :3] + env.scene.env_origins[env_ids]
  base_quat = root[:, 3:7]
  pos_w = base_pos + quat_apply(base_quat, st.object_pos_b[ep])
  quat_w = quat_mul(base_quat, st.object_quat_b[ep])
  obj.write_root_link_pose_to_sim(torch.cat((pos_w, quat_w), -1), env_ids=env_ids)
  obj.write_root_link_velocity_to_sim(
    torch.zeros(len(env_ids), 6, device=env.device), env_ids=env_ids
  )


# -- observations ---------------------------------------------------------------
def obs_state(env: ManagerBasedRlEnv) -> torch.Tensor:
  st = bench_state(env)
  robot: Entity = env.scene["robot"]
  obj: Entity = env.scene["object"]
  pos, quat = st.object_pose_b()
  _, bquat = st.base_pose()
  return torch.cat(
    (
      robot.data.joint_pos,
      robot.data.joint_vel,
      pos,
      quat,
      quat_apply_inverse(bquat, obj.data.root_link_lin_vel_w),
      quat_apply_inverse(bquat, obj.data.root_link_ang_vel_w),
      st.press_depth()[:, None],
      st.goal_pos_b,
      st.goal_quat_b,
      env.action_manager.action,
    ),
    -1,
  )


def obs_hint(env: ManagerBasedRlEnv) -> torch.Tensor:
  st = bench_state(env)
  pos, quat = st.object_pose_b()
  i = st.grasp_index
  palm_quat = quat_mul(quat, quat_inv(st.g_obj_quat[i]))
  palm_pos = pos - quat_apply(palm_quat, st.g_obj_pos[i])
  tips_w, normals_w = st.tip_targets_w()
  _, bquat = st.base_pose()
  normals = quat_apply_inverse(bquat[:, None].expand(-1, 5, -1), normals_w)
  return torch.cat(
    (
      palm_pos,
      palm_quat,
      st.to_base(tips_w).flatten(1),
      normals.flatten(1),
      st.g_joint_q[i],
    ),
    -1,
  )


# -- terminations ---------------------------------------------------------------
def object_dropped(env: ManagerBasedRlEnv) -> torch.Tensor:
  return bench_state(env).object_pose_b()[0][:, 2] < spec.DROP_HEIGHT


def object_blew_up(env: ManagerBasedRlEnv) -> torch.Tensor:
  obj: Entity = env.scene["object"]
  lin = obj.data.root_link_lin_vel_w.norm(dim=-1)
  ang = obj.data.root_link_ang_vel_w.norm(dim=-1)
  bad = ~torch.isfinite(lin + ang)
  robot: Entity = env.scene["robot"]
  bad |= ~torch.isfinite(robot.data.joint_pos).all(-1)
  return bad | (lin > spec.MAX_OBJECT_LIN_VEL) | (ang > spec.MAX_OBJECT_ANG_VEL)


def arm_on_table(env: ManagerBasedRlEnv) -> torch.Tensor:
  return (env.scene["arm_table"].data.found > 0).any(-1)


def time_out(env: ManagerBasedRlEnv) -> torch.Tensor:
  return env.episode_length_buf >= env.max_episode_length


TERMINATIONS = ("time_out", "object_dropped", "arm_on_table", "blew_up")


# -- the env ------------------------------------------------------------------
def make_env_cfg(
  object_name: str, num_envs: int, side: str = spec.DEFAULT_SIDE
) -> ManagerBasedRlEnvCfg:
  """The benchmark env cfg for ``object_name`` with the ``side`` hand
  (episodes, of the same hand, are attached by make_env). Adapters may add observation groups, commands or sensors that
  only read the state; the physics, actions, resets and terminations are the
  benchmark's."""
  if object_name not in spec.OBJECTS:
    raise ValueError(f"bench: object {object_name!r} not in {spec.OBJECTS}")
  if side not in spec.SIDES:
    raise ValueError(f"bench: side {side!r} not in {spec.SIDES}")
  robot = get_ur5e_hand2_cfg(table=True, side=side)
  robot.init_state.joint_pos = {
    k: v for k, v in robot.init_state.joint_pos.items() if "finger" not in k
  } | spec.HAND_DEFAULT

  table = ContactMatch(mode="geom", pattern="table", entity="robot")
  sensors = (
    ContactSensorCfg(
      name="arm_table",
      primary=ContactMatch(mode="body", pattern=spec.ARM_LINKS, entity="robot"),
      secondary=table,
      fields=("found",),
    ),
    ContactSensorCfg(
      name="hand_table",
      primary=ContactMatch(mode="subtree", pattern="wrist_3_link", entity="robot"),
      secondary=table,
      fields=("found", "force"),
      reduce="netforce",
    ),
    ContactSensorCfg(
      name="object_table",
      primary=ContactMatch(mode="subtree", pattern="cube", entity="object"),
      secondary=table,
      fields=("found",),
    ),
  )
  term = lambda f, **kw: TerminationTermCfg(func=f, **kw)  # noqa: E731
  return ManagerBasedRlEnvCfg(
    scene=SceneCfg(
      terrain=TerrainEntityCfg(terrain_type="plane"),
      num_envs=num_envs,
      env_spacing=2.0,
      sensors=sensors,
      entities={"robot": robot, "object": get_compound_object_cfg(object_name)},
    ),
    observations={
      "state": ObservationGroupCfg({"state": ObservationTermCfg(func=obs_state)}),
      "hint": ObservationGroupCfg({"hint": ObservationTermCfg(func=obs_hint)}),
    },
    actions={
      "arm": JointPositionActionCfg(
        entity_name="robot",
        actuator_names=spec.ARM_JOINTS,
        use_default_offset=False,
      ),
      "fingers": JointPositionActionCfg(
        entity_name="robot",
        actuator_names=(spec.FINGER_JOINTS,),
        use_default_offset=False,
      ),
    },
    events={
      "reset_scene_to_default": EventTermCfg(
        func=mjlab_events.reset_scene_to_default, mode="reset"
      ),
      "reset_to_episode": EventTermCfg(func=reset_to_episode, mode="reset"),
    },
    terminations={
      "time_out": term(time_out, time_out=True),
      "object_dropped": term(object_dropped),
      "arm_on_table": term(arm_on_table),
      "blew_up": term(object_blew_up),
    },
    viewer=ViewerConfig(
      origin_type=ViewerConfig.OriginType.ASSET_BODY,
      entity_name="robot",
      body_name="base",
      distance=1.8,
      elevation=-25.0,
      azimuth=200.0,
    ),
    sim=SimulationCfg(
      nconmax=spec.NCONMAX,
      njmax=spec.NJMAX,
      mujoco=MujocoCfg(
        timestep=spec.TIMESTEP,
        iterations=spec.SOLVER_ITERATIONS,
        ls_iterations=spec.LS_ITERATIONS,
        impratio=spec.IMPRATIO,
        cone=spec.CONE,
        disableflags=spec.DISABLEFLAGS,
      ),
    ),
    decimation=spec.DECIMATION,
    episode_length_s=spec.EPISODE_LENGTH_S,
    auto_reset=False,
  )


def make_env(
  object_name: str,
  episodes: EpisodeSet,
  num_envs: int,
  mode: str = "eval",
  device: str = "cuda:0",
  cfg: ManagerBasedRlEnvCfg | None = None,
  seed: int = 0,
) -> ManagerBasedRlEnv:
  """The benchmark env with ``episodes`` (``cfg``: make_env_cfg's, possibly
  extended by an adapter). Call ``env.reset()`` before stepping."""
  if episodes.meta.object_name != object_name:
    raise ValueError(
      f"bench: episode set for {episodes.meta.object_name}, env for {object_name}"
    )
  if episodes.meta.version != spec.VERSION:
    raise ValueError(
      f"bench: episode set version {episodes.meta.version}, bench {spec.VERSION}"
    )
  side = spec.episodes_side(episodes.meta.robot_joint_names)
  cfg = cfg or make_env_cfg(object_name, num_envs, side)
  cfg.scene.num_envs = num_envs
  cfg.seed = seed
  env = _BenchEnv(cfg, device, episodes, mode)
  return env


class _BenchEnv(ManagerBasedRlEnv):
  """The env with its BenchState attached before the managers first reset."""

  def __init__(self, cfg, device, episodes, mode):
    self._pending_bench = (episodes, mode)
    super().__init__(cfg=cfg, device=device)

  def load_managers(self) -> None:
    episodes, mode = self._pending_bench
    # The scene exists here; the managers (and their first reset) follow.
    self.__dict__["_bench_state"] = BenchState(self, episodes, mode)
    super().load_managers()

  @property
  def bench(self) -> BenchState:
    return bench_state(self)
