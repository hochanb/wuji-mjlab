# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Wuji Technology Co., Ltd.
"""E2E env on the UR5e: the Wuji Hand 2 on a UR5e arm over a table, holding
an articulated object (``stapler_pd`` or ``spray_pd``) at the arm's home pose
in a grasp drawn from INIT_GRASPS (Dexonomy sets), with a goal grasp
(GOAL_GRASPS) and a goal pose for the object in the robot's base frame
(``e2e.mdp.E2EGoalCommand``). Picking the object up off the table is left
for later (``e2e.mdp.reset_object_on_table`` keeps the table spawns).

Goal positions are in GOAL_RANGE (base frame: x, y the middle half of the
table, z 0.40-0.70; the table top is at 0.20). Actions: arm and finger joint
target deltas (a zero action holds; the reset pose held in a warmup). Rewards:
the object's base-frame goal pose; the palm towards the goal grasp's pose
relative to the object, position then orientation; fingertips and hand shape
gated by that; the press gated by all of it; table contacts charged.
"""

from __future__ import annotations

from pathlib import Path

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs.mdp.terminations import nan_detection
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.scene import SceneCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg
from mjlab.sim import MujocoCfg, SimulationCfg
from mjlab.tasks.velocity import mdp
from mjlab.terrains import TerrainEntityCfg
from mjlab.viewer import ViewerConfig

from wuji_mjlab.assets.objects.inhand_object.compound_objects import (
  ARTICULATIONS,
  get_compound_object_cfg,
)
from wuji_mjlab.assets.robots.ur5e.ur5e_hand2 import (
  UR5E_TABLE_POS,
  UR5E_TABLE_SIZE,
  get_ur5e_hand2_cfg,
)
from wuji_mjlab.tasks.reorient.config.wuji_hand2.grasp_stage import (
  _JOINT_REWARD_PARAMS,
  _WARMUP_SQUEEZE,
)
from wuji_mjlab.tasks.reorient.e2e import mdp as emdp
from wuji_mjlab.tasks.reorient.grasp_stage import mdp as gmdp
from wuji_mjlab.tasks.reorient.mdp.actions import JointPositionDeltaActionCfg

TASK = "WujiHand2_E2E_UR5e_50Hz"
EXPERIMENT_NAME = "wuji_e2e_ur5e_hand2"
OBJECTS = ("stapler_pd", "spray_pd")

TABLE_TOP = UR5E_TABLE_POS[2] + UR5E_TABLE_SIZE[2]  # 0.20 m
# The middle half of the table (each side half the table's), base frame.
_XY = tuple(
  (c - h / 2, c + h / 2)
  for c, h in zip(UR5E_TABLE_POS[:2], UR5E_TABLE_SIZE[:2], strict=True)
)
GOAL_RANGE = emdp.ObjectPoseGoalCommandCfg.GoalRangeCfg(
  x=_XY[0], y=_XY[1], z=(0.40, 0.70)
)
SPAWN_BOTTOM_Z = (0.23, 0.25)  # the object's lowest point; falls onto the table
# Goal grasp per object (grasp-stage sets: palm-frame object pose, fingertip
# targets, joint goals; the env body frame at the parts' COM).
_OBJECTS_DIR = (
  Path(__file__).resolve().parents[4] / "assets" / "grasp_stage" / "objects"
)
# Starting grasps per object (Dexonomy sets, not in git).
INIT_GRASPS = {
  "stapler_pd": _OBJECTS_DIR / "stapler" / "grasps" / "stapler_dex_3k" / "all",
  "spray_pd": _OBJECTS_DIR / "spray_pd" / "grasps" / "spray_pd_dex_3k_trig" / "all",
}
# Pre-grasp starts (start="pregrasp"): the object on the table over the goal
# range's x, y; the palm facing it within 45 deg of straight down, its grasp
# centre 12-25 cm back from a point 4 cm over the table top (IK table, solved
# once per env build).
PREGRASP = {
  "x_range": GOAL_RANGE.x,
  "y_range": GOAL_RANGE.y,
  "target_z": TABLE_TOP + 0.04,
  "distance": (0.12, 0.25),
  "cone_deg": 45.0,
  "count": 2048,
}
# The object dropped: its origin below this height (base frame) [m].
DROP_HEIGHT = 0.30
# Delta action steps at |action| = 1 [rad per 50 Hz step]: 1.5 rad/s for the
# arm's first three joints, twice that for its wrist (joints 4-6), 2.5 rad/s
# for the fingers.
ARM_DELTA = 0.03
WRIST_DELTA = 0.06
FINGER_DELTA = 0.05
# Finger joint defaults (the robot's init pose; the reset writes the grasp).
_HAND_DEFAULT = {
  r".*_finger1_joint1": 0.30,
  r".*_finger1_joint2": -0.60,
  r".*_finger1_joint3": 0.50,
  r".*_finger1_joint4": 0.40,
  r".*_finger[2-5]_joint1": 0.50,
  r".*_finger[2-5]_joint2": 0.0,
  r".*_finger[2-5]_joint3": 0.60,
  r".*_finger[2-5]_joint4": 0.30,
}
ARM_JOINTS = (
  "shoulder_pan_joint",
  "shoulder_lift_joint",
  "elbow_joint",
  "wrist_1_joint",
  "wrist_2_joint",
  "wrist_3_joint",
)
GOAL_GRASPS = {
  "stapler_pd": _OBJECTS_DIR / "stapler_pd" / "grasps" / "goal_regrasp",
  "spray_pd": _OBJECTS_DIR / "spray_pd" / "grasps" / "goal_trigger",
}
# Table contacts: the arm links may not touch it (penalty, episode ends);
# the hand may rest on it up to HAND_TABLE_FREE_FORCE, is charged per newton
# above that and ends the episode above HAND_TABLE_MAX_FORCE.
ARM_LINKS = (
  "shoulder_link",
  "upper_arm_link",
  "forearm_link",
  "wrist_1_link",
  "wrist_2_link",
)
HAND_TABLE_FREE_FORCE = 5.0  # N
HAND_TABLE_MAX_FORCE = 30.0  # N
# Staged reward weights: every positive term 10, the press 20.
REWARD_WEIGHTS = {
  "wrist_position": 10.0,
  "wrist_orientation": 10.0,
  "grasp_tip": 10.0,
  "grasp_joint": 10.0,
  "object_position": 10.0,
  "object_orientation": 10.0,
  "press": 20.0,
  "arm_table": -10.0,  # once: the episode ends
  "hand_table_force": -0.05,  # per newton above the free force
}


def build_e2e_ur5e_env_cfg(
  object_name: str = "stapler_pd",
  num_envs: int = 4096,
  play: bool = False,
  init_grasps: tuple[str, ...] | None = None,
  goal_grasp: str | None = None,
  start: str = "held",
) -> ManagerBasedRlEnvCfg:
  """The env for ``object_name``: starting grasps ``init_grasps`` (grasp
  set folders; default INIT_GRASPS) and the goal grasp set ``goal_grasp``
  (default GOAL_GRASPS). ``start``: "held" (the arm at home holding the
  object) or "pregrasp" (the object on the table, the hand placed near it by
  IK, PREGRASP)."""
  if start not in ("held", "pregrasp"):
    raise ValueError(f"e2e ur5e: start {start!r} not in ('held', 'pregrasp')")
  if object_name not in OBJECTS:
    raise ValueError(f"e2e ur5e: object {object_name!r} not in {OBJECTS}")
  joints = ARTICULATIONS[object_name]
  articulation = {
    "joint_names": "|".join(f"cube_{j.name}_joint" for j in joints),
    "rest": float(joints[0].rest),
    "pressed": float(joints[0].pressed),
  }
  goal = {"command_name": "object_goal"}

  policy = {
    "joint_pos": ObservationTermCfg(func=mdp.joint_pos_rel),
    "joint_vel": ObservationTermCfg(func=mdp.joint_vel_rel),
    "object_pose": ObservationTermCfg(func=emdp.object_pose_b, params=goal),
    "object_joint_pos": ObservationTermCfg(
      func=gmdp.articulation_joint_pos, params=articulation
    ),
    "goal_pose": ObservationTermCfg(
      func=mdp.generated_commands, params={"command_name": "object_goal"}
    ),
    "wrist_target": ObservationTermCfg(func=emdp.wrist_target, params=goal),
    "tip_error": ObservationTermCfg(func=emdp.tip_error, params=goal),
    "joint_goal": ObservationTermCfg(func=emdp.joint_goal, params=goal),
    "actions": ObservationTermCfg(func=mdp.last_action),
  }
  observations = {
    "policy": ObservationGroupCfg(dict(policy), enable_corruption=not play),
    "critic": ObservationGroupCfg(dict(policy), enable_corruption=False),
  }

  # Delta targets: each step moves the last target by action * delta_scale
  # (a zero action holds it); episodes start at the reset pose, the fingers
  # squeezed a little into the grasp, held for 0.4 s.
  actions = {
    "arm_joint_pos": JointPositionDeltaActionCfg(
      entity_name="robot",
      actuator_names=ARM_JOINTS,
      delta_scale=ARM_DELTA,
      joint_delta_scale={"wrist_[123]_joint": WRIST_DELTA},
    ),
    "finger_joint_pos": JointPositionDeltaActionCfg(
      entity_name="robot",
      actuator_names=(r".*_finger\d_joint\d",),
      delta_scale=FINGER_DELTA,
      squeeze=_WARMUP_SQUEEZE,
    ),
  }

  commands = {
    "object_goal": emdp.E2EGoalCommandCfg(
      resampling_time_range=(1.0e9, 1.0e9),  # one goal per episode
      debug_vis=True,
      compound=object_name,
      grasp_folder=str(goal_grasp or GOAL_GRASPS[object_name]),
      goal_range=GOAL_RANGE,
      orientation="cone",  # x axis within 45 deg of the base -x, roll +-60 deg
      cone_deg=45.0,
      twist_deg=60.0,
      cone_yaw_deg=180.0,
    )
  }

  events = {
    # Puts the robot (its mocap root, and the table on it) at the env origin.
    "reset_base": EventTermCfg(
      func=mdp.reset_root_state_uniform,
      mode="reset",
      params={"pose_range": {}, "velocity_range": {}},
    ),
    "reset_robot_joints": EventTermCfg(
      func=mdp.reset_joints_by_offset,
      mode="reset",
      params={
        "position_range": (0.0, 0.0),
        "velocity_range": (0.0, 0.0),
        "asset_cfg": SceneEntityCfg("robot", joint_names=(".*",)),
      },
    ),
    "reset_held": EventTermCfg(
      func=emdp.reset_held_at_home,
      mode="reset",
      params={"grasp_sets": tuple(init_grasps or (str(INIT_GRASPS[object_name]),))},
    )
    if start == "held"
    else EventTermCfg(
      func=emdp.reset_pregrasp,
      mode="reset",
      params={
        "table_params": {"arm_joints": ARM_JOINTS, **PREGRASP},
        "corners": emdp.object_corners(object_name),
        "table_top": TABLE_TOP,
      },
    ),
  }

  # Staged rewards, each gated by the previous stage: wrist position ->
  # wrist orientation -> grasp (fingertips, hand shape) and the object's
  # base-frame goal pose -> press.
  w = REWARD_WEIGHTS
  rewards = {
    "wrist_position": RewardTermCfg(
      func=emdp.wrist_position, weight=w["wrist_position"], params=goal
    ),
    "wrist_orientation": RewardTermCfg(
      func=emdp.wrist_orientation, weight=w["wrist_orientation"], params=goal
    ),
    "grasp_tip": RewardTermCfg(func=emdp.grasp_tip, weight=w["grasp_tip"], params=goal),
    # The grasp stage's hand-shape parameters (joint importance, max reduce).
    "grasp_joint": RewardTermCfg(
      func=emdp.grasp_joint,
      weight=w["grasp_joint"],
      params={**goal, **_JOINT_REWARD_PARAMS},
    ),
    "object_position": RewardTermCfg(
      func=emdp.object_goal_position, weight=w["object_position"], params=goal
    ),
    "object_orientation": RewardTermCfg(
      func=emdp.object_goal_orientation, weight=w["object_orientation"], params=goal
    ),
    "press": RewardTermCfg(
      func=emdp.press,
      weight=w["press"],
      params={**goal, **articulation, "finger": joints[0].press_finger},
    ),
    "arm_table": RewardTermCfg(
      func=emdp.table_contact,
      weight=w["arm_table"],
      params={"sensor_name": "arm_table"},
    ),
    "hand_table_force": RewardTermCfg(
      func=emdp.table_force_excess,
      weight=w["hand_table_force"],
      params={"sensor_name": "hand_table", "free_force": HAND_TABLE_FREE_FORCE},
    ),
    "action_rate_l2": RewardTermCfg(func=mdp.action_rate_l2, weight=-0.01),
  }

  table = ContactMatch(mode="geom", pattern="table", entity="robot")
  sensors = (
    ContactSensorCfg(
      name="arm_table",
      primary=ContactMatch(mode="body", pattern=ARM_LINKS, entity="robot"),
      secondary=table,
      fields=("found",),
    ),
    # The hand and the flange link it is mounted on (wrist_3's subtree).
    ContactSensorCfg(
      name="hand_table",
      primary=ContactMatch(mode="subtree", pattern="wrist_3_link", entity="robot"),
      secondary=table,
      fields=("found", "force"),
      reduce="netforce",
    ),
  )

  terminations = {
    "time_out": TerminationTermCfg(func=mdp.time_out, time_out=True),
    # Solver blow-ups: NaN / Inf in the physics state, or the object flying
    # off; the env is reset before its observations are read.
    "nan_guard": TerminationTermCfg(func=nan_detection),
    "object_too_fast": TerminationTermCfg(func=emdp.object_too_fast),
    # Held starts: the object dropped from the hand; table starts: off the
    # table.
    "object_dropped": TerminationTermCfg(
      func=emdp.object_below,
      params={"height": DROP_HEIGHT if start == "held" else TABLE_TOP - 0.05},
    ),
    "arm_table": TerminationTermCfg(
      func=emdp.table_touched,
      params={"sensor_name": "arm_table"},
    ),
    "hand_table_force": TerminationTermCfg(
      func=emdp.table_force_above,
      params={"sensor_name": "hand_table", "force": HAND_TABLE_MAX_FORCE},
    ),
  }

  robot = get_ur5e_hand2_cfg(table=True)
  robot.init_state.joint_pos = {
    k: v for k, v in robot.init_state.joint_pos.items() if "finger" not in k
  } | _HAND_DEFAULT

  return ManagerBasedRlEnvCfg(
    scene=SceneCfg(
      terrain=TerrainEntityCfg(terrain_type="plane"),
      num_envs=num_envs,
      env_spacing=2.0,
      sensors=sensors,
      entities={
        "robot": robot,
        "object": get_compound_object_cfg(object_name),
      },
    ),
    observations=observations,
    actions=actions,
    commands=commands,
    events=events,
    rewards=rewards,
    terminations=terminations,
    viewer=ViewerConfig(
      origin_type=ViewerConfig.OriginType.ASSET_BODY,
      entity_name="robot",
      body_name="base",
      distance=1.8,
      elevation=-25.0,
      azimuth=200.0,
    ),
    sim=SimulationCfg(
      # Random actions peak at ~40 contacts / ~110 constraints per world; these
      # bounds keep 16384 envs at ~28 GiB (96 / 512: ~41 GiB).
      nconmax=64,
      njmax=256,
      mujoco=MujocoCfg(
        timestep=0.01,  # the grasp stage's stepping (0.01 s x 2 per action)
        iterations=10,
        ls_iterations=20,
        impratio=10,
        cone="elliptic",
      ),
    ),
    decimation=2,  # 50 Hz
    episode_length_s=10.0,
  )


def build_e2e_ur5e_stage_env_cfg(
  training,
  stage_index: int,
  play: bool = False,
  wrist: bool = False,
  glove: bool = False,
) -> ManagerBasedRlEnvCfg:
  """The env for one stage of a grasp-stage training file (scripts/train/
  train_stages.py --task e2e_ur5e): its object (a compound in OBJECTS), its
  initial grasp sets as the starting grasps, its goal grasp set. The wrist
  and glove options of the grasp stage do not apply (the arm carries the
  bare hand)."""
  if wrist or glove:
    raise ValueError("e2e ur5e: --wrist and --glove do not apply")
  stage = training.stages[stage_index]
  (obj,) = stage.objects
  if obj.kind != "compound":
    raise NotImplementedError("e2e ur5e: mesh objects are not supported")
  goals = stage.goal_set_folders[obj.name]
  if len(goals) != 1:
    raise ValueError(f"e2e ur5e: one goal grasp set per stage, got {len(goals)}")
  return build_e2e_ur5e_env_cfg(
    obj.compound,
    play=play,
    init_grasps=tuple(str(f) for f in stage.init_set_folders[obj.name]),
    goal_grasp=str(goals[0]),
  )
