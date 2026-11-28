# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Wuji Technology Co., Ltd.
"""E2E env on the UR5e: the Wuji Hand 2 on a UR5e arm over a table, an
articulated object (``stapler_pd`` or ``spray_pd``) dropped onto the table
at a random spot, roll and yaw, and a random goal pose for it in the robot's
base frame (``e2e.mdp.ObjectPoseGoalCommand``).

Ranges (base frame, metres): goals in GOAL_RANGE (x, y the middle half of the
table, z 0.40-0.70); spawns over the same x, y with the object's lowest point
at SPAWN_BOTTOM_Z (the table top is at 0.20). Actions are joint position
targets for the 6 arm and 20 hand joints around the home pose. Rewards are
staged, each gated by the one before: the wrist (palm) position, then its
orientation, towards the goal grasp's palm pose relative to the object
(GOAL_GRASPS); then the grasp (fingertips, hand shape) and the object's
base-frame goal pose; then pressing the articulation.
"""

from __future__ import annotations

import math
from pathlib import Path

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs.mdp.actions import JointPositionActionCfg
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
from wuji_mjlab.tasks.reorient.e2e import mdp as emdp
from wuji_mjlab.tasks.reorient.grasp_stage import mdp as gmdp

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
GOAL_GRASPS = {
  "stapler_pd": _OBJECTS_DIR / "stapler_pd" / "grasps" / "goal_regrasp",
  "spray_pd": _OBJECTS_DIR / "spray_pd" / "grasps" / "goal_trigger",
}
# Staged reward weights (the grasp stage's for the shared terms).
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
REWARD_WEIGHTS = {
  "wrist_position": 5.0,
  "wrist_orientation": 5.0,
  "grasp_tip": 5.0,
  "grasp_joint": 10.0,
  "object_position": 5.0,
  "object_orientation": 15.0,
  "press": 20.0,
  "arm_table": -10.0,  # once: the episode ends
  "hand_table_force": -0.05,  # per newton above the free force
}


def build_e2e_ur5e_env_cfg(
  object_name: str = "stapler_pd", num_envs: int = 4096, play: bool = False
) -> ManagerBasedRlEnvCfg:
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

  actions = {
    "joint_pos": JointPositionActionCfg(
      entity_name="robot",
      actuator_names=(".*",),
      scale=0.5,
      use_default_offset=True,
    )
  }

  commands = {
    "object_goal": emdp.E2EGoalCommandCfg(
      resampling_time_range=(1.0e9, 1.0e9),  # one goal per episode
      debug_vis=True,
      compound=object_name,
      grasp_folder=str(GOAL_GRASPS[object_name]),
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
    "reset_object": EventTermCfg(
      func=emdp.reset_object_on_table,
      mode="reset",
      params={
        "x_range": GOAL_RANGE.x,
        "y_range": GOAL_RANGE.y,
        "bottom_z_range": SPAWN_BOTTOM_Z,
        "yaw_range": (-math.pi, math.pi),
        "roll_range": (-math.pi, math.pi),  # any side down
        "corners": emdp.object_corners(object_name),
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
    "grasp_joint": RewardTermCfg(
      func=emdp.grasp_joint, weight=w["grasp_joint"], params=goal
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
    "object_off_table": TerminationTermCfg(
      func=emdp.object_below, params={"height": TABLE_TOP - 0.05}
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

  return ManagerBasedRlEnvCfg(
    scene=SceneCfg(
      terrain=TerrainEntityCfg(terrain_type="plane"),
      num_envs=num_envs,
      env_spacing=2.0,
      sensors=sensors,
      entities={
        "robot": get_ur5e_hand2_cfg(table=True),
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
      nconmax=150,
      njmax=1500,
      mujoco=MujocoCfg(
        timestep=0.005,
        iterations=10,
        ls_iterations=20,
        impratio=10,
        cone="elliptic",
      ),
    ),
    decimation=4,  # 50 Hz
    episode_length_s=10.0,
  )
