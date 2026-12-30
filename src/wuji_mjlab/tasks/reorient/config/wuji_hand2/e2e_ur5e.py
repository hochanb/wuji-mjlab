# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Wuji Technology Co., Ltd.
"""E2E env on the UR5e: the Wuji Hand 2 on a UR5e arm over a table, holding
an articulated object (``stapler_pd``, ``spray_pd``, ``cutter_pd``,
``tong_pd`` or ``syringe_pd``) at the arm's home pose in a grasp drawn from INIT_GRASPS
(Dexonomy sets), with a goal grasp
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

from dataclasses import replace
from pathlib import Path

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs.mdp.terminations import nan_detection
from mjlab.managers.curriculum_manager import CurriculumTermCfg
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
from mjlab.utils.noise import UniformNoiseCfg as Unoise
from mjlab.viewer import ViewerConfig

from wuji_mjlab.assets.objects.inhand_object.compound_objects import (
  ARTICULATIONS,
  VARIANT_RANGES,
  get_compound_object_cfg,
)
from wuji_mjlab.assets.robots.ur5e.ur5e_hand2 import (
  HAND_PREFIX,
  UR5E_TABLE_POS,
  UR5E_TABLE_SIZE,
  get_ur5e_hand2_cfg,
)
from wuji_mjlab.assets.robots.wuji_hand2_2.hand2_2_model import (
  hand2_2_finger_cover_bodies,
)
from wuji_mjlab.tasks.reorient import mdp as rmdp
from wuji_mjlab.tasks.reorient.config.wuji_hand2.grasp_stage import (
  _JOINT_REWARD_PARAMS,
  _WARMUP_SQUEEZE,
)
from wuji_mjlab.tasks.reorient.e2e import goal_sequence as gseq
from wuji_mjlab.tasks.reorient.e2e import mdp as emdp
from wuji_mjlab.tasks.reorient.e2e import simtoolreal_rewards as strr
from wuji_mjlab.tasks.reorient.e2e import upstream_dr as updr
from wuji_mjlab.tasks.reorient.grasp_stage import mdp as gmdp
from wuji_mjlab.tasks.reorient.mdp.actions import JointPositionDeltaActionCfg

TASK = "WujiHand2_E2E_UR5e_50Hz"
EXPERIMENT_NAME = "wuji_e2e_ur5e_hand2"
OBJECTS = ("stapler_pd", "spray_pd", "cutter_pd", "tong_pd", "syringe_pd")
# The hand (a training file's ``hand``) -> its side on the arm; the left by
# default. Grasp sets are per hand (GOAL_GRASPS, INIT_GRASPS).
HAND_SIDES = {"wuji_hand2_left": "left", "wuji_hand2_right": "right"}
DEFAULT_HAND = "wuji_hand2_left"
# The hand on the arm: the WUJI Hand 2.2 with its glove (upstream
# wuji-mjlab's model); False: the older Hand 2.
DEFAULT_GLOVE = True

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
# The palm's box (base frame): the table's footprint 10 cm in from each edge,
# 0.25-0.75 m high. Leaving it ends the episode.
WRIST_CAGE = (
  *(
    (c - h + 0.10, c + h - 0.10)
    for c, h in zip(UR5E_TABLE_POS[:2], UR5E_TABLE_SIZE[:2], strict=True)
  ),
  (0.25, 0.75),
)
# Goal grasp per object (grasp-stage sets: palm-frame object pose, fingertip
# targets, joint goals; the env body frame at the parts' COM).
_OBJECTS_DIR = (
  Path(__file__).resolve().parents[4] / "assets" / "grasp_stage" / "objects"
)
# Starting grasps per hand and object (start="held"; Dexonomy sets, not in
# git; none yet for the left hand's stapler, spray and cutter).
INIT_GRASPS = {
  "wuji_hand2_right": {
    "stapler_pd": _OBJECTS_DIR / "stapler" / "grasps" / "stapler_dex_3k" / "all",
    "spray_pd": _OBJECTS_DIR / "spray_pd" / "grasps" / "spray_pd_dex_3k_trig" / "all",
    "cutter_pd": _OBJECTS_DIR / "cutter_pd" / "grasps" / "cutter_pd_dex_3k" / "all",
    # No Dexonomy sets yet: their goal grasps.
    "tong_pd": _OBJECTS_DIR / "tong_pd" / "grasps" / "goal_squeeze",
    "syringe_pd": _OBJECTS_DIR / "syringe_pd" / "grasps" / "goal_press",
  },
  "wuji_hand2_left": {
    "tong_pd": _OBJECTS_DIR / "tong_pd" / "grasps" / "goal_squeeze_left",
    "syringe_pd": _OBJECTS_DIR / "syringe_pd" / "grasps" / "goal_press_left",
  },
  "wuji_hand2_left_glove": {
    "tong_pd": _OBJECTS_DIR / "tong_pd" / "grasps" / "goal_squeeze_left_glove",
    "syringe_pd": _OBJECTS_DIR / "syringe_pd" / "grasps" / "goal_press_left_glove",
  },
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
# arm's first three joints, twice that for its wrist (joints 4-6), 5 rad/s
# for the fingers (which follow 0.35-0.5 rad in a step).
ARM_DELTA = 0.03
WRIST_DELTA = 0.06
FINGER_DELTA = 0.1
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
_GOAL_SETS = {
  "stapler_pd": "goal_regrasp",
  "spray_pd": "goal_trigger",
  "cutter_pd": "goal_slider",
  "tong_pd": "goal_squeeze",
  "syringe_pd": "goal_press",
}
# Goal grasps per hand and object (the left's: grasps/<set>_left; the left
# WUJI Hand 2.2's, its palm frame turned half a turn about z from the older
# hand's: grasps/<set>_left_glove).
GOAL_GRASPS = {
  "wuji_hand2_right": {
    o: _OBJECTS_DIR / o / "grasps" / s for o, s in _GOAL_SETS.items()
  },
  "wuji_hand2_left": {
    o: _OBJECTS_DIR / o / "grasps" / f"{s}_left" for o, s in _GOAL_SETS.items()
  },
  "wuji_hand2_left_glove": {
    o: _OBJECTS_DIR / o / "grasps" / f"{s}_left_glove" for o, s in _GOAL_SETS.items()
  },
}


def _grasp_key(hand: str, glove: bool) -> str:
  """GOAL_GRASPS / INIT_GRASPS key: the left glove hand has its own sets."""
  return f"{hand}_glove" if glove and HAND_SIDES[hand] == "left" else hand


def _check_grasp_frame(folders, hand: str, glove: bool) -> None:
  """The left hands' grasp sets are in their palm frames, which differ (the
  2.2's turned half a turn about z): the glove's sets are *_glove folders."""
  if HAND_SIDES[hand] != "left":
    return
  for f in folders:
    if not f:
      continue
    name = Path(str(f)).name if Path(str(f)).name != "all" else Path(str(f)).parent.name
    if name.endswith("_glove") != glove:
      which = "the WUJI Hand 2.2 (glove)" if glove else "the older hand"
      raise ValueError(
        f"e2e ur5e: grasp set {f} is not in {which}'s left palm frame "
        f"(*_glove sets are the 2.2's); use its training file / sets"
      )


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


def finger_links(side: str, glove: bool = False) -> tuple[str, ...]:
  """The finger links of the ``side`` hand (``glove``: and the glove's
  finger covers, bodies of their own)."""
  links = tuple(f"{side}_finger{f}_link{k}" for f in range(1, 6) for k in range(1, 5))
  return (*links, *hand2_2_finger_cover_bodies(side)) if glove else links


def hand_bodies(side: str, glove: bool = False) -> tuple[str, ...]:
  """The palm, finger links (and covers) and fingertip pads (which collide on
  their own bodies, ``*_tip_sensor``) of the ``side`` hand; the glove's palm
  covers collide as one hull on the palm."""
  tips = tuple(f"{side}_finger{f}_tip_sensor" for f in range(1, 6))
  return (f"{side}_palm_link", *finger_links(side, glove), *tips)


def _full(bodies: tuple[str, ...]) -> tuple[str, ...]:
  """Hand body names as compiled (the entity's name lookup drops the hand's
  attachment prefix, sensors need the full names)."""
  return tuple(f"robot/{HAND_PREFIX}{b}" for b in bodies)


HAND_TABLE_FREE_FORCE = 5.0  # N
HAND_TABLE_MAX_FORCE = 30.0  # N
# The floor of the gates on the object pose and finger terms: paid even
# before the palm is in place.
GATE_FLOOR = 0.2
# The press gate (pose, wrist, tips, press finger) without a floor: pressing
# pays only as far as the gate is open, and costs nothing otherwise (a signed
# gate made the policies lift the press finger off rather than risk a press).
PRESS_GATE_FLOOR = 0.0
# The hand-shape reward for the e2e: every joint counts (the grasp stage's
# importance 0.5 / 0.3 on the two distal joints let one finger fold away at
# ~40 % of the reward); each finger's max joint error linear (0 at 2 rad) +
# exp 0.3 / 0.9 rad, so a finger far off its shape is still pulled back
# (exp(-1.6 rad / 0.3) ~ 0 left a thumb there).
E2E_JOINT_REWARD_PARAMS = {
  **_JOINT_REWARD_PARAMS,
  "joint_importance": (1.0, 1.0, 1.0, 0.7),
  "joint_wide": {"sigma": (0.3, 0.9), "margin": 2.0},
}
# Fingertip scores (grasp_tip, the object-pose gate): linear (0 at 30 cm) +
# exp 2 / 6 cm, so a fingertip far off its target is still pulled back (a
# thumb 17 cm off scored exp(-8.7) ~ 0 under exp(-d / 2 cm), and the min gate
# below then stuck at its floor). The press gate keeps the narrow exp.
TIP_WIDE = {"sigma": (0.02, 0.06), "margin": 0.3}
# Pose rewards (palm relative to the object, the object's goal pose): the
# mean of the linear tolerance and exp(-error / sigma).
POS_SIGMA = 0.02  # m
ORI_SIGMA = 0.2  # rad
# The object's base-frame goal pose: two exponentials, the narrow one above
# and one 3x wider, so the pull is strong from further out (the palm-relative
# pose is already tight; the object's world pose stalled at ~0.7 rad, where
# exp(-err / 0.2) is ~0).
OBJECT_POS_SIGMA = (POS_SIGMA, 3 * POS_SIGMA, 0.15)
# Its linear part: 0 at 1 + 20 cm (with 30 cm the object position stalled at
# 4-5 cm, the spray's at 23 cm, where the pull was ~1.8 per metre).
OBJECT_POS_MARGIN = 0.2
# The press gate's pose and press-finger bounds, at the precision the
# policies reach: with 1.5 cm / 1 cm the gate was ~0 everywhere.
PRESS_POS_BOUND = 0.03
PRESS_TIP_BOUND = 0.015
OBJECT_ORI_SIGMA = (ORI_SIGMA, 3 * ORI_SIGMA)
# Staged reward weights: the positive terms 10, the fingers (tip positions,
# hand shape) and the object's goal pose 20, the press 40.
REWARD_WEIGHTS = {
  "wrist_position": 10.0,
  "wrist_orientation": 10.0,
  "grasp_tip": 20.0,
  "grasp_joint": 20.0,
  "object_position": 20.0,
  "object_orientation": 20.0,
  "press": 40.0,
  "arm_table": -10.0,  # once: the episode ends
  "hand_table_force": -0.05,  # per newton above the free force
  # Pick-up (before the grasp; RobustDexGrasp-style).
  "reach_distance": -50.0,  # weighted mean keypoint distance^2 [m^2]
  "desired_contact": 10.0,
  "lift": 10.0,
  "grasp_bonus": 50.0,  # once, on the grasp
  "table_height": -1.0,  # -log(lowest keypoint height / 2 cm)
  "object_push": -10.0,  # per metre pushed before the grasp
  "arm_object": -1.0,
  "hand_self": -0.5,
  "pickup_success": 50.0,  # task="pickup": once, on success
  "finger_hyperextension": -5.0,  # per rad below FINGER_FLEX_MIN, summed
}
# Reward groups for the multi-critic (train_stages.py --value-groups; rl/sapg.py):
# {preset: {group: term regex}}, a term in the first group it matches. "e2e":
# the stages of the e2e reward (pick-up, goal grasp, object pose, press) and
# the rest (penalties), so the press and the object pose are not drowned by
# the large, early-earned wrist and finger terms.
VALUE_GROUPS = {
  "e2e": {
    "pickup": r"reach_distance|desired_contact|lift|grasp_bonus|table_height"
    r"|object_push|pickup_success",
    "grasp": r"wrist_position|wrist_orientation|grasp_tip|grasp_joint",
    "pose": r"object_position|object_orientation|goal_bonus",
    "press": r"press",
    "other": r".*",
  },
}
# The multi-critic preset per task by default (train_stages.py
# --value-groups; the gated rewards' groups, not SimToolReal's).
DEFAULT_VALUE_GROUPS = {
  "table_to_align": "e2e",
  "grasp_to_actuate": "e2e",
  "table_to_actuate": "e2e",
}
# Finger hyperextension: the flexion joints (fingers 2-5: MCP, PIP, DIP;
# the thumb's joints 3-4) may bend back to -1.05 rad in the model; their
# targets stop at FINGER_FLEX_MIN and angles past it are charged. The goal
# grasps bend back at most -0.36 rad (the spray's thumb joint 3).
FINGER_FLEX_JOINTS = r".*_finger[2-5]_joint[134]|.*_finger1_joint[34]"
FINGER_FLEX_MIN = -0.4
# task="pickup": success once grasped and held this many more steps (1 s);
# the goal terms and observations it leaves out.
PICKUP_HOLD_STEPS = 50
GOAL_REWARDS = (
  "wrist_position",
  "wrist_orientation",
  "grasp_tip",
  "grasp_joint",
  "object_position",
  "object_orientation",
  "press",
)
GOAL_OBSERVATIONS = (
  "goal_pose",
  "goal_error",
  "wrist_target",
  "tip_error",
  "joint_goal",
)
# task="align": the goal grasp and press terms and the goal grasp's
# observations it leaves out (the object's goal pose stays). Its checkpoints
# load into the other tasks by observation term name (rl/obs_remap.py).
GRASP_REWARDS = (
  "wrist_position",
  "wrist_orientation",
  "grasp_tip",
  "grasp_joint",
  "press",
)
GRASP_OBSERVATIONS = ("wrist_target", "tip_error", "joint_goal")


# The policy's estimate of the object's pose: off by up to 5 mm per axis and
# 0.01 rad about each axis, one error a step for everything it reads of the
# object (its pose and part boxes, the goal error, the wrist target, the
# fingertip errors).
OBJECT_POS_NOISE = 0.005
OBJECT_ROT_NOISE = 0.01
# What the policy knows of the object (``perception``; e2e.perception):
# "full" tracked every step; "tracked" a pose tracker with lapses (a delay
# of up to 3 steps, 60 ms, per episode; each step missed with a chance drawn
# per episode up to 30 %, the last estimate kept); "initial" seen once at the
# episode's start. Short of "full", the true values of the object's
# observations go to the privileged group (true_*).
PERCEPTION = {
  "full": {"mode": "full"},
  "tracked": {"mode": "tracked", "max_delay": 3, "dropout": (0.0, 0.3)},
  "initial": {"mode": "initial"},
}
DEFAULT_PERCEPTION = "tracked"
OBJECT_OBSERVATIONS = ("object_pose", "goal_error", "wrist_target", "tip_error")
# The student's history (``student_history`` steps, the "student" group, for
# its latent encoder): what changes from step to step of the policy's
# observations.
STUDENT_TERMS = (
  "joint_pos",
  "joint_vel",
  "object_pose",
  "object_part_boxes",
  "actions",
)
# Upstream wuji-mjlab (v2026.12.25) settings for the WUJI Hand 2 (its
# reorient task): 200 Hz physics under the 50 Hz control with its solver
# iterations and impratio; the finger targets smoothed (EMA) and a stronger
# action-rate penalty; its hand randomization: friction, actuator gains
# (log-uniform), armature, encoder bias, contact softness of the glove covers
# and the fingertip pads, capsule sizes, contact-surface jitter.
SIM_TIMESTEP = 0.005
SIM_DECIMATION = 4
SOLVER_ITERATIONS = 24
SOLVER_LS_ITERATIONS = 36
SOLVER_IMPRATIO = 8.0
FINGER_EMA_ALPHA = 0.3
ACTION_RATE_WEIGHT = -0.05
# Upstream's smoothness penalties on the finger targets (the EMA output, rad):
# their second (jerk) and first differences, ramped in from 20 % between 5 %
# and 25 % of the training; and the raw finger actions past 0.9 (off the
# clamp).
FINGER_JERK_WEIGHT = -30.0
FINGER_TARGET_RATE_WEIGHT = -25.0
FINGER_SAT_HINGE_WEIGHT = -6.0
SMOOTHNESS_RAMP = {"warmup_frac": 0.05, "rampup_frac": 0.25}
SMOOTHNESS_RAMP_MIN = 0.2
HAND_PHYSICS_RANGES = {
  "hand_friction": (0.55, 1.45),
  "hand_kp": (0.75, 1.5),
  "hand_kd": (0.5, 2.0),
}
HAND_LOG_UNIFORM = ("hand_kp", "hand_kd")
HAND_ARMATURE_RANGE = (0.75, 1.3)
HAND_ENCODER_BIAS = (-0.01, 0.01)  # rad
HAND_CAPSULE_SIZE_RANGE = (0.97, 1.03)
HAND_SURFACE_JITTER = 0.0005  # m
# Geoms (entity names): the glove's soft covers (finger links 1-3, the palm
# hull), the fingertip pads, the link capsules.
GLOVE_COVER_GEOMS = (r".*_finger[1-5]_link[1-3]_cover_col", r".*_palm_cover_hull_col")
FINGER_PAD_GEOMS = (r".*_finger[1-5]_tip_sensor_col",)
HAND_CAPSULE_GEOMS = (r".*_finger[1-5]_link[1-3]_col",)


def _hand_randomization(glove: bool) -> dict[str, EventTermCfg]:
  """Upstream's hand randomization beyond the ``physics`` event (which draws
  the friction and the gains, HAND_PHYSICS_RANGES): at startup, but the
  surface jitter also at every reset."""
  fingers = (r".*_finger\d_joint\d",)
  soft = {
    "solref_timeconst_range": (1.0, 2.0),
    "solref_dampratio_range": (0.8, 1.2),
    "solimp_dmin_range": (0.5, 1.0),
  }
  jitter = (*GLOVE_COVER_GEOMS, *FINGER_PAD_GEOMS) if glove else FINGER_PAD_GEOMS
  events = {
    "hand_armature": EventTermCfg(
      func=mdp.dr.dof_armature,
      mode="startup",
      params={
        "asset_cfg": SceneEntityCfg("robot", joint_names=fingers),
        "operation": "scale",
        "ranges": HAND_ARMATURE_RANGE,
      },
    ),
    "hand_encoder_bias": EventTermCfg(
      func=mdp.dr.encoder_bias,
      mode="startup",
      params={
        "asset_cfg": SceneEntityCfg("robot", joint_names=fingers),
        "bias_range": HAND_ENCODER_BIAS,
      },
    ),
    "hand_capsule_size": EventTermCfg(
      func=updr.randomize_geom_size_uniform,
      mode="startup",
      params={
        "asset_cfg": SceneEntityCfg("robot", geom_names=HAND_CAPSULE_GEOMS),
        "scale_range": HAND_CAPSULE_SIZE_RANGE,
      },
    ),
    "contact_params_finger_pad": EventTermCfg(
      func=updr.randomize_contact_params,
      mode="startup",
      params={
        "robot_cfg": SceneEntityCfg("robot", geom_names=FINGER_PAD_GEOMS),
        "solimp_width_range": (1.0, 2.0),
        **soft,
      },
    ),
    "contact_surface_jitter_startup": EventTermCfg(
      func=updr.randomize_geom_pos_uniform,
      mode="startup",
      params={
        "asset_cfg": SceneEntityCfg("robot", geom_names=jitter),
        "max_offset": HAND_SURFACE_JITTER,
      },
    ),
    "contact_surface_jitter_reset": EventTermCfg(
      func=updr.randomize_geom_pos_uniform,
      mode="reset",
      params={
        "asset_cfg": SceneEntityCfg("robot", geom_names=jitter),
        "max_offset": HAND_SURFACE_JITTER,
      },
    ),
  }
  if glove:
    # A 2-5 mm soft zone on the covers (upstream's "soft rubber").
    events["contact_params_soft_rubber"] = EventTermCfg(
      func=updr.randomize_contact_params,
      mode="startup",
      params={
        "robot_cfg": SceneEntityCfg("robot", geom_names=GLOVE_COVER_GEOMS),
        "solimp_width_range": (2.0, 5.0),
        **soft,
      },
    )
  return events


def build_e2e_ur5e_env_cfg(
  object_name: str = "stapler_pd",
  num_envs: int = 4096,
  play: bool = False,
  init_grasps: tuple[str, ...] | None = None,
  goal_grasp: str | None = None,
  start: str = "held",
  task: str = "full",
  reward: str = "gated",
  hand: str = DEFAULT_HAND,
  goal_sequence: bool = False,
  glove: bool = DEFAULT_GLOVE,
  perception: str = DEFAULT_PERCEPTION,
  student_history: int = 0,
) -> ManagerBasedRlEnvCfg:
  """The env for ``object_name``: starting grasps ``init_grasps`` (grasp
  set folders; default INIT_GRASPS) and the goal grasp set ``goal_grasp``
  (default GOAL_GRASPS of ``hand``: "wuji_hand2_left" or "wuji_hand2_right",
  HAND_SIDES; the arm carries that hand). ``start``: "held" (the arm at home holding the
  object) or "pregrasp" (the object on the table, the hand placed near it by
  IK, PREGRASP). ``task``: "full" (goal grasp, goal pose, press) or
  "pickup" (pick the object up only, from a pre-grasp start: the pick-up
  rewards and penalties; success once it has stayed grasped for
  PICKUP_HOLD_STEPS) or "align" (from a pre-grasp start, pick the object up
  in any grasp and bring it to its goal pose: no goal grasp, no press, the
  goal grasp's observations left out; the goal grasp only picks the goals
  the arm reaches). ``reward``: "gated" (the staged, gated rewards below)
  or "simtoolreal" (align only: SimToolReal's progress rewards,
  e2e.simtoolreal_rewards, with its success, delta goals, tolerance
  curriculum and the critic's trackers; _use_simtoolreal_rewards; its own
  goal sequence). ``goal_sequence`` (task="align", gated rewards): up to
  gseq.MAX_GOALS goals per episode, the next drawn once the object has held
  the current one (e2e.goal_sequence; _use_goal_sequence). ``glove``: the
  WUJI Hand 2.2 with its glove on the arm (upstream wuji-mjlab's model,
  wuji_hand2_2) instead of the older hand; either has upstream's joint
  dynamics and torque limits and the hand randomization above.
  ``perception``: what the policy knows of the object (PERCEPTION);
  ``student_history`` > 0: a "student" observation group, the last that many
  steps of STUDENT_TERMS ([N, steps, D], for a student's latent encoder)."""
  if perception not in PERCEPTION:
    raise ValueError(f"e2e ur5e: perception {perception!r} not in {tuple(PERCEPTION)}")
  if task not in ("full", "pickup", "align"):
    raise ValueError(f"e2e ur5e: task {task!r} not in ('full', 'pickup', 'align')")
  if reward not in ("gated", "simtoolreal"):
    raise ValueError(f"e2e ur5e: reward {reward!r} not in ('gated', 'simtoolreal')")
  if reward == "simtoolreal" and task != "align":
    raise ValueError("e2e ur5e: the simtoolreal rewards are for task='align'")
  if goal_sequence and (task != "align" or reward != "gated"):
    raise ValueError("e2e ur5e: goal_sequence is for task='align' (gated rewards)")
  if task in ("pickup", "align"):
    start = "pregrasp"
  if start not in ("held", "pregrasp"):
    raise ValueError(f"e2e ur5e: start {start!r} not in ('held', 'pregrasp')")
  if object_name not in OBJECTS:
    raise ValueError(f"e2e ur5e: object {object_name!r} not in {OBJECTS}")
  if hand not in HAND_SIDES:
    raise ValueError(f"e2e ur5e: hand {hand!r} not in {tuple(HAND_SIDES)}")
  side = HAND_SIDES[hand]
  gkey = _grasp_key(hand, glove)
  if start == "held" and not init_grasps and object_name not in INIT_GRASPS[gkey]:
    raise ValueError(f"e2e ur5e: no starting grasps of {gkey} for {object_name}")
  goal_grasp = str(goal_grasp or GOAL_GRASPS[gkey][object_name])
  init_grasps = tuple(init_grasps or (str(INIT_GRASPS[gkey].get(object_name, "")),))
  _check_grasp_frame(
    (goal_grasp, *(init_grasps if start == "held" else ())), hand, glove
  )
  joints = ARTICULATIONS[object_name]
  articulation = {
    "joint_names": "|".join(f"cube_{j.name}_joint" for j in joints),
    "rest": float(joints[0].rest),
    "pressed": float(joints[0].pressed),
  }
  goal = {"command_name": "object_goal"}

  # Observations. policy: what a deployed robot has (proprioception, the
  # tracked object pose and part boxes, the goal and what follows from them),
  # noisy unless play; privileged: simulator-only (the randomized physics,
  # the object's exact articulation state and velocity, the hand-object
  # distances and grasp latch), the teacher actor's extra input; critic:
  # both, noise-free, and the hand-object contacts (asymmetric).
  def noisy(n: float) -> Unoise:
    return Unoise(n_min=-n, n_max=n)

  # The object as the policy knows it (PERCEPTION), with one error a step.
  known = {
    **goal,
    "perception": {
      "pos_noise": OBJECT_POS_NOISE,
      "rot_noise": OBJECT_ROT_NOISE,
      "group": "policy",
      **PERCEPTION[perception],
    },
  }

  goal_terms = {
    "goal_pose": ObservationTermCfg(
      func=mdp.generated_commands, params={"command_name": "object_goal"}
    ),
    # What is left to the goal pose (base frame: position, axis-angle).
    "goal_error": ObservationTermCfg(func=emdp.object_goal_error, params=goal),
    "wrist_target": ObservationTermCfg(func=emdp.wrist_target, params=goal),
    "tip_error": ObservationTermCfg(func=emdp.tip_error, params=goal),
    "joint_goal": ObservationTermCfg(func=emdp.joint_goal, params=goal),
  }
  policy = {
    # As the encoders read them (with their randomized bias).
    "joint_pos": ObservationTermCfg(
      func=mdp.joint_pos_rel, params={"biased": True}, noise=noisy(0.005)
    ),
    "joint_vel": ObservationTermCfg(func=mdp.joint_vel_rel, noise=noisy(0.05)),
    # The object (its pose, part boxes, and below what follows from it) as
    # the policy knows it.
    "object_pose": ObservationTermCfg(func=emdp.object_pose_b, params=known),
    # The object's big pieces as boxes (base frame), category slots.
    "object_part_boxes": ObservationTermCfg(
      func=emdp.object_part_boxes,
      params={"compound": object_name, "perception": known["perception"]},
    ),
    **goal_terms,
    "goal_error": ObservationTermCfg(func=emdp.object_goal_error, params=known),
    "wrist_target": ObservationTermCfg(func=emdp.wrist_target, params=known),
    "tip_error": ObservationTermCfg(func=emdp.tip_error, params=known),
    "actions": ObservationTermCfg(func=mdp.last_action),
  }
  privileged = {
    "physics": ObservationTermCfg(func=emdp.physics_params),
    "object_joint_pos": ObservationTermCfg(
      func=gmdp.articulation_joint_pos, params=articulation
    ),
    "object_velocity": ObservationTermCfg(func=emdp.object_velocity_b),
    # Pick-up: the grasped latch and the hand keypoints' distances to the
    # object surface (frozen once grasped).
    "grasped": ObservationTermCfg(func=emdp.grasped_flag, params=goal),
    "keypoint_distance": ObservationTermCfg(func=emdp.keypoint_distance, params=goal),
  }

  def true(t: ObservationTermCfg) -> ObservationTermCfg:
    """The term's true value: no noise, the object as it is."""
    params = {p: v for p, v in (t.params or {}).items() if p != "perception"}
    return replace(t, noise=None, params=params)

  if perception != "full":
    privileged.update({f"true_{k}": true(policy[k]) for k in OBJECT_OBSERVATIONS})
  critic = {
    **{k: true(t) for k, t in policy.items()},
    "joint_pos": ObservationTermCfg(func=mdp.joint_pos_rel),
    **{k: t for k, t in privileged.items() if not k.startswith("true_")},
    "hand_object_contacts": ObservationTermCfg(
      func=emdp.contact_found, params={"sensor_name": "finger_object"}
    ),
  }
  observations = {
    "policy": ObservationGroupCfg(dict(policy), enable_corruption=not play),
    "privileged": ObservationGroupCfg(dict(privileged), enable_corruption=False),
    "critic": ObservationGroupCfg(dict(critic), enable_corruption=False),
  }
  if student_history > 0:
    observations["student"] = ObservationGroupCfg(
      {k: policy[k] for k in STUDENT_TERMS},
      enable_corruption=not play,
      history_length=student_history,
      flatten_history_dim=False,
    )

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
      ema_alpha=FINGER_EMA_ALPHA,
      target_limits={FINGER_FLEX_JOINTS: (FINGER_FLEX_MIN, float("inf"))},
    ),
  }

  commands = {
    "object_goal": emdp.E2EGoalCommandCfg(
      resampling_time_range=(1.0e9, 1.0e9),  # one goal per episode
      debug_vis=True,
      compound=object_name,
      hand=hand,
      grasp_folder=goal_grasp,
      goal_range=GOAL_RANGE,
      orientation="cone",  # x axis within 45 deg of the base -x, roll +-60 deg
      cone_deg=45.0,
      twist_deg=60.0,
      cone_yaw_deg=180.0,
      start_grasped=start == "held",
      wrist_cage=WRIST_CAGE,
      # Every non-press finger's tip target counts as much as the press
      # finger's (the goal grasps weight them 0.1).
      min_tip_weight=1.0,
      # Goals the arm can reach with the goal grasp (IK), palm in the cage.
      reachable_goals={
        "arm_joints": ARM_JOINTS,
        "count": 2048,
        "clearance": 0.01,
        "palm_box": WRIST_CAGE,
      },
    )
  }

  events = {
    # Object, hand and actuator physics per env (emdp.PHYSICS_PARAMS), the
    # privileged "physics" observation; ranges via
    # env.events.physics.params.ranges.<name>=[lo,hi].
    "physics": EventTermCfg(
      func=emdp.randomize_physics,
      mode="startup",
      params={
        "arm_actuators": (r"shoulder_.*", "elbow", r"wrist_\d"),
        "hand_actuators": (r".*_finger\d_joint\d_actuator",),
        # The articulation's ranges per category (VARIANT_RANGES).
        "ranges": {
          **emdp.PHYSICS_RANGES,
          **HAND_PHYSICS_RANGES,
          **VARIANT_RANGES[object_name]["physics"],
        },
        "log_uniform": HAND_LOG_UNIFORM,
      },
    ),
    **_hand_randomization(glove),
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
      params={
        "grasp_sets": init_grasps,
        "hand": hand,
      },
    )
    if start == "held"
    else EventTermCfg(
      func=emdp.reset_pregrasp,
      mode="reset",
      params={
        # Pre-grasp palms 1 cm inside the cage (an arm settling at the edge
        # would leave it at once).
        "table_params": {
          "arm_joints": ARM_JOINTS,
          "palm_box": tuple((lo + 0.01, hi - 0.01) for lo, hi in WRIST_CAGE),
          **PREGRASP,
        },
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
    # Pose terms: linear + exp (POS_SIGMA / ORI_SIGMA), sharper near the goal.
    "wrist_position": RewardTermCfg(
      func=emdp.wrist_position,
      weight=w["wrist_position"],
      params={**goal, "sigma": POS_SIGMA},
    ),
    "wrist_orientation": RewardTermCfg(
      func=emdp.wrist_orientation,
      weight=w["wrist_orientation"],
      params={**goal, "sigma": ORI_SIGMA},
    ),
    "grasp_tip": RewardTermCfg(
      func=emdp.grasp_tip,
      weight=w["grasp_tip"],
      params={**goal, "gate_floor": GATE_FLOOR, "tip_wide": TIP_WIDE},
    ),
    # The grasp stage's hand-shape parameters (joint importance, max reduce).
    "grasp_joint": RewardTermCfg(
      func=emdp.grasp_joint,
      weight=w["grasp_joint"],
      params={**goal, **E2E_JOINT_REWARD_PARAMS, "gate_floor": GATE_FLOOR},
    ),
    # The object's base-frame goal pose and the fingers (above) pay as far as
    # the palm sits at the goal grasp's pose relative to the object (GATE_FLOOR
    # always); the object pose also only as far as the worst fingertip is on
    # its target (else the policies lift the non-press fingers off for it).
    "object_position": RewardTermCfg(
      func=emdp.object_goal_position,
      weight=w["object_position"],
      params={
        **goal,
        "wrist_gated": True,
        "wrist_gate_floor": GATE_FLOOR,
        "sigma": OBJECT_POS_SIGMA,
        "margin": OBJECT_POS_MARGIN,
        "tip_gated": True,
        "tip_wide": TIP_WIDE,
      },
    ),
    "object_orientation": RewardTermCfg(
      func=emdp.object_goal_orientation,
      weight=w["object_orientation"],
      params={
        **goal,
        "wrist_gated": True,
        "wrist_gate_floor": GATE_FLOOR,
        "sigma": OBJECT_ORI_SIGMA,
        "tip_gated": True,
        "tip_wide": TIP_WIDE,
      },
    ),
    "press": RewardTermCfg(
      func=emdp.press,
      weight=w["press"],
      params={
        **goal,
        **articulation,
        "finger": joints[0].press_finger,
        "gate_floor": PRESS_GATE_FLOOR,
        "pos_bound": PRESS_POS_BOUND,
        "tip_bound": PRESS_TIP_BOUND,
      },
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
    # Pick-up, before the grasp (the goal terms above wait for it).
    "reach_distance": RewardTermCfg(
      func=emdp.reach_distance, weight=w["reach_distance"], params=goal
    ),
    "desired_contact": RewardTermCfg(
      func=emdp.desired_contact, weight=w["desired_contact"], params=goal
    ),
    "lift": RewardTermCfg(func=emdp.lift, weight=w["lift"], params=goal),
    "grasp_bonus": RewardTermCfg(
      func=emdp.grasp_bonus, weight=w["grasp_bonus"], params=goal
    ),
    "table_height": RewardTermCfg(
      func=emdp.table_height,
      weight=w["table_height"],
      params={**goal, "table_top": TABLE_TOP},
    ),
    "object_push": RewardTermCfg(
      func=emdp.object_push, weight=w["object_push"], params=goal
    ),
    "arm_object": RewardTermCfg(
      func=emdp.table_contact,
      weight=w["arm_object"],
      params={"sensor_name": "arm_object"},
    ),
    "hand_self": RewardTermCfg(
      func=emdp.table_contact,
      weight=w["hand_self"],
      params={"sensor_name": "hand_self"},
    ),
    "finger_hyperextension": RewardTermCfg(
      func=emdp.joint_below,
      weight=w["finger_hyperextension"],
      params={"joint_names": FINGER_FLEX_JOINTS, "limit": FINGER_FLEX_MIN},
    ),
    "action_rate_l2": RewardTermCfg(func=mdp.action_rate_l2, weight=ACTION_RATE_WEIGHT),
    "finger_action_hf": RewardTermCfg(
      func=rmdp.ActionHighFreqPenalty,
      weight=FINGER_JERK_WEIGHT,
      params={
        "action_name": "finger_joint_pos",
        "curriculum_term": "smoothness_ramp",
        "curriculum_min": SMOOTHNESS_RAMP_MIN,
      },
    ),
    "finger_target_rate": RewardTermCfg(
      func=rmdp.ProcessedActionRatePenalty,
      weight=FINGER_TARGET_RATE_WEIGHT,
      params={
        "action_name": "finger_joint_pos",
        "curriculum_term": "smoothness_ramp",
        "curriculum_min": SMOOTHNESS_RAMP_MIN,
      },
    ),
    "finger_sat_hinge": RewardTermCfg(
      func=rmdp.action_sat_hinge,
      weight=FINGER_SAT_HINGE_WEIGHT,
      params={"threshold": 0.9, "max_excess": 2.0, "action_name": "finger_joint_pos"},
    ),
  }

  table = ContactMatch(mode="geom", pattern="table", entity="robot")
  obj = ContactMatch(mode="subtree", pattern="cube", entity="object")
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
    # Pick-up contacts: each hand body with the object (desired), the arm
    # with the object and the fingers with each other (undesired), the
    # object with the table (the grasped latch waits for none).
    ContactSensorCfg(
      name="finger_object",
      primary=ContactMatch(mode="body", pattern=_full(hand_bodies(side, glove))),
      secondary=obj,
      fields=("found",),
    ),
    ContactSensorCfg(
      name="arm_object",
      primary=ContactMatch(
        mode="body", pattern=(*ARM_LINKS, "wrist_3_link"), entity="robot"
      ),
      secondary=obj,
      fields=("found",),
    ),
    ContactSensorCfg(
      name="hand_self",
      primary=ContactMatch(mode="body", pattern=_full(finger_links(side, glove))),
      # The whole hand (the palm's subtree): finger-finger and finger-palm.
      secondary=ContactMatch(mode="subtree", pattern=_full((f"{side}_palm_link",))[0]),
      fields=("found",),
    ),
    ContactSensorCfg(
      name="object_table",
      primary=ContactMatch(mode="subtree", pattern="cube", entity="object"),
      secondary=table,
      fields=("found",),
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
    "wrist_out_of_cage": TerminationTermCfg(func=emdp.wrist_out_of_cage, params=goal),
    "arm_table": TerminationTermCfg(
      func=emdp.table_touched,
      params={"sensor_name": "arm_table"},
    ),
    "hand_table_force": TerminationTermCfg(
      func=emdp.table_force_above,
      params={"sensor_name": "hand_table", "force": HAND_TABLE_MAX_FORCE},
    ),
    # Pick-up: grasped, then back on the table; the hand wandered off.
    "dropped_after_grasp": TerminationTermCfg(
      func=emdp.dropped_after_grasp, params=goal
    ),
    "hand_far": TerminationTermCfg(func=emdp.hand_far, params=goal),
  }

  if task == "pickup":
    # Pick up only: no goal grasp / pose / press terms or observations; a
    # success bonus and termination once grasped for PICKUP_HOLD_STEPS.
    for k in GOAL_REWARDS:
      rewards.pop(k)
    for group in observations.values():
      for k in GOAL_OBSERVATIONS:
        group.terms.pop(k, None)
        group.terms.pop(f"true_{k}", None)
    rewards["pickup_success"] = RewardTermCfg(
      func=emdp.pickup_success,
      weight=w["pickup_success"],
      params={**goal, "hold_steps": PICKUP_HOLD_STEPS},
    )
    terminations["pickup_success"] = TerminationTermCfg(
      func=emdp.pickup_success, params={**goal, "hold_steps": PICKUP_HOLD_STEPS}
    )
    commands["object_goal"].debug_vis = False

  if task == "align":
    # Any grasp: the object pose pays once grasped, ungated by the goal
    # grasp's palm pose and fingertips.
    for k in GRASP_REWARDS:
      rewards.pop(k)
    for k in ("object_position", "object_orientation"):
      rewards[k].params = {
        k2: v
        for k2, v in rewards[k].params.items()
        if k2 not in ("wrist_gated", "wrist_gate_floor", "tip_gated", "tip_wide")
      }
    for group in observations.values():
      for k in GRASP_OBSERVATIONS:
        group.terms.pop(k, None)
        group.terms.pop(f"true_{k}", None)

  curriculum = {
    "smoothness_ramp": CurriculumTermCfg(
      func=emdp.training_progress, params=dict(SMOOTHNESS_RAMP)
    ),
  }
  if reward == "simtoolreal":
    _use_simtoolreal_rewards(rewards, events, terminations, observations, curriculum)
  if goal_sequence:
    _use_goal_sequence(rewards, events, terminations, observations, curriculum)

  robot = get_ur5e_hand2_cfg(table=True, side=side, glove=glove, upstream_dynamics=True)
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
    curriculum=curriculum,
    viewer=ViewerConfig(
      origin_type=ViewerConfig.OriginType.ASSET_BODY,
      entity_name="robot",
      body_name="base",
      distance=1.8,
      elevation=-25.0,
      azimuth=200.0,
    ),
    sim=SimulationCfg(
      # Random actions peak at ~40 contacts / ~110 constraints per world, but
      # a grasping policy asks far more constraints (the glove stapler up to
      # 449 by it 650; past njmax the rows drop): 512 for every hand. 64 / 256
      # kept 16384 envs at ~28 GiB, 96 / 512 ~41 GiB (chunk, or fewer envs, on
      # a 24 GB card). The glove's covers (mesh colliders) need more contacts:
      # a stapler pressed in its grasp asks ~78 per world on average, past 64
      # the pool overflows, contacts drop and the object is shot off
      # (286 m/s); 96 none.
      nconmax=GLOVE_NCONMAX if glove else 64,
      njmax=NJMAX,
      mujoco=MujocoCfg(
        timestep=SIM_TIMESTEP,
        iterations=SOLVER_ITERATIONS,
        ls_iterations=SOLVER_LS_ITERATIONS,
        impratio=SOLVER_IMPRATIO,
        cone="elliptic",
        # Box-box pairs through MuJoCo's box_box primitive: mujoco_warp 3.11's
        # convex (multiccd) box-box kernel reads out of bounds once the
        # stapler's boxes press on each other (illegal memory access).
        disableflags=("nativeccd",),
      ),
    ),
    decimation=SIM_DECIMATION,  # 50 Hz
    episode_length_s=10.0,
  )


# The constraint pool per world, and the contact pool with the glove (sim
# above).
NJMAX = 512
GLOVE_NCONMAX = 96


# Kept with the simtoolreal rewards: the table and finger-safety penalties.
SIMTOOLREAL_KEPT_REWARDS = ("arm_table", "hand_table_force", "finger_hyperextension")


def _use_simtoolreal_rewards(
  rewards, events, terminations, observations, curriculum
) -> None:
  """Swap the gated rewards for SimToolReal's (e2e.simtoolreal_rewards):
  its progress terms and smoothness penalty, an episode end on the last goal
  or a drop after the lift, the success-tolerance curriculum and the
  critic's view of the trackers the rewards depend on."""
  goal = {"command_name": "object_goal"}
  for k in list(rewards):
    if k not in SIMTOOLREAL_KEPT_REWARDS:
      rewards.pop(k)
  # Weight 1: the terms carry SimToolReal's coefficients.
  for name in strr.TERMS:
    rewards[f"str_{name}"] = RewardTermCfg(
      func=strr.progress_term, weight=1.0, params={**goal, "name": name}
    )
  rewards["str_joint_velocity"] = RewardTermCfg(
    func=strr.joint_velocity_l1, weight=1.0, params=goal
  )
  # Off unless set (env.rewards.termination_penalty.weight=100).
  rewards["termination_penalty"] = RewardTermCfg(
    func=strr.crash_terminated, weight=0.0, params=goal
  )
  events[strr.RESET_EVENT] = EventTermCfg(
    func=strr.reset_progress,
    mode="reset",
    params={**goal, "arm_joints": ARM_JOINTS},
  )
  terminations["success"] = TerminationTermCfg(func=strr.success, params=goal)
  terminations["dropped_after_lift"] = TerminationTermCfg(
    func=strr.dropped_after_lift, params=goal
  )
  curriculum["success_tolerance"] = CurriculumTermCfg(
    func=strr.tolerance_curriculum, params=goal
  )
  critic = observations["critic"].terms
  for name, func in (
    ("trackers", strr.critic_trackers),
    ("keypoints_rel_goal", strr.critic_keypoints_rel_goal),
    ("velocities", strr.critic_velocities),
    ("progress", strr.critic_progress),
  ):
    critic[f"str_{name}"] = ObservationTermCfg(func=func, params=goal)


def _use_goal_sequence(rewards, events, terminations, observations, curriculum) -> None:
  """A sequence of goals per episode (e2e.goal_sequence): the goal bonus,
  the counters' reset, an episode end (time-out) on the last goal, the goals
  reached per episode in the log and the counters in the critic."""
  goal = {"command_name": "object_goal"}
  rewards["goal_bonus"] = RewardTermCfg(
    func=gseq.goal_bonus, weight=gseq.BONUS, params=goal
  )
  events[gseq.RESET_EVENT] = EventTermCfg(
    func=gseq.reset_goal_sequence, mode="reset", params=goal
  )
  terminations["all_goals_reached"] = TerminationTermCfg(
    func=gseq.all_goals_reached, params=goal, time_out=True
  )
  curriculum["goals_reached"] = CurriculumTermCfg(
    func=gseq.goals_reached_log, params=goal
  )
  observations["critic"].terms["goal_sequence"] = ObservationTermCfg(
    func=gseq.critic_goal_sequence, params=goal
  )


def build_e2e_ur5e_stage_env_cfg(
  training,
  stage_index: int,
  play: bool = False,
  wrist: bool = False,
  glove: bool = DEFAULT_GLOVE,
  **obs_kwargs,
) -> ManagerBasedRlEnvCfg:
  """The env for one stage of a grasp-stage training file (scripts/train/
  train_stages.py --task e2e_ur5e): its object (a compound in OBJECTS), its
  initial grasp sets as the starting grasps, its goal grasp set. The wrist
  option of the grasp stage does not apply (the arm carries the hand);
  ``glove``: the WUJI Hand 2.2 with its glove (build_e2e_ur5e_env_cfg)."""
  if wrist:
    raise ValueError("e2e ur5e: --wrist does not apply")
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
    hand=training.hand,
    glove=glove,
    **obs_kwargs,
  )


def build_e2e_ur5e_pickup_stage_env_cfg(
  training,
  stage_index: int,
  play: bool = False,
  wrist: bool = False,
  glove: bool = DEFAULT_GLOVE,
  **obs_kwargs,
) -> ManagerBasedRlEnvCfg:
  """The pick-up-only env for one stage of a training file (train_stages.py
  --task e2e_ur5e_pickup): the stage's object from a pre-grasp start; its
  grasp sets are not used."""
  if wrist:
    raise ValueError("e2e ur5e: --wrist does not apply")
  (obj,) = training.stages[stage_index].objects
  return build_e2e_ur5e_env_cfg(
    obj.compound,
    play=play,
    task="pickup",
    hand=training.hand,
    glove=glove,
    **obs_kwargs,
  )


def build_e2e_ur5e_pregrasp_stage_env_cfg(
  training,
  stage_index: int,
  play: bool = False,
  wrist: bool = False,
  glove: bool = DEFAULT_GLOVE,
  **obs_kwargs,
) -> ManagerBasedRlEnvCfg:
  """The full task from a pre-grasp start (pick up, then the goal grasp, the
  goal pose and the press) for one stage of a training file (train_stages.py
  --task e2e_ur5e_pregrasp): its object and goal grasp set; its initial
  grasp sets are not used."""
  if wrist:
    raise ValueError("e2e ur5e: --wrist does not apply")
  stage = training.stages[stage_index]
  (obj,) = stage.objects
  goals = stage.goal_set_folders[obj.name]
  if len(goals) != 1:
    raise ValueError(f"e2e ur5e: one goal grasp set per stage, got {len(goals)}")
  return build_e2e_ur5e_env_cfg(
    obj.compound,
    play=play,
    goal_grasp=str(goals[0]),
    start="pregrasp",
    hand=training.hand,
    glove=glove,
    **obs_kwargs,
  )


def build_e2e_ur5e_align_stage_env_cfg(
  training,
  stage_index: int,
  play: bool = False,
  wrist: bool = False,
  glove: bool = DEFAULT_GLOVE,
  reward: str = "gated",
  **obs_kwargs,
) -> ManagerBasedRlEnvCfg:
  """Table to align for one stage of a training file (train_stages.py
  --task table_to_align): from a pre-grasp start pick the stage's object up
  in any grasp and bring it to its goal pose (task="align"), then to the
  next goals (up to gseq.MAX_GOALS; SimToolReal's rewards run their own
  sequence); the goal grasp set only picks reachable goals."""
  if wrist:
    raise ValueError("e2e ur5e: --wrist does not apply")
  stage = training.stages[stage_index]
  (obj,) = stage.objects
  goals = stage.goal_set_folders[obj.name]
  if len(goals) != 1:
    raise ValueError(f"e2e ur5e: one goal grasp set per stage, got {len(goals)}")
  return build_e2e_ur5e_env_cfg(
    obj.compound,
    play=play,
    goal_grasp=str(goals[0]),
    task="align",
    reward=reward,
    hand=training.hand,
    goal_sequence=reward == "gated",
    glove=glove,
    **obs_kwargs,
  )


def build_e2e_ur5e_align_simtoolreal_stage_env_cfg(
  training,
  stage_index: int,
  play: bool = False,
  wrist: bool = False,
  glove: bool = DEFAULT_GLOVE,
  **obs_kwargs,
) -> ManagerBasedRlEnvCfg:
  """Table to align with SimToolReal's rewards (train_stages.py --task
  table_to_align_simtoolreal)."""
  return build_e2e_ur5e_align_stage_env_cfg(
    training, stage_index, play, wrist, glove, reward="simtoolreal", **obs_kwargs
  )


# The e2e tasks (train_stages.py --task): name -> (stage env builder,
# experiment name its runs log under).
E2E_UR5E_TASKS = {
  # Pre-grasp start -> pick up (any grasp) -> the object's goal pose.
  "table_to_align": (
    build_e2e_ur5e_align_stage_env_cfg,
    "wuji_e2e_ur5e_table_to_align",
  ),
  # The same with SimToolReal's rewards (e2e.simtoolreal_rewards).
  "table_to_align_simtoolreal": (
    build_e2e_ur5e_align_simtoolreal_stage_env_cfg,
    "wuji_e2e_ur5e_table_to_align_simtoolreal",
  ),
  # Held start (the training file's initial grasps) -> goal grasp -> goal
  # pose -> press.
  "grasp_to_actuate": (build_e2e_ur5e_stage_env_cfg, "wuji_e2e_ur5e_grasp_to_actuate"),
  # Pre-grasp start -> pick up -> goal grasp -> goal pose -> press.
  "table_to_actuate": (
    build_e2e_ur5e_pregrasp_stage_env_cfg,
    "wuji_e2e_ur5e_table_to_actuate",
  ),
}
