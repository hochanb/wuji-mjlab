# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Wuji Technology Co., Ltd.
"""The E2E UR5e benchmark's fixed definition: robot, objects, physics, action
and observation layout, episode length, success criteria.

Everything a method may not change lives here, apart from the episode sets
(``assets/benchmarks/e2e_ur5e/<side>/*.npz``, one per hand: SIDES). The module depends only on mjlab and
the robot / object assets, never on a training pipeline: changing a training
env's rewards, observations or resets does not change the benchmark. Bump
``VERSION`` whenever anything here changes, so results stay comparable only
within one version.
"""

from __future__ import annotations

from pathlib import Path

VERSION = "e2e_ur5e-v1"  # v1: box-box contacts through box_box (DISABLEFLAGS)

OBJECTS = ("stapler_pd", "spray_pd", "cutter_pd", "tong_pd", "syringe_pd")
# The hand on the arm (each with its own episode sets); the left by default.
SIDES = ("left", "right")
DEFAULT_SIDE = "left"
EPISODES_DIR = (
  Path(__file__).resolve().parents[2] / "assets" / "benchmarks" / "e2e_ur5e"
)

# -- robot -------------------------------------------------------------------
ARM_JOINTS = (
  "shoulder_pan_joint",
  "shoulder_lift_joint",
  "elbow_joint",
  "wrist_1_joint",
  "wrist_2_joint",
  "wrist_3_joint",
)
FINGER_JOINTS = r".*_finger\d_joint\d"  # 20, finger 1 (thumb) .. 5, joint 1 .. 4
# The hand's starting shape (the robot's default pose; each episode writes
# the arm's starting joints over it).
HAND_DEFAULT = {
  r".*_finger1_joint1": 0.30,
  r".*_finger1_joint2": -0.60,
  r".*_finger1_joint3": 0.50,
  r".*_finger1_joint4": 0.40,
  r".*_finger[2-5]_joint1": 0.50,
  r".*_finger[2-5]_joint2": 0.0,
  r".*_finger[2-5]_joint3": 0.60,
  r".*_finger[2-5]_joint4": 0.30,
}
PALM_BODY = r"(right|left)_palm_link"
FINGERTIP_SITES = r".*_finger[1-5]_tip"
ARM_LINKS = (
  "shoulder_link",
  "upper_arm_link",
  "forearm_link",
  "wrist_1_link",
  "wrist_2_link",
)

# -- physics -------------------------------------------------------------------
TIMESTEP = 0.01  # s
DECIMATION = 2  # control at 50 Hz
SOLVER_ITERATIONS = 10
LS_ITERATIONS = 20
IMPRATIO = 10
CONE = "elliptic"
NCONMAX = 64
NJMAX = 384  # the syringe needs > 256
# Box-box pairs through MuJoCo's box_box primitive: mujoco_warp 3.11's convex
# (multiccd) box-box kernel reads out of bounds once the stapler's boxes press
# on each other (illegal memory access).
DISABLEFLAGS = ("nativeccd",)
EPISODE_LENGTH_S = 10.0  # 500 control steps

# -- action ----------------------------------------------------------------------
# Absolute joint position targets [rad] for the arm's position actuators
# (ARM_JOINTS order) then the hand's (FINGER_JOINTS, entity order), 26 in all,
# clamped to the joints' soft limits. A method with another action space
# (deltas, end-effector poses) converts to these on its side.
ACTION_DIM = 26

# -- terminations -------------------------------------------------------------
# The object below this height (base frame) [m]: off the table, dropped.
DROP_HEIGHT = 0.15
# Solver blow-ups.
MAX_OBJECT_LIN_VEL = 3.0  # m/s
MAX_OBJECT_ANG_VEL = 50.0  # rad/s
# An arm link (not the hand or its flange) touching the table ends the episode
# as a collision; hand-table forces are recorded, not ended on.

# -- success ------------------------------------------------------------------
# The object held (off the table) at its goal pose with its articulation
# pressed, all at once for SUCCESS_HOLD_STEPS control steps in a row.
SUCCESS_POS = 0.03  # m
SUCCESS_ORI = 0.3  # rad
SUCCESS_PRESS = 0.8  # press depth, 0 at rest .. 1 fully pressed
SUCCESS_HOLD_STEPS = 25  # 0.5 s
# Lifted: off the table and LIFT_HEIGHT above where it started, held
# LIFT_HOLD_STEPS in a row.
LIFT_HEIGHT = 0.03  # m
LIFT_HOLD_STEPS = 10  # 0.2 s
# "final" errors: averaged over the episode's last FINAL_STEPS steps.
FINAL_STEPS = 50  # 1 s


def episodes_path(object_name: str, split: str, side: str = DEFAULT_SIDE) -> Path:
  if side not in SIDES:
    raise ValueError(f"bench: side {side!r} not in {SIDES}")
  return EPISODES_DIR / side / f"{object_name}_{split}.npz"


def episodes_side(robot_joint_names) -> str:
  """The hand of an episode set (by its robot's finger joint names)."""
  sides = {
    s for s in SIDES if any(n.startswith(f"{s}_finger") for n in robot_joint_names)
  }
  if len(sides) != 1:
    raise ValueError(f"bench: episode set hand joints of {sorted(sides)}")
  return sides.pop()
