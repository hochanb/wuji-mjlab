# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Wuji Technology Co., Ltd.
"""The Wuji Hand 2 on a UR5e arm.

The UR5e is MuJoCo Menagerie's ``universal_robots_ur5e`` (``ur5e.xml`` and
``assets/`` next to this file, BSD-3-Clause, see ``LICENSE``; Menagerie
revision eea4c74, 2026-11-23). The hand (``get_hand2_model_spec``: the hand on
its calibration rig) is attached with the face of its calibration mount
(``r_mount``, the mount's +z face at its origin) on the UR5e flange
(``attachment_site``), the hand pointing out along the flange normal. The
calibration jig (a visual of the rig) is left out.

The arm's default pose is ``UR5E_HOME`` (keyframe ``home``, all hand joints 0).
A table (a box from the floor, geom ``table``) stands under the hand there,
clear of the arm's base.
"""

from __future__ import annotations

import math
from functools import partial
from pathlib import Path

import mujoco
import numpy as np

from wuji_mjlab.assets.robots.wuji_hand2.hand2_model import (
  HAND2_MOUNT_POS,
  HAND2_MOUNT_ROT,
  get_hand2_model_spec,
)
from wuji_mjlab.assets.robots.wuji_hand2.wuji_hand2_cfg import wuji_hand2_xml_path

UR5E_XML = Path(__file__).parent / "ur5e.xml"
UR5E_ARM_JOINTS = (
  "shoulder_pan_joint",
  "shoulder_lift_joint",
  "elbow_joint",
  "wrist_1_joint",
  "wrist_2_joint",
  "wrist_3_joint",
)
# Default arm pose [rad], in UR5E_ARM_JOINTS order.
UR5E_HOME = (0.0, -math.pi / 2, math.pi / 2, 0.0, math.pi / 2, math.pi / 2)
HAND_PREFIX = "hand/"
# Table under the hand at UR5E_HOME (the hand's geoms span x -0.69..-0.43,
# y -0.20..-0.12, z 0.43..0.59 there): a box from the floor, its top 23 cm
# below the hand, starting 25 cm in front of the arm's base.
UR5E_TABLE_SIZE = (0.35, 0.4, 0.1)  # half extents [m]: 70 x 80 cm, 20 cm high
UR5E_TABLE_POS = (-0.6, -0.15, 0.1)


def _qmul(a, b) -> np.ndarray:
  out = np.empty(4)
  mujoco.mju_mulQuat(out, np.asarray(a, float), np.asarray(b, float))
  return out


def _rotate(v, q) -> np.ndarray:
  out = np.empty(3)
  mujoco.mju_rotVecQuat(out, np.asarray(v, float), np.asarray(q, float))
  return out


def _hand_spec() -> mujoco.MjSpec:
  from wuji_mjlab.grasp_synth.synth import _get_spec

  spec = get_hand2_model_spec(partial(_get_spec, wuji_hand2_xml_path("right")))
  spec.delete(spec.geom("jig_table_visual"))  # the calibration jig is not on the arm
  return spec


def palm_in_flange() -> tuple[np.ndarray, np.ndarray]:
  """The hand palm's pose in the UR5e flange (attachment_site) frame: the
  mount face on the flange, flipped about x so that the mount's -z (towards
  the palm) is the flange's +z."""
  mount_q = np.asarray(HAND2_MOUNT_ROT, float)
  mount_q /= np.linalg.norm(mount_q)
  mount_q_inv = mount_q * np.array([1.0, -1.0, -1.0, -1.0])
  palm_in_mount = _rotate(-np.asarray(HAND2_MOUNT_POS, float), mount_q_inv)
  flip = np.array([0.0, 1.0, 0.0, 0.0])
  return _rotate(palm_in_mount, flip), _qmul(flip, mount_q_inv)


def get_ur5e_hand2_spec(table: bool = True) -> mujoco.MjSpec:
  """UR5e with the Wuji Hand 2 on its flange (hand names prefixed
  ``hand/``), keyframe ``home`` = ``UR5E_HOME`` with the hand at 0, and
  (``table``) the table under the hand."""
  ur = mujoco.MjSpec.from_file(str(UR5E_XML))
  if table:
    ur.worldbody.add_geom(
      name="table",
      type=mujoco.mjtGeom.mjGEOM_BOX,
      size=list(UR5E_TABLE_SIZE),
      pos=list(UR5E_TABLE_POS),
      rgba=[0.55, 0.4, 0.28, 1.0],
    )
  for key in list(ur.keys):  # Menagerie's arm-only keyframe; ``home`` below
    ur.delete(key)
  site = ur.site("attachment_site")
  site_q = np.asarray(site.quat, float)
  site_q /= np.linalg.norm(site_q)
  pos, quat = palm_in_flange()
  frame = ur.body("wrist_3_link").add_frame(
    name="hand_mount",
    pos=np.asarray(site.pos, float) + _rotate(pos, site_q),
    quat=_qmul(site_q, quat),
  )
  ur.attach(_hand_spec(), frame=frame, prefix=HAND_PREFIX)
  model = ur.compile()
  qpos = np.zeros(model.nq)
  for name, value in zip(UR5E_ARM_JOINTS, UR5E_HOME, strict=True):
    qpos[model.jnt_qposadr[model.joint(name).id]] = value
  ctrl = np.zeros(model.nu)
  for i in range(model.nu):
    j = model.actuator_trnid[i, 0]
    ctrl[i] = qpos[model.jnt_qposadr[j]]
  ur.add_key(name="home", qpos=qpos, ctrl=ctrl)
  return ur
