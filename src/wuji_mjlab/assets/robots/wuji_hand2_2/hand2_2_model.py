# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Wuji Technology Co., Ltd.
"""The WUJI Hand 2.2 with its glove as upstream wuji-mjlab (v2026.12.25) builds
it for its reorient task (``get_hand2_reorient_spec`` in
tasks/reorient/config/wuji_hand2/hand2_overrides.py there), without the
calibration jig and the simulation options: the glove MJCF from the
wuji-hand2-2-description package with the task names (``description``), the
palm the root and the mount its child, capsule collisions on the links, the
palm covers merged into one convex hull, the contact defaults, the measured
actuator gains and the firmware torque limits.

``hand2_2_joint_dynamics`` gives that model's joint armature, damping and dry
friction, which the e2e ur5e tasks also put on the older hand model."""

from __future__ import annotations

from functools import cache

import mujoco

from wuji_mjlab.assets.robots.wuji_hand2_2.description import (
  _FINGER_COVERS,
  HAND2_HARDWARE_CONTYPE,
  apply_hand2_torque_limits,
  check_hand_side,
  glove_xml_path,
  hand2_firmware_torque_limits,
  hand2_hardware_conaffinity,
  load_hand2_spec,
  side_name,
)
from wuji_mjlab.assets.robots.wuji_hand2_2.palm_hull import merge_hand2_palm_cover_hull

# Upstream's HAND2_REORIENT_GEOM_DEFAULTS: the contact parameters of the hand
# geoms the MJCF leaves at the defaults.
HAND2_2_GEOM_DEFAULTS = {
  "group": 3,
  "friction": (0.7, 0.005, 0.0001),
  "solref": (0.02, 1.5),
  "solimp": (0.9, 0.95, 0.001, 0.5, 2.0),
  "priority": 1,
}

# Upstream's HAND2_REORIENT_ACTUATOR_GAINS (kp, kv), right hand names.
HAND2_2_ACTUATOR_GAINS = {
  "right_finger1_joint1": (1.354985, 0.04769),
  "right_finger1_joint2": (2.198821, 0.062838),
  "right_finger1_joint3": (0.886467, 0.027982),
  "right_finger1_joint4": (0.654026, 0.020457),
  "right_finger2_joint1": (1.345207, 0.047402),
  "right_finger2_joint2": (0.88946, 0.027239),
  "right_finger2_joint3": (0.779361, 0.024489),
  "right_finger2_joint4": (0.656424, 0.020508),
  "right_finger3_joint1": (1.299313, 0.045699),
  "right_finger3_joint2": (0.942641, 0.027846),
  "right_finger3_joint3": (0.73725, 0.023408),
  "right_finger3_joint4": (0.710314, 0.022366),
  "right_finger4_joint1": (1.276892, 0.046209),
  "right_finger4_joint2": (1.013334, 0.028704),
  "right_finger4_joint3": (0.859159, 0.027436),
  "right_finger4_joint4": (0.648064, 0.020448),
  "right_finger5_joint1": (1.102915, 0.043816),
  "right_finger5_joint2": (0.910201, 0.026593),
  "right_finger5_joint3": (0.861968, 0.027476),
  "right_finger5_joint4": (0.656704, 0.020611),
}

# Upstream's HAND2_REORIENT_CAPSULES: per link (fromto, radius), right hand;
# the left hand's mirrored across the link frames' y = 0.
HAND2_2_CAPSULES = {
  "right_finger1_link1": (
    (
      0.0001600994,
      -0.0025818024,
      -0.001025414,
      0.0010229472,
      0.00022010189,
      -0.014007877,
    ),
    0.008326602,
  ),
  "right_finger1_link2": (
    (
      1.549657e-06,
      -3.15346e-06,
      -0.03143319,
      1.556016e-06,
      -3.148208e-06,
      -0.004805587,
    ),
    0.00874906,
  ),
  "right_finger1_link3": (
    (
      -5.1675061e-05,
      -9.0148385e-07,
      -0.034401508,
      -5.1675061e-05,
      -9.0148385e-07,
      -0.00053389498,
    ),
    0.008768497,
  ),
  "right_finger2_link1": (
    (
      2.0003946e-20,
      -0.0012000001,
      -0.00087331082,
      -7.5588199e-19,
      -0.0012000001,
      -0.01354449,
    ),
    0.009388893,
  ),
  "right_finger2_link2": (
    (
      1.43177e-05,
      1.68479e-07,
      -0.003500009,
      -3.205759e-06,
      1.684791e-07,
      -0.03710302,
    ),
    0.007507256,
  ),
  "right_finger2_link3": (
    (
      -1.805026e-18,
      -1.1052597e-34,
      -0.029478312,
      2.1212593e-21,
      1.2988967e-37,
      3.4642794e-05,
    ),
    0.00801817,
  ),
  "right_finger3_link1": (
    (
      2.0003946e-20,
      -0.0012000001,
      -0.00087331082,
      -7.5588199e-19,
      -0.0012000001,
      -0.01354449,
    ),
    0.009388893,
  ),
  "right_finger3_link2": (
    (
      1.43177e-05,
      1.68479e-07,
      -0.003500009,
      -3.205759e-06,
      1.684791e-07,
      -0.03710302,
    ),
    0.007507256,
  ),
  "right_finger3_link3": (
    (
      -1.805026e-18,
      -1.1052597e-34,
      -0.029478312,
      2.1212593e-21,
      1.2988967e-37,
      3.4642794e-05,
    ),
    0.00801817,
  ),
  "right_finger4_link1": (
    (
      2.0003946e-20,
      -0.0012000001,
      -0.00087331082,
      -7.5588199e-19,
      -0.0012000001,
      -0.01354449,
    ),
    0.009388893,
  ),
  "right_finger4_link2": (
    (
      1.43177e-05,
      1.68479e-07,
      -0.003500009,
      -3.205759e-06,
      1.684791e-07,
      -0.03710302,
    ),
    0.007507256,
  ),
  "right_finger4_link3": (
    (
      -1.805026e-18,
      -1.1052597e-34,
      -0.029478312,
      2.1212593e-21,
      1.2988967e-37,
      3.4642794e-05,
    ),
    0.00801817,
  ),
  "right_finger5_link1": (
    (
      2.0003975e-20,
      -0.0012000005,
      -0.00087331082,
      -7.5588196e-19,
      -0.0012000005,
      -0.01354449,
    ),
    0.009407771,
  ),
  "right_finger5_link2": (
    (
      -2.479326e-08,
      9.787299e-07,
      -0.03333651,
      -2.479326e-08,
      9.787299e-07,
      -0.003263492,
    ),
    0.007500022,
  ),
  "right_finger5_link3": (
    (
      -1.6782627e-18,
      -1.0276395e-34,
      -0.02740811,
      -2.177578e-21,
      -1.333382e-37,
      -3.5562547e-05,
    ),
    0.008049908,
  ),
}


def hand2_2_capsules(hand_side: str = "right") -> dict:
  check_hand_side(hand_side)
  if hand_side == "right":
    return HAND2_2_CAPSULES
  return {
    side_name(name, hand_side): (
      (fromto[0], -fromto[1], fromto[2], fromto[3], -fromto[4], fromto[5]),
      radius,
    )
    for name, (fromto, radius) in HAND2_2_CAPSULES.items()
  }


def _apply_collision_overlay(spec: mujoco.MjSpec, hand_side: str) -> mujoco.MjSpec:
  """The link collision meshes swapped for capsules (upstream's
  ``apply_hand2_reorient_collision_overlay``)."""
  geoms = {geom.name: geom for geom in spec.geoms}
  for body_name, (fromto, radius) in hand2_2_capsules(hand_side).items():
    geom_name = f"{body_name}_col"
    try:
      mesh = geoms[geom_name]
    except KeyError as exc:
      raise ValueError(f"missing hand2 collision mesh {geom_name!r}") from exc
    mesh.name = f"{geom_name}_mesh_disabled"
    mesh.contype = 0
    mesh.conaffinity = 0
    mesh.rgba = [0.0, 0.0, 0.0, 0.0]  # not drawn over the capsule (ours)
    spec.body(body_name).add_geom(
      name=geom_name,
      type=mujoco.mjtGeom.mjGEOM_CAPSULE,
      fromto=fromto,
      size=(radius, 0.0, 0.0),
      contype=HAND2_HARDWARE_CONTYPE,
      conaffinity=hand2_hardware_conaffinity(hand_side),
      group=3,
      density=0,
    )
  return spec


def _apply_contact(spec: mujoco.MjSpec, hand_side: str) -> mujoco.MjSpec:
  """HAND2_2_GEOM_DEFAULTS on the geoms left at the defaults; the tip sites
  to group 4 (upstream's ``apply_hand2_reorient_physics`` without the
  simulation options)."""
  defaults = spec.default.geom
  for geom in spec.geoms:
    if geom.group == defaults.group:
      geom.group = HAND2_2_GEOM_DEFAULTS["group"]
    if (geom.friction == defaults.friction).all():
      geom.friction = HAND2_2_GEOM_DEFAULTS["friction"]
    if (geom.solref == defaults.solref).all():
      geom.solref = HAND2_2_GEOM_DEFAULTS["solref"]
    if (geom.solimp == defaults.solimp).all():
      geom.solimp = HAND2_2_GEOM_DEFAULTS["solimp"]
    if geom.priority == defaults.priority:
      geom.priority = HAND2_2_GEOM_DEFAULTS["priority"]
  for finger in range(1, 6):
    spec.site(f"{hand_side}_finger{finger}_tip").group = 4
  return spec


def _apply_gains(spec: mujoco.MjSpec, hand_side: str) -> mujoco.MjSpec:
  actuators = {actuator.name: actuator for actuator in spec.actuators}
  for joint, (kp, kv) in HAND2_2_ACTUATOR_GAINS.items():
    actuators[f"{side_name(joint, hand_side)}_actuator"].set_to_position(kp=kp, kv=kv)
  return spec


def get_hand2_2_spec(hand_side: str = "right") -> mujoco.MjSpec:
  """The WUJI Hand 2.2 with its glove (see the module docstring): the palm
  (``<side>_palm_link``) the root, the mount (``<side>_mount``, no
  collision) its child."""
  spec = load_hand2_spec(glove_xml_path(hand_side), hand_side, root="palm")
  spec = _apply_collision_overlay(spec, hand_side)
  spec = merge_hand2_palm_cover_hull(spec, hand_side)
  spec = _apply_contact(spec, hand_side)
  spec = _apply_gains(spec, hand_side)
  return apply_hand2_torque_limits(spec, hand2_firmware_torque_limits(hand_side))


def hand2_2_finger_cover_bodies(hand_side: str = "right") -> tuple[str, ...]:
  """The glove's finger covers (bodies of their own on links 1-3; the
  thumb has none on link 2)."""
  check_hand_side(hand_side)
  return tuple(
    f"{hand_side}_finger{finger}_link{link}_cover"
    for finger, link in sorted(_FINGER_COVERS.values())
  )


@cache
def hand2_2_joint_dynamics(
  hand_side: str = "right",
) -> dict[str, tuple[float, float, float]]:
  """{finger joint: (armature, damping, frictionloss)} of the WUJI Hand 2.2
  model (the vendor MJCF's)."""
  model = get_hand2_2_spec(hand_side).compile()
  out = {}
  for j in range(model.njnt):
    name = model.joint(j).name
    if f"{hand_side}_finger" in name:
      d = model.jnt_dofadr[j]
      out[name] = (
        float(model.dof_armature[d]),
        float(model.dof_damping[d]),
        float(model.dof_frictionloss[d]),
      )
  return out
