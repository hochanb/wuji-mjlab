# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Wuji Technology Co., Ltd.
"""The Wuji Hand 2 on a UR5e arm.

The UR5e is MuJoCo Menagerie's ``universal_robots_ur5e`` (``ur5e.xml`` and
``assets/`` next to this file, BSD-3-Clause, see ``LICENSE``; Menagerie
revision eea4c74, 2026-11-23). The hand (``get_hand2_model_spec``: the hand on
its calibration rig) is attached with the face of its calibration mount
(``r_mount``, the mount's +z face at its origin) on the UR5e flange
(``attachment_site``), the hand pointing out along the flange normal. The
calibration jig (a visual of the rig) is left out. Either hand (``side``,
"left" by default): the left one's mount sits on the flange as the right's
does (wuji-description's l_mount), the hand mirrored across that plane.

Options (all off by default, which is the model the benchmark and the runs
before them use): ``glove`` puts the WUJI Hand 2.2 with its glove on the arm
instead (``wuji_hand2_2.hand2_2_model``, as upstream wuji-mjlab v2026.12.25
loads it); ``upstream_dynamics`` gives the older hand that model's joint
armature, damping and dry friction and the firmware torque limits (the
glove model has them already).

The arm's default pose is ``UR5E_HOME`` (keyframe ``home``, all hand joints 0).
A table (a box from the floor, geom ``table``) stands under the hand there,
clear of the arm's base.
"""

from __future__ import annotations

import math
from functools import lru_cache, partial
from pathlib import Path

import mujoco
import numpy as np

from wuji_mjlab.assets.robots.wuji_hand2.hand2_model import (
  HAND2_MOUNT_IN_ASSET,
  HAND2_SIDES,
  get_hand2_model_spec,
)
from wuji_mjlab.assets.robots.wuji_hand2.wuji_hand2_cfg import wuji_hand2_xml_path
from wuji_mjlab.assets.robots.wuji_hand2_2.description import (
  apply_hand2_torque_limits,
  hand2_firmware_torque_limits,
)
from wuji_mjlab.assets.robots.wuji_hand2_2.hand2_2_model import (
  get_hand2_2_spec,
  hand2_2_joint_dynamics,
)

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


# Visual mesh decimation: vertex clustering on a 1 mm grid takes the Menagerie
# meshes from ~360k to ~37k vertices (each link's merged visual stays far
# below the 65,535 vertices a viewer mesh can index). The arm's inertias are
# given explicitly and its collisions are primitives, so only visuals change.
UR5E_MESH_CELL = 0.001


def _cluster_obj(path: Path, cell: float) -> bytes:
  import trimesh

  mesh = trimesh.load(path, force="mesh")
  q = np.round(mesh.vertices / cell).astype(np.int64)
  _, first, inverse = np.unique(q, axis=0, return_index=True, return_inverse=True)
  faces = inverse.reshape(-1)[mesh.faces]
  keep = (
    (faces[:, 0] != faces[:, 1])
    & (faces[:, 1] != faces[:, 2])
    & (faces[:, 0] != faces[:, 2])
  )
  out = trimesh.Trimesh(mesh.vertices[first], faces[keep], process=True)
  return out.export(file_type="obj", include_normals=False).encode()


@lru_cache(maxsize=1)
def _mesh_assets(meshdir: str) -> dict[str, bytes]:
  """The UR5e meshes (decimated, UR5E_MESH_CELL) keyed as the spec loads them."""
  return {
    f"{meshdir}/{f.name}": _cluster_obj(f, UR5E_MESH_CELL)
    for f in sorted((UR5E_XML.parent / meshdir).glob("*.obj"))
  }


def _qmul(a, b) -> np.ndarray:
  out = np.empty(4)
  mujoco.mju_mulQuat(out, np.asarray(a, float), np.asarray(b, float))
  return out


def _rotate(v, q) -> np.ndarray:
  out = np.empty(3)
  mujoco.mju_rotVecQuat(out, np.asarray(v, float), np.asarray(q, float))
  return out


DEFAULT_SIDE = "left"


def _check_side(side: str) -> None:
  if side not in HAND2_SIDES:
    raise ValueError(f"hand side {side!r} not in {HAND2_SIDES}")


def _hand_spec(
  side: str = DEFAULT_SIDE, glove: bool = False, upstream_dynamics: bool = False
) -> mujoco.MjSpec:
  from wuji_mjlab.grasp_synth.synth import _get_spec

  _check_side(side)
  if glove:
    return get_hand2_2_spec(side)
  spec = get_hand2_model_spec(partial(_get_spec, wuji_hand2_xml_path(side)))
  spec.delete(spec.geom("jig_table_visual"))  # the calibration jig is not on the arm
  if upstream_dynamics:
    apply_hand2_torque_limits(spec, hand2_firmware_torque_limits(side))
    for name, (armature, damping, frictionloss) in hand2_2_joint_dynamics(side).items():
      joint = spec.joint(name)
      joint.armature, joint.frictionloss = armature, frictionloss
      coef = np.array(joint.damping, float)  # [linear, higher order terms]
      coef[0] = damping
      joint.damping = coef
  return spec


def _mount_in_hand(spec: mujoco.MjSpec, side: str) -> tuple[np.ndarray, np.ndarray]:
  """The mount's pose in the palm frame, from a WUJI Hand 2.2 spec."""
  mount = spec.body(f"{side}_mount")
  return np.asarray(mount.pos, float), np.asarray(mount.quat, float)


def palm_in_flange(
  side: str = DEFAULT_SIDE, mount: tuple | None = None
) -> tuple[np.ndarray, np.ndarray]:
  """The hand asset's frame (the right hand's palm) in the UR5e flange
  (attachment_site) frame: the mount face on the flange, flipped about x so
  that the mount's -z (towards the palm) is the flange's +z. ``mount``: the
  mount's (pos, quat) in the asset frame (default the older hand's)."""
  _check_side(side)
  mount_pos, mount_q = mount if mount is not None else HAND2_MOUNT_IN_ASSET[side]
  mount_q = np.asarray(mount_q, float)
  mount_q /= np.linalg.norm(mount_q)
  mount_q_inv = mount_q * np.array([1.0, -1.0, -1.0, -1.0])
  palm_in_mount = _rotate(-np.asarray(mount_pos, float), mount_q_inv)
  flip = np.array([0.0, 1.0, 0.0, 0.0])
  return _rotate(palm_in_mount, flip), _qmul(flip, mount_q_inv)


def _flange_as_prism(ur: mujoco.MjSpec, sides: int = 16) -> None:
  """The wrist_3 flange's collision cylinder as a convex 16-sided prism of
  the same size: mujoco_warp 3.11's cylinder-cylinder multi-contact
  narrowphase reads out of bounds (illegal memory access, the run dies) when
  it meets an object's cylinder (a syringe barrel); cylinder-mesh is fine."""
  for g in ur.geoms:
    if g.type == mujoco.mjtGeom.mjGEOM_CYLINDER and (g.contype or g.conaffinity):
      r, h = float(g.size[0]), float(g.size[1])
      a = np.linspace(0.0, 2.0 * np.pi, sides, endpoint=False)
      ring = np.stack((r * np.cos(a), r * np.sin(a)), -1)
      verts = np.concatenate(
        (np.c_[ring, np.full(sides, -h)], np.c_[ring, np.full(sides, h)])
      )
      name = f"{g.name or 'cylinder'}_prism_{id(g)}"
      ur.add_mesh(name=name, uservert=verts.ravel().tolist())
      g.type = mujoco.mjtGeom.mjGEOM_MESH
      g.meshname = name


def _rebase_arm_at_home(ur: mujoco.MjSpec) -> None:
  """Make UR5E_HOME the arm's reference pose (joint ``ref``) with the same
  kinematics: each arm link's frame is the one it has at home (turned about
  its joint axis through the joint's anchor). The model's initial state
  (qpos0, where a simulation starts before the reset events) then has the
  arm at home above the table instead of lying in it, which took 47-70
  contacts and up to ~370 constraints per world."""
  for name, angle in zip(UR5E_ARM_JOINTS, UR5E_HOME, strict=True):
    joint = ur.joint(name)
    body = joint.parent
    axis = np.asarray(joint.axis, float)
    axis /= np.linalg.norm(axis)
    turn = np.concatenate(([math.cos(angle / 2)], math.sin(angle / 2) * axis))
    anchor = np.asarray(joint.pos, float)
    q = np.asarray(body.quat, float)
    q /= np.linalg.norm(q)
    body.pos = np.asarray(body.pos, float) + _rotate(anchor - _rotate(anchor, turn), q)
    body.quat = _qmul(q, turn)
    joint.ref = float(joint.ref) + angle


def get_ur5e_hand2_spec(
  table: bool = True,
  side: str = DEFAULT_SIDE,
  glove: bool = False,
  upstream_dynamics: bool = False,
) -> mujoco.MjSpec:
  """UR5e with the Wuji Hand 2 (``side``) on its flange (hand names prefixed
  ``hand/``), keyframe ``home`` = ``UR5E_HOME`` with the hand at 0, and
  (``table``) the table under the hand; ``glove``, ``upstream_dynamics``: see
  the module docstring."""
  ur = mujoco.MjSpec.from_file(str(UR5E_XML))
  # Mesh bytes in the spec, so the meshes load wherever the spec is attached
  # (mjlab's scene, the mocap wrapper) and not only next to ur5e.xml.
  ur.assets = dict(_mesh_assets(ur.meshdir))
  if table:
    ur.worldbody.add_geom(
      name="table",
      type=mujoco.mjtGeom.mjGEOM_BOX,
      size=list(UR5E_TABLE_SIZE),
      pos=list(UR5E_TABLE_POS),
      rgba=[0.55, 0.4, 0.28, 1.0],
      # A hard table: its contact parameters win over the objects' soft ones
      # (priority), which otherwise let a resting spray sink ~4.5 mm.
      priority=1,
      solref=[0.01, 1.0],
      solimp=[0.95, 0.99, 0.001, 0.5, 2.0],
      # Rolling friction (condim 6, 2 mm): a spray lying on its side settles
      # instead of rolling off (moved > 5 cm in 2 s: 38 % -> 18 %).
      condim=6,
      friction=[1.0, 0.005, 0.002],
    )
  _flange_as_prism(ur)
  _rebase_arm_at_home(ur)
  for key in list(ur.keys):  # Menagerie's arm-only keyframe; ``home`` below
    ur.delete(key)
  site = ur.site("attachment_site")
  site_q = np.asarray(site.quat, float)
  site_q /= np.linalg.norm(site_q)
  hand = _hand_spec(side, glove, upstream_dynamics)
  pos, quat = palm_in_flange(side, _mount_in_hand(hand, side) if glove else None)
  frame = ur.body("wrist_3_link").add_frame(
    name="hand_mount",
    pos=np.asarray(site.pos, float) + _rotate(pos, site_q),
    quat=_qmul(site_q, quat),
  )
  ur.attach(hand, frame=frame, prefix=HAND_PREFIX)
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


def _entity_spec(
  table: bool = True,
  side: str = DEFAULT_SIDE,
  glove: bool = False,
  upstream_dynamics: bool = False,
) -> mujoco.MjSpec:
  spec = get_ur5e_hand2_spec(table, side, glove, upstream_dynamics)
  for key in list(spec.keys):  # the entity's init state is its keyframe
    spec.delete(key)
  return spec


def get_ur5e_hand2_cfg(
  table: bool = True,
  side: str = DEFAULT_SIDE,
  glove: bool = False,
  upstream_dynamics: bool = False,
):
  """mjlab EntityCfg of the UR5e with the Wuji Hand 2 (and ``table``): fixed
  base (mjlab wraps it in a mocap body), starting at ``UR5E_HOME`` with the
  hand open (all hand joints 0); the arm and hand keep their XML position
  actuators. ``glove``, ``upstream_dynamics``: see the module docstring."""
  from mjlab.actuator import XmlActuatorCfg
  from mjlab.entity import EntityArticulationInfoCfg, EntityCfg

  return EntityCfg(
    init_state=EntityCfg.InitialStateCfg(
      joint_pos={
        **dict(zip(UR5E_ARM_JOINTS, UR5E_HOME, strict=True)),
        r".*_finger\d_joint\d": 0.0,  # the hand (entity joint names drop "hand/")
      },
      joint_vel={".*": 0.0},
    ),
    spec_fn=partial(_entity_spec, table, side, glove, upstream_dynamics),
    articulation=EntityArticulationInfoCfg(
      actuators=(XmlActuatorCfg(target_names_expr=(".*",)),),
      soft_joint_pos_limit_factor=0.95,
    ),
  )
