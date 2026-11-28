"""Show the Wuji Hand 2 on the UR5e in a viser viewer (127.0.0.1 only).

Starts at the ``home`` keyframe (``UR5E_HOME``). Drag the gizmo on the palm
to move the hand: damped least-squares IK on the six arm joints follows its
position and orientation; the arm joint sliders move single joints.
Kinematics only, no simulation.

``--grasp <pool.npz> --object <compound>`` puts the hand in the pool's first
grasp (``joint_pos``, ``object_pose`` in the palm frame as the grasp
synthesizer writes them) and draws the object there, carried with the hand.

Usage (from the repo root):
  pixi run python src/tools/view_ur5e_hand2.py [--port 8082]
      [--grasp tmp/spray_goal_pool.npz --object spray]
"""

from __future__ import annotations

import argparse
import sys
import threading
import time
from pathlib import Path

import mujoco
import numpy as np
import viser
from wuji_mjlab.assets.robots.ur5e.ur5e_hand2 import (
  HAND_PREFIX,
  UR5E_ARM_JOINTS,
  get_ur5e_hand2_spec,
)

PALM = f"{HAND_PREFIX}right_palm_link"


def _quat_mul(a, b) -> np.ndarray:
  out = np.empty(4)
  mujoco.mju_mulQuat(out, np.asarray(a, float), np.asarray(b, float))
  return out


def _rotate(v, q) -> np.ndarray:
  out = np.empty(3)
  mujoco.mju_rotVecQuat(out, np.asarray(v, float), np.asarray(q, float))
  return out


def _mesh(model: mujoco.MjModel, geom: int):
  m = model.geom_dataid[geom]
  va, vn = model.mesh_vertadr[m], model.mesh_vertnum[m]
  fa, fn = model.mesh_faceadr[m], model.mesh_facenum[m]
  return model.mesh_vert[va : va + vn], model.mesh_face[fa : fa + fn]


def _rgba(model: mujoco.MjModel, geom: int):
  mat = model.geom_matid[geom]
  return model.geom_rgba[geom] if mat < 0 else model.mat_rgba[mat]


class ArmIK:
  """Damped least-squares IK of a body's pose over the arm joints."""

  def __init__(self, model, data, body: str, joints, damping: float = 0.05):
    self.m, self.d, self.body = model, data, model.body(body).id
    ids = [model.joint(n).id for n in joints]
    self.qadr = np.array([model.jnt_qposadr[j] for j in ids])
    self.dadr = np.array([model.jnt_dofadr[j] for j in ids])
    self.lo = np.array(
      [model.jnt_range[j][0] if model.jnt_limited[j] else -np.inf for j in ids]
    )
    self.hi = np.array(
      [model.jnt_range[j][1] if model.jnt_limited[j] else np.inf for j in ids]
    )
    self.damping = damping

  def solve(self, pos, quat, iters: int = 60) -> float:
    """Move the arm joints towards the body pose (pos, wxyz quat); returns
    the remaining position error [m]."""
    m, d, b = self.m, self.d, self.body
    jacp, jacr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
    err = np.inf
    for _ in range(iters):
      mujoco.mj_kinematics(m, d)
      mujoco.mj_comPos(m, d)
      e_pos = np.asarray(pos) - d.xpos[b]
      e_rot_local = np.empty(3)
      mujoco.mju_subQuat(e_rot_local, np.asarray(quat, float), d.xquat[b])
      e_rot = d.xmat[b].reshape(3, 3) @ e_rot_local
      err = float(np.linalg.norm(e_pos))
      if err < 1e-4 and np.linalg.norm(e_rot) < 1e-3:
        break
      mujoco.mj_jacBody(m, d, jacp, jacr, b)
      jac = np.vstack((jacp, jacr))[:, self.dadr]
      e = np.concatenate((e_pos, e_rot))
      dq = jac.T @ np.linalg.solve(jac @ jac.T + self.damping**2 * np.eye(6), e)
      dq = np.clip(dq, -0.2, 0.2)
      d.qpos[self.qadr] = np.clip(d.qpos[self.qadr] + dq, self.lo, self.hi)
    mujoco.mj_kinematics(m, d)
    return err


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
  parser.add_argument("--port", type=int, default=8082)
  parser.add_argument("--grasp", type=Path, default=None, help="grasp pool .npz")
  parser.add_argument("--object", default=None, help="compound object of --grasp")
  args = parser.parse_args()

  model = get_ur5e_hand2_spec().compile()
  data = mujoco.MjData(model)
  mujoco.mj_resetDataKeyframe(model, data, model.key("home").id)
  palm = model.body(PALM).id

  obj_model, obj_geoms, obj_pose, obj_colors = None, [], None, {}
  if args.grasp is not None:
    sys.path.insert(0, str(Path(__file__).parent / "dexonomy"))
    import view_grasp_synth
    from wuji_mjlab.assets.objects.inhand_object.compound_objects import (
      COMPOUND_OBJECTS,
    )
    from wuji_mjlab.grasp_synth import GraspObject, GraspSynthCfg
    from wuji_mjlab.tasks.reorient.grasp_stage.schema import hand_joint_limits

    pool = np.load(args.grasp)
    names, _, _ = hand_joint_limits("wuji_hand2_right")
    for name, q in zip(names, pool["joint_pos"][0], strict=True):
      data.qpos[model.jnt_qposadr[model.joint(HAND_PREFIX + name).id]] = q
    obj_pose = np.asarray(pool["object_pose"][0], float)
    # The object's geoms in its body frame, from the synthesizer's model
    # (the frame the pool's object poses are in).
    obj_model = view_grasp_synth._cpu_model(
      GraspObject.from_compound(args.object), GraspSynthCfg()
    )
    body = obj_model.body("object").id
    obj_geoms = [
      g
      for g in range(obj_model.ngeom)
      if obj_model.geom_bodyid[g] == body
      and obj_model.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH
    ]
    parts = COMPOUND_OBJECTS[args.object]()
    for g in obj_geoms:
      k = obj_model.geom(g).name.rsplit("part", 1)[-1]
      obj_colors[g] = (
        parts[int(k)].rgba
        if k.isdigit() and int(k) < len(parts)
        else (0.8, 0.5, 0.2, 1.0)
      )

  server = viser.ViserServer(host="127.0.0.1", port=args.port)
  server.scene.set_up_direction("+z")
  server.scene.add_grid("/grid", width=2.0, height=2.0, cell_size=0.1)
  # Visual meshes only (collision geoms are capsules / convex hulls).
  geoms = [
    g
    for g in range(model.ngeom)
    if model.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH
    and not (model.geom_contype[g] or model.geom_conaffinity[g])
  ]
  if "table" in [model.geom(g).name for g in range(model.ngeom)]:
    table = model.geom("table")
    server.scene.add_box(
      "/table",
      color=tuple(int(c * 255) for c in table.rgba[:3]),
      dimensions=tuple(2 * table.size),
      position=tuple(table.pos),
    )
  handles = {}
  for g in geoms:
    verts, faces = _mesh(model, g)
    handles[g] = server.scene.add_mesh_simple(
      f"/robot/geom{g}",
      verts,
      faces,
      color=tuple(int(c * 255) for c in _rgba(model, g)[:3]),
    )
  obj_handles = {}
  for g in obj_geoms:
    verts, faces = _mesh(obj_model, g)
    obj_handles[g] = server.scene.add_mesh_simple(
      f"/object/geom{g}",
      verts,
      faces,
      color=tuple(int(c * 255) for c in obj_colors[g][:3]),
    )

  # GUI callbacks run on viser's threads: they change qpos / the IK target
  # under the lock; the loop below recomputes and redraws.
  lock = threading.RLock()
  state = {"dirty": True, "ik": None, "sync": False}
  ik = ArmIK(model, data, PALM, UR5E_ARM_JOINTS)
  mujoco.mj_kinematics(model, data)
  gizmo = server.scene.add_transform_controls(
    "/palm_target",
    scale=0.15,
    position=data.xpos[palm].copy(),
    wxyz=data.xquat[palm].copy(),
  )
  status = server.gui.add_markdown("")

  sliders = {}
  for name in UR5E_ARM_JOINTS:
    j = model.joint(name).id
    adr = model.jnt_qposadr[j]
    lo, hi = model.jnt_range[j] if model.jnt_limited[j] else (-np.pi, np.pi)
    slider = server.gui.add_slider(
      name, min=float(lo), max=float(hi), step=0.01, initial_value=float(data.qpos[adr])
    )

    def on_slider(_, adr=adr, slider=slider) -> None:
      with lock:
        if state["sync"]:
          return
        data.qpos[adr] = slider.value
        state["dirty"] = True
        state["move_gizmo"] = True

    slider.on_update(on_slider)
    sliders[adr] = slider

  @gizmo.on_update
  def _(_) -> None:
    with lock:
      state["ik"] = (np.array(gizmo.position), np.array(gizmo.wxyz))

  def draw() -> None:
    mujoco.mj_kinematics(model, data)
    for g, handle in handles.items():
      quat = np.empty(4)
      mujoco.mju_mat2Quat(quat, data.geom_xmat[g])
      handle.wxyz = quat
      handle.position = data.geom_xpos[g]
    if obj_handles:
      oq = _quat_mul(data.xquat[palm], obj_pose[3:])
      op = data.xpos[palm] + _rotate(obj_pose[:3], data.xquat[palm])
      for g, handle in obj_handles.items():
        handle.wxyz = _quat_mul(oq, obj_model.geom_quat[g])
        handle.position = op + _rotate(obj_model.geom_pos[g], oq)

  server.gui.add_markdown(
    f"UR5e (MuJoCo Menagerie) + Wuji Hand 2; {model.nu} actuators, "
    f"{float(sum(model.body_mass)):.1f} kg. Drag the gizmo to move the palm (IK)."
  )
  print(f"viser: http://127.0.0.1:{args.port}", flush=True)
  while True:
    with lock:
      if state["ik"] is not None:
        pos, quat = state["ik"]
        state["ik"] = None
        err = ik.solve(pos, quat)
        status.content = f"IK position error {err * 1000:.1f} mm"
        state["sync"] = True  # sliders follow the IK, without their callbacks
        for adr, slider in sliders.items():
          slider.value = float(data.qpos[adr])
        state["sync"] = False
        state["dirty"] = True
      if state.pop("move_gizmo", False):
        mujoco.mj_kinematics(model, data)
        gizmo.position = data.xpos[palm].copy()
        gizmo.wxyz = data.xquat[palm].copy()
      if state["dirty"]:
        state["dirty"] = False
        draw()
    time.sleep(1.0 / 30.0)


if __name__ == "__main__":
  main()
