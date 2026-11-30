# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Wuji Technology Co., Ltd.

from __future__ import annotations

import mujoco
import numpy as np
from wuji_mjlab.assets.objects.inhand_object.compound_objects import (
  ARTICULATIONS,
  _parts_com,
  articulated_body,
  compound_spec,
  spray_parts,
)


def test_spray_pd_trigger_on_a_slide():
  model = compound_spec("spray_pd").compile()
  assert [model.body(i).name for i in range(1, model.nbody)] == ["cube", "cube_trigger"]
  joint = model.joint("cube_trigger_joint")
  (spec,) = ARTICULATIONS["spray_pd"]
  np.testing.assert_allclose(joint.range, spec.range)
  assert joint.type == mujoco.mjtJoint.mjJNT_SLIDE
  # Same geometry and mass as the rigid spray.
  rigid = compound_spec("spray").compile()
  np.testing.assert_allclose(sum(model.body_mass), sum(rigid.body_mass))


def test_spray_pd_trigger_stays_within_its_stops():
  spec = compound_spec("spray_pd")
  spec.option.timestep = 0.01  # the training timestep
  model = spec.compile()
  model.opt.gravity[:] = 0.0
  free = model.joint("cube_freejoint")
  trigger = model.joint("cube_trigger_joint")
  body = model.body("cube_trigger").id
  lower = ARTICULATIONS["spray_pd"][0].range[0]
  for force, expect in ((0.0, 0.0), (20.0, lower)):
    data = mujoco.MjData(model)
    for _ in range(300):
      data.qpos[free.qposadr[0] : free.qposadr[0] + 7] = (0, 0, 0, 1, 0, 0, 0)
      data.qvel[free.dofadr[0] : free.dofadr[0] + 6] = 0.0
      data.xfrc_applied[body] = (0, 0, -force, 0, 0, 0)
      mujoco.mj_step(model, data)
    assert abs(data.qpos[trigger.qposadr[0]] - expect) < 0.0005


def test_points_on_the_trigger_ride_on_it():
  body, trigger = spray_parts()
  com = _parts_com([body, trigger])  # the points in the env body frame
  top = np.asarray(trigger.pos) + (0.0, 0.0, trigger.size[1]) - com
  side = np.asarray(body.pos) + (body.size[0], 0.0, 0.0) - com
  assert articulated_body("spray_pd", top) == "cube_trigger"
  assert articulated_body("spray_pd", side) == "cube"
  assert articulated_body("spray", top) == "cube"  # rigid: everything on the root


def _hold_and_push(name, joint_name, body, force, steps=300, gravity=(0.0, 0.0, 0.0)):
  """The object held still (free joint reset each step) at the training
  timestep, ``force`` (world, on ``body``) applied: the joint's final position."""
  spec = compound_spec(name)
  spec.option.timestep = 0.01
  model = spec.compile()
  model.opt.gravity[:] = gravity
  free = model.joint("cube_freejoint")
  joint = model.joint(joint_name)
  data = mujoco.MjData(model)
  for _ in range(steps):
    data.qpos[free.qposadr[0] : free.qposadr[0] + 7] = (0, 0, 0, 1, 0, 0, 0)
    data.qvel[free.dofadr[0] : free.dofadr[0] + 6] = 0.0
    data.xfrc_applied[model.body(body).id, :3] = force
    mujoco.mj_step(model, data)
  return data, float(data.qpos[joint.qposadr[0]])


def test_remocon_keys_press_and_spring_back():
  for name, joint, body in (
    ("remocon_pd", "cube_key_r1c1_joint", "cube_key_r1c1"),
    ("remocon_pd", "cube_power_joint", "cube_power"),
  ):
    lower = compound_spec(name).compile().joint(joint).range[0]
    _, rest = _hold_and_push(name, joint, body, (0.0, 0.0, 0.0))
    _, pressed = _hold_and_push(name, joint, body, (0.0, 0.0, -10.0))
    assert abs(rest) < 0.0002, (name, joint, rest)
    assert abs(pressed - lower) < 0.0003, (name, joint, pressed)
  assert len(ARTICULATIONS["remocon_pd"]) == 13


def test_cutter_slider_stays_where_pushed():
  name, joint = "cutter_pd", "cube_slider_joint"
  travel = ARTICULATIONS[name][0].range[1]
  _, out = _hold_and_push(name, joint, "cube_slider", (20.0, 0.0, 0.0))
  assert abs(out - travel) < 0.0005
  # Blade pointing down (gravity along +x): friction holds it retracted.
  _, hang = _hold_and_push(
    name, joint, "cube_slider", (0.0, 0.0, 0.0), gravity=(9.81, 0, 0)
  )
  assert abs(hang) < 0.0005
  # A short push moves it part way; it stays there once released.
  spec = compound_spec(name)
  spec.option.timestep = 0.01
  model = spec.compile()
  model.opt.gravity[:] = 0.0
  free, slide = model.joint("cube_freejoint"), model.joint(joint)
  data = mujoco.MjData(model)
  for k in range(200):
    data.qpos[free.qposadr[0] : free.qposadr[0] + 7] = (0, 0, 0, 1, 0, 0, 0)
    data.qvel[free.dofadr[0] : free.dofadr[0] + 6] = 0.0
    data.xfrc_applied[model.body("cube_slider").id, 0] = 2.0 if k < 5 else 0.0
    mujoco.mj_step(model, data)
  q = float(data.qpos[slide.qposadr[0]])
  assert 0.005 < q < travel - 0.005, q
  assert abs(float(data.qvel[slide.dofadr[0]])) < 1e-3


def test_flashlight_rocker_flips_and_stays():
  spec = compound_spec("flashlight_pd")
  spec.option.timestep = 0.01
  model = spec.compile()
  model.opt.gravity[:] = 0.0
  free, rocker = model.joint("cube_freejoint"), model.joint("cube_switch_joint")
  body = model.body("cube_switch").id
  geom = model.geom("cube_3").id
  on = rocker.range[1]
  data = mujoco.MjData(model)

  def run(end, force, steps):
    """Press the rocker's top face at its front (+1) / back (-1) end."""
    for _ in range(steps):
      data.qpos[free.qposadr[0] : free.qposadr[0] + 7] = (0, 0, 0, 1, 0, 0, 0)
      data.qvel[free.dofadr[0] : free.dofadr[0] + 6] = 0.0
      mujoco.mj_forward(model, data)
      half = model.geom_size[geom]
      R = data.geom_xmat[geom].reshape(3, 3)
      point = data.geom_xpos[geom] + R @ (end * 0.9 * half[0], 0.0, half[2])
      data.qfrc_applied[:] = 0.0
      mujoco.mj_applyFT(
        model, data, (0, 0, -force), (0, 0, 0), point, body, data.qfrc_applied
      )
      mujoco.mj_step(model, data)
    return float(data.qpos[rocker.qposadr[0]])

  assert abs(run(1, 0.0, 100)) < 1e-3  # stays off
  # A light touch does not flip it (dry friction in MuJoCo creeps a little).
  assert abs(run(1, 0.5, 100)) < 0.1 * on
  assert abs(run(1, 5.0, 100) - on) < 0.01  # pressed over to on
  assert abs(run(1, 0.0, 100) - on) < 0.01  # stays on
  assert abs(run(-1, 5.0, 100)) < 0.01  # back end: off again


def test_tong_squeezes_shut_and_springs_open():
  (joint,) = ARTICULATIONS["tong_pd"]
  assert joint.kind == "hinge" and joint.rest == 0.0
  model = compound_spec("tong_pd").compile()
  assert [model.body(i).name for i in range(1, model.nbody)] == ["cube", "cube_arm"]
  rigid = compound_spec("tong").compile()
  np.testing.assert_allclose(sum(model.body_mass), sum(rigid.body_mass))
  # The base held fixed: the spring keeps the arm open against 1 N at its
  # COM (partly), 3 N squeezes it shut against the stop.
  spec = compound_spec("tong_pd")
  spec.option.timestep = 0.01
  spec.delete(spec.joint("cube_freejoint"))
  model = spec.compile()
  model.opt.gravity[:] = 0.0
  hinge, arm = model.joint("cube_arm_joint"), model.body("cube_arm").id

  def angle(force: float) -> float:
    data = mujoco.MjData(model)
    for _ in range(500):
      data.xfrc_applied[arm, :3] = (0.0, 0.0, -force)
      mujoco.mj_step(model, data)
    return float(data.qpos[hinge.qposadr[0]])

  assert abs(angle(0.0)) < 0.001
  assert 0.01 < angle(1.0) < joint.range[1] / 2
  assert abs(angle(3.0) - joint.range[1]) < 0.002


def test_syringe_plunger_pushes_in_and_springs_back():
  name, joint, body = "syringe_pd", "cube_plunger_joint", "cube_plunger"
  (spec,) = ARTICULATIONS[name]
  model = compound_spec(name).compile()
  assert [model.body(i).name for i in range(1, model.nbody)] == ["cube", "cube_plunger"]
  rigid = compound_spec("syringe").compile()
  np.testing.assert_allclose(sum(model.body_mass), sum(rigid.body_mass))
  _, rest = _hold_and_push(name, joint, body, (0.0, 0.0, 0.0))
  _, half = _hold_and_push(name, joint, body, (2.0, 0.0, 0.0))
  _, pushed = _hold_and_push(name, joint, body, (10.0, 0.0, 0.0))
  assert abs(rest) < 0.0005
  assert spec.range[0] + 0.005 < half < -0.005
  assert abs(pushed - spec.range[0]) < 0.0005
