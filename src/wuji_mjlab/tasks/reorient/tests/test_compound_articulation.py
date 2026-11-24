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
