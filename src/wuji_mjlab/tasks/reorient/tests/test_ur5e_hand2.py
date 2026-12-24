# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Wuji Technology Co., Ltd.

from __future__ import annotations

import mujoco
import numpy as np
import pytest
from wuji_mjlab.assets.robots.ur5e.ur5e_hand2 import (
  HAND_PREFIX,
  UR5E_ARM_JOINTS,
  UR5E_HOME,
  get_ur5e_hand2_spec,
)


def _home(side: str = "left"):
  model = get_ur5e_hand2_spec(side=side).compile()
  data = mujoco.MjData(model)
  mujoco.mj_resetDataKeyframe(model, data, model.key("home").id)
  mujoco.mj_forward(model, data)
  return model, data


def test_arm_and_hand_joints():
  model, _ = _home()
  names = [model.joint(j).name for j in range(model.njnt)]
  assert names[:6] == list(UR5E_ARM_JOINTS)
  assert sum(n.startswith(HAND_PREFIX) for n in names) == 20
  assert model.nu == 26


def test_home_keyframe_is_the_default_pose():
  model, data = _home()
  arm = [data.qpos[model.jnt_qposadr[model.joint(n).id]] for n in UR5E_ARM_JOINTS]
  np.testing.assert_allclose(arm, UR5E_HOME)
  assert np.all(data.qpos[6:] == 0.0)


@pytest.mark.parametrize("side", ("left", "right"))
def test_mount_face_on_the_flange(side):
  model, data = _home(side)
  flange = model.site("attachment_site").id
  mount = model.body(f"{HAND_PREFIX}{side[0]}_mount").id
  np.testing.assert_allclose(data.xpos[mount], data.site_xpos[flange], atol=1e-6)
  flange_z = data.site_xmat[flange].reshape(3, 3)[:, 2]
  mount_z = data.xmat[mount].reshape(3, 3)[:, 2]
  assert flange_z @ mount_z < -0.999  # the mount face against the flange
  palm = model.body(f"{HAND_PREFIX}{side}_palm_link").id
  assert (data.xpos[palm] - data.site_xpos[flange]) @ flange_z > 0.02  # hand outwards


def test_left_hand_mirrors_the_right():
  """The left hand on the flange: the right one reflected across the
  flange's y = 0 plane (the same finger joint positions)."""
  pos = {}
  for side in ("left", "right"):
    model, data = _home(side)
    rng = np.random.default_rng(0)
    for j in range(6, model.njnt):
      data.qpos[model.jnt_qposadr[j]] = rng.uniform(*model.jnt_range[j])
    mujoco.mj_forward(model, data)
    flange = model.site("attachment_site").id
    rot = data.site_xmat[flange].reshape(3, 3)
    hand = [b for b in range(model.nbody) if model.body(b).name.startswith(HAND_PREFIX)]
    pos[side] = (data.xpos[hand] - data.site_xpos[flange]) @ rot
  np.testing.assert_allclose(pos["left"], pos["right"] * [1.0, -1.0, 1.0], atol=1e-9)
