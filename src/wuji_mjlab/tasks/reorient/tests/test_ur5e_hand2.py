# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Wuji Technology Co., Ltd.

from __future__ import annotations

import mujoco
import numpy as np
from wuji_mjlab.assets.robots.ur5e.ur5e_hand2 import (
  HAND_PREFIX,
  UR5E_ARM_JOINTS,
  UR5E_HOME,
  get_ur5e_hand2_spec,
)


def _home():
  model = get_ur5e_hand2_spec().compile()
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


def test_mount_face_on_the_flange():
  model, data = _home()
  flange = model.site("attachment_site").id
  mount = model.body(f"{HAND_PREFIX}r_mount").id
  np.testing.assert_allclose(data.xpos[mount], data.site_xpos[flange], atol=1e-6)
  flange_z = data.site_xmat[flange].reshape(3, 3)[:, 2]
  mount_z = data.xmat[mount].reshape(3, 3)[:, 2]
  assert flange_z @ mount_z < -0.999  # the mount face against the flange
  palm = model.body(f"{HAND_PREFIX}right_palm_link").id
  assert (data.xpos[palm] - data.site_xpos[flange]) @ flange_z > 0.02  # hand outwards
