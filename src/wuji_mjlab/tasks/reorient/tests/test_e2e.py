# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Wuji Technology Co., Ltd.

from __future__ import annotations

import wuji_mjlab.tasks  # noqa: F401
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg
from wuji_mjlab.tasks.reorient.config.wuji_hand2.e2e import (
  EXPERIMENT_NAME,
  TASK,
  build_e2e_env_cfg,
)
from wuji_mjlab.tasks.reorient.config.wuji_hand2.grasp_stage import (
  EXAMPLE_TRAINING,
  build_stage_env_cfg,
)
from wuji_mjlab.tasks.reorient.grasp_stage.schema import load_training


def test_e2e_task_is_registered():
  assert load_rl_cfg(TASK).experiment_name == EXPERIMENT_NAME
  assert "object" in load_env_cfg(TASK).scene.entities


def test_e2e_env_starts_from_the_grasp_stage_env():
  training = load_training(EXAMPLE_TRAINING)
  e2e, base = build_e2e_env_cfg(training, 0), build_stage_env_cfg(training, 0)
  for group in ("policy", "critic"):
    assert list(e2e.observations[group].terms) == list(base.observations[group].terms)
  assert set(e2e.rewards) >= set(base.rewards)


def test_cone_goal_orientations_stay_in_their_limits():
  import numpy as np
  import torch
  from mjlab.utils.lab_api.math import quat_apply, quat_inv, quat_mul
  from wuji_mjlab.tasks.reorient.e2e.mdp import _cone_quat

  q = _cone_quat(20000, np.radians(45), np.radians(60), "cpu")
  x = quat_apply(q, torch.tensor([[1.0, 0.0, 0.0]]).expand(len(q), 3))
  assert torch.rad2deg(torch.acos(x[:, 0].clamp(-1, 1))).max() <= 45.01
  # The twist about the local x axis, left after the shortest swing x -> x'.
  axis = torch.cross(torch.tensor([[1.0, 0.0, 0.0]]).expand_as(x), x, dim=-1)
  s = axis.norm(dim=-1, keepdim=True).clamp_min(1e-9)
  a = torch.atan2(s[:, 0], x[:, 0])
  swing = torch.cat(
    (torch.cos(a / 2)[:, None], torch.sin(a / 2)[:, None] * axis / s), -1
  )
  tw = quat_mul(quat_inv(swing), q)
  assert torch.rad2deg(2 * torch.atan2(tw[:, 1], tw[:, 0])).abs().max() <= 60.01


def test_e2e_ur5e_env_cfg_builds_for_both_objects():
  from wuji_mjlab.tasks.reorient.config.wuji_hand2.e2e_ur5e import (
    OBJECTS,
    build_e2e_ur5e_env_cfg,
  )

  for name in OBJECTS:
    cfg = build_e2e_ur5e_env_cfg(name, num_envs=2)
    assert set(cfg.scene.entities) == {"robot", "object"}
    assert cfg.commands["object_goal"].compound == name
