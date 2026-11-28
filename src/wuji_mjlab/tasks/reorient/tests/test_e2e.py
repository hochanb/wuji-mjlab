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
