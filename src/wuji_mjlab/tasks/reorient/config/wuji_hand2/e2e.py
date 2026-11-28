# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Wuji Technology Co., Ltd.
"""Wuji Hand 2 e2e env.

Starts from the grasp-stage env of a training file's stage
(``grasp_stage.build_stage_env_cfg``: object, initial and goal grasps, the
50 Hz position-goal recipe) and applies the e2e changes on top in
``build_e2e_env_cfg``. Training files are the grasp stage's
(``grasp_stage.schema``); ``scripts/train/train_stages.py --task e2e`` trains
it through the stages, logging under ``logs/rsl_rl/wuji_e2e_hand2``.
"""

from __future__ import annotations

from wuji_mjlab.tasks.reorient.grasp_stage.schema import TrainingSpec, load_training

from .grasp_stage import EXAMPLE_TRAINING, build_stage_env_cfg

TASK = "WujiHand2_E2E_50Hz"
EXPERIMENT_NAME = "wuji_e2e_hand2"


def build_e2e_env_cfg(
  training: TrainingSpec,
  stage_index: int,
  play: bool = False,
  wrist: bool = False,
  glove: bool = False,
):
  """Env cfg for one stage of ``training``: the grasp-stage env, then the e2e
  observations, rewards, terminations and events (none changed yet)."""
  cfg = build_stage_env_cfg(training, stage_index, play=play, wrist=wrist, glove=glove)
  return cfg


def example_e2e_env_cfg(play: bool = False):
  """Stage 0 of the bundled example training (for the task registry)."""
  return build_e2e_env_cfg(load_training(EXAMPLE_TRAINING), 0, play=play)
