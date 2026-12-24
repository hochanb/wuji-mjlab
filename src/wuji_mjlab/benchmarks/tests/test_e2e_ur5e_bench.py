# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Wuji Technology Co., Ltd.

from __future__ import annotations

import ast
from pathlib import Path

import numpy as np
import pytest
import torch
from wuji_mjlab.benchmarks.e2e_ur5e import spec
from wuji_mjlab.benchmarks.e2e_ur5e.episodes import ARRAYS, EpisodeSet

BENCH = Path(spec.__file__).parent
# The benchmark may use mjlab and the assets, never a training pipeline.
FORBIDDEN = ("wuji_mjlab.tasks", "wuji_mjlab.rl", "rsl_rl")


@pytest.mark.parametrize("path", sorted(BENCH.glob("*.py")), ids=lambda p: p.name)
def test_benchmark_imports_no_training_code(path):
  for node in ast.walk(ast.parse(path.read_text())):
    names = []
    if isinstance(node, ast.Import):
      names = [a.name for a in node.names]
    elif isinstance(node, ast.ImportFrom) and node.module:
      names = [node.module]
    for n in names:
      assert not n.startswith(FORBIDDEN), f"{path.name} imports {n}"


@pytest.mark.parametrize("side", spec.SIDES)
@pytest.mark.parametrize("obj", spec.OBJECTS)
@pytest.mark.parametrize("split", ("train", "test"))
def test_episode_sets(obj, split, side):
  eps = EpisodeSet.load(spec.episodes_path(obj, split, side))
  assert spec.episodes_side(eps.meta.robot_joint_names) == side
  m, a = eps.meta, eps.arrays
  assert (m.version, m.object_name, m.split) == (spec.VERSION, obj, split)
  assert set(a) == set(ARRAYS)
  e, g = len(eps), a["grasp_object_pos"].shape[0]
  assert a["robot_q"].shape == (e, len(m.robot_joint_names))
  assert a["goal_pos_b"].shape == (e, 3) and a["goal_quat_b"].shape == (e, 4)
  assert 0 <= a["grasp_index"].min() and a["grasp_index"].max() < g
  assert a["grasp_tip_body"].max() < len(m.tip_body_names)
  np.testing.assert_allclose(np.linalg.norm(a["goal_quat_b"], axis=-1), 1.0, atol=1e-5)
  np.testing.assert_allclose(
    np.linalg.norm(a["object_quat_b"], axis=-1), 1.0, atol=1e-5
  )


@pytest.mark.slow
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_hold_policy_runs_and_fails():
  from wuji_mjlab.benchmarks.e2e_ur5e.evaluate import HoldPolicy, evaluate

  r = evaluate(HoldPolicy(), "stapler_pd", max_episodes=4)
  s = r["summary"]
  assert s["episodes"] == 4 and s["success_rate"] == 0.0 and s["lift_rate"] == 0.0
  assert s["end"]["time_out"] == 1.0
  assert {"success", "final_pos_error", "end"} <= set(r["episodes"][0])
