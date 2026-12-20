# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Wuji Technology Co., Ltd.
"""Episode sets: the starting state and goal of every episode, fixed per
object and split (``train`` for methods to learn from, ``test`` to report).

Each episode: the robot's joints (the arm in a pre-grasp over the table, the
hand at its default shape), the object's pose on the table, the object's goal
pose (base frame) and a reference goal grasp. The goal grasp is a hint (a
grasp with which the arm reaches the goal pose and the press finger sits on
the articulated part), not part of the success criteria.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

ARRAYS = (
  "robot_q",  # [E, R] every robot joint (entity order, robot_joint_names)
  "object_pos_b",  # [E, 3] the object's root, base frame
  "object_quat_b",  # [E, 4] wxyz
  "goal_pos_b",  # [E, 3]
  "goal_quat_b",  # [E, 4]
  "grasp_index",  # [E] row of the grasp table
  # The reference grasp table (G rows):
  "grasp_object_pos",  # [G, 3] the object's pose in the palm frame
  "grasp_object_quat",  # [G, 4]
  "grasp_tip_points",  # [G, 5, 3] fingertip targets on their object bodies
  "grasp_tip_normals",  # [G, 5, 3] outward surface normals there
  "grasp_tip_body",  # [G, 5] index into tip_body_names
  "grasp_joint_q",  # [G, 20] finger joint goals (entity order)
)


@dataclass
class EpisodeMeta:
  version: str
  object_name: str
  split: str
  seed: int
  robot_joint_names: list[str]
  tip_body_names: list[str]
  # The articulation: joint names, rest and pressed positions.
  press_joints: list[str]
  press_rest: float
  press_pressed: float
  press_finger: int
  source: dict = field(default_factory=dict)  # how it was generated


@dataclass
class EpisodeSet:
  meta: EpisodeMeta
  arrays: dict[str, np.ndarray]

  def __len__(self) -> int:
    return int(self.arrays["robot_q"].shape[0])

  def save(self, path: str | Path) -> None:
    missing = set(ARRAYS) - set(self.arrays)
    if missing:
      raise ValueError(f"episode set: missing arrays {sorted(missing)}")
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
      path, meta=np.array(json.dumps(asdict(self.meta))), **self.arrays
    )

  @classmethod
  def load(cls, path: str | Path) -> EpisodeSet:
    with np.load(path, allow_pickle=False) as z:
      meta = EpisodeMeta(**json.loads(str(z["meta"])))
      arrays = {k: z[k] for k in ARRAYS}
    return cls(meta, arrays)
