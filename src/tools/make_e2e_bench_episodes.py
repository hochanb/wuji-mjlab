# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Wuji Technology Co., Ltd.
"""Generate the E2E UR5e benchmark's episode sets (wuji_mjlab.benchmarks.
e2e_ur5e) from the e2e training env's pre-grasp resets: the arm in a
reachable pre-grasp (IK table), the object resting on the table, a goal pose
the arm reaches with the object's goal grasp (IK table), that goal grasp as
the reference.

Run once per benchmark version; the benchmark itself only reads the files.

  python src/tools/make_e2e_bench_episodes.py [--side left|right] \\
      [--objects stapler_pd ...] [--train 2048] [--test 256]

The side's sets come from its training files (e2e_ur5e_<object>_pregrasp_full_noglove
.yaml for the left hand, ..._right.yaml for the right).
"""

from __future__ import annotations

import argparse
import subprocess
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[2]
TRAININGS = REPO / "src/wuji_mjlab/assets/grasp_stage/trainings"
SHORT = {
  "stapler_pd": "stapler",
  "spray_pd": "spray",
  "cutter_pd": "cutter",
  "tong_pd": "tong",
  "syringe_pd": "syringe",
}
SEEDS = {"train": 0, "test": 1}


def generate(object_name: str, split: str, count: int, device: str, side: str):
  import wuji_mjlab.tasks  # noqa: F401
  from mjlab.envs import ManagerBasedRlEnv
  from wuji_mjlab.assets.objects.inhand_object.compound_objects import ARTICULATIONS
  from wuji_mjlab.benchmarks.e2e_ur5e import spec
  from wuji_mjlab.benchmarks.e2e_ur5e.episodes import EpisodeMeta, EpisodeSet
  from wuji_mjlab.tasks.reorient.config.wuji_hand2 import e2e_ur5e as E
  from wuji_mjlab.tasks.reorient.grasp_stage.schema import load_training

  # The benchmark's hand is the older Hand 2 (spec): its left sets are the
  # _noglove training files'.
  suffix = "_noglove" if side == "left" else f"_{side}"
  yaml = TRAININGS / f"e2e_ur5e_{SHORT[object_name]}_pregrasp_full{suffix}.yaml"
  training = load_training(str(yaml))
  cfg = E.build_e2e_ur5e_pregrasp_stage_env_cfg(training, 0, play=True, glove=False)
  cfg.scene.num_envs = count
  cfg.seed = SEEDS[split]
  cfg.sim.njmax = spec.NJMAX
  env = ManagerBasedRlEnv(cfg=cfg, device=device)
  try:
    env.reset()
    cmd = env.command_manager.get_term("object_goal")
    robot, obj = env.scene["robot"], env.scene["object"]
    pos_b, quat_b = cmd.object_pose_b()
    np_ = lambda t: t.detach().cpu().numpy()  # noqa: E731
    tip_body = np_(cmd._g_tip_body)  # object body ids [G, 5]
    used = sorted(set(tip_body.ravel().tolist()))
    names = [obj.body_names[i] for i in used]
    remap = {b: k for k, b in enumerate(used)}
    joints = ARTICULATIONS[object_name]
    press_ids = obj.find_joints("|".join(f"cube_{j.name}_joint" for j in joints))[0]
    arrays = {
      "robot_q": np_(robot.data.joint_pos).astype(np.float32),
      "object_pos_b": np_(pos_b).astype(np.float32),
      "object_quat_b": np_(quat_b).astype(np.float32),
      "goal_pos_b": np_(cmd.goal_pos_b).astype(np.float32),
      "goal_quat_b": np_(cmd.goal_quat_b).astype(np.float32),
      "grasp_index": np_(cmd.grasp_index).astype(np.int32),
      "grasp_object_pos": np_(cmd._g_obj_pos).astype(np.float32),
      "grasp_object_quat": np_(cmd._g_obj_quat).astype(np.float32),
      "grasp_tip_points": np_(cmd._g_tip_pts).astype(np.float32),
      "grasp_tip_normals": np_(cmd._g_tip_nrm).astype(np.float32),
      "grasp_tip_body": np.vectorize(remap.get)(tip_body).astype(np.int32),
      "grasp_joint_q": np_(cmd._g_joint_q).astype(np.float32),
    }
    commit = subprocess.run(
      ["git", "-C", str(REPO), "rev-parse", "--short", "HEAD"],
      capture_output=True,
      text=True,
    ).stdout.strip()
    meta = EpisodeMeta(
      version=spec.VERSION,
      object_name=object_name,
      split=split,
      seed=SEEDS[split],
      robot_joint_names=list(robot.joint_names),
      tip_body_names=names,
      press_joints=[obj.joint_names[i] for i in press_ids],
      press_rest=float(joints[0].rest),
      press_pressed=float(joints[0].pressed),
      press_finger=int(joints[0].press_finger),
      source={
        "generator": "src/tools/make_e2e_bench_episodes.py",
        "commit": commit,
        "training": str(yaml.relative_to(REPO)),
        "goal_grasp": cmd.cfg.grasp_folder.split("grasp_stage/")[-1],
      },
    )
    return EpisodeSet(meta, arrays)
  finally:
    env.close()


def main() -> None:
  from wuji_mjlab.benchmarks.e2e_ur5e import spec

  p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
  p.add_argument("--objects", nargs="+", default=list(spec.OBJECTS))
  p.add_argument("--train", type=int, default=2048)
  p.add_argument("--test", type=int, default=256)
  p.add_argument("--device", default="cuda:0")
  p.add_argument("--side", default=spec.DEFAULT_SIDE, choices=spec.SIDES)
  a = p.parse_args()
  for obj in a.objects:
    for split, count in (("train", a.train), ("test", a.test)):
      eps = generate(obj, split, count, a.device, a.side)
      path = spec.episodes_path(obj, split, a.side)
      path.parent.mkdir(parents=True, exist_ok=True)
      eps.save(path)
      print(f"{obj} {split}: {len(eps)} episodes -> {path.relative_to(REPO)}")
      torch.cuda.empty_cache()


if __name__ == "__main__":
  main()
