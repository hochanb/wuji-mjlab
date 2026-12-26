# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Wuji Technology Co., Ltd.
"""Run a policy on an episode set and report the benchmark metrics.

A policy is any object with
  ``extend_env_cfg(cfg) -> cfg`` (optional): add read-only observation
      groups / commands / sensors it needs (never physics, actions, resets),
  ``bind(env)`` (optional): called once the env exists,
  ``reset(env_ids)``: those envs start a new episode,
  ``act(obs) -> [N, 26]``: absolute joint targets (spec.ACTION_DIM) from the
      observation dict (``state``, ``hint`` and any group it added).

Usage:
  python -m wuji_mjlab.benchmarks.e2e_ur5e.evaluate --object stapler_pd \\
      --policy hold [--split test] [--num-envs 256] [--out result.json]
  --policy takes ``hold`` (keep the starting pose; the floor any method must
  beat) or ``package.module:factory`` (called with the --policy-arg
  key=value pairs, returning a policy).
"""

from __future__ import annotations

import argparse
import importlib
import json
import math
import time
from pathlib import Path

import torch

from wuji_mjlab.benchmarks.e2e_ur5e import spec
from wuji_mjlab.benchmarks.e2e_ur5e.env import make_env, make_env_cfg
from wuji_mjlab.benchmarks.e2e_ur5e.episodes import EpisodeSet
from wuji_mjlab.benchmarks.e2e_ur5e.metrics import EpisodeTracker, summarize


class HoldPolicy:
  """Holds the starting joint targets (the arm in its pre-grasp, the hand
  open): no motion at all."""

  def bind(self, env) -> None:
    self.env = env
    self.target = env.scene["robot"].data.joint_pos.clone()

  def reset(self, env_ids: torch.Tensor) -> None:
    self.target[env_ids] = self.env.scene["robot"].data.joint_pos[env_ids]

  def act(self, obs: dict) -> torch.Tensor:
    return self.target


def load_policy(name: str, args: dict[str, str]):
  if name == "hold":
    return HoldPolicy()
  module, _, attr = name.partition(":")
  if not attr:
    raise ValueError(f"--policy {name!r}: 'hold' or 'package.module:factory'")
  return getattr(importlib.import_module(module), attr)(**args)


def _plain_command_metrics(env) -> None:
  """The commands' metrics written during the rollout (inference mode) as
  normal tensors: the next batch's reset, outside it, fills them in place."""
  for term in env.command_manager._terms.values():
    for k, v in term.metrics.items():
      if v.is_inference():
        term.metrics[k] = v.clone()


def evaluate(
  policy,
  object_name: str,
  split: str = "test",
  num_envs: int | None = None,
  device: str = "cuda:0",
  episodes: EpisodeSet | None = None,
  max_episodes: int | None = None,
  side: str | None = None,
) -> dict:
  """Every episode of the set (or the first ``max_episodes``), ``num_envs``
  at a time, each played once from its start; returns the summary, the
  per-episode records and the run's provenance. ``side``: the hand (default:
  the policy's ``side`` if it has one, else spec.DEFAULT_SIDE)."""
  side = side or getattr(policy, "side", None) or spec.DEFAULT_SIDE
  episodes = episodes or EpisodeSet.load(spec.episodes_path(object_name, split, side))
  side = spec.episodes_side(episodes.meta.robot_joint_names)
  total = min(len(episodes), max_episodes or len(episodes))
  num_envs = min(num_envs or total, total)
  cfg = make_env_cfg(object_name, num_envs, side)
  if hasattr(policy, "extend_env_cfg"):
    cfg = policy.extend_env_cfg(cfg)
  env = make_env(object_name, episodes, num_envs, mode="eval", device=device, cfg=cfg)
  records: list[dict] = []
  t0 = time.time()
  try:
    for b in range(math.ceil(total / num_envs)):
      env.bench.offset = b * num_envs
      obs, _ = env.reset()
      if b == 0 and hasattr(policy, "bind"):
        policy.bind(env)
      all_ids = torch.arange(num_envs, device=env.device)
      policy.reset(all_ids)
      tracker = EpisodeTracker(env)
      with torch.inference_mode():
        for _ in range(int(env.max_episode_length)):
          action = policy.act(obs)
          if action.shape != (num_envs, spec.ACTION_DIM):
            raise ValueError(f"policy: action {tuple(action.shape)}, want (N, 26)")
          obs, _, _, _, _ = env.step(action)
          tracker.update(env)
          if bool(tracker.done.all()):
            break
          done = env.reset_buf.nonzero().squeeze(-1)
          if len(done):  # replays them (ignored by the tracker)
            obs, _ = env.reset(env_ids=done)
            policy.reset(done)
      batch = tracker.results()
      _plain_command_metrics(env)
      records += batch[: total - b * num_envs]
  finally:
    env.close()
  return {
    "benchmark": spec.VERSION,
    "object": object_name,
    "side": side,
    "split": split,
    "summary": summarize(records),
    "episodes": records,
    "wall_time_s": round(time.time() - t0, 1),
  }


def main() -> None:
  p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
  p.add_argument("--object", required=True, choices=spec.OBJECTS)
  p.add_argument("--policy", default="hold")
  p.add_argument("--policy-arg", action="append", default=[], metavar="KEY=VALUE")
  p.add_argument("--split", default="test")
  p.add_argument(
    "--side",
    default=None,
    choices=spec.SIDES,
    help="the hand (default: the policy's, else the left)",
  )
  p.add_argument("--num-envs", type=int, default=None)
  p.add_argument("--max-episodes", type=int, default=None)
  p.add_argument("--device", default="cuda:0")
  p.add_argument("--out", default=None)
  a = p.parse_args()
  policy = load_policy(a.policy, dict(kv.split("=", 1) for kv in a.policy_arg))
  result = evaluate(
    policy,
    a.object,
    a.split,
    a.num_envs,
    a.device,
    max_episodes=a.max_episodes,
    side=a.side,
  )
  result["policy"] = {"name": a.policy, "args": a.policy_arg}
  print(json.dumps(result["summary"], indent=2))
  if a.out:
    Path(a.out).write_text(json.dumps(result, indent=1))
    print(f"wrote {a.out}")


if __name__ == "__main__":
  main()
