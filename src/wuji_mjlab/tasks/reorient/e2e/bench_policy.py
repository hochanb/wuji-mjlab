# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Wuji Technology Co., Ltd.
"""Our e2e UR5e policies (rsl_rl checkpoints of train_stages.py --task
e2e_ur5e_pregrasp) on the E2E UR5e benchmark (wuji_mjlab.benchmarks.e2e_ur5e).

The benchmark owns the physics, resets and actions; this adapter adds what
our policy reads, without changing them: the training env's policy
observation group (rebuilt from build_e2e_ur5e_env_cfg), its goal command (the
episode's goal pose and reference grasp instead of a sampled one) and its
contact sensors; and it turns the policy's delta actions into the absolute
joint targets the benchmark takes, as the training env's action terms do.

  python -m wuji_mjlab.benchmarks.e2e_ur5e.evaluate --object stapler_pd \\
      --policy wuji_mjlab.tasks.reorient.e2e.bench_policy:load \\
      --policy-arg checkpoint=<run>/model_19999.pt
"""

from __future__ import annotations

import re
from dataclasses import dataclass, fields
from pathlib import Path

import numpy as np
import torch
from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg

from wuji_mjlab.benchmarks.e2e_ur5e.env import bench_state
from wuji_mjlab.benchmarks.e2e_ur5e.spec import ACTION_DIM
from wuji_mjlab.tasks.reorient.e2e.mdp import E2EGoalCommand, E2EGoalCommandCfg

GROUP = "wuji_policy"


class BenchGoalCommand(E2EGoalCommand):
  """The e2e goal command with the benchmark episode's goal pose and
  reference grasp row."""

  def _resample_command(self, env_ids: torch.Tensor) -> None:
    st = bench_state(self._env)
    self.goal_pos_b[env_ids] = st.goal_pos_b[env_ids]
    self.goal_quat_b[env_ids] = st.goal_quat_b[env_ids]
    self.grasp_index[env_ids] = st.grasp_index[env_ids]


@dataclass(kw_only=True)
class BenchGoalCommandCfg(E2EGoalCommandCfg):
  def build(self, env) -> BenchGoalCommand:
    return BenchGoalCommand(self, env)


def _last_raw_action(env) -> torch.Tensor:
  """The policy's last raw action (zeros at an episode's first step), as the
  training env's last_action observation."""
  raw = env.__dict__.setdefault(
    "_wuji_raw_action", torch.zeros(env.num_envs, ACTION_DIM, device=env.device)
  )
  return raw * (env.episode_length_buf > 0)[:, None]


class WujiE2EPolicy:
  def __init__(
    self,
    checkpoint: str,
    object_name: str,
    goal_grasp: str | None = None,
    hand: str | None = None,
  ):
    from wuji_mjlab.tasks.reorient.config.wuji_hand2 import e2e_ur5e as E

    self.checkpoint = Path(checkpoint)
    self.object_name = object_name
    self.goal_grasp = goal_grasp
    self.hand = hand or E.DEFAULT_HAND
    self.side = E.HAND_SIDES[self.hand]  # the benchmark's episode sets

  # -- env ---------------------------------------------------------------
  def extend_env_cfg(self, cfg):
    from wuji_mjlab.tasks.reorient.config.wuji_hand2 import e2e_ur5e as E

    train = E.build_e2e_ur5e_env_cfg(
      self.object_name,
      play=True,
      goal_grasp=self.goal_grasp,
      start="pregrasp",
      hand=self.hand,
    )
    c = train.commands["object_goal"]
    kw = {f.name: getattr(c, f.name) for f in fields(c) if f.init}
    kw.update(reachable_goals=None, debug_vis=False, start_grasped=False)
    cfg.commands["object_goal"] = BenchGoalCommandCfg(**kw)
    have = {s.name for s in cfg.scene.sensors}
    cfg.scene.sensors = (
      *cfg.scene.sensors,
      *(s for s in train.scene.sensors if s.name not in have),
    )
    # The actor's observation groups in order (a teacher: policy and
    # privileged; the benchmark env has no randomized physics, so "physics"
    # reads nominal).
    terms = {}
    for group in self._actor_groups():
      terms.update(train.observations[group].terms)
    terms["actions"] = ObservationTermCfg(func=_last_raw_action)
    cfg.observations[GROUP] = ObservationGroupCfg(terms, enable_corruption=False)
    self._train_actions = train.actions
    return cfg

  def bind(self, env) -> None:
    self.env = env
    dev = env.device
    st = bench_state(env)
    cmd = env.command_manager.get_term("object_goal")
    # The episode set's reference grasps must be the rows our command loaded.
    if not np.allclose(
      cmd._g_obj_pos.cpu().numpy(), st.episodes.arrays["grasp_object_pos"], atol=1e-6
    ):
      raise ValueError(
        "bench policy: the episode set's grasps differ from the goal grasp set"
      )
    robot = env.scene["robot"]
    ids, lo, hi, delta, squeeze = [], [], [], [], []
    for term in self._train_actions.values():
      tid, names = robot.find_joints_by_actuator_names(term.actuator_names)
      soft = robot.data.soft_joint_pos_limits[0, tid]
      lo_, hi_ = soft[:, 0].clone(), soft[:, 1].clone()
      d = torch.full((len(tid),), term.delta_scale, device=dev)
      s = torch.zeros(len(tid), device=dev)
      for pattern, (a, b) in (term.target_limits or {}).items():
        hit = [i for i, n in enumerate(names) if re.fullmatch(pattern, n)]
        lo_[hit], hi_[hit] = lo_[hit].clamp_min(a), hi_[hit].clamp_max(b)
      for pattern, v in (term.joint_delta_scale or {}).items():
        d[[i for i, n in enumerate(names) if re.fullmatch(pattern, n)]] = v
      for pattern, v in (term.squeeze or {}).items():
        s[[i for i, n in enumerate(names) if re.fullmatch(pattern, n)]] = v
      ids += list(tid)
      lo.append(lo_), hi.append(hi_), delta.append(d), squeeze.append(s)
      self._warmup = int(np.ceil(term.warmup_time_s / env.step_dt - 1e-9))
    bench_ids = []
    for term in env.action_manager._terms.values():
      bench_ids += list(term.target_ids.tolist())
    if ids != bench_ids:
      raise ValueError(
        f"bench policy: action joints {ids} vs the benchmark's {bench_ids}"
      )
    self._ids = torch.tensor(ids, device=dev)
    self._lo, self._hi = torch.cat(lo), torch.cat(hi)
    self._delta, self._squeeze = torch.cat(delta), torch.cat(squeeze)
    self._target = robot.data.joint_pos[:, self._ids].clone()
    self._net = _load_actor(self.checkpoint, dev)
    self._check_layout(env)

  def _actor_groups(self) -> tuple[str, ...]:
    """The run's actor observation groups (params/agent.yaml)."""
    from wuji_mjlab.rl import onnx_export as ox

    agent = ox._load_yaml(str(self.checkpoint.parent / "params" / "agent.yaml"))
    groups = ((agent or {}).get("obs_groups") or {}).get("actor")
    return tuple(groups or ("policy",))

  def _check_layout(self, env) -> None:
    """Our observation group against the run's recorded layout (term, size)."""
    import yaml

    path = self.checkpoint.parent / "params" / "obs_layout_stage0_full.yaml"
    if not path.exists():
      return
    layout = yaml.safe_load(path.read_text())
    want = [
      (t["term"], t["slice"][1] - t["slice"][0])
      for group in self._actor_groups()
      for t in layout[group]
    ]
    om = env.observation_manager
    got = list(
      zip(
        om.active_terms[GROUP],
        [int(np.prod(d)) for d in om.group_obs_term_dim[GROUP]],
        strict=True,
      )
    )
    if got != want:
      raise ValueError(f"bench policy: observation layout {got} vs the run's {want}")

  # -- policy --------------------------------------------------------------
  def reset(self, env_ids: torch.Tensor) -> None:
    robot = self.env.scene["robot"]
    pose = robot.data.joint_pos[env_ids][:, self._ids]
    self._target[env_ids] = torch.clamp(pose + self._squeeze, self._lo, self._hi)
    self.env.__dict__["_wuji_raw_action"][env_ids] = 0.0

  def act(self, obs: dict) -> torch.Tensor:
    a = self._net(obs[GROUP])
    self.env.__dict__["_wuji_raw_action"].copy_(a)
    moved = torch.clamp(
      self._target + a.clamp(-1.0, 1.0) * self._delta, self._lo, self._hi
    )
    warm = (self.env.episode_length_buf < self._warmup)[:, None]
    self._target = torch.where(warm, self._target, moved)
    return self._target


def _load_actor(checkpoint: Path, device) -> torch.nn.Module:
  """Normalizer + actor MLP (the distribution's mean) from an rsl_rl
  checkpoint and its run's params/agent.yaml."""
  from rsl_rl.modules import (
    MLP,
    EmpiricalNormalization,
    HeteroscedasticGaussianDistribution,
  )

  from wuji_mjlab.rl import onnx_export as ox

  ckpt = torch.load(checkpoint, map_location="cpu", weights_only=True)
  sd = ox._resolve_export_state_dict(ckpt)
  agent = ox._load_yaml(str(checkpoint.parent / "params" / "agent.yaml"))
  arch = ox._build_architecture(agent, sd)
  norm_sd = ox._extract_normalizer_state_dict(sd)
  norm = torch.nn.Identity()
  if norm_sd:
    norm = EmpiricalNormalization(arch["num_actor_obs"])
    norm.load_state_dict(norm_sd)
  actor = MLP(
    input_dim=arch["num_actor_obs"],
    output_dim=arch["actor_output_dim"],
    hidden_dims=arch["hidden_dims"],
    activation=arch["activation"],
  )
  actor.load_state_dict(ox._extract_actor_mlp_state_dict(sd))
  if arch["state_dependent_std"]:
    actor = torch.nn.Sequential(
      actor,
      HeteroscedasticGaussianDistribution(
        arch["actor_output_dim"][1]
      ).as_deterministic_output_module(),
    )
  return torch.nn.Sequential(norm, actor).to(device).eval()


def load(checkpoint: str, object: str = "", goal_grasp: str = "") -> WujiE2EPolicy:  # noqa: A002
  """Factory for evaluate.py: ``object`` and the hand default to the run's
  training file's (params/training.yaml; the hand otherwise the left),
  ``goal_grasp`` to the hand's default goal grasp set for the object
  (e2e_ur5e.GOAL_GRASPS; bind checks it against the episode set's)."""
  import yaml

  training = Path(checkpoint).parent / "params" / "training.yaml"
  data = yaml.safe_load(training.read_text()) if training.exists() else {}
  if not object and data:
    object = data["stages"][0]["objects"][0]  # noqa: A001
  if not object:
    raise ValueError("bench policy: object= needed (no params/training.yaml)")
  return WujiE2EPolicy(checkpoint, object, goal_grasp or None, data.get("hand"))
