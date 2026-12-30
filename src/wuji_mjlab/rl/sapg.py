# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Wuji Technology Co., Ltd.
"""SAPG: Split and Aggregate Policy Gradients (Singla et al., ICML 2024) on
rsl_rl's PPO, after the authors' code (rl_games, ``--sapg``: learned
per-block parameters, leader-follower data sharing) and the SimToolReal
configuration of it (LSTM actor, per-block action std, per-block entropy).

The ``num_envs`` environments are split into ``M`` blocks, one policy each.
All policies share the actor and the critic networks; each block has its own
learned vector (``embed_dim`` per block, appended to the normalized
observations), so a single forward pass acts for every block. Block 0 is the
leader (the policy kept for evaluation and deployment); blocks 1..M-1 are
followers. Models: ``SAPGMLPModel`` (MLP) and ``SAPGRNNModel`` (an LSTM
before the MLP, as rl_games' ``before_mlp``, with a layer norm on its
output); both can keep a learned log std per block (rl_games'
``fixed_sigma: coef_cond``).

Updates (``SAPG``): mini-batches are sets of whole env trajectories (the
rollout's ``T`` steps of some envs; a recurrent actor is unrolled over them
from the hidden state stored at the rollout's first step, zeroed after each
done). Every sample gives the clipped PPO loss for its own block (followers
learn only from their own data); in addition the trajectories of a random
share of the follower envs, ``off_ratio`` times the leader's own data in
expectation, are relabelled as leader data: the leader's surrogate on them
uses the ratio to the follower's (behaviour) log probability, clipped as in
PPO, with advantages and value targets from the leader's critic and
one-step returns, ``r + gamma * V_leader(s')`` (the authors' choice: n-step
returns need on-policy data). On-policy and relabelled samples are averaged
together. Entropy bonus: ``entropy_coef + j * entropy_step`` for block j
(the authors: 0 for the leader, up to 0.001 for the followers). Optional
rl_games extras: an adaptive learning rate on the on-policy KL
(``sapg_adaptive_lr``, threshold ``desired_kl``), a bounds loss on the action
mean beyond +-1.1 (``sapg_bounds_coef``) and a reward scale applied before
storage (``sapg_reward_scale``, rl_games' ``reward_shaper.scale_value``).

Multi-GPU: the blocks are spread evenly over the GPUs (``M`` a multiple of
the GPU count; GPU g runs blocks g*M/G .. (g+1)*M/G - 1 on its own envs,
leader on GPU 0). Each GPU process steps, acts and computes its blocks'
losses in parallel; the leader's relabelled-data loss is computed on every
GPU from its local follower data, with the leader's parameters (shared
networks plus its block vector, the same on every GPU), and the
per-mini-batch gradient all-reduce adds it up. No transition data crosses
GPUs.

Multi-critic (``value_groups``, off by default): the reward terms split into
groups (e.g. pick-up, goal grasp, object pose, press, the rest), the critic
gives one value per group, GAE runs per group and each group's advantages
are normalized on their own before they are summed, so a group with a small
reward (the press) is not drowned by a large one (the wrist terms); a
group's normalizing std is floored at ``adv_floor`` x the std of the summed
advantages (no group is blown up more than 1/adv_floor times beyond plain
PPO). The relabelled leader data does the same with one-step returns.

The block index of every env reaches the models as an observation group,
``sapg_block``, added by ``SAPGVecEnvWrapper``; ``leader_only`` sets it to 0
everywhere (evaluation, play).

Teacher (``sapg_encode_groups``, as ArtManip's teacher): the actor's
observation groups named there (e.g. ``privileged``) go through an encoder
(an MLP, ``sapg_encoder_dims``) to a latent z (``sapg_latent_dim``) that
joins the other groups' observations as they are; a student
(scripts/train/distill_student.py) later predicts z from an observation
history and drives the frozen actor with it (``act_with_latent``).
"""

from __future__ import annotations

import math
import os
import re

import torch
import torch.nn as nn
from mjlab.rl import RslRlVecEnvWrapper
from rsl_rl.algorithms import PPO
from rsl_rl.models.mlp_model import MLPModel
from rsl_rl.modules import RNN, HiddenState
from tensordict import TensorDict
from torch.distributions import Normal

BLOCK_KEY = "sapg_block"
BOUND = 1.1  # rl_games' bounds loss: action means beyond +-1.1


def sapg_train_cfg(
  train_cfg: dict,
  num_blocks: int,
  embed_dim: int = 32,
  off_ratio: float = 1.0,
  entropy_step: float = 0.0,
  recurrent: bool = False,
  rnn_hidden_dim: int = 1024,
  block_std: bool = False,
  adaptive_lr: bool = False,
  bounds_coef: float = 0.0,
  reward_scale: float = 1.0,
  encode_groups: tuple[str, ...] = (),
  encoder_dims: tuple[int, ...] = (256, 128),
  latent_dim: int = 16,
  value_groups: dict[str, str] | None = None,
  adv_floor: float = 0.1,
) -> dict:
  """Turn an rsl_rl train cfg dict (``asdict`` of the runner cfg) into SAPG:
  the algorithm and the block-conditioned actor and critic (``recurrent``:
  an LSTM actor of ``rnn_hidden_dim``). ``value_groups`` ({group: reward
  term regex}, in order, a term in the first group it matches): one critic
  output per group (see ``SAPG``; the env wrapper needs the same groups).
  For evaluation, build the same models and wrap the env with
  ``leader_only=True``."""
  alg = train_cfg["algorithm"]
  alg["class_name"] = "wuji_mjlab.rl.sapg:SAPG"
  alg["sapg_num_blocks"] = num_blocks
  alg["sapg_off_ratio"] = off_ratio
  alg["sapg_entropy_step"] = entropy_step
  alg["sapg_adaptive_lr"] = adaptive_lr
  alg["sapg_bounds_coef"] = bounds_coef
  alg["sapg_reward_scale"] = reward_scale
  if value_groups:
    alg["sapg_value_groups"] = list(value_groups)
    alg["sapg_adv_floor"] = adv_floor
    train_cfg["critic"]["sapg_value_heads"] = len(value_groups)
  for key in ("actor", "critic"):
    cfg = train_cfg[key]
    for k in ("rnn_type", "rnn_hidden_dim", "rnn_num_layers", "cnn_cfg"):
      cfg.pop(k, None)
    cfg["class_name"] = "wuji_mjlab.rl.sapg:SAPGMLPModel"
    cfg["sapg_num_blocks"] = num_blocks
    cfg["sapg_embed_dim"] = embed_dim
  if recurrent:
    # rnn_type set: mjlab's runner drops the rnn keys of models without one.
    train_cfg["actor"]["class_name"] = "wuji_mjlab.rl.sapg:SAPGRNNModel"
    train_cfg["actor"]["rnn_type"] = "lstm"
    train_cfg["actor"]["rnn_hidden_dim"] = rnn_hidden_dim
  if block_std:
    train_cfg["actor"]["sapg_block_std"] = True
  if encode_groups:
    train_cfg["actor"]["sapg_encode_groups"] = list(encode_groups)
    train_cfg["actor"]["sapg_encoder_dims"] = list(encoder_dims)
    train_cfg["actor"]["sapg_latent_dim"] = latent_dim
  return train_cfg


def block_ids(
  num_envs: int, num_blocks: int, rank: int, world_size: int
) -> torch.Tensor:
  """[num_envs] global block of each local env: GPU ``rank`` holds
  ``num_blocks / world_size`` consecutive blocks of equal size."""
  if num_blocks % world_size:
    raise ValueError(f"SAPG: {num_blocks} blocks do not divide over {world_size} GPUs")
  local = num_blocks // world_size
  if num_envs % local:
    raise ValueError(f"SAPG: {num_envs} envs per GPU do not split into {local} blocks")
  return rank * local + torch.arange(num_envs) // (num_envs // local)


def reward_group_matrix(term_names: list[str], groups: dict[str, str]) -> torch.Tensor:
  """[terms, groups] one-hot: each reward term in the first group whose regex
  it matches (every term must match one)."""
  m = torch.zeros(len(term_names), len(groups))
  for i, name in enumerate(term_names):
    hit = next(
      (j for j, rx in enumerate(groups.values()) if re.fullmatch(rx, name)), None
    )
    if hit is None:
      raise ValueError(f"reward term '{name}' is in no value group {groups}")
    m[i, hit] = 1.0
  return m


class SAPGVecEnvWrapper(RslRlVecEnvWrapper):
  """Adds each env's block index as the ``sapg_block`` observation group;
  with ``reward_groups`` ({group: term regex}) also the step reward split by
  group, ``extras["reward_groups"]`` [N, groups] (summing to the reward)."""

  def __init__(
    self,
    env,
    clip_actions=None,
    num_blocks: int = 1,
    rank: int = 0,
    world_size: int = 1,
    leader_only: bool = False,
    reward_groups: dict[str, str] | None = None,
  ):
    super().__init__(env, clip_actions=clip_actions)
    ids = block_ids(self.num_envs, num_blocks, rank, world_size)
    if leader_only:
      ids = torch.zeros_like(ids)
    self._blocks = ids.to(self.unwrapped.device, torch.float32).unsqueeze(-1)
    self._group_matrix = None
    if reward_groups:
      rm = self.unwrapped.reward_manager
      self._group_matrix = reward_group_matrix(rm.active_terms, reward_groups).to(
        self.unwrapped.device
      )
      self._group_scale = self.unwrapped.step_dt if rm._scale_by_dt else 1.0

  def _add(self, obs: TensorDict) -> TensorDict:
    obs[BLOCK_KEY] = self._blocks
    return obs

  def get_observations(self) -> TensorDict:
    return self._add(super().get_observations())

  def reset(self):
    obs, extras = super().reset()
    return self._add(obs), extras

  def step(self, actions: torch.Tensor):
    obs, rew, dones, extras = super().step(actions)
    if self._group_matrix is not None:
      # The reward manager's per-term step values (weighted, before the dt
      # scale; NaN zeroed as in the summed reward).
      terms = self.unwrapped.reward_manager._step_reward
      extras["reward_groups"] = (terms @ self._group_matrix) * self._group_scale
    return self._add(obs), rew, dones, extras


def _blocks_of(obs: TensorDict) -> torch.Tensor:
  return obs[BLOCK_KEY][..., 0].long()


class SAPGMLPModel(MLPModel):
  """``MLPModel`` whose input is the normalized observations followed by the
  learned vector of the sample's block (``sapg_block`` observation);
  ``sapg_block_std``: a learned log std per block (Gaussian outputs);
  ``sapg_encode_groups``: those observation groups encoded to a latent
  (``sapg_encoder_dims``, ``sapg_latent_dim``) in place of their values."""

  def __init__(
    self,
    obs: TensorDict,
    obs_groups: dict[str, list[str]],
    obs_set: str,
    output_dim: int,
    hidden_dims=(256, 256, 256),
    activation: str = "elu",
    obs_normalization: bool = False,
    distribution_cfg: dict | None = None,
    sapg_num_blocks: int = 1,
    sapg_embed_dim: int = 32,
    sapg_block_std: bool = False,
    sapg_encode_groups: list[str] | None = None,
    sapg_encoder_dims: list[int] | tuple[int, ...] = (256, 128),
    sapg_latent_dim: int = 16,
    sapg_value_heads: int = 1,
  ) -> None:
    self._embed_dim = sapg_embed_dim
    if sapg_value_heads > 1:  # the critic: one value per reward group
      output_dim = sapg_value_heads
    std_cfg = dict(distribution_cfg or {})
    # Columns of the encoded groups and of the others in the concatenated
    # observations (MLPModel's group order).
    encode = set(sapg_encode_groups or ())
    if encode - set(obs_groups[obs_set]):
      raise ValueError(f"SAPG: encoded groups {encode} not all in {obs_set}")
    cols, plain, enc = 0, [], []
    for g in obs_groups[obs_set]:
      d = obs[g].shape[-1]
      (enc if g in encode else plain).extend(range(cols, cols + d))
      cols += d
    self._latent_dim = sapg_latent_dim if encode else 0
    self._core_dim = len(plain) + self._latent_dim
    super().__init__(
      obs,
      obs_groups,
      obs_set,
      output_dim,
      hidden_dims,
      activation,
      obs_normalization,
      distribution_cfg,
    )
    # As the authors' "extra_param" network: standard normal init.
    self.block_embed = nn.Parameter(torch.randn(sapg_num_blocks, sapg_embed_dim))
    self._init_block_std(sapg_block_std, sapg_num_blocks, output_dim, std_cfg)
    self.encoder = None
    if encode:
      self.register_buffer("_plain_cols", torch.tensor(plain, dtype=torch.long))
      self.register_buffer("_enc_cols", torch.tensor(enc, dtype=torch.long))
      layers, d = [], len(enc)
      for h in sapg_encoder_dims:
        layers += [nn.Linear(d, h), nn.ELU()]
        d = h
      self.encoder = nn.Sequential(*layers, nn.Linear(d, sapg_latent_dim))

  # -- per-block std ---------------------------------------------------------
  def _init_block_std(self, on: bool, blocks: int, dim: int, cfg: dict) -> None:
    self.block_log_std = None
    if not on:
      return
    if self.distribution is None or type(self.distribution).__name__ != (
      "GaussianDistribution"
    ):
      raise ValueError("SAPG block std needs rsl_rl's GaussianDistribution")
    for p in self.distribution.parameters():
      p.requires_grad_(False)  # replaced by the per-block parameter
    lo, hi = cfg.get("std_range", (1e-6, 1e6))
    self._log_std_range = (math.log(max(lo, 1e-6)), math.log(hi))
    init = math.log(cfg.get("init_std", 1.0))
    self.block_log_std = nn.Parameter(torch.full((blocks, dim), init))

  def _set_distribution(self, mlp_output: torch.Tensor, blocks: torch.Tensor) -> None:
    if self.block_log_std is None:
      self.distribution.update(mlp_output)
      return
    raw = self.block_log_std[blocks]
    # Straight-through clamp: the std starts at the top of its range, and a
    # plain clamp has no gradient there, so a first step past the bound left it
    # stuck at the bound for good (std 1.0 for the whole run).
    log_std = raw + (raw.clamp(*self._log_std_range) - raw).detach()
    self.distribution._distribution = Normal(mlp_output, log_std.exp())

  # -- forward ---------------------------------------------------------------
  def encode(self, obs: TensorDict) -> torch.Tensor:
    """[..., latent] the teacher's latent of the encoded groups."""
    x = MLPModel.get_latent(self, obs)
    return self.encoder(x[..., self._enc_cols])

  def _input(self, obs: TensorDict, z: torch.Tensor | None = None) -> torch.Tensor:
    """Normalized observations (the encoded groups as their latent, or
    ``z`` in its place) and the block vector, [..., core + embed]."""
    x = MLPModel.get_latent(self, obs)
    if self.encoder is not None:
      if z is None:
        z = self.encoder(x[..., self._enc_cols])
      x = torch.cat([x[..., self._plain_cols], z], dim=-1)
    return torch.cat([x, self.block_embed[_blocks_of(obs)]], dim=-1)

  def _get_latent_dim(self) -> int:
    return self._core_dim + self._embed_dim

  def act_with_latent(self, obs: TensorDict, z: torch.Tensor) -> torch.Tensor:
    """The deterministic action for one step with ``z`` as the latent (a
    student's prediction); a recurrent actor steps its hidden state."""
    return self.distribution.deterministic_output(self.mlp(self._input(obs, z)))

  def get_latent(
    self,
    obs: TensorDict,
    masks: torch.Tensor | None = None,
    hidden_state: HiddenState = None,
  ) -> torch.Tensor:
    return self._input(obs)

  def forward(
    self,
    obs: TensorDict,
    masks: torch.Tensor | None = None,
    hidden_state: HiddenState = None,
    stochastic_output: bool = False,
  ) -> torch.Tensor:
    out = self.mlp(self.get_latent(obs))
    if self.distribution is None:
      return out
    if stochastic_output:
      self._set_distribution(out, _blocks_of(obs))
      return self.distribution.sample()
    return self.distribution.deterministic_output(out)

  def sequence_forward(
    self, obs: TensorDict, hidden: HiddenState, dones: torch.Tensor
  ) -> torch.Tensor:
    """[T, B, ...] observations of whole trajectories: set the output
    distribution for every step (an MLP ignores ``hidden`` and ``dones``);
    returns the MLP output."""
    out = self.mlp(self._input(obs))
    if self.distribution is not None:
      self._set_distribution(out, _blocks_of(obs))
    return out

  def as_jit(self) -> nn.Module:
    raise NotImplementedError("SAPG models: export the leader explicitly (not yet)")

  def as_onnx(self, verbose: bool = False) -> nn.Module:
    raise NotImplementedError("SAPG models: export the leader explicitly (not yet)")


class SAPGRNNModel(SAPGMLPModel):
  """``SAPGMLPModel`` with an LSTM (or GRU) between the input (normalized
  observations + block vector) and the MLP, a layer norm on its output."""

  is_recurrent: bool = True

  def __init__(
    self,
    obs: TensorDict,
    obs_groups: dict[str, list[str]],
    obs_set: str,
    output_dim: int,
    hidden_dims=(256, 256, 256),
    activation: str = "elu",
    obs_normalization: bool = False,
    distribution_cfg: dict | None = None,
    sapg_num_blocks: int = 1,
    sapg_embed_dim: int = 32,
    sapg_block_std: bool = False,
    sapg_encode_groups: list[str] | None = None,
    sapg_encoder_dims: list[int] | tuple[int, ...] = (256, 128),
    sapg_latent_dim: int = 16,
    rnn_type: str = "lstm",
    rnn_hidden_dim: int = 1024,
    rnn_num_layers: int = 1,
    rnn_layer_norm: bool = True,
  ) -> None:
    self._rnn_hidden_dim = rnn_hidden_dim
    super().__init__(
      obs,
      obs_groups,
      obs_set,
      output_dim,
      hidden_dims,
      activation,
      obs_normalization,
      distribution_cfg,
      sapg_num_blocks,
      sapg_embed_dim,
      sapg_block_std,
      sapg_encode_groups,
      sapg_encoder_dims,
      sapg_latent_dim,
    )
    self.rnn = RNN(
      self._core_dim + sapg_embed_dim, rnn_hidden_dim, rnn_num_layers, rnn_type
    )
    self.rnn_norm = nn.LayerNorm(rnn_hidden_dim) if rnn_layer_norm else nn.Identity()

  def _get_latent_dim(self) -> int:
    return self._rnn_hidden_dim

  def get_latent(
    self,
    obs: TensorDict,
    masks: torch.Tensor | None = None,
    hidden_state: HiddenState = None,
  ) -> torch.Tensor:
    """One rollout step from the stored hidden state."""
    if masks is not None:
      raise NotImplementedError("SAPGRNNModel: batches go through sequence_forward")
    return self.rnn_norm(self.rnn(self._input(obs)).squeeze(0))

  def act_with_latent(self, obs: TensorDict, z: torch.Tensor) -> torch.Tensor:
    y = self.rnn_norm(self.rnn(self._input(obs, z)).squeeze(0))
    return self.distribution.deterministic_output(self.mlp(y))

  def sequence_forward(
    self, obs: TensorDict, hidden: HiddenState, dones: torch.Tensor
  ) -> torch.Tensor:
    x = self._input(obs)  # [T, B, D]
    h = hidden
    outs = []
    for t in range(x.shape[0]):
      y, h = self.rnn.rnn(x[t : t + 1], h)
      outs.append(y[0])
      keep = (1.0 - dones[t].float()).view(1, -1, 1)
      h = tuple(s * keep for s in h) if isinstance(h, tuple) else h * keep
    out = self.mlp(self.rnn_norm(torch.stack(outs)))
    if self.distribution is not None:
      self._set_distribution(out, _blocks_of(obs))
    return out

  def reset(
    self, dones: torch.Tensor | None = None, hidden_state: HiddenState = None
  ) -> None:
    self.rnn.reset(dones, hidden_state)

  def get_hidden_state(self) -> HiddenState:
    return self.rnn.hidden_state

  def detach_hidden_state(self, dones: torch.Tensor | None = None) -> None:
    self.rnn.detach_hidden_state(dones)


def _as_leader(obs: TensorDict) -> TensorDict:
  """A shallow copy of ``obs`` whose samples all belong to the leader."""
  out = obs.clone(recurse=False)
  out[BLOCK_KEY] = torch.zeros_like(obs[BLOCK_KEY])
  return out


class SAPG(PPO):
  """PPO over ``sapg_num_blocks`` blocks with leader-follower data sharing
  (see the module docstring)."""

  def __init__(
    self,
    actor,
    critic,
    storage,
    sapg_num_blocks: int = 1,
    sapg_off_ratio: float = 1.0,
    sapg_entropy_step: float = 0.0,
    sapg_adaptive_lr: bool = False,
    sapg_bounds_coef: float = 0.0,
    sapg_reward_scale: float = 1.0,
    sapg_value_groups: list[str] | None = None,
    sapg_adv_floor: float = 0.1,
    **kwargs,
  ) -> None:
    super().__init__(actor, critic, storage, **kwargs)
    if critic.is_recurrent or self.rnd or self.symmetry:
      raise NotImplementedError("SAPG: no recurrent critic, RND or symmetry")
    self.num_blocks = int(sapg_num_blocks)
    self.off_ratio = float(sapg_off_ratio)
    self.entropy_step = float(sapg_entropy_step)
    self.adaptive_lr = bool(sapg_adaptive_lr)
    self.bounds_coef = float(sapg_bounds_coef)
    self.reward_scale = float(sapg_reward_scale)
    self._last_obs: TensorDict | None = None
    # Multi-critic (``sapg_value_groups``): one value per reward group, GAE
    # per group, each group's advantages normalized on their own (std floored
    # at ``sapg_adv_floor`` x the std of their sum), summed, normalized again.
    # A group whose reward was 0 at every step of the rollout (e.g. the press
    # before its gate first opens) is left out: its advantages would be the
    # critic's errors only. The storage's values / returns keep the sums (the
    # time-out bootstrap, logging).
    self.value_groups = list(sapg_value_groups or [])
    self.heads = max(1, len(self.value_groups))
    self.adv_floor = float(sapg_adv_floor)
    self._h_rew = self._h_val = self._h_ret = None
    self._head_values: torch.Tensor | None = None
    self._head_adv_std: torch.Tensor | None = None
    self._h_active: torch.Tensor | None = None  # [heads] any reward this rollout

  # -- rollout --------------------------------------------------------------
  def act(self, obs: TensorDict) -> torch.Tensor:
    actions = super().act(obs)
    if self.heads > 1:
      self._head_values = self.transition.values  # [N, heads]
      self.transition.values = self._head_values.sum(-1, keepdim=True)
    return actions

  def process_env_step(self, obs, rewards, dones, extras) -> None:
    if self.heads > 1:
      g = extras["reward_groups"].to(self.device) * self.reward_scale
      active = (g != 0.0).any(0)
      self._h_active = active if self._h_active is None else self._h_active | active
      if "time_outs" in extras:
        g = g + self.gamma * self._head_values * extras["time_outs"].unsqueeze(1).to(
          self.device
        )
      if self._h_rew is None:
        shape = (self.storage.num_transitions_per_env, g.shape[0], self.heads)
        self._h_rew = torch.zeros(shape, device=self.device)
        self._h_val = torch.zeros(shape, device=self.device)
        self._h_ret = torch.zeros(shape, device=self.device)
      s = self.storage.step
      self._h_rew[s] = g
      self._h_val[s] = self._head_values
    super().process_env_step(obs, rewards * self.reward_scale, dones, extras)

  def compute_returns(self, obs: TensorDict) -> None:
    self._last_obs = obs
    if self.heads <= 1:
      super().compute_returns(obs)
      return
    st = self.storage
    last = self.critic(obs).detach()  # [N, heads]
    steps = st.num_transitions_per_env
    adv = torch.zeros_like(last)
    for t in reversed(range(steps)):
      nxt = last if t == steps - 1 else self._h_val[t + 1]
      live = 1.0 - st.dones[t].float()
      delta = self._h_rew[t] + live * self.gamma * nxt - self._h_val[t]
      adv = delta + live * self.gamma * self.lam * adv
      self._h_ret[t] = adv + self._h_val[t]
    st.returns = self._h_ret.sum(-1, keepdim=True)
    st.advantages = self._combine(self._h_ret - self._h_val, None, log=True)

  def _combine(
    self, head_adv: torch.Tensor, mask: torch.Tensor | None, log: bool = False
  ) -> torch.Tensor:
    """[T, N, heads] advantages -> [T, N, 1]: each group normalized by its
    own std (floored, see __init__), the groups without reward this rollout
    left out, summed, normalized; statistics over the envs in ``mask`` (all if
    None)."""
    sel = (head_adv if mask is None else head_adv[:, mask]).reshape(-1, self.heads)
    mean, std, total = sel.mean(0), sel.std(0), sel.sum(-1).std()
    if log:  # each group's share of the summed advantages' spread
      self._head_adv_std = std / total.clamp_min(1e-8)
    std = torch.maximum(std, self.adv_floor * total)
    keep = self._h_active.float()
    out = ((head_adv - mean) / (std + 1e-8) * keep).sum(-1, keepdim=True)
    ref = out if mask is None else out[:, mask]
    return (out - ref.mean()) / (ref.std() + 1e-8)

  def _initial_hidden(self) -> HiddenState:
    """The actor's hidden state at the rollout's first step, [L, N, H]."""
    saved = self.storage.saved_hidden_state_a
    if not self.actor.is_recurrent:
      return None
    if saved is None:  # every rollout step started from zeros
      return None
    hs = tuple(s[0] for s in saved)
    return hs if len(hs) > 1 else hs[0]

  @torch.no_grad()
  def _leader_targets(self, obs: TensorDict, blocks: torch.Tensor):
    """For relabelled follower trajectories: env mask [N], and per sample
    [T, N] the leader's one-step value targets, values and (normalized)
    advantages."""
    st = self.storage
    t, n = blocks.shape
    followers = blocks[0] > 0
    p = (
      0.0 if self.num_blocks <= 1 else min(1.0, self.off_ratio / (self.num_blocks - 1))
    )
    mask = followers & (torch.rand(n, device=self.device) < p)
    lead_values = torch.zeros(t, n, self.heads, device=self.device)
    next_values = torch.zeros(t, n, self.heads, device=self.device)
    cols = mask.nonzero().squeeze(-1)
    if cols.numel():
      o = obs[:, cols]
      nxt = torch.cat([obs[1:], self._last_obs.unsqueeze(0)], dim=0)[:, cols]
      lead_values[:, cols] = self.critic(_as_leader(o))
      next_values[:, cols] = self.critic(_as_leader(nxt))
    not_done = 1.0 - st.dones.float()
    rewards = st.rewards if self.heads == 1 else self._h_rew
    returns = rewards + self.gamma * not_done * next_values
    adv = returns - lead_values
    if self.heads > 1:
      if mask.sum() > 1:
        return mask, lead_values, returns, self._combine(adv, mask)
      return mask, lead_values, returns, torch.zeros(t, n, 1, device=self.device)
    sel = adv[:, mask]
    if sel.numel() > 1:
      adv = (adv - sel.mean()) / (sel.std() + 1e-8)
    return mask, lead_values, returns, adv

  def _ppo_terms(self, logp, old_logp, adv, values, old_values, returns):
    ratio = torch.exp(logp - old_logp)
    surr = torch.max(
      -adv * ratio, -adv * ratio.clamp(1.0 - self.clip_param, 1.0 + self.clip_param)
    )
    # Summed over the value heads (one without multi-critic).
    value_err = (values - returns).pow(2)
    if self.use_clipped_value_loss:
      vc = old_values + (values - old_values).clamp(-self.clip_param, self.clip_param)
      value_err = torch.max(value_err, (vc - returns).pow(2))
    value_err = value_err.sum(-1)
    return surr, value_err, ratio

  def _bounds(self, mean: torch.Tensor) -> torch.Tensor:
    if self.bounds_coef <= 0.0:
      return torch.zeros(mean.shape[:-1], device=mean.device)
    hi = (mean - BOUND).clamp_min(0.0).pow(2)
    lo = (-BOUND - mean).clamp_min(0.0).pow(2)
    return (hi + lo).sum(-1)

  def _adapt_lr(self, kl: torch.Tensor) -> None:
    kl_mean = kl.mean()
    if self.is_multi_gpu:
      torch.distributed.all_reduce(kl_mean, op=torch.distributed.ReduceOp.SUM)
      kl_mean /= self.gpu_world_size
    kl_mean = float(kl_mean)
    if kl_mean > self.desired_kl * 2.0:
      self.learning_rate = max(1e-6, self.learning_rate / 1.5)
    elif 0.0 < kl_mean < self.desired_kl / 2.0:
      self.learning_rate = min(1e-2, self.learning_rate * 1.5)
    for group in self.optimizer.param_groups:
      group["lr"] = self.learning_rate

  # -- update ---------------------------------------------------------------
  def update(self) -> dict[str, float]:
    st = self.storage
    obs = st.observations  # [T, N]
    t, n = st.rewards.shape[:2]
    blocks = _blocks_of(obs)  # [T, N]
    mask, lead_values, off_returns, off_adv = self._leader_targets(obs, blocks)
    hidden0 = self._initial_hidden()
    old_mean, old_std = st.distribution_params
    dones = st.dones.view(t, n)
    # Value targets: per head with multi-critic.
    old_values = st.values if self.heads == 1 else self._h_val
    value_returns = st.returns if self.heads == 1 else self._h_ret

    ent_coef_block = self.entropy_coef + self.entropy_step * torch.arange(
      self.num_blocks, device=self.device, dtype=torch.float32
    )
    cols_per_mb = n // self.num_mini_batches
    stats = {
      k: 0.0
      for k in (
        "value",
        "surrogate",
        "entropy",
        "kl",
        "bounds",
        "off_surrogate",
        "off_value",
        "off_frac",
        "off_ratio",
      )
    }

    def h_of(cols):
      if hidden0 is None:
        return None
      if isinstance(hidden0, tuple):
        return tuple(h[:, cols].contiguous() for h in hidden0)
      return hidden0[:, cols].contiguous()

    for _ in range(self.num_learning_epochs):
      perm = torch.randperm(n, device=self.device)
      for k in range(self.num_mini_batches):
        cols = perm[k * cols_per_mb : (k + 1) * cols_per_mb]
        o = obs[:, cols]
        actions = st.actions[:, cols]
        adv = st.advantages[:, cols].squeeze(-1)
        if self.normalize_advantage_per_mini_batch:
          adv = (adv - adv.mean()) / (adv.std() + 1e-8)
        # On-policy: every sample for its own block.
        self.actor.sequence_forward(o, h_of(cols), dones[:, cols])
        # The distribution's mean (a heteroscedastic MLP also outputs the std).
        mean = self.actor.output_mean
        logp = self.actor.get_output_log_prob(actions)
        entropy = self.actor.output_entropy
        new_params = self.actor.output_distribution_params
        values = self.critic(o)
        surr, value_err, _ = self._ppo_terms(
          logp,
          st.actions_log_prob[:, cols].squeeze(-1),
          adv,
          values,
          old_values[:, cols],
          value_returns[:, cols],
        )
        b_loss = self._bounds(mean)
        ent = ent_coef_block[blocks[:, cols]] * entropy
        loss_sum = (
          surr + self.value_loss_coef * value_err - ent + self.bounds_coef * b_loss
        ).sum()
        count = surr.numel()
        with torch.no_grad():
          kl = self.actor.get_kl_divergence(
            (old_mean[:, cols], old_std[:, cols]), new_params
          )
        # Relabelled follower trajectories for the leader.
        off_cols = cols[mask[cols]]
        off_surr_mean = off_val_mean = off_ratio_mean = 0.0
        if off_cols.numel():
          lo = _as_leader(obs[:, off_cols])
          self.actor.sequence_forward(lo, h_of(off_cols), dones[:, off_cols])
          lmean = self.actor.output_mean
          lp = self.actor.get_output_log_prob(st.actions[:, off_cols])
          v = self.critic(lo)
          s, ve, r = self._ppo_terms(
            lp,
            st.actions_log_prob[:, off_cols].squeeze(-1),
            off_adv[:, off_cols].squeeze(-1),
            v,
            lead_values[:, off_cols],
            off_returns[:, off_cols],
          )
          loss_sum = (
            loss_sum
            + (
              s + self.value_loss_coef * ve + self.bounds_coef * self._bounds(lmean)
            ).sum()
          )
          count += s.numel()
          off_surr_mean, off_val_mean = s.mean().item(), ve.mean().item()
          off_ratio_mean = r.mean().item()
        loss = loss_sum / count

        if self.adaptive_lr and self.desired_kl is not None:
          self._adapt_lr(kl)
        self.optimizer.zero_grad()
        loss.backward()
        if self.is_multi_gpu:
          self.reduce_parameters()
        nn.utils.clip_grad_norm_(self.actor.parameters(), self.max_grad_norm)
        nn.utils.clip_grad_norm_(self.critic.parameters(), self.max_grad_norm)
        self.optimizer.step()

        stats["value"] += value_err.mean().item()
        stats["surrogate"] += surr.mean().item()
        stats["entropy"] += entropy.mean().item()
        stats["kl"] += kl.mean().item()
        stats["bounds"] += b_loss.mean().item()
        stats["off_surrogate"] += off_surr_mean
        stats["off_value"] += off_val_mean
        stats["off_frac"] += off_cols.numel() / cols.numel()
        stats["off_ratio"] += off_ratio_mean
    num_updates = self.num_learning_epochs * self.num_mini_batches
    out = {k: v / num_updates for k, v in stats.items()}
    if os.environ.get("WUJI_SAPG_DEBUG"):  # parameters must agree on every GPU
      with torch.no_grad():
        total = sum(
          float(p.double().sum()) for p in self.optimizer.param_groups[0]["params"]
        )
      print(
        f"[SAPG debug] rank {self.gpu_global_rank}: parameter sum {total:.10f}",
        flush=True,
      )
    out.update(self._block_rewards(blocks))
    if self.heads > 1:
      for j, name in enumerate(self.value_groups):
        out[f"mc_{name}_adv_share"] = float(self._head_adv_std[j])
        out[f"mc_{name}_step_reward"] = float(self._h_rew[..., j].mean())
        out[f"mc_{name}_active"] = float(self._h_active[j])
      self._h_active = None
    self.storage.clear()
    return out

  @torch.no_grad()
  def _block_rewards(self, blocks: torch.Tensor) -> dict[str, float]:
    """Mean step reward per block over this rollout (all GPUs; scaled)."""
    r = self.storage.rewards.reshape(-1)
    b = blocks.reshape(-1)
    sums = torch.zeros(self.num_blocks, device=self.device).index_add_(0, b, r)
    cnts = torch.zeros(self.num_blocks, device=self.device).index_add_(
      0, b, torch.ones_like(r)
    )
    if self.is_multi_gpu:
      torch.distributed.all_reduce(sums)
      torch.distributed.all_reduce(cnts)
    mean = sums / cnts.clamp(min=1)
    return {
      f"sapg_block{j}_step_reward": float(mean[j]) for j in range(self.num_blocks)
    }
