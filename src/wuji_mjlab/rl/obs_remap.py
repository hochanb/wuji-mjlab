# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Wuji Technology Co., Ltd.
"""Observations matched by term name between tasks whose layouts differ
(e.g. the e2e table_to_align policy, without the goal grasp's terms, and
table_to_actuate's env, with them).

A layout is ``grasp_stage.mdp.observation_layout``'s (per group, each term's
slice), as a run keeps it in ``params/obs_layout_stage*.yaml``. A model reads
its groups concatenated in order (rsl_rl ``obs_groups``, e.g. the actor
``("policy", "privileged")``).

- ``ObsRemap``: a model trained on one layout run on an env with another:
  each of its groups gathered from the env's same group by term name (every
  term it reads must be there, with the same width).
- ``remap_state``: a checkpoint's model as the start of a model on another
  layout (train_stages.py --init-from): the first layer's input columns and
  the observation normaliser follow the terms; terms new to it, and inputs
  constant in its run (normaliser std ~ 0: their values carried nothing, and
  would be scaled ~100x), start ignored (zero weights) with their normaliser
  set from a batch of the new env's observations (the loaded normaliser's
  count makes its running update slow).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import yaml

# The layer reading the normalised observation: an LSTM actor's input
# weights (rl/sapg.py SAPGRNNModel), else the MLP's first layer.
FIRST_LAYERS = ("rnn.rnn.weight_ih_l0", "mlp.0.weight")
# An input whose normaliser std is below this in the source run was constant
# there (e.g. the always-grasped latch of a held start).
CONSTANT_STD = 1e-4


def run_layout(checkpoint: str | Path) -> dict[str, list[dict]]:
  """The observation layout of ``checkpoint``'s run (its last stage's)."""
  files = sorted((Path(checkpoint).parent / "params").glob("obs_layout_stage*.yaml"))
  if not files:
    raise FileNotFoundError(
      f"{checkpoint}: no params/obs_layout_stage*.yaml in its run"
    )
  return yaml.safe_load(files[-1].read_text())


def _terms(layout: dict, groups) -> list[tuple[str, str, int, int]]:
  """(group, term, start, width) in the models' concatenated input."""
  out, offset = [], 0
  for g in groups:
    for t in layout[g]:
      lo, hi = t["slice"]
      out.append((g, t["term"], offset + lo, hi - lo))
    offset += layout[g][-1]["slice"][1] if layout[g] else 0
  return out


def column_map(src: dict, dst: dict, groups) -> np.ndarray:
  """For each input column of a model on ``dst``: its column on ``src``, or
  -1 (a term ``src`` lacks)."""
  theirs = {(g, n): (s, w) for g, n, s, w in _terms(src, groups)}
  cols = []
  for g, n, _, w in _terms(dst, groups):
    if (g, n) in theirs:
      s0, w0 = theirs[(g, n)]
      if w0 != w:
        raise ValueError(f"observation {g}/{n}: width {w0} in the source, {w} here")
      cols += range(s0, s0 + w)
    else:
      cols += [-1] * w
  return np.asarray(cols)


def remap_state(
  state: dict, src: dict, dst: dict, groups, obs: torch.Tensor | None = None
) -> tuple[dict, list[int]]:
  """``state`` (a model's state dict on ``src``) for a model on ``dst``: the
  first layer's observation columns (FIRST_LAYERS; columns past the
  observation, e.g. SAPG's block vector, kept) and the normaliser by term;
  new and constant inputs ignored, their normaliser from ``obs`` ([N, D] on
  ``dst``; mean 0, std 1 without it or where it is constant too). Returns
  the new state and the ignored inputs."""
  cols = column_map(src, dst, groups)
  n_src = int(state["obs_normalizer._mean"].shape[-1])
  first = FIRST_LAYERS[0] if FIRST_LAYERS[0] in state else FIRST_LAYERS[1]
  w = state[first]
  new_w = torch.zeros(
    w.shape[0], len(cols) + w.shape[1] - n_src, dtype=w.dtype, device=w.device
  )
  have = torch.as_tensor(np.nonzero(cols >= 0)[0], device=w.device)
  src_cols = torch.as_tensor(cols[cols >= 0], device=w.device)
  new_w[:, have] = w[:, src_cols]
  new_w[:, len(cols) :] = w[:, n_src:]
  out = dict(state)
  out[first] = new_w
  for key, fill in (("_mean", 0.0), ("_var", 1.0), ("_std", 1.0)):
    old = state[f"obs_normalizer.{key}"]
    new = torch.full((1, len(cols)), fill, dtype=old.dtype, device=old.device)
    new[0, have] = old[0, src_cols]
    out[f"obs_normalizer.{key}"] = new
  const = (out["obs_normalizer._std"][0] < CONSTANT_STD).nonzero().flatten()
  out[first][:, const] = 0.0
  ignored = sorted(set(np.nonzero(cols < 0)[0].tolist()) | set(const.tolist()))
  idx = torch.as_tensor(ignored, dtype=torch.long, device=w.device)
  mean, var = torch.zeros(len(idx)), torch.ones(len(idx))
  if obs is not None and len(idx):
    x = obs[:, idx.to(obs.device)].float().cpu()
    m, v = x.mean(0), x.var(0, unbiased=False)
    live = v.sqrt() >= CONSTANT_STD
    mean[live], var[live] = m[live], v[live]
  for key, val in (("_mean", mean), ("_var", var), ("_std", var.sqrt())):
    t = out[f"obs_normalizer.{key}"]
    t[0, idx] = val.to(t.device, t.dtype)
  return out, ignored


class ObsRemap:
  """A model's groups gathered from an env's observations by term name:
  ``ObsRemap(model_layout, env_layout, groups)(obs)`` -> the model's
  observation dict (``obs``: the env's, group name -> [N, D])."""

  def __init__(
    self, model: dict, env: dict, groups, device: str | torch.device = "cpu"
  ):
    self.index = {}
    for g in groups:
      cols = column_map(env, model, (g,))
      if (cols < 0).any():
        have = {t["term"] for t in env[g]}
        missing = [t["term"] for t in model[g] if t["term"] not in have]
        raise ValueError(f"observation group {g}: the env lacks {missing}")
      self.index[g] = torch.as_tensor(cols, device=device)

  def __call__(self, obs):
    return {g: obs[g][:, idx] for g, idx in self.index.items()}
