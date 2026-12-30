# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Wuji Technology Co., Ltd.
"""Distil a student from a privileged teacher (train_stages.py --teacher), as
ArtManip: the teacher's actor (LSTM and MLP) is kept frozen; a student
encoder (``StudentEncoder``: a per-step MLP, then a dilated causal temporal
convolution over the last ``--history`` steps of the env's "student"
observation group, e2e_ur5e.STUDENT_TERMS) learns to predict the teacher's
latent z of the privileged group (mean squared error), and the student's
prediction drives the frozen actor in the rollouts (the student is trained
on the states it visits, as DAgger).

The env is the teacher's (its task, training file's last stage or
``--stage``, hand model, perception and env overrides, from its run's
params), with the student group added. Updates: one Adam step a control
step on all envs. ``--teacher-rollout-iterations`` K: the teacher's own z
drives the first K iterations (the student still learns from them).
``--teacher-only``: no student, the teacher's z throughout (a reference run
for the metrics).

Logs (tensorboard, stdout) the latent error and the env's episode terms;
checkpoints hold the student encoder and its normalizer, and point to the
teacher.

Usage:
  CUDA_VISIBLE_DEVICES=0 pixi run python scripts/train/distill_student.py \\
    --teacher logs/rsl_rl/<experiment>/<run>/model_<it>.pt \\
    [--num-envs 8192] [--iterations 2000] [--history 50] [--run-name NAME]
"""

from __future__ import annotations

import argparse
import os
import shutil
from collections import defaultdict
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

import torch
import torch.nn as nn
import wuji_mjlab.tasks  # noqa: F401
from mjlab.envs import ManagerBasedRlEnv
from mjlab.utils.os import dump_yaml
from mjlab.utils.torch import configure_torch_backends
from rsl_rl.modules import EmpiricalNormalization
from torch.utils.tensorboard import SummaryWriter
from wuji_mjlab.rl.runner import WujiOnPolicyRunner
from wuji_mjlab.rl.sapg import SAPGVecEnvWrapper, sapg_train_cfg
from wuji_mjlab.tasks.reorient.config.wuji_hand2.e2e_ur5e import E2E_UR5E_TASKS
from wuji_mjlab.tasks.reorient.grasp_stage.schema import load_training
from wuji_mjlab.utils.override_utils import apply_overrides

STUDENT_GROUP = "student"


class StudentEncoder(nn.Module):
  """[N, H, D] observation history -> [N, latent]: each step through an MLP
  (``step_dims``), then ``layers`` causal 1-d convolutions (kernel
  ``kernel``, dilation 1, 2, 4, ..., ``channels`` wide), the last step's
  features through a head (``head_dims``) to the latent (ArtManip's student:
  [128, 64], 5 layers of 192, kernel 3, head [128], latent 16)."""

  def __init__(
    self,
    obs_dim: int,
    latent_dim: int = 16,
    step_dims: tuple[int, ...] = (128, 64),
    channels: int = 192,
    layers: int = 5,
    kernel: int = 3,
    head_dims: tuple[int, ...] = (128,),
  ) -> None:
    super().__init__()
    mlp, d = [], obs_dim
    for h in step_dims:
      mlp += [nn.Linear(d, h), nn.ELU()]
      d = h
    self.step = nn.Sequential(*mlp)
    self.convs = nn.ModuleList()
    self.pads = []
    for i in range(layers):
      dilation = 2**i
      self.convs.append(nn.Conv1d(d, channels, kernel, dilation=dilation))
      self.pads.append((kernel - 1) * dilation)
      d = channels
    head = []
    for h in head_dims:
      head += [nn.Linear(d, h), nn.ELU()]
      d = h
    self.head = nn.Sequential(*head, nn.Linear(d, latent_dim))

  def forward(self, hist: torch.Tensor) -> torch.Tensor:
    x = self.step(hist).transpose(1, 2)  # [N, C, H]
    for conv, pad in zip(self.convs, self.pads, strict=True):
      x = nn.functional.elu(conv(nn.functional.pad(x, (pad, 0))))
    return self.head(x[..., -1])


class Student(nn.Module):
  """The student's latent encoder with its observation normalizer."""

  def __init__(self, obs_dim: int, latent_dim: int, **encoder_kwargs) -> None:
    super().__init__()
    self.normalizer = EmpiricalNormalization(obs_dim)
    self.encoder = StudentEncoder(obs_dim, latent_dim, **encoder_kwargs)

  def forward(self, hist: torch.Tensor) -> torch.Tensor:
    n, h, d = hist.shape
    x = self.normalizer(hist.reshape(n * h, d)).reshape(n, h, d)
    return self.encoder(x)


def _teacher_run(teacher: Path) -> dict:
  from wuji_mjlab.rl import onnx_export as ox

  params = teacher.parent / "params"
  load = lambda name: ox._load_yaml(str(params / name)) or {}  # noqa: E731
  run = {
    "launch": load("launch.yaml"),
    "agent": load("agent.yaml"),
    "sapg": load("sapg.yaml"),
  }
  if not run["sapg"].get("encode_groups"):
    raise SystemExit(f"{teacher}: not a teacher (no encoded groups in sapg.yaml)")
  return run


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
  parser.add_argument("--teacher", required=True, help="the teacher's checkpoint")
  parser.add_argument("--num-envs", type=int, default=8192)
  parser.add_argument("--iterations", type=int, default=2000)
  parser.add_argument("--steps-per-iteration", type=int, default=24)
  parser.add_argument("--history", type=int, default=50)
  parser.add_argument("--lr", type=float, default=3e-4)
  parser.add_argument(
    "--training",
    default=None,
    help="the teacher's training file (default: as its run's launch.yaml records)",
  )
  parser.add_argument("--stage", type=int, default=-1, help="training file stage")
  parser.add_argument("--teacher-rollout-iterations", type=int, default=0)
  parser.add_argument("--teacher-only", action="store_true")
  parser.add_argument("--save-interval", type=int, default=100)
  parser.add_argument("--run-name", default="")
  parser.add_argument("--seed", type=int, default=0)
  args = parser.parse_args()

  teacher = Path(args.teacher).resolve()
  run = _teacher_run(teacher)
  launch = run["launch"]
  task = launch["task"]
  if task not in E2E_UR5E_TASKS:
    raise SystemExit(f"distill: the e2e ur5e tasks only, not {task!r}")
  device = "cuda:0" if torch.cuda.is_available() else "cpu"
  os.environ.setdefault("MUJOCO_GL", "egl")
  configure_torch_backends()
  torch.manual_seed(args.seed)

  training_path = args.training or launch.get("training")
  if not training_path:
    raise SystemExit("distill: --training (the teacher's run does not record it)")
  training = load_training(training_path)
  stage = args.stage % len(training.stages)
  build, experiment = E2E_UR5E_TASKS[task]
  env_cfg = build(
    training,
    stage,
    glove=bool(launch.get("glove")),
    perception=launch.get("perception") or "full",
    student_history=args.history,
  )
  apply_overrides({"env": env_cfg}, list(launch.get("env_overrides") or []))
  env_cfg.scene.num_envs = args.num_envs
  env_cfg.seed = args.seed

  name = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
  name += f"_{args.run_name}" if args.run_name else ""
  log_dir = Path("logs") / "rsl_rl" / f"{experiment}_student" / name
  (log_dir / "params").mkdir(parents=True, exist_ok=True)
  for f in (teacher.parent / "params").glob("*.yaml"):
    shutil.copy(f, log_dir / "params" / f"teacher_{f.name}")
  dump_yaml(log_dir / "params" / "env.yaml", asdict(env_cfg))
  dump_yaml(
    log_dir / "params" / "distill.yaml", {**vars(args), "teacher": str(teacher)}
  )

  env = ManagerBasedRlEnv(cfg=env_cfg, device=device)
  sapg = run["sapg"]
  wrapped = SAPGVecEnvWrapper(env, num_blocks=sapg["num_blocks"], leader_only=True)
  train_cfg = sapg_train_cfg(dict(run["agent"]), **sapg)
  train_cfg["logger"] = "tensorboard"
  runner = WujiOnPolicyRunner(wrapped, train_cfg, None, device)
  runner.load(str(teacher), load_cfg={"actor": True}, strict=True, map_location=device)
  actor = runner.alg.actor
  actor.eval()
  for p in actor.parameters():
    p.requires_grad_(False)

  obs = wrapped.get_observations()
  hist_dim = obs[STUDENT_GROUP].shape[-1]
  latent_dim = actor.encode(obs).shape[-1]
  student = Student(hist_dim, latent_dim).to(device)
  opt = torch.optim.Adam(student.encoder.parameters(), lr=args.lr)
  writer = SummaryWriter(str(log_dir))
  print(
    f"[INFO] distilling {teacher} ({task}, stage {stage}, perception "
    f"{launch.get('perception')}): student history {args.history} x {hist_dim}, "
    f"latent {latent_dim}, {args.num_envs} envs -> {log_dir}",
    flush=True,
  )

  def save(it: int) -> None:
    torch.save(
      {
        "student_state_dict": student.state_dict(),
        "hist_dim": hist_dim,
        "latent_dim": latent_dim,
        "history": args.history,
        "teacher": str(teacher),
        "iter": it,
      },
      log_dir / f"student_{it}.pt",
    )

  actor.reset()
  for it in range(args.iterations):
    use_teacher = args.teacher_only or it < args.teacher_rollout_iterations
    stats: dict[str, list[float]] = defaultdict(list)
    for _ in range(args.steps_per_iteration):
      with torch.no_grad():
        z_t = actor.encode(obs)
      hist = obs[STUDENT_GROUP]
      if args.teacher_only:
        z_s = z_t
      else:
        student.normalizer.update(hist.reshape(-1, hist_dim))
        z_s = student(hist)
        loss = (z_s - z_t).square().mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(student.encoder.parameters(), 1.0)
        opt.step()
        stats["latent_mse"].append(loss.item())
        stats["latent_rel_error"].append(
          ((z_s - z_t).square().sum(-1) / z_t.square().sum(-1).clamp_min(1e-6))
          .mean()
          .item()
        )
      with torch.no_grad():
        actions = actor.act_with_latent(obs, z_t if use_teacher else z_s.detach())
        obs, rewards, dones, extras = wrapped.step(actions)
        actor.reset(dones)
      stats["reward"].append(rewards.mean().item())
      for k, v in (extras.get("log") or {}).items():
        v = v.float().mean() if isinstance(v, torch.Tensor) else v
        stats[k].append(float(v))
    means = {k: sum(v) / len(v) for k, v in stats.items()}
    for k, v in means.items():
      writer.add_scalar(k if "/" in k else f"Distill/{k}", v, it)
    shown = {
      k: round(v, 4)
      for k, v in means.items()
      if k in ("latent_mse", "latent_rel_error", "reward")
      or k.startswith(("Metrics/object_goal", "Episode_Termination"))
    }
    print(
      f"[distill] it {it} {'teacher z' if use_teacher else 'student z'} {shown}",
      flush=True,
    )
    if not args.teacher_only and ((it + 1) % args.save_interval == 0):
      save(it)
  if not args.teacher_only:
    save(args.iterations - 1)
  writer.close()
  env.close()


if __name__ == "__main__":
  main()
