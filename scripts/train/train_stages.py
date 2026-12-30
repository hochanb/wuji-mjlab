# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Wuji Technology Co., Ltd.
"""Train a grasp-stage task with SAPG (or PPO) through the stages of a training
file.

``--task`` picks the env built for each stage: ``grasp_stage`` (default),
``e2e`` (config/wuji_hand2/e2e.py, the grasp-stage env with the e2e changes)
``e2e_ur5e`` (config/wuji_hand2/e2e_ur5e.py, the hand on a UR5e holding
the stage's object), ``e2e_ur5e_pickup`` (the same, picking the object up
off the table only) or ``e2e_ur5e_pregrasp`` (picking it up, then the full
task), or the e2e tasks by name (e2e_ur5e.E2E_UR5E_TASKS): ``table_to_align``
(pick up from the table, then the goal pose), ``grasp_to_actuate`` (held
start: goal grasp, goal pose, press) and ``table_to_actuate`` (pick up,
then the goal grasp, goal pose and press), each logging under its own
experiment name.

Each stage gets a freshly built env (``env.close()`` then a new env for the
next stage's objects and grasps); the policy, optimiser and iteration count
carry over, and a checkpoint is written at every stage switch. All stages
are validated before the first env is built.

``--process-per-stage`` runs each stage in fresh worker processes (same log
dir, resuming from the previous stage's checkpoint), so no GPU memory is
held over from one stage's env to the next.
With ``--gpu-ids 0,1`` one worker per GPU trains a single policy (rsl_rl
multi-GPU, like ``train_rsl_rl.py``); ``env.scene.num_envs`` is per GPU.
The wrist is fixed at the mount unless ``--wrist`` adds the actuated wrist.
Algorithm: SAPG over 4 policies by default (rl/sapg.py: one shared actor and
critic conditioned on a learned per-block vector, block 0 the leader that is
evaluated and deployed, followers' data relabelled for the leader); ``--sapg M``
sets the block count (a multiple of the GPU count, ``env.scene.num_envs`` per
GPU divisible by the blocks on it), ``--sapg 0`` trains plain PPO;
the SAPG actor is an LSTM (SimToolReal's) unless ``--no-lstm``. Block j's
entropy coefficient is ``j * --sapg-entropy-step`` (0.0025): none for the
leader, 0.0025 / 0.005 / 0.0075 for the followers with 4 blocks (SAPG's
entropy variant, lambda_ent * follower index); with SAPG the agent's own
``entropy_coef`` defaults to 0 (an ``agent.algorithm.entropy_coef=`` override
adds to every block).
``--resume <model.pt>`` continues a training from a checkpoint of it (the
stages before the checkpoint's iteration are skipped; logs go to a new run).
On the e2e ur5e tasks ``--perception`` sets what the policy knows of the
object (e2e_ur5e.PERCEPTION: full / tracked / initial; default tracked);
``--teacher`` trains a privileged teacher (ArtManip's): the actor also
reads the privileged group, through an encoder to a 16-d latent (rl/sapg.py);
a student is distilled from it with scripts/train/distill_student.py.

Usage:
  CUDA_VISIBLE_DEVICES=0 pixi run train-stages \\
    [--task grasp_stage|e2e] [--training <training.yaml>] [--gpu-ids 0,1] \\
    [--wrist] [--sapg M] \\
    [env.<path>=<value> ...] [agent.<path>=<value> ...]
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import os
import shutil
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import wuji_mjlab.tasks  # noqa: F401
import yaml
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import load_rl_cfg
from mjlab.utils.os import dump_yaml
from mjlab.utils.torch import configure_torch_backends
from wuji_mjlab.rl.obs_remap import remap_state, run_layout
from wuji_mjlab.rl.runner import WujiOnPolicyRunner
from wuji_mjlab.rl.sapg import SAPGVecEnvWrapper, sapg_train_cfg
from wuji_mjlab.tasks.reorient.config.wuji_hand2.e2e import TASK as E2E_TASK
from wuji_mjlab.tasks.reorient.config.wuji_hand2.e2e import build_e2e_env_cfg
from wuji_mjlab.tasks.reorient.config.wuji_hand2.e2e_ur5e import (
  DEFAULT_GLOVE,
  DEFAULT_PERCEPTION,
  DEFAULT_VALUE_GROUPS,
  E2E_UR5E_TASKS,
  VALUE_GROUPS,
  build_e2e_ur5e_pickup_stage_env_cfg,
  build_e2e_ur5e_pregrasp_stage_env_cfg,
  build_e2e_ur5e_stage_env_cfg,
)
from wuji_mjlab.tasks.reorient.config.wuji_hand2.e2e_ur5e import TASK as E2E_UR5E_TASK
from wuji_mjlab.tasks.reorient.config.wuji_hand2.grasp_stage import (
  EXAMPLE_TRAINING,
  build_stage_env_cfg,
)
from wuji_mjlab.tasks.reorient.grasp_stage.mdp import observation_layout
from wuji_mjlab.tasks.reorient.grasp_stage.schema import (
  grasp_set_file,
  load_grasp_set,
  load_training,
)
from wuji_mjlab.utils.override_utils import apply_overrides

# --task: (registered task id for the agent cfg, per-stage env cfg builder).
TASKS = {
  "grasp_stage": ("WujiHand2_GraspStage_50Hz", build_stage_env_cfg),
  "e2e": (E2E_TASK, build_e2e_env_cfg),
  "e2e_ur5e": (E2E_UR5E_TASK, build_e2e_ur5e_stage_env_cfg),
  "e2e_ur5e_pickup": (E2E_UR5E_TASK, build_e2e_ur5e_pickup_stage_env_cfg),
  "e2e_ur5e_pregrasp": (E2E_UR5E_TASK, build_e2e_ur5e_pregrasp_stage_env_cfg),
  # The e2e tasks by name (e2e_ur5e = grasp_to_actuate and e2e_ur5e_pregrasp
  # = table_to_actuate, under their own experiment names).
  **{name: (E2E_UR5E_TASK, build) for name, (build, _) in E2E_UR5E_TASKS.items()},
}
# Experiment names (log dirs) of tasks that do not log under their agent cfg's.
EXPERIMENTS = {name: exp for name, (_, exp) in E2E_UR5E_TASKS.items()}


def _sha256(path: Path) -> str:
  digest = hashlib.sha256()
  with open(path, "rb") as f:
    for block in iter(lambda: f.read(1 << 20), b""):
      digest.update(block)
  return digest.hexdigest()


def _plain_buffers(runner) -> None:
  """Clone module buffers made inside inference mode (the observation
  normalisers replace their std during rollouts) into normal tensors. A later
  ``learn`` broadcasts the parameters with ``load_state_dict`` on every GPU,
  which cannot write into inference tensors outside inference mode."""
  for module in vars(runner.alg).values():
    if not isinstance(module, torch.nn.Module):
      continue
    for m in module.modules():
      for name, buf in m._buffers.items():
        if buf is not None and buf.is_inference():
          m._buffers[name] = buf.clone()


def _report_gpu_memory(what: str, rank: int) -> None:
  if rank == 0 and torch.cuda.is_available():
    free, total = torch.cuda.mem_get_info()
    print(
      f"[INFO] GPU memory, {what}: {(total - free) / 2**30:.1f} of "
      f"{total / 2**30:.1f} GiB in use (torch reserved "
      f"{torch.cuda.memory_reserved() / 2**30:.1f} GiB)",
      flush=True,
    )


def _train(
  training_path: str,
  agent_cfg,
  env_overrides: list[str],
  log_dir: Path,
  wrist: bool,
  resume: str | None = None,
  max_stages: int | None = None,
  glove: bool = False,
  task: str = "grasp_stage",
  sapg: dict | None = None,
  init_from: str | None = None,
  env_kwargs: dict | None = None,
) -> None:
  """Run every stage on this process's device (one call per GPU worker).
  With ``resume`` (a checkpoint of this training), continue from the
  iteration after the checkpoint's, skipping the stages before it. With
  ``init_from`` (a checkpoint of another training, e.g. another e2e task),
  start from its actor and critic (iteration 0, fresh optimiser), the
  observations matched by term name (rl/obs_remap.py)."""
  training = load_training(training_path)
  if torch.cuda.is_available():
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    os.environ["MUJOCO_EGL_DEVICE_ID"] = str(local_rank)
    device = f"cuda:{local_rank}"
  else:
    local_rank, device = 0, "cpu"
  rank = int(os.environ.get("RANK", "0"))
  agent_cfg.seed += local_rank  # distinct env randomness per worker
  os.environ.setdefault("MUJOCO_GL", "egl")
  configure_torch_backends()

  start_it = 0
  if resume is not None:
    start_it = (
      int(torch.load(resume, map_location="cpu", weights_only=False)["iter"]) + 1
    )
  ends = np.cumsum([s.advance_after_iterations for s in training.stages])
  runner, common_steps = None, start_it * agent_cfg.num_steps_per_env
  stages_run = 0
  for i, stage in enumerate(training.stages):
    if ends[i] <= start_it:
      continue  # done before the checkpoint
    if max_stages is not None and stages_run >= max_stages:
      break
    stages_run += 1
    iterations = int(ends[i] - max(start_it, ends[i] - stage.advance_after_iterations))
    env_cfg = TASKS[task][1](
      training, i, wrist=wrist, glove=glove, **(env_kwargs or {})
    )
    apply_overrides({"env": env_cfg}, env_overrides)
    env_cfg.seed = agent_cfg.seed + i
    if rank == 0:
      dump_yaml(log_dir / "params" / f"env_stage{i}_{stage.name}.yaml", asdict(env_cfg))
      print(f"[INFO] stage {i} '{stage.name}': {iterations} iterations")
    _report_gpu_memory(f"stage {i} before its env", rank)
    env = ManagerBasedRlEnv(cfg=env_cfg, device=device)
    _report_gpu_memory(f"stage {i} with its env", rank)
    if rank == 0:
      dump_yaml(
        log_dir / "params" / f"obs_layout_stage{i}_{stage.name}.yaml",
        observation_layout(env),
      )
    if sapg:
      wrapped = SAPGVecEnvWrapper(
        env,
        clip_actions=agent_cfg.clip_actions,
        num_blocks=sapg["num_blocks"],
        rank=rank,
        world_size=int(os.environ.get("WORLD_SIZE", "1")),
        reward_groups=sapg.get("value_groups"),
      )
    else:
      wrapped = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
    if runner is None:
      train_cfg = asdict(agent_cfg)
      if sapg:
        sapg_train_cfg(train_cfg, **sapg)
      runner = WujiOnPolicyRunner(wrapped, train_cfg, str(log_dir), device)
      runner.add_git_repo_to_log(__file__)
      if resume is not None:
        runner.load(resume, map_location=device)
        runner.current_learning_iteration = start_it
        env.common_step_counter = common_steps
      elif init_from is not None:
        loaded = torch.load(init_from, weights_only=False, map_location=device)
        src, dst = (
          run_layout(init_from),
          yaml.safe_load(yaml.safe_dump(observation_layout(env))),
        )
        ignored = {}
        for model, groups in agent_cfg.obs_groups.items():
          key = f"{model}_state_dict"
          loaded[key], ignored[model] = remap_state(loaded[key], src, dst, groups)
        runner.alg.load(loaded, {"actor": True, "critic": True}, True)
        if rank == 0:
          print(
            f"[INFO] actor and critic from {init_from}, observations matched "
            f"by term; inputs it lacked or held constant start ignored: "
            f"{ {k: len(v) for k, v in ignored.items()} }",
            flush=True,
          )
    else:
      # Same env count and observation layout: keep the policy and storage.
      runner.env = wrapped
      env.max_common_steps = agent_cfg.max_iterations * agent_cfg.num_steps_per_env
      env.common_step_counter = common_steps  # time-ramped terms carry on
    _plain_buffers(runner)
    runner.learn(iterations, init_at_random_ep_len=True)
    if rank == 0:
      runner.save(
        str(
          log_dir
          / f"model_{runner.current_learning_iteration}_stage{i}_{stage.name}.pt"
        )
      )
    runner.current_learning_iteration += 1  # the next stage starts a new iteration
    common_steps = env.common_step_counter
    env.close()
    # Let the env (simulation, CUDA graphs and their memory pools) go before
    # the next stage builds its own: the runner and the wrapper still hold it,
    # and with both alive a large env count runs out of GPU memory.
    runner.env = None
    del wrapped, env
    gc.collect()
    if torch.cuda.is_available():
      torch.cuda.synchronize()
      torch.cuda.empty_cache()


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
  parser.add_argument("--task", choices=sorted(TASKS), default="grasp_stage")
  parser.add_argument("--training", default=str(EXAMPLE_TRAINING))
  parser.add_argument(
    "--gpu-ids",
    default=None,
    help="comma-separated GPU ids for multi-GPU training, e.g. 0,1 "
    "(default: one process on the visible device)",
  )
  parser.add_argument(
    "--wrist",
    action="store_true",
    help="train with the actuated wrist (default: wrist fixed at the mount)",
  )
  parser.add_argument(
    "--glove",
    action=argparse.BooleanOptionalAction,
    default=None,
    help="put the glove covers on the hand (soft covers on hard links); on the "
    "e2e ur5e tasks: the WUJI Hand 2.2 with its glove (upstream wuji-mjlab's "
    "model) instead of the older hand (--no-glove; then the *_noglove training "
    "files). Default: on for the e2e ur5e tasks (e2e_ur5e.DEFAULT_GLOVE), "
    "off otherwise",
  )
  parser.add_argument(
    "--process-per-stage",
    action="store_true",
    help="run every stage in fresh worker processes (resuming from the previous "
    "stage's checkpoint, same log dir): all GPU memory is returned between "
    "stages",
  )
  parser.add_argument(
    "--sapg",
    type=int,
    default=4,
    metavar="M",
    help="SAPG over M policies (rl/sapg.py; M a multiple of the GPU count, "
    "block 0 the leader); 0: PPO",
  )
  parser.add_argument(
    "--lstm",
    action=argparse.BooleanOptionalAction,
    default=None,
    help="an LSTM actor (1024 units, layer norm, before the MLP; rl/sapg.py "
    "SAPGRNNModel), as SimToolReal; the critic stays an MLP. Default: on "
    "with SAPG (--no-lstm: the MLP actor); SAPG only",
  )
  parser.add_argument("--sapg-embed-dim", type=int, default=32)
  parser.add_argument("--sapg-off-ratio", type=float, default=1.0)
  parser.add_argument(
    "--sapg-entropy-step",
    type=float,
    default=0.0025,
    help="block j's entropy coefficient: j * this (+ the agent's entropy_coef, "
    "0 with SAPG unless overridden); default with 4 blocks: leader 0, "
    "followers 0.0025, 0.005, 0.0075",
  )
  parser.add_argument(
    "--value-groups",
    default=None,
    choices=(*sorted(VALUE_GROUPS), "none"),
    help="multi-critic (rl/sapg.py): one critic output per reward group of "
    "this preset (e2e_ur5e.VALUE_GROUPS), each group's advantages normalized "
    "on their own; SAPG only. Default: e2e on the gated-reward e2e ur5e tasks "
    "with SAPG (DEFAULT_VALUE_GROUPS); none: one critic",
  )
  parser.add_argument(
    "--init-from",
    default=None,
    help="checkpoint of another training (e.g. table_to_align or "
    "grasp_to_actuate for table_to_actuate): start from its actor and critic "
    "at iteration 0, observations matched by term name (terms it lacked, and "
    "inputs constant in it, start ignored)",
  )
  parser.add_argument(
    "--resume",
    default=None,
    help="checkpoint of this training: continue after its iteration (new log dir)",
  )
  parser.add_argument(
    "--perception",
    choices=("full", "tracked", "initial"),
    default=None,
    help="e2e ur5e tasks: what the policy knows of the object "
    "(e2e_ur5e.PERCEPTION; default tracked)",
  )
  parser.add_argument(
    "--teacher",
    action="store_true",
    help="a privileged teacher: the actor also reads the privileged group, "
    "encoded to a latent (SAPG only; distill a student with "
    "scripts/train/distill_student.py)",
  )
  args, overrides = parser.parse_known_args()
  if args.lstm and args.sapg <= 0:
    raise SystemExit("--lstm: with SAPG only (--sapg M, M > 0)")
  if args.lstm is None:
    args.lstm = args.sapg > 0
  if args.teacher and args.sapg <= 0:
    raise SystemExit("--teacher: with SAPG only")
  env_kwargs = {}
  if args.task in E2E_UR5E_TASKS:
    env_kwargs["perception"] = args.perception or DEFAULT_PERCEPTION
  elif args.perception is not None:
    raise SystemExit("--perception: the e2e ur5e tasks only")
  if args.glove is None:
    args.glove = DEFAULT_GLOVE if args.task in E2E_UR5E_TASKS else False
  if args.value_groups is None and args.sapg > 0:
    args.value_groups = DEFAULT_VALUE_GROUPS.get(args.task)
  if args.value_groups == "none":
    args.value_groups = None
  if args.value_groups and args.sapg <= 0:
    raise SystemExit("--value-groups: with SAPG only (--sapg M, M > 0)")
  env_overrides = [o for o in overrides if o.startswith("env.")]
  agent_overrides = [o for o in overrides if o.startswith("agent.")]
  if len(env_overrides) + len(agent_overrides) != len(overrides):
    raise SystemExit(f"Overrides must start with env. or agent.: {overrides}")
  gpu_ids = [int(g) for g in args.gpu_ids.split(",")] if args.gpu_ids else None
  wrist = args.wrist

  training = load_training(args.training)  # validates every stage up front
  agent_cfg = load_rl_cfg(TASKS[args.task][0])
  if args.task in EXPERIMENTS:
    agent_cfg.experiment_name = EXPERIMENTS[args.task]
  agent_cfg.logger = "tensorboard"
  agent_cfg.upload_model = False
  if args.sapg > 0:
    agent_cfg.algorithm.entropy_coef = 0.0  # the blocks' own coefficients
  if args.teacher:
    agent_cfg.obs_groups = {
      **agent_cfg.obs_groups,
      "actor": (*agent_cfg.obs_groups["actor"], "privileged"),
    }
  apply_overrides({"agent": agent_cfg}, agent_overrides)
  agent_cfg.max_iterations = training.total_iterations

  name = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
  if agent_cfg.run_name:
    name += f"_{agent_cfg.run_name}"
  log_dir = Path("logs") / "rsl_rl" / agent_cfg.experiment_name / name
  (log_dir / "params").mkdir(parents=True, exist_ok=True)
  shutil.copy(training.path, log_dir / "params" / "training.yaml")
  # Object files are copied; grasp sets (possibly millions of grasps) are
  # recorded by path, checksum and size instead.
  records = []
  for stage in training.stages:
    for obj in stage.objects:
      dst = log_dir / "params" / "objects" / obj.name
      dst.mkdir(parents=True, exist_ok=True)
      shutil.copy(obj.folder / "object.yaml", dst / "object.yaml")
      for role, folders in (
        ("init", stage.init_set_folders[obj.name]),
        ("goal", stage.goal_set_folders[obj.name]),
      ):
        for folder in folders:
          path = grasp_set_file(folder)
          records.append(
            {
              "stage": stage.name,
              "object": obj.name,
              "role": role,
              "file": str(path),
              "sha256": _sha256(path),
              "bytes": path.stat().st_size,
              "grasps": len(load_grasp_set(folder, training.hand)),
            }
          )
  dump_yaml(log_dir / "params" / "grasp_sets.yaml", {"grasp_sets": records})
  dump_yaml(log_dir / "params" / "agent.yaml", asdict(agent_cfg))
  dump_yaml(
    log_dir / "params" / "launch.yaml",
    {
      "task": args.task,
      "training": str(Path(training.path).resolve()),
      "wrist": wrist,
      "glove": args.glove,
      "process_per_stage": args.process_per_stage,
      "gpu_ids": gpu_ids,
      "env_overrides": env_overrides,
      "sapg": args.sapg,
      "lstm": args.lstm,
      "value_groups": args.value_groups,
      "init_from": args.init_from,
      "perception": env_kwargs.get("perception"),
      "teacher": args.teacher,
    },
  )
  sapg = None
  if args.sapg > 0:
    sapg = {
      "num_blocks": args.sapg,
      "embed_dim": args.sapg_embed_dim,
      "off_ratio": args.sapg_off_ratio,
      "entropy_step": args.sapg_entropy_step,
      "recurrent": args.lstm,
    }
    if args.teacher:
      sapg["encode_groups"] = ["privileged"]
    if args.value_groups:
      sapg["value_groups"] = dict(VALUE_GROUPS[args.value_groups])
    n_gpus = len(gpu_ids) if gpu_ids else 1
    if args.sapg % n_gpus:
      raise SystemExit(f"SAPG: {args.sapg} blocks are not a multiple of {n_gpus} GPUs")
    dump_yaml(log_dir / "params" / "sapg.yaml", sapg)
  print(
    f"[INFO] task {args.task}, {len(training.stages)} stage(s), "
    f"{training.total_iterations} "
    f"iterations, wrist {'actuated' if wrist else 'fixed'}, "
    f"{'glove' if args.glove else 'bare hand'}, "
    f"GPUs {gpu_ids or 'default'}, "
    f"{f'SAPG over {args.sapg} policies' if sapg else 'PPO'}, logging to {log_dir}"
  )

  def run(resume: str | None, max_stages: int | None) -> None:
    train_args = (
      str(training.path),
      agent_cfg,
      env_overrides,
      log_dir,
      wrist,
      resume,
      max_stages,
      args.glove,
      args.task,
      sapg,
      args.init_from,
      env_kwargs,
    )
    if not args.process_per_stage and (gpu_ids is None or len(gpu_ids) == 1):
      if gpu_ids:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_ids[0])
      _train(*train_args)
      return
    import logging

    import torchrunx

    ids = gpu_ids or [int(os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0])]
    os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(map(str, ids))
    os.environ["MUJOCO_GL"] = "egl"
    os.environ.setdefault("TORCHRUNX_LOG_DIR", str(log_dir / "torchrunx"))
    logging.basicConfig(level=logging.INFO)
    print(f"[INFO] Launching training with {len(ids)} GPUs", flush=True)
    torchrunx.Launcher(
      hostnames=["localhost"],
      workers_per_host=len(ids),
      backend=None,
      copy_env_vars=torchrunx.DEFAULT_ENV_VARS_FOR_COPY
      + (
        "MUJOCO*",
        "WUJI_ACTION_DIAGNOSTICS",
        "WUJI_SIM_CHUNK_SIZE",
        "WUJI_SAPG_DEBUG",
      ),
    ).run(_train, *train_args)

  if not args.process_per_stage:
    run(args.resume, None)
    return
  # One stage per launch; the next resumes from the stage-end checkpoint.
  ends = np.cumsum([s.advance_after_iterations for s in training.stages])
  resume = args.resume
  start = 0
  if resume is not None:
    start = int(torch.load(resume, map_location="cpu", weights_only=False)["iter"]) + 1
  for i, stage in enumerate(training.stages):
    if ends[i] <= start:
      continue
    run(resume, 1)
    resume = str(log_dir / f"model_{int(ends[i]) - 1}_stage{i}_{stage.name}.pt")
    if not Path(resume).exists():
      raise SystemExit(f"stage {i} '{stage.name}' left no checkpoint {resume}")


if __name__ == "__main__":
  main()
