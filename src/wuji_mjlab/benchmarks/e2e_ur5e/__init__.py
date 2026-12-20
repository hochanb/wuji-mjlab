# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Wuji Technology Co., Ltd.
"""E2E UR5e benchmark: pick an articulated object up from the table, bring it
to a goal pose and press it, with the UR5e and the Wuji Hand 2.

A fixed env, episode sets and metrics, independent of any training pipeline
(see README.md): spec.py (the definition), episodes.py (episode sets),
env.py (the env), metrics.py, evaluate.py (run a policy, report).
"""

from wuji_mjlab.benchmarks.e2e_ur5e.spec import VERSION

__all__ = ["VERSION"]
