# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Wuji Technology Co., Ltd.
"""E2E task terms (observations, rewards, terminations, events).

The base env is the grasp stage's; its terms live in
``wuji_mjlab.tasks.reorient.grasp_stage.mdp``. Terms that only the e2e task
uses go here, and ``config/wuji_hand2/e2e.py`` wires them into the env.
"""

from __future__ import annotations
