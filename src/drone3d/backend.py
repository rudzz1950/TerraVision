# Copyright (c) 2026 Anirudh Bharadwaj. All rights reserved.
# SPDX-License-Identifier: LicenseRef-Proprietary

"""Optional acceleration for editable installs."""

import os
from importlib import import_module

enabled = os.environ.get("DRONE3D_NATIVE", "1") != "0"
cpu = None
if enabled:
    try:
        cpu = import_module("drone3d._native")
    except ModuleNotFoundError as exc:
        if exc.name != "drone3d._native":
            raise
