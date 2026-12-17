# Copyright (c) 2026 Anirudh Bharadwaj. All rights reserved.
# SPDX-License-Identifier: LicenseRef-Proprietary

"""Execute only the selected mapping stages. Simulation is opt-in."""

from importlib import import_module

STAGES = {
    "labels": ("labels", "build_local_labels"),
    "classify": ("classify", "classify_stage"),
    "terrain": ("traversability", "build_traversability"),
    "clearance": ("clearance", "validate_route_clearance"),
    "simulate": ("simulate_nav", "run_navigation_suite"),
    "export": ("export_verify", "export_and_verify"),
}


def select(start, end):
    names = list(STAGES)
    if start not in names or end not in names or names.index(start) > names.index(end):
        raise ValueError("Choose an ordered range from " + ", ".join(names))
    return names[names.index(start) : names.index(end) + 1]


def run(stage, start, end, dry_run=False):
    for name in select(start, end):
        module, operation = STAGES[name]
        print(f"{name}  {stage}")
        if not dry_run:
            if not stage.is_dir():
                raise FileNotFoundError(stage)
            fn = getattr(import_module("." + module, __package__), operation)
            fn(stage)
