#!/usr/bin/env python
"""Check LeRobot installation and available modules."""

import os
import pkgutil

try:
    import lerobot
    print("✓ LeRobot installed")
    version = getattr(lerobot, '__version__', 'unknown')
    print(f"  Version: {version}")
    print(f"  Path: {os.path.dirname(lerobot.__file__)}")

    print("\nAvailable submodules:")
    for importer, modname, ispkg in pkgutil.iter_modules([os.path.dirname(lerobot.__file__)]):
        print(f"  - {modname}{'/' if ispkg else ''}")

    # Try to import common modules
    print("\nTrying to import common modules:")

    try:
        from lerobot.common.datasets.lerobot_dataset import LeRobotDataset
        print("  ✓ LeRobotDataset")
    except ImportError as e:
        print(f"  ✗ LeRobotDataset: {e}")

    try:
        from lerobot.common.policies.act import ACTPolicy
        print("  ✓ ACTPolicy (old path)")
    except ImportError as e:
        print(f"  ✗ ACTPolicy (old path): {e}")

    # Check if new lerobot directory exists
    lerobot_repo = "/Users/minhaenglee/results/lerobot"
    if os.path.exists(lerobot_repo):
        print(f"\n✓ LeRobot repository found at: {lerobot_repo}")
        print("  This is the development version with all policies")
    else:
        print(f"\n✗ LeRobot repository not found at: {lerobot_repo}")

except ImportError as e:
    print(f"✗ LeRobot not installed: {e}")
