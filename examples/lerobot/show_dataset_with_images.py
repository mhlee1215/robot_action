"""Visualize the test dataset with images."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent.parent / "src"))

from my_mujoco.batch_visualizer import BatchVisualizer

dataset_path = Path(__file__).parent.parent.parent / "results/lerobot/datasets_v3/test_with_images"
viz = BatchVisualizer(dataset_path)

state_names = [
    'J0', 'J1', 'J2', 'J3', 'J4', 'J5',
    'dJ0', 'dJ1', 'dJ2', 'dJ3', 'dJ4', 'dJ5',
    'EE_X', 'EE_Y', 'EE_Z',
    'T_X', 'T_Y', 'T_Z',
    'Dist', 'Time', 'Succ', 'Rew'
]

action_names = ['J0_cmd', 'J1_cmd', 'J2_cmd', 'J3_cmd', 'J4_cmd', 'J5_cmd']

# Visualize frames from both episodes
print("\nVisualizing frames with images...")
for frame_idx in [0, 25, 49, 50, 75, 99]:
    print(f"  Frame {frame_idx}...")
    viz.visualize_frame(frame_idx, state_names, action_names, save=True)

print(f'\n✓ Visualizations with images saved to: {viz.output_dir}')
print(f"\nCheck these files - they should show the robot simulation images!")
