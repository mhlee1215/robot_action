# MuJoCo Examples

Examples for MuJoCo physics simulation, motion imitation, and hand-object interaction.

## Examples

### test_installation.py
Verify dm_control and MuJoCo installation.
```bash
python test_installation.py
```

### demo_with_visualization.py
Comprehensive demo with detailed visualizations (no dependencies required).
```bash
python demo_with_visualization.py
```
Outputs 5 plots to `../../results/demo_output/`:
- Joint trajectories (target vs actual)
- Performance metrics (error & reward)
- Control torques
- Phase space analysis
- Summary statistics

### hand_interaction.py
Basic hand-object interaction demo (requires model at `../../models/hand_object.xml`).
```bash
python hand_interaction.py
```

### motion_imitation_demo.py
Motion imitation utilities demonstration.
```bash
python motion_imitation_demo.py
```

### simple_imitation_demo.py
Simple imitation learning demo.
```bash
python simple_imitation_demo.py
```

## Requirements

- MuJoCo >= 3.1.0
- dm_control >= 1.0.14
- numpy, matplotlib, imageio

All examples use the main project dependencies. Activate the virtual environment:
```bash
cd ../..
source .venv/bin/activate
```
