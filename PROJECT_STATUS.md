# Project State

## Goal
- (예) LeRobot dataset 로딩 -> ACT 최소 학습 -> MuJoCo rollout/eval end-to-end

## Environment
- OS:
- Python:
- lerobot:
- datasets:
- huggingface_hub:
- torch:
- mujoco:

## Current Status
- [ ] Dataset load (non-streaming) works
- [ ] Dataset streaming works
- [ ] Minimal training run works
- [ ] Eval/rollout works
- [ ] Repro steps documented

## Known Issues
- (예) StreamingLeRobotDataset("yaak-ai/L2D-v3") fails with DataFilesNotFoundError

## Decisions
- (예) Use LeRobotDataset for training; streaming optional via explicit revision/data_files

## Next Actions
1)
2)
3)