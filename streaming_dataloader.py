import torch
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.datasets.streaming_dataset import StreamingLeRobotDataset

repo_id = "yaak-ai/L2D"

# 1) Load from the Hub (cached locally)
# dataset = LeRobotDataset(repo_id)
dataset = StreamingLeRobotDataset(repo_id)

# 2) Random access by index
# import ipdb
# ipdb.set_trace()
# sample = dataset[100]
# print(sample)
# {
#   'observation.state': tensor([...]),
#   'action': tensor([...]),
#   'observation.images.front_left': tensor([C, H, W]),
#   'timestamp': tensor(1.234),
#   ...
# }

# 3) Temporal windows via delta_timestamps (seconds relative to t)
delta_timestamps = {
    "observation.images.front_left": [-0.2, -0.1, 0.0]  # 0.2s and 0.1s before current frame
}

dataset = LeRobotDataset(repo_id, delta_timestamps=delta_timestamps)

# Accessing an index now returns a stack for the specified key(s)
# sample = dataset[100]
# print(sample["observation.images.front_left"].shape)  # [T, C, H, W], where T=3

# 4) Wrap with a DataLoader for training
batch_size = 16
data_loader = torch.utils.data.DataLoader(dataset, batch_size=batch_size)

device = "cuda" if torch.cuda.is_available() else "cpu"
for batch in enumerate(data_loader):
    observations = batch["observation.state"].to(device)
    actions = batch["action"].to(device)
    images = batch["observation.images.front_left"].to(device)
    print(images.shape)
    # model.forward(batch)

# """
# Streaming DataLoader Example - Official LeRobot v3.0 API
# =========================================================

# Demonstrates StreamingLeRobotDataset usage based on official documentation.
# """

# import torch
# # from lerobot.common.datasets.streaming_dataset import StreamingLeRobotDataset
# from lerobot.datasets.streaming_dataset import StreamingLeRobotDataset # this is correct.
# from lerobot.datasets.lerobot_dataset import LeRobotDataset

# # Example 1: StreamingLeRobotDataset (for efficient streaming)
# print("="*70)
# print("Example 1: StreamingLeRobotDataset with Temporal Windows")
# print("="*70)

# repo_id = "yaak-ai/L2D"

# # Create a streaming dataset with delta timestamps
# delta_timestamps = {
#     "observation.image": [-1.0, -0.5, 0.0],  # 1 sec ago, 0.5 sec ago, current
#     "action": [0.0, 0.1, 0.2],  # current, 0.1 sec future, 0.2 sec future
# }

# dataset = StreamingLeRobotDataset(
#     repo_id=repo_id,
#     # delta_timestamps=delta_timestamps,
#     # streaming=True,
#     # buffer_size=1000,
# )

# # Iterate over the dataset (streaming datasets are iterable, not indexable)
# print("\nStreaming first 10 samples:")
# for i, item in enumerate(dataset):
#     print(f"Sample {i}: Episode {item['episode_index']} Frame {item['frame_index']}")

#     # Show shapes of tensors
#     for key, value in item.items():
#         if torch.is_tensor(value):
#             print(f"  {key}: {value.shape}")

#     if i >= 9:  # First 10 samples (0-9)
#         break

# # Example 2: LeRobotDataset (for random access)
# # print("\n" + "="*70)
# # print("Example 2: LeRobotDataset with Random Access")
# # print("="*70)

# # # For random access, use LeRobotDataset instead
# # dataset_random = LeRobotDataset(repo_id)

# # # Random access by index
# # sample = dataset_random[100]
# # print("\nSample at index 100:")
# # print(f"Keys: {list(sample.keys())}")

# # for key, value in sample.items():
# #     if torch.is_tensor(value):
# #         print(f"  {key}: shape={value.shape}, dtype={value.dtype}")
# #     else:
# #         print(f"  {key}: {value}")

# # # Example 3: Temporal windows with LeRobotDataset
# # print("\n" + "="*70)
# # print("Example 3: Temporal Windows with LeRobotDataset")
# # print("="*70)

# # delta_timestamps_images = {
# #     "observation.images.front_left": [-0.2, -0.1, 0.0]  # 0.2s and 0.1s before current
# # }

# # dataset_temporal = LeRobotDataset(repo_id, delta_timestamps=delta_timestamps_images)

# # # Accessing an index returns stacked frames for specified keys
# # sample_temporal = dataset_temporal[100]
# # print("\nTemporal sample at index 100:")
# # if "observation.images.front_left" in sample_temporal:
# #     img_shape = sample_temporal["observation.images.front_left"].shape
# #     print(f"  observation.images.front_left: {img_shape}")  # [T, C, H, W] where T=3
# #     print(f"    → {img_shape[0]} frames stacked (temporal window)")

# # # Example 4: DataLoader for Training
# # print("\n" + "="*70)
# # print("Example 4: DataLoader Integration (Training Pattern)")
# # print("="*70)

# # batch_size = 16
# # data_loader = torch.utils.data.DataLoader(
# #     dataset_temporal,
# #     batch_size=batch_size,
# #     shuffle=True,
# #     num_workers=0
# # )

# # device = "cuda" if torch.cuda.is_available() else "cpu"
# # print(f"\nDevice: {device}")
# # print(f"Batch size: {batch_size}")
# # print("\nProcessing first batch:")

# # for batch_idx, batch in enumerate(data_loader):
# #     print(f"\nBatch {batch_idx}:")

# #     # Move to device (training pattern)
# #     observations = batch["observation.state"].to(device)
# #     actions = batch["action"].to(device)

# #     print(f"  observations: {observations.shape} on {observations.device}")
# #     print(f"  actions: {actions.shape} on {actions.device}")

# #     if "observation.images.front_left" in batch:
# #         images = batch["observation.images.front_left"].to(device)
# #         print(f"  images: {images.shape} on {images.device}")
# #         print("    → shape is [batch_size, T, C, H, W]")

# #     # This is where you would call model.forward(batch)
# #     print("\n  # Training step:")
# #     print("  # loss = model(observations, images)")
# #     print("  # loss.backward()")
# #     print("  # optimizer.step()")

# #     break  # Just show first batch

# # print("\n" + "="*70)
# # print("Summary")
# # print("="*70)
# # print("""
# # Use StreamingLeRobotDataset when:
# #   - Streaming from Hub without full download
# #   - Iterating sequentially through dataset
# #   - Need efficient memory usage with buffer

# # Use LeRobotDataset when:
# #   - Need random access by index
# #   - Loading from local cache
# #   - Using with DataLoader for training

# # Both support:
# #   - Temporal windows via delta_timestamps
# #   - PyTorch DataLoader integration
# #   - Hub and local datasets
# # """)
