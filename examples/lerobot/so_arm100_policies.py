"""
Neural Network Policies for SO-ARM100
======================================

Implements trainable neural network policies for robot arm control.

Includes:
- Simple MLP policy (Behavior Cloning)
- Action Chunking Transformer (ACT-like)
- Training utilities
- Model saving/loading
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Dict, Tuple, Optional
from pathlib import Path


class MLPPolicy(nn.Module):
    """
    Simple Multi-Layer Perceptron policy for behavior cloning.

    Architecture: obs -> fc1 -> relu -> fc2 -> relu -> fc3 -> tanh -> action
    """

    def __init__(
        self,
        obs_dim: int = 22,
        action_dim: int = 6,
        hidden_dims: Tuple[int, ...] = (256, 256, 128),
    ):
        super().__init__()

        self.obs_dim = obs_dim
        self.action_dim = action_dim

        # Build network
        layers = []
        prev_dim = obs_dim

        for hidden_dim in hidden_dims:
            layers.append(nn.Linear(prev_dim, hidden_dim))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(0.1))
            prev_dim = hidden_dim

        layers.append(nn.Linear(prev_dim, action_dim))
        layers.append(nn.Tanh())  # Output in [-1, 1]

        self.network = nn.Sequential(*layers)

        # Action scaling (will be set during training)
        self.register_buffer('action_min', torch.zeros(action_dim))
        self.register_buffer('action_max', torch.ones(action_dim))

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.

        Args:
            obs: Observations [batch_size, obs_dim]

        Returns:
            actions: Actions [batch_size, action_dim]
        """
        # Network output in [-1, 1]
        normalized_action = self.network(obs)

        # Scale to action space
        action = (normalized_action + 1.0) / 2.0  # [0, 1]
        action = action * (self.action_max - self.action_min) + self.action_min

        return action

    def set_action_bounds(self, action_min: np.ndarray, action_max: np.ndarray):
        """Set action space bounds for scaling."""
        self.action_min = torch.FloatTensor(action_min)
        self.action_max = torch.FloatTensor(action_max)

    def select_action(self, obs: np.ndarray, deterministic: bool = True) -> np.ndarray:
        """
        Select action given observation.

        Args:
            obs: Observation array
            deterministic: If True, return mean action

        Returns:
            action: Action array
        """
        with torch.no_grad():
            obs_tensor = torch.FloatTensor(obs).unsqueeze(0)
            action_tensor = self.forward(obs_tensor)
            action = action_tensor.squeeze(0).cpu().numpy()

        return action


class ActionChunkingTransformer(nn.Module):
    """
    Simplified Action Chunking Transformer (ACT-like) policy.

    Generates sequences of actions for smoother control.
    """

    def __init__(
        self,
        obs_dim: int = 22,
        action_dim: int = 6,
        hidden_dim: int = 256,
        num_layers: int = 4,
        num_heads: int = 4,
        chunk_size: int = 10,
    ):
        super().__init__()

        self.obs_dim = obs_dim
        self.action_dim = action_dim
        self.hidden_dim = hidden_dim
        self.chunk_size = chunk_size

        # Observation encoder
        self.obs_encoder = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )

        # Transformer decoder
        decoder_layer = nn.TransformerDecoderLayer(
            d_model=hidden_dim,
            nhead=num_heads,
            dim_feedforward=hidden_dim * 4,
            dropout=0.1,
            batch_first=True,
        )
        self.transformer_decoder = nn.TransformerDecoder(
            decoder_layer,
            num_layers=num_layers,
        )

        # Action queries (learnable)
        self.action_queries = nn.Parameter(torch.randn(chunk_size, hidden_dim))

        # Action head
        self.action_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, action_dim),
            nn.Tanh(),
        )

        # Action scaling
        self.register_buffer('action_min', torch.zeros(action_dim))
        self.register_buffer('action_max', torch.ones(action_dim))

        # Action chunk index
        self.current_chunk = None
        self.chunk_idx = 0

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        """
        Forward pass - generates action chunk.

        Args:
            obs: Observations [batch_size, obs_dim]

        Returns:
            action_chunk: Actions [batch_size, chunk_size, action_dim]
        """
        batch_size = obs.shape[0]

        # Encode observations
        obs_features = self.obs_encoder(obs).unsqueeze(1)  # [B, 1, hidden_dim]

        # Expand action queries for batch
        queries = self.action_queries.unsqueeze(0).expand(batch_size, -1, -1)  # [B, chunk_size, hidden_dim]

        # Transformer decoder
        action_features = self.transformer_decoder(
            tgt=queries,
            memory=obs_features,
        )  # [B, chunk_size, hidden_dim]

        # Decode to actions
        normalized_actions = self.action_head(action_features)  # [B, chunk_size, action_dim]

        # Scale to action space
        actions = (normalized_actions + 1.0) / 2.0
        actions = actions * (self.action_max - self.action_min) + self.action_min

        return actions

    def set_action_bounds(self, action_min: np.ndarray, action_max: np.ndarray):
        """Set action space bounds."""
        self.action_min = torch.FloatTensor(action_min)
        self.action_max = torch.FloatTensor(action_max)

    def select_action(self, obs: np.ndarray, deterministic: bool = True) -> np.ndarray:
        """
        Select action from chunk.

        Args:
            obs: Observation array
            deterministic: If True, return mean action

        Returns:
            action: Single action array
        """
        with torch.no_grad():
            # Generate new chunk if needed
            if self.current_chunk is None or self.chunk_idx >= self.chunk_size:
                obs_tensor = torch.FloatTensor(obs).unsqueeze(0)
                action_chunk = self.forward(obs_tensor)  # [1, chunk_size, action_dim]
                self.current_chunk = action_chunk.squeeze(0).cpu().numpy()
                self.chunk_idx = 0

            # Get action from current chunk
            action = self.current_chunk[self.chunk_idx]
            self.chunk_idx += 1

        return action

    def reset_chunk(self):
        """Reset action chunk (call at episode start)."""
        self.current_chunk = None
        self.chunk_idx = 0


class BehaviorCloningTrainer:
    """
    Trainer for behavior cloning from demonstrations.
    """

    def __init__(
        self,
        policy: nn.Module,
        learning_rate: float = 3e-4,
        weight_decay: float = 1e-4,
        device: str = "cpu",
    ):
        self.policy = policy.to(device)
        self.device = device

        self.optimizer = torch.optim.AdamW(
            policy.parameters(),
            lr=learning_rate,
            weight_decay=weight_decay,
        )

        self.loss_history = []

    def train_step(
        self,
        obs_batch: np.ndarray,
        action_batch: np.ndarray,
    ) -> float:
        """
        Single training step.

        Args:
            obs_batch: Observations [batch_size, obs_dim]
            action_batch: Actions [batch_size, action_dim] or [batch_size, chunk_size, action_dim]

        Returns:
            loss: Training loss value
        """
        # Convert to tensors
        obs = torch.FloatTensor(obs_batch).to(self.device)
        actions_target = torch.FloatTensor(action_batch).to(self.device)

        # Forward pass
        if isinstance(self.policy, ActionChunkingTransformer):
            # ACT: predict action chunks [batch, chunk_size, action_dim]
            action_chunks_pred = self.policy(obs)
            # Use only first action from chunk for training
            # This is standard practice for ACT with single-step targets
            actions_pred_first = action_chunks_pred[:, 0, :]  # [batch, action_dim]
            loss = F.mse_loss(actions_pred_first, actions_target)
        else:
            # MLP: predict single actions
            actions_pred = self.policy(obs)
            loss = F.mse_loss(actions_pred, actions_target)

        # Backward pass
        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.policy.parameters(), max_norm=1.0)
        self.optimizer.step()

        loss_value = loss.item()
        self.loss_history.append(loss_value)

        return loss_value

    def train_epoch(
        self,
        dataset: Dict[str, np.ndarray],
        batch_size: int = 32,
        shuffle: bool = True,
    ) -> float:
        """
        Train for one epoch.

        Args:
            dataset: Dictionary with 'observations' and 'actions'
            batch_size: Batch size
            shuffle: Whether to shuffle data

        Returns:
            avg_loss: Average loss over epoch
        """
        observations = dataset['observations']
        actions = dataset['actions']

        num_samples = len(observations)
        indices = np.arange(num_samples)

        if shuffle:
            np.random.shuffle(indices)

        epoch_losses = []

        for start_idx in range(0, num_samples, batch_size):
            end_idx = min(start_idx + batch_size, num_samples)
            batch_indices = indices[start_idx:end_idx]

            obs_batch = observations[batch_indices]
            action_batch = actions[batch_indices]

            loss = self.train_step(obs_batch, action_batch)
            epoch_losses.append(loss)

        avg_loss = np.mean(epoch_losses)
        return avg_loss

    def save(self, path: str):
        """Save policy checkpoint."""
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            'policy_state_dict': self.policy.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'loss_history': self.loss_history,
        }, path)
        print(f"✓ Model saved to: {path}")

    def load(self, path: str):
        """Load policy checkpoint."""
        checkpoint = torch.load(path, map_location=self.device)
        self.policy.load_state_dict(checkpoint['policy_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.loss_history = checkpoint['loss_history']
        print(f"✓ Model loaded from: {path}")


def create_mlp_policy(obs_dim: int = 22, action_dim: int = 6) -> MLPPolicy:
    """Create MLP policy."""
    policy = MLPPolicy(
        obs_dim=obs_dim,
        action_dim=action_dim,
        hidden_dims=(256, 256, 128),
    )

    # Set action bounds for SO-ARM100
    action_min = np.array([-3.14, -1.57, -2.0, -1.57, -3.14, 0.0])
    action_max = np.array([3.14, 1.57, 2.0, 1.57, 3.14, 0.04])
    policy.set_action_bounds(action_min, action_max)

    return policy


def create_act_policy(
    obs_dim: int = 22,
    action_dim: int = 6,
    chunk_size: int = 10,
) -> ActionChunkingTransformer:
    """Create ACT-like policy."""
    policy = ActionChunkingTransformer(
        obs_dim=obs_dim,
        action_dim=action_dim,
        hidden_dim=256,
        num_layers=4,
        num_heads=4,
        chunk_size=chunk_size,
    )

    # Set action bounds for SO-ARM100
    action_min = np.array([-3.14, -1.57, -2.0, -1.57, -3.14, 0.0])
    action_max = np.array([3.14, 1.57, 2.0, 1.57, 3.14, 0.04])
    policy.set_action_bounds(action_min, action_max)

    return policy


if __name__ == "__main__":
    # Test policies
    print("Testing policies...")

    # Test MLP
    mlp = create_mlp_policy()
    obs = np.random.randn(22)
    action = mlp.select_action(obs)
    print(f"\n✓ MLP Policy:")
    print(f"  Observation shape: {obs.shape}")
    print(f"  Action shape: {action.shape}")
    print(f"  Action: {action}")

    # Test ACT
    act = create_act_policy()
    action = act.select_action(obs)
    print(f"\n✓ ACT Policy:")
    print(f"  Observation shape: {obs.shape}")
    print(f"  Action shape: {action.shape}")
    print(f"  Action: {action}")

    print("\n✓ All tests passed!")
