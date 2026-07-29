# train.py

import argparse
import copy
import csv
import math
import random
from collections import deque
from pathlib import Path

import matplotlib

# Allows plotting on servers without a display.
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from data import (
    DomainExpandingDataset,
    FunctionDataset,
    evaluate_function,
)
from models import SimpleMLP, SkipAutoencoderMLP


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Compare full-domain and expanding-domain training using either "
            "ordinary Adam backpropagation for both models or separate "
            "SkipAutoencoder learned optimizers for the two models."
        )
    )

    parser.add_argument(
        "--expansion-shape",
        choices=["geometric", "linear", "proportional"],
        default="geometric",
    )
    parser.add_argument(
        "--expansion-percent",
        type=float,
        default=100.0,
    )
    parser.add_argument(
        "--schedule",
        choices=["batch", "epoch"],
        default="batch",
    )
    parser.add_argument(
        "--expansion-batches",
        type=int,
        default=None,
        help=(
            "For --schedule batch, number of training batches over which the "
            "scheduled domain grows from its initial alpha interval to the "
            "full training domain. The domain remains full afterward. "
            "By default, expansion lasts for the entire training run."
        ),
    )
    parser.add_argument(
        "--function",
        choices=["sinus", "exp", "square", "ln", "sigmoid"],
        default="sinus",
    )
    parser.add_argument(
        "--scheduled-sampling",
        choices=["cumulative", "frontier", "weighted"],
        default="cumulative",
    )
    parser.add_argument("--weight-growth", type=float, default=2.0)
    parser.add_argument("--alpha", type=float, default=0.1)

    parser.add_argument("--train-begin", type=float, default=-10.0)
    parser.add_argument("--train-end", type=float, default=10.0)
    parser.add_argument("--test-begin", type=float, default=-15.0)
    parser.add_argument("--test-end", type=float, default=15.0)

    parser.add_argument(
        "--optimizer-mode",
        choices=["backprop", "learned"],
        default="learned",
        help=(
            "Update rule used by both the normal and scheduled models. "
            "'backprop' applies Adam updates normally. 'learned' uses Adam "
            "to create target updates and trains each model's own "
            "SkipAutoencoder. During --adam-warmup batches, Adam updates are "
            "still applied; afterward, Adam and WM updates are blended using "
            "--wm-update-weight."
        ),
    )
    parser.add_argument(
        "--adam-warmup",
        type=int,
        default=0,
        help=(
            "Number of initial global training batches in learned mode for "
            "which the WMs are trained normally but the SimpleMLPs retain "
            "their Adam teacher updates. Starting with the next batch, the "
            "configured Adam/WM blend is applied."
        ),
    )
    parser.add_argument(
        "--wm-update-weight",
        type=float,
        default=1.0,
        help=(
            "WM fraction of the task-model update after Adam warmup in learned "
            "mode. The applied update is weight * WM + (1 - weight) * Adam. "
            "Use 0 for pure Adam, 0.5 for an equal blend, or 1 for pure WM."
        ),
    )
    parser.add_argument(
        "--wm-multistep-horizon",
        type=int,
        default=0,
        help=(
            "Number of consecutive applied task-model updates used for "
            "recursive WM rollout training. The WM is unrolled from a state "
            "this many steps in the past and only its final predicted parameter "
            "state is matched to the state actually visited after that many "
            "steps. Use 0 to disable multistep training."
        ),
    )
    parser.add_argument(
        "--wm-multistep-loss-weight",
        type=float,
        default=1.0,
        help=(
            "Multiplier for the recursive multistep parameter-trajectory loss."
        ),
    )

    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument(
        "--lr",
        type=float,
        default=1e-3,
        help="Learning rate used by the Adam teacher that creates target updates.",
    )
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--train-size", type=int, default=100_000)
    parser.add_argument("--test-size", type=int, default=4_096)
    parser.add_argument("--plot-points", type=int, default=2_000)

    parser.add_argument(
        "--skip-hidden-dims",
        type=int,
        nargs="+",
        default=[128, 64, 32],
        help="Encoder widths for the SkipAutoencoder.",
    )
    parser.add_argument("--skip-latent-dim", type=int, default=16)
    parser.add_argument("--skip-lr", type=float, default=1e-4)
    parser.add_argument("--skip-weight-decay", type=float, default=0.0)
    parser.add_argument(
        "--update-target-scale",
        type=float,
        default=1_000.0,
        help=(
            "The SkipAutoencoder predicts target_update * scale. Its output is "
            "divided by this value before being applied to the SimpleMLP."
        ),
    )
    parser.add_argument(
        "--replay-buffer-size",
        type=int,
        default=256,
        help="Maximum number of past (weights, backprop update) pairs retained.",
    )
    parser.add_argument(
        "--replay-buffer-mode",
        choices=["fifo", "priority"],
        default="fifo",
        help=(
            "Replay-storage policy. 'fifo' always removes the oldest pair. "
            "'priority' gives pairs with larger current WM relative-update "
            "error a higher probability of entering and remaining in memory."
        ),
    )
    parser.add_argument(
        "--replay-priority-alpha",
        type=float,
        default=0.5,
        help=(
            "Exponent applied to relative WM error in priority mode. Values "
            "below 1 soften the preference for high-error pairs."
        ),
    )
    parser.add_argument(
        "--replay-priority-max-error",
        type=float,
        default=100.0,
        help=(
            "Maximum relative update error used to calculate replay priority, "
            "preventing numerical explosions from becoming permanent."
        ),
    )
    parser.add_argument(
        "--replay-recent-size",
        type=int,
        default=8,
        help=(
            "Number of most recent replay pairs included in every "
            "SkipAutoencoder training batch."
        ),
    )
    parser.add_argument(
        "--replay-random-size",
        type=int,
        default=24,
        help=(
            "Number of uniformly sampled older replay pairs included in every "
            "SkipAutoencoder training batch. Recent pairs are excluded from "
            "this random pool, so examples are not duplicated."
        ),
    )
    parser.add_argument(
        "--replay-input-noise-ratio",
        type=float,
        default=1.0 / 3.0,
        help=(
            "Gaussian noise added to replay input weight vectors while keeping "
            "their target updates unchanged. The per-parameter standard "
            "deviation is chosen so the perturbation's expected L2 norm is "
            "this ratio times ||target_update||. Use 0 to disable noise."
        ),
    )
    parser.add_argument(
        "--replay-batch-size",
        type=int,
        default=None,
        help=(
            "Deprecated compatibility option for the total replay batch size. "
            "When supplied, it must equal --replay-recent-size plus "
            "--replay-random-size."
        ),
    )
    parser.add_argument(
        "--replay-updates-per-step",
        type=int,
        default=1,
        help="SkipAutoencoder optimizer steps after each model training batch.",
    )
    parser.add_argument(
        "--replay-warmup",
        type=int,
        default=1,
        help="Minimum number of stored pairs before training the SkipAutoencoder.",
    )
    parser.add_argument(
        "--max-update-norm-ratio",
        type=float,
        default=0.0,
        help=(
            "Optional safety cap for predicted update norm as a multiple of the "
            "teacher update norm. Zero disables clipping."
        ),
    )

    parser.add_argument(
        "--rollout-steps",
        type=int,
        default=100,
        help="Number of autonomous parameter updates predicted after training.",
    )

    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--output-dir",
        type=str,
        default="runs/domain_expansion_learned_optimizer",
    )
    parser.add_argument(
        "--device",
        choices=["auto", "cpu", "cuda"],
        default="auto",
    )

    return parser.parse_args()


def validate_args(args: argparse.Namespace) -> None:
    if args.train_begin >= args.train_end:
        raise ValueError("--train-begin must be smaller than --train-end.")
    if args.test_begin >= args.test_end:
        raise ValueError("--test-begin must be smaller than --test-end.")
    if args.epochs <= 0:
        raise ValueError("--epochs must be positive.")
    if args.expansion_batches is not None and args.expansion_batches <= 0:
        raise ValueError("--expansion-batches must be positive when supplied.")
    if args.expansion_batches is not None and args.schedule != "batch":
        raise ValueError("--expansion-batches requires --schedule batch.")
    if args.batch_size <= 0:
        raise ValueError("--batch-size must be positive.")
    if args.train_size <= 0:
        raise ValueError("--train-size must be positive.")
    if args.test_size <= 0:
        raise ValueError("--test-size must be positive.")
    if args.plot_points < 2:
        raise ValueError("--plot-points must be at least 2.")
    if args.lr <= 0:
        raise ValueError("--lr must be positive.")
    if args.adam_warmup < 0:
        raise ValueError("--adam-warmup must be non-negative.")
    if not 0.0 <= args.wm_update_weight <= 1.0:
        raise ValueError("--wm-update-weight must lie in the interval [0, 1].")
    if args.wm_multistep_horizon < 0:
        raise ValueError("--wm-multistep-horizon must be non-negative.")
    if args.wm_multistep_loss_weight < 0.0:
        raise ValueError("--wm-multistep-loss-weight must be non-negative.")
    if args.skip_lr <= 0:
        raise ValueError("--skip-lr must be positive.")
    if args.skip_weight_decay < 0:
        raise ValueError("--skip-weight-decay must be non-negative.")
    if not args.skip_hidden_dims or any(dim <= 0 for dim in args.skip_hidden_dims):
        raise ValueError("--skip-hidden-dims must contain positive integers.")
    if args.skip_latent_dim <= 0:
        raise ValueError("--skip-latent-dim must be positive.")
    if args.update_target_scale <= 0:
        raise ValueError("--update-target-scale must be positive.")
    if args.replay_buffer_size <= 0:
        raise ValueError("--replay-buffer-size must be positive.")
    if args.replay_priority_alpha <= 0:
        raise ValueError("--replay-priority-alpha must be positive.")
    if args.replay_priority_max_error <= 0:
        raise ValueError("--replay-priority-max-error must be positive.")
    if args.replay_recent_size < 0:
        raise ValueError("--replay-recent-size must be non-negative.")
    if args.replay_random_size < 0:
        raise ValueError("--replay-random-size must be non-negative.")
    if args.replay_input_noise_ratio < 0:
        raise ValueError("--replay-input-noise-ratio must be non-negative.")
    replay_batch_size = args.replay_recent_size + args.replay_random_size
    if replay_batch_size <= 0:
        raise ValueError(
            "At least one of --replay-recent-size or --replay-random-size "
            "must be positive."
        )
    if replay_batch_size > args.replay_buffer_size:
        raise ValueError(
            "--replay-recent-size plus --replay-random-size cannot exceed "
            "--replay-buffer-size."
        )
    if (
        args.replay_batch_size is not None
        and args.replay_batch_size != replay_batch_size
    ):
        raise ValueError(
            "Deprecated --replay-batch-size must equal "
            "--replay-recent-size + --replay-random-size "
            f"({replay_batch_size})."
        )
    if args.replay_updates_per_step <= 0:
        raise ValueError("--replay-updates-per-step must be positive.")
    if args.replay_warmup <= 0:
        raise ValueError("--replay-warmup must be positive.")
    if args.replay_warmup > args.replay_buffer_size:
        raise ValueError("--replay-warmup cannot exceed --replay-buffer-size.")
    if args.max_update_norm_ratio < 0:
        raise ValueError("--max-update-norm-ratio must be non-negative.")
    if args.rollout_steps <= 0:
        raise ValueError("--rollout-steps must be positive.")

    if args.function == "ln":
        if args.train_begin <= 0:
            raise ValueError("--train-begin must be greater than zero for ln.")
        if args.test_begin <= 0:
            raise ValueError("--test-begin must be greater than zero for ln.")

    maximum_alpha = (args.train_end - args.train_begin) / 2
    if not 0 < args.alpha <= maximum_alpha:
        raise ValueError(
            f"--alpha must lie in the interval (0, {maximum_alpha}]."
        )
    if args.expansion_percent <= 0:
        raise ValueError("--expansion-percent must be greater than zero.")


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device(device_argument: str) -> torch.device:
    if device_argument == "cpu":
        return torch.device("cpu")
    if device_argument == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("--device cuda was requested, but CUDA is unavailable.")
        return torch.device("cuda")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def make_fixed_test_dataset(
    begin_dist: float,
    end_dist: float,
    length: int,
    function: str,
) -> TensorDataset:
    inputs = torch.empty(length, 1).uniform_(begin_dist, end_dist)
    targets = evaluate_function(inputs, function)
    return TensorDataset(inputs, targets)


def get_flat_params(model: nn.Module) -> torch.Tensor:
    """Return all parameters as one detached 1D vector."""
    return torch.cat([parameter.detach().reshape(-1) for parameter in model.parameters()])


@torch.no_grad()
def set_flat_params(model: nn.Module, flat_params: torch.Tensor) -> None:
    """Copy a flat parameter vector into a module without replacing Parameters."""
    expected = sum(parameter.numel() for parameter in model.parameters())
    if flat_params.numel() != expected:
        raise ValueError(
            f"Expected a flat vector with {expected} values, got {flat_params.numel()}."
        )

    offset = 0
    for parameter in model.parameters():
        count = parameter.numel()
        parameter.copy_(flat_params[offset : offset + count].view_as(parameter))
        offset += count


def compute_vector_metrics(
    reference: torch.Tensor,
    prediction: torch.Tensor,
    eps: float = 1e-12,
) -> tuple[float, float]:
    """Return ||prediction|| / ||reference|| and their angle in degrees."""
    reference = reference.detach().float().reshape(-1)
    prediction = prediction.detach().float().reshape(-1)

    reference_norm = torch.linalg.vector_norm(reference)
    prediction_norm = torch.linalg.vector_norm(prediction)
    ratio = (prediction_norm / (reference_norm + eps)).item()

    if reference_norm.item() <= eps or prediction_norm.item() <= eps:
        return ratio, 90.0

    cosine = torch.dot(reference, prediction) / (
        reference_norm * prediction_norm + eps
    )
    cosine = torch.clamp(cosine, -1.0, 1.0)
    angle = math.degrees(torch.acos(cosine).item())
    return ratio, angle


class UpdateReplayBuffer:
    """CPU replay memory with FIFO or error-prioritised storage."""

    def __init__(
        self,
        capacity: int,
        mode: str = "fifo",
    ) -> None:
        if mode not in {"fifo", "priority"}:
            raise ValueError(f"Unknown replay-buffer mode: {mode}")

        self.capacity = capacity
        self.mode = mode
        # Entries contain: weights, target update, priority, insertion id.
        self._pairs: list[
            tuple[torch.Tensor, torch.Tensor, float, int]
        ] = []
        self._next_insertion_id = 0

    def __len__(self) -> int:
        return len(self._pairs)

    def add(
        self,
        weights: torch.Tensor,
        target_update: torch.Tensor,
        priority: float,
    ) -> bool:
        """Try to store one pair and return whether it entered the buffer.

        FIFO mode always admits the pair and removes the oldest entry when
        full. Priority mode compares the new pair with one uniformly selected
        stored candidate and replaces it with probability

            new_priority / (new_priority + old_priority).

        Thus difficult pairs are more likely to enter and harder to evict,
        while easy pairs still retain a non-zero admission probability.
        """
        safe_priority = max(float(priority), 1e-12)
        entry = (
            weights.detach().to(device="cpu", dtype=torch.float32).clone(),
            target_update.detach().to(
                device="cpu",
                dtype=torch.float32,
            ).clone(),
            safe_priority,
            self._next_insertion_id,
        )
        self._next_insertion_id += 1

        if len(self._pairs) < self.capacity:
            self._pairs.append(entry)
            return True

        if self.mode == "fifo":
            oldest_index = min(
                range(len(self._pairs)),
                key=lambda index: self._pairs[index][3],
            )
            self._pairs[oldest_index] = entry
            return True

        candidate_index = random.randrange(len(self._pairs))
        candidate_priority = max(self._pairs[candidate_index][2], 1e-12)
        replacement_probability = safe_priority / (
            safe_priority + candidate_priority
        )

        if random.random() < replacement_probability:
            self._pairs[candidate_index] = entry
            return True

        return False

    def sample_recent_and_random(
        self,
        recent_size: int,
        random_size: int,
        device: torch.device,
    ) -> tuple[torch.Tensor, torch.Tensor, list[int]]:
        """Sample newest admitted pairs plus random older stored pairs.

        In priority mode, "recent" means the most recently admitted entries;
        rejected incoming pairs are not part of the buffer. Random examples are
        drawn only from entries outside the recent section, so there are no
        duplicates in one replay batch.
        """
        if not self._pairs:
            raise RuntimeError("Cannot sample from an empty replay buffer.")

        chronological_indices = sorted(
            range(len(self._pairs)),
            key=lambda index: self._pairs[index][3],
        )
        actual_recent_size = min(recent_size, len(chronological_indices))

        if actual_recent_size > 0:
            recent_indices = chronological_indices[-actual_recent_size:]
            older_indices = chronological_indices[:-actual_recent_size]
        else:
            recent_indices = []
            older_indices = chronological_indices

        actual_random_size = min(random_size, len(older_indices))
        random_indices = random.sample(older_indices, actual_random_size)
        indices = recent_indices + random_indices

        states = torch.stack([self._pairs[index][0] for index in indices])
        updates = torch.stack([self._pairs[index][1] for index in indices])
        return states.to(device), updates.to(device), indices

    def update_priorities(
        self,
        indices: list[int],
        priorities: torch.Tensor,
    ) -> None:
        """Refresh stored priorities after observing current clean errors."""
        if len(indices) != priorities.numel():
            raise ValueError("Priority count does not match sampled indices.")

        for index, priority in zip(indices, priorities.reshape(-1).tolist()):
            weights, update, _, insertion_id = self._pairs[index]
            self._pairs[index] = (
                weights,
                update,
                max(float(priority), 1e-12),
                insertion_id,
            )


class LearnedParameterUpdater:
    """Train and apply a SkipAutoencoder that predicts full parameter updates."""

    def __init__(
        self,
        parameter_dim: int,
        hidden_dims: tuple[int, ...],
        latent_dim: int,
        learning_rate: float,
        weight_decay: float,
        target_scale: float,
        replay_capacity: int,
        replay_buffer_mode: str,
        replay_priority_alpha: float,
        replay_priority_max_error: float,
        replay_recent_size: int,
        replay_random_size: int,
        replay_input_noise_ratio: float,
        replay_updates_per_step: int,
        replay_warmup: int,
        multistep_horizon: int,
        multistep_loss_weight: float,
        device: torch.device,
    ) -> None:
        self.device = device
        self.target_scale = target_scale
        self.replay_priority_alpha = replay_priority_alpha
        self.replay_priority_max_error = replay_priority_max_error
        self.replay_recent_size = replay_recent_size
        self.replay_random_size = replay_random_size
        self.replay_input_noise_ratio = replay_input_noise_ratio
        self.replay_updates_per_step = replay_updates_per_step
        self.replay_warmup = replay_warmup
        self.multistep_horizon = multistep_horizon
        self.multistep_loss_weight = multistep_loss_weight
        trajectory_capacity = max(multistep_horizon + 1, 1)
        self.trajectory: deque[torch.Tensor] = deque(
            maxlen=trajectory_capacity
        )

        self.network = SkipAutoencoderMLP(
            input_dim=parameter_dim,
            hidden_dims=hidden_dims,
            latent_dim=latent_dim,
            output_dim=parameter_dim,
        ).to(device)

        # Initial autonomous steps should be zero rather than random.
        nn.init.zeros_(self.network.output_layer.weight)
        nn.init.zeros_(self.network.output_layer.bias)

        self.optimizer = torch.optim.Adam(
            self.network.parameters(),
            lr=learning_rate,
            weight_decay=weight_decay,
        )
        self.loss_function = nn.SmoothL1Loss()
        self.buffer = UpdateReplayBuffer(
            capacity=replay_capacity,
            mode=replay_buffer_mode,
        )

    @torch.no_grad()
    def _priorities_from_clean_predictions(
        self,
        states: torch.Tensor,
        target_updates: torch.Tensor,
    ) -> torch.Tensor:
        """Calculate softened relative update errors for replay storage."""
        self.network.eval()
        scaled_predictions = self.network(states)
        predictions = scaled_predictions / self.target_scale

        error_norms = torch.linalg.vector_norm(
            predictions - target_updates,
            dim=1,
        )
        target_norms = torch.linalg.vector_norm(target_updates, dim=1)
        relative_errors = error_norms / (target_norms + 1e-12)
        relative_errors = torch.nan_to_num(
            relative_errors,
            nan=self.replay_priority_max_error,
            posinf=self.replay_priority_max_error,
            neginf=self.replay_priority_max_error,
        ).clamp(max=self.replay_priority_max_error)

        return (relative_errors + 1e-6).pow(self.replay_priority_alpha)

    @torch.no_grad()
    def add_example(
        self,
        weights: torch.Tensor,
        target_update: torch.Tensor,
    ) -> bool:
        states = weights.detach().to(self.device).unsqueeze(0)
        target_updates = target_update.detach().to(self.device).unsqueeze(0)
        priority = self._priorities_from_clean_predictions(
            states,
            target_updates,
        )[0].item()
        return self.buffer.add(weights, target_update, priority)

    def train_from_replay(self) -> float | None:
        if len(self.buffer) < self.replay_warmup:
            return None

        self.network.train()
        losses: list[float] = []

        for _ in range(self.replay_updates_per_step):
            states, target_updates, sampled_indices = (
                self.buffer.sample_recent_and_random(
                    recent_size=self.replay_recent_size,
                    random_size=self.replay_random_size,
                    device=self.device,
                )
            )

            # Refresh priorities using clean inputs before perturbing them. A
            # pair that was once difficult becomes easier to replace after the
            # current WM learns it.
            clean_priorities = self._priorities_from_clean_predictions(
                states,
                target_updates,
            )
            self.buffer.update_priorities(
                sampled_indices,
                clean_priorities.detach().cpu(),
            )

            self.network.train()

            # Local smoothness regularization: nearby parameter states retain
            # the same teacher-update target. For a D-dimensional weight
            # vector, sigma is chosen so E[||noise||_2^2]^(1/2) equals
            # replay_input_noise_ratio * ||target_update||_2.
            if self.replay_input_noise_ratio > 0.0:
                update_norms = torch.linalg.vector_norm(
                    target_updates,
                    dim=1,
                    keepdim=True,
                )
                parameter_count_sqrt = math.sqrt(states.shape[1])
                noise_sigma = (
                    self.replay_input_noise_ratio
                    * update_norms
                    / parameter_count_sqrt
                )
                states = states + torch.randn_like(states) * noise_sigma

            scaled_targets = target_updates * self.target_scale
            predictions = self.network(states)
            loss = self.loss_function(predictions, scaled_targets)

            self.optimizer.zero_grad(set_to_none=True)
            loss.backward()
            self.optimizer.step()
            losses.append(loss.item())

        return float(np.mean(losses))

    @torch.no_grad()
    def record_trajectory_state(self, weights: torch.Tensor) -> None:
        """Append one actually visited task-model parameter state."""
        if self.multistep_horizon <= 0:
            return
        self.trajectory.append(
            weights.detach().to(
                device="cpu",
                dtype=torch.float32,
            ).clone()
        )

    def train_multistep(self) -> float | None:
        """Train the WM using only the final state of a recursive rollout.

        No additional task-model backward passes are used. Once K+1 applied
        parameter states are available, the current WM is unrolled K times
        from the oldest state. Only the final predicted parameter state is
        matched to the state the task model actually visited K steps later.
        Intermediate rollout states receive no direct loss. Early in training,
        the available shorter horizon is used until K+1 states have accumulated.
        """
        if (
            self.multistep_horizon <= 0
            or self.multistep_loss_weight <= 0.0
            or len(self.trajectory) < 2
        ):
            return None

        actual_horizon = min(
            self.multistep_horizon,
            len(self.trajectory) - 1,
        )
        states = list(self.trajectory)[-(actual_horizon + 1):]
        start_state = states[0].to(self.device).unsqueeze(0)
        target_final_state = states[-1].to(self.device).unsqueeze(0)

        self.network.train()
        predicted_final_state = start_state

        for _ in range(actual_horizon):
            scaled_update = self.network(predicted_final_state)
            predicted_final_state = (
                predicted_final_state
                + scaled_update / self.target_scale
            )

        # Compare only the cumulative displacement after the full rollout.
        # Scaling keeps this loss numerically aligned with the one-step
        # scaled-update replay objective.
        predicted_displacement = (
            predicted_final_state - start_state
        ) * self.target_scale
        target_displacement = (
            target_final_state - start_state
        ) * self.target_scale
        loss = self.loss_function(
            predicted_displacement,
            target_displacement,
        )
        weighted_loss = self.multistep_loss_weight * loss

        self.optimizer.zero_grad(set_to_none=True)
        weighted_loss.backward()
        self.optimizer.step()

        return loss.item()

    @torch.no_grad()
    def predict_update(self, weights: torch.Tensor) -> torch.Tensor:
        self.network.eval()
        batch = weights.detach().to(self.device).unsqueeze(0)
        scaled_update = self.network(batch).squeeze(0)
        return scaled_update / self.target_scale


def train_backprop_step(
    model: nn.Module,
    inputs: torch.Tensor,
    targets: torch.Tensor,
    optimizer: torch.optim.Optimizer,
    loss_function: nn.Module,
) -> tuple[float, torch.Tensor]:
    """Apply one ordinary backpropagation/optimizer step and return its update."""
    model.train()
    weights_before = get_flat_params(model)

    predictions = model(inputs)
    loss = loss_function(predictions, targets)

    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()

    weights_after = get_flat_params(model)
    return loss.item(), (weights_after - weights_before).detach()


def compute_teacher_example(
    model: nn.Module,
    inputs: torch.Tensor,
    targets: torch.Tensor,
    teacher_optimizer: torch.optim.Optimizer,
    loss_function: nn.Module,
) -> tuple[float, torch.Tensor, torch.Tensor]:
    """Create an Adam target step, advance Adam state, and restore model weights.

    The optimizer's moments advance exactly as if its step had been used, but the
    SimpleMLP parameter change is undone before this function returns.
    """
    model.train()
    weights_before = get_flat_params(model)

    predictions = model(inputs)
    loss = loss_function(predictions, targets)

    teacher_optimizer.zero_grad(set_to_none=True)
    loss.backward()
    teacher_optimizer.step()

    weights_after_teacher = get_flat_params(model)
    target_update = weights_after_teacher - weights_before

    # Critical: the backprop/Adam update is never retained by the SimpleMLP.
    set_flat_params(model, weights_before)
    teacher_optimizer.zero_grad(set_to_none=True)

    return loss.item(), weights_before, target_update


@torch.no_grad()
def apply_predicted_update(
    model: nn.Module,
    updater: LearnedParameterUpdater,
    weights_before: torch.Tensor,
    teacher_update: torch.Tensor | None = None,
    max_update_norm_ratio: float = 0.0,
    wm_update_weight: float = 1.0,
) -> torch.Tensor:
    predicted_update = updater.predict_update(weights_before)

    if max_update_norm_ratio > 0.0 and teacher_update is not None:
        teacher_norm = torch.linalg.vector_norm(teacher_update)
        predicted_norm = torch.linalg.vector_norm(predicted_update)
        maximum_norm = teacher_norm * max_update_norm_ratio
        if predicted_norm > maximum_norm and predicted_norm > 0:
            predicted_update = predicted_update * (maximum_norm / predicted_norm)

    if teacher_update is None:
        if wm_update_weight != 1.0:
            raise ValueError(
                "teacher_update is required when --wm-update-weight is below 1."
            )
        applied_update = predicted_update
    else:
        applied_update = (
            wm_update_weight * predicted_update
            + (1.0 - wm_update_weight) * teacher_update
        )

    set_flat_params(model, weights_before + applied_update)
    return predicted_update.detach()


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    loss_function: nn.Module,
) -> float:
    model.eval()
    total_loss = 0.0
    total_examples = 0

    for inputs, targets in loader:
        inputs = inputs.to(device)
        targets = targets.to(device)
        loss = loss_function(model(inputs), targets)
        current_batch_size = inputs.shape[0]
        total_loss += loss.item() * current_batch_size
        total_examples += current_batch_size

    return total_loss / total_examples


@torch.no_grad()
def save_prediction_plot(
    model: nn.Module,
    device: torch.device,
    epoch: int,
    method_name: str,
    function: str,
    test_begin: float,
    test_end: float,
    plot_points: int,
    output_path: Path,
    active_bounds: tuple[float, float] | None = None,
) -> None:
    model.eval()
    x = torch.linspace(test_begin, test_end, plot_points, device=device).unsqueeze(1)
    target = evaluate_function(x, function)
    prediction = model(x)

    figure, axis = plt.subplots(figsize=(12, 6))
    axis.plot(x.squeeze(1).cpu(), target.squeeze(1).cpu(), label=f"Target: {function}")
    axis.plot(
        x.squeeze(1).cpu(),
        prediction.squeeze(1).cpu(),
        label=f"{method_name} prediction",
    )

    if active_bounds is not None:
        lower_bound, upper_bound = active_bounds
        axis.axvline(lower_bound, linestyle="--", label="Active training bounds")
        axis.axvline(upper_bound, linestyle="--")

    axis.set_title(f"{method_name}: {function} after epoch {epoch}")
    axis.set_xlabel("x")
    axis.set_ylabel("y")
    axis.grid(True, alpha=0.3)
    axis.legend()
    axis.set_xlim(test_begin, test_end)
    figure.tight_layout()
    figure.savefig(output_path, dpi=150)
    plt.close(figure)


def save_loss_plot(
    history: list[dict[str, float | int | None]],
    output_path: Path,
) -> None:
    epochs = np.array([row["epoch"] for row in history], dtype=float)
    epsilon = np.finfo(np.float64).tiny

    series = {
        "Normal train": "normal_train_mse",
        "Normal validation": "normal_val_mse",
        "Scheduled train": "scheduled_train_mse",
        "Scheduled validation": "scheduled_val_mse",
    }

    figure, axis = plt.subplots(figsize=(12, 7))
    for label, key in series.items():
        values = np.maximum(
            np.array([row[key] for row in history], dtype=float),
            epsilon,
        )
        axis.plot(epochs, values, label=label, linewidth=2)

    axis.set_xscale("log")
    axis.set_yscale("log")
    axis.set_title("Training and validation loss")
    axis.set_xlabel("Epoch")
    axis.set_ylabel("Mean squared error")
    axis.grid(True, which="both", alpha=0.3)
    axis.legend()
    figure.tight_layout()
    figure.savefig(output_path, dpi=150)
    plt.close(figure)


def save_skip_loss_plot(
    history: list[dict[str, float | int | None]],
    output_path: Path,
) -> None:
    epsilon = np.finfo(np.float64).tiny
    figure, axis = plt.subplots(figsize=(12, 6))
    plotted = False

    for key, label in (
        ("normal_skip_replay_mse", "Normal updater"),
        ("scheduled_skip_replay_mse", "Scheduled updater"),
    ):
        valid = [row for row in history if row[key] is not None]
        if not valid:
            continue
        axis.plot(
            [row["global_batch"] for row in valid],
            [max(float(row[key]), epsilon) for row in valid],
            label=label,
        )
        plotted = True

    if not plotted:
        plt.close(figure)
        return

    axis.set_yscale("log")
    axis.set_title("Separate SkipAutoencoder replay losses")
    axis.set_xlabel("Global batch")
    axis.set_ylabel("Scaled update MSE")
    axis.grid(True, which="both", alpha=0.3)
    axis.legend()
    figure.tight_layout()
    figure.savefig(output_path, dpi=150)
    plt.close(figure)


def save_vector_metrics_plot(
    history: list[dict[str, float | int | None]],
    output_path: Path,
) -> None:
    valid_rows = [
        row
        for row in history
        if row["normal_ratio"] is not None and row["scheduled_ratio"] is not None
    ]
    if not valid_rows:
        return

    batches = [row["global_batch"] for row in valid_rows]
    figure, (ratio_axis, angle_axis) = plt.subplots(
        2,
        1,
        figsize=(12, 8),
        sharex=True,
    )

    ratio_axis.plot(
        batches,
        [row["normal_ratio"] for row in valid_rows],
        label="Normal predicted/teacher norm",
    )
    ratio_axis.plot(
        batches,
        [row["scheduled_ratio"] for row in valid_rows],
        label="Scheduled predicted/teacher norm",
    )
    ratio_axis.set_yscale("log")
    ratio_axis.set_ylabel("Norm ratio")
    ratio_axis.set_title("Learned update magnitude versus Adam target")
    ratio_axis.grid(True, which="both", alpha=0.3)
    ratio_axis.legend()

    angle_axis.plot(
        batches,
        [row["normal_angle"] for row in valid_rows],
        label="Normal angle",
    )
    angle_axis.plot(
        batches,
        [row["scheduled_angle"] for row in valid_rows],
        label="Scheduled angle",
    )
    angle_axis.set_xlabel("Global batch")
    angle_axis.set_ylabel("Angle (degrees)")
    angle_axis.set_ylim(0, 180)
    angle_axis.set_title("Learned update direction versus Adam target")
    angle_axis.grid(True, alpha=0.3)
    angle_axis.legend()

    figure.tight_layout()
    figure.savefig(output_path, dpi=150)
    plt.close(figure)


def save_history(
    history: list[dict[str, float | int | None]],
    output_path: Path,
) -> None:
    if not history:
        return
    with output_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(history[0].keys()))
        writer.writeheader()
        writer.writerows(history)


@torch.no_grad()
def autonomous_rollout(
    model: nn.Module,
    updater: LearnedParameterUpdater,
    steps: int,
) -> tuple[nn.Module, list[dict[str, float | int]]]:
    """Recursively feed predicted parameter states back into the updater."""
    rollout_model = copy.deepcopy(model).to(updater.device)
    rollout_model.eval()
    records: list[dict[str, float | int]] = []

    for step in range(1, steps + 1):
        weights = get_flat_params(rollout_model)
        predicted_update = updater.predict_update(weights)
        next_weights = weights + predicted_update
        set_flat_params(rollout_model, next_weights)

        records.append(
            {
                "rollout_step": step,
                "parameter_norm": torch.linalg.vector_norm(next_weights).item(),
                "predicted_update_norm": torch.linalg.vector_norm(predicted_update).item(),
            }
        )

    return rollout_model, records


@torch.no_grad()
def save_rollout_plot(
    trained_model: nn.Module,
    rollout_model: nn.Module,
    device: torch.device,
    method_name: str,
    function: str,
    test_begin: float,
    test_end: float,
    plot_points: int,
    rollout_steps: int,
    output_path: Path,
) -> None:
    trained_model.eval()
    rollout_model.eval()

    x = torch.linspace(test_begin, test_end, plot_points, device=device).unsqueeze(1)
    target = evaluate_function(x, function)
    trained_prediction = trained_model(x)
    rollout_prediction = rollout_model(x)

    x_cpu = x.squeeze(1).cpu()
    figure, axis = plt.subplots(figsize=(12, 7))
    axis.plot(x_cpu, target.squeeze(1).cpu(), label=f"Target: {function}", linewidth=2)
    axis.plot(
        x_cpu,
        trained_prediction.squeeze(1).cpu(),
        label="At end of training",
        linewidth=2,
    )
    axis.plot(
        x_cpu,
        rollout_prediction.squeeze(1).cpu(),
        label=f"After {rollout_steps} autonomous parameter updates",
        linewidth=2,
    )
    axis.set_title(f"{method_name}: autonomous parameter rollout")
    axis.set_xlabel("x")
    axis.set_ylabel("y")
    axis.set_xlim(test_begin, test_end)
    axis.grid(True, alpha=0.3)
    axis.legend()
    figure.tight_layout()
    figure.savefig(output_path, dpi=150)
    plt.close(figure)


def main() -> None:
    args = parse_args()
    validate_args(args)
    set_seed(args.seed)
    device = get_device(args.device)

    output_dir = Path(args.output_dir)
    prediction_dir = output_dir / "predictions"
    normal_prediction_dir = prediction_dir / "normal"
    scheduled_prediction_dir = prediction_dir / "scheduled"
    rollout_dir = output_dir / "rollout"

    for directory in (
        output_dir,
        normal_prediction_dir,
        scheduled_prediction_dir,
        rollout_dir,
    ):
        directory.mkdir(parents=True, exist_ok=True)

    normal_dataset = FunctionDataset(
        begin_dist=args.train_begin,
        end_dist=args.train_end,
        length=args.train_size,
        function=args.function,
    )
    normal_loader = DataLoader(
        normal_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0,
    )
    batches_per_epoch = len(normal_loader)

    total_training_batches = args.epochs * batches_per_epoch
    if args.schedule == "batch":
        schedule_steps = (
            args.expansion_batches
            if args.expansion_batches is not None
            else total_training_batches
        )
    else:
        schedule_steps = args.epochs

    max_expansions = max(schedule_steps - 1, 1)

    expanding_dataset = DomainExpandingDataset(
        alpha=args.alpha,
        begin_dist=args.train_begin,
        end_dist=args.train_end,
        length=args.train_size,
        max_expansions=max_expansions,
        function=args.function,
        sampling_mode=args.scheduled_sampling,
        weight_growth=args.weight_growth,
        expansion_shape=args.expansion_shape,
        expansion_percent=args.expansion_percent,
    )
    expanding_loader = DataLoader(
        expanding_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0,
    )

    test_dataset = make_fixed_test_dataset(
        begin_dist=args.test_begin,
        end_dist=args.test_end,
        length=args.test_size,
        function=args.function,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
    )

    initial_model = SimpleMLP()
    normal_model = copy.deepcopy(initial_model).to(device)
    scheduled_model = copy.deepcopy(initial_model).to(device)
    parameter_dim = get_flat_params(initial_model).numel()

    # In backprop mode these optimizers directly update the SimpleMLPs.
    # In learned mode they act as teachers: their parameter changes are measured
    # and undone, while their internal Adam moments continue to advance.
    normal_optimizer = torch.optim.Adam(
        normal_model.parameters(),
        lr=args.lr,
    )
    scheduled_optimizer = torch.optim.Adam(
        scheduled_model.parameters(),
        lr=args.lr,
    )

    normal_learned_updater: LearnedParameterUpdater | None = None
    scheduled_learned_updater: LearnedParameterUpdater | None = None
    if args.optimizer_mode == "learned":
        normal_learned_updater = LearnedParameterUpdater(
            parameter_dim=parameter_dim,
            hidden_dims=tuple(args.skip_hidden_dims),
            latent_dim=args.skip_latent_dim,
            learning_rate=args.skip_lr,
            weight_decay=args.skip_weight_decay,
            target_scale=args.update_target_scale,
            replay_capacity=args.replay_buffer_size,
            replay_buffer_mode=args.replay_buffer_mode,
            replay_priority_alpha=args.replay_priority_alpha,
            replay_priority_max_error=args.replay_priority_max_error,
            replay_recent_size=args.replay_recent_size,
            replay_random_size=args.replay_random_size,
            replay_input_noise_ratio=args.replay_input_noise_ratio,
            replay_updates_per_step=args.replay_updates_per_step,
            replay_warmup=args.replay_warmup,
            multistep_horizon=args.wm_multistep_horizon,
            multistep_loss_weight=args.wm_multistep_loss_weight,
            device=device,
        )
        scheduled_learned_updater = LearnedParameterUpdater(
            parameter_dim=parameter_dim,
            hidden_dims=tuple(args.skip_hidden_dims),
            latent_dim=args.skip_latent_dim,
            learning_rate=args.skip_lr,
            weight_decay=args.skip_weight_decay,
            target_scale=args.update_target_scale,
            replay_capacity=args.replay_buffer_size,
            replay_buffer_mode=args.replay_buffer_mode,
            replay_priority_alpha=args.replay_priority_alpha,
            replay_priority_max_error=args.replay_priority_max_error,
            replay_recent_size=args.replay_recent_size,
            replay_random_size=args.replay_random_size,
            replay_input_noise_ratio=args.replay_input_noise_ratio,
            replay_updates_per_step=args.replay_updates_per_step,
            replay_warmup=args.replay_warmup,
            multistep_horizon=args.wm_multistep_horizon,
            multistep_loss_weight=args.wm_multistep_loss_weight,
            device=device,
        )
        normal_learned_updater.record_trajectory_state(
            get_flat_params(normal_model)
        )
        scheduled_learned_updater.record_trajectory_state(
            get_flat_params(scheduled_model)
        )

    loss_function = nn.MSELoss()
    history: list[dict[str, float | int | None]] = []
    batch_history: list[dict[str, float | int | None]] = []
    global_batch = 0

    print(f"Device: {device}")
    print(f"Schedule: {args.schedule}")
    print(f"Optimizer mode: {args.optimizer_mode}")
    if args.optimizer_mode == "learned":
        print(f"Adam warmup batches: {args.adam_warmup}")
    print(f"Epochs: {args.epochs}")
    print(f"Batches per epoch: {batches_per_epoch}")
    print(f"Total training batches: {args.epochs * batches_per_epoch}")
    if args.schedule == "batch":
        print(f"Batches to full scheduled domain: {max_expansions + 1}")
    print(f"SimpleMLP parameter dimension: {parameter_dim:,}")
    if normal_learned_updater is not None and scheduled_learned_updater is not None:
        print(f"SkipAutoencoder hidden dimensions: {tuple(args.skip_hidden_dims)}")
        print(f"Replay capacity per updater: {args.replay_buffer_size}")
        print(f"Replay buffer mode: {args.replay_buffer_mode}")
        if args.replay_buffer_mode == "priority":
            print(
                "Replay priority: "
                f"relative-error exponent={args.replay_priority_alpha:.6g}, "
                f"max error={args.replay_priority_max_error:.6g}"
            )
        print(
            "Replay training split: "
            f"{args.replay_recent_size} recent + "
            f"{args.replay_random_size} random older pairs"
        )
        print(
            "Replay input noise ratio: "
            f"{args.replay_input_noise_ratio:.6g} of teacher-step L2 norm"
        )
        print("WM output layer initialization: zeros")
        print(f"WM update weight after warmup: {args.wm_update_weight}")
        print(
            "WM multistep training: "
            f"horizon={args.wm_multistep_horizon}, "
            f"loss weight={args.wm_multistep_loss_weight:.6g}"
        )
        print(f"Autonomous rollout steps: {args.rollout_steps}")
    print(f"Output directory: {output_dir}")
    print()

    for epoch_index in range(args.epochs):
        epoch_number = epoch_index + 1
        normal_loss_sum = 0.0
        scheduled_loss_sum = 0.0
        examples_seen = 0

        if args.schedule == "epoch":
            expanding_dataset.set_expansion(epoch_index)

        normal_iterator = iter(normal_loader)
        scheduled_iterator = iter(expanding_loader)

        for _ in range(batches_per_epoch):
            if args.schedule == "batch":
                expanding_dataset.set_expansion(global_batch)

            normal_inputs, normal_targets = next(normal_iterator)
            scheduled_inputs, scheduled_targets = next(scheduled_iterator)
            normal_inputs = normal_inputs.to(device)
            normal_targets = normal_targets.to(device)
            scheduled_inputs = scheduled_inputs.to(device)
            scheduled_targets = scheduled_targets.to(device)

            if (
                args.optimizer_mode == "learned"
                and args.adam_warmup > 0
                and global_batch == args.adam_warmup
            ):
                print(
                    f"Adam warmup complete at global batch {global_batch}; "
                    "switching both task models to WM-predicted updates."
                )

            if args.optimizer_mode == "backprop":
                normal_loss, normal_applied_update = train_backprop_step(
                    model=normal_model,
                    inputs=normal_inputs,
                    targets=normal_targets,
                    optimizer=normal_optimizer,
                    loss_function=loss_function,
                )
                scheduled_loss, scheduled_applied_update = train_backprop_step(
                    model=scheduled_model,
                    inputs=scheduled_inputs,
                    targets=scheduled_targets,
                    optimizer=scheduled_optimizer,
                    loss_function=loss_function,
                )

                normal_skip_replay_loss = None
                scheduled_skip_replay_loss = None
                normal_skip_multistep_loss = None
                scheduled_skip_multistep_loss = None
                normal_ratio = None
                normal_angle = None
                scheduled_ratio = None
                scheduled_angle = None
                normal_teacher_update = normal_applied_update
                scheduled_teacher_update = scheduled_applied_update
                normal_predicted_update = None
                scheduled_predicted_update = None
                adam_warmup_active = False
                normal_buffer_size = 0
                scheduled_buffer_size = 0
            else:
                if normal_learned_updater is None or scheduled_learned_updater is None:
                    raise RuntimeError("Learned updaters were not initialized.")

                (
                    normal_loss,
                    normal_weights,
                    normal_teacher_update,
                ) = compute_teacher_example(
                    model=normal_model,
                    inputs=normal_inputs,
                    targets=normal_targets,
                    teacher_optimizer=normal_optimizer,
                    loss_function=loss_function,
                )
                (
                    scheduled_loss,
                    scheduled_weights,
                    scheduled_teacher_update,
                ) = compute_teacher_example(
                    model=scheduled_model,
                    inputs=scheduled_inputs,
                    targets=scheduled_targets,
                    teacher_optimizer=scheduled_optimizer,
                    loss_function=loss_function,
                )

                # Each trajectory trains its own learned update rule and replay buffer.
                normal_learned_updater.add_example(
                    normal_weights,
                    normal_teacher_update,
                )
                scheduled_learned_updater.add_example(
                    scheduled_weights,
                    scheduled_teacher_update,
                )
                normal_skip_replay_loss = normal_learned_updater.train_from_replay()
                scheduled_skip_replay_loss = (
                    scheduled_learned_updater.train_from_replay()
                )

                adam_warmup_active = global_batch < args.adam_warmup

                if adam_warmup_active:
                    # The WMs still train and make diagnostic predictions, but
                    # the task models follow the stable Adam/DES trajectories.
                    normal_predicted_update = (
                        normal_learned_updater.predict_update(normal_weights)
                    )
                    scheduled_predicted_update = (
                        scheduled_learned_updater.predict_update(scheduled_weights)
                    )
                    set_flat_params(
                        normal_model,
                        normal_weights + normal_teacher_update,
                    )
                    set_flat_params(
                        scheduled_model,
                        scheduled_weights + scheduled_teacher_update,
                    )
                else:
                    # Adam's parameter changes were undone. After warmup, each
                    # SimpleMLP receives only its own WM-predicted update.
                    normal_predicted_update = apply_predicted_update(
                        model=normal_model,
                        updater=normal_learned_updater,
                        weights_before=normal_weights,
                        teacher_update=normal_teacher_update,
                        max_update_norm_ratio=args.max_update_norm_ratio,
                        wm_update_weight=args.wm_update_weight,
                    )
                    scheduled_predicted_update = apply_predicted_update(
                        model=scheduled_model,
                        updater=scheduled_learned_updater,
                        weights_before=scheduled_weights,
                        teacher_update=scheduled_teacher_update,
                        max_update_norm_ratio=args.max_update_norm_ratio,
                        wm_update_weight=args.wm_update_weight,
                    )

                # Record the state that was actually reached (Adam during
                # warmup, otherwise the configured Adam/WM blend), then train
                # the WM to reproduce the recent trajectory recursively.
                normal_learned_updater.record_trajectory_state(
                    get_flat_params(normal_model)
                )
                scheduled_learned_updater.record_trajectory_state(
                    get_flat_params(scheduled_model)
                )
                normal_skip_multistep_loss = (
                    normal_learned_updater.train_multistep()
                )
                scheduled_skip_multistep_loss = (
                    scheduled_learned_updater.train_multistep()
                )

                normal_ratio, normal_angle = compute_vector_metrics(
                    normal_teacher_update,
                    normal_predicted_update,
                )
                scheduled_ratio, scheduled_angle = compute_vector_metrics(
                    scheduled_teacher_update,
                    scheduled_predicted_update,
                )
                normal_buffer_size = len(normal_learned_updater.buffer)
                scheduled_buffer_size = len(scheduled_learned_updater.buffer)

            batch_history.append(
                {
                    "global_batch": global_batch,
                    "adam_warmup_active": int(adam_warmup_active),
                    "normal_skip_replay_mse": normal_skip_replay_loss,
                    "scheduled_skip_replay_mse": scheduled_skip_replay_loss,
                    "normal_skip_multistep_mse": normal_skip_multistep_loss,
                    "scheduled_skip_multistep_mse": scheduled_skip_multistep_loss,
                    "normal_buffer_size": normal_buffer_size,
                    "scheduled_buffer_size": scheduled_buffer_size,
                    "normal_ratio": normal_ratio,
                    "normal_angle": normal_angle,
                    "normal_teacher_update_norm": torch.linalg.vector_norm(
                        normal_teacher_update
                    ).item(),
                    "normal_predicted_update_norm": (
                        torch.linalg.vector_norm(normal_predicted_update).item()
                        if normal_predicted_update is not None
                        else None
                    ),
                    "scheduled_ratio": scheduled_ratio,
                    "scheduled_angle": scheduled_angle,
                    "scheduled_teacher_update_norm": torch.linalg.vector_norm(
                        scheduled_teacher_update
                    ).item(),
                    "scheduled_predicted_update_norm": (
                        torch.linalg.vector_norm(scheduled_predicted_update).item()
                        if scheduled_predicted_update is not None
                        else None
                    ),
                }
            )

            current_batch_size = normal_inputs.shape[0]
            normal_loss_sum += normal_loss * current_batch_size
            scheduled_loss_sum += scheduled_loss * current_batch_size
            examples_seen += current_batch_size
            global_batch += 1

        normal_train_loss = normal_loss_sum / examples_seen
        scheduled_train_loss = scheduled_loss_sum / examples_seen
        normal_val_loss = evaluate(normal_model, test_loader, device, loss_function)
        scheduled_val_loss = evaluate(
            scheduled_model,
            test_loader,
            device,
            loss_function,
        )

        active_bounds = expanding_dataset.get_bounds()
        lower_bound, upper_bound = active_bounds
        epoch_normal_skip_losses = [
            row["normal_skip_replay_mse"]
            for row in batch_history[-batches_per_epoch:]
            if row["normal_skip_replay_mse"] is not None
        ]
        epoch_scheduled_skip_losses = [
            row["scheduled_skip_replay_mse"]
            for row in batch_history[-batches_per_epoch:]
            if row["scheduled_skip_replay_mse"] is not None
        ]
        epoch_normal_multistep_losses = [
            row["normal_skip_multistep_mse"]
            for row in batch_history[-batches_per_epoch:]
            if row["normal_skip_multistep_mse"] is not None
        ]
        epoch_scheduled_multistep_losses = [
            row["scheduled_skip_multistep_mse"]
            for row in batch_history[-batches_per_epoch:]
            if row["scheduled_skip_multistep_mse"] is not None
        ]
        mean_normal_skip_loss = (
            float(np.mean(epoch_normal_skip_losses))
            if epoch_normal_skip_losses
            else None
        )
        mean_scheduled_skip_loss = (
            float(np.mean(epoch_scheduled_skip_losses))
            if epoch_scheduled_skip_losses
            else None
        )
        mean_normal_multistep_loss = (
            float(np.mean(epoch_normal_multistep_losses))
            if epoch_normal_multistep_losses
            else None
        )
        mean_scheduled_multistep_loss = (
            float(np.mean(epoch_scheduled_multistep_losses))
            if epoch_scheduled_multistep_losses
            else None
        )

        history.append(
            {
                "epoch": epoch_number,
                "global_batch": global_batch,
                "expansion_index": expanding_dataset.expansion_index,
                "domain_begin": lower_bound,
                "domain_end": upper_bound,
                "normal_train_mse": normal_train_loss,
                "scheduled_train_mse": scheduled_train_loss,
                "normal_val_mse": normal_val_loss,
                "scheduled_val_mse": scheduled_val_loss,
                "normal_skip_replay_mse": mean_normal_skip_loss,
                "scheduled_skip_replay_mse": mean_scheduled_skip_loss,
                "normal_skip_multistep_mse": mean_normal_multistep_loss,
                "scheduled_skip_multistep_mse": mean_scheduled_multistep_loss,
                "normal_buffer_size": (
                    len(normal_learned_updater.buffer)
                    if normal_learned_updater is not None
                    else 0
                ),
                "scheduled_buffer_size": (
                    len(scheduled_learned_updater.buffer)
                    if scheduled_learned_updater is not None
                    else 0
                ),
            }
        )

        save_prediction_plot(
            model=normal_model,
            device=device,
            epoch=epoch_number,
            method_name=(
                "Normal learned-update"
                if args.optimizer_mode == "learned"
                else "Normal Adam"
            ),
            test_begin=args.test_begin,
            test_end=args.test_end,
            plot_points=args.plot_points,
            function=args.function,
            output_path=normal_prediction_dir / f"epoch_{epoch_number:04d}.png",
        )
        save_prediction_plot(
            model=scheduled_model,
            device=device,
            epoch=epoch_number,
            method_name=(
                "Scheduled learned-update"
                if args.optimizer_mode == "learned"
                else "Scheduled Adam"
            ),
            test_begin=args.test_begin,
            test_end=args.test_end,
            plot_points=args.plot_points,
            function=args.function,
            output_path=scheduled_prediction_dir / f"epoch_{epoch_number:04d}.png",
            active_bounds=active_bounds,
        )

        save_loss_plot(history, output_dir / "loss_curves.png")
        if args.optimizer_mode == "learned":
            save_skip_loss_plot(batch_history, output_dir / "skip_replay_loss.png")
            save_vector_metrics_plot(batch_history, output_dir / "vector_metrics.png")
        save_history(history, output_dir / "history.csv")
        save_history(batch_history, output_dir / "batch_history.csv")

        normal_skip_text = (
            "n/a"
            if mean_normal_skip_loss is None
            else f"{mean_normal_skip_loss:.6e}"
        )
        scheduled_skip_text = (
            "n/a"
            if mean_scheduled_skip_loss is None
            else f"{mean_scheduled_skip_loss:.6e}"
        )
        normal_multistep_text = (
            "n/a"
            if mean_normal_multistep_loss is None
            else f"{mean_normal_multistep_loss:.6e}"
        )
        scheduled_multistep_text = (
            "n/a"
            if mean_scheduled_multistep_loss is None
            else f"{mean_scheduled_multistep_loss:.6e}"
        )
        print(
            f"Epoch {epoch_number:4d}/{args.epochs} | "
            f"domain=[{lower_bound:8.4f}, {upper_bound:8.4f}] | "
            f"normal train={normal_train_loss:.6e} | "
            f"normal val={normal_val_loss:.6e} | "
            f"scheduled train={scheduled_train_loss:.6e} | "
            f"scheduled val={scheduled_val_loss:.6e} | "
            f"normal skip={normal_skip_text} | "
            f"scheduled skip={scheduled_skip_text} | "
            f"normal multi={normal_multistep_text} | "
            f"scheduled multi={scheduled_multistep_text}"
        )

    normal_rollout_model: nn.Module | None = None
    scheduled_rollout_model: nn.Module | None = None

    if args.optimizer_mode == "learned":
        if normal_learned_updater is None or scheduled_learned_updater is None:
            raise RuntimeError("Learned updaters were not initialized.")

        normal_rollout_model, normal_rollout_history = autonomous_rollout(
            model=normal_model,
            updater=normal_learned_updater,
            steps=args.rollout_steps,
        )
        scheduled_rollout_model, scheduled_rollout_history = autonomous_rollout(
            model=scheduled_model,
            updater=scheduled_learned_updater,
            steps=args.rollout_steps,
        )

        save_rollout_plot(
            trained_model=normal_model,
            rollout_model=normal_rollout_model,
            device=device,
            method_name="Normal learned-update model",
            function=args.function,
            test_begin=args.test_begin,
            test_end=args.test_end,
            plot_points=args.plot_points,
            rollout_steps=args.rollout_steps,
            output_path=rollout_dir / "normal_after_rollout.png",
        )
        save_rollout_plot(
            trained_model=scheduled_model,
            rollout_model=scheduled_rollout_model,
            device=device,
            method_name="Scheduled learned-update model",
            function=args.function,
            test_begin=args.test_begin,
            test_end=args.test_end,
            plot_points=args.plot_points,
            rollout_steps=args.rollout_steps,
            output_path=rollout_dir / "scheduled_after_rollout.png",
        )
        save_history(normal_rollout_history, rollout_dir / "normal_rollout.csv")
        save_history(scheduled_rollout_history, rollout_dir / "scheduled_rollout.csv")

    normal_checkpoint = {
        "model_state_dict": normal_model.state_dict(),
        "optimizer_state_dict": normal_optimizer.state_dict(),
        "optimizer_mode": args.optimizer_mode,
        "args": vars(args),
    }
    if normal_rollout_model is not None:
        normal_checkpoint["rollout_model_state_dict"] = (
            normal_rollout_model.state_dict()
        )

    scheduled_checkpoint = {
        "model_state_dict": scheduled_model.state_dict(),
        "optimizer_state_dict": scheduled_optimizer.state_dict(),
        "optimizer_mode": args.optimizer_mode,
        "args": vars(args),
        "expansion_index": expanding_dataset.expansion_index,
    }
    if scheduled_rollout_model is not None:
        scheduled_checkpoint["rollout_model_state_dict"] = (
            scheduled_rollout_model.state_dict()
        )

    torch.save(normal_checkpoint, output_dir / "normal_model.pt")
    torch.save(scheduled_checkpoint, output_dir / "scheduled_model.pt")

    if normal_learned_updater is not None and scheduled_learned_updater is not None:
        updater_metadata = {
            "parameter_dim": parameter_dim,
            "hidden_dims": tuple(args.skip_hidden_dims),
            "latent_dim": args.skip_latent_dim,
            "target_scale": args.update_target_scale,
            "args": vars(args),
        }
        """torch.save(
            {
                "model_state_dict": normal_learned_updater.network.state_dict(),
                "optimizer_state_dict": normal_learned_updater.optimizer.state_dict(),
                "trajectory": "normal",
                **updater_metadata,
            },
            output_dir / "normal_skip_autoencoder_updater.pt",
        )
        torch.save(
            {
                "model_state_dict": scheduled_learned_updater.network.state_dict(),
                "optimizer_state_dict": scheduled_learned_updater.optimizer.state_dict(),
                "trajectory": "scheduled",
                **updater_metadata,
            },
            output_dir / "scheduled_skip_autoencoder_updater.pt",
        )"""

    print()
    print(f"Normal model: {output_dir / 'normal_model.pt'}")
    print(f"Scheduled model: {output_dir / 'scheduled_model.pt'}")
    if normal_learned_updater is not None and scheduled_learned_updater is not None:
        print(
            "Normal learned updater: "
            f"{output_dir / 'normal_skip_autoencoder_updater.pt'}"
        )
        print(
            "Scheduled learned updater: "
            f"{output_dir / 'scheduled_skip_autoencoder_updater.pt'}"
        )
    print(f"Loss plot: {output_dir / 'loss_curves.png'}")
    if normal_learned_updater is not None and scheduled_learned_updater is not None:
        print(f"Skip loss plot: {output_dir / 'skip_replay_loss.png'}")
        print(f"Vector metrics plot: {output_dir / 'vector_metrics.png'}")
        print(f"Normal rollout plot: {rollout_dir / 'normal_after_rollout.png'}")
        print(f"Scheduled rollout plot: {rollout_dir / 'scheduled_after_rollout.png'}")
    print(f"Prediction plots: {prediction_dir}")


if __name__ == "__main__":
    main()

