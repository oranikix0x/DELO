from collections.abc import Callable

import torch
from torch import Tensor
from torch.utils.data import Dataset
import math


def evaluate_function(
    x: Tensor,
    function: str | Callable[[Tensor], Tensor],
) -> Tensor:
    if callable(function):
        return function(x)

    if function == "sinus":
        return torch.sin(x*20)

    if function == "exp":
        return torch.exp(x)

    if function == "square":
        return x.square()

    if function == "ln":
        return torch.log(x)

    if function == "sigmoid":
        return torch.sigmoid(x)

    raise ValueError(f"Unknown function: {function}")


class FunctionDataset(Dataset):
    def __init__(
        self,
        begin_dist: float,
        end_dist: float,
        length: int,
        function: str | Callable[[Tensor], Tensor] = "sinus",
    ) -> None:
        super().__init__()

        if begin_dist >= end_dist:
            raise ValueError("begin_dist must be smaller than end_dist.")

        if length <= 0:
            raise ValueError("length must be positive.")

        if function == "ln" and begin_dist <= 0:
            raise ValueError(
                "The ln function requires begin_dist > 0."
            )

        self.begin_dist = begin_dist
        self.end_dist = end_dist
        self.length = length
        self.function = function

    def __len__(self) -> int:
        return self.length

    def __getitem__(self, index: int) -> tuple[Tensor, Tensor]:
        del index

        x = torch.empty(1).uniform_(
            self.begin_dist,
            self.end_dist,
        )
        y = evaluate_function(x, self.function)

        return x, y

class DomainExpandingDataset(Dataset):
    """
    Dynamically expands a symmetric domain around its midpoint.

    Sampling modes:

    cumulative:
        Uniformly sample from the entire currently active domain.

    frontier:
        Sample only from the newly added region since the previous
        expansion stage.

    weighted:
        Sample from one of the previously introduced regions, with newer
        regions receiving more probability.
    """

    def __init__(
        self,
        alpha: float,
        begin_dist: float,
        end_dist: float,
        length: int,
        max_expansions: int,
        function="sinus",
        sampling_mode: str = "cumulative",
        weight_growth: float = 2.0,
        expansion_shape: str = "geometric",
        expansion_percent: float = 100.0,
    ) -> None:
        super().__init__()

        if begin_dist >= end_dist:
            raise ValueError(
                "begin_dist must be smaller than end_dist."
            )

        if length <= 0:
            raise ValueError("length must be positive.")

        if max_expansions <= 0:
            raise ValueError(
                "max_expansions must be positive."
            )

        valid_modes = {
            "cumulative",
            "frontier",
            "weighted",
        }

        if sampling_mode not in valid_modes:
            raise ValueError(
                f"sampling_mode must be one of {valid_modes}."
            )

        if weight_growth <= 0:
            raise ValueError(
                "weight_growth must be positive."
            )

        final_half_width = (
            end_dist - begin_dist
        ) / 2

        if not 0 < alpha <= final_half_width:
            raise ValueError(
                "alpha must be positive and no larger than "
                "half the complete domain width."
            )

        if function == "ln" and begin_dist <= 0:
            raise ValueError(
                "The ln function requires begin_dist > 0."
            )
        
        valid_expansion_shapes = {
            "geometric",
            "linear",
            "proportional",
        }

        if expansion_shape not in valid_expansion_shapes:
            raise ValueError(
                f"Unknown expansion shape: {expansion_shape}"
            )

        if expansion_percent <= 0:
            raise ValueError(
                "expansion_percent must be greater than zero."
            )

        self.expansion_shape = expansion_shape
        self.expansion_percent = expansion_percent

        self.expansion_shape = expansion_shape

        self.alpha = alpha
        self.begin_dist = begin_dist
        self.end_dist = end_dist
        self.length = length
        self.max_expansions = max_expansions
        self.function = function
        self.sampling_mode = sampling_mode
        self.weight_growth = weight_growth

        self.expansion_index = 0

    def target(self, x: Tensor) -> Tensor:
        if callable(self.function):
            return self.function(x)

        if self.function == "sinus":
            return torch.sin(x)

        if self.function == "exp":
            return torch.exp(x)

        if self.function == "square":
            return x.square()

        if self.function == "ln":
            return torch.log(x)

        if self.function == "sigmoid":
            return torch.sigmoid(x)

        raise ValueError(
            f"Unknown function: {self.function}"
        )

    def set_expansion(
        self,
        expansion_index: int,
    ) -> None:
        self.expansion_index = min(
            max(expansion_index, 0),
            self.max_expansions,
        )

    def expand(self, amount: int = 1) -> None:
        self.set_expansion(
            self.expansion_index + amount
        )

    def _get_half_width(
        self,
        expansion_index: int,
    ) -> float:
        expansion_index = min(
            max(expansion_index, 0),
            self.max_expansions,
        )

        final_half_width = (
            self.end_dist - self.begin_dist
        ) / 2

        total_growth = (
            final_half_width - self.alpha
        )

        progress = (
            expansion_index
            / self.max_expansions
        )

        if self.expansion_shape == "linear":
            return (
                self.alpha
                + progress * total_growth
            )

        if self.expansion_shape == "geometric":
            return self.alpha * (
                final_half_width / self.alpha
            ) ** progress

        if self.expansion_shape == "proportional":
            ratio = self.expansion_percent / 100.0

            # A ratio of 1 is exactly linear expansion.
            if abs(ratio - 1.0) < 1e-8:
                return (
                    self.alpha
                    + progress * total_growth
                )

            number_of_completed_shells = expansion_index
            total_number_of_shells = self.max_expansions

            completed_fraction = (
                1.0 - ratio ** number_of_completed_shells
            ) / (
                1.0 - ratio ** total_number_of_shells
            )

            return (
                self.alpha
                + total_growth * completed_fraction
            )

        raise RuntimeError(
            f"Unknown expansion shape: "
            f"{self.expansion_shape}"
        )

    def get_bounds(
        self,
        expansion_index: int | None = None,
    ) -> tuple[float, float]:
        if expansion_index is None:
            expansion_index = self.expansion_index

        midpoint = (
            self.begin_dist + self.end_dist
        ) / 2

        half_width = self._get_half_width(
            expansion_index
        )

        return (
            midpoint - half_width,
            midpoint + half_width,
        )

    def _sample_interval(
        self,
        lower: float,
        upper: float,
    ) -> Tensor:
        return torch.empty(1).uniform_(
            lower,
            upper,
        )

    def _sample_shell(
        self,
        shell_index: int,
    ) -> Tensor:
        """
        Sample from the region introduced at shell_index.

        shell 0:
            Initial central interval.

        shell k > 0:
            Left or right strip added between expansion k-1 and k.
        """
        current_lower, current_upper = (
            self.get_bounds(shell_index)
        )

        if shell_index == 0:
            return self._sample_interval(
                current_lower,
                current_upper,
            )

        previous_lower, previous_upper = (
            self.get_bounds(shell_index - 1)
        )

        # Choose the left or right newly introduced strip.
        choose_right = (
            torch.rand(()).item() < 0.5
        )

        if choose_right:
            return self._sample_interval(
                previous_upper,
                current_upper,
            )

        return self._sample_interval(
            current_lower,
            previous_lower,
        )

    def _sample_cumulative(self) -> Tensor:
        lower, upper = self.get_bounds()

        return self._sample_interval(
            lower,
            upper,
        )

    def _sample_frontier(self) -> Tensor:
        return self._sample_shell(
            self.expansion_index
        )

    def _sample_weighted(self) -> Tensor:
        """
        Select a shell with weights proportional to:

            weight(shell=k) = weight_growth ** k

        This implementation avoids explicitly constructing the potentially
        enormous weights.

        weight_growth > 1:
            Newer shells are more likely.

        weight_growth == 1:
            All shells are equally likely.

        0 < weight_growth < 1:
            Older shells are more likely.
        """
        newest_shell = self.expansion_index
        growth = self.weight_growth

        if newest_shell == 0:
            return self._sample_shell(0)

        if math.isclose(
            growth,
            1.0,
            rel_tol=1e-7,
            abs_tol=1e-12,
        ):
            selected_shell = torch.randint(
                low=0,
                high=newest_shell + 1,
                size=(1,),
            ).item()

            return self._sample_shell(selected_shell)

        random_value = torch.rand(()).item()

        if growth > 1.0:
            # Express the distribution in terms of distance from the newest
            # shell. This prevents growth ** shell_index from overflowing.
            decay = 1.0 / growth

            truncated_tail = decay ** (newest_shell + 1)

            inverse_cdf_value = (
                1.0
                - random_value
                * (1.0 - truncated_tail)
            )

            age = int(
                math.floor(
                    math.log(inverse_cdf_value)
                    / math.log(decay)
                )
            )

            age = min(
                max(age, 0),
                newest_shell,
            )

            selected_shell = newest_shell - age

        else:
            # growth < 1 means shell probabilities already decrease as the
            # shell index increases.
            decay = growth

            truncated_tail = decay ** (newest_shell + 1)

            inverse_cdf_value = (
                1.0
                - random_value
                * (1.0 - truncated_tail)
            )

            selected_shell = int(
                math.floor(
                    math.log(inverse_cdf_value)
                    / math.log(decay)
                )
            )

            selected_shell = min(
                max(selected_shell, 0),
                newest_shell,
            )

        return self._sample_shell(selected_shell)

    def __len__(self) -> int:
        return self.length

    def __getitem__(
        self,
        index: int,
    ) -> tuple[Tensor, Tensor]:
        del index

        if self.sampling_mode == "cumulative":
            x = self._sample_cumulative()

        elif self.sampling_mode == "frontier":
            x = self._sample_frontier()

        elif self.sampling_mode == "weighted":
            x = self._sample_weighted()

        else:
            raise RuntimeError(
                "Invalid sampling mode."
            )

        y = self.target(x)

        return x, y