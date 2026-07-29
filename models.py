import torch
from torch import nn


class SimpleMLP(nn.Module):
    def __init__(
        self,
        input_dim: int = 1,
        hidden_dim: int = 128,
        output_dim: int = 1,
    ) -> None:
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.SiLU(),

            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),

            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),

            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),

            nn.Linear(hidden_dim, output_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x)


class SkipAutoencoderMLP(nn.Module):
    """Symmetric MLP encoder-decoder with U-Net-style skip connections.

    The encoder maps ``input_dim`` values through progressively smaller hidden
    layers into ``latent_dim`` values. The decoder mirrors those hidden sizes.
    At each decoder level, its activation is concatenated with the encoder
    activation of the same width.

    By default the model reconstructs its input, so ``output_dim`` defaults to
    ``input_dim``. A different output dimension can be supplied when the model
    should predict something else, such as a parameter update.
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dims: tuple[int, ...] = (512, 256, 128),
        latent_dim: int = 64,
        output_dim: int | None = None,
    ) -> None:
        super().__init__()

        if input_dim <= 0:
            raise ValueError("input_dim must be positive.")
        if latent_dim <= 0:
            raise ValueError("latent_dim must be positive.")
        if not hidden_dims:
            raise ValueError("hidden_dims must contain at least one dimension.")
        if any(dim <= 0 for dim in hidden_dims):
            raise ValueError("All hidden dimensions must be positive.")

        output_dim = input_dim if output_dim is None else output_dim

        encoder_dims = (input_dim, *hidden_dims)
        self.encoder_layers = nn.ModuleList(
            nn.Linear(in_dim, out_dim)
            for in_dim, out_dim in zip(encoder_dims[:-1], encoder_dims[1:])
        )
        self.to_latent = nn.Linear(hidden_dims[-1], latent_dim)

        reversed_hidden_dims = tuple(reversed(hidden_dims))
        self.from_latent = nn.Linear(latent_dim, reversed_hidden_dims[0])

        # After every skip concatenation, the feature width doubles.
        self.decoder_layers = nn.ModuleList(
            nn.Linear(2 * in_dim, out_dim)
            for in_dim, out_dim in zip(
                reversed_hidden_dims[:-1],
                reversed_hidden_dims[1:],
            )
        )
        self.output_layer = nn.Linear(2 * hidden_dims[0], output_dim)
        self.activation = nn.SiLU()

    def encode(self, x: torch.Tensor) -> tuple[torch.Tensor, list[torch.Tensor]]:
        skips: list[torch.Tensor] = []

        for layer in self.encoder_layers:
            x = self.activation(layer(x))
            skips.append(x)

        latent = self.to_latent(x)
        return latent, skips

    def decode(
        self,
        latent: torch.Tensor,
        skips: list[torch.Tensor],
    ) -> torch.Tensor:
        if len(skips) != len(self.encoder_layers):
            raise ValueError(
                f"Expected {len(self.encoder_layers)} skip tensors, "
                f"received {len(skips)}."
            )

        x = self.activation(self.from_latent(latent))

        for layer, skip in zip(self.decoder_layers, reversed(skips[1:])):
            x = torch.cat((x, skip), dim=-1)
            x = self.activation(layer(x))

        x = torch.cat((x, skips[0]), dim=-1)
        return self.output_layer(x)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        latent, skips = self.encode(x)
        return self.decode(latent, skips)
