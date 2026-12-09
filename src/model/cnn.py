import torch.nn as nn

class CNN(nn.Module):

    def __init__(
        self,
        num_layers = 2,
        kernel_size = 3,
        pooling="max",
        channels = 32
    ):

        super().__init__()

        if num_layers not in (2, 3):
            raise ValueError("num_layers must be 2 or 3")

        if kernel_size not in (3, 5, 7):
            raise ValueError("kernel_size must be 3, 5 or 7")

        if pooling not in ("max", "avg"):
            raise ValueError("pooling must be max or avg")

        # select pooling operation
        if pooling == "max":
            pool_layer = nn.MaxPool2d(kernel_size=2)
        else:
            pool_layer = nn.AvgPool2d(kernel_size=2)

        layers = []

        in_channels = 3

        # Build convolution blocks
        for i in range(num_layers):
            out_channels = channels * (2 ** i)

            layers.extend([
                nn.Conv2d(
                    in_channels,
                    out_channels,
                    kernel_size=kernel_size,
                    padding=kernel_size // 2
                ),

                nn.ReLU(),

                pool_layer
            ])

            in_channels = out_channels

        self.features = nn.Sequential(*layers)

        # Calculate flattened features dimensions
        final_size = 32 // (2 ** num_layers)

        flatten_size = (
            in_channels * final_size * final_size
        )

        # Classification layers
        self.classifier  = nn.Sequential(

            nn.Flatten(),

            nn.Linear(flatten_size, 128),

            nn.ReLU(),

            nn.Linear(128, 10)
        )

    def forward(self, x):
        x = self.features(x)

        x = self.classifier(x)

        return x