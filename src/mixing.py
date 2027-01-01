from collections.abc import Iterator

import numpy as np
import torch
from timm.data import Mixup
from timm.data.mixup import mixup_target
from torch import Tensor
from torch.utils.data import DataLoader

NUM_CLASSES = 101
LABEL_SMOOTHING = 0.1

class BatchMixer:
    def __init__(self, seed: int = 42) -> None:
        self.generator = torch.Generator().manual_seed(seed)
        self._mixup = Mixup(
            mixup_alpha=0.2,
            cutmix_alpha=1.0,
            prob=1.0,
            switch_prob=0.5,
            mode="batch",
            label_smoothing=LABEL_SMOOTHING,
            num_classes=NUM_CLASSES,
        )

    def _mix(self, images: Tensor, labels: Tensor) -> tuple[Tensor, Tensor]:
        even_count = len(labels) - len(labels) % 2
        if even_count == 0:
            return images, mixup_target(labels, NUM_CLASSES, smoothing=LABEL_SMOOTHING)

        numpy_state = np.random.get_state()
        try:
            seed = int(torch.randint(2**32, (), generator=self.generator).item())
            np.random.seed(seed)
            mixed, targets = self._mixup(images[:even_count], labels[:even_count])
        finally:
            np.random.set_state(numpy_state)

        if even_count == len(labels):
            return mixed, targets

        remaining = mixup_target(labels[even_count:], NUM_CLASSES, smoothing=LABEL_SMOOTHING)
        return torch.cat((mixed, images[even_count:])), torch.cat((targets, remaining))

    def batches(self, loader: DataLoader) -> Iterator[tuple[Tensor, Tensor]]:
        if loader.batch_size != 1:
            for images, labels in loader:
                yield self._mix(images, labels)
            return

        iterator = iter(loader)
        for images, labels in iterator:
            pair = next(iterator, None)
            if pair is not None:
                next_images, next_labels = pair
                images = torch.cat((images, next_images))
                labels = torch.cat((labels, next_labels))

            mixed, targets = self._mix(images, labels)
            yield from zip(mixed.split(1), targets.split(1), strict=True)
