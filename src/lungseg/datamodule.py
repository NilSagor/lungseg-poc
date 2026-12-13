import json
from pathlib import Path
from typing import Any

import lightning as L

from lungseg.dataloader import (
    create_train_loader,
    create_validation_loader,
)
from lungseg.transforms import (
    get_train_transforms,
    get_validation_transforms,
)


class LungDataModule(L.LightningDataModule):
    def __init__(
        self,
        split_file: str,
        patch_size: tuple[int, int, int] = (96, 96, 96),
        num_samples: int = 2,
        batch_size: int = 1,
        num_workers: int = 2,
        cache_rate: float = 0.5,
    ) -> None:
        super().__init__()

        self.split_file = split_file
        self.patch_size = patch_size
        self.num_samples = num_samples
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.cache_rate = cache_rate

        self.train_records: list[dict[str, str]] = []
        self.val_records: list[dict[str, str]] = []

        self.train_transform = None
        self.val_transform = None

    def setup(self, stage: str | None = None) -> None:
        with Path(self.split_file).open("r", encoding="utf-8") as file:
            split_data = json.load(file)

        self.train_records = split_data["train"]
        self.val_records = split_data["val"]

        self.train_transform = get_train_transforms(
            patch_size=self.patch_size,
            num_samples=self.num_samples,
        )
        self.val_transform = get_validation_transforms()

    def train_dataloader(self):
        return create_train_loader(
            records=self.train_records,
            transform=self.train_transform,
            batch_size=self.batch_size,
            num_workers=self.num_workers,
            cache_rate=self.cache_rate,
        )

    def val_dataloader(self):
        return create_validation_loader(
            records=self.val_records,
            transform=self.val_transform,
            num_workers=self.num_workers,
            cache_rate=1.0,
        )