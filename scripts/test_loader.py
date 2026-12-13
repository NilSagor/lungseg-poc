import torch

from lungseg.datamodule import LungDataModule


def main() -> None:
    data_module = LungDataModule(
        split_file="data/splits/train_val.json",
        patch_size=(96, 96, 96),
        num_samples=2,
        batch_size=1,
        num_workers=0,
        cache_rate=0.1,
    )

    data_module.setup()

    train_batch = next(iter(data_module.train_dataloader()))

    image = train_batch["image"]
    label = train_batch["label"]

    print("Image shape:", image.shape)
    print("Label shape:", label.shape)
    print("Image dtype:", image.dtype)
    print("Label dtype:", label.dtype)
    print("Image min:", image.min().item())
    print("Image max:", image.max().item())
    print("Label values:", torch.unique(label))
    print("Positive voxels:", label.sum().item())

    assert image.ndim == 5
    assert label.ndim == 5
    assert image.shape == label.shape
    assert image.shape[1] == 1
    assert label.shape[1] == 1
    assert image.shape[2:] == (96, 96, 96)
    assert set(torch.unique(label).tolist()).issubset({0, 1})
    assert label.sum() > 0


if __name__ == "__main__":
    main()