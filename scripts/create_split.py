import argparse

from lungseg.splits import (
    create_train_val_split,
    load_records,
    save_split,
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--val-fraction", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    records = load_records(args.manifest)

    train_records, val_records = create_train_val_split(
        records=records,
        val_fraction=args.val_fraction,
        seed=args.seed,
    )

    save_split(train_records, val_records, args.output)

    print(f"Train cases: {len(train_records)}")
    print(f"Validation cases: {len(val_records)}")


if __name__ == "__main__":
    main()