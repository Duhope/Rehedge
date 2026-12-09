"""Convert the ReHedge benchmark streams to audited MOA-compatible ARFF files."""

from __future__ import annotations

import argparse
import csv
import hashlib
import re
from pathlib import Path

import numpy as np
import pandas as pd


DATASETS = [
    "aggradual",
    "agsudden",
    "sine_g",
    "sine_s",
    "rt_gradual",
    "rt_sudden",
    "ozone",
    "gmsc5k",
    "pakdd5k",
    "weather",
    "spam",
    "phishing",
    "elec",
    "ludata",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", default="all")
    parser.add_argument("--datasets-dir", type=Path, default=Path("./datasets"))
    parser.add_argument(
        "--output-dir", type=Path, default=Path("./baselines/external/data/arff")
    )
    parser.add_argument("--verify-main-loader", action="store_true")
    parser.add_argument("--max-rows", type=int, default=None, help="Smoke-test prefix only.")
    return parser.parse_args()


def resolve_dataset_path(root: Path, dataset: str) -> Path:
    matches = {path.stem.lower(): path for path in root.glob("*.csv")}
    try:
        return matches[dataset.lower()]
    except KeyError as error:
        raise FileNotFoundError(f"No CSV found for dataset {dataset!r} under {root}") from error


def encode_labels(path: Path, labels: pd.Series) -> np.ndarray:
    if "ozone" in path.name.lower():
        mapped = labels.replace({1: 0, 2: 1, 4: 1})
    else:
        mapped = labels.replace({2: 0, -1: 0, 4: 1})
    if not pd.api.types.is_numeric_dtype(mapped):
        raise TypeError(f"Non-numeric labels are unsupported in {path}")
    original = mapped.astype(int).to_numpy()
    classes = sorted(np.unique(original).tolist())
    if len(classes) != 2:
        raise ValueError(f"Expected two classes in {path}, found {classes}")
    class_to_index = {value: index for index, value in enumerate(classes)}
    return np.fromiter(
        (class_to_index[value] for value in original), dtype=np.int64, count=len(original)
    )


def safe_attribute_names(columns: list[object]) -> list[str]:
    result = []
    used: dict[str, int] = {}
    for index, column in enumerate(columns):
        name = re.sub(r"[^A-Za-z0-9_]+", "_", str(column)).strip("_")
        if not name or name[0].isdigit():
            name = f"feature_{index}_{name}" if name else f"feature_{index}"
        count = used.get(name, 0)
        used[name] = count + 1
        result.append(name if count == 0 else f"{name}_{count}")
    return result


def write_arff(path: Path, relation: str, features: pd.DataFrame, labels: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    attributes = safe_attribute_names(features.columns.tolist())
    values = features.to_numpy(dtype=np.float64, copy=False)
    with path.open("w", encoding="utf-8", newline="") as handle:
        handle.write(f"@RELATION {relation}\n\n")
        for attribute in attributes:
            handle.write(f"@ATTRIBUTE {attribute} NUMERIC\n")
        handle.write("@ATTRIBUTE class {0,1}\n\n@DATA\n")
        writer = csv.writer(handle, lineterminator="\n")
        for row, label in zip(values, labels):
            writer.writerow([*(format(float(value), ".12g") for value in row), int(label)])


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def verify_with_main_loader(
    csv_path: Path, features: pd.DataFrame, labels: np.ndarray, max_rows: int | None = None
) -> None:
    from main_al import CSVDatasetInMemory

    loaded = CSVDatasetInMemory(str(csv_path), standardize=False, max_rows=max_rows)
    loaded_labels = loaded.y.detach().cpu().numpy().astype(np.int64)
    if loaded.N != len(features) or loaded.input_dim != features.shape[1]:
        raise AssertionError(
            f"Loader shape mismatch for {csv_path}: "
            f"converter={features.shape}, loader=({loaded.N}, {loaded.input_dim})"
        )
    if not np.array_equal(loaded_labels, labels):
        raise AssertionError(f"Loader label mismatch for {csv_path}")


def main() -> int:
    args = parse_args()
    selected = DATASETS if args.datasets == "all" else [x.strip() for x in args.datasets.split(",")]
    unknown = sorted(set(selected).difference(DATASETS))
    if unknown:
        raise ValueError(f"Unknown datasets: {unknown}")

    manifest = []
    for dataset in selected:
        csv_path = resolve_dataset_path(args.datasets_dir, dataset)
        frame = pd.read_csv(csv_path)
        if args.max_rows is not None:
            frame = frame.iloc[:args.max_rows].copy()
        numeric_columns = frame.iloc[:, :-1].select_dtypes(include=[np.number]).columns
        if len(numeric_columns) == 0:
            raise ValueError(f"No numeric features in {csv_path}")
        features = frame.loc[:, numeric_columns].astype(np.float32)
        if not np.isfinite(features.to_numpy()).all():
            raise ValueError(f"Non-finite feature value in {csv_path}")
        labels = encode_labels(csv_path, frame.iloc[:, -1])
        if args.verify_main_loader:
            verify_with_main_loader(csv_path, features, labels, args.max_rows)

        output_path = args.output_dir / f"{dataset}.arff"
        write_arff(output_path, dataset, features, labels)
        counts = np.bincount(labels, minlength=2)
        manifest.append(
            {
                "dataset": dataset,
                "source_csv": str(csv_path.resolve()),
                "arff_path": str(output_path.resolve()),
                "num_samples": len(features),
                "num_features": features.shape[1],
                "class_0": int(counts[0]),
                "class_1": int(counts[1]),
                "minority_ratio": float(counts.min() / counts.sum()),
                "sha256": sha256(output_path),
            }
        )
        print(
            f"{dataset}: rows={len(features)} features={features.shape[1]} "
            f"classes={counts.tolist()}"
        )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = args.output_dir / "manifest.csv"
    pd.DataFrame(manifest).to_csv(manifest_path, index=False)
    print(f"Wrote {len(manifest)} streams and {manifest_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
