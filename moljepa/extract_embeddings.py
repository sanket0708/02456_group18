import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from model_loader import CHECKPOINT, load_moljepa


TASKS = ("regression", "classification")
SHAPES = {"cls": (512,), "predictions": (12, 512), "embeddings": (13, 512)}


def read_molecules(data_dir, include_test=False):
    manifest = json.loads((data_dir / "manifest.json").read_text())["config"]
    if manifest["seed"] != 42 or manifest.get("limit") is not None:
        raise ValueError("Use the full dataset with split seed 42")

    splits = ("train", "val", "test") if include_test else ("train", "val")
    frames, hashes = [], {}
    columns = ["key", "SMILES", "canonical_smiles", "split"]

    for task in TASKS:
        for split in splits:
            name = f"{task}/{split}.csv"
            path = data_dir / name
            frame = pd.read_csv(path, usecols=columns, dtype=str, keep_default_na=False)
            if not frame["split"].eq(split).all():
                raise ValueError(f"Incorrect split in {path}")
            frames.append(frame)
            hashes[name] = hashlib.sha256(path.read_bytes()).hexdigest()
            print(f"{task}/{split}: {len(frame)} rows")

    molecules = pd.concat(frames, ignore_index=True)
    expected_keys = molecules.SMILES.map(lambda s: hashlib.sha256(s.encode()).hexdigest())
    if not expected_keys.eq(molecules.key).all():
        raise ValueError("SMILES and molecule keys do not match")
    if molecules.groupby("canonical_smiles").split.nunique().gt(1).any():
        raise ValueError("Molecule overlap between splits")

    return molecules.drop_duplicates("key").reset_index(drop=True), hashes


def gpu_stats(n, elapsed):
    return {
        "seconds": elapsed,
        "molecules_per_second": n / elapsed,
        "allocated_gib": torch.cuda.max_memory_allocated() / 1024**3,
        "reserved_gib": torch.cuda.max_memory_reserved() / 1024**3,
    }


@torch.inference_mode()
def benchmark(model, smiles):
    results = []
    for batch_size in (32, 64, 128, 256):
        model(smiles[:batch_size])
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()

        for i in range(0, len(smiles), batch_size):
            model(smiles[i:i + batch_size])

        torch.cuda.synchronize()
        stats = {"batch_size": batch_size, **gpu_stats(len(smiles), time.perf_counter() - start)}
        results.append(stats)
        print(stats)
    return results


@torch.inference_mode()
def extract(model, smiles, batch_size):
    features = {name: [] for name in SHAPES}
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()

    for i in range(0, len(smiles), batch_size):
        batch = smiles[i:i + batch_size]
        output = model(batch)
        for name, shape in SHAPES.items():
            tensor = getattr(output, name)
            if tuple(tensor.shape) != (len(batch), *shape):
                raise ValueError(f"Unexpected {name} shape: {tensor.shape}")
            if not torch.isfinite(tensor).all():
                raise ValueError(f"Nonfinite {name} embeddings")
            features[name].append(tensor.float().cpu().numpy())
        if (i // batch_size) % 10 == 0:
            print(f"Encoded {min(i + batch_size, len(smiles))}/{len(smiles)} molecules", flush=True)
        del output

    torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    features = {name: np.concatenate(chunks) for name, chunks in features.items()}
    return features, gpu_stats(len(smiles), elapsed)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--include-test", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--benchmark", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    if args.batch_size < 1:
        parser.error("Batch size must be positive")

    name = "mol_jepa_eval.npz" if args.include_test else "mol_jepa.npz"
    cache = args.output or args.data / "features" / name
    original = args.data / "features" / "mol_jepa.npz"
    if args.include_test and cache.resolve() == original.resolve():
        raise ValueError("Use a separate cache for test embeddings")
    if cache.exists() and not args.overwrite:
        raise FileExistsError(f"{cache} exists; use --overwrite to replace it")

    molecules, hashes = read_molecules(args.data, args.include_test)
    start = time.perf_counter()
    model = load_moljepa()
    torch.cuda.synchronize()
    loading_time = time.perf_counter() - start

    benchmarks = []
    if args.benchmark:
        train = molecules[molecules.split == "train"]
        sample = train.sample(n=min(256, len(train)), random_state=42).SMILES.tolist()
        benchmarks = benchmark(model, sample)

    features, stats = extract(model, molecules.SMILES.tolist(), args.batch_size)
    metadata = {
        "model": "Flogrammer/Mol-JEPA",
        "revision": (CHECKPOINT.parent / "checkpoint_revision.txt").read_text().strip(),
        "parameters": sum(p.numel() for p in model.parameters()),
        "gpu": torch.cuda.get_device_name(0),
        "torch": torch.__version__,
        "precision": "float32",
        "batch_size": args.batch_size,
        "n_molecules": len(molecules),
        "include_test": args.include_test,
        "split_sha256": hashes,
        "loading_seconds": loading_time,
        "benchmark": benchmarks,
        "extraction": stats,
    }

    cache.parent.mkdir(parents=True, exist_ok=True)
    tmp = cache.with_suffix(".tmp.npz")
    np.savez(tmp, keys=molecules.key.to_numpy(dtype=str),
             smiles=molecules.SMILES.to_numpy(dtype=str),
             splits=molecules.split.to_numpy(dtype=str),
             metadata=np.array(json.dumps(metadata)), **features)
    tmp.replace(cache)
    print(f"Saved {len(molecules)} molecules to {cache}")
    print(stats)


if __name__ == "__main__":
    main()
