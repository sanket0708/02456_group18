import json
from pathlib import Path

import pandas as pd
from rdkit import Chem

METADATA = Path("moljepa/artifacts/pretraining/metadata.csv")
OUTPUT = Path("moljepa/results/pretraining_overlap.json")

groups = {}
all_keys = set()

# Read molecular structures only, including for the test split.
for task in ("regression", "classification"):
    for split in ("train", "val", "test"):
        df = pd.read_csv(f"data/{task}/{split}.csv", usecols=["canonical_smiles"])

        keys = set()
        invalid = 0

        for smiles in df["canonical_smiles"]:
            mol = Chem.MolFromSmiles(smiles) if isinstance(smiles, str) else None

            key = Chem.MolToInchiKey(mol) if mol is not None else ""

            if not key:
                invalid += 1
                continue

            keys.add(key)

        groups[f"{task}/{split}"] = {"keys": keys, "rows": len(df), "invalid": invalid}

        all_keys.update(keys)

all_connectivity = {k[:14] for k in all_keys}

exact_matches = set()
connectivity_matches = set()
tdc_matches = set()
chembl_matches = set()

scanned = 0
valid_keys = 0

# Stream the metadata instead of loading the entire CSV.
for chunk in pd.read_csv(
    METADATA,
    usecols=["inchi_key", "tdc_path", "chembl_path"],
    chunksize=100_000,
    dtype=str,
):
    scanned += len(chunk)

    keys = chunk["inchi_key"].str.strip().str.upper()
    valid = keys.str.fullmatch(r"[A-Z]{14}-[A-Z]{10}-[A-Z]", na=False)
    valid_keys += int(valid.sum())

    exact = valid & keys.isin(all_keys)
    connectivity = valid & keys.str[:14].isin(all_connectivity)

    exact_matches.update(keys[exact])
    connectivity_matches.update(keys[connectivity].str[:14])

    tdc = chunk["tdc_path"].fillna("").str.strip().ne("")
    chembl = chunk["chembl_path"].fillna("").str.strip().ne("")

    tdc_matches.update(keys[exact & tdc])
    chembl_matches.update(keys[exact & chembl])

    print(f"\rScanned {scanned:,} rows", end="", flush=True)

print("\n")

results = []

for group, info in groups.items():
    keys = info["keys"]
    total = len(keys)

    exact = keys & exact_matches

    connectivity = {k for k in keys if k[:14] in connectivity_matches}

    result = {
        "group": group,
        "rows": info["rows"],
        "invalid_rows": info["invalid"],
        "unique_molecules": total,
        "exact_matches": len(exact),
        "exact_percent": round(100 * len(exact) / total, 4),
        "connectivity_matches": len(connectivity),
        "connectivity_only": len(connectivity - exact),
        "connectivity_percent": round(100 * len(connectivity) / total, 4),
        "exact_matches_with_tdc_path": len(keys & tdc_matches),
        "exact_matches_with_chembl_path": len(keys & chembl_matches),
    }

    results.append(result)

print(pd.DataFrame(results).to_string(index=False))

OUTPUT.parent.mkdir(parents=True, exist_ok=True)

OUTPUT.write_text(
    json.dumps(
        {
            "metadata_rows": scanned,
            "valid_metadata_keys": valid_keys,
            "results": results,
        },
        indent=2,
    )
)

print(f"\nResults saved to {OUTPUT}")
