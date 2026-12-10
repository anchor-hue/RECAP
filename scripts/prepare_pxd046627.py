"""Prepare the author-published PXD046627 cell-count gradient for RECAP."""

import argparse
import hashlib
import json
from pathlib import Path
import re
from xml.etree import ElementTree
from zipfile import ZipFile

import numpy as np
import pandas as pd


SPECIES = ("Synechococcus elongatus", "Azotobacter vinelandii")
EXPECTED_RATIOS = set(range(0, 101, 10))
LFQ_PREFIX = "LFQ intensity "
EXCLUDE_FLAGS = ["Reverse", "Potential contaminant", "Only identified by site"]
XLSX_NS = {"s": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}


def read_design(path: Path) -> pd.DataFrame:
    with ZipFile(path) as book:
        strings_xml = ElementTree.fromstring(book.read("xl/sharedStrings.xml"))
        strings = ["".join(item.itertext()) for item in strings_xml.findall("s:si", XLSX_NS)]
        sheet = ElementTree.fromstring(book.read("xl/worksheets/sheet1.xml"))
    records = []
    for row in sheet.findall(".//s:row", XLSX_NS):
        record = {}
        for cell in row.findall("s:c", XLSX_NS):
            value = cell.findtext("s:v", namespaces=XLSX_NS)
            if value is not None:
                record[cell.attrib["r"].rstrip("0123456789")] = (
                    strings[int(value)] if cell.get("t") == "s" else value
                )
        if record:
            records.append(record)
    headers = records.pop(0)
    design = pd.DataFrame(records).rename(columns=headers).set_index("Sample names")
    names = design.index.to_series().str.extract(r"^SA(\d+)-(\d+)_B(\d+)_T(\d+)$")
    ratios = design["Condition"].str.extract(r"cells at ratio of (\d+):(\d+)$")
    if not design.index.is_unique or names.isna().any().any() or not names[[0, 1]].equals(ratios):
        raise ValueError("Sample names and documented cell-count ratios do not match")
    names = names.astype(int)
    replicates = design[["Biological replicates", "Technical replicates"]].astype(int)
    if not np.array_equal(names[[2, 3]].to_numpy(), replicates.to_numpy()):
        raise ValueError("Sample names and documented replicates do not match")
    conditions = {(a, 100 - a, b, t) for a in EXPECTED_RATIOS
                  for b in (1, 2, 3) for t in (1, 2, 3)}
    if set(map(tuple, names.to_numpy())) != conditions:
        raise ValueError("The design must contain all 99 planned measurements")
    names.columns = [*SPECIES, "BiologicalReplicate", "TechnicalReplicate"]
    names["BiologicalSampleID"] = names.index.str.rsplit("_", n=1).str[0]
    return names


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()

    design_path = args.source_dir / "experimental_design.xlsx"
    protein_path = args.source_dir / "proteinGroups.txt"
    design = read_design(design_path)
    quant = pd.read_csv(protein_path, sep="\t", low_memory=False, usecols=lambda name: (
        name in {"Protein IDs", *EXCLUDE_FLAGS} or name.startswith(LFQ_PREFIX)
    ))
    protein_rows = len(quant)
    flagged = quant[EXCLUDE_FLAGS].eq("+").any(axis=1)
    labels = quant["Protein IDs"]
    ambiguous = labels.isna() | labels.duplicated(keep=False)
    values = quant.loc[~(flagged | ambiguous)].set_index("Protein IDs").filter(like=LFQ_PREFIX)
    values = values.T.rename(index=lambda label: label.removeprefix(LFQ_PREFIX))
    if set(values.index) != set(design.index) or not values.index.is_unique:
        raise ValueError("MaxQuant LFQ sample IDs do not match the experiment design")
    measurements = values.reindex(design.index).fillna(0)
    if not np.isfinite(measurements.to_numpy()).all() or (measurements < 0).any().any():
        raise ValueError("Invalid MaxQuant LFQ intensities")
    sample_ids = design["BiologicalSampleID"]
    abundance = measurements.groupby(sample_ids, sort=False).median()
    fractions = design[list(SPECIES)].groupby(sample_ids, sort=False).first() / 100
    pure = fractions.eq(1).any(axis=1)
    labels = fractions.loc[pure].idxmax(axis=1).rename("CellType")
    reference = abundance.loc[pure]

    # Support can come from either organism. A zero LFQ value is kept as no measured signal.
    detected = reference.gt(0).groupby(labels).sum().max(axis=0) >= 2
    center = reference.mean(axis=0)
    scale = reference.std(axis=0, ddof=0)
    proteins = scale.index[detected & (scale > 1e-8)]
    if proteins.empty:
        raise ValueError("No supported variable protein groups in the pure references")
    expression = (abundance.loc[:, proteins] - center[proteins]) / scale[proteins]

    args.out_dir.mkdir(parents=True, exist_ok=True)
    expression.loc[pure].to_csv(args.out_dir / "reference_expression.csv.gz", index_label="SampleID")
    labels.to_csv(args.out_dir / "reference_labels.csv", index_label="SampleID")
    expression.loc[~pure].to_csv(args.out_dir / "target_expression.csv.gz", index_label="SampleID")
    fractions.loc[~pure].to_csv(args.out_dir / "target_fractions.csv", index_label="SampleID")
    pd.DataFrame({"reference_mean": center[proteins], "reference_sd": scale[proteins]}).to_csv(
        args.out_dir / "protein_scaler.csv", index_label="ProteinGroup"
    )
    details = {
        "source": "https://www.iprox.cn/page/project.html?id=IPX0007430000",
        "subproject": "IPX0007430002",
        "source_sha256": {path.name: hashlib.sha256(path.read_bytes()).hexdigest()
                          for path in (design_path, protein_path)},
        "source_protein_rows": protein_rows,
        "maxquant_flagged_protein_rows": int(flagged.sum()),
        "missing_or_duplicate_protein_id_rows": int(ambiguous.sum()),
        "retained_proteins": len(proteins),
        "reference_samples": list(labels.index),
        "target_samples": list(fractions.index[~pure]),
        "technical_aggregation": "median of three LFQ values with missing entries encoded as zero",
        "minimum_pure_biological_replicates_in_either_species": 2,
        "reference_sd_ddof": 0,
    }
    (args.out_dir / "preparation.json").write_text(json.dumps(details, indent=2) + "\n")
    print(f"Prepared {pure.sum()} pure references and {(~pure).sum()} mixtures with {len(proteins)} proteins")


if __name__ == "__main__":
    main()
