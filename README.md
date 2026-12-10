# RECAP

Run the following commands from this directory. Packaged inputs are in `data/`.
Replace `cuda:0` with `cpu` to run on a CPU.

## Installation

Use Python 3.10 and install the dependencies:

```bash
python -m pip install -r requirements.txt
```

## Benchmark datasets

For dataset descriptions, original data sources, and test-mixture construction, see [DATASETS.md](DATASETS.md).

Run one dataset (dataset names are listed in `data/benchmark_manifest.json`):

```bash
python run_recap.py benchmark --dataset murine --seed 2021 --device cuda:0
```

Run all seven datasets, then evaluate:

```bash
python scripts/run_benchmarks.py --seeds 2021 --devices cuda:0
python scripts/summarize_benchmarks.py --seed 2021
```

To run all ten seeds:

```bash
benchmark_seeds=2021,2022,2023,2024,2025,2026,2027,2028,2029,2030
python scripts/run_benchmarks.py --seeds "$benchmark_seeds" --devices cuda:0
python scripts/summarize_benchmarks.py --seeds "$benchmark_seeds"
```

For multiple GPUs, use `--devices cuda:0,cuda:1`.

## Experimental microbial mixtures (PXD046627)

The packaged experiment uses six pure reference profiles (three per species)
from *Synechococcus elongatus* and *Azotobacter vinelandii* and 27 measured
mixtures at nine predefined cell-count fractions. See [DATASETS.md](DATASETS.md#microbial-cell-count-mixtures-pxd046627)
for the original data and input preparation.

Run the three manuscript seeds and score the fractions:

```bash
python scripts/run_pxd046627.py --device cuda:0
python scripts/analyze_pxd046627.py
```

The runs use seeds `2021`, `2022`, and `2023`, `z_score` normalization and a
single Dirichlet concentration of `0.3`. RECAP uses the mixture protein
abundances for unlabeled adaptation. The scoring script reads the predefined
cell-count fractions after inference and reports Pearson correlation, CCC,
MAE, RMSE and species-specific signed bias on the original fraction scale.

Per-seed outputs and the pooled summaries are under
`results/physical/pxd046627/`. To run one seed, use `python run_recap.py physical --seed 2021 --device cuda:0`.
The scoring command uses all three seeds.

## SCPro spatial analysis

SCPro uses separate scripts and retains its existing model normalization and
training settings. Run the `immune9`, `treg8`, and `main14` modes, then compute
the spatial summaries and T8 gene-set analysis. These scripts do not draw figures.

```bash
python scripts/run_scpro.py --devices cuda:0
python scripts/analyze_scpro.py --seed 2021
```

For multiple GPUs, use `--devices cuda:0,cuda:1,cuda:2`.
SCPro model outputs are under `results/scpro/`; summaries are under
`analysis/scpro/`.

## Evaluation tests

```bash
python -m unittest discover -s tests -v
```
