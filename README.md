# TargetDiff Evaluation

A molecular generation evaluation pipeline that benchmarks AI-generated drug candidates against real protein targets using molecular docking and chemical property metrics — matching the **TargetDiff / CrossDocked** benchmark.

---

## What It Does

Given a set of AI-generated molecules and the protein structures they were designed for, this script computes five standard metrics:

| Metric | Description |
|--------|-------------|
| **Vina Score** | Average/median AutoDock Vina binding affinity across all generated ligands × all proteins |
| **Vina Minimum** | Best (lowest) Vina score per protein, then averaged across proteins |
| **High Affinity** | % of generated ligands that beat the known reference drug's binding affinity |
| **QED** | Quantitative Estimate of Drug-likeness [0–1], higher = more drug-like |
| **SA** | Synthetic Accessibility [0–1], higher = easier to synthesize |

Lower Vina scores (more negative kcal/mol) = stronger predicted binding.

---

## Dependencies

```bash
pip install rdkit vina meeko numpy tqdm
pip install pdb2pqr
```

You also need **AutoDockTools** (`prepare_receptor4.py`) installed and on your `$PATH`, or `obabel` as a fallback for protein preparation.

---

## Data Setup

The script needs three things before running:

### 1. Generated Molecules (`./generated/`)

Your AI-generated molecule files. Two supported layouts:

**Subdirectory layout (preferred):**
```
generated/
  proteinA/
    mol_0.sdf
    mol_1.sdf
    ...
  proteinB/
    mol_0.sdf
    ...
```

**Flat layout:**
```
generated/
  proteinA_0.sdf
  proteinA_1.sdf
  proteinB_0.sdf
  ...
```

Accepted formats: `.sdf`, `.mol`, `.mol2`

Each molecule **must have a 3D conformer** (xyz coordinates) — the script uses the first molecule's coordinates to define the docking search box.

---

### 2. Protein Structures (`./data/crossdocked_v1.1_rmsd1.0/`)

PDB files for each protein target. The script looks for files named:
- `{protein_name}.pdb`
- `{protein_name}_protein.pdb`
- `{protein_name}_rec.pdb`

It will also search recursively if no exact match is found.

**Source:** Download the [CrossDocked2020](https://github.com/gnina/CrossDocked2020) dataset:

```bash
wget https://bits.csb.pitt.edu/files/crossdock2020/CrossDocked2020_v1.1.tgz
mkdir -p ./data
tar -xzf CrossDocked2020_v1.1.tgz -C ./data/
```

---

### 3. SA Score Data (`fpscores.pkl.gz`)

Required for the SA metric. Auto-download with:

```bash
python eval.py --download_fscores
```

This downloads from the official RDKit repository and saves `fpscores.pkl.gz` to the current directory.

---

### 4. Reference Affinities (optional, for High Affinity metric)

A CSV or JSON with the known binding affinity of the reference/native ligand for each protein.

**CSV format:**
```csv
protein,affinity
proteinA,-8.3
proteinB,-7.1
```
or with SMILES:
```csv
protein,smiles,affinity
proteinA,CCO,-8.3
```

**JSON format:**
```json
{
  "proteinA": -8.3,
  "proteinB": -7.1
}
```

Affinities are in **kcal/mol** (negative values = stronger binding).

---

## How to Run

### Basic run (QED + SA only, no docking):
```bash
python eval.py \
  --generated_dir ./generated/ \
  --skip_docking
```

### Full evaluation with docking:
```bash
python eval.py \
  --generated_dir  ./generated/ \
  --protein_dir    ./data/crossdocked_v1.1_rmsd1.0/ \
  --reference_csv  ./data/ref_affinities.csv \
  --output         ./eval_results.json \
  --n_workers      8 \
  --exhaustiveness 8 \
  --docking_mode   dock
```

### All CLI options:

| Flag | Default | Description |
|------|---------|-------------|
| `--generated_dir` | *(required)* | Directory of generated molecule files |
| `--protein_dir` | `./data/crossdocked_v1.1_rmsd1.0` | Directory of protein `.pdb` files |
| `--reference_csv` | `None` | CSV with reference binding affinities |
| `--reference_json` | `None` | JSON with reference binding affinities |
| `--output` | `./eval_results.json` | Path to save summary results |
| `--output_dir` | `./eval_output` | Directory for caches and intermediate files |
| `--docking_mode` | `dock` | `dock`, `score_only`, or `minimize` |
| `--exhaustiveness` | `8` | Vina search exhaustiveness (higher = slower, more thorough) |
| `--n_workers` | `4` | Parallel workers for docking |
| `--skip_docking` | `False` | Skip Vina docking, compute only QED and SA |
| `--fpscores_path` | `None` | Custom path to `fpscores.pkl.gz` |
| `--download_fscores` | — | Download `fpscores.pkl.gz` and exit |

---

## How It Runs — Step by Step

```
python eval.py
│
├── 1. Load molecules
│     └── Reads all .sdf/.mol files from --generated_dir
│         Groups them by protein name
│
├── 2. Load reference affinities (optional)
│     └── Reads CSV or JSON ground-truth binding scores
│
├── 3. Compute QED & SA
│     └── For every molecule:
│           QED  → rdkit.Chem.QED.qed()
│           SA   → Morgan fingerprint + Ertl & Schuffenhauer scoring (fpscores.pkl.gz)
│
├── 4. Run AutoDock Vina docking (per protein)
│     ├── Find protein .pdb file in --protein_dir
│     ├── Prepare protein → .pdbqt
│     │     pdb2pqr → prepare_receptor4.py (fallback: obabel)
│     │     Results cached in ./eval_output/protein_pdbqt_cache/
│     ├── Define docking box from first ligand's 3D coordinates
│     │     Min box size: 22.5 Å per dimension
│     └── Dock each molecule (parallel via ProcessPoolExecutor)
│           meeko converts mol → .pdbqt
│           Vina docks and returns best affinity (kcal/mol)
│
├── 5. Aggregate metrics
│     ├── Vina Score   → mean/median of all docking scores
│     ├── Vina Minimum → best score per protein → mean/median
│     ├── High Affinity→ % ligands beating reference per protein → mean/median
│     ├── QED          → mean/median across all molecules
│     └── SA           → mean/median across all molecules
│
└── 6. Save results
      ├── eval_results.json              (summary metrics)
      └── eval_results_per_protein.json  (raw scores per protein)
```

---

## Output

### Console output:
```
==================================================
  EVALUATION RESULTS
==================================================

  Molecules evaluated (chem): 1000
  Molecules docked          : 987
  Proteins w/ reference     : 100

--------------------------------------------------
  VINA SCORE  (all docked: mean / median)
    Mean   : -6.821
    Median : -6.940

--------------------------------------------------
  VINA MINIMUM  (best per protein: mean / median)
    Mean   : -8.312
    Median : -8.150

--------------------------------------------------
  HIGH AFFINITY  (% beating reference: mean / median)
    Mean   : 43.2%
    Median : 41.0%

--------------------------------------------------
  QED  [0,1] higher=more drug-like
    Mean   : 0.531
    Median : 0.548

--------------------------------------------------
  SA  [0,1] higher=easier to synthesize
    Mean   : 0.612
    Median : 0.630
==================================================
```

### JSON output (`eval_results.json`):
```json
{
  "qed_mean": 0.531,
  "qed_median": 0.548,
  "sa_mean": 0.612,
  "sa_median": 0.630,
  "vina_score_mean": -6.821,
  "vina_score_median": -6.940,
  "n_docked": 987,
  "vina_min_mean": -8.312,
  "vina_min_median": -8.150,
  "high_affinity_mean_pct": 43.2,
  "high_affinity_median_pct": 41.0,
  "n_proteins_with_ref": 100
}
```

---

## File Structure

```
targetdiff/
├── eval.py                         # Main evaluation script
├── fpscores.pkl.gz                 # SA scorer data (download with --download_fscores)
├── README.md
│
├── generated/                      # Your generated molecules (you provide this)
│   ├── protein_name_1/
│   │   ├── mol_0.sdf
│   │   └── mol_1.sdf
│   └── protein_name_2/
│       └── mol_0.sdf
│
├── data/                           # Protein PDB files (CrossDocked2020)
│   └── crossdocked_v1.1_rmsd1.0/
│       ├── protein_name_1.pdb
│       └── protein_name_2.pdb
│
└── eval_output/                    # Auto-created at runtime
    └── protein_pdbqt_cache/        # Cached prepared protein files
```

---

## Docking Modes

| Mode | Description | Speed |
|------|-------------|-------|
| `dock` | Full flexible docking — searches for best binding pose | Slow |
| `minimize` | Local energy minimization from current pose | Fast |
| `score_only` | Score the molecule at its current 3D position, no search | Fastest |

Use `score_only` or `minimize` for quick sanity checks. Use `dock` for real evaluation.

---

## Notes

- Protein PDBQT files are **cached** in `./eval_output/protein_pdbqt_cache/` — preparation only runs once per protein.
- Molecules that fail to dock (bad geometry, conversion errors) are recorded as `null` in the per-protein JSON and excluded from score averages.
- The docking box is derived from the **first molecule's 3D coordinates** per protein. All generated molecules for that protein are docked into the same box.
- Minimum docking box size is **22.5 Å** per dimension (Vina requirement).
