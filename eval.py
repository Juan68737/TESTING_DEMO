#!/usr/bin/env python3
"""
eval.py - Molecular generation evaluation script

Metrics (matching TargetDiff / CrossDocked benchmark):
  - Vina Score    : avg/median over all 100 ligands × 100 proteins = 10,000 scores
  - Vina Minimum  : best vina score per protein → avg/median across 100 proteins
  - High Affinity : % of generated ligands beating the reference ground-truth affinity
                    → mean/median across proteins
  - QED           : Quantitative Estimate of Drug-likeness [0,1], higher = better
  - SA            : Synthetic Accessibility (normalized [0,1]), higher = easier to make

Usage:
  python eval.py \
    --generated_dir  ./generated/          \   # one subdir per protein: {prot_name}/{mol_i}.sdf
    --protein_dir    ./data/crossdocked/   \   # protein PDB files: {prot_name}.pdb
    --reference_csv  ./data/ref_affinities.csv \  # CSV: protein,smiles,affinity (kcal/mol)
    --output         ./eval_results.json   \
    --n_workers      8                     \
    --exhaustiveness 8                     \
    --docking_mode   dock                      # dock | score_only | minimize

Dependencies:
  pip install rdkit vina meeko numpy tqdm
  pip install pdb2pqr                          # for protein preparation
  # Download fpscores.pkl.gz (SA scorer data):
  python eval.py --download_fscores
"""

import argparse
import csv
import gzip
import json
import math
import os
import pickle
import shutil
import subprocess
import sys
import tempfile
import urllib.request
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem, rdMolDescriptors
from rdkit.Chem.QED import qed as rdkit_qed
from tqdm import tqdm

RDLogger.DisableLog("rdApp.*")

# ---------------------------------------------------------------------------
# SA Scorer (Ertl & Schuffenhauer)
# Adapted from TargetDiff — no rdkit.six dependency
# ---------------------------------------------------------------------------

_fscores: Optional[dict] = None
FPSCORES_URL = (
    "https://github.com/rdkit/rdkit/raw/master/"
    "Contrib/SA_Score/fpscores.pkl.gz"
)


def load_fscores(path: Optional[str] = None) -> None:
    global _fscores
    if _fscores is not None:
        return

    candidates = [
        path,
        os.path.join(os.path.dirname(__file__), "fpscores.pkl.gz"),
        os.path.join(os.path.dirname(__file__), "utils", "evaluation", "fpscores.pkl.gz"),
    ]
    for p in candidates:
        if p and os.path.exists(p):
            with gzip.open(p) as f:
                data = pickle.load(f)
            out = {}
            for row in data:
                for j in range(1, len(row)):
                    out[row[j]] = float(row[0])
            _fscores = out
            return

    raise FileNotFoundError(
        "fpscores.pkl.gz not found. Run:\n"
        f"  python eval.py --download_fscores\n"
        f"or download manually from:\n  {FPSCORES_URL}"
    )


def download_fscores(dest: str = ".") -> str:
    out_path = os.path.join(dest, "fpscores.pkl.gz")
    print(f"Downloading fpscores.pkl.gz → {out_path}")
    urllib.request.urlretrieve(FPSCORES_URL, out_path)
    print("Done.")
    return out_path


def _raw_sa_score(mol: Chem.Mol) -> float:
    """Compute raw SA score in [1, 10] — lower means easier to synthesize."""
    load_fscores()
    fp = rdMolDescriptors.GetMorganFingerprint(mol, 2)
    fps = fp.GetNonzeroElements()
    if not fps:
        return 10.0

    total_count = sum(fps.values())
    score1 = sum(_fscores.get(bid, -4) * v for bid, v in fps.items()) / total_count

    n_atoms = mol.GetNumAtoms()
    n_chiral = len(Chem.FindMolChiralCenters(mol, includeUnassigned=True))
    ri = mol.GetRingInfo()
    n_bridgeheads = rdMolDescriptors.CalcNumBridgeheadAtoms(mol)
    n_spiro = rdMolDescriptors.CalcNumSpiroAtoms(mol)
    n_macrocycles = sum(1 for r in ri.AtomRings() if len(r) > 8)

    score2 = (
        -(n_atoms**1.005 - n_atoms)
        - math.log10(n_chiral + 1)
        - math.log10(n_spiro + 1)
        - math.log10(n_bridgeheads + 1)
        - (math.log10(2) if n_macrocycles > 0 else 0.0)
    )
    score3 = math.log(float(n_atoms) / len(fps)) * 0.5 if n_atoms > len(fps) else 0.0

    raw = score1 + score2 + score3
    # Normalize to [1, 10]
    sa = 11.0 - (raw - (-4.0) + 1.0) / (2.5 - (-4.0)) * 9.0
    if sa > 8.0:
        sa = 8.0 + math.log(sa + 1.0 - 9.0)
    return max(1.0, min(10.0, sa))


def compute_sa(mol: Chem.Mol) -> float:
    """Normalized SA score in [0, 1]. Higher = more synthetically accessible."""
    clean = Chem.MolFromSmiles(Chem.MolToSmiles(mol))
    if clean is None:
        return 0.0
    return round((10.0 - _raw_sa_score(clean)) / 9.0, 4)


def compute_qed(mol: Chem.Mol) -> float:
    return round(rdkit_qed(mol), 4)


# ---------------------------------------------------------------------------
# Ligand / Protein preparation for Vina
# ---------------------------------------------------------------------------


def mol_to_pdbqt(mol: Chem.Mol, out_path: str) -> bool:
    """Convert RDKit mol → PDBQT using meeko."""
    try:
        from meeko import MoleculePreparation

        preparator = MoleculePreparation()
        mol_setups = preparator.prepare(mol)
        if not mol_setups:
            return False
        setup = mol_setups[0]
        pdbqt_string, _, _ = MoleculePreparation.write_pdbqt_string(setup)
        with open(out_path, "w") as f:
            f.write(pdbqt_string)
        return True
    except Exception as e:
        return False


def protein_to_pdbqt(pdb_path: str, out_dir: str) -> Optional[str]:
    """
    Prepare protein PDBQT using pdb2pqr + AutoDockTools prepare_receptor4.py.
    Results are cached per protein.
    """
    pdb_stem = Path(pdb_path).stem
    pdbqt_path = os.path.join(out_dir, f"{pdb_stem}.pdbqt")
    if os.path.exists(pdbqt_path):
        return pdbqt_path

    pqr_path = os.path.join(out_dir, f"{pdb_stem}.pqr")

    # Step 1: pdb2pqr
    try:
        subprocess.run(
            ["pdb2pqr30", "--ff=AMBER", "--noopt", pdb_path, pqr_path],
            check=True, capture_output=True,
        )
    except (subprocess.CalledProcessError, FileNotFoundError):
        # Fallback: copy pdb as-is (Vina can sometimes handle raw PDB)
        shutil.copy(pdb_path, pqr_path)

    # Step 2: prepare_receptor4.py (AutoDockTools)
    try:
        subprocess.run(
            ["prepare_receptor4.py", "-r", pqr_path, "-o", pdbqt_path, "-A", "hydrogens"],
            check=True, capture_output=True,
        )
        return pdbqt_path
    except (subprocess.CalledProcessError, FileNotFoundError):
        pass

    # Fallback: try obabel
    try:
        subprocess.run(
            ["obabel", pqr_path, "-O", pdbqt_path, "-xr"],
            check=True, capture_output=True,
        )
        return pdbqt_path
    except (subprocess.CalledProcessError, FileNotFoundError):
        return None


def get_ligand_box(mol: Chem.Mol, size_factor: float = 1.0, buffer: float = 5.0):
    """Compute docking box center and size from the ligand's 3D conformer."""
    conf = mol.GetConformer()
    pos = conf.GetPositions()
    center = (pos.max(axis=0) + pos.min(axis=0)) / 2.0
    size = (pos.max(axis=0) - pos.min(axis=0)) * size_factor + buffer
    # Vina requires at least 22.5 Å per dimension
    size = np.maximum(size, 22.5)
    return center.tolist(), size.tolist()


# ---------------------------------------------------------------------------
# Single-molecule docking
# ---------------------------------------------------------------------------


def dock_single(
    mol: Chem.Mol,
    protein_pdbqt: str,
    center: List[float],
    box_size: List[float],
    mode: str = "dock",
    exhaustiveness: int = 8,
    tmp_dir: Optional[str] = None,
) -> Optional[float]:
    """
    Dock a single ligand against a prepared protein.
    Returns the best affinity (kcal/mol) or None on failure.
    """
    try:
        from vina import Vina
    except ImportError:
        raise ImportError("Install vina: pip install vina")

    own_tmp = tmp_dir is None
    if own_tmp:
        tmp_dir = tempfile.mkdtemp()

    try:
        lig_pdbqt = os.path.join(tmp_dir, "lig.pdbqt")
        if not mol_to_pdbqt(mol, lig_pdbqt):
            return None

        v = Vina(sf_name="vina", verbosity=0)
        v.set_receptor(protein_pdbqt)
        v.set_ligand_from_file(lig_pdbqt)
        v.compute_vina_maps(
            center=center,
            box_size=box_size,
        )

        if mode == "score_only":
            return v.score()[0]
        elif mode == "minimize":
            return v.optimize()[0]
        else:  # dock
            v.dock(exhaustiveness=exhaustiveness, n_poses=1)
            return v.energies(n_poses=1)[0][0]
    except Exception:
        return None
    finally:
        if own_tmp:
            shutil.rmtree(tmp_dir, ignore_errors=True)


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------


def load_generated_mols(generated_dir: str) -> Dict[str, List[Chem.Mol]]:
    """
    Load generated molecules from disk.

    Expected layout:
      generated_dir/
        {protein_name}/
          mol_0.sdf
          mol_1.sdf
          ...

    Alternatively, a flat directory with files named {protein_name}_{i}.sdf.
    Also accepts .mol and .mol2 files.
    """
    result: Dict[str, List[Chem.Mol]] = defaultdict(list)
    generated_path = Path(generated_dir)

    # Check for subdirectory layout first
    subdirs = [d for d in generated_path.iterdir() if d.is_dir()]
    if subdirs:
        for subdir in sorted(subdirs):
            prot_name = subdir.name
            for sdf_file in sorted(subdir.glob("*.sdf")):
                suppl = Chem.SDMolSupplier(str(sdf_file), removeHs=False)
                for mol in suppl:
                    if mol is not None:
                        result[prot_name].append(mol)
            for mol_file in sorted(subdir.glob("*.mol")):
                mol = Chem.MolFromMolFile(str(mol_file), removeHs=False)
                if mol is not None:
                    result[prot_name].append(mol)
    else:
        # Flat layout: {protein}_{idx}.sdf
        for sdf_file in sorted(generated_path.glob("*.sdf")):
            # Try to parse protein name as everything before the last underscore+number
            stem = sdf_file.stem
            parts = stem.rsplit("_", 1)
            prot_name = parts[0] if len(parts) == 2 and parts[1].isdigit() else stem
            suppl = Chem.SDMolSupplier(str(sdf_file), removeHs=False)
            for mol in suppl:
                if mol is not None:
                    result[prot_name].append(mol)

    return dict(result)


def load_reference_affinities(ref_csv: str) -> Dict[str, float]:
    """
    Load ground-truth reference affinities.
    CSV format: protein,smiles,affinity   (affinity in kcal/mol, negative = stronger)
    Or:         protein,affinity
    """
    ref: Dict[str, float] = {}
    with open(ref_csv) as f:
        reader = csv.DictReader(f)
        for row in reader:
            prot = row.get("protein") or row.get("protein_name") or row.get("target")
            aff_str = row.get("affinity") or row.get("vina_score") or row.get("score")
            if prot and aff_str:
                ref[prot.strip()] = float(aff_str)
    return ref


def load_reference_affinities_json(ref_json: str) -> Dict[str, float]:
    """Load reference affinities from JSON: {protein_name: affinity}"""
    with open(ref_json) as f:
        return {k: float(v) for k, v in json.load(f).items()}


# ---------------------------------------------------------------------------
# Metric computation
# ---------------------------------------------------------------------------


def eval_vina_score(per_protein_scores: Dict[str, List[float]]) -> dict:
    """
    Vina Score: avg/median of ALL scores (100 ligands × 100 proteins).
    Only includes successfully docked ligands.
    """
    all_scores = [s for scores in per_protein_scores.values() for s in scores if s is not None]
    if not all_scores:
        return {"vina_score_mean": None, "vina_score_median": None, "n_docked": 0}
    return {
        "vina_score_mean": float(np.mean(all_scores)),
        "vina_score_median": float(np.median(all_scores)),
        "n_docked": len(all_scores),
    }


def eval_vina_minimum(per_protein_scores: Dict[str, List[float]]) -> dict:
    """
    Vina Minimum: best (lowest) score per protein → avg/median across proteins.
    """
    mins = []
    for prot, scores in per_protein_scores.items():
        valid = [s for s in scores if s is not None]
        if valid:
            mins.append(min(valid))
    if not mins:
        return {"vina_min_mean": None, "vina_min_median": None}
    return {
        "vina_min_mean": float(np.mean(mins)),
        "vina_min_median": float(np.median(mins)),
    }


def eval_high_affinity(
    per_protein_scores: Dict[str, List[float]],
    reference_affinities: Dict[str, float],
) -> dict:
    """
    High Affinity: % of generated ligands that beat the reference affinity per protein.
    Reports mean/median across proteins (only those with a reference affinity).
    """
    pct_list = []
    for prot, scores in per_protein_scores.items():
        if prot not in reference_affinities:
            continue
        ref_aff = reference_affinities[prot]
        valid = [s for s in scores if s is not None]
        if not valid:
            continue
        n_better = sum(1 for s in valid if s < ref_aff)  # lower = stronger binding
        pct_list.append(100.0 * n_better / len(valid))

    if not pct_list:
        return {
            "high_affinity_mean_pct": None,
            "high_affinity_median_pct": None,
            "n_proteins_with_ref": 0,
        }
    return {
        "high_affinity_mean_pct": float(np.mean(pct_list)),
        "high_affinity_median_pct": float(np.median(pct_list)),
        "n_proteins_with_ref": len(pct_list),
    }


def eval_chem_props(mols_by_protein: Dict[str, List[Chem.Mol]]) -> dict:
    """QED and SA across all successfully evaluated molecules."""
    qed_scores, sa_scores = [], []
    for prot, mols in mols_by_protein.items():
        for mol in mols:
            try:
                qed_scores.append(compute_qed(mol))
            except Exception:
                pass
            try:
                sa_scores.append(compute_sa(mol))
            except Exception:
                pass

    result = {}
    if qed_scores:
        result["qed_mean"] = float(np.mean(qed_scores))
        result["qed_median"] = float(np.median(qed_scores))
    else:
        result["qed_mean"] = result["qed_median"] = None

    if sa_scores:
        result["sa_mean"] = float(np.mean(sa_scores))
        result["sa_median"] = float(np.median(sa_scores))
    else:
        result["sa_mean"] = result["sa_median"] = None

    result["n_mols_chem"] = len(qed_scores)
    return result


# ---------------------------------------------------------------------------
# Docking worker (for multiprocessing)
# ---------------------------------------------------------------------------


def _dock_worker_args(args_tuple):
    """Unpacked worker for ProcessPoolExecutor."""
    (
        mol_sdf_str,
        protein_pdbqt,
        center,
        box_size,
        mode,
        exhaustiveness,
    ) = args_tuple

    mol = Chem.MolFromMolBlock(mol_sdf_str, removeHs=False)
    if mol is None:
        return None
    return dock_single(mol, protein_pdbqt, center, box_size, mode, exhaustiveness)


# ---------------------------------------------------------------------------
# Main evaluation pipeline
# ---------------------------------------------------------------------------


def run_eval(args) -> dict:
    print("\n=== Loading generated molecules ===")
    mols_by_protein = load_generated_mols(args.generated_dir)
    n_proteins = len(mols_by_protein)
    n_total = sum(len(v) for v in mols_by_protein.values())
    print(f"  Proteins : {n_proteins}")
    print(f"  Total mols: {n_total}")

    # Load reference affinities
    reference_affinities: Dict[str, float] = {}
    if args.reference_csv:
        reference_affinities = load_reference_affinities(args.reference_csv)
        print(f"  Reference affinities loaded: {len(reference_affinities)} proteins")
    elif args.reference_json:
        reference_affinities = load_reference_affinities_json(args.reference_json)
        print(f"  Reference affinities loaded: {len(reference_affinities)} proteins")

    # ---- Chemical properties (QED, SA) ----
    print("\n=== Computing QED and SA ===")
    try:
        load_fscores()
    except FileNotFoundError as e:
        print(f"WARNING: {e}\nSA scores will not be computed.")
        skip_sa = True
    else:
        skip_sa = False

    qed_all, sa_all = [], []
    for prot, mols in tqdm(mols_by_protein.items(), desc="Chem props"):
        for mol in mols:
            try:
                qed_all.append(compute_qed(mol))
            except Exception:
                pass
            if not skip_sa:
                try:
                    sa_all.append(compute_sa(mol))
                except Exception:
                    pass

    chem_metrics = {}
    if qed_all:
        chem_metrics["qed_mean"] = float(np.mean(qed_all))
        chem_metrics["qed_median"] = float(np.median(qed_all))
    chem_metrics["n_mols_chem"] = len(qed_all)
    if sa_all:
        chem_metrics["sa_mean"] = float(np.mean(sa_all))
        chem_metrics["sa_median"] = float(np.median(sa_all))

    # ---- Vina Docking ----
    per_protein_scores: Dict[str, List[Optional[float]]] = defaultdict(list)

    if args.skip_docking:
        print("\n=== Skipping Vina docking (--skip_docking) ===")
    else:
        print(f"\n=== Running Vina docking (mode={args.docking_mode}) ===")
        protein_cache_dir = os.path.join(args.output_dir, "protein_pdbqt_cache")
        os.makedirs(protein_cache_dir, exist_ok=True)

        for prot_name in tqdm(sorted(mols_by_protein.keys()), desc="Proteins"):
            mols = mols_by_protein[prot_name]
            if not mols:
                continue

            # Find protein PDB
            pdb_path = None
            for ext in [".pdb", "_protein.pdb", "_rec.pdb"]:
                candidate = os.path.join(args.protein_dir, prot_name + ext)
                if os.path.exists(candidate):
                    pdb_path = candidate
                    break
            if pdb_path is None:
                # Search recursively
                matches = list(Path(args.protein_dir).rglob(f"{prot_name}*.pdb"))
                if matches:
                    pdb_path = str(matches[0])

            if pdb_path is None:
                print(f"  [WARNING] No PDB found for {prot_name}, skipping docking.")
                per_protein_scores[prot_name] = [None] * len(mols)
                continue

            # Prepare protein PDBQT (cached)
            protein_pdbqt = protein_to_pdbqt(pdb_path, protein_cache_dir)
            if protein_pdbqt is None:
                print(f"  [WARNING] Protein prep failed for {prot_name}, skipping.")
                per_protein_scores[prot_name] = [None] * len(mols)
                continue

            # Use the first valid ligand conformer to define the docking box
            ref_mol = next((m for m in mols if m.GetNumConformers() > 0), None)
            if ref_mol is None:
                print(f"  [WARNING] No 3D conformer found for {prot_name} ligands, skipping.")
                per_protein_scores[prot_name] = [None] * len(mols)
                continue

            center, box_size = get_ligand_box(ref_mol)

            # Prepare worker args
            worker_args = []
            for mol in mols:
                mol_sdf = Chem.MolToMolBlock(mol)
                worker_args.append((
                    mol_sdf,
                    protein_pdbqt,
                    center,
                    box_size,
                    args.docking_mode,
                    args.exhaustiveness,
                ))

            # Run docking (parallel within protein)
            if args.n_workers > 1:
                with ProcessPoolExecutor(max_workers=args.n_workers) as executor:
                    futures = [executor.submit(_dock_worker_args, a) for a in worker_args]
                    scores = [f.result() for f in futures]
            else:
                scores = [_dock_worker_args(a) for a in worker_args]

            per_protein_scores[prot_name] = scores
            n_ok = sum(1 for s in scores if s is not None)
            print(f"  {prot_name}: {n_ok}/{len(scores)} docked successfully")

    # ---- Aggregate Metrics ----
    print("\n=== Aggregating metrics ===")
    vina_score_metrics = eval_vina_score(per_protein_scores)
    vina_min_metrics = eval_vina_minimum(per_protein_scores)
    high_aff_metrics = eval_high_affinity(per_protein_scores, reference_affinities)

    results = {
        **chem_metrics,
        **vina_score_metrics,
        **vina_min_metrics,
        **high_aff_metrics,
        "per_protein_scores": {
            k: [v for v in vs] for k, vs in per_protein_scores.items()
        },
    }

    return results


# ---------------------------------------------------------------------------
# Pretty print
# ---------------------------------------------------------------------------


def print_results(results: dict) -> None:
    sep = "-" * 50

    print(f"\n{'=' * 50}")
    print("  EVALUATION RESULTS")
    print(f"{'=' * 50}")

    print(f"\n  Molecules evaluated (chem): {results.get('n_mols_chem', 'N/A')}")
    print(f"  Molecules docked          : {results.get('n_docked', 'N/A')}")
    print(f"  Proteins w/ reference     : {results.get('n_proteins_with_ref', 'N/A')}")

    print(f"\n{sep}")
    print("  VINA SCORE  (all docked: mean / median)")
    vs_mean = results.get("vina_score_mean")
    vs_med = results.get("vina_score_median")
    print(f"    Mean   : {vs_mean:.3f}" if vs_mean is not None else "    Mean   : N/A")
    print(f"    Median : {vs_med:.3f}" if vs_med is not None else "    Median : N/A")

    print(f"\n{sep}")
    print("  VINA MINIMUM  (best per protein: mean / median)")
    vm_mean = results.get("vina_min_mean")
    vm_med = results.get("vina_min_median")
    print(f"    Mean   : {vm_mean:.3f}" if vm_mean is not None else "    Mean   : N/A")
    print(f"    Median : {vm_med:.3f}" if vm_med is not None else "    Median : N/A")

    print(f"\n{sep}")
    print("  HIGH AFFINITY  (% beating reference: mean / median)")
    ha_mean = results.get("high_affinity_mean_pct")
    ha_med = results.get("high_affinity_median_pct")
    print(f"    Mean   : {ha_mean:.1f}%" if ha_mean is not None else "    Mean   : N/A")
    print(f"    Median : {ha_med:.1f}%" if ha_med is not None else "    Median : N/A")

    print(f"\n{sep}")
    print("  QED  [0,1] higher=more drug-like")
    qed_mean = results.get("qed_mean")
    qed_med = results.get("qed_median")
    print(f"    Mean   : {qed_mean:.3f}" if qed_mean is not None else "    Mean   : N/A")
    print(f"    Median : {qed_med:.3f}" if qed_med is not None else "    Median : N/A")

    print(f"\n{sep}")
    print("  SA  [0,1] higher=easier to synthesize")
    sa_mean = results.get("sa_mean")
    sa_med = results.get("sa_median")
    print(f"    Mean   : {sa_mean:.3f}" if sa_mean is not None else "    Mean   : N/A")
    print(f"    Median : {sa_med:.3f}" if sa_med is not None else "    Median : N/A")

    print(f"\n{'=' * 50}\n")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate molecular generation: Vina Score, Vina Min, High Affinity, QED, SA"
    )
    parser.add_argument(
        "--generated_dir", type=str,
        help="Directory of generated molecules. Subdirs per protein or flat layout.",
    )
    parser.add_argument(
        "--protein_dir", type=str, default="./data/crossdocked_v1.1_rmsd1.0",
        help="Directory containing protein PDB files.",
    )
    parser.add_argument(
        "--reference_csv", type=str, default=None,
        help="CSV with ground-truth affinities: protein,affinity (for High Affinity metric).",
    )
    parser.add_argument(
        "--reference_json", type=str, default=None,
        help="JSON with ground-truth affinities: {protein_name: affinity}.",
    )
    parser.add_argument(
        "--output", type=str, default="./eval_results.json",
        help="Output JSON file for results.",
    )
    parser.add_argument(
        "--output_dir", type=str, default="./eval_output",
        help="Output directory for caches and intermediate files.",
    )
    parser.add_argument(
        "--docking_mode", type=str, default="dock",
        choices=["dock", "score_only", "minimize"],
        help="Vina docking mode.",
    )
    parser.add_argument(
        "--exhaustiveness", type=int, default=8,
        help="Vina exhaustiveness (higher = more thorough, slower).",
    )
    parser.add_argument(
        "--n_workers", type=int, default=4,
        help="Number of parallel workers for docking.",
    )
    parser.add_argument(
        "--skip_docking", action="store_true",
        help="Skip Vina docking (compute only QED and SA).",
    )
    parser.add_argument(
        "--fpscores_path", type=str, default=None,
        help="Path to fpscores.pkl.gz for SA scorer.",
    )
    parser.add_argument(
        "--download_fscores", action="store_true",
        help="Download fpscores.pkl.gz and exit.",
    )

    args = parser.parse_args()

    if args.download_fscores:
        download_fscores(".")
        sys.exit(0)

    if not args.generated_dir:
        parser.error("--generated_dir is required.")

    os.makedirs(args.output_dir, exist_ok=True)

    if args.fpscores_path:
        load_fscores(args.fpscores_path)

    results = run_eval(args)
    print_results(results)

    # Save results (exclude per-protein raw scores to keep JSON clean unless needed)
    save_results = {k: v for k, v in results.items() if k != "per_protein_scores"}
    with open(args.output, "w") as f:
        json.dump(save_results, f, indent=2)
    print(f"Results saved to {args.output}")

    # Save per-protein scores separately
    per_prot_path = args.output.replace(".json", "_per_protein.json")
    with open(per_prot_path, "w") as f:
        json.dump(results.get("per_protein_scores", {}), f, indent=2)
    print(f"Per-protein scores saved to {per_prot_path}")


if __name__ == "__main__":
    main()
