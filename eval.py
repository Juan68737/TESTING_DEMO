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
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem, rdMolDescriptors
from rdkit.Chem.QED import qed as rdkit_qed
from tqdm import tqdm

RDLogger.DisableLog("rdApp.*")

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
        f"fpscores.pkl.gz not found. Run: python eval.py --download_fscores\n"
        f"or download from: {FPSCORES_URL}"
    )


def download_fscores(dest: str = ".") -> str:
    out_path = os.path.join(dest, "fpscores.pkl.gz")
    urllib.request.urlretrieve(FPSCORES_URL, out_path)
    return out_path


def _raw_sa_score(mol: Chem.Mol) -> float:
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
    sa = 11.0 - (raw - (-4.0) + 1.0) / (2.5 - (-4.0)) * 9.0
    if sa > 8.0:
        sa = 8.0 + math.log(sa + 1.0 - 9.0)
    return max(1.0, min(10.0, sa))


def compute_sa(mol: Chem.Mol) -> float:
    clean = Chem.MolFromSmiles(Chem.MolToSmiles(mol))
    if clean is None:
        return 0.0
    return round((10.0 - _raw_sa_score(clean)) / 9.0, 4)


def compute_qed(mol: Chem.Mol) -> float:
    return round(rdkit_qed(mol), 4)


def mol_to_pdbqt(mol: Chem.Mol, out_path: str) -> bool:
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
    except Exception:
        return False


def protein_to_pdbqt(pdb_path: str, out_dir: str) -> Optional[str]:
    pdb_stem = Path(pdb_path).stem
    pdbqt_path = os.path.join(out_dir, f"{pdb_stem}.pdbqt")
    if os.path.exists(pdbqt_path):
        return pdbqt_path

    pqr_path = os.path.join(out_dir, f"{pdb_stem}.pqr")

    try:
        subprocess.run(
            ["pdb2pqr30", "--ff=AMBER", "--noopt", pdb_path, pqr_path],
            check=True, capture_output=True,
        )
    except (subprocess.CalledProcessError, FileNotFoundError):
        shutil.copy(pdb_path, pqr_path)

    try:
        subprocess.run(
            ["prepare_receptor4.py", "-r", pqr_path, "-o", pdbqt_path, "-A", "hydrogens"],
            check=True, capture_output=True,
        )
        return pdbqt_path
    except (subprocess.CalledProcessError, FileNotFoundError):
        pass

    try:
        subprocess.run(
            ["obabel", pqr_path, "-O", pdbqt_path, "-xr"],
            check=True, capture_output=True,
        )
        return pdbqt_path
    except (subprocess.CalledProcessError, FileNotFoundError):
        return None


def get_ligand_box(mol: Chem.Mol, size_factor: float = 1.0, buffer: float = 5.0):
    conf = mol.GetConformer()
    pos = conf.GetPositions()
    center = (pos.max(axis=0) + pos.min(axis=0)) / 2.0
    size = (pos.max(axis=0) - pos.min(axis=0)) * size_factor + buffer
    size = np.maximum(size, 22.5)
    return center.tolist(), size.tolist()


def dock_single(
    mol: Chem.Mol,
    protein_pdbqt: str,
    center: List[float],
    box_size: List[float],
    mode: str = "dock",
    exhaustiveness: int = 8,
    tmp_dir: Optional[str] = None,
) -> Optional[float]:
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
        v.compute_vina_maps(center=center, box_size=box_size)

        if mode == "score_only":
            return v.score()[0]
        elif mode == "minimize":
            return v.optimize()[0]
        else:
            v.dock(exhaustiveness=exhaustiveness, n_poses=1)
            return v.energies(n_poses=1)[0][0]
    except Exception:
        return None
    finally:
        if own_tmp:
            shutil.rmtree(tmp_dir, ignore_errors=True)


def load_generated_mols(generated_dir: str) -> Dict[str, List[Chem.Mol]]:
    result: Dict[str, List[Chem.Mol]] = defaultdict(list)
    generated_path = Path(generated_dir)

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
        for sdf_file in sorted(generated_path.glob("*.sdf")):
            stem = sdf_file.stem
            parts = stem.rsplit("_", 1)
            prot_name = parts[0] if len(parts) == 2 and parts[1].isdigit() else stem
            suppl = Chem.SDMolSupplier(str(sdf_file), removeHs=False)
            for mol in suppl:
                if mol is not None:
                    result[prot_name].append(mol)

    return dict(result)


def load_reference_affinities(ref_csv: str) -> Dict[str, float]:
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
    with open(ref_json) as f:
        return {k: float(v) for k, v in json.load(f).items()}


def eval_vina_score(per_protein_scores: Dict[str, List[float]]) -> dict:
    all_scores = [s for scores in per_protein_scores.values() for s in scores if s is not None]
    if not all_scores:
        return {"vina_score_mean": None, "vina_score_median": None, "n_docked": 0}
    return {
        "vina_score_mean": float(np.mean(all_scores)),
        "vina_score_median": float(np.median(all_scores)),
        "n_docked": len(all_scores),
    }


def eval_vina_minimum(per_protein_scores: Dict[str, List[float]]) -> dict:
    mins = []
    for scores in per_protein_scores.values():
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
    pct_list = []
    for prot, scores in per_protein_scores.items():
        if prot not in reference_affinities:
            continue
        ref_aff = reference_affinities[prot]
        valid = [s for s in scores if s is not None]
        if not valid:
            continue
        pct_list.append(100.0 * sum(1 for s in valid if s < ref_aff) / len(valid))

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


def _dock_worker_args(args_tuple):
    mol_sdf_str, protein_pdbqt, center, box_size, mode, exhaustiveness = args_tuple
    mol = Chem.MolFromMolBlock(mol_sdf_str, removeHs=False)
    if mol is None:
        return None
    return dock_single(mol, protein_pdbqt, center, box_size, mode, exhaustiveness)


def run_eval(args) -> dict:
    mols_by_protein = load_generated_mols(args.generated_dir)

    reference_affinities: Dict[str, float] = {}
    if args.reference_csv:
        reference_affinities = load_reference_affinities(args.reference_csv)
    elif args.reference_json:
        reference_affinities = load_reference_affinities_json(args.reference_json)

    try:
        load_fscores()
        skip_sa = False
    except FileNotFoundError:
        skip_sa = True

    qed_all, sa_all = [], []
    for mols in tqdm(mols_by_protein.values(), desc="Chem props"):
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

    chem_metrics = {"n_mols_chem": len(qed_all)}
    if qed_all:
        chem_metrics["qed_mean"] = float(np.mean(qed_all))
        chem_metrics["qed_median"] = float(np.median(qed_all))
    if sa_all:
        chem_metrics["sa_mean"] = float(np.mean(sa_all))
        chem_metrics["sa_median"] = float(np.median(sa_all))

    per_protein_scores: Dict[str, List[Optional[float]]] = defaultdict(list)

    if not args.skip_docking:
        protein_cache_dir = os.path.join(args.output_dir, "protein_pdbqt_cache")
        os.makedirs(protein_cache_dir, exist_ok=True)

        for prot_name in tqdm(sorted(mols_by_protein.keys()), desc="Proteins"):
            mols = mols_by_protein[prot_name]
            if not mols:
                continue

            pdb_path = None
            for ext in [".pdb", "_protein.pdb", "_rec.pdb"]:
                candidate = os.path.join(args.protein_dir, prot_name + ext)
                if os.path.exists(candidate):
                    pdb_path = candidate
                    break
            if pdb_path is None:
                matches = list(Path(args.protein_dir).rglob(f"{prot_name}*.pdb"))
                if matches:
                    pdb_path = str(matches[0])

            if pdb_path is None:
                per_protein_scores[prot_name] = [None] * len(mols)
                continue

            protein_pdbqt = protein_to_pdbqt(pdb_path, protein_cache_dir)
            if protein_pdbqt is None:
                per_protein_scores[prot_name] = [None] * len(mols)
                continue

            ref_mol = next((m for m in mols if m.GetNumConformers() > 0), None)
            if ref_mol is None:
                per_protein_scores[prot_name] = [None] * len(mols)
                continue

            center, box_size = get_ligand_box(ref_mol)
            worker_args = [
                (Chem.MolToMolBlock(mol), protein_pdbqt, center, box_size,
                 args.docking_mode, args.exhaustiveness)
                for mol in mols
            ]

            if args.n_workers > 1:
                with ProcessPoolExecutor(max_workers=args.n_workers) as executor:
                    scores = [f.result() for f in [executor.submit(_dock_worker_args, a) for a in worker_args]]
            else:
                scores = [_dock_worker_args(a) for a in worker_args]

            per_protein_scores[prot_name] = scores

    return {
        **chem_metrics,
        **eval_vina_score(per_protein_scores),
        **eval_vina_minimum(per_protein_scores),
        **eval_high_affinity(per_protein_scores, reference_affinities),
        "per_protein_scores": {k: list(vs) for k, vs in per_protein_scores.items()},
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--generated_dir", type=str)
    parser.add_argument("--protein_dir", type=str, default="./data/crossdocked_v1.1_rmsd1.0")
    parser.add_argument("--reference_csv", type=str, default=None)
    parser.add_argument("--reference_json", type=str, default=None)
    parser.add_argument("--output", type=str, default="./eval_results.json")
    parser.add_argument("--output_dir", type=str, default="./eval_output")
    parser.add_argument("--docking_mode", type=str, default="dock",
                        choices=["dock", "score_only", "minimize"])
    parser.add_argument("--exhaustiveness", type=int, default=8)
    parser.add_argument("--n_workers", type=int, default=4)
    parser.add_argument("--skip_docking", action="store_true")
    parser.add_argument("--fpscores_path", type=str, default=None)
    parser.add_argument("--download_fscores", action="store_true")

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

    save_results = {k: v for k, v in results.items() if k != "per_protein_scores"}
    with open(args.output, "w") as f:
        json.dump(save_results, f, indent=2)

    per_prot_path = args.output.replace(".json", "_per_protein.json")
    with open(per_prot_path, "w") as f:
        json.dump(results.get("per_protein_scores", {}), f, indent=2)


if __name__ == "__main__":
    main()
