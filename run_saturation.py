#!/usr/bin/env python3
"""
Site-saturation mutagenesis pipeline.

For each position in residue.txt, mutates to all 19 other amino acids,
repacks side chains with LigandMPNN, scores interface energy with
OpenMM AMBER14 + OBC2 implicit solvent, and reports ddG.

Protocol per mutation/iteration:
  1. Strip hydrogens; rename target residue; remove side-chain atoms
  2. Complete heavy-atom geometry with PDBFixer (adds ideal SC at target)
  3. Repack ALL side chains with LigandMPNN (--repack_everything 1, fixed sequence)
  4. Add hydrogens at pH 7 with PDBFixer
  5. Minimize full complex (OpenMM AMBER14 + OBC2, n steps)
  6. Evaluate E_complex, E_receptor, E_antibody at the SAME minimised coords
  7. ddG = (E_int)[mutant,seed] - (E_int)[wildtype,same seed]

Wildtype uses the same repack → H-add → minimize → score protocol so
both legs of every ddG share identical treatment. Seeds are matched
(iteration i uses the same seed for both WT and mutant) to cancel
seed-to-seed packing variation.

Sign convention: ddG > 0 = destabilising; ddG < 0 = stabilising.

GPU parallelisation:
  GPUs are auto-detected via nvidia-smi. One worker process is spawned per
  GPU; each worker sets CUDA_VISIBLE_DEVICES so both OpenMM and the
  LigandMPNN subprocess use the assigned card. Falls back to a single
  CPU worker when no CUDA GPUs are available.

Usage:
    python run_saturation.py \\
        --receptor_chains A \\
        --antibody_chains B C \\
        [--pdb_dir pdb/] \\
        [--residues residue.txt] \\
        [--n_iters 3] \\
        [--min_steps 500] \\
        [--base_seed 42] \\
        [--output_dir results/] \\
        [--skip_packing]    # use PDBFixer ideal geometry only, no LigandMPNN
"""

import argparse
import logging
import multiprocessing as mp
import os
import re
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
from Bio.PDB import PDBIO, PDBParser, Select
from openmm import LangevinMiddleIntegrator, Platform, unit
from openmm.app import ForceField, HBonds, Modeller, NoCutoff, PDBFile, Simulation
from pdbfixer import PDBFixer

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

SCRIPT_DIR = Path(__file__).parent
LIGANDMPNN_RUN = SCRIPT_DIR.parent / "LigandMPNN" / "run.py"

# LigandMPNN requires its own conda env (has prody, torch, etc.)
# Fall back to sys.executable if the env isn't present.
_LMPNN_PYTHON = Path("/opt/conda/envs/ligandmpnn/bin/python")
LIGANDMPNN_PYTHON = str(_LMPNN_PYTHON) if _LMPNN_PYTHON.exists() else sys.executable

AA_3TO1 = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C",
    "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I",
    "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P",
    "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
}
AA_1TO3 = {v: k for k, v in AA_3TO1.items()}
ALL_AA_3 = list(AA_3TO1.keys())

# Biochemically grouped amino acid order for heatmaps
AA_HEATMAP_ORDER = list("GAVLIPFWMSTCYHDENQKR")

BACKBONE_HEAVY = {"N", "CA", "C", "O", "OXT"}

# ---------------------------------------------------------------------------
# OpenMM platform — one instance per worker process
# ---------------------------------------------------------------------------

_PLATFORM: Platform = None


def get_platform() -> Platform:
    global _PLATFORM
    if _PLATFORM is None:
        for name in ("CUDA", "OpenCL", "CPU"):
            try:
                _PLATFORM = Platform.getPlatformByName(name)
                log.info(f"OpenMM platform: {name}")
                break
            except Exception:
                continue
        if _PLATFORM is None:
            raise RuntimeError("No OpenMM platform available")
    return _PLATFORM


# ---------------------------------------------------------------------------
# GPU detection and parallel worker infrastructure
# ---------------------------------------------------------------------------

# Set by _worker_init in each subprocess; used in log messages.
_WORKER_GPU: int = 0


def detect_gpus() -> int:
    """Return the number of CUDA GPUs reported by nvidia-smi (0 if unavailable)."""
    try:
        r = subprocess.run(
            ["nvidia-smi", "--query-gpu=index", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=10,
        )
        if r.returncode == 0:
            return len([l for l in r.stdout.strip().splitlines() if l.strip()])
    except Exception:
        pass
    return 0


def _worker_init(gpu_queue) -> None:
    """Called once per worker process. Pops a GPU index from the queue and
    sets CUDA_VISIBLE_DEVICES so all CUDA operations in this process (OpenMM
    and the LigandMPNN subprocess) use only that card."""
    global _WORKER_GPU, _PLATFORM
    _WORKER_GPU = gpu_queue.get()
    os.environ["CUDA_VISIBLE_DEVICES"] = str(_WORKER_GPU)
    _PLATFORM = None  # ensure fresh initialisation in this process


# ---------------------------------------------------------------------------
# Input helpers
# ---------------------------------------------------------------------------

def parse_residue_file(path: Path):
    """Parse 'B31, B102, C32' → list of (chain_id, res_num, icode) tuples."""
    residues = []
    for token in re.split(r"[\s,]+", Path(path).read_text().strip()):
        token = token.strip()
        if not token:
            continue
        m = re.match(r"^([A-Za-z])(\d+)([A-Za-z]?)$", token)
        if not m:
            log.warning(f"Skipping unrecognised residue token '{token}'")
            continue
        residues.append((m.group(1).upper(), int(m.group(2)), m.group(3).upper()))
    return residues


def get_wt_aa(pdb_path: Path, chain_id: str, res_num: int, icode: str = "") -> str:
    """Return 3-letter amino acid code for chain_id:res_num."""
    parser = PDBParser(QUIET=True)
    s = parser.get_structure("s", str(pdb_path))
    for model in s:
        for chain in model:
            if chain.get_id() != chain_id:
                continue
            for residue in chain:
                _, rn, ic = residue.get_id()
                if rn == res_num and ic.strip() == icode.strip():
                    return residue.resname.strip()
    raise ValueError(f"Residue {chain_id}{res_num}{icode} not found in {pdb_path}")


def get_all_residue_keys(pdb_path: Path) -> list:
    """Return 'ChainResnum[icode]' strings for all standard protein residues."""
    parser = PDBParser(QUIET=True)
    s = parser.get_structure("s", str(pdb_path))
    keys = []
    for model in s:
        for chain in model:
            for residue in chain:
                het, rn, ic = residue.get_id()
                if het.strip() or residue.resname.strip() not in AA_3TO1:
                    continue
                keys.append(f"{chain.get_id()}{rn}{ic.strip()}")
    return keys


def find_disulfide_positions(pdb_path: Path) -> set:
    """Return set of (chain_id, res_num) for CYS residues in disulfide bonds (SG–SG < 2.5 Å)."""
    parser = PDBParser(QUIET=True)
    s = parser.get_structure("s", str(pdb_path))
    sg_atoms = []
    for model in s:
        for chain in model:
            for res in chain:
                if res.resname.strip() == "CYS" and "SG" in res:
                    sg_atoms.append((chain.get_id(), res.get_id()[1], res["SG"]))
    disulfides = set()
    for i, (c1, r1, sg1) in enumerate(sg_atoms):
        for c2, r2, sg2 in sg_atoms[i + 1:]:
            if (sg1.get_vector() - sg2.get_vector()).norm() < 2.5:
                disulfides.add((c1, r1))
                disulfides.add((c2, r2))
    return disulfides


def load_completed(csv_path: Path) -> set:
    """Return set of (position, mut_aa, iteration) already completed with status 'ok'."""
    if not csv_path.exists():
        return set()
    try:
        df = pd.read_csv(csv_path)
        ok = df[df["status"] == "ok"]
        return set(zip(ok["position"], ok["mut_aa"], ok["iteration"].astype(int)))
    except Exception:
        return set()


# ---------------------------------------------------------------------------
# Structure manipulation
# ---------------------------------------------------------------------------

class _StripH(Select):
    def accept_atom(self, atom):
        name = atom.get_name().strip()
        elem = (atom.element or "").strip().upper()
        return not (elem == "H" or (not elem and name.startswith("H")))


class _MutationStubSelect(Select):
    """
    For the target residue: keep backbone heavy atoms only
    (+ CB when the target AA is not GLY).
    For all other residues: keep all heavy atoms, strip H.
    """

    def __init__(self, target_chain, target_resnum, target_icode, target_aa3):
        self.tc = target_chain
        self.tr = target_resnum
        self.ti = target_icode.strip()
        self.keep_cb = target_aa3 != "GLY"

    def accept_atom(self, atom):
        name = atom.get_name().strip()
        elem = (atom.element or "").strip().upper()
        if elem == "H" or (not elem and name.startswith("H")):
            return False
        residue = atom.get_parent()
        chain = residue.get_parent()
        _, rn, ic = residue.get_id()
        if chain.get_id() == self.tc and rn == self.tr and ic.strip() == self.ti:
            keep = set(BACKBONE_HEAVY)
            if self.keep_cb:
                keep.add("CB")
            return name in keep
        return True


def strip_hydrogens(pdb_path: Path, out_path: Path) -> None:
    parser = PDBParser(QUIET=True)
    s = parser.get_structure("s", str(pdb_path))
    io = PDBIO()
    io.set_structure(s)
    io.save(str(out_path), _StripH())


def create_mutation_stub(
    pdb_path: Path, chain_id: str, res_num: int, icode: str, target_aa3: str, out_path: Path
) -> None:
    """
    Write a hydrogen-stripped PDB where the target residue is renamed to
    target_aa3 with its side chain stripped. Other residues keep heavy atoms.
    """
    parser = PDBParser(QUIET=True)
    structure = parser.get_structure("s", str(pdb_path))
    for model in structure:
        for chain in model:
            if chain.get_id() != chain_id:
                continue
            for residue in chain:
                _, rn, ic = residue.get_id()
                if rn == res_num and ic.strip() == icode.strip():
                    residue.resname = target_aa3
    io = PDBIO()
    io.set_structure(structure)
    io.save(str(out_path), _MutationStubSelect(chain_id, res_num, icode, target_aa3))


# ---------------------------------------------------------------------------
# PDBFixer helpers
# ---------------------------------------------------------------------------

def _pdbfixer_load(pdb_path: Path) -> "PDBFixer":
    """Load a structure into PDBFixer.

    PDBFixer._guessFileFormat checks for '.cif' *anywhere* in the filename
    string, not just as the extension. LigandMPNN's writeMMCIF fallback
    writes PDB-format data to a path containing '.cif' in the stem, which
    confuses PDBFixer into treating it as mmCIF. We detect that case by
    peeking at the file content and, when it is PDB format, pass the open
    file object directly (bypassing the filename-based format detection).
    """
    path_str = str(pdb_path)
    if ".cif" in path_str.lower():
        first = pdb_path.read_text(errors="ignore")[:80]
        pdb_starts = ("ATOM", "HETATM", "MODEL", "REMARK", "CRYST", "TER", "END")
        if any(first.startswith(tok) for tok in pdb_starts):
            with open(path_str) as fh:
                return PDBFixer(pdbfile=fh)
    return PDBFixer(filename=path_str)


def complete_heavy_atoms(pdb_path: Path, out_path: Path) -> None:
    """Add missing heavy atoms (fills in SC at mutation site with ideal geometry)."""
    fixer = _pdbfixer_load(pdb_path)
    fixer.findMissingResidues()
    fixer.findMissingAtoms()
    fixer.addMissingAtoms()
    with open(str(out_path), "w") as f:
        PDBFile.writeFile(fixer.topology, fixer.positions, f)


def add_hydrogens(pdb_path: Path, out_path: Path, ph: float = 7.0) -> None:
    """Add hydrogens at pH using PDBFixer."""
    fixer = _pdbfixer_load(pdb_path)
    fixer.findMissingResidues()
    fixer.findMissingAtoms()
    fixer.addMissingAtoms()
    fixer.addMissingHydrogens(ph)
    with open(str(out_path), "w") as f:
        PDBFile.writeFile(fixer.topology, fixer.positions, f)


# ---------------------------------------------------------------------------
# LigandMPNN side-chain packing
# ---------------------------------------------------------------------------

def pack_with_ligandmpnn(
    input_pdb: Path,
    out_dir: Path,
    fixed_residues_str: str,
    seed: int = 42,
    skip: bool = False,
) -> Path | None:
    """
    Repack all side chains with LigandMPNN packer, sequence fully fixed.

    Key flags:
      --fixed_residues  : fixes the sequence at every position (no redesign)
      --repack_everything 1 : tells the packer to repack ALL residues even
                              fixed ones (without this, chain_mask=0 means
                              the packer copies input torsions instead of
                              predicting new ones — a silent no-op)

    CUDA_VISIBLE_DEVICES is inherited from the calling process, routing the
    subprocess to the worker's assigned GPU.

    Returns path to packed PDB or None on failure.
    """
    if skip:
        return input_pdb

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    cmd = [
        LIGANDMPNN_PYTHON, str(LIGANDMPNN_RUN),
        "--model_type", "protein_mpnn",
        "--pack_side_chains", "1",
        "--repack_everything", "1",        # critical: forces packer to predict SC
        "--number_of_packs_per_design", "1",
        "--batch_size", "1",
        "--structure_path", str(input_pdb.resolve()),
        "--out_folder", str(out_dir.resolve()),
        "--fixed_residues", fixed_residues_str,
        "--seed", str(seed),
    ]

    result = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        cwd=str(LIGANDMPNN_RUN.parent),
    )
    if result.returncode != 0:
        log.error(f"LigandMPNN failed (seed={seed}):\n{result.stderr[-600:]}")
        return None

    packed_dir = out_dir / "packed"
    # run.py writes packed structures as .cif (even when input is PDB); the
    # writeMMCIF fallback in data_utils.py writes PDB-format content to a
    # .cif path, so accept both extensions.
    packed = sorted(packed_dir.glob("*.pdb")) + sorted(packed_dir.glob("*.cif")) if packed_dir.exists() else []
    if not packed:
        log.error(f"No packed file found in {packed_dir}")
        return None
    return packed[0]


# ---------------------------------------------------------------------------
# OpenMM interface energy scoring
# ---------------------------------------------------------------------------

def _energy_at_positions(topology, positions, chain_ids: set) -> float:
    """
    Evaluate AMBER14 + OBC2 energy for a chain subset at given (pre-minimised)
    positions — no further minimisation. Returns kcal/mol.
    A fresh ForceField is created each call to avoid OpenMM template-cache
    conflicts when the same FF object creates systems from different topologies.
    """
    mod = Modeller(topology, positions)
    to_delete = [c for c in mod.topology.chains() if c.id not in chain_ids]
    if to_delete:
        mod.delete(to_delete)
    if mod.topology.getNumAtoms() == 0:
        raise ValueError(f"No atoms after selecting chains {chain_ids}")

    ff = ForceField("amber14-all.xml", "implicit/obc2.xml")
    system = ff.createSystem(
        mod.topology,
        nonbondedMethod=NoCutoff,
        constraints=HBonds,
        soluteDielectric=1.0,
        solventDielectric=78.5,
    )
    integrator = LangevinMiddleIntegrator(
        300 * unit.kelvin, 1.0 / unit.picosecond, 0.002 * unit.picoseconds
    )
    sim = Simulation(mod.topology, system, integrator, get_platform())
    sim.context.setPositions(mod.positions)
    e = sim.context.getState(getEnergy=True).getPotentialEnergy()
    return e.value_in_unit(unit.kilocalorie_per_mole)


def score_interface(
    pdb_path: Path,
    receptor_chains: list,
    antibody_chains: list,
    min_steps: int = 500,
) -> dict:
    """
    Single-trajectory interface energy decomposition.

    1. Minimise full complex (AMBER14 + OBC2 implicit, NoCutoff).
    2. Evaluate E_complex, E_receptor, E_antibody at the SAME minimised coords.
    3. E_interaction = E_complex - E_receptor - E_antibody  (kcal/mol).

    Using shared coordinates prevents the interface divergence artefact that
    occurs when sub-units are minimised independently.
    """
    pdb = PDBFile(str(pdb_path))

    ff = ForceField("amber14-all.xml", "implicit/obc2.xml")
    system = ff.createSystem(
        pdb.topology,
        nonbondedMethod=NoCutoff,
        constraints=HBonds,
        soluteDielectric=1.0,
        solventDielectric=78.5,
    )
    integrator = LangevinMiddleIntegrator(
        300 * unit.kelvin, 1.0 / unit.picosecond, 0.002 * unit.picoseconds
    )
    sim = Simulation(pdb.topology, system, integrator, get_platform())
    sim.context.setPositions(pdb.positions)

    e_pre = (
        sim.context.getState(getEnergy=True)
        .getPotentialEnergy()
        .value_in_unit(unit.kilocalorie_per_mole)
    )
    if not np.isfinite(e_pre) or abs(e_pre) > 5e6:
        raise ValueError(f"Pre-minimisation energy {e_pre:.0f} kcal/mol — structure likely broken")

    sim.minimizeEnergy(maxIterations=min_steps)
    state = sim.context.getState(getPositions=True, getEnergy=True)
    min_pos = state.getPositions()
    e_complex = state.getPotentialEnergy().value_in_unit(unit.kilocalorie_per_mole)

    e_rec = _energy_at_positions(pdb.topology, min_pos, set(receptor_chains))
    e_ab = _energy_at_positions(pdb.topology, min_pos, set(antibody_chains))
    e_int = e_complex - e_rec - e_ab

    return {
        "e_interaction": round(e_int, 4),
        "e_complex": round(e_complex, 4),
        "e_receptor": round(e_rec, 4),
        "e_antibody": round(e_ab, 4),
    }


# ---------------------------------------------------------------------------
# Wildtype repacking + scoring
# ---------------------------------------------------------------------------

def score_wt_for_seed(
    pdb_path: Path,
    seed: int,
    fixed_residues_str: str,
    receptor_chains: list,
    antibody_chains: list,
    min_steps: int,
    out_dir: Path,
    skip_packing: bool = False,
) -> float:
    """
    Repack WT side chains with LigandMPNN (same protocol as mutants, same seed),
    add H, minimise, decompose interface energy.
    Returns E_interaction in kcal/mol.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    heavy = out_dir / "wt_heavy.pdb"
    complete = out_dir / "wt_complete.pdb"
    h_pdb = out_dir / "wt_h.pdb"

    strip_hydrogens(pdb_path, heavy)
    complete_heavy_atoms(heavy, complete)

    packed = pack_with_ligandmpnn(
        complete, out_dir / "lmpnn", fixed_residues_str, seed=seed, skip=skip_packing
    )
    if packed is None:
        raise RuntimeError(f"WT LigandMPNN packing failed (seed={seed})")

    add_hydrogens(packed, h_pdb)
    scores = score_interface(h_pdb, receptor_chains, antibody_chains, min_steps)
    return scores["e_interaction"]


# ---------------------------------------------------------------------------
# Worker functions (top-level so they are picklable across processes)
# ---------------------------------------------------------------------------

def _wt_worker(args: dict) -> tuple:
    """Score WT for one seed. Returns (seed, e_interaction)."""
    seed = args["seed"]
    stem = args["stem"]
    out_dir = Path(args["out_dir"])
    wt_score_file = out_dir / "e_interaction.txt"

    if wt_score_file.exists():
        e = float(wt_score_file.read_text().strip())
        log.info(f"[{stem}] WT seed={seed} (cached): {e:.2f} kcal/mol")
        return (seed, e)

    gpu_tag = f"GPU{_WORKER_GPU}" if "CUDA_VISIBLE_DEVICES" in os.environ else "CPU"
    log.info(f"[{stem}] Scoring WT (seed={seed}, {gpu_tag}) ...")
    e = score_wt_for_seed(
        Path(args["pdb_path"]),
        seed,
        args["fixed_residues_str"],
        args["receptor_chains"],
        args["antibody_chains"],
        args["min_steps"],
        out_dir,
        args["skip_packing"],
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    wt_score_file.write_text(str(e))
    log.info(f"[{stem}] WT seed={seed}: {e:.2f} kcal/mol")
    return (seed, e)


def _mutation_worker(args: dict) -> dict:
    """Full pipeline for one (position, mutation, seed). Returns a row dict."""
    pos_label = args["pos_label"]
    mut_aa3 = args["mut_aa3"]
    mut_aa1 = args["mut_aa1"]
    wt_aa1 = args["wt_aa1"]
    seed = args["seed"]
    iteration = args["iteration"]
    wt_e = args["wt_e"]
    stem = args["stem"]

    label = f"{pos_label}_{wt_aa1}{mut_aa1}_s{seed}"
    iter_dir = Path(args["iter_dir"])
    iter_dir.mkdir(parents=True, exist_ok=True)

    row = dict(
        pdb=stem,
        chain=args["chain_id"],
        resnum=args["res_num"],
        icode=args["icode"],
        position=pos_label,
        wt_aa=wt_aa1,
        mut_aa=mut_aa1,
        iteration=iteration,
        seed=seed,
        wt_e_interaction=wt_e,
        mut_e_interaction=np.nan,
        ddG=np.nan,
        status="pending",
    )

    try:
        pdb_path = Path(args["pdb_path"])

        # 1. Mutation stub (backbone only at target, no H)
        stub = iter_dir / "01_stub.pdb"
        create_mutation_stub(pdb_path, args["chain_id"], args["res_num"], args["icode"], mut_aa3, stub)

        # 2. Complete heavy atoms (ideal SC geometry at mutation site)
        heavy = iter_dir / "02_heavy.pdb"
        complete_heavy_atoms(stub, heavy)

        # 3. Repack with LigandMPNN (--repack_everything 1 ensures the packer
        #    actually predicts new SC angles rather than copying input torsions)
        packed = pack_with_ligandmpnn(
            heavy, iter_dir / "03_lmpnn", args["fixed_residues_str"],
            seed=seed, skip=args["skip_packing"],
        )
        if packed is None:
            raise RuntimeError("LigandMPNN returned no output")

        # 4. Add hydrogens
        h_pdb = iter_dir / "04_packed_h.pdb"
        add_hydrogens(packed, h_pdb)

        # 5. Score interface energy
        scores = score_interface(h_pdb, args["receptor_chains"], args["antibody_chains"], args["min_steps"])
        ddG = scores["e_interaction"] - wt_e

        row.update(
            mut_e_interaction=scores["e_interaction"],
            ddG=round(ddG, 4),
            status="ok",
        )

        gpu_tag = f"GPU{_WORKER_GPU}" if "CUDA_VISIBLE_DEVICES" in os.environ else "CPU"
        log.info(f"  [{stem}] {label}: ddG={ddG:+.2f} kcal/mol ({gpu_tag})")

    except Exception as exc:
        row["status"] = f"error: {exc}"
        log.warning(f"  [{stem}] {label} FAILED: {exc}")

    return row


# ---------------------------------------------------------------------------
# Heatmap
# ---------------------------------------------------------------------------

def plot_heatmap(summary_df: pd.DataFrame, out_path: Path, title: str = "") -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import matplotlib.colors as mcolors
    except ImportError:
        log.warning("matplotlib not available — skipping heatmap")
        return

    positions = sorted(summary_df["position"].unique())
    n_pos = len(positions)
    fig, axes = plt.subplots(n_pos, 1, figsize=(14, 2.5 * n_pos + 1), squeeze=False)

    for ax, pos in zip(axes[:, 0], positions):
        sub = summary_df[summary_df["position"] == pos]
        wt_aa = sub["wt_aa"].iloc[0]

        data = np.full(len(AA_HEATMAP_ORDER), np.nan)
        for _, row in sub.iterrows():
            if row["mut_aa"] in AA_HEATMAP_ORDER:
                data[AA_HEATMAP_ORDER.index(row["mut_aa"])] = row["ddG_mean"]

        finite = data[np.isfinite(data)]
        vmax = float(np.percentile(np.abs(finite), 95)) if len(finite) else 5.0
        vmax = max(vmax, 0.5)

        im = ax.imshow(
            [data], aspect="auto",
            cmap="RdBu_r", vmin=-vmax, vmax=vmax,
        )
        ax.set_xticks(range(len(AA_HEATMAP_ORDER)))
        ax.set_xticklabels(AA_HEATMAP_ORDER, fontsize=9)
        ax.set_yticks([0])
        ax.set_yticklabels([pos], fontsize=10)
        ax.tick_params(axis="x", which="both", length=0)

        for j, val in enumerate(data):
            if np.isfinite(val):
                ax.text(j, 0, f"{val:+.1f}", ha="center", va="center",
                        fontsize=6, color="black")

        if wt_aa in AA_HEATMAP_ORDER:
            wt_j = AA_HEATMAP_ORDER.index(wt_aa)
            ax.add_patch(plt.Rectangle(
                (wt_j - 0.5, -0.5), 1, 1,
                fill=False, edgecolor="black", lw=2.5, zorder=5,
            ))

        plt.colorbar(im, ax=ax, label="ddG (kcal/mol)", fraction=0.02, pad=0.01)

    fig.suptitle(
        f"{title}\nSite-saturation ddG  |  blue = stabilising, red = destabilising\n"
        f"(WT position outlined in black)",
        fontsize=11,
    )
    plt.tight_layout()
    plt.savefig(str(out_path), dpi=150, bbox_inches="tight")
    plt.close()
    log.info(f"Heatmap saved → {out_path}")


# ---------------------------------------------------------------------------
# Main per-PDB saturation
# ---------------------------------------------------------------------------

def run_saturation_for_pdb(
    pdb_path: Path,
    residues: list,
    receptor_chains: list,
    antibody_chains: list,
    n_iters: int = 3,
    min_steps: int = 500,
    base_seed: int = 42,
    out_root: Path = None,
    skip_packing: bool = False,
    executor: ProcessPoolExecutor = None,
) -> pd.DataFrame | None:
    pdb_path = Path(pdb_path)
    stem = pdb_path.stem
    out_root = Path(out_root) / stem if out_root else SCRIPT_DIR / "results" / stem
    out_root.mkdir(parents=True, exist_ok=True)

    if set(receptor_chains) & set(antibody_chains):
        log.error(f"Receptor and antibody chains overlap: {set(receptor_chains) & set(antibody_chains)}")
        return None

    disulfides = find_disulfide_positions(pdb_path)
    if disulfides:
        log.info(f"Disulfide-bonded CYS detected: {disulfides} — mutations at these positions may be unreliable")

    # Fixed-residue string (same for WT and all mutants; sequence identity at
    # the mutation site is enforced by renaming the residue in the stub PDB)
    fixed_residues_str = " ".join(get_all_residue_keys(pdb_path))

    raw_csv = out_root / "scores_raw.csv"
    completed = load_completed(raw_csv)
    existing_rows = []
    if completed:
        log.info(f"Resuming: {len(completed)} mutation/iterations already done")
        existing_rows = pd.read_csv(raw_csv).to_dict("records")

    seeds = [base_seed + i for i in range(n_iters)]

    # ------------------------------------------------------------------
    # Phase 1: WT scoring — one task per seed (parallel when pool available)
    # ------------------------------------------------------------------
    wt_base_args = dict(
        pdb_path=str(pdb_path),
        stem=stem,
        fixed_residues_str=fixed_residues_str,
        receptor_chains=receptor_chains,
        antibody_chains=antibody_chains,
        min_steps=min_steps,
        skip_packing=skip_packing,
    )
    wt_args = [
        {**wt_base_args, "seed": seed, "out_dir": str(out_root / "wildtype" / f"seed_{seed}")}
        for seed in seeds
    ]

    wt_e_by_seed: dict[int, float] = {}

    if executor is not None:
        wt_futures = {executor.submit(_wt_worker, a): a["seed"] for a in wt_args}
        for future in as_completed(wt_futures):
            try:
                seed, e = future.result()
                wt_e_by_seed[seed] = e
            except Exception as exc:
                log.error(f"[{stem}] WT scoring failed: {exc}")
                return None
    else:
        for a in wt_args:
            try:
                seed, e = _wt_worker(a)
                wt_e_by_seed[seed] = e
            except Exception as exc:
                log.error(f"[{stem}] WT scoring failed: {exc}")
                return None

    wt_e_mean = float(np.mean(list(wt_e_by_seed.values())))
    log.info(f"[{stem}] WT mean interface energy: {wt_e_mean:.2f} kcal/mol  (n={n_iters})")

    # ------------------------------------------------------------------
    # Phase 2: Build mutation work list (skipping completed)
    # ------------------------------------------------------------------
    mut_args = []
    for chain_id, res_num, icode in residues:
        pos_label = f"{chain_id}{res_num}{icode}"
        try:
            wt_aa3 = get_wt_aa(pdb_path, chain_id, res_num, icode)
        except ValueError as exc:
            log.warning(str(exc))
            continue
        wt_aa1 = AA_3TO1.get(wt_aa3, "?")

        if (chain_id, res_num) in disulfides:
            log.warning(f"  {pos_label}: CYS in disulfide bond — results may be unreliable")

        log.info(f"[{stem}] Queuing {pos_label} (WT={wt_aa1})")
        mutations = [aa for aa in ALL_AA_3 if aa != wt_aa3]

        for mut_aa3 in mutations:
            mut_aa1 = AA_3TO1[mut_aa3]
            for i in range(n_iters):
                seed = base_seed + i
                if (pos_label, mut_aa1, i + 1) in completed:
                    log.debug(f"  Skipping {pos_label} {wt_aa1}→{mut_aa1} iter {i+1} (done)")
                    continue
                label = f"{pos_label}_{wt_aa1}{mut_aa1}_s{seed}"
                mut_args.append(dict(
                    pdb_path=str(pdb_path),
                    stem=stem,
                    chain_id=chain_id,
                    res_num=res_num,
                    icode=icode,
                    pos_label=pos_label,
                    mut_aa3=mut_aa3,
                    mut_aa1=mut_aa1,
                    wt_aa1=wt_aa1,
                    seed=seed,
                    iteration=i + 1,
                    wt_e=wt_e_by_seed.get(seed, wt_e_mean),
                    fixed_residues_str=fixed_residues_str,
                    receptor_chains=receptor_chains,
                    antibody_chains=antibody_chains,
                    min_steps=min_steps,
                    iter_dir=str(out_root / "structures" / label),
                    skip_packing=skip_packing,
                ))

    # ------------------------------------------------------------------
    # Phase 3: Run mutations (parallel when pool available)
    # ------------------------------------------------------------------
    new_rows = []
    total = len(mut_args)
    done = 0
    t0 = time.time()

    if executor is not None:
        futures = {executor.submit(_mutation_worker, a): a for a in mut_args}
        for future in as_completed(futures):
            done += 1
            row = future.result()
            new_rows.append(row)
            elapsed = time.time() - t0
            rate = elapsed / done
            remaining = rate * (total - done)
            log.info(f"  [{stem}] Progress: {done}/{total}, ETA {remaining/60:.0f} min")
    else:
        for a in mut_args:
            done += 1
            row = _mutation_worker(a)
            new_rows.append(row)
            elapsed = time.time() - t0
            rate = elapsed / done if done else 0
            remaining = rate * (total - done)
            log.info(f"  [{stem}] Progress: {done}/{total}, ETA {remaining/60:.0f} min")

    # ------------------------------------------------------------------
    # Save results
    # ------------------------------------------------------------------
    all_rows = existing_rows + new_rows
    raw_df = pd.DataFrame(all_rows)
    raw_df.to_csv(raw_csv, index=False)
    log.info(f"[{stem}] Raw scores → {raw_csv}")

    ok_df = raw_df[raw_df["status"] == "ok"].copy()
    if not ok_df.empty:
        summary = (
            ok_df.groupby(["pdb", "position", "wt_aa", "mut_aa"])
            .agg(
                ddG_mean=("ddG", "mean"),
                ddG_std=("ddG", "std"),
                n_iters=("ddG", "count"),
                wt_e_interaction=("wt_e_interaction", "mean"),
                mut_e_interaction_mean=("mut_e_interaction", "mean"),
            )
            .reset_index()
            .sort_values(["position", "ddG_mean"])
        )
        summary_csv = out_root / "scores_summary.csv"
        summary.to_csv(summary_csv, index=False)
        log.info(f"[{stem}] Summary → {summary_csv}")

        plot_heatmap(summary, out_root / "ddG_heatmap.png", title=stem)

    return raw_df


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(
        description="Site-saturation mutagenesis: LigandMPNN repacking + OpenMM interface scoring",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    ap.add_argument("--pdb_dir", default="pdb")
    ap.add_argument("--residues", default="residue.txt")
    ap.add_argument("--receptor_chains", nargs="+", default=["A"],
                    help="Chain ID(s) on one side of the interface")
    ap.add_argument("--antibody_chains", nargs="+", default=["B", "C"],
                    help="Chain ID(s) on the other side of the interface")
    ap.add_argument("--n_iters", type=int, default=3,
                    help="Repacking iterations per mutation (each uses a different seed)")
    ap.add_argument("--min_steps", type=int, default=500,
                    help="OpenMM minimisation steps per scoring call")
    ap.add_argument("--base_seed", type=int, default=42,
                    help="Iteration i uses seed base_seed+i for both WT and mutant repacking")
    ap.add_argument("--output_dir", default="results")
    ap.add_argument("--skip_packing", action="store_true",
                    help="Skip LigandMPNN; use PDBFixer ideal geometry only (for quick testing)")
    args = ap.parse_args()

    pdb_dir = SCRIPT_DIR / args.pdb_dir
    residue_file = SCRIPT_DIR / args.residues
    out_dir = SCRIPT_DIR / args.output_dir

    residues = parse_residue_file(residue_file)
    log.info(f"Positions: {[c+str(r)+ic for c,r,ic in residues]}")
    log.info(f"Receptor: {args.receptor_chains}   Antibody: {args.antibody_chains}")
    log.info(f"Iterations: {args.n_iters}   min_steps: {args.min_steps}   skip_packing: {args.skip_packing}")

    pdb_files = sorted(pdb_dir.glob("*.pdb"))
    if not pdb_files:
        log.error(f"No PDB files in {pdb_dir}")
        sys.exit(1)

    # GPU detection
    n_gpus = detect_gpus()
    if n_gpus > 1:
        log.info(f"Detected {n_gpus} GPUs — spawning {n_gpus} parallel workers")
    elif n_gpus == 1:
        log.info("Detected 1 GPU — running sequentially")
    else:
        log.info("No CUDA GPUs detected — running on CPU")

    all_dfs = []

    if n_gpus > 1:
        with mp.Manager() as manager:
            gpu_queue = manager.Queue()
            for i in range(n_gpus):
                gpu_queue.put(i)
            with ProcessPoolExecutor(
                max_workers=n_gpus,
                initializer=_worker_init,
                initargs=(gpu_queue,),
            ) as executor:
                for pdb_path in pdb_files:
                    log.info(f"\n{'='*70}\n  {pdb_path.name}\n{'='*70}")
                    df = run_saturation_for_pdb(
                        pdb_path, residues,
                        receptor_chains=args.receptor_chains,
                        antibody_chains=args.antibody_chains,
                        n_iters=args.n_iters,
                        min_steps=args.min_steps,
                        base_seed=args.base_seed,
                        out_root=out_dir,
                        skip_packing=args.skip_packing,
                        executor=executor,
                    )
                    if df is not None:
                        all_dfs.append(df)
    else:
        for pdb_path in pdb_files:
            log.info(f"\n{'='*70}\n  {pdb_path.name}\n{'='*70}")
            df = run_saturation_for_pdb(
                pdb_path, residues,
                receptor_chains=args.receptor_chains,
                antibody_chains=args.antibody_chains,
                n_iters=args.n_iters,
                min_steps=args.min_steps,
                base_seed=args.base_seed,
                out_root=out_dir,
                skip_packing=args.skip_packing,
                executor=None,
            )
            if df is not None:
                all_dfs.append(df)

    if all_dfs:
        combined = pd.concat(all_dfs, ignore_index=True)
        out_dir.mkdir(parents=True, exist_ok=True)
        combined.to_csv(out_dir / "all_scores_raw.csv", index=False)
        log.info(f"\nCombined → {out_dir / 'all_scores_raw.csv'}")


if __name__ == "__main__":
    main()
