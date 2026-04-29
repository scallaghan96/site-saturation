# Site-Saturation Mutagenesis Pipeline

Computational site-saturation mutagenesis for protein–protein interfaces. For each residue position, every amino acid substitution is modelled and ranked by predicted change in interface binding energy (ΔΔG).

## Method

For each mutation at each position:

1. **Mutation stub** — target residue is renamed and its side chain is stripped to backbone atoms only (N, CA, C, O, ±CB)
2. **Heavy-atom completion** — PDBFixer rebuilds the side chain at ideal geometry
3. **Side-chain repacking** — LigandMPNN packer (`protein_mpnn` + `ligandmpnn_sc_v_32_002_16.pt`) repacks **all** side chains in context (`--repack_everything 1`, sequence fixed)
4. **Hydrogen addition** — PDBFixer adds hydrogens at pH 7
5. **Interface scoring** — OpenMM minimises the full complex (AMBER14 + OBC2 implicit solvent, NoCutoff), then evaluates E_complex, E_receptor, E_antibody at the shared minimised coordinates:

   ```
   E_interaction = E_complex − E_receptor − E_antibody
   ΔΔG = E_interaction(mutant) − E_interaction(wildtype)
   ```

The wildtype is run through the same repack → H-add → minimise → score protocol (no mutation) using the same seeds as the mutants. Each seed is matched between WT and mutant when computing ΔΔG, so seed-to-seed packing variation cancels.

**Sign convention:** ΔΔG > 0 = destabilising; ΔΔG < 0 = stabilising.

## GPU parallelisation

GPUs are auto-detected via `nvidia-smi` at startup. When more than one CUDA GPU is found, a `ProcessPoolExecutor` is created with one worker process per GPU. Each worker sets `CUDA_VISIBLE_DEVICES` so both OpenMM and the LigandMPNN subprocess are pinned to the assigned card. The two pipeline phases (WT scoring and mutation scoring) are both distributed across the pool, so with N GPUs the wall-clock time drops roughly N-fold. Falls back to single-process CPU execution when no CUDA devices are present.

## Dependencies

Two conda environments are required:

| Environment | Used for |
|---|---|
| Current Python env (`/opt/conda`) | `run_saturation.py` itself — needs `openmm`, `biopython`, `pdbfixer`, `pandas`, `numpy`, `matplotlib` |
| `ligandmpnn` env (`/opt/conda/envs/ligandmpnn`) | LigandMPNN subprocess — needs `prody`, `torch` |

LigandMPNN and its model weights must be present at `../LigandMPNN/` relative to this directory.

### LigandMPNN patch

`../LigandMPNN/data_utils.py` requires one small patch — the installed prody version lacks `writeMMCIF`, so a fallback is added after the prody imports:

```python
try:
    writeMMCIF
except NameError:
    def writeMMCIF(path, atoms):
        writePDB(path, atoms)
```

This is already applied in the repository.

## Usage

```bash
python run_saturation.py \
    --receptor_chains A \
    --antibody_chains B C \
    [--pdb_dir pdb/] \
    [--residues residue.txt] \
    [--n_iters 3] \
    [--min_steps 500] \
    [--base_seed 42] \
    [--output_dir results/] \
    [--skip_packing]   # use PDBFixer geometry only, no LigandMPNN (for testing)
```

### Input format

**`pdb/`** — directory of input PDB files (already containing hydrogens; prepared with OpenMM)

**`residue.txt`** — comma-separated list of positions to saturate, e.g.:
```
B31, B102, B103, C32
```

### Key parameters

| Parameter | Default | Description |
|---|---|---|
| `--receptor_chains` | `A` | Chain ID(s) on one side of the interface |
| `--antibody_chains` | `B C` | Chain ID(s) on the other side |
| `--n_iters` | `3` | Independent repacking runs per mutation (different random seeds) |
| `--min_steps` | `500` | OpenMM energy minimisation steps per scoring call |
| `--base_seed` | `42` | Iteration *i* uses seed `base_seed + i` for both WT and mutant |

## Output

```
results/
├── all_scores_raw.csv                         # every individual measurement
├── {pdb_stem}/
│   ├── scores_raw.csv                         # per-iteration ΔΔG values
│   ├── scores_summary.csv                     # mean ± std ΔΔG per mutation
│   ├── ddG_heatmap.png                        # visual summary heatmap
│   ├── wildtype/seed_{n}/                     # repacked WT structures
│   └── structures/{position}_{mut}_s{seed}/   # per-mutant intermediates
│       ├── 01_stub.pdb                        # renamed residue, backbone only
│       ├── 02_heavy.pdb                       # PDBFixer-completed heavy atoms
│       └── 04_packed_h.pdb                    # LigandMPNN-repacked + H added (scored)
```

**`scores_summary.csv` columns:**

| Column | Description |
|---|---|
| `position` | Residue position (e.g. `B31`) |
| `wt_aa` | Wildtype amino acid (1-letter) |
| `mut_aa` | Mutant amino acid (1-letter) |
| `ddG_mean` | Mean ΔΔG across seeds (kcal/mol) |
| `ddG_std` | Std of ΔΔG across seeds — lower = more reproducible |
| `n_iters` | Number of seeds that succeeded |
| `wt_e_interaction` | Mean WT interface energy (kcal/mol) |
| `mut_e_interaction_mean` | Mean mutant interface energy (kcal/mol) |

### Interpreting results

- Filter on `ddG_std` as well as `ddG_mean` — a mutation with ΔΔG = −5 ± 4 is less reliable than one with ΔΔG = −3 ± 0.5
- Disulfide-bonded CYS positions are flagged in the log; mutations there may be unreliable
- These are relative scores from a fixed-backbone implicit-solvent model — use as a rank-ordering tool, not absolute ΔΔG predictions

## Resume

If a run is interrupted, simply rerun the same command. Completed mutation/iterations (recorded with `status=ok` in `scores_raw.csv`) are skipped automatically.
