# SIBFlow: Differentiable Crystallographic Guidance for Label-Free Generative Design of Sodium-Ion Layered Oxide Cathodes

SIBFlow is a physics-guided Riemannian flow-matching framework for label-free generative design of O3-type layered oxide sodium-ion cathodes. A crystal is represented on the product of the atom-type simplex, the torus of fractional coordinates, and the lattice, and the vector field is learned by Riemannian flow matching with a CSPNet backbone. Differentiable crystallographic proxies of the interlayer spacing ratio <i>R</i> and the Baur octahedral distortion index <i>D</i> are evaluated on the one-step predicted flow endpoint and added to the training objective with fixed design targets <i>R</i><sup>*</sup> = 1.62 and <i>D</i><sup>*</sup> = 0.008, after a delayed guidance schedule, so the generative trajectory is steered without any electrochemical label. Reported structural <i>R</i> and <i>D</i> on relaxed or experimental cells use the conventional hard definitions. Sampling decodes a fixed Na<sub>12</sub>TM<sub>12</sub>O<sub>24</sub> stoichiometry under an adaptive TM-species cap, applies geometric filters, pre-relaxes with the NequIP-OAM-XL universal potential, and ranks candidates by corrected <i>E</i><sub>hull</sub> and a synthesis-priority score.

Weights and data are not included in this repository; see [Models and data](#models-and-data) for access instructions.

### Code and data availability

- **Code**: Publicly available at [github.com/zhouzhq2021/SIBFlow-public](https://github.com/zhouzhq2021/SIBFlow-public).
- **Data and checkpoints (Figshare)**: Deposited on Figshare; available to peer reviewers via the private review link provided with the manuscript and will be made public upon publication.
- **Data and checkpoints (Hugging Face)**: Also hosted on Hugging Face (`zhouzhongquan/SIBFlow` and `zhouzhongquan/SIBFlow-data`), where access can be requested on demand prior to publication.

---

## Table of Contents

1. [Installation](#installation)
2. [Models and data](#models-and-data)
3. [Training](#training)
4. [Generation & Screening](#generation--screening)
5. [Training on Your Own Dataset](#training-on-your-own-dataset)
6. [License](#license)
7. [Acknowledgments](#acknowledgments)

---

## Installation

```bash
conda env create -f environment.yml
conda activate SIBFlow
```

`environment.yml` installs this package together with three helper packages from GitHub: `diffcsp`, `manifm`, and `cdvae`.

Structure relaxation requires a separate environment (torch 2.9.1, NequIP 0.16.2):

```bash
conda create -n SIBFlow-nequip python=3.10
conda activate SIBFlow-nequip
pip install -r requirements4relax.txt
```

---

## Models and data

Weights and data are deposited on Figshare (accessible to peer reviewers via the private review link provided with the manuscript, and public upon publication) and are also hosted in two Hugging Face repositories (access available upon request prior to publication):

| Repository | Contents |
|---|---|
| [zhouzhongquan/SIBFlow](https://huggingface.co/zhouzhongquan/SIBFlow) | SIBFlow checkpoints and the NequIP potential |
| [zhouzhongquan/SIBFlow-data](https://huggingface.co/datasets/zhouzhongquan/SIBFlow-data) | Training and screening data |

Each repository root contains a `SHA256SUMS` file; verify the download with `sha256sum -c SHA256SUMS`. On mainland China, prefix the commands below with `HF_ENDPOINT=https://hf-mirror.com` to use the mirror.

When downloading from Hugging Face while access is on request, authenticate first (`huggingface-cli login` or set `HF_TOKEN`) after your access request is approved.

```bash
huggingface-cli download zhouzhongquan/SIBFlow --local-dir /path/to/SIBFlow-weights
huggingface-cli download zhouzhongquan/SIBFlow-data --repo-type dataset --local-dir /path/to/SIBFlow-data
```

Copy the downloaded files into this clone (these paths are git-ignored). Set `PROJECT_ROOT` to this repository before training or sampling:

```bash
cp -a /path/to/SIBFlow-data/dataset/sib dataset/
cp -a /path/to/SIBFlow-data/dataset/mp_20 dataset/
mkdir -p phase_diagram
cp -a /path/to/SIBFlow-data/phase_diagram/2026-03-05-ppd-mp.pkl.gz phase_diagram/
gzip -dc phase_diagram/2026-03-05-ppd-mp.pkl.gz > phase_diagram/2026-03-05-ppd-mp.pkl
cp -a /path/to/SIBFlow-weights/models/mir-group__NequIP-OAM-XL__0.1.nequip.pt2 src/
```

- `dataset/sib/` — the O3 sodium-ion cathode training set: 9,711 force-converged NequIP-OAM-XL relaxations of 48-atom O3-type Na<sub>12</sub>Ni<sub>12</sub>O<sub>24</sub> cells with Ni-site substitution by one to three species from an 18-element pool, divided 8:1:1 into 7,768 / 971 / 972 train/validation/test structures, with preprocessed caches.
- `dataset/mp_20/` — the MP-20 reference set distributed with DiffCSP, used by novelty screening.
- `phase_diagram/2026-03-05-ppd-mp.pkl` — a Materials Project convex-hull snapshot (MP2020 compatibility), used by energy-above-hull correction.
- `checkpoints/with_physics/epoch=3439-step=27520.ckpt` — the released generation model (physics guidance on).
- `checkpoints/without_physics/epoch=4849-step=38800.ckpt` — the physics-guidance ablation checkpoint.
- `models/mir-group__NequIP-OAM-XL__0.1.nequip.pt2` — the public mir-group NequIP-OAM-XL 0.1 potential, used for pre-relaxation without fine-tuning.

Checkpoints may stay outside this clone; pass their path to `scripts/evaluate.py`.

---

## Training

```bash
export PROJECT_ROOT=/path/to/SIBFlow

# FC baseline; the physics loss is off in this config
python scripts/run.py --config-name baseline_fc

# FC baseline with the physics loss (the physics-guided run of the paper)
python scripts/run.py --config-name baseline_fc model.use_physical_loss=True
```

The first command reproduces the unguided baseline and the second the physics-guided run; the two share the training data, network, seed, and screening pipeline and differ only in the physics term. The physics weight stays at zero for the first 2,000 epochs and then ramps linearly from 0.1 to 1.0 over the next 1,000 epochs.

The released configs use 4 GPUs (`strategy: ddp`) and 32 data-loader workers. On a smaller machine, override them, for example `train.pl_trainer.devices=1 data.datamodule.num_workers.train=4`. Set `WANDB_MODE=disabled` to train without a Weights & Biases account.

---

## Generation & Screening

Set the environment variables once, then run the three steps in the environments indicated:

```bash
export PROJECT_ROOT=/path/to/SIBFlow
CKPT=/path/to/SIBFlow-weights/checkpoints/with_physics/epoch=3439-step=27520.ckpt
SUBDIR=sample_tm3_unique250
RUN_DIR=results/sib_with_physics   # outputs are written under the repository root
```

**Step 1 — Sampling** (`SIBFlow` environment). Sampling runs in rounds until `--num_samples` unique reduced formulas are retained; extra structures sharing a kept formula are retained for relaxation. `--constraint_tm_topk` caps the number of transition-metal species (2–4); the TM = 3 branch is the one taken to synthesis in the paper, and TM = 2 and TM = 4 are the ablation branches:

```bash
conda activate SIBFlow
python scripts/evaluate.py generate "$CKPT" \
  --num_samples 250 \
  --subdir "$SUBDIR" \
  --num_steps 1000 \
  --gpu_ids 0,1,2,3 \
  --sampling_constraints_until_target \
  --sampling_constraints_batch_samples 250 \
  --sampling_constraints_eval_pt eval_for_relax.pt \
  --constrain_atom_types adaptive \
  --constraint_tm_topk 3 \
  --sampling_constraints_resume
```

**Step 2 — NequIP pre-relaxation** (`SIBFlow-nequip` environment). `--debug` relaxes in-process; without it, the script submits a Slurm array job:

```bash
conda activate SIBFlow-nequip
python scripts/prerelax.py \
  "$RUN_DIR/$SUBDIR/eval_for_relax.pt" \
  "$RUN_DIR/$SUBDIR/prerelaxed.json" \
  "$RUN_DIR/$SUBDIR/logs" \
  --steps 1500 \
  --fmax 0.03 \
  --gpu_ids 0,1,2,3 \
  --debug
```

**Step 3 — Screening** (`SIBFlow` environment). This pipeline computes the corrected energy above the Materials Project convex hull (MP2020 compatibility, evaluated with NequIP-OAM-XL), keeps one converged structure per reduced formula, screens against novelty versus the SIB and MP-20 reference sets plus hard chemical criteria, applies the synthesis-priority scoring with DFT/experiment pool splits, and generates VASP inputs. `synthesis_postscreen.py` caps the experiment-priority pool at two candidates per dominant dopant (`--max_per_dominant_dopant 2`), and `dft_create_inputs.py` exports standard pymatgen `MPRelaxSet` VASP input templates for screened candidates (whereas final DFT+U voltage and CI-NEB calculations reported in the paper use the custom VASP settings detailed in the Supporting Information):

```bash
conda activate SIBFlow
python scripts/screening_pipeline.py \
  --prerelaxed_json "$RUN_DIR/$SUBDIR/prerelaxed.json" \
  --output_dir "$RUN_DIR/$SUBDIR/screening" \
  --ehull_threshold 0.2 \
  --max_voltage_mismatch_v 1.0 \
  --max_voltage_mismatch_v_exp 1.0
```

The ranked candidates are written to `$RUN_DIR/$SUBDIR/screening/dft_inputs/recommendations.csv`.

---

## Training on Your Own Dataset

```bash
# Build a train/val/test set from raw CIF files
python scripts/prepare_custom_dataset.py \
  --input_dir path/to/cif_dir \
  --output_dir dataset/sib \
  --relaxation_results path/to/relaxation_results.csv \
  --split 0.8 0.1 0.1

# Recompute the affine statistics for the new tables (required at model init)
python -m SIBFlow.model.standardize --datasets sib

# Optional: rebuild the phase diagram with a Materials Project API key
python scripts/build_phase_diagram.py \
  --api_key YOUR_MP_API_KEY \
  --elements Na O Mn Fe Co Ni Ti Cr V
```

`prepare_custom_dataset.py` writes `dataset/sib/{train,val,test}.csv` with columns `material_id`, `formula`, `cif`, `energy_diff`. The doped-host structures used to build the released corpus are generated from `src/SIBFlow/data_gen/`.

---

## License

This project is licensed under the MIT License. See [LICENSE](LICENSE) for details.

Upstream portions of this code are Copyright (c) Meta Platforms, Inc. and affiliates, used under license. See [NOTICE](NOTICE) for attribution.

## Acknowledgments

- [FlowMM](https://github.com/facebookresearch/flowmm) — Riemannian flow matching for crystal generation
- [DiffCSP](https://github.com/jiaqihan99/DiffCSP) — CSPNet architecture and crystal data modules
- [Riemannian Flow Matching](https://github.com/facebookresearch/riemannian-fm) — `manifm` manifolds and ODE steps
- [NequIP](https://github.com/mir-group/nequip) — NequIP-OAM-XL 0.1 potential used for pre-relaxation
- [Materials Project](https://materialsproject.org/) — MP-20 reference structures and the convex-hull snapshot
- [PyTorch Lightning](https://lightning.ai/) — Training infrastructure
- [Hydra](https://hydra.cc/) — Configuration management
