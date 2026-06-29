# Continuous-kernel and state-space blocks for raw-waveform music auto-tagging

Code repository for the MSc Artificial Intelligence thesis at the University of Amsterdam.

> ---
>
> **Author:** Matthijs Vork — University of Amsterdam (UvA)

**Abstract**

This repository holds the code for a controlled study of three sequence blocks on raw-waveform music auto-tagging, where a model must resolve sample-level acoustic detail while capturing dependencies that span tens of thousands of samples per clip. Continuous-kernel convolutions and structured state-space models both reach a global receptive field in a single layer at a parameter cost independent of sequence length, and their continuous kernels can in principle be resampled to a rate not seen during training. How these two families actually behave on the task had not been characterized, and this study sets out to do that directly. The surrounding architecture is held fixed while three blocks are swapped at a matched budget of roughly 800K parameters: the continuous-kernel CCNN block, the linear-time-invariant S4D block, and the linear-time-varying BiMamba block. Each is built as an isotropic model and as an encoder-only pooling model, with further pooling variants that pair a front-end block of one type with a bottleneck block of another. Models train from scratch on MagnaTagATune, sequential MNIST, and a ten-class raw Speech Commands subset, then transfer to GTZAN genre recognition and EmoMusic emotion regression. Every pooling model is also transferred from 8 to 16 kHz to test resolution invariance. This is the first application of a BiMamba block to raw-waveform MTAT and the first audio-domain resolution-invariance test for this block family. The three blocks occupy distinct roles rather than one dominating the rest. They differ in tagging accuracy, in how they respond to pooling, in how decodable their learned representations are under linear and nonlinear probes, and in how they transfer across sample rates. The sharpest finding is on the last axis: only the CCNN block keeps its score under zero-shot upsampling, while both state-space blocks degrade and BiMamba recovers within one epoch of fine-tuning, so the continuous-time formulation does not by itself guarantee resolution invariance.

### Installation

The setup targets Linux with a NVIDIA GPU.
`mamba-ssm`, `causal-conv1d` and `flashfftconv` compile CUDA kernels, so a CUDA toolkit
matching the torch build is required. A CPU-only machine can run the analysis and
figure scripts and small models (Mamba falls back to a slow CPU path), but full
training needs the GPU stack.

```bash
# base env + scientific stack
conda create -n rawtag python=3.9 -y
conda activate rawtag
conda install -c conda-forge ninja cmake h5py 'ffmpeg>=4,<7' -y   # ffmpeg = MP3 backend

# PyTorch 2.8 + CUDA 12.8 (match your toolkit; pick the cuXXX that fits your GPU)
pip install torch==2.8.0 torchvision==0.23.0 torchaudio==2.8.0 \
    --index-url https://download.pytorch.org/whl/cu128

# Python deps
pip install pytorch-lightning torchmetrics hydra-core omegaconf wandb einops \
    transformers timm packaging numpy scipy scikit-learn pandas matplotlib plotly tqdm rich

# Mamba-2 selective-scan kernels (needs CUDA toolchain)
pip install causal-conv1d
pip install mamba-ssm

# FlashFFTConv — not on PyPI, build from source (set arch to your GPU; 8.0 = A100)
git clone https://github.com/Dao-AILab/flash-fft-conv.git
cd flash-fft-conv && TORCH_CUDA_ARCH_LIST="8.0" pip install . && cd ..
```

Datasets are expected under `data/`. `configs/dataset/*.yaml` defines the training sets
(`mtat`, `sc`, `mnist`, plus 8 kHz variants); GTZAN, EmoMusic and DEAM are transfer
targets loaded directly by `scripts/eval/linear_probe.py`. MTAT/GTZAN/EmoMusic/DEAM audio
must be obtained from their sources.

### Repository structure

This repository is organised as follows:

- `train.py` — Hydra/Lightning entry point (training, testing, cross-resolution).
- `configs/` — Hydra config tree: `experiment/` (full runs), `arch/` (architecture
  half), and `model/`, `dataset/`, `task/`, `loader/`, `optimizer/`, `scheduler/`,
  `callbacks/`, `trainer/`.
- `src/models/ccnn/` — FlexConv / CKConv with the MAGNet, SIREN and MFN kernel
  generators.
- `src/models/sequence/` — the `SequenceModule` framework: isotropic and SaShiMi-style
  pooling backbones, S4/S4D kernels, and the Mamba / bi-Mamba / S4ND / tokenizer
  modules.
- `src/models/mamba/` — Mamba-2 selective-scan and Triton kernels.
- `src/dataloaders/` — dataset loaders (MTAT, GTZAN, EmoMusic, DEAM, SpeechCommands,
  sMNIST).
- `src/tasks/` — encoders, decoders, losses and metrics.
- `src/callbacks/` — diagnostic callbacks (gradient-norm, activation-routing and Mamba
  probes).
- `src/utils/` — config, registry, optimisers, the cross-resolution helper and the
  FLOPs counter.
- `scripts/` — analysis and figure generation, grouped into `eval/` (probing,
  ablation, per-class evaluation and Mamba diagnostics, all loading a checkpoint),
  `data/` (dataset preparation) and `figures/` (the `plot_*` figure scripts plus the
  shared `_figlib.py` helper).

### Using the code

All runs go through `train.py`. Flags are handled by [Hydra](https://hydra.cc/docs/intro);
see `configs/config.yaml` for the defaults. The experiment name is the path under `configs/experiment/`:

```bash
python train.py experiment=mtat/pool-flexconv-mamba   # FlexConv encoder + Mamba bottleneck
python train.py experiment=mtat/iso-s4d               # isotropic single-layer baseline
```

#### Useful flags

- `experiment=<name>` — selects a full run (model + data + training) from
  `configs/experiment/`.
- `model.*`, `model.layer.*` — backbone and per-layer settings (`flexconv`, `s4d`,
  `mamba`, `bimamba`, `s4nd`).
- `loader.*` — dataloader settings, e.g. `loader.batch_size=16`.
- `optimizer.*`, `scheduler.*` — optimiser and learning-rate schedule.
- `trainer.*` — Lightning trainer, e.g. `trainer.max_epochs`, `trainer.devices`,
  `trainer.precision`, `trainer.limit_train_batches` (quick runs).
- `train.*` — seed, monitored metric and per-component hyper-parameters
  (`train.seed=0`, `train.component_hparams.*`).
- `cross_res.*` — cross-resolution evaluation / fine-tuning (see below).
- `wandb=null` or `wandb.mode=disabled` — run without logging to Weights & Biases (on
  by default; otherwise `wandb login` first).

CPU test:

```bash
python train.py experiment=mtat/iso-s4d \
    trainer.max_epochs=1 trainer.limit_train_batches=0.02 trainer.limit_val_batches=0.05 \
    wandb=null trainer.accelerator=cpu trainer.precision=32
```

Cross-resolution evaluation with the `cross_res:` block in `configs/config.yaml`:

```bash
python train.py experiment=mtat/pool-flexconv-mamba \
    cross_res.enabled=true cross_res.ckpt=/path/to/source.ckpt \
    cross_res.source_sr=16000 cross_res.target_sr=8000
```

### Reproducing experiments

Experiment configs live under `configs/experiment/{mtat,sc-raw,smnist}/`:

- `iso-<layer>` — isotropic backbone with a single repeated layer.
- `pool-<outer>-<center>` — hierarchical SaShiMi-style pooling U-Net with `<outer>` in
  the encoder/decoder and `<center>` at the bottleneck (e.g. `pool-flexconv-mamba`).

Defaults are set in `configs/`; each experiment overrides per run. The MTAT runs use:

| Setting    | MTAT experiments                                              |
| ---------- | ------------------------------------------------------------- |
| seed       | `2222`                                                        |
| max epochs | ~20 (+ early stop, patience 6)                                |
| batch size | 16 / 32 / 64 (32 for `pool-flexconv-mamba`)                   |
| precision  | bf16-mixed                                                    |
| devices    | 1 GPU                                                         |
| optimiser  | AdamW with per-component LRs (e.g. flexconv 0.02, mamba 5e-4) |
| grad clip  | 1.0                                                           |
| scheduler  | cosine with ~1-epoch warmup                                   |
| monitor    | val/clip_roc_auc (max)                                        |
| input      | 16 kHz raw audio, sample_len 59136                            |

Checkpoints are written to `checkpoints/` (periodic every 5 epochs plus best-by-test);
Hydra run outputs go to `outputs/<date>/<time>/`.

### Analysis and figure scripts

Run from the repo root. The `eval/` scripts load a trained checkpoint and expose `-h`;
the `figures/` scripts read CSVs / hardcoded results and write to `images/`.

`scripts/eval/` — load a checkpoint:

- `linear_probe.py` — linear / MLP probing of a frozen backbone (GTZAN / EmoMusic
  transfer, or per-depth on MTAT).
- `evaluate_per_class.py` — per-tag ROC-AUC / PR-AUC on MTAT with clip-level aggregation.
- `ablate_mamba.py` — inference-time ablation of Mamba blocks (forced to identity), then
  re-validate.
- `mamba_diagnostics.py` — Mamba bottleneck checks: A / Δ init ranges and the bypass ratio.

`scripts/data/` — dataset preparation:

- `make_downsampled_dataset.py` — materialize a downsampled (e.g. 8 kHz) copy of MTAT for
  the upsampling resolution test.

`scripts/figures/` — plots:

- `plot_cross_res_change.py` — cross-resolution score-change bar charts (PR-AUC and ROC-AUC).
- `plot_cross_res_4khz_change.py` — same, for 4 kHz-pretrained models fine-tuned to 16 kHz.
- `plot_cross_res_trajectories.py` — per-epoch fine-tuning score trajectories.
- `plot_cross_res_zeroshot_grid.py` — zero-shot up-sampling score grid.
- `plot_cross_res_zeroshot_grid_up_down.py` — zero-shot grid for both down- and up-sampling.
- `plot_gtzan_heatmap.py` — GTZAN per-class accuracy heatmap from probing.
- `plot_tagging_spider.py` — MTAT tagging radar charts by tag category.
- `plot_probe_trajectories.py` — depth-probe metric vs UNet depth.
- `plot_mamba_block_diagnostics.py` — Mamba block training-signal curves from wandb CSVs.
- `plot_mamba_internals_sections.py` — per-head Mamba internal-dynamics section band.
- `plot_tokens_seen.py` — Mamba memory-horizon (τ) per head and layer.
- `_figlib.py` — shared helpers (checkpoint loading, backbone walking, audio / spectra).

### Provenance and licence

This repository integrates code from `ccnn-main` / `flexconv-master` (Knigge, Romero et
al.), `s4-main` (Gu, Goel, Ré; SaShiMi: Goel et al.; S4ND: Nguyen et al.), `mamba` (Dao
& Gu) and `sota-music-tagging-models`. Each inherited file carries a `# Source:` header
identifying its upstream repository, and the original upstream copyright and licence
notices are retained.
