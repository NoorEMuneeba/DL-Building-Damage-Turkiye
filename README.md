# Cross-Event Transfer Learning with Optical–SAR CNNs for Building Damage Classification after the 2023 Türkiye Earthquakes

**Noor E Muneeba** (2600460906) · M.Sc. Computer Engineering, Istanbul Arel University
YCEN110 Deep Learning, Fall 2026 · Track A (Applied Deep Learning) · individual project

Each building is classified as **intact**, **damaged** or **destroyed** from a pre-event optical patch, a post-event SAR (radar) patch and its footprint, using the [BRIGHT](https://github.com/ChenHongruixuan/BRIGHT) benchmark. The main question: does supervised pre-training on other earthquakes help a model for Türkiye, especially when few Türkiye labels exist?


**Presentation video:** https://youtu.be/yFkyBxs8EAg

## Main results (Türkiye test set, 13,262 buildings, mean ± std over 3 seeds)

| Model | 100% labels | 10% labels |
|---|---|---|
| B0: ImageNet initialisation | 0.481 ± 0.004 | 0.398 ± 0.004 |
| E1: pre-trained on Haiti, Morocco, Noto earthquakes | 0.497 ± 0.006 | 0.410 ± 0.013 |
| Zero-label (pre-trained model, no Türkiye training) | 0.333 | – |
| Majority class | 0.328 | – |

Metric: macro-F1 over the three classes. The pre-registered hypothesis (E1 − B0 ≥ 0.02 at 100% or ≥ 0.04 at 10%) is **not supported**: E1 is better in all three seeds at 100%, but the tile-bootstrap 95% CI of the gain (−0.002 to +0.031) includes zero. Radar carries most of the damage signal (SAR only 0.447 vs optical only 0.409).

### Follow-up experiments (exploratory, Notebook 5)

| Change (100% labels) | Macro-F1 | Δ vs B0 [95% CI] |
|---|---|---|
| E2: pre-training on all 13 non-Türkiye BRIGHT events | **0.514 ± 0.005** | **+0.033 [+0.015, +0.051]** |
| ORD: ordinal (squared EMD) loss | 0.499 ± 0.005 | +0.018 [+0.002, +0.032] |
| SSL: SimCLR self-supervised SAR branch | 0.501 ± 0.005 | +0.020 [+0.002, +0.037] |

E2 sees about 46× more damaged/destroyed training examples than E1 and also beats E1 (+0.017 [+0.004, +0.033]). These experiments were designed after the main result, so they are exploratory.

## Executed Colab notebooks (with all outputs)

| Part | Notebook |
|---|---|
| 1 | [Data preparation, building extraction, audit, patches, EDA](https://colab.research.google.com/drive/15v-K2QR8JW2fI1B8Qze9GyiysJyMoceO) |
| 2 | [Training: LR sweep, B0, PRE, E1, ablations](https://colab.research.google.com/drive/1u-t3hR1jhkcbNAeTZ_MX4kxUGcXQ6Fow) |
| 3 | [Test evaluation, error analysis, inference demo](https://colab.research.google.com/drive/1NZAtFOiXynzKBPGO1V_JsBpr3WO218eK) |
| 4 | [Bootstrap, modality ablation, Grad-CAM, Gradio demo](https://colab.research.google.com/drive/18bJ5CdxaGkcFKY7557STe-jU7noJ9gJy) |
| 5 | [Follow-up experiments](https://colab.research.google.com/drive/1Y9Ke3VLyvNn1tGaA5eAfI-VcNbxPOcsf) |

## Repository structure

```
code/src/         Python package: config, building extraction, patches, dataset, model,
                  metrics, training engine, experiments, analysis, self-supervised pre-training
code/configs/     base.yaml with all training settings
manifests/        sar_stats.json (SAR clipping range)
results/          all metric tables: validation and test results per run, comparison table, hypothesis
                  check, bootstrap CIs, modality ablation, resources, follow-up results, selected checkpoint
```

## How to run

**Hardware and time:** Google Colab with an NVIDIA T4 (16 GB). Notebook 1 about 30 min (CPU), Notebook 2 about 2.5 h,
Notebook 3 about 15 min, Notebook 4 about 20 min, Notebook 5 about 4.5 h. One training run takes 4–10 min.

1. Open the notebooks in Google Colab (T4 GPU for Notebooks 2–5) and run them in order. Notebook 1, Part A writes the `src/` package to Google Drive (`/content/drive/MyDrive/DL_BRIGHT_Project`).
2. Data are downloaded from the official Hugging Face mirror ([Kullervo/BRIGHT](https://huggingface.co/datasets/Kullervo/BRIGHT)) and split with BRIGHT's official `standard_ML` lists.
3. Every run saves its configuration, history, TensorBoard logs, best checkpoint and results; interrupted runs resume. Notebook 3 alone reproduces the evaluation from saved checkpoints.

The executed notebooks (linked above), the split manifests (`manifests/tiles_manifest.csv`, `aux_tiles_manifest.csv`), checkpoints (about 90 MB each) and patch arrays are kept in the project's Google Drive folder and in the course submission ZIP, because of GitHub upload limits:
https://drive.google.com/drive/folders/1VTQUAQX2Eoag4QRBOSd8_Xo1sXfkuekU
The submitted checkpoint is `runs/E1_full_s2026/best.pt`, also included as `final_model.pt` in the submission ZIP
(selected by validation macro-F1 among the B0/E1 full-label runs; see `results/selected_checkpoint.json`).
Each run folder on Drive also holds `config.json`, `history.csv`, TensorBoard logs (`tb/`) and `results.json`.

**Reloading the checkpoint:** `src.engine.load_model('E1_full_s2026')` rebuilds the two-branch ResNet-18
(optical RGB + mask, SAR + mask, late fusion, dropout 0.3, 3 classes) from the saved `config.json`.
Preprocessing: 96 × 96 px patches at 0.5 m; optical with ImageNet mean/std; SAR converted to dB
(20·log10(x+1)), clipped to 6.02–44.56 dB (`manifests/sar_stats.json`) and scaled to [−1, 1]. Notebook 3,
steps 9–10, show inference on whole test tiles and on single buildings.

**Classes:** BRIGHT label 1 = intact, 2 = damaged, 3 = destroyed (model classes 0, 1, 2); 0 = background.

## Data and licence

BRIGHT (Chen et al., *Earth Syst. Sci. Data* 17, 6217–6253, 2025): SAR CC BY 4.0, optical images and labels CC BY-NC 4.0. No imagery is redistributed in this repository. Code: MIT licence.

## AI assistance

Claude (Anthropic) was used to help draft code and text. All notebooks were run by the author, and every reported number comes from the executed notebooks (see paper, Section 10).
