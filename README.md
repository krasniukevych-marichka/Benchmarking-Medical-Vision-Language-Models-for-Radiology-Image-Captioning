# Benchmarking Medical Vision-Language Models for Radiology Image Captioning

**Course:** Artificial Intelligence · Faculty of Applied Sciences, Ukrainian Catholic University (2026)
**Team:** Mariia Krasniukevych, Viktoriia Kukurudza · **Mentor:** Yaroslav Prytula

## Overview

Radiologists face a growing number of CT, MRI and X-ray studies. We benchmark four pretrained medical vision-language models (VLMs) that draft a short caption for a radiology image, which a physician then reviews: an assistant, not a diagnostician.

We also test whether adding UMLS concepts predicted by our own ResNet-50 detector to the prompt improves the captions, and we ship an interactive demo with explainability views.

**What is in this repository**
- Zero-shot caption generation for 4 medical VLMs on a stratified 2,000-image ROCOv2 test subset
- A multi-label ResNet-50 concept detector (UMLS CUIs), trained with three losses
- Baseline vs concept-augmented prompts, scored with BLEU-1–4, ROUGE-L, CIDEr and BERTScore
- An interactive Gradio demo built on MedGemma

## Pipeline

```
Radiology image ──► Prompt (instruction [+ predicted concepts]) ──► VLM (zero-shot) ──► Draft caption ──► Evaluation vs reference
        │                          ▲
        └──► ResNet-50 concept detector ──► predicted UMLS CUIs (optional branch)
```

1. **Subset.** `scripts/sample_subset.py` draws 2,000 test images, stratified by concept combination (seed 42).
2. **Concept detector.** ResNet-50 (ImageNet init) for multi-label CUI prediction. The global threshold is tuned on the validation split.
3. **Caption generation.** Each VLM receives the image and a fixed instruction. With concepts, the prompt also gets the predicted CUI names as hints. Decoding is greedy (`do_sample=False`, `max_new_tokens=100`).
4. **Evaluation.** `scripts/evaluate_captions.py` scores the predictions against the reference captions.

## Data: ROCOv2

[ROCOv2](https://doi.org/10.5281/zenodo.10821435) contains radiology figures from PubMed Central Open Access articles, each with its original caption and UMLS concept labels (CC BY).

| Split | Images |
|---|---|
| Train | 59,958 |
| Validation | 9,904 |
| Test | 9,927 |
| **Our evaluation subset** | **2,000** (stratified, `data/subset_2000.csv`) |

There are 1,947 unique CUIs in the full vocabulary, plus a curated set of 18 CUIs covering modality and anatomy. The images are not stored in the repository; download them from the ROCOv2 release.

## Models

| Model | Hugging Face id | Notes |
|---|---|---|
| MedGemma-4B | `google/medgemma-4b-it` | |
| LLaVA-Med v1.5 | `chaoyinshe/llava-med-v1.5-mistral-7b-hf` | loaded in 4-bit (NF4) |
| MedMO-4B-Next | `MBZUAI/MedMO-4B-Next` | |
| Hulu-Med-4B | `ZJU-AI4H/Hulu-Med-4B` | |

**Prompts**
- `caption_v1` (baseline): *"Write a figure caption for this medical image as it would appear in a radiology case report. State the imaging modality and anatomical region, and describe visible findings. Do not speculate about the diagnosis. Respond in one or two sentences."*
- `caption_concepts1947_v2`: the same instruction plus `Hints (may be wrong, trust the image): <predicted concepts>`. The concepts come from the ASL detector on the 1,947-CUI vocabulary (threshold 0.60).

## Results

### Captioning (2,000 test images, baseline → with concepts)

| Model | BLEU-1 | BLEU-4 | ROUGE-L | CIDEr | BERTScore |
|---|---|---|---|---|---|
| MedGemma-4B | 0.222 → 0.187 | 0.032 → 0.027 | 0.191 → 0.187 | 0.173 → 0.184 | 0.862 → 0.866 |
| LLaVA-Med v1.5 | 0.121 → 0.163 | 0.014 → 0.018 | 0.134 → 0.148 | **0.020 → 0.071** | 0.848 → 0.857 |
| MedMO-4B-Next\* | 0.223 → 0.200 | 0.060 → 0.052 | 0.286 → 0.276 | 0.605 → 0.540 | 0.885 → 0.883 |
| Hulu-Med-4B | 0.177 → 0.181 | 0.027 → 0.027 | 0.162 → 0.163 | 0.077 → 0.095 | 0.857 → 0.857 |

\* MedMO's scores are likely inflated by test-set contamination, so it most likely saw ROCO captions during training.

**Takeaways**
- Concept prompts help weaker models (LLaVA-Med, Hulu-Med) and leave stronger ones almost unchanged.
- Main errors: false "no abnormality", left/right swaps, missed devices.
- Concepts cover modality, view and anatomy, so they help models weak at these, but do not fix finding errors (pathology, devices, side).

Full metrics are in `results/metrics_*.json`, per-image scores in `results/per_sample_*.csv`.

### Concept detector (test micro-F1)

| Loss | 1,947 CUIs | 18 CUIs |
|---|---|---|
| BCE | 0.549 | 0.918 |
| Weighted BCE | 0.274 | 0.710 |
| ASL | 0.381 | 0.762 |

The 18-CUI BCE model (threshold 0.35) is published on Hugging Face: [`Kukurudza-Viktoria/resnet50-rocov2-18-concepts`](https://huggingface.co/Kukurudza-Viktoria/resnet50-rocov2-18-concepts).

## How to run

### Reproduce a key number (CPU, a few minutes)

```bash
pip install -r requirements.txt
python scripts/evaluate_captions.py \
  --pred predictions/llava-med-v1.5-mistral-7b-hf__caption_concepts.jsonl \
  --refs data/test_captions.csv
```

Any file in `predictions/` can be scored the same way. The script writes `results/metrics_<model>__<prompt_id>.json` and a per-sample CSV. On first run it downloads the metric code and the BERTScore model from Hugging Face.

### Re-generate captions (GPU)

Run the notebooks in `notebooks/` (written for Google Colab with a GPU):

| Notebook | What it does |
|---|---|
| `infer_<model>.ipynb` | baseline captions → `predictions/<model>__caption_v1.jsonl` |
| `infer_<model>_concepts.ipynb` | concept-augmented captions → `predictions/<model>__caption_concepts.jsonl` |
| `ResNet_50_concept_detector.ipynb` | detector on 1,947 CUIs |
| `ResNet_50_18_concepts.ipynb` | final detector notebook: 18 and 1,947 CUIs, threshold tuning, exports concept predictions |

The notebooks read inputs from `DRIVE = /content/drive/MyDrive/vlm-caption-bench`. Put the ROCOv2 test images, `subset_2000.csv`, `test_captions.csv`, `cui_mapping.csv` and the detector predictions there, or change `DRIVE`.

### Interactive demo

`notebooks/demo.ipynb` is a Gradio app built on MedGemma (`google/medgemma-4b-it`). You upload a radiology image (or pick one of the ROCOv2 examples) and get:
- a draft caption, with per-word confidence highlighted;
- UMLS concepts predicted by our 18-CUI detector (loaded from Hugging Face);
- an attention map and a Grad×Activation heatmap for a selected word.

**How to run (Google Colab, GPU runtime):**
1. Open `notebooks/demo.ipynb` in Colab and pick a GPU runtime.
2. Add your Hugging Face token as a Colab secret named `HF_TOKEN`. MedGemma is a gated model, so accept its terms on Hugging Face first.
3. Optional: put `test.zip` with ROCOv2 test images in `MyDrive/vlm-caption-bench/` to enable the built-in examples.
4. Run all cells. The last cell starts Gradio and prints a public `*.gradio.live` link.

## Repository structure

```
data/            test captions, manual concepts, 2,000-image subset
notebooks/       VLM inference (baseline + concepts), concept detector training, demo.ipynb
predictions/     generated captions (.jsonl) and detector predictions
results/         metrics per model/prompt (.json) and per-sample scores (.csv)
scripts/         sample_subset.py, evaluate_captions.py
docs/            proposal, midterm slides, poster
```

## Limitations

- N-gram metrics reward wording overlap, not clinical correctness. There was no radiologist review.
- Detector errors propagate into the prompt.
- MedMO results are likely affected by test-set contamination (see above).

## Contribution statement

- **Viktoriia Kukurudza (50%):** exploratory data analysis and preprocessing of ROCOv2; ResNet-50 concept detector (augmentation, BCE / weighted BCE / ASL, threshold tuning) on 1,947 and 18 CUIs; integration of predicted concepts into prompts; documentation.
- **Mariia Krasniukevych (50%):** configuration and inference of the four VLMs (baseline and concept prompts); automated evaluation pipeline (BLEU-1–4, ROUGE-L, CIDEr, BERTScore); comparative analysis of results.
- **Together:** the interactive demo, the poster and the final presentation.

## AI usage

| Tool | Used for | How we checked the result |
|---|---|---|
| Claude Code | writing and refactoring code (inference notebooks, detector training, evaluation script, demo) | we ran and reviewed all code ourselves, fixed it where needed |
| Claude | poster and slide text and layout, README draft | every number checked against `results/` and the notebooks; text edited by us |


## References

1. J. Rückert et al. *ROCOv2: Radiology Objects in COntext Version 2, an updated multimodal image dataset.* 2023/2024. doi:10.5281/zenodo.10821435
2. M. Hoque et al. *An empirical evaluation of low-rank adapted vision-language models for radiology image captioning.* Bioengineering 12(12):1330, 2025.
3. H. M. Pereira et al. *Evaluating generative AI for medical image captioning: a benchmark study on radiology images.* SPIE Medical Imaging 2026.
4. H. Damm et al. *Overview of ImageCLEFmedical 2026: medical concept detection and caption generation.* CLEF 2026 Working Notes.

## License

MIT (see `LICENSE`).