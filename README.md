# AI-Based Medical Image Analysis and Clinical Report Generation System

This industrial internship project aims to identify supported findings in chest X-rays, highlight relevant image regions and generate structured draft reports for professional review.

**Current status:** Dataset auditing and image preprocessing are implemented. Classification, localization and report generation have not yet been trained or clinically validated.

| Milestone | Notebook | Report | Results |
|---|---|---|---|
| Week 01: Dataset selection and audit | [Audit notebook](notebooks/Week_01_Dataset_Audit.ipynb) | [Audit report](documentation/Week_01_Report.md) | [Audit summary](documentation/week_01_results/dataset_audit_summary.csv) |
| Week 02: Image preprocessing | [Preprocessing notebook](notebooks/Week_02_Image_Preprocessing.ipynb) | [Preprocessing report](documentation/Week_02_Report.md) | [Verification summary](documentation/week_02_results/consolidated_verification_summary.csv) |

## Development environment

The project combines data science, machine learning, deep learning, computer vision, natural language processing and generative AI. Development used Python 3.11.9 on Windows, VS Code, a virtual environment and Jupyter notebooks.

## Week 01 – Dataset selection and audit

The Indiana University Chest X-Ray (IU X-Ray) collection pairs radiographs with clinical reports. The collection is associated with Indiana University and NLM Open-i. The audit compared projection metadata with report records, checked image integrity, examined study identifiers and finding annotations, and created an image–report manifest.

| Metric | Result |
|---|---:|
| Total image files | 7,470 |
| Total report records | 3,851 |
| Total projection records | 7,466 |
| Valid paired images | 7,426 |
| Valid paired studies | 3,826 |
| Study-level proxy IDs | 3,826 |
| Studies with finding annotations | 3,826 |
| Studies with complete reports | 3,331 |
| Classification candidate images | 7,426 |
| Unique MeSH annotations | 1,681 |
| Unmatched or invalid records | 40 |
| Unlisted images | 4 |
| Duplicate report rows | 0 |
| Duplicate projection rows | 0 |
| Image pairing rate | 99.41% |
| Report availability rate | 99.35% |
| Automated verification checks | 11/11 passed |

### Dataset limitations

Study IDs are proxies, not verified patient identities. Keep images from the same study together when splitting data. Study grouping alone does not establish patient independence. Of the paired studies, 495 did not meet the complete-report criteria. Finding labels are imbalanced and include variants and non-diagnostic annotations. Normalize labels and assess support for each target before training.

The audit produced a manifest, valid pairs, identifier checks, unmatched and unlisted record audits, finding distributions, charts and verification results. Keep raw images, clinical reports and record-level outputs local.

## Week 02 – Image preprocessing and normalization

All 7,426 paired PNG images decoded successfully: 3,794 frontal and 3,632 lateral. The loader accepts 8-bit grayscale PNGs. It resizes with LANCZOS, preserves aspect ratio, centers the image on a zero-padded square and divides pixel values by 255 to produce a `float32` array in `[0, 1]`. It returns a Boolean content mask and metadata. No crop, stretch, rotation or flip is applied.

[Loader source](src/image_preprocessing.py) · [Preprocessing configuration](configs/preprocessing_config.json) · [Configuration summary](documentation/week_02_results/preprocessing_config_summary.csv)

### Resolution comparison

Five frontal and five lateral images were each processed at both resolutions. After removing padding, each image was resized back to its source dimensions for comparison with the normalized original. Restoring dimensions cannot recover lost detail.

| Metric | 224 × 224 | 448 × 448 |
|---|---:|---:|
| Mean structural similarity (SSIM) | 0.903882 | 0.923271 |
| Mean peak signal-to-noise ratio (PSNR) | 36.95 dB | 39.50 dB |
| Mean squared error | 0.000291 | 0.000152 |
| Mean absolute error | 0.008672 | 0.006917 |
| Median preprocessing time | 10.02 ms | 12.52 ms |
| Output array per image | 196 KiB | 784 KiB |

**448 × 448 is the provisional default.** All four reconstruction metrics improved for all ten samples. Median preprocessing took about 25% longer and the output array required four times as much memory. These measurements do not estimate total training memory. The 224 × 224 option remains available for resource-constrained experiments.

![Reconstruction metrics at both resolutions](documentation/week_02_results/resolution_quality_comparison.png)

[Resolution summary](documentation/week_02_results/resolution_quality_summary.csv) · [Projection results](documentation/week_02_results/projection_quality_summary.csv) · [Timing and memory](documentation/week_02_results/resolution_computational_performance.png)

### Augmentation and reproducibility

The experiment compared the original with brightness ±5%, contrast ±5% and gamma factors 0.95 and 1.05 across ten images and two resolutions (140 comparisons). Gamma produced mean SSIM above 0.998 with no measured clipping. Contrast +5% clipped up to 34.52% of content pixels on one sample. The loader therefore permits only optional gamma augmentation during training. Augmentation is off by default and prohibited during validation, testing and inference.

[Augmentation results](documentation/week_02_results/augmentation_quality_summary.csv) · [Loader modes](documentation/week_02_results/loader_mode_summary.csv)

The audit recorded 605 passing status rows across 23 standard verification files, including summary rows. These are not 605 independent clinical tests. All 40 cross-process comparisons matched image and mask checksums. The small comparison sample and pixel metrics cannot establish preservation of diagnostic findings. Clinical review and downstream evaluation remain necessary.

## Installation and local use

Run these PowerShell commands from the repository root with Python 3.11 installed:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip check
```

Select the `.venv` interpreter as the VS Code notebook kernel. The [pinned dependencies](requirements.txt) reflect the development environment. A clean installation on another machine has not yet been verified.

### Repository structure and data setup

```text
configs/                 Preprocessing parameters
src/                     Reusable Python loader
notebooks/               Weekly experiments
documentation/           Reports and selected aggregate results
dataset/iu_xray/         Local PNG files and metadata (ignored)
outputs/week_01/         Local audit and paired records (ignored)
outputs/week_02/         Local grids, metrics and checks (ignored)
```

Obtain authorized access to IU X-Ray separately. Place `indiana_projections.csv`, `indiana_reports.csv` and the image tree under `dataset/iu_xray/`. Check the notebook paths against your local layout. Run Week 01 before Week 02 to generate `outputs/week_01/valid_image_report_pairs.csv`. Review file-writing cells before rerunning the notebooks. Sample grids stay local pending redistribution review.

### Load one image

Run from the repository root in Python. Replace the example path with an authorized grayscale PNG. The loader does not require the Week 01 manifest for this example.

```python
from src.image_preprocessing import load_image

path = 'dataset/iu_xray/example.png'  # Replace with an existing image
result = load_image(path)
print(result['image'].shape, result['image'].dtype)
print(result['content_mask'].shape, result['padding_percentage'])

training_example = load_image(path, resolution=448, mode='train',
                              augment=True, seed=42)
print(training_example['transformation'], training_example['factor'])
```

The same seed repeats the gamma choice. For reproducible variation during training, supply different deterministic seeds by sample and epoch. Never use training augmentation for evaluation.

## Disclaimer

This is a research and educational prototype, not a diagnostic system. It does not replace qualified medical professionals. Any future draft reports require professional review.
