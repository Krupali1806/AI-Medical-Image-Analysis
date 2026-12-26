# Week 02 — Chest X-ray preprocessing and image quality evaluation

**Project:** AI-Based Medical Image Analysis and Clinical Report Generation System  
**Dataset:** IU X-Ray | **Configuration:** 1.0 | **Scope:** preprocessing, not clinical validation

## Objective and decision

Compare two input resolutions and conservative intensity adjustments while keeping the full image in its original orientation. Use **448 × 448** as the provisional default because it reduced reconstruction error on all ten sampled images. Retain 224 × 224 as a lower-memory alternative. Keep augmentation off by default.

## Data and preprocessing

All 7,426 paired images from 3,826 studies were readable and compatible. There were no missing files, duplicate image paths or decoding failures. Study counts do not establish unique patient counts. The resolution and augmentation experiments used a smaller balanced sample of five frontal and five lateral images.

The [loader](../src/image_preprocessing.py) reads 8-bit grayscale PNGs without overwriting them. It scales both axes by the same factor using LANCZOS, rounds dimensions to whole pixels and centers the result on a zero-filled square. It does not crop, stretch, flip or rotate the image. Dividing by 255 produces a float32 array in [0, 1]. A Boolean mask identifies the resized image rectangle, not anatomical structures. Intensity adjustments exclude padding.

![Pixel distributions before and after normalization](week_02_results/normalization_histogram.png)

## Resolution comparison

For each of 20 comparisons, the unpadded image was resized back to the original dimensions for comparison with the original normalized image. Restoring dimensions does not recover lost detail.

| Metric | 224 × 224 | 448 × 448 |
|---|---:|---:|
| Mean SSIM | 0.903882 | 0.923271 |
| Mean PSNR (dB) | 36.95 | 39.50 |
| Mean squared error | 0.000291 | 0.000152 |
| Mean absolute error | 0.008672 | 0.006917 |
| Median preprocessing time (ms) | 10.02 | 12.52 |
| Output array per image (KiB) | 196 | 784 |

At 448 × 448, mean SSIM increased by 0.019389 and mean PSNR by 2.55 dB. Mean squared error fell by 47.58% and mean absolute error by 20.24%. Median preprocessing took about 25% longer. Output array memory quadrupled; this is not a measurement of total training memory.

![Reconstruction metrics](week_02_results/resolution_quality_comparison.png)

![Processing time and memory](week_02_results/resolution_computational_performance.png)

Mean frontal SSIM rose from 0.9188 to 0.9389; lateral SSIM rose from 0.8890 to 0.9077. Sample 6 had the lowest SSIM at both resolutions (0.7381 and 0.7564). Review this lateral image alongside the original before drawing conclusions about fine detail.

![Projection comparison](week_02_results/projection_resolution_comparison.png)

![Paired sample comparison](week_02_results/sample_wise_ssim_comparison.png)

## Intensity experiments

Ten images × two resolutions × seven settings yielded 140 comparisons. The settings were an unchanged baseline, brightness and contrast factors of 0.95 and 1.05, and gamma exponents of 0.95 and 1.05. Contrast was adjusted around the mean content intensity. Clipping was measured before limiting output to [0, 1].

Gamma was retained as an optional training-only adjustment because both exponents maintained high structural similarity and map normalized values into the valid range. Positive brightness and contrast adjustments could clip bright pixels. Brightness and contrast remain disabled in the loader. No augmentation benefit for model performance has been established.

![SSIM by transformation](week_02_results/ssim_augmentation_comparison.png)

![PSNR by transformation](week_02_results/psnr_augmentation_comparison.png)

The notebook generates local sample grids under `outputs/week_02/grids/`: `resolution_comparison_grid.png`, `augmentation_comparison_224.png` and `augmentation_comparison_448.png`. These X-ray grids are not included in the exported charts. Review them locally and confirm redistribution permission before sharing.

## Reproducing the loader

From the repository root, use Python 3.11.9 and install dependencies with `python -m pip install -r requirements.txt`. The full experiment also requires the local IU X-Ray data and Week 01 paired manifest. See the [configuration](../configs/preprocessing_config.json) and [experiment notebook](../notebooks/Week_02_Image_Preprocessing.ipynb).

```python
from src.image_preprocessing import load_image

# Replace this placeholder with an authorized local grayscale PNG path.
path = 'path/to/image.png'
result = load_image(path)
assert result['image'].shape == (448, 448)
assert result['content_mask'].shape == result['image'].shape
training_example = load_image(path, mode='train', augment=True, seed=42)
```

The default mode is inference. Validation, test and inference reject augmentation. A fixed seed repeats the gamma choice; use deterministic per-example seeds if variation is needed in future training.

## Verification and limits

All 605 recorded status rows across 23 standard verification files passed, including summary rows. These are not 605 independent experiments. Three additional files recorded path checks, image inspection and decoding errors. Across 40 cross-process comparisons, image and mask checksums matched. The 15 exported charts and summaries matched their source checksums.

The ten-image sample cannot establish dataset-wide quality or diagnostic preservation. SSIM and PSNR measure reconstruction fidelity, not pathology detection. Clinical review and downstream model evaluation are still required. No model was trained in this phase.

## Supporting tables

[Projection counts](week_02_results/projection_summary.csv) · [Resolution metrics](week_02_results/resolution_quality_summary.csv) · [Projection metrics](week_02_results/projection_quality_summary.csv) · [Augmentation metrics](week_02_results/augmentation_quality_summary.csv) · [Configuration](week_02_results/preprocessing_config_summary.csv) · [Loader modes](week_02_results/loader_mode_summary.csv) · [Verification](week_02_results/consolidated_verification_summary.csv) · [Dependencies](week_02_results/dependency_final_summary.csv)
