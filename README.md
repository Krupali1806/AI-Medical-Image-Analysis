# AI-Based Medical Image Analysis and Clinical Report Generation System

## Project Overview

This industrial internship project aims to develop an AI-based medical imaging prototype that analyzes chest X-ray images, identifies supported clinical findings, highlights relevant image regions, and generates structured draft clinical reports.

The system is intended for research and educational purposes and requires professional medical review.

## Technology Domain

Data Science, Machine Learning, Deep Learning, Computer Vision, Natural Language Processing, and Generative AI.

## Development Environment

- Programming Language: Python 3.11.9
- IDE: Visual Studio Code
- Environment: Python Virtual Environment
- Implementation: Jupyter Notebook

## Week 01 – Dataset Selection and Audit

### Objective

To select a suitable paired medical image-report dataset, verify its integrity, audit identifiers and clinical annotations, and prepare an image-report manifest for subsequent model development.

### Dataset

- Dataset Name: Indiana University Chest X-Ray (IU X-Ray)
- Selected Modality: Chest X-Ray
- Dataset Type: Paired radiographic images and clinical reports
- Dataset Source: Indiana University / NLM Open-i collection

### Implementation

1. Selected and organized the medical imaging dataset.
2. Loaded image projection and clinical report metadata.
3. Audited study identifiers and study-level proxy patient identifiers.
4. Verified image availability and image integrity.
5. Analyzed clinical finding annotations.
6. Audited clinical report availability and completeness.
7. Created an image-report manifest.
8. Identified unmatched and invalid records.
9. Generated statistical summaries and visualizations.
10. Performed automated dataset verification.

### Dataset Audit Results

| Metric | Result |
|---|---:|
| Total image files | 7,470 |
| Total report records | 3,851 |
| Total projection records | 7,466 |
| Valid paired images | 7,426 |
| Valid paired studies | 3,826 |
| Valid study-level proxy patient IDs | 3,826 |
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
| Automated verification checks | 11/11 Passed |

### Dataset Limitations

- Study-level identifiers are used as proxy patient identifiers. Their equivalence to unique patient identities has not been independently established.
- The finding annotations exhibit significant class imbalance.
- Several annotations represent variations of the same clinical finding and require normalization.
- Non-diagnostic annotations require separate handling.
- A total of 495 valid paired studies do not satisfy the complete-report criteria.
- Study-level grouping is required to reduce data leakage. Patient-level independence remains unverified.
- Dataset suitability for individual clinical findings must be evaluated before model training.

### Generated Outputs

- Image-report manifest
- Valid image-report pairs
- Dataset audit summary
- Patient ID audit
- Finding label distribution
- Unmatched records audit
- Unlisted images audit
- Final verification results
- Dataset visualization charts

Record-level medical data and raw images are maintained locally and are not intended for public repository distribution.

### Week 01 Conclusion

The dataset audit identified 7,426 valid paired chest X-ray images across 3,826 studies, including 3,331 studies with complete reports. All 11 automated verification checks passed.

The selected dataset provides a reasonable starting point for research prototype development, subject to further preprocessing, label normalization, leakage prevention, and model evaluation.

## Disclaimer

This project is a research prototype and is not intended to replace qualified medical professionals or provide independent clinical diagnoses.