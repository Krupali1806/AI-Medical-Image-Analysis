# Week 01 – Dataset Selection, Pairing and Audit

## 1. Project Information

**Project Title:** AI-Based Medical Image Analysis and Clinical Report Generation System

**Company:** BrainyBeam Info-Tech Pvt. Ltd.

**Intern Name:** Krupali Hasmukhbhai Prajapati

**Technology:** Data Science & Machine Learning

**Week:** 01

**Task Assigned On:** 14 December 2026

## 2. Assigned Task

Select paired medical images and reports. Audit patient IDs, finding labels and report availability.

- Build an image-report manifest with patient and study IDs, modality, findings and report paths.
- Audit unmatched records and select a supported modality with adequate paired examples.

## 3. Objective

The objective of Week 01 is to identify a suitable medical imaging dataset, verify image-report relationships, analyze clinical annotations, identify data quality issues and prepare a reliable dataset foundation for subsequent AI model development.

## 4. Dataset Selection

**Dataset:** Indiana University Chest X-Ray (IU X-Ray)

**Modality:** Chest X-Ray

**Dataset Type:** Paired medical images and radiology reports.

### Reasons for Dataset Selection

- Contains chest X-ray images with corresponding clinical reports.
- Provides study identifiers and image projection metadata.
- Includes clinical finding annotations.
- Supports research in image classification and clinical report generation.
- Approved by the internship mentor.

## 5. Tools and Technologies

- Python 3.11.9
- Visual Studio Code
- Jupyter Notebook
- Python Virtual Environment
- Pandas
- NumPy
- Pillow
- Matplotlib
- Seaborn
- Pathlib

## 6. Implementation Methodology

### 6.1 Dataset Collection and Organization

The IU X-Ray dataset was collected and organized into a structured local project directory containing medical images, report metadata and projection metadata.

### 6.2 Metadata Analysis

The following CSV files were analyzed:

- indiana_reports.csv
- indiana_projections.csv

Study identifiers were used to establish relationships between medical images and corresponding clinical reports.

### 6.3 Patient and Study ID Audit

Study identifiers were checked for missing values, invalid identifiers and duplicate records.

Study-level proxy patient identifiers were used because explicit patient identifiers were unavailable. The mentor approved their conditional use. Their equivalence to unique patient identities remains unverified.

### 6.4 Image Integrity Verification

Image files were checked for availability and validity. Unlisted images and unmatched records were identified separately.

### 6.5 Finding Label Audit

MeSH annotations were analyzed to identify frequently occurring clinical findings, rare annotations, missing values and potential class imbalance.

### 6.6 Report Availability Audit

Clinical reports were checked for availability and completeness to identify suitable candidates for subsequent report generation.

### 6.7 Image-Report Manifest Creation

A structured manifest was generated containing study identifiers, proxy patient identifiers, image paths, report paths, modality, clinical annotations and validation information.

### 6.8 Unmatched Records Audit

Unmatched and invalid records were identified and separated from valid image-report pairs.

### 6.9 Visualization and Verification

Dataset distribution charts and statistical summaries were generated. Automated verification checks were performed to validate the generated outputs.

## 7. Dataset Audit Results

| Metric | Result |
|---|---:|
| Total image files | 7,470 |
| Total report records | 3,851 |
| Total projection records | 7,466 |
| Unique report studies | 3,851 |
| Duplicate report rows | 0 |
| Duplicate projection rows | 0 |
| Invalid report IDs | 0 |
| Invalid projection IDs | 0 |
| Unlisted images | 4 |
| Unique MeSH annotations | 1,681 |
| Missing finding label records | 0 |
| Unmatched or invalid records | 40 |
| Valid paired images | 7,426 |
| Valid paired studies | 3,826 |
| Valid study-level proxy patient IDs | 3,826 |
| Studies with finding annotations | 3,826 |
| Studies with complete reports | 3,331 |
| Classification candidate images | 7,426 |
| Image pairing rate | 99.41% |
| Report availability rate | 99.35% |

## 8. Finding Label Analysis

| Finding annotation | Frequency |
|---|---:|
| Normal | 1,379 |
| Lung hypoinflation | 238 |
| Lung hyperdistention | 159 |
| Cardiomegaly | 139 |
| Mild cardiomegaly | 129 |
| Tortuous aorta | 118 |
| Thoracic vertebrae degeneration | 114 |
| Spine degeneration | 109 |
| Granulomatous disease | 93 |
| No Indexing | 92 |

The annotation distribution indicates significant class imbalance and the presence of multiple variations of similar clinical findings. These frequencies represent raw annotations and should not be interpreted as independent patient counts.

Label normalization and study-level class distribution analysis will be required before model training.

## 9. Final Verification

All 11 automated verification checks passed successfully.

| Verification | Status |
|---|---|
| Valid pairs available | PASS |
| Patient proxy IDs available | PASS |
| Study IDs available | PASS |
| Image paths available | PASS |
| Report paths available | PASS |
| No duplicate valid images | PASS |
| All selected images valid | PASS |
| All selected reports available | PASS |
| Manifest file created | PASS |
| Audit summary created | PASS |
| Unmatched audit created | PASS |

## 10. Generated Deliverables

- Week_01_Dataset_Audit.ipynb
- image_report_manifest.csv
- valid_image_report_pairs.csv
- dataset_audit_summary.csv
- finding_label_distribution.csv
- patient_id_audit.csv
- unmatched_records.csv
- unlisted_images.csv
- invalid_report_ids.csv
- invalid_projection_ids.csv
- final_verification.csv
- finding_distribution.png
- pairing_status.png
- projection_distribution.png

## 11. Dataset Limitations

- Explicit patient identifiers are unavailable.
- Patient-level independence has not been verified.
- Clinical annotations exhibit class imbalance.
- Some annotations represent image quality or indexing status rather than clinical abnormalities.
- Similar clinical findings require label normalization.
- A total of 495 valid paired studies do not meet the complete-report criteria.
- Study-level grouping is required to reduce data leakage during dataset splitting.
- Model training suitability must be evaluated for each selected clinical finding.

## 12. Data Privacy and Responsible AI

Raw medical images, individual clinical reports and record-level metadata are maintained locally.

Only implementation code, documentation and approved aggregate audit results are intended for repository submission.

The proposed system is a research prototype and requires professional medical review before any clinical use.

## 13. Conclusion

Week 01 dataset selection, pairing and automated auditing have been successfully implemented.

The audit identified 7,426 valid paired chest X-ray images across 3,826 studies, including 3,331 studies with complete reports.

All 11 automated verification checks passed. The selected dataset provides a reasonable foundation for subsequent prototype development, subject to further preprocessing, label normalization, leakage prevention and model evaluation.

**Week 01 Implementation Status: Completed.**

**Submission Status: Pending GitHub submission.**