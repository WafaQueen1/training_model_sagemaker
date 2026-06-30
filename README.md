# AWS Machine Learning Academy: Lab 3.4 — Orthopedic Abnormality Classification using XGBoost

This repository contains a complete end-to-end Machine Learning pipeline utilizing **Amazon SageMaker** and the managed **XGBoost** algorithm to identify and classify structural biomechanical abnormalities in orthopedic patients.

## Business Scenario
In a healthcare environment, manual assessments can lead to bottlenecks or delayed intervention. The objective of this project is to implement an automated predictive model that assists medical practitioners by proactively flags patients with structural skeletal indicators as either **Normal** or **Abnormal**. Early detection supports early treatment strategy selections.

## Dataset Structure
The workflow extracts data sourced from the UCI Machine Learning Repository containing 6 continuous physical variables measured from patient spinal geometry:

* `pelvic_incidence`
* `pelvic_tilt`
* `lumbar_lordosis_angle`
* `sacral_slope`
* `pelvic_radius`
* `degree_spondylolisthesis`
* `class` *(Target Label: Decoded from byte representations into `1` for Abnormal and `0` for Normal)*

## Pipeline Framework

### 1. Data Processing and Formatting
* Imports raw byte configurations using `scipy.io.arff`.
* Decodes byte targets into machine-readable boolean-integers (`0` and `1`).
* Re-orders columns so that the target `class` resides at index `0`. This layout constraint fulfills the format required by the built-in Amazon SageMaker XGBoost container.

### 2. Stratified Cross-Validation Splitting
To ensure robust evaluation and prevent distribution shifts during training, the data is split into three distinct sets using a stratified approach:
* **Training Set (80% of original):** Handled during step-updates to optimize model weights.
* **Validation Set (10% of original):** Evaluated simultaneously during the fit process to watch for overfitting.
* **Test Set (10% of original):** Extracted and set aside globally to evaluate real-world performance metrics later.

### 3. S3 Asset Management
The data splits are written locally to memory buffers as CSV structures (without headers or indexing rows) and uploaded programmatically using `boto3` to an isolated cloud storage directory:
* `s3://<your-bucket-name>/lab3/train/`
* `s3://<your-bucket-name>/lab3/validate/`

### 4. Training Architecture on SageMaker
The model initializes an estimator using the managed Amazon XGBoost image container:
* **Container URI version:** `1.0-1`
* **Instance configuration:** 1 x `ml.m4.xlarge` dedicated compute node.
* **Hyperparameters:**
    * `num_round`: 42
    * `eval_metric`: `auc` (Area Under the ROC Curve)
    * `objective`: `binary:logistic`

---

## Setup & Implementation Guides

### Missing Dependencies Hook
If running this outside an automated AWS environment or using an empty custom environment kernel, install the required packages using the following pip terminal command before running your cells:

```bash
pip install pandas scipy scikit-learn matplotlib boto3 sagemaker