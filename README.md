# Raptor
##Python scripts

06_patient_level_benchmark.py: compares the 5 survival models using individual patient records, repeated cross validation and external validation in CPTAC.

04_nested_sensitivity.py: Performs nested cross-validation of LASSO-Cox (including feature screening, standardization and penalty selection within the training partitions).

05_reproducibility.py: Recovers the original training scaler, checks the saved risk scores and records the input hashes and software versions.

07_final_provenance_audit.py: Checks input files, expression scales, patient membership, and software dependencies.

10_verify_expression_lineage.py: Rebuilds the original TCGA expression matrix and checks the exon lengths are overlapping.

verify_frozen_score.py: Assesses the original standardized signature against the reconstructed risk score using the saved coefficients and expression data.

common.py: Contains the functions for finding the input files, validating the data and calculating the concordance and bootstrap estimates.

##Jupyter notebooks

number.ipynb: Original RNA-seq pre-processing, lncRNA filtering, Cox screening and LASSO-Cox signature development.

signatures.ipynb: Reconstructs and evaluates the published prognostic signatures using the coefficients stored in my_signature.json.

CLINICAL_MOLECULAR_FUSION.ipynb: looks at the clinical only, molecular only and combined Cox models.

SECTION_3A_TRAIN_TEST_FRAMEWORK.ipynb: contains the additional training, testing and survival sensitivity analyses.

algorithm_compare.ipynb: The earlier survival learner comparison and associated analyses.

figure.ipynb: Figure generation and associated statistical analyses.

##Historical scripts

benchmark_final.py: The earlier version of the internal and external five model benchmark.

02_figure2.py: Produces the earlier generalization gap figure from the saved benchmark results.

03_cohort_comparison.py: Summarizesthe  clinical characteristics and censoring in the earlier benchmark cohorts.

03_paired_bootstrap.py: Estimates the paired differences in external concordance for the earlier benchmark.

check_lasso_elasticnet_identical.py: Compares the fitted LASSO and elastic net coefficients to investigate identical concordance estimates.

The historical_code folder also contains a copy of common.py. These scripts are there for reference. The corrected five -model results were generated using 06_patient_level_benchmark.p.y.

