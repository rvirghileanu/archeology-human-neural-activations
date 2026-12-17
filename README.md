# From *how well* to *what and where*: what language models predict in the human language network

Course project for **Archaeology of Intelligent Machines** (FMI, University of Bucharest), by Erika, Maria and Roberta.

We reproduce the brain-score pipeline of [Schrimpf et al. (2021)](https://www.pnas.org/doi/10.1073/pnas.2105646118) on the Pereira2018 fMRI dataset, compare five feature sets (controls, GloVe, BERT, GPT-2, untrained GPT-2) with OLS and ridge regression, and evaluate them with the brain score and a per-voxel permutation test with FDR correction. Next, we read the regression weights voxel by voxel to recover semantic selectivity, in the spirit of [Huth et al. (2016)](https://pmc.ncbi.nlm.nih.gov/articles/PMC4852309).

## Layout

```
report/      LaTeX report (ACL template), one file per section in report/sections/
src/         voxel_semantics.py (pipeline), results.py (tables and figures)
data/        download script; raw data is not committed
results/     scores.csv, tables/, figures/
notebooks/   01_eda.ipynb, 02_results.ipynb
docs/        PLAN.md (preliminary report plan), reading notes
```

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python src/voxel_semantics.py --demo --perm 200   # full pipeline on simulated data
python src/results.py --demo                      # tables and figures on made-up scores

# Reproduction of Schrimpf et al. (2021) on Pereira2018 (Python 3.11, CPU, a few minutes per model)
python src/voxel_semantics.py --data-summary      # downloads Pereira2018 into data/raw/
python src/features.py --model gpt2               # also: gpt2-untrained, bert-base-uncased
python src/reproduce.py --features data/features/gpt2_topic.npz   # -> results/reproduction/
cd report && latexmk -pdf report.tex              # build the report
```

## Who does what

| | Reading | Code | Report |
| --- | --- | --- | --- |
| Erika | Schrimpf 2021, Antonello 2023 | data, EDA, features | Data, Models |
| Maria | Huth 2016, Kauf 2024 | results tables and figures | Introduction, Results, assembly |
| Roberta | Feghhi 2024, Tuckute 2024 | regression, permutation, FDR, model comparison | Regression, Evaluation, Limitations |
