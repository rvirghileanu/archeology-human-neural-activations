# From *how well* to *what and where*: what language models predict in the human language network

Course project for **Archaeology of Intelligent Machines** (FMI, University of Bucharest), by Erika, Maria and Roberta.

We reproduce the Pereira2018 brain-score benchmark of [Schrimpf et al. (2021)](https://www.pnas.org/doi/10.1073/pnas.2105646118) following their original code, then compare five feature sets (controls, GloVe, BERT, GPT-2, untrained GPT-2) with OLS and ridge regression, sentence- and passage-level cross-validation, the brain score and a per-voxel permutation test with FDR correction. Next, we read the regression weights voxel by voxel to recover semantic selectivity, in the spirit of [Huth et al. (2016)](https://pmc.ncbi.nlm.nih.gov/articles/PMC4852309).

## Where the code comes from

- `src/features.py` and `src/reproduce.py` follow the original code of Schrimpf et al., [neural-nlp](https://github.com/mschrimpf/neural-nlp) (commit `6e1a989`, MIT license): feature extraction (`neural_nlp/models/implementations.py`) and the `PereiraEncoding` benchmark (`neural_nlp/benchmarks/neural.py`). neural-nlp needs Python 3.6/3.7, TensorFlow, Theano and packages installed from GitHub, which no longer install, so we re-implemented the same recipe with current PyTorch, Transformers and scikit-learn. We checked it against the scores published in neural-nlp's `precomputed-scores.csv` (GPT-2: 0.837 vs. 0.826; BERT-base: 0.571 vs. 0.571; GloVe: 0.129 vs. 0.129).
- The Pereira2018 data file comes from [Brain-Score Language](https://github.com/brain-score/language) and the noise ceiling from neural-nlp; both are downloaded by the scripts.
- `src/voxel_semantics.py` (ridge on whole passages, permutation test, FDR, per-voxel semantics) and `src/results.py` are ours.

## Layout

```
report/      LaTeX report (ACL template), one file per section in report/sections/
src/         features.py, reproduce.py (reproduction following neural-nlp), regression.py (our recipe),
             evaluation.py (statistics), voxel_semantics.py (data loading, per-voxel analysis), results.py
data/        raw/ and features/ are downloaded or generated, not committed
results/     reproduction/, ours/, scores.csv, tables/, figures/
notebooks/   01_eda.ipynb
docs/        PLAN_ECHIPA.md (current plan, setup, tasks), reading notes
```

## Quick start

Python 3.11 is required (Brain-Score Language needs numpy 1.26). Full setup for Windows and macOS/Linux: `docs/PLAN_ECHIPA.md`, section 2.

```bash
python3.11 -m venv .venv && source .venv/bin/activate   # Windows: py -3.11 -m venv .venv; .venv\Scripts\Activate.ps1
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
| Erika | Schrimpf 2021, Antonello 2023 | our recipe: ridge, passage-level splits (`regression.py`); EDA | Approach + Data, Regression |
| Maria | Huth 2016, Kauf 2024 | data loading, reproduction following neural-nlp, GloVe and control features | Introduction, Models, abstract, assembly |
| Roberta | Feghhi 2024, Tuckute 2024 | permutation, FDR, Wilcoxon (`evaluation.py`); tables and figures (`results.py`) | Evaluation, Results, Limitations |

Details and checklists: `docs/PLAN_ECHIPA.md`.
