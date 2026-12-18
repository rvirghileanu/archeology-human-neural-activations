"""
Statistica pentru raport (Roberta, punctul 3 din docs/PLAN_ECHIPA.md).

Refoloseste regresia din regression.py (aceleasi fold-uri, aceeasi agregare) si
permutation-ul / FDR-ul din voxel_semantics.py. Trei analize:

  1. Voxeli semnificativi (--perm).
     Pentru cel mai bun strat al fiecarui model (Ridge + impartire pe pasaje; Ridge-ul rapid din fast_ridge.py):
       - r observat per voxel = exact r-ul din regression.py (medie pe fold-uri si experimente);
       - nula: se amesteca PASAJELE INTREGI ale raspunsurilor (doar intre pasaje cu acelasi
         numar de propozitii, in interiorul aceluiasi experiment) si se refac TOATE: fold-urile,
         alegerea lui alpha, regresia, r-ul. Trasaturile ramana neatinse;
       - p = (nr. permutari cu r_nul >= r_obs + 1) / (n_perm + 1); cel mai mic p posibil e
         1 / (n_perm + 1);
       - FDR Benjamini-Hochberg (q = 0,05) SEPARAT pentru fiecare participant (cate ~1.350 voxeli).
     Iesire: results/evaluation/n_sig_voxels.csv si results/evaluation/perm/<model>.npz.

  2. Wilcoxon pereche pe participanti (--wilcoxon), pe brain score la cel mai bun strat:
     fiecare model vs. control, GPT-2 vs. GloVe, GPT-2 vs. GPT-2 neantrenat, BERT vs. GPT-2.
     Test exact, doua cozi, plus corectia Holm pe familia de comparatii a fiecarei retete.
     Iesire: results/evaluation/wilcoxon.csv.

  3. Scorul pe zone (--roi): mediana lui r pe voxelii fiecarei zone (12 zone), per participant,
     pentru fiecare strat, din r-urile per voxel salvate de regression.py.
     Iesire: results/evaluation/roi_scores.csv.

Rulare:
  python src/evaluation.py --wilcoxon --roi               # rapid, fara trasaturi
  python src/evaluation.py --perm --n-perm 200            # lent: vezi timpii in docs/STATISTICI.md
  python src/evaluation.py --perm --models gpt2 --n-perm 20   # test rapid
"""
import argparse
import time
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from fast_ridge import PassageRidge
from features import FEATURES_DIR, load_features
from reproduce import load_brain, load_ceiling
from voxel_semantics import fdr_bh

ROOT = Path(__file__).resolve().parent.parent
OURS = ROOT / "results" / "ours"
REPRO = ROOT / "results" / "reproduction"
EVAL = ROOT / "results" / "evaluation"

PERM_MODELS = ["control", "glove", "gpt2-untrained", "bert-base-uncased", "gpt2"]
QUESTION_PAIRS = [  # (model, baza): testam daca model > baza
    ("glove", "control"), ("gpt2", "control"), ("bert-base-uncased", "control"),
    ("gpt2-untrained", "control"), ("gpt2", "glove"), ("gpt2", "gpt2-untrained"),
    ("bert-base-uncased", "gpt2"),
]
Q = 0.05


# ---------------------------------------------------------------- Date de intrare
def load_scores(recipe: str, regressor: str = "ols", split: str = "sentence") -> pd.DataFrame:
    """Brain score per participant, per strat, ca tabel lung: model, layer, participant, brain_score.

    recipe 'schrimpf' = results/reproduction/ (reproduce.py, OLS + propozitii amestecate);
    recipe 'ours'     = results/ours/<model>_<regressor>_<split>.csv (regression.py).
    """
    if recipe == "schrimpf":
        files = sorted(REPRO.glob("*_topic.csv"))
        df = pd.concat([pd.read_csv(f, dtype={"participant": str}) for f in files])
    else:
        files = sorted(OURS.glob(f"*_{regressor}_{split}.csv"))
        df = pd.concat([pd.read_csv(f, dtype={"participant": str}) for f in files])
        df = df[(df.regressor == regressor) & (df.split == split)]
    return df[(df.metric == "brain_score") & (df.roi == "all")][["model", "layer", "participant", "value"]]


def best_layers(scores: pd.DataFrame) -> dict:
    """Stratul cu brain score maxim (mediana pe participanti, ca in neural-nlp) pentru fiecare model."""
    med = scores.groupby(["model", "layer"], sort=False)["value"].median()
    return {m: med.loc[m].idxmax() for m in med.index.get_level_values(0).unique()}


# ---------------------------------------------------------------- 1. Permutari + FDR
def permute_passages(rng, experiment: np.ndarray, passage: np.ndarray) -> np.ndarray:
    """Permutare de randuri: pasajele se schimba intre ele, doar in acelasi experiment si cu
    acelasi numar de propozitii; ordinea propozitiilor din pasaj se pastreaza."""
    perm = np.arange(len(passage))
    for e in np.unique(experiment):
        by_size = {}
        for p in dict.fromkeys(passage[experiment == e]):   # ordinea primei aparitii
            by_size.setdefault(int((passage == p).sum()), []).append(p)
        for plist in by_size.values():
            for p, q in zip(plist, rng.permutation(plist)):
                perm[np.where(passage == p)[0]] = np.where(passage == q)[0]
    return perm


def permutation_pvalues(X, Y, experiment, passage, n_perm, seed=0, split="passage", log_every=25):
    """p per voxel (NaN unde voxelul nu are date) si r observat, cu Ridge (alpha per voxel prin LOO).

    Foloseste PassageRidge din fast_ridge.py: aceeasi regresie ca in regression.py, dar cu
    descompunerile dependente doar de trasaturi facute o singura data (~5x mai rapid). R-ul
    observat si cel din nula vin din aceeasi functie, deci sunt comparabile intre ele; fata
    de regression.py difera cu cel mult ~0,005 pe un voxel (float32, alpha-uri la limita).
    """
    model = PassageRidge(X, experiment, passage, split)
    r_obs = model.scores(Y)
    rng = np.random.default_rng(seed)
    exceed = np.zeros_like(r_obs)
    t0 = time.perf_counter()
    for i in range(n_perm):
        perm = permute_passages(rng, experiment, passage)
        r_null = model.scores(Y[perm])
        with np.errstate(invalid="ignore"):
            exceed += r_null >= r_obs
        if (i + 1) % log_every == 0 or i + 1 == n_perm:
            dt = time.perf_counter() - t0
            print(f"    permutarea {i + 1}/{n_perm}  ({dt:.0f} s, ~{dt / (i + 1) * (n_perm - i - 1):.0f} s ramase)",
                  flush=True)
    p = (exceed + 1) / (n_perm + 1)
    p[np.isnan(r_obs)] = np.nan
    return p, r_obs


def count_significant(p, subjects, roi, q=Q):
    """FDR-BH per participant. -> masca (n_voxeli) si tabelul numarului de voxeli per zona."""
    sig = np.zeros(len(p), bool)
    for s in np.unique(subjects):
        idx = np.where((subjects == s) & ~np.isnan(p))[0]
        sig[idx] = fdr_bh(p[idx], q)
    return sig


def run_permutations(models, n_perm, seed, force=False):
    (EVAL / "perm").mkdir(parents=True, exist_ok=True)
    layers = best_layers(load_scores("ours", "ridge", "passage"))
    Y, stim, neur = load_brain()
    ceiling = load_ceiling()
    subjects = neur["subject"].to_numpy().astype(str)
    roi = neur["roi"].to_numpy().astype(str)
    experiment = stim["experiment"].to_numpy().astype(str)
    passage = (stim["experiment"].astype(str) + "." + stim["passage_index"].astype(str)).to_numpy()

    for model in models:
        out = EVAL / "perm" / f"{model}.npz"
        layer = layers[model]
        if out.exists() and not force:
            z = np.load(out)
            if int(z["n_perm"]) == n_perm and str(z["layer"]) == layer:
                print(f"{model}: {out.name} exista deja (n_perm={n_perm}); sar peste (--force ca sa refaci)")
                continue
        sid, _, X = load_features(FEATURES_DIR / f"{model}_topic.npz")
        assert (sid == stim["stimulus_id"].to_numpy().astype(str)).all()
        print(f"\n=== {model}, stratul {layer}, {n_perm} permutari ===", flush=True)
        p, r_obs = permutation_pvalues(X[layer], Y, experiment, passage, n_perm, seed)
        np.savez_compressed(out, p=p, r=r_obs, layer=layer, n_perm=n_perm, seed=seed,
                            subject=subjects, roi=roi, ceiling=ceiling)
    return collect_significant()


def collect_significant():
    """Aduna perm/*.npz in results/evaluation/n_sig_voxels.csv (per participant si per zona)."""
    rows = []
    for f in sorted((EVAL / "perm").glob("*.npz")):
        z = np.load(f)
        p, subj, roi = z["p"], z["subject"], z["roi"]
        sig = count_significant(p, subj, roi)
        valid = ~np.isnan(p)
        for s in np.unique(subj):
            m = (subj == s) & valid
            rows.append((s, f.stem, str(z["layer"]), "all", int(sig[m].sum()), int(m.sum()), int(z["n_perm"])))
            for zone in np.unique(roi):
                mz = m & (roi == zone)
                rows.append((s, f.stem, str(z["layer"]), zone, int(sig[mz].sum()), int(mz.sum()), int(z["n_perm"])))
    df = pd.DataFrame(rows, columns=["participant", "model", "layer", "roi", "n_sig_voxels",
                                     "n_voxels", "n_perm"])
    if len(df):
        EVAL.mkdir(parents=True, exist_ok=True)
        df.to_csv(EVAL / "n_sig_voxels.csv", index=False)
    return df


# ---------------------------------------------------------------- 2. Wilcoxon
def holm(p):
    """Corectia Holm-Bonferroni (controleaza probabilitatea oricarei erori de tip I)."""
    p = np.asarray(p, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (len(p) - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj


def paired_tests(sc: pd.DataFrame, recipe: str, regressor: str, split: str) -> list:
    """Wilcoxon pereche pe participanti pentru QUESTION_PAIRS, la cel mai bun strat al fiecarui model.

    sc = tabel lung (model, layer, participant, value) cu brain score. Test exact, doua cozi;
    cu n participanti cel mai mic p posibil e 2 / 2**n (n = 10 -> 0,00195). Holm pe familia
    comparatiilor din aceeasi reteta. Stratul e ales pe aceleasi date pe care se testeaza, deci
    modelele cu 13 straturi au un avantaj fata de cele cu un singur strat (vezi limitari).
    """
    layers = best_layers(sc)
    wide = {m: sc[(sc.model == m) & (sc.layer == l)].set_index("participant")["value"]
            for m, l in layers.items()}
    recs = []
    for a, b in QUESTION_PAIRS:
        if a not in wide or b not in wide:
            continue
        common = wide[a].index.intersection(wide[b].index)
        x, y = wide[a][common].to_numpy(), wide[b][common].to_numpy()
        d = x - y
        res = wilcoxon(x, y, alternative="two-sided", method="auto")
        recs.append(dict(recipe=recipe, regressor=regressor, split=split, model=a, baseline=b,
                         layer=layers[a], baseline_layer=layers[b], n=len(common),
                         mean_model=x.mean(), mean_baseline=y.mean(), median_diff=float(np.median(d)),
                         n_model_higher=int((d > 0).sum()), statistic=float(res.statistic), p=float(res.pvalue),
                         min_possible_p=2 / 2 ** len(common)))
    for r, adj in zip(recs, holm([r["p"] for r in recs])):
        r["p_holm"] = float(adj)
    return recs


def wilcoxon_tests():
    rows = []
    for recipe, regressor, split in [("ours", "ridge", "passage"), ("ours", "ols", "passage"),
                                     ("ours", "ridge", "sentence"), ("schrimpf", "ols", "sentence")]:
        try:
            sc = load_scores(recipe, regressor, split)
        except ValueError:      # niciun fisier
            continue
        rows += paired_tests(sc, recipe, regressor, split)
    df = pd.DataFrame(rows)
    EVAL.mkdir(parents=True, exist_ok=True)
    df.to_csv(EVAL / "wilcoxon.csv", index=False)
    return df


# ---------------------------------------------------------------- 3. Scor pe zone
def roi_scores():
    """Mediana lui r pe zona, per participant si strat, din r per voxel (results/ours/voxels).

    brain_score = median_r / plafonul global 0,3186 (plafonul din neural-nlp e unul singur,
    nu pe zone), deci scorurile pe zone nu sunt limitate la 1 si nu se compara cu plafoane de zona.
    """
    ceiling = load_ceiling()
    rows = []
    for f in sorted((OURS / "voxels").glob("*.npz")):
        model, regressor, split = f.stem.rsplit("_", 2)
        z = np.load(f)
        subj, roi = z["subject"].astype(str), z["roi"].astype(str)
        for li, layer in enumerate(z["layers"]):
            r = z["r"][li]
            for s in np.unique(subj):
                for zone in np.unique(roi):
                    m = (subj == s) & (roi == zone)
                    med = float(np.nanmedian(r[m]))
                    rows.append((s, model, regressor, split, str(layer), zone, "median_r", med))
                    rows.append((s, model, regressor, split, str(layer), zone, "brain_score", med / ceiling))
    df = pd.DataFrame(rows, columns=["participant", "model", "regressor", "split", "layer", "roi",
                                     "metric", "value"])
    EVAL.mkdir(parents=True, exist_ok=True)
    df.to_csv(EVAL / "roi_scores.csv", index=False)
    return df


# ---------------------------------------------------------------- Autotest
def selftest(n_perm=100, seed=0):
    """Verifica testul de permutare pe doua cazuri cunoscute:
      - trasaturi de ZGOMOT: nu trebuie sa iasa voxeli semnificativi, iar ~5% din p trebuie sa fie < 0,05;
      - trasaturi care CONTIN semnal (20 de voxeli ai participantului 018): trebuie sa iasa multi.
    """
    Y, stim, neur = load_brain()
    subjects = neur["subject"].to_numpy().astype(str)
    experiment = stim["experiment"].to_numpy().astype(str)
    passage = (stim["experiment"].astype(str) + "." + stim["passage_index"].astype(str)).to_numpy()
    rng = np.random.default_rng(seed)
    cases = {"zgomot": rng.normal(size=(len(stim), 50))}
    cols = np.where((subjects == "018") & ~np.isnan(Y).any(0))[0][:20]
    cases["semnal"] = np.nan_to_num(Y[:, cols])
    for name, X in cases.items():
        p, r = permutation_pvalues(X, Y, experiment, passage, n_perm, seed, log_every=50)
        sig = count_significant(p, subjects, None)
        valid = ~np.isnan(p)
        print(f"[{name}] p<0.05: {np.mean(p[valid] < .05):.1%} din voxeli (zgomot: asteptat ~5%) | "
              f"voxeli semnificativi dupa FDR: {int(sig.sum())} din {int(valid.sum())}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--perm", action="store_true", help="permutari pe pasaje + FDR (lent)")
    ap.add_argument("--n-perm", type=int, default=200, help="numar de permutari (minimum 200 in plan)")
    ap.add_argument("--models", nargs="*", default=PERM_MODELS)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--wilcoxon", action="store_true")
    ap.add_argument("--roi", action="store_true")
    ap.add_argument("--selftest", action="store_true", help="testul de permutare pe zgomot si pe semnal cunoscut")
    args = ap.parse_args()
    if args.selftest:
        selftest(args.n_perm if args.n_perm != 200 else 100)
    if args.wilcoxon:
        print(wilcoxon_tests().to_string())
    if args.roi:
        df = roi_scores()
        print(f"roi_scores.csv: {len(df)} randuri")
    if args.perm:
        print(run_permutations(args.models, args.n_perm, args.seed, args.force)
              .query("roi == 'all'").to_string())
