"""
Selectivitate semantica per voxel pe Pereira2018, cu GPT-2 vs. trasaturi de control.

Pasii (corespund documentului de propunere):
  0. Incarcam datele Pereira2018 (propozitii, pasaje, teme, voxeli, zone).
  1. Extragem trasaturi: GPT-2 (pe straturi), GloVe, control (lungime + pozitie).
  2. Ridge per voxel, cu validare incrucisata pe PASAJE intregi -> r per voxel + ponderile W.
  3. Semnificatie: test de permutare pe pasaje + corectie FDR.
  4. Semantica: profil pe teme, cuvinte de top per voxel, axe semantice (PCA pe W).
  5. LLM-ul: comparatie GPT-2 vs. GloVe vs. control + varianta unica explicata de GPT-2.

Rulare pe date simulate (fara descarcari):   python voxel_semantics.py --demo
Verificarea datelor reale (descarca Pereira2018 in data/raw/):  python voxel_semantics.py --data-summary
Rulare pe date reale: completeaza extragerea trasaturilor (gpt2_features()/glove_features()).
"""
import argparse
import hashlib
import urllib.request
from pathlib import Path

import numpy as np
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

ALPHAS = np.logspace(-1, 5, 13)


# ---------------------------------------------------------------- 0. Date
PEREIRA_URL = ("https://brainscore-storage.s3.amazonaws.com/brainscore-language/"
               "assy_Pereira2018_language.nc")
PEREIRA_SHA1 = "f8434b4022f5b2c862f0ff2854d5b3f5f2a7fb96"  # acelasi ca in brainscore_language
PEREIRA_PATH = Path(__file__).resolve().parent.parent / "data" / "raw" / "assy_Pereira2018_language.nc"


def download_pereira(path=PEREIRA_PATH):
    """Descarca Pereira2018 (35,6 MB) in data/raw/, daca nu exista deja, si verifica SHA1.

    Nu folosim brainscore_language.load_dataset(): in versiunea 2.3.1 cererea prin boto
    esueaza (404 / NoCredentials), desi fisierul e public pe HTTP.
    """
    path = Path(path)
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        print(f"Descarc {PEREIRA_URL} ...")
        urllib.request.urlretrieve(PEREIRA_URL, path)
    sha1 = hashlib.sha1(path.read_bytes()).hexdigest()
    if sha1 != PEREIRA_SHA1:
        raise ValueError(f"SHA1 gresit pentru {path} ({sha1}); sterge fisierul si reia descarcarea.")
    return path


def load_pereira(path=PEREIRA_PATH):
    """Incarca Pereira2018 (Exp. 2 si 3, 627 de propozitii, 10 participanti).

    Returneaza un dict per participant:
      {subject: dict(sentences, passage, topic, experiment, Y (n_prop x n_voxeli), roi,
                     n_vox_dropped)}

    - passage = experiment + passage_index (168 de pasaje). NU passage_label: in Exp. 3
      passage_label e numele temei si acopera cate 3 pasaje.
    - Propozitiile sunt sortate in ordinea de citire (experiment, stimulus_num), deci
      pozitia in pasaj din control_features() e corecta.
    - Fiecare participant pastreaza doar propozitiile pe care le-a vazut (627, 384 sau 243)
      si doar voxelii fara valori lipsa in acele propozitii.
    """
    from brainscore_core.supported_data_standards.brainio.assemblies import (
        AssemblyLoader, NeuroidAssembly)
    assembly = AssemblyLoader(cls=NeuroidAssembly, file_path=str(download_pereira(path))).load()

    stim = assembly.indexes["presentation"].to_frame(index=False)
    order = stim.sort_values(["experiment", "stimulus_num"]).index.to_numpy()
    stim = stim.loc[order].reset_index(drop=True)
    values = assembly.values[order]
    passage = (stim["experiment"].astype(str) + "." + stim["passage_index"].astype(str)).to_numpy()

    neur = assembly.indexes["neuroid"].to_frame(index=False)
    out = {}
    for subj in sorted(neur["subject"].astype(str).unique()):
        cols = (neur["subject"].astype(str) == subj).to_numpy()
        Y = values[:, cols].astype(float)
        seen = ~np.isnan(Y).all(1)
        Y = Y[seen]
        # Cativa voxeli (0-42 din ~1.358) nu au date intr-unul dintre experimente:
        # ii eliminam, ca regresia sa nu primeasca NaN.
        vox_ok = ~np.isnan(Y).any(0)
        Y = Y[:, vox_ok]
        out[subj] = dict(
            sentences=list(stim["sentence"][seen]),
            passage=passage[seen],
            topic=stim["passage_category"].to_numpy()[seen].astype(str),
            experiment=stim["experiment"].to_numpy()[seen].astype(str),
            Y=Y,
            roi=neur["roi"].to_numpy()[cols].astype(str)[vox_ok],
            n_vox_dropped=int((~vox_ok).sum()),
        )
    return out


def summarize_pereira(data):
    """Rezumatul datelor reale: punctul de plecare pentru EDA."""
    print(f"{len(data)} participanti")
    for subj, d in data.items():
        exps = sorted(set(d["experiment"]))
        print(f"  {subj}: {d['Y'].shape[0]} propozitii x {d['Y'].shape[1]} voxeli, "
              f"{len(set(d['passage']))} pasaje, {len(set(d['topic']))} teme, experimente {exps}, "
              f"{d['n_vox_dropped']} voxeli eliminati (NaN)")
    d = max(data.values(), key=lambda d: d["Y"].shape[0])
    rois, counts = np.unique(d["roi"], return_counts=True)
    print("Zone (primul participant cu toate propozitiile):", dict(zip(rois, counts.tolist())))
    print("Exemplu:", d["sentences"][0], "| pasaj", d["passage"][0], "| tema", d["topic"][0])


def make_demo_data(seed=0, n_vox=300, d_gpt=64, d_glove=32):
    """Date simulate cu structura lui Pereira2018: 627 de propozitii, 168 de pasaje, 24 de teme."""
    rng = np.random.default_rng(seed)
    sizes = [4] * 96 + [4] * 27 + [3] * 45          # 384 + 243 = 627 de propozitii, 168 de pasaje
    passage = np.repeat(np.arange(len(sizes)), sizes)
    topic = (passage % 24)
    position = np.concatenate([np.arange(s) for s in sizes])
    n = len(passage)
    topic_vec = rng.normal(size=(24, d_gpt))
    gpt = topic_vec[topic] + 0.8 * rng.normal(size=(n, d_gpt))      # GPT-2 "stie" tema
    glove = gpt[:, :d_glove] * 0.6 + rng.normal(size=(n, d_glove))  # GloVe stie mai putin
    length = rng.integers(5, 21, size=n).astype(float)
    W_true = rng.normal(size=(d_gpt, n_vox)) * (rng.random(n_vox) < 0.6)  # 60% voxeli semantici
    Y = gpt @ W_true / np.sqrt(d_gpt) + 0.3 * (length[:, None] - 12) / 4 + 1.2 * rng.normal(size=(n, n_vox))
    roi = rng.choice(["IFG", "MFG", "AntTemp", "PostTemp", "AngG"], size=n_vox)
    vocab = [f"cuvant_{i}" for i in range(500)]
    vocab_gpt = topic_vec[rng.integers(0, 24, 500)] + 0.5 * rng.normal(size=(500, d_gpt))
    data = {"S01": dict(sentences=None, passage=passage, topic=topic, Y=Y, roi=roi)}
    feats = {"gpt2": gpt, "glove": glove,
             "control": np.column_stack([length, position])}
    return data, feats, (vocab, vocab_gpt)


# ---------------------------------------------------------------- 1. Trasaturi
def gpt2_features(sentences, layer, model_name="gpt2", pool="last"):
    """Activari GPT-2 dintr-un strat: ultimul token (ca in articol) sau media tokenilor."""
    import torch
    from transformers import AutoTokenizer, AutoModel
    tok = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name, output_hidden_states=True).eval()
    feats = []
    with torch.no_grad():
        for s in sentences:
            ids = tok(s, return_tensors="pt")
            h = model(**ids).hidden_states[layer][0]        # (n_tokeni, d)
            feats.append((h[-1] if pool == "last" else h.mean(0)).numpy())
    return np.stack(feats)
    # Nota: in articol, propozitiile sunt date in contextul pasajului (propozitiile
    # anterioare). Pentru fidelitate, concateneaza pasajul si ia tokenul final al propozitiei.


def glove_features(sentences, glove):
    """Media vectorilor GloVe ai cuvintelor; glove = dict cuvant -> vector."""
    d = len(next(iter(glove.values())))
    out = []
    for s in sentences:
        vs = [glove[w] for w in s.lower().replace(".", "").split() if w in glove]
        out.append(np.mean(vs, 0) if vs else np.zeros(d))
    return np.stack(out)


def control_features(sentences, passage):
    """Lungimea propozitiei (in cuvinte) si pozitia ei in pasaj."""
    length = np.array([len(s.split()) for s in sentences], float)
    position = np.zeros(len(passage))
    for p in np.unique(passage):
        idx = np.where(passage == p)[0]
        position[idx] = np.arange(len(idx))
    return np.column_stack([length, position])


# ---------------------------------------------------------------- 2. Ridge per voxel
def fit_voxelwise(X, Y, groups, n_splits=5):
    """r per voxel din predictii in afara fold-ului; fold-urile tin pasajele intregi impreuna."""
    pred = np.zeros_like(Y)
    for tr, te in GroupKFold(n_splits=n_splits).split(X, Y, groups):
        m = make_pipeline(StandardScaler(), RidgeCV(alphas=ALPHAS, alpha_per_target=True))
        pred[te] = m.fit(X[tr], Y[tr]).predict(X[te])
    r = pearson_cols(pred, Y)
    full = make_pipeline(StandardScaler(), RidgeCV(alphas=ALPHAS, alpha_per_target=True)).fit(X, Y)
    W = full[-1].coef_.T            # (n_trasaturi, n_voxeli), pe trasaturi standardizate
    return r, W, full


def pearson_cols(A, B):
    A = A - A.mean(0); B = B - B.mean(0)
    return (A * B).sum(0) / np.sqrt((A ** 2).sum(0) * (B ** 2).sum(0) + 1e-12)


# ---------------------------------------------------------------- 3. Semnificatie
def permutation_test(X, Y, groups, r_obs, n_perm=200, seed=0):
    """Amestecam PASAJE intregi (doar intre pasaje de aceeasi lungime), nu propozitii."""
    rng = np.random.default_rng(seed)
    ps = np.unique(groups)
    rows = {p: np.where(groups == p)[0] for p in ps}
    by_size = {}
    for p in ps:
        by_size.setdefault(len(rows[p]), []).append(p)
    exceed = np.zeros(Y.shape[1])
    for _ in range(n_perm):
        perm = np.empty(len(groups), int)
        for size, plist in by_size.items():
            shuffled = rng.permutation(plist)
            for p, q in zip(plist, shuffled):
                perm[rows[p]] = rows[q]
        r_null, _, _ = fit_voxelwise(X, Y[perm], groups)
        exceed += r_null >= r_obs
    return (exceed + 1) / (n_perm + 1)


def fdr_bh(p, q=0.05):
    """Benjamini-Hochberg: masca voxelilor semnificativi."""
    n = len(p); order = np.argsort(p)
    thresh = q * np.arange(1, n + 1) / n
    passed = p[order] <= thresh
    k = np.max(np.where(passed)[0]) + 1 if passed.any() else 0
    mask = np.zeros(n, bool); mask[order[:k]] = True
    return mask


# ---------------------------------------------------------------- 4. Semantica
def topic_profile(Y, topic):
    """Raspunsul mediu al fiecarui voxel la fiecare tema -> (n_teme, n_voxeli)."""
    topics = np.unique(topic)
    Yz = (Y - Y.mean(0)) / (Y.std(0) + 1e-12)
    return topics, np.stack([Yz[topic == t].mean(0) for t in topics])


def top_words(model, vocab, vocab_feats, voxels, k=10):
    """Raspunsul prezis al fiecarui voxel la fiecare cuvant din vocabular; top k.

    Atentie: GPT-2 vede de obicei propozitii, nu cuvinte izolate. Da cuvintele intr-un
    sablon scurt ("Am citit despre {cuvant}.") si extrage tokenul final, ca stimulii.
    """
    pred = model.predict(vocab_feats)                # (n_cuvinte, n_voxeli)
    return {v: [vocab[i] for i in np.argsort(-pred[:, v])[:k]] for v in voxels}


def semantic_axes(W_sig, vocab, vocab_feats, scaler, n_pc=4, k=8):
    """PCA pe ponderile voxelilor semnificativi -> axe semantice + cuvintele de la capete."""
    pca = PCA(n_components=n_pc).fit(W_sig.T)          # voxeli = observatii
    proj = scaler.transform(vocab_feats) @ pca.components_.T
    axes = []
    for j in range(n_pc):
        o = np.argsort(proj[:, j])
        axes.append(dict(var=pca.explained_variance_ratio_[j],
                         plus=[vocab[i] for i in o[-k:][::-1]],
                         minus=[vocab[i] for i in o[:k]]))
    return axes


# ---------------------------------------------------------------- 5. Comparatia cu LLM-ul
def compare_features(feats, Y, groups):
    """r per voxel pentru fiecare set de trasaturi + varianta unica a GPT-2."""
    res = {name: fit_voxelwise(X, Y, groups)[0] for name, X in feats.items()}
    base = np.hstack([feats["glove"], feats["control"]])
    full = np.hstack([feats["gpt2"], base])
    r_base = fit_voxelwise(base, Y, groups)[0]
    r_full = fit_voxelwise(full, Y, groups)[0]
    res["unic_gpt2"] = np.sign(r_full) * r_full ** 2 - np.sign(r_base) * r_base ** 2
    return res


def by_roi(values, roi):
    return {str(z): float(np.median(values[roi == z])) for z in np.unique(roi)}


# ---------------------------------------------------------------- Rulare
def run(data, feats, vocab_info, n_perm):
    for subj, d in data.items():
        Y, groups = d["Y"], d["passage"]
        print(f"\n=== Participant {subj}: {Y.shape[0]} propozitii x {Y.shape[1]} voxeli ===")

        r, W, model = fit_voxelwise(feats["gpt2"], Y, groups)
        print("Pas 2  r median (GPT-2):", round(float(np.median(r)), 3))
        print("       r median pe zone:", {k: round(v, 3) for k, v in by_roi(r, d["roi"]).items()})

        # Cu n permutari, cel mai mic p posibil e 1/(n+1); pentru FDR pe mii de voxeli
        # folositi cel putin cateva sute de permutari.
        p = permutation_test(feats["gpt2"], Y, groups, r, n_perm=n_perm)
        sig = fdr_bh(p)
        print(f"Pas 3  voxeli semnificativi dupa FDR: {sig.sum()} din {len(sig)}")

        topics, prof = topic_profile(Y, d["topic"])
        pref = topics[np.argmax(prof, 0)]
        print("Pas 4a tema preferata, primii 5 voxeli semnificativi:", [str(t) for t in pref[sig][:5]])

        if vocab_info is not None and sig.any():
            vocab, vocab_feats = vocab_info
            best = np.where(sig)[0][np.argsort(-r[sig])[:3]]
            for v, words in top_words(model, vocab, vocab_feats, best, k=6).items():
                print(f"Pas 4b voxel {v} (r={r[v]:.2f}, {d['roi'][v]}):", words)
            if sig.sum() > 10:
                for j, ax in enumerate(semantic_axes(W[:, sig], vocab, vocab_feats, model[0])):
                    print(f"Pas 4c axa {j+1} ({ax['var']:.0%}): + {ax['plus'][:4]}  - {ax['minus'][:4]}")

        cmp = compare_features(feats, Y, groups)
        print("Pas 5  r median:", {k: round(float(np.median(v)), 3) for k, v in cmp.items() if k != "unic_gpt2"})
        print("       varianta unica GPT-2 (mediana pe voxelii semnificativi):",
              round(float(np.median(cmp["unic_gpt2"][sig])) if sig.any() else float("nan"), 3))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--demo", action="store_true", help="ruleaza pe date simulate")
    ap.add_argument("--perm", type=int, default=100, help="numar de permutari")
    ap.add_argument("--data-summary", action="store_true",
                    help="descarca Pereira2018 (daca lipseste) si afiseaza structura datelor")
    args = ap.parse_args()
    if args.data_summary:
        summarize_pereira(load_pereira())
    elif args.demo:
        data, feats, vocab_info = make_demo_data()
        run(data, feats, vocab_info, args.perm)
    else:
        data = load_pereira()
        # Pentru fiecare participant: feats = {"gpt2": gpt2_features(...), "glove": ..., "control": ...}
        # si vocab_info = (lista_cuvinte, gpt2_features(sabloane_cuvinte, acelasi_strat)).
        raise SystemExit("Completeaza extragerea trasaturilor pentru datele reale (vezi comentariile).")
