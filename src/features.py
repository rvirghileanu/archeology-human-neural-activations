"""
Trasaturile modelelor pentru cele 627 de propozitii Pereira2018, dupa reteta din neural-nlp
(Schrimpf et al. 2021, https://github.com/mschrimpf/neural-nlp, commit 6e1a989).

Ce reproducem din neural-nlp (neural_nlp/models/implementations.py si benchmarks/neural.py):
  - Context: propozitiile sunt date modelului una dupa alta in cadrul unei "povesti"
    (`listen_to(..., reset_column='story')`). In Pereira2018, story = experiment + tema
    (48 de povesti), in ordinea stimulus_num. README-ul neural-nlp recunoaste ca asta nu
    e ordinea in care au citit participantii (pasajele erau in ordine aleatoare), dar ca
    rezultatele raman practic aceleasi. Variante: --context passage | none.
  - Fiecare propozitie e tokenizata separat, iar tokenii se concateneaza (fara spatiu intre
    propozitii, exact ca in `_PytorchTransformerWrapper.ModelContainer.__call__`).
  - Vectorul unei propozitii = starea ULTIMULUI token al ultimului cuvant (`word_last`),
    calculata cu tot contextul anterior, maximum 512 tokeni (511 + [CLS] pentru BERT).
    neural-nlp foloseste word_last pentru TOATE transformerele, inclusiv BERT.
  - BERT primeste [CLS] la inceputul povestii; [SEP] de la final e ignorat la aliniere.
  - Straturi: GPT-2 'drop' (embedding) + iesirile blocurilor encoder.h.0..11 (inainte de
    ln_f); BERT 'embedding' + encoder.layer.0..11.output. 13 straturi pentru fiecare.
  - Model neantrenat: aceeasi arhitectura, greutati initializate aleator (seed fix).

Modele fara context (tot dupa neural-nlp):
  - glove: glove.840B.300d (data/raw/glove/glove.840B.300d.zip), cuvinte = sentence.split()
    fara lowercase, vectorul zero pentru cuvintele lipsa, media pe cuvinte; strat 'projection'.
  - sentence-length: numarul de cuvinte, len(sentence.split(' ')).
  - control (al nostru): lungimea si pozitia propozitiei in pasaj (Feghhi et al. 2024).
  'word-position' din neural-nlp lucreaza doar la nivel de cuvant, nu se aplica pe Pereira2018.

Rulare:
  python src/features.py --model gpt2
  python src/features.py --model gpt2-untrained
  python src/features.py --model bert-base-uncased
  python src/features.py --model glove            # dupa descarcarea arhivei GloVe
  python src/features.py --model sentence-length
  python src/features.py --model control
Iesire: data/features/<model>_<context>.npz cu stimulus_id, layers si X_<i> (627 x d).
"""
import argparse
from pathlib import Path

import numpy as np

from voxel_semantics import download_pereira

ROOT = Path(__file__).resolve().parent.parent
FEATURES_DIR = ROOT / "data" / "features"
MAX_TOKENS = 512


def load_stimuli():
    """Tabelul celor 627 de propozitii, in ordinea de citire (experiment, stimulus_num)."""
    from brainscore_core.supported_data_standards.brainio.assemblies import (
        AssemblyLoader, NeuroidAssembly)
    a = AssemblyLoader(cls=NeuroidAssembly, file_path=str(download_pereira())).load()
    stim = a.indexes["presentation"].to_frame(index=False)
    stim = stim.sort_values(["experiment", "stimulus_num"]).reset_index(drop=True)
    stim["passage"] = stim["experiment"].astype(str) + "." + stim["passage_index"].astype(str)
    return stim[["stimulus_id", "experiment", "stimulus_num", "story", "passage",
                 "passage_category", "sentence"]]


def context_groups(stim, context):
    if context == "topic":      # ca in Schrimpf et al. 2021
        return stim["story"].astype(str).to_numpy()
    if context == "passage":    # ca in Brain-Score Language / prezentarea reala
        return stim["passage"].to_numpy()
    if context == "none":
        return stim["stimulus_id"].astype(str).to_numpy()
    raise ValueError(context)


def load_model(name, seed=0, init="legacy"):
    """Model antrenat sau, pentru '<nume>-untrained', aceeasi arhitectura cu greutati aleatoare.

    init='legacy' reproduce initializarea din transformers 2.3.0 (versiunea din neural-nlp):
    toate greutatile ~ N(0, 0.02). Versiunile noi (>= 4.x) micsoreaza in plus greutatile
    c_proj ale GPT-2 cu 1/sqrt(2 * n_layer), ceea ce schimba mult scorul modelului neantrenat.
    """
    import torch
    from transformers import AutoConfig, AutoModel, AutoTokenizer
    base = name.replace("-untrained", "")
    tok = AutoTokenizer.from_pretrained(base)
    if name.endswith("-untrained"):
        torch.manual_seed(seed)
        config = AutoConfig.from_pretrained(base)
        model = AutoModel.from_config(config)
        if init == "legacy":
            with torch.no_grad():
                for n, p in model.named_parameters():
                    if n.endswith("c_proj.weight"):
                        p.normal_(mean=0.0, std=config.initializer_range)
    else:
        model = AutoModel.from_pretrained(base)
    return tok, model.eval()


def layer_recorder(model):
    """Inregistreaza iesirile straturilor cu numele din neural-nlp."""
    store, hooks = {}, []

    def keep(name):
        def hook(_module, _inp, out):
            store[name] = (out[0] if isinstance(out, tuple) else out).detach()
        return hook

    if hasattr(model, "h"):                       # GPT-2
        named = [("drop", model.drop)] + [(f"encoder.h.{i}", b) for i, b in enumerate(model.h)]
    else:                                          # BERT
        named = [("embedding", model.embeddings)] + [
            (f"encoder.layer.{i}.output", l.output) for i, l in enumerate(model.encoder.layer)]
    for n, m in named:
        hooks.append(m.register_forward_hook(keep(n)))
    return [n for n, _ in named], store, hooks


def extract(name, context="topic", seed=0, init="legacy", tag=""):
    import torch
    stim = load_stimuli()
    tok, model = load_model(name, seed=seed, init=init)
    layers, store, hooks = layer_recorder(model)
    is_bert = tok.cls_token is not None
    feats = {l: np.zeros((len(stim), model.config.hidden_size), np.float32) for l in layers}

    groups = context_groups(stim, context)
    for g in dict.fromkeys(groups):                # ordinea primei aparitii
        rows = np.where(groups == g)[0]
        ids, ends = [], []
        for r in rows:                             # fiecare propozitie tokenizata separat
            ids += tok.convert_tokens_to_ids(tok.tokenize(stim.at[r, "sentence"]))
            ends.append(len(ids) - 1)              # ultimul token al propozitiei
        prefix = [tok.cls_token_id] if is_bert else []
        limit = MAX_TOKENS - len(prefix)
        # GPT-2 e cauzal: o singura trecere da aceleasi stari ca trecerile cuvant cu cuvant,
        # cat timp povestea incape in fereastra. BERT vede in ambele directii, deci fiecare
        # propozitie primeste propria trecere, doar cu contextul anterior (ca in neural-nlp).
        if not is_bert and len(ids) <= limit:
            with torch.no_grad():
                model(torch.tensor([ids]))
            for r, e in zip(rows, ends):
                for l in layers:
                    feats[l][r] = store[l][0, e].numpy()
        else:
            for r, e in zip(rows, ends):
                ctx = prefix + ids[max(0, e - limit + 1):e + 1]
                with torch.no_grad():
                    model(torch.tensor([ctx]))
                for l in layers:
                    feats[l][r] = store[l][0, -1].numpy()
    for h in hooks:
        h.remove()
    return save_features(f"{name}{tag}", context, stim, feats)


def save_features(name, context, stim, feats):
    """feats = dict strat -> matrice (627 x d), in ordinea din load_stimuli()."""
    FEATURES_DIR.mkdir(parents=True, exist_ok=True)
    out = FEATURES_DIR / f"{name}_{context}.npz"
    layers = list(feats)
    np.savez_compressed(out, stimulus_id=stim["stimulus_id"].to_numpy().astype("U"),
                        layers=np.array(layers, dtype="U"),
                        **{f"X_{i}": np.asarray(feats[l], np.float32) for i, l in enumerate(layers)})
    d = feats[layers[0]].shape[1]
    print(f"Scris {out}: {len(stim)} propozitii x {len(layers)} straturi x {d}")
    return out


# ---------------------------------------------------------------- GloVe si controalele
GLOVE_ZIP = ROOT / "data" / "raw" / "glove" / "glove.840B.300d.zip"


def glove_vectors(words, path=GLOVE_ZIP, dim=300):
    """Citeste din arhiva doar vectorii cuvintelor cerute, fara sa dezarhiveze 5,6 GB.

    La cuvintele care apar de doua ori in fisier se pastreaza prima aparitie, ca la gensim
    (folosit de neural-nlp prin KeyedVectors).
    """
    import io
    import zipfile
    need, vecs = set(words), {}
    with zipfile.ZipFile(path) as z:
        with z.open(z.namelist()[0]) as f:
            for line in io.TextIOWrapper(f, encoding="utf-8", errors="replace"):
                word = line.split(" ", 1)[0]
                if word in need and word not in vecs:
                    parts = line.rstrip().split(" ")
                    if len(parts) == dim + 1:
                        vecs[word] = np.asarray(parts[1:], dtype=np.float32)
    return vecs


def glove_features(stim, path=GLOVE_ZIP):
    """Ca Glove / KeyedVectorModel din neural-nlp: sentence.split() (fara lowercase),
    vectorul zero pentru cuvintele lipsa (intra in medie), media pe cuvinte."""
    sentences = stim["sentence"].tolist()
    words = [s.split() for s in sentences]
    vecs = glove_vectors({w for ws in words for w in ws}, path)
    zero = np.zeros(300, np.float32)
    X = np.stack([np.mean([vecs.get(w, zero) for w in ws], 0) for ws in words])
    n_words = sum(len(ws) for ws in words)
    n_oov = sum(w not in vecs for ws in words for w in ws)
    print(f"GloVe: {n_oov} din {n_words} cuvinte lipsesc din vocabular ({n_oov / n_words:.1%}), "
          f"{len({w for ws in words for w in ws} - set(vecs))} cuvinte distincte")
    return {"projection": X}


def sentence_length_features(stim):
    """Ca SentenceLength din neural-nlp: numarul de cuvinte, len(sentence.split(' '))."""
    return {"sentence-length": np.array([[len(s.split(" "))] for s in stim["sentence"]], float)}


def control_features_table(stim):
    """Varianta noastra: lungimea propozitiei si pozitia ei in pasaj (Feghhi et al. 2024)."""
    from voxel_semantics import control_features
    return {"length+position": control_features(stim["sentence"].tolist(), stim["passage"].to_numpy())}


STATIC_MODELS = {"glove": glove_features, "sentence-length": sentence_length_features,
                 "control": control_features_table}


def extract_static(name, context="topic"):
    """Modelele fara context: sufixul _<context> se pastreaza doar ca fisierele sa arate la fel."""
    stim = load_stimuli()
    return save_features(name, context, stim, STATIC_MODELS[name](stim))


def load_features(path):
    """-> (stimulus_id, lista de straturi, dict strat -> matrice 627 x d)."""
    z = np.load(path)
    layers = list(z["layers"])
    return z["stimulus_id"], layers, {l: z[f"X_{i}"] for i, l in enumerate(layers)}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True,
                    help="gpt2 | gpt2-untrained | bert-base-uncased | bert-base-uncased-untrained | "
                         "glove | sentence-length | control")
    ap.add_argument("--context", default="topic", choices=["topic", "passage", "none"])
    ap.add_argument("--seed", type=int, default=0, help="seed pentru modelele neantrenate")
    ap.add_argument("--init", default="legacy", choices=["legacy", "modern"],
                    help="initializarea modelelor neantrenate (legacy = ca in neural-nlp)")
    ap.add_argument("--tag", default="", help="sufix in numele fisierului, ex. -seed1")
    args = ap.parse_args()
    if args.model in STATIC_MODELS:
        extract_static(args.model, args.context)
    else:
        extract(args.model, args.context, args.seed, args.init, args.tag)
