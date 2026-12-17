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

Rulare:
  python src/features.py --model gpt2
  python src/features.py --model gpt2-untrained
  python src/features.py --model bert-base-uncased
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

    FEATURES_DIR.mkdir(parents=True, exist_ok=True)
    out = FEATURES_DIR / f"{name}{tag}_{context}.npz"
    np.savez_compressed(out, stimulus_id=stim["stimulus_id"].to_numpy().astype("U"),
                        layers=np.array(layers, dtype="U"), **{f"X_{i}": feats[l] for i, l in enumerate(layers)})
    print(f"Scris {out}: {len(stim)} propozitii x {len(layers)} straturi x {model.config.hidden_size}")
    return out


def load_features(path):
    """-> (stimulus_id, lista de straturi, dict strat -> matrice 627 x d)."""
    z = np.load(path)
    layers = list(z["layers"])
    return z["stimulus_id"], layers, {l: z[f"X_{i}"] for i, l in enumerate(layers)}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True,
                    help="gpt2 | gpt2-untrained | bert-base-uncased | bert-base-uncased-untrained")
    ap.add_argument("--context", default="topic", choices=["topic", "passage", "none"])
    ap.add_argument("--seed", type=int, default=0, help="seed pentru modelele neantrenate")
    ap.add_argument("--init", default="legacy", choices=["legacy", "modern"],
                    help="initializarea modelelor neantrenate (legacy = ca in neural-nlp)")
    ap.add_argument("--tag", default="", help="sufix in numele fisierului, ex. -seed1")
    args = ap.parse_args()
    extract(args.model, args.context, args.seed, args.init, args.tag)
