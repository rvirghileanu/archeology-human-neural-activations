# Statistici și grafice: ce s-a făcut și cum se citește

**Partea Robertei din `docs/PLAN_ECHIPA.md`** (punctele 3 și 4: statistica, tabelele, figurile) și completarea părților ei din raportul LaTeX.
Document scris pe 18 decembrie 2026. Tot ce e aici poate fi refăcut cu comenzile din secțiunea 6.

---

## 1. Pe scurt

- **Au terminat colegele ce trebuia ca să pot începe?** Da. Erika are codul (`regression.py`), cele 12 rezultate ale designului 2 × 2 pentru GPT-2, BERT și GPT-2 neantrenat, notebook-ul de date și secțiunile ei. Maria are GloVe, controalele, reproducerea și, după ultimul pull request (#5), și rezultatele 2 × 2 pentru GloVe, control și sentence-length. Detalii în secțiunea 2.
- **Ce am implementat:** `src/evaluation.py` (permutări + FDR, Wilcoxon, scor pe zone), `src/fast_ridge.py` (variantă rapidă a regresiei Ridge, necesară pentru permutări), `src/results.py` rescris (adună `results/scores.csv`, face 4 tabele și 4 figuri).
- **Ce n-am făcut:** niciun commit, niciun push. Comenzile pentru tine sunt în secțiunea 8. Nicio comandă nu conține „Co-Authored-By”.

---

## 2. Verificarea taskurilor Erikăi și Mariei

Am verificat în `docs/PLAN_ECHIPA.md`, în codul de pe `main` (după PR #4 și #5) și în `results/`.

| Persoană | Task | Stare |
| --- | --- | --- |
| Erika | `src/regression.py` cu `--regressor` și `--split` | Făcut. Verificat de mine pe GPT-2: OLS + propoziții dă aceleași scoruri ca `reproduce.py` (diferențe sub 0,01 pe straturi; excepție stratul `drop`, unde OLS e nedeterminat: 768 trăsături pentru ~300 de propoziții) |
| Erika | designul 2 × 2 pentru GPT-2, BERT, GPT-2 neantrenat, cu `r` per voxel | Făcut: 12 fișiere `.csv` și 12 `.npz` în `results/ours/` |
| Erika | timpul de rulare | Făcut (`results/ours/timing.csv`) |
| Erika | notebook EDA, secțiunile de date și regresie | Făcut |
| Maria | GloVe, control, sentence-length, reproducerea | Făcut (în `results/reproduction/`) |
| Maria | „Rulezi și condiția Erikăi pe GloVe și control” | **Făcut abia în pull request-ul #5** (în sesiunea mea l-am rulat și eu în paralel; rezultatele sunt aceleași până la 0,002, deci am păstrat versiunea Mariei) |
| Maria | textul din raport (introducere, secțiunea Models) | Făcut în PR #5 |
| Erika, Maria | căsuțele `[ ]` din `PLAN_ECHIPA.md` | Rămase nebifate, deși munca e făcută. Nu le-am modificat |

**Concluzie:** dependențele mele erau îndeplinite, deci am implementat totul.

---

## 3. Ce am rulat local (transparență)

Statistica are nevoie de trăsăturile modelelor (`data/features/`, care nu intră în git). Am rulat comenzile din `PLAN_ECHIPA.md`, cu acordul tău:

- descărcat de pe huggingface.co: `gpt2` (~550 MB), `bert-base-uncased` (~440 MB), arhiva GloVe `glove.840B.300d.zip` (2,18 GB, în `data/raw/glove/`);
- `python src/features.py` pentru `control`, `sentence-length`, `gpt2`, `gpt2-untrained` (seed 0), `bert-base-uncased`, `glove`;
- `python src/regression.py --all` pentru control, sentence-length și GloVe (rezultatele le-am pus deoparte, pentru că Maria le publicase deja pe `main`).

Nimic din `data/` nu se commitează (e în `.gitignore`).

---

## 4. Ce face fiecare fișier

| Fișier | Ce face |
| --- | --- |
| `src/evaluation.py` | **Voxeli semnificativi** (`--perm`), **Wilcoxon** (`--wilcoxon`), **scor pe zone** (`--roi`), **autotest** al permutărilor (`--selftest`) |
| `src/fast_ridge.py` | Aceeași regresie Ridge ca în `regression.py`, calculată de ~5 ori mai repede când Y se schimbă și X rămâne fix (cazul permutărilor). Rulat direct, verifică echivalența cu varianta sklearn |
| `src/results.py` | Adună totul în `results/scores.csv` (formatul din contract, cu `recipe` și `split`), apoi face tabelele și figurile |
| `results/evaluation/` | Ieșirile intermediare: `perm/<model>.npz` (p per voxel), `n_sig_voxels.csv`, `wilcoxon.csv`, `roi_scores.csv` |
| `results/scores.csv` | Toate scorurile într-un singur tabel |
| `results/tables/` | `reproduction_table.tex`, `main_table.tex`, `design_table.tex`, `wilcoxon.tex` |
| `results/figures/` | `layers.pdf`, `roi.pdf`, `sig_voxels.pdf`, `paired.pdf` |
| `report/sections/approach-evaluation.tex`, `results.tex`, `limitations.tex` | Secțiunile tale din raport (scrise din aceste rezultate) |

---

## 5. Cum funcționează, pe înțelesul cuiva care n-a mai văzut așa ceva

### 5.1. Brain score-ul și „cel mai bun strat”
Pentru fiecare voxel se calculează corelația dintre răspunsul prezis de model și cel măsurat, pe propoziții ținute deoparte. Se face media pe fold-uri și experimente, mediana pe voxelii unui participant, apoi se împarte la plafonul de zgomot (0,3186). Un model are 13 straturi, deci 13 scoruri. Raportăm stratul cel mai bun (mediana pe participanți), ca în neural-nlp. **Atenție:** stratul se alege pe aceleași date pe care se testează, deci modelele cu 13 straturi au un mic avantaj față de GloVe sau control, care au un singur set de trăsături.

### 5.2. Voxeli semnificativi (permutări + FDR)
Întrebarea: „corelația acestui voxel e mai mare decât ar ieși din întâmplare?”
1. Amestecăm **pasajele întregi** ale răspunsurilor (nu propozițiile), doar între pasaje din același experiment și cu același număr de propoziții. Trăsăturile rămân neatinse.
2. Refacem tot pipeline-ul pe datele amestecate: fold-urile, alegerea penalizării Ridge, regresia, corelația. Dacă am refăcut doar corelația, testul ar fi prea optimist.
3. Repetăm de **500 de ori**. `p = (nr. permutări cu corelație nulă ≥ cea reală + 1) / (500 + 1)`. Cel mai mic p posibil e 1/501 ≈ 0,002.
4. Corecția pentru ~1.350 de voxeli per participant: **Benjamini–Hochberg**, FDR 0,05, separat pentru fiecare participant. FDR-ul acceptă că 5% dintre voxelii declarați semnificativi pot fi falși pozitivi, spre deosebire de Bonferroni, care ar fi mult prea sever.
5. Rezultatul: numărul de voxeli semnificativi per participant și per zonă.

**Doar pentru cel mai bun strat al fiecărui model, cu Ridge și împărțire pe pasaje**, ca în plan.

**De ce o variantă rapidă a regresiei?** Cu sklearn, o trecere durează ~12 s, deci 500 de permutări × 5 modele = ~8 ore. `fast_ridge.py` face descompunerea matricei o singură dată per fold și calculează formula leave-one-out direct, în float32: ~2,3 s per trecere. **Verificare:** pe GPT-2 (strat 11) și pe control, față de `regression.py`: corelația între cele două seturi de r per voxel e 1,000000, diferența maximă pe un voxel e 0,0045. Corelațiile observate și cele nule vin din aceeași funcție, deci sunt comparabile între ele.

**Autotest (`python src/evaluation.py --selftest`):** cu trăsături de zgomot, 5,5% dintre voxeli au p < 0,05 (se așteaptă ~5%) și **0** voxeli ies semnificativi după FDR. Cazul cu semnal este în secțiunea 7.

### 5.3. Wilcoxon pereche
Pentru fiecare pereche (model, bază de comparație) avem 10 numere (câte unul pe participant) pentru fiecare. Testul Wilcoxon cu semn ia în calcul mărimea și direcția diferențelor, fără să presupună o distribuție normală. Perechile: fiecare model vs. control, GPT-2 vs. GloVe, GPT-2 vs. GPT-2 neantrenat (cele cerute de plan) și BERT vs. GPT-2 (adăugată de mine). Test exact, două cozi. **Cu 10 participanți cel mai mic p posibil e 2/2¹⁰ ≈ 0,002.** Pentru că facem 7 teste pe rețetă, raportăm și p corectat cu **Holm**. Toate modelele sunt evaluate pe exact aceleași fold-uri (KFold cu `random_state=1` sau GroupKFold, ambele deterministe).

### 5.4. Scorul pe zone
Mediana corelației pe voxelii fiecăreia dintre cele 12 zone (LH/RH × IFG, IFGorb, MFG, AntTemp, PostTemp, AngG), per participant. Se împarte la același plafon global (0,3186), deci scorurile pe zone nu sunt limitate la 1.

### 5.5. Cele două rețete
- `schrimpf`: OLS, KFold pe propoziții amestecate (reproducerea, din `results/reproduction/`);
- `ours`: orice combinație din `results/ours/`. Rețeta „noastră” propriu-zisă e **Ridge + pasaje**; celelalte trei combinații sunt în `design_table.tex`.

---

## 6. Cum se rulează de la zero

```bash
source .venv/bin/activate
# o singură dată: trăsăturile (vezi PLAN_ECHIPA.md, secțiunea 3)
python src/evaluation.py --wilcoxon --roi          # rapid, câteva secunde
python src/evaluation.py --perm --n-perm 500       # lent: ~20-25 min per model pe un laptop liber (5 modele)
python src/results.py                              # scores.csv + tabele + figuri
python src/evaluation.py --selftest                # opțional: verifică testul de permutare
python src/results.py --demo                       # format, pe date inventate
```

`--perm` poate fi întrerupt și reluat: sare peste modelele cu rezultatul deja salvat (`--force` le reface). Cu mai puține permutări (`--n-perm 20`) obții doar un test de fum, nu rezultate.

---

## 7. Rezultate

REZULTATE_AICI

---

## 8. Limite și lucruri de spus onest

- **Alegerea stratului pe aceleași date** (5.1): favorizează ușor modelele cu 13 straturi; testul de permutare nu ține cont de această alegere.
- **Plafonul de zgomot** vine din neural-nlp, nu l-am recalculat; e un singur număr pentru toată rețeaua.
- **10 participanți:** Wilcoxon nu poate da p sub 0,002, iar participanții diferă mult (unii au făcut un singur experiment).
- **Permutări:** aceleași permutări pentru toți participanții (folosim toate datele într-o singură trecere); p-ul fiecărui participant rămâne valid, dar nu sunt independente între participanți.
- **Varianta rapidă de Ridge** diferă de cea sklearn cu cel mult ~0,005 pe un voxel (float32, alpha-uri la limită).
- **Scoruri peste 1:** cu Ridge și propoziții amestecate GPT-2 are mediana ~1,06, peste plafon. Nu știm sigur dacă plafonul e prea mic sau scorul e umflat de scurgerea de informație dintre propozițiile aceluiași pasaj. Ne-am oprit la a spune asta în raport, fără să alegem o explicație.
- **Ce n-am testat:** diferențele dintre zone (figura pe zone e descriptivă); interpretarea „ce face fiecare voxel” (analiza per voxel din Huth 2016) e etapa următoare.

---

## 9. Ce am modificat în raport (LaTeX)

PDF-ul pe care mi l-ai dat (`~/Desktop/report.pdf`) corespunde cu `main` după PR #5 (am verificat introducerea; secțiunea Models din `main` are mici diferențe de formulare față de PDF, deci am păstrat versiunea din `main`). Am modificat doar părțile tale:

| Fișier | Ce | Sursa |
| --- | --- | --- |
| `intro.tex`, bulletul tău din „Contributions per member” | Ce ai făcut (statistica, rezultatele, secțiunile) | Cod și plan |
| `intro.tex`, „What we did not understand” | Două puncte: scorul peste 1 și alegerea penalizării Ridge | Alegerile tale + cifre din `results/scores.csv` + Feghhi 2024 (banded ridge, 40 de valori alpha) |
| `intro.tex`, „What we learned and want to learn” | Un scor mare nu înseamnă înțelegere; statistica per voxel | Alegerile tale; Feghhi 2024 |
| `intro.tex`, „Previous work: brain scores” | Tuckute 2024 extins (de la o propoziție la cinci) | **Preprintul bioRxiv v1** al lui Tuckute (versiunea Nature e cu abonament): verifică cifrele și formulările cu versiunea publicată |
| `intro.tex`, „Previous work: what the brain score measures” | Feghhi 2024 extins (OASM, inversarea profilului pe straturi, modelul neantrenat, embeddingurile statice) | Textul integral Feghhi 2024 (arXiv v2) |
| `conclusions.tex` | Reflecția ta (schiță, ajust-o) | Ce ai învățat, cum ai ales |
| `approach-evaluation.tex`, `results.tex`, `limitations.tex` | Textul secțiunilor tale, cu cifre din `results/` | Rezultatele din secțiunea 7 |

În `report.tex` nu am modificat nimic (abstractul are încă `\todo` pentru rezultatele principale, de scris după ce echipa e de acord cu ele).

**Nu am putut compila raportul** (nu există LaTeX pe acest calculator). Am verificat doar că acoladele și mediile `\begin/\end` sunt echilibrate. Compilează-l în Overleaf sau local înainte de trimitere.

---

## 10. Contributors pe GitHub

Vezi secțiunea de la finalul răspunsului din sesiune: ultimele două commituri ale Mariei (`1fdd25a`, `28c3ce8`, intrate pe `main` prin PR #5) au din nou linia `Co-Authored-By: Claude`, de aceea apare în continuare în listă. Maria trebuie să dezactiveze atribuirea în Claude Code, apoi se reface istoria o dată.
