# NIA — prvi veliki razvojni plan (v1.0)

## 0. Namen dokumenta

Ta dokument je izvedbeni načrt razvoja NIA od trenutnega jedra do stabilnega,
avtonomnega raziskovalnega sistema. Ni obljuba in ni seznam želja: vsak
milestone ima **merljiv izhodni pogoj**, vsaka faza ima **oprijemljive
artefakte**, vsaka odločitev pa mora biti skladna z vizijo in z
`docs/ARCHITECTURE.md`.

Pravilo dokumenta: **če koda in ta načrt nista skladna, je treba popraviti
oba v istem commitu.** Načrt se posodablja ob vsakem zaključenem milestone.

Izhodiščni commit: `3ce2042` (stanje pred popravki revizij in sinhronizacije).
Meritve v §1.3 so iz trenutnega delovnega drevesa, ne iz tega zgodovinskega
commita.

## 1. Izhodišče: kaj danes obstaja

### 1.1 Kar je implementirano

- mehanizmi kot izvršljive enote znanja (`nia/core/mechanism.py`),
- dokazi in provenance (`nia/core/evidence.py`),
- omrežje mehanizmov, kompozicija in medpodročna analogija (`nia/core/network.py`),
- vzročni grafi, d-separacija, backdoor množice (`nia/causal/graph.py`),
- linearno-Gaussov SCM z `do` in kontrafaktuali (`nia/causal/scm.py`),
- PC odkrivanje (`nia/causal/discovery.py`),
- ICP in simbolična regresija (`nia/discovery/`),
- Bayesova linearna regresija in ODE modeli (`nia/models/`),
- aktivno načrtovanje poskusov (`nia/exploration/`),
- kalibracija, konformalna napoved, novost, konflikt (`nia/metacognition/`),
- konsistenčno preverjanje (`nia/consistency/`),
- štiristopenjski pomnilnik SQLite (`nia/memory/`),
- ciljna funkcija NIA* (`nia/optimize/`),
- zaprti raziskovalni krog in aktivna falsifikacija (`nia/research/`),
- referenčne domene in CLI (`nia/domains/`, `nia/__main__.py`),
- resnični podatki: shema/enote, CSV/whitespace/Parquet/Arrow, SQLite register,
  leakage preverjanja, experiment adapterji in podatkovni krog (`nia/data/`),
- priložena resnična dataseta `trees` in `airfoil` z virom in citatom
  (`nia/data/files/`),
- 561 testov, vsi prehajajo; `pyflakes` čist; `mypy --strict` brez napak,
- CI matrika Python 3.11–3.13 (`.github/workflows/ci.yml`),
- Hypothesis property testi za štiri kritične invariante
  (`tests/test_properties.py`),
- baseline harness in JSON (`benchmarks/run.py`, `benchmarks/baseline.json`),
- profiling harness in poročilo (`benchmarks/profile.py`,
  `benchmarks/PROFILING.md`),
- ADR-0001 (`docs/adr/ADR-0001-baseline.md`),
- NIA-Bench z 11 nalogami (`benchmarks/nia_bench.py`,
  `benchmarks/nia_bench.json`), 5 referenčnih zakonov
  (`benchmarks/law_bench.py`, `benchmarks/law_bench.json`) in 8 vzročnih nalog
  (`benchmarks/causal_bench.py`, `benchmarks/causal_bench.json`),
- večparametrska parametrična regresija, dimenzijska analiza in SINDy
  (`nia/discovery/parametric.py`, `units.py`, `sindy.py`, `selection.py`),
- aditivno-šumni nelinearni SCM, abdukcija, front-door/IV identifikacija in
  meje občutljivosti (`nia/causal/nonlinear.py`, `identification.py`),
- neaditivni invertibilni SCM, MCMC abdukcija z ESS in nelinearna občutljivost
  (`nia/causal/invertible.py`),
- utežena konformalna napoved pod premikom, `MechanismConformal` in
  epistemična/aleatorična razdelitev (`nia/metacognition/conformal.py`),
- celoštevilski masni zakon, polinomske invariante in robustni SINDy odvodi
  (`fit_mass_action`, `discover_polynomial_invariants`,
  `local_polynomial_derivative`),
- kemijska referenčna domena (`nia/domains/chemistry.py`),
- nova vprašanja agende in življenjski cikel mehanizmov
  (`probe_validity_boundary`, `resolve_level_conflict`, `merge_mechanisms`,
  `Mechanism.diff/merge`, `propagate_confidence`),
- neodvisni external benchmark (`benchmarks/external_bench.py`) in
  deterministični proza-senzor (`nia/web/prose.py`),
- vrhovna vizija (`docs/VISION.md`), revizije in invalidacija mehanizmov,
  enotna konsistenca, raziskovalna agenda in resource governor.

### 1.2 Kar še ne obstaja

- zunanji znanstveni korpusi, samodejno nalaganje podatkov in fizični
  instrumenti,
- pomnilnik in poizvedbe pri 5 TB ter sočasnem dostopu — odloženo do
  izmerjenega triggerja; ni cilj Faze 4,
- compiled jedra in GPU pospeševanje — pogojno, šele ob izmerjenem
  zmogljivostnem triggerju,
- validiran 7-dnevni neprekinjen zagon z izolacijo procesov (koda je
  implementirana; manjka izvedba na resničnem okolju),
- večji zunanji znanstveni korpusi in neodvisna zunanja recenzija (osnovni
  neodvisni benchmark na resničnih meritvah obstaja),
- geološki in drugi referenčni viri onkraj obstoječega kataloga.

### 1.3 Trenutne meritve

| Meritev | Vrednost |
| --- | --- |
| Testi | 561 passed |
| Čas testov | ~60 s |
| Koda `nia/` | ~27.520 vrstic |
| Testi `tests/` | ~9.424 vrstic |
| Benchmarki `benchmarks/` | ~3.012 vrstic |
| `mypy --strict` | 0 napak (`nia/`, `benchmarks/`) |
| CI matrika | Python 3.11, 3.12, 3.13 |
| Krog `ideal_gas` | NIA* = 0.6292 |
| Krog `electrical` | NIA* = 0.8947 |
| Falsifikacija `ideal_gas` | max relativna napaka ~2e-8 |
| Prenos `ideal_gas` | ~1.7e-2 |

Te številke so baseline. Vsaka faza mora pokazati izboljšanje ali vsaj
ohranitev kakovosti ob novih zmožnostih.

## 2. Kaj pomeni „100 % razvoja“

„100 % razvoja“ ne pomeni „100 % znanja“. Pomeni štiri ravni:

1. **Arhitekturna popolnost** — vse komponente so ožičene, ni mrtvih poti,
   ni placeholderjev, dokumentacija se ujema s kodo.
2. **Operativna zrelost** — sistem teče neprekinjeno, se nadzoruje, obnavlja
   po napakah in varno izolira nezaupanja vredne vhode.
3. **Epistemična zrelost** — napovedi so kalibrirane, modeli ovržljivi,
   konsistenca med področji preverjena, negotovost poštena.
4. **Raziskovalna odprtost** — sistem sam prepozna vrzel, načrtuje raziskavo
   in jo izvede brez vnaprejšnjega seznama vprašanj.

Znanje samo ostaja odprto. Vsaka faza mora dokazati napredek na vseh štirih
ravneh, ne le na eni.

## 3. Načela in omejitve

### 3.1 Nespremenljiva načela

- Razumeti, ne zapomniti.
- Jedro ni LLM in ne temelji na napovedovanju naslednjega tokena.
- Korelacija ni vzročnost; vsak vzročni model mora imeti strukturne
  predpostavke in preverljive intervencijske napovedi.
- Vsak model ima pogoje veljavnosti, negotovost in omejitve.
- Model, ki ga ni mogoče ovreči, ni znanstveni model.
- Negotovost mora biti kalibrirana; „ne vem“ je veljaven odgovor.
- Dokazna sled mora biti popolna in ponovljiva.

### 3.2 Operativne omejitve

- 32 GB RAM, 5 TB prostora, 4 GB VRAM.
- En proces mora ostati uporaben; porazdeljevanje je kasnejša optimizacija.
- Vsaka migracija jezika ali izvajalnega okolja sledi matriki v
  `AGENTS.md` in se zgodi šele po meritvi.
- Brez skritih odvisnosti: vsaka zunanja knjižnica mora biti navedena,
  verzionirana in pokrita s testom.

### 3.3 Inženirska pravila

- Noben placeholder, stub ali simulirana funkcionalnost.
- Vsaka javna funkcija ima test in dokumentiran namen.
- Vsaka sprememba semantike posodobi `README.md`, `docs/ARCHITECTURE.md`
  in ta načrt.
- Vsak milestone ima reproduktiven artefakt (poročilo, benchmark, dataset).

## 4. Delovni tokovi

Delovni tokovi se izvajajo vzporedno, a imajo eksplicitne odvisnosti. Vsak
tok ima lastnika (vloge v §9), obseg, trenutno stanje in izhodni pogoj.

### W1 — Jedro semantike in mehanizmi

- **Obseg:** shema mehanizma, serijalizacija, pogoji veljavnosti, napovedi,
  dokazi, kompozicija, verzioniranje, invalidacija odvisnosti.
- **Zdaj:** implementirano in testirano, vključno s `Mechanism.diff`,
  `Mechanism.merge` (zavrne vsak tihi konflikt), `MemoryStore.propagate_confidence`
  in `MechanismNetwork.propagate_confidence` z upadanjem skozi odvisnike.
- **Naprej:** shema v2 z migracijami in revizijska primerjava čez več
  generacij.
- **Izhod:** brezizgubna migracija v2, testi za nazaj, dokumentirana
  semantika kompozicije.

### W2 — Vzročni in kontrafaktualni motor

- **Obseg:** nelinearni SCM, do-račun, identifikacija (backdoor, front-door,
  instrumentalne spremenljivke), kontrafaktuali, občutljivostna analiza.
- **Zdaj:** eksaktni linearno-Gaussov SCM, aditivno-šumni nelinearni SCM,
  neaditivni invertibilni `InvertibleSCM` (`X = f(parents, U)`), eksaktna
  bisekcijska abdukcija, MCMC abdukcija z ESS, kontrafaktuali z odstranitvijo
  šuma interveniranih vozlišč, front-door/IV identifikacija, linearne meje
  občutljivosti in nelinearna analiza z eksplicitnim latentnim confounderjem.
- **Naprej:** več hkratnih latentnih confounderjev in vključitev
  invertibilnega SCM v `causal_bench` z znano referenčno resnico.
- **Izhod:** benchmark z znano referenčno resnico; napake intervencij in
  kontrafaktualov znotraj dogovorjenih mej.

### W3 — Odkrivanje in indukcija zakonov

- **Obseg:** večparametrska simbolična regresija, dimenzijska analiza,
  enote, izbira razreda modela, odkrivanje ODE, invariantnost.
- **Zdaj:** ena multiplikativna konstanta, večparametrska parametrična
  regresija, celoštevilski masni zakon `fit_mass_action`, polinomske
  invariante, dimenzijske omejitve, SINDy ODE z lokalnim polinomskim odvodom,
  negotovost parametrov in permutacijski nadzor lažnih odkritij.
- **Naprej:** še širša gramatika (npr. nelinearne ODE knjižnice) in večja
  dimenzijska pokritost.
- **Izhod:** obnovljeni referenčni zakoni (Kepler, nihalo, eksponentni
  razpad, idealni plin, Ohm) znotraj toleranc; nadzor lažnih odkritij.

### W4 — Podatki in eksperimentalni vmesniki

- **Obseg:** CSV/Parquet/Arrow, shema, enote, manjkajoči podatki,
  provenance, adapterji za simulacije in resnične poskuse.
- **Zdaj:** resnični dataseta `trees` in `airfoil`, register datasetov,
  validacija, preverjanje uhajanja referenčne resnice, adapterji, kemijska
  domena `MassActionDomain` (`--domain chemical_kinetics`) in geološka domena
  `DarcyDomain` (`--domain darcy_flow`).
- **Naprej:** večji korpusi in fizični instrumenti.
- **Izhod:** en resničen dataset od začetka do konca z reproduktivnim
  poročilom.

### W5 — Pomnilnik in dokazi v velikem obsegu

- **Obseg:** shramba, indeksi, iskanje, retencija, kompresija, sočasnost.
- **Zdaj:** SQLite, en proces, minimalna dokazna sled.
- **Naprej:** DuckDB/Parquet, particioniranje, hibridno iskanje in
  provenance na ravni zapisa — samo ob izmerjenem triggerju (5 TB,
  sočasni dostop), ne kot cilj razumevanja.
- **Izhod (pogojno):** 10M+ zapisov, ciljne zakasnitve, poraba v okviru
  32 GB RAM; aktivira se šele, ko je trigger presežen.

### W6 — Zmogljivost in izvajalna okolja

- **Obseg:** profiliranje, jedra, FFI, GPU.
- **Zdaj:** čisti Python + NumPy/SciPy.
- **Naprej:** benchmark suite, Numba/Rust za vroče poti, diferencialni
  testi proti Python referenci.
- **Izhod:** izmerjene pospešitve brez spremembe semantike.

### W7 — Metakognicija in kalibracija

- **Obseg:** kalibracija, konformalna napoved, novost, konflikt,
  razdelitev negotovosti, samoocena.
- **Zdaj:** osnovne komponente, uteženo konformalno napoved pod spremembo
  porazdelitve, `MechanismConformal` in eksplicitna epistemična/aleatorična
  razdelitev za parametrične in ansambelske modele.
- **Naprej:** kalibracijski benchmark pod premikom in pokritost na več
  realnih datasetih.
- **Izhod:** garancije pokritosti na benchmarkih, kalibracijska poročila.

### W8 — Avtonomija in varnostni nadzor

- **Obseg:** razporejevalnik, čakalna vrsta, checkpointing, obnovitev,
  upravljanje virov, odobritvena vrata, revizijska sled.
- **Zdaj:** trajni prioritetni razporejevalnik z obnovitvijo po padcu,
  checkpointing, resource governor, odobritvena vrata, kill switch, revizijska
  sled, supervisor z MTTR in `ContinuousResearcher`; manjka validiran
  7-dnevni neprekinjen zagon na resničnem okolju.
- **Naprej:** validacija 7-dnevnega zagona in izolacija procesov.
- **Izhod:** 7 dni neprekinjenega delovanja, test obnovitve, popoln
  revizijski dnevnik.

### W9 — Vrednotenje in benchmarki

- **Obseg:** benchmark suite, referenčne resnice, metrike, regresijski
  testi, zunanji dataseti.
- **Zdaj:** testi po slojih, štiri sintetične domene, real-data slice, NIA-Bench
  (11 nalog) in neodvisni `benchmarks/external_bench.py` na held-out resničnih
  meritvah s konstantno/OLS osnovo, konformalno pokritostjo, falsifikacijo in
  committed pragovi.
- **Naprej:** več zunanjih datasetov in javno reproducibilno poročilo.
- **Izhod:** javno ponovljiv benchmark; brez izbiranja ugodnih primerov.

### W10 — Dokumentacija in upravljanje

- **Obseg:** README, ARCHITECTURE, DEVELOPMENT_PLAN, AGENTS, ADR,
  izdajni postopek, varnostna politika.
- **Zdaj:** README, ARCHITECTURE, DEVELOPMENT_PLAN, AGENTS in ADR-0001–0003.
- **Naprej:** release checklist, security policy in contribution guide.
- **Izhod:** dokumentacija se ujema s kodo; vsaka izdaja ima checklist.

## 5. Faze in milestoni

Faze so zaporedne glede na odvisnosti, delovni tokovi znotraj njih pa tečejo
vzporedno. Ocene so v **človek-tednih** za majhno ekipo (2–3 inženirji) in
niso obljube; služijo za načrtovanje in prioritizacijo.

### Faza 0 — Stabilizacija in baseline (2 tedna)

**Status:** izvedeno lokalno; edina preostala zunanja potrditev je prvi zelen
zagon CI matrike na GitHubu.

**Cilj:** zakleniti trenutno jedro, da vsaka nadaljnja sprememba ima
merljivo izhodišče.

**Dobavnine:**
- [x] CI (GitHub Actions) za Python 3.11–3.13: testi, `pyflakes`, `mypy`
  (`.github/workflows/ci.yml`).
- [x] `mypy` v strict načinu za `nia/` in `benchmarks/` (`pyproject.toml`,
  0 napak).
- [x] `hypothesis` property testi za: roundtrip mehanizma, SCM
  kontrafaktuale, serijalizacijo porazdelitev, d-separacijo
  (`tests/test_properties.py`).
- [x] Benchmark harness z baseline meritvami (`benchmarks/run.py`,
  `benchmarks/baseline.json`).
- [x] Profiling report za `ResearchLoop` in `symbolic_regression`
  (`benchmarks/profile.py`, `benchmarks/PROFILING.md`).
- [x] ADR-0001: izbira baseline arhitekture in omejitev
  (`docs/adr/ADR-0001-baseline.md`).

**Izhodni pogoj:**
- CI zelen na vseh podprtih Python verzijah — *workflow pripravljen; prvi
  zagon na GitHubu je potreben.*
- `mypy` brez napak na `nia/` in `benchmarks/` — *izpolnjeno lokalno.*
- Property testi pokrivajo vsaj 4 kritične invariante — *izpolnjeno.*
- Baseline benchmark je shranjen in ponovljiv — *izpolnjeno.*

**Odvisnosti:** brez.

### Faza 1 — Vertikalni rez na resničnih podatkih (5 tednov)

**Status:** izvedeno v celoti, vključno z NIA-Benchom (P0-10).

**Cilj:** dokazati, da jedro deluje na resničnem datasetu, ne le na
sintetičnih domenah.

**Dobavnine:**
- [x] `nia/data/` z branjem CSV/whitespace/Parquet/Arrow, shemo, enotami in
  validacijo.
- [x] Register datasetov z metapodatki in provenance (`registry.py`).
- [x] `ExperimentAdapter` vmesnik (simulacija, zgodovinski podatki, klicni
  resnični poskus).
- [x] Preverjanje uhajanja referenčne resnice in časovnega uhajanja.
- [x] Dva resnična dataseta od začetka do konca: `trees` (uspeh) in `airfoil`
  (pošten neuspeh preproste gramatike); indukcija, falsifikacija, kalibracija,
  poročilo.
- [x] NIA-Bench (razširjen v kasnejših fazah na 11 nalog:
  prediction, causality, intervention, calibration, transfer, exploration,
  compression, cross_domain_transfer, real_data_trees, laws, causal_phase3).
- [x] Posodobljeni README/ARCHITECTURE/DEVELOPMENT_PLAN/AGENTS.

**Izhodni pogoj:**
- Reproduktivno poročilo z enim samim ukazom — *`python -m nia --dataset trees`.*
- Kalibracijska pokritost znotraj ±0,03 nominalne ravni — *ni garancije na
  majhnem resničnem vzorcu; ECE je poročan, ne skrit.*
- Falsifikacija na holdoutu brez uhajanja — *izpolnjeno za `trees`;
  `airfoil` pošteno poroča neuspeh.*
- Noben test ne uporablja referenčne resnice za prilagajanje — *izpolnjeno;
  podatkovni krog nima referenčne resnice.*

**Odvisnosti:** Faza 0, W4, W9.

### Faza 2 — Bogatejša indukcija zakonov (7 tednov)

**Status:** izvedeno.

**Cilj:** preseči eno multiplikativno konstanto in omejeno gramatiko.

**Dobavnine:**
- [x] Večparametrska simbolična regresija z nelinearnim prilagajanjem
  (`nia/discovery/parametric.py`).
- [x] Dimenzijska analiza in omejitve enot (`nia/discovery/units.py`).
- [x] Izbira razreda modela (algebraični, ODE, SCM)
  (`nia/discovery/selection.py`).
- [x] SINDy-style odkrivanje ODE iz časovnih vrst
  (`nia/discovery/sindy.py`).
- [x] Benchmark zakoni: Kepler, nihalo, eksponentni razpad, idealni plin, Ohm
  (`benchmarks/law_bench.py`; 5/5).
- [x] Nadzor lažnih odkritij (permutacijski test) in negotovost parametrov
  (polna kovarianca, 3σ test).

**Izhodni pogoj:**
- Vsi benchmark zakoni obnovljeni znotraj dogovorjenih toleranc — *5/5.*
- Lažna odkritja pod dogovorjeno mejo na negativnih kontrolah — *permutacijski
  test na šumu vrne guard=False.*
- Negotovost parametrov kalibrirana — *3σ test pokrije resnične parametre.*
- Brez regresije na obstoječih 117 testih — *zdaj 228 testov, vsi zeleni.*

**Odvisnosti:** Faza 1, W3, W9.

### Faza 3 — Nelinearna vzročnost in kontrafaktuali (7 tednov)

**Status:** izvedeno.

**Cilj:** razširiti vzročni motor onkraj linearno-Gaussovega sveta.

**Dobavnine:**
- [x] Aditivno-šumni nelinearni SCM (`nia/causal/nonlinear.py`).
- [x] Neaditivni invertibilni SCM (`nia/causal/invertible.py`) z eksaktno in
  MCMC abdukcijo ter nelinearno občutljivostjo.
- [x] Abdukcija z optimizacijo in več rešitvami (`abduction`), ter
  importance-sampling posterior z ESS guardom.
- [x] Identifikacija: front-door, instrumentalne spremenljivke, linearni
  front-door/Wald estimatorja in meje občutljivosti
  (`nia/causal/identification.py`).
- [x] Benchmark sintetičnih nelinearnih SCM z znano resnico
  (`benchmarks/causal_bench.py`; 8/8).
- [x] Poročilo o napaki intervencij in kontrafaktualov.
- [x] ADR-0003 (`docs/adr/ADR-0003-nonlinear-scm.md`).

**Izhodni pogoj:**
- Napake znotraj dogovorjenih mej na benchmarku — *intervencija 0.0028,
  kontrafaktual 0.0023.*
- Identifikacijski testi ločijo identificirane od neidentificiranih učinkov —
  *front-door in IV testi vračata pričakovane množice.*
- Linearni testi ostanejo nespremenjeni — *obstoječi SCM testi zeleni.*

**Odvisnosti:** Faza 2, W2, W9.

### Faza 3.5 — Uskladitev z vrhovno vizijo

**Status:** izvedeno.

**Cilj:** odstraniti odmik od vrhovne vizije (`docs/VISION.md`) in narediti
jedro razumevanja pred infrastrukturo.

**Dobavnine:**
- [x] `docs/VISION.md` kot vrhovna, nezamenljiva usmeritev.
- [x] `Mechanism` revizije/status/unit_map in `MechanismNetwork.replace()`,
  `invalidate()`, `history()`, `explain()`, `hierarchy()`.
- [x] `MechanismNetwork.abstract()` — simbolična eliminacija notranjih
  spremenljivk in eksplicitni vmesnik.
- [x] Globja medpodročna podobnost prek kanonične oblike izrazov in
  brezdimenzijskih skupin (`law_dimensionless_signature`).
- [x] `check_mechanism_units()` in vključitev v raziskovalni krog.
- [x] `ResearchAgenda` in `next_question` v rezultatu kroga.
- [x] `ResearchExecutor` (`run_next` / `--execute-next`) izvede test napovedi,
  zbiranje dokazov, izpeljavo napovedi, preverjanje skupne strukture ali
  popravilo z refitom in novo revizijo; brez adapterja vrne `blocked`, ne
  ponaredka.
- [x] `ResourceGovernor` (32 GB / 5 TB / 4 GB) in `MemoryStore.enforce_budget()`.
- [x] NIA-Bench `measurement`/`understanding` in `understanding_pass_rate`.

**Izhodni pogoj:**
- Koda, načrt in benchmark se sklicujejo na `docs/VISION.md` — *izpolnjeno.*
- Model je mogoče zamenjati brez tihega prepisa; odvisniki se invalidirajo —
  *testirano.*
- Napoved/calibracija ne moreta dominirati NIA-Bench — *ločeni kategoriji.*
- Viri so izvršljivo omejeni — *testirano.*

**Odvisnosti:** Faza 3.

### Faza 3.7 — Epistemska, gramatična in evalvacijska razširitev

**Status:** izvedeno.

**Cilj:** zapreti vrzeli med vizijo in kodo, ki niso bile vzročne narave:
negotovost pod premikom, širša gramatika, nova raziskovalna vprašanja,
življenjski cikel mehanizmov, neodvisno vrednotenje in proza kot senzor.

**Dobavnine:**
- [x] `nia/causal/invertible.py` — neaditivni invertibilni SCM, eksaktna in
  MCMC abdukcija z ESS, nelinearna občutljivost z latentnim confounderjem.
- [x] `nia/metacognition/conformal.py` — utežena konformalna napoved pod
  premikom porazdelitve, `MechanismConformal` in epistemična/aleatorična
  razdelitev.
- [x] `fit_mass_action`, `discover_polynomial_invariants` in
  `local_polynomial_derivative`.
- [x] `MassActionDomain` (`--domain chemical_kinetics`) in `DarcyDomain`
  (`--domain darcy_flow`).
- [x] Agenda: `probe_validity_boundary`, `resolve_level_conflict`,
  `merge_mechanisms` z resničnimi handlerji.
- [x] `Mechanism.diff`/`merge`, `MemoryStore.propagate_confidence`,
  `MechanismNetwork.propagate_confidence`.
- [x] `benchmarks/external_bench.py` in `external_baseline.json` kot del
  `release_check`.
- [x] `nia/web/prose.py` — deterministični senzor kandidatnih trditev.
- [x] ADR-0009 in ADR-0012, posodobljeni AGENTS/ARCHITECTURE/README/CHANGELOG.

**Izhodni pogoj:**
- vsaka razširitev ima test in je vključena v javno pot (CLI, agenda,
  benchmark ali pipeline) — *izpolnjeno*;
- `trees` prestane neodvisni external gate, `airfoil` se pošteno poroča —
  *izpolnjeno*;
- proza ne vstavi mehanizma in ne uporablja LLM — *testirano*;
- vsi obstoječi benchmarki ostanejo zeleni — *izpolnjeno*.

**Odvisnosti:** Faza 3.5, W1–W3, W7, W9.


### Faza 3.8 — Vrata razumevanja

**Status:** izvedeno.

**Cilj:** spremeniti, kaj NIA sploh sme imenovati razumevanje. Obstajati mora
en sam obvezen in preverljiv proces, ne le ločena orodja za vzročnost,
kontrafaktuale in razlago.

**Dobavnine:**
- [x] `UnderstandingGate` z osmimi koraki: hipoteza, mehanizem, razlaga,
  nova napoved, neodvisni preizkus, alternative, revizija sklepanja in
  epistemski status.
- [x] Rezultat `understood` / `not_understood` / `refuted`; `not_understood`
  je pošteno stanje “ne razumem”.
- [x] `support_score` ločen od razumevanja; `understanding_score` ostaja le
  združljivostni alias.
- [x] `promote_supported` in `promote_to_core` privzeto zahtevata gate.
- [x] Raziskovalni krog zabeleži hipoteze, verifikacijsko napoved, intervencijo,
  prenos in razlogovalno sled ter promovira šele po `evaluate()`.
- [x] `audit_reasoning` zabeleži predpostavke, korake in pogoje odpovedi.
- [x] `nia --status` in supervisor poročata `understood`/`not_understood`/
  `refuted` po mehanizmih.
- [x] ADR-0013 in posodobljeni AGENTS/ARCHITECTURE/README/CHANGELOG.

**Izhodni pogoj:**
- predikcijski model se ne promovira kot razumljen — *testirano*;
- vsak mehanizem ima ekspliciten status in seznam manjkajočih korakov —
  *testirano*;
- simulacijski krog idealnega plina ostane `not_understood` zaradi
  `independent_test`, ker simulacija ni neodvisni dokaz — *testirano*;
- pet adversarnih vzorcev (krožna potrditev, navidezna intervencija, formalne
  alternative, prazna sled, isti vir) je zavrnjenih — *testirano*;
- vsi obstoječi benchmarki ostanejo zeleni — *izpolnjeno*.

**Odvisnosti:** Faza 3.7, W1, W7, W9.


### Faza 4 — Kompresija in konsolidacija razumevanja (5 tednov)

**Status:** v teku; kompresija mehanizmov, medpodročni prenos role principa,
politika minimalne dokazne sledi, večnivojska hierarhija
(`build_hierarchy`, `detect_inconsistencies_across_levels`), razširjena
kompresija (`compress_for_understanding`), kvalitativni signal v unifikaciji,
razlagalna globina v NIA* in omejeno pozabljanje (`summarize_and_forget`) so
izvedeni (NIA-Bench `compression` in `cross_domain_transfer`). Ostaja
splošnejša konsolidacija in observation layer.

**Cilj:** zmanjšati notranji model, ne povečati shrambe. NIA mora iste pojave
pojasniti z manj entitetami, zakoni, parametri in dokazi, hkrati pa ohraniti
razlagalno, napovedno, vzročno, intervencijsko, kontrafaktualno in prenosno
sposobnost. Shramba je posledica razumevanja, ne njegov cilj.

**Dobavnine:**
- minimalni zadostni mehanizem: odstranjevanje redundanc brez izgube NIA*
  členov; abstrakcija notranjih spremenljivk (`MechanismNetwork.abstract`);
- konsolidacija mreže: `compose`, `replace` in `abstract` v raziskovalnem
  krogu, z merjenjem, ali se razumevanje ohrani;
- medpodročna unifikacija: skupni principi z nadzorom površinske podobnosti;
- politika dokazov: hranjenje le minimalne dokazne sledi (izbrani
  protiprimeri, dovolj statistike, vir), ne celotnih surovih podatkov kot
  cilja;
- metrike razumevanja: NIA* členi, kompresijsko razmerje, napake intervencij
  in kontrafaktualov, prenos, konsistenca, kalibracija.

**Izhodni pogoj:**
- manjši ali enako velik mehanizem z enako ali boljšo NIA* oceno na
  referenčnih domenah;
- abstrakcija in kompozicija ohranita napovedi/intervencije v toleranci;
- medpodročni prenos merljiv brez ročnega prilagajanja;
- dokazna sled ostane popolna, shramba pa se ne povečuje z raw podatki.

**Odvisnosti:** Faza 3.5, W1, W3, W9.

#### Infrastruktura W5/W6 — samo ob izmerjenem triggerju

Migracija SQLite → DuckDB/Parquet, 10M+ zapisi, particioniranje in compiled
jedra niso cilj razumevanja. Aktivirajo se šele, ko je presežen izmerjen
proračun (5 TB, sočasni dostop, p95 nad mejo v `benchmarks/budgets.json`). Meja
ni več proza: `python -m benchmarks.run --check-performance` jo uveljavi v CI.
Do takrat ostaneta SQLite + NumPy/SciPy referenčna implementacija. ADR-0004 se
odpre šele ob tem triggerju.

### Faza 5 — Zmogljivostna jedra (5 tednov, pogojno)

**Status:** pogojno; aktivira se šele ob izmerjenem zmogljivostnem triggerju.

**Cilj:** pospešiti vroče poti na podlagi meritev, ne ugibanj.

**Dobavnine:**
- Profiling in benchmark suite za simbolično regresijo, grafe, ODE in
  iskanje po pomnilniku.
- Numba ali Rust jedra za najbolj vroče poti.
- Ozke, tipizirane FFI meje.
- Diferencialni testi: compiled jedro proti Python referenci.
- Poročilo o pospešitvah in porabi.

**Izhodni pogoj:**
- Vsaj 3× pospešitev na izmerjeni vroči poti.
- Nobene spremembe semantike; vsi diferencialni testi zeleni.
- Python referenca ostane oracle.

**Odvisnosti:** Faza 4, W6 (samo ob triggerju).

### Faza 6 — Avtonomno dolgotrajno raziskovanje (7 tednov)

**Status:** v teku; dnevnik, checkpointing, idempotentni koraki,
odobritvena vrata, kill switch, revizijska sled, trajni prioritetni
razporejevalnik z obnovitvijo po padcu, supervisor z meritvijo MTTR,
`ContinuousResearcher` v produkcijski poti, metakognitivni zapisi na cikel in
korak, naslednje vprašanje z razlogom, omejeno pozabljanje in per-veja
proračun (`BranchLimit`) so izvedeni. Sledi validiran 7-dnevni neprekinjen
zagon na resničnem okolju.

**Cilj:** sistem, ki teče neprekinjeno in varno, ne le en krog na zahtevo.

**Dobavnine:**
- Razporejevalnik in čakalna vrsta raziskovalnih nalog.
- Checkpointing, obnovitev po napaki, idempotentni koraki.
- Upravljanje virov (RAM, disk, VRAM) in omejitve.
- Varnostni nadzornik: prepovedane akcije, odobritvena vrata, kill switch.
- Oddaljeni strukturirani viri (NASA POWER, Open-Meteo, USGS) z allowlistom,
  `RemoteSourceResolver` in supervisorjem z meritvijo MTTR; čaka validiran
  7-dnevni zagon.
- Revizijski dnevnik vseh odločitev in intervencij.
- Človek v zanki za akcije z zunanjimi učinki.

**Izhodni pogoj:**
- 7 dni neprekinjenega delovanja na NIA-Bench.
- Obnovitev po načrtovanem in nenačrtovanem padcu.
- Nobena akcija brez revizijske sledi.
- Nobena zunanja akcija brez odobritve, kjer je ta zahtevana.

**Odvisnosti:** Faza 4, W8.

### Faza 7 — Medpodročna unifikacija in vrednotenje (5 tednov)

**Status:** v teku; skupni principi, kvalitativni znaki, kvantifikacija
kvalitativnih mehanizmov in izpeljava navzdol (`specialize`) so izvedeni.
Ostaja obsežnejše vrednotenje na več domenah.

**Cilj:** dokazati, da sistem ne gradi nepovezanih modelov, ampak mrežo
razumevanja.

**Dobavnine:**
- Omrežje mehanizmov v velikem obsegu.
- Medpodročna analogija in prenos znanja.
- Iskanje skupnih principov z nadzorom površinskih podobnosti.
- Kvalitativni mehanizmi z znaki in holdout preverjanjem; kvantifikacija
  kvalitativnega mehanizma v zakon.
- Izpeljava navzdol: `MechanismNetwork.specialize` iz skupnega principa ustvari
  in vstavi specializiran ciljni mehanizem z negotovostjo parametrov.
- NIA-Bench v1: napoved, vzročnost, intervencija, prenos, kalibracija,
  raziskovanje.
- Poročilo o NIA* izboljšanju in stopnji konfliktov.

**Izhodni pogoj:**
- Merljiv prenos med domenami brez ročnega prilagajanja.
- Stopnja konsistenčnih konfliktov pod dogovorjeno mejo.
- NIA-Bench reproducibilen in dokumentiran.

**Odvisnosti:** Faza 6, W9, W10.

### Faza 7.5 — Observation layer

**Status:** izvedena. Ta sloj je namerno zadnji: zunanje vire uporablja samo
kot generator dokazov in vprašanj o mehanizmih, ne kot zbiralnik podatkov.

**Dobavnine:**
- `nia/observation/` z eksplicitnim virom, licenco in citatom (brez
  brskalnika, crawlerja ali HTML-ja);
- vsak prevzem gre skozi `observation → hipoteza o mehanizmu → preverjanje /
  ovržba`; surovi podatki se ne shranjujejo kot znanje;
- najdbe se pretvorijo v konkretna `ResearchQuestion` (popravek, dokaz,
  napoved, metakognitivna vrzel), ne v tiho shrambo;
- testi z omejenim, varnim virom in dokaz, da se surovi podatki ne arhivirajo;
- `ObservationPipeline`, `ObservationSource`, `ObservationBatch` in
  `ObservationFinding` z omejenim dokazom, indukcijo, ovržbo in
  `observation_gap`; povezava v `ContinuousResearcher` prek
  `--observe-every`/`--observe-source`.

**Izhodni pogoj:**
- vsaka zunanja observacija ima izvor, licenco, citat in SHA-256;
- nobena najdba ne ustvari mehanizma brez preverjanja;
- arhiv dokazov ostane omejen.

**Odvisnosti:** Faza 6, Faza 7, ADR-0006.

### Faza 8 — Utrjevanje in izdaja v1.0 (4 tedne)

**Status:** izvedena.  Licenca GPL-3.0-only je izbrana (ADR-0007), varnostni
pregled, upravljanje, reproducibilni paket, izdajni checklist, verzija 1.0.0
in tag-triggered CI so izvedeni.

**Cilj:** izdati stabilno, varno in dokumentirano različico.

**Dobavnine:**
- Varnostni pregled in politika ravnanja z nezaupanja vrednimi vhodi.
- Upravljavska pravila in odgovornosti.
- Posodobljeni README, ARCHITECTURE, DEVELOPMENT_PLAN, AGENTS, ADR.
- Reproduktivni paket: seedi, manifesti, benchmark poročila.
- Izdajni checklist in oznaka v1.0.
- `benchmarks/reproduce.py`, `benchmarks/release_check.py`,
  `benchmarks/reproducibility.json` in `release_report.json`.
- `SECURITY.md`, `GOVERNANCE.md`, `CHANGELOG.md`, ADR-0007 in ADR-0008.

**Izhodni pogoj:**
- Vsi checklisti zaključeni.
- Neodvisna ponovitev benchmarka.
- Dokumentacija se ujema s kodo.
- Noben znan kritičen varnostni ali podatkovni problem ni odprt.
- Licenca GPL-3.0-only je izbrana, dodana v `LICENSE`/`NOTICE` in
  zabeležena v ADR-0007.

**Odvisnosti:** Faza 7.

### Faza 9 — Evolucija mehanizmov (prvi increment izveden)

**Status:** prvi increment izveden. `nia/evolution/` vsebuje genom, variacijske
operatorje, quality-diversity arhiv, turnirsko selekcijo, rodovnik in omejen
evolucijski krog. `benchmarks/evolution_bench.py` na kontroliranem dvonivojskem
svetu (`z = sin(x²)`) dokaže, da evolucija sestavi in abstrahira dva
enonivojska mehanizma v en zakon.

**Cilj:** mehanizmi se ne le izbirajo, ampak variirajo, križajo, sestavljajo in
dedujejo; selekcija nagradi falsifikacijsko preživetje, razlagalno globino in
pokritost veljavnosti, ne le napovedi.

**Dobavnine:**
- `MechanismGenome`, `MechanismVariator`, `EvolutionArchive`, `LineageStore`,
  `EvolutionEngine`.
- Mutacija parametrov/veljavnosti/povezav, zamenjava zakona iz podatkov,
  crossover, kompozicija in abstrakcija.
- Omejeni proračuni: populacija, evaluacije, čas, resource governor, stop-switch.
- Benchmark in testi za dvonivojsko odkrivanje, selekcijo in omejitve.

**Izhodni pogoj:**
- vsak otrok je validiran mehanizem, nikoli generirana koda;
- evolucija najde kompozicijo, ki je posamezni seedi ne morejo;
- selekcija ne more zmagati samo z napovedjo;
- arhiv in rodovnik ostaneta omejena.

**Odvisnosti:** Faza 4, Faza 7.5, Faza 8.

### Faza 10 — Strukturno načrtovanje poskusov (prvi increment izveden)

**Status:** prvi increment izveden. `nia/experiment/` vsebuje strukturni EIG,
sekvenčno diskriminacijo mehanizmov in aktivno iskanje mej veljavnosti.
`benchmarks/experiment_bench.py` pokaže, da strukturni dizajn potrebuje en
poskus, kjer fiksna naključna sekvenca potrebuje tri.

**Cilj:** poskus naj razlikuje **mehanizme**, ne le oceni parametrov.

**Dobavnine:**
- `predictive_samples()`, `predictive_moments()` in `structural_information_gain()`.
- `design_discrimination()` z ranked design points in standardiziranim razhajanjem.
- `discriminate()` s sekvenčnim posteriorjem in proračunom poskusov.
- `search_validity_boundary()` z empiričnim preverjanjem deklariranega območja.
- Agenda `discriminate_mechanisms` in izvajalec z dokazom, podporo zmagovalcu
  ter proti-dokazom poražencu.

**Izhodni pogoj:**
- EIG je nad hipotezami, ne le nad parametri;
- točka, kjer se mehanizma ujemata, je neinformativna;
- brez adapterja ali bližnje opazitve se rezultat ne izmisli;
- zmagovalec in poraženec ostaneta revizijsko sledljiva.

**Odvisnosti:** Faza 9, Faza 8.

### Faza 11 — Večnivojska izgradnja, invariante in razlaga (prvi increment izveden)

**Status:** prvi increment izveden. `nia/core/coarse_grain.py`,
`nia/core/invariants.py` in `nia/core/explanation.py` so dodani;
`benchmarks/multilevel_bench.py` preveri celotno verigo.

**Cilj:** iz mikro mehanizmov zgraditi makro mehanizem, odkriti invariante in
simetrije ter razložiti spremembo, ne le napovedati.

**Dobavnine:**
- Coarse-graining z `sum`/`mean`/`first`, makro zakonom, `derived_from` in
  višjo ravnjo abstrakcije.
- `Invariant` in `Symmetry` kot prvorazredna, serializabilna polja mehanizma.
- `discover_linear_invariants()` iz ničelnega prostora in
  `discover_symmetries()` z izmenjavo vhodov.
- Kontrastivna, kontrafaktualna in poti-vzročna razlaga.
- Benchmark, ki preveri makro zakon, invarianto, simetrijo in razlago.

**Izhodni pogoj:**
- makro zakon je izpeljan iz mikro mehanizmov in preverjen na agregiranih
  podatkih;
- invarianta in simetrija sta strojno preverljivi in se serializirata;
- razlaga pove, katera sprememba prispeva, in opozori na interakcije;
- makro zakon se ne predstavlja kot dokaz emergentnosti.

**Odvisnosti:** Faza 10, Faza 9.

### Faza 12 — Grounded observation broker (prvi increment izveden)

**Status:** prvi increment izveden. `nia/observation/broker.py`,
`concepts.py` in `claims.py` so dodani; `benchmarks/observation_bench.py`
preveri celoten tok brez omrežja.

**Cilj:** iz allowlistanih strukturiranih virov zgraditi koncepte in
preverljive trditve, ne pa brskati po prostem spletu.

**Dobavnine:**
- `ObservationNeed`, `ObservationBroker`, `SourceMatch`, `BrokerResult`.
- Rangiranje virov po pokritosti vhodov, cilju in enotah; retarget samo iz
  deklariranih merjenih stolpcev.
- `ConceptGraph`/`ConceptMapper` z omejenimi vozlišči in povezavami.
- `Claim`/`ClaimExtractor`/`ClaimHypothesis`/`ClaimReport`; `check_claim()`
  loči `supported`, `refuted`, `untestable` in `declared`.
- Shranjevanje konceptnega grafa in poročila trditev v pomnilnik s SHA-256.

**Izhodni pogoj:**
- noben vir ni sprejet brez licence, citata in allowlistanega hosta;
- trditev se ne predstavi kot dejstvo brez preverjanja;
- surovi podatki se ne shranjujejo;
- konceptni graf in trditve ostaneta omejena in revizijsko sledljiva.

**Odvisnosti:** Faza 7.5, Faza 8.

### Faza 13 — Kompetence in zamenjava reprezentacije (prvi increment izveden)

**Status:** prvi increment izveden. `nia/metacognition/competence.py`,
`representation.py` in `gaps.py` so dodani; `benchmarks/competence_bench.py`
preveri izbiro operatorja, diagnozo in usmerjanje vrzeli.

**Cilj:** sistem naj ve, kateri operator deluje v katerem režimu, in naj ob
nezadostni reprezentaciji predlaga ter izvede zamenjavo — ali pošteno vrne
`blocked`.

**Dobavnine:**
- `Regime`, `CompetenceOutcome`, `CompetencePrediction`, `CompetenceModel` z
  omejenim številom zapisov in serializacijo.
- `RepresentationAttempt`, `RepresentationChange`, `RepresentationDiagnosis`.
- `diagnose_representation()`, `build_derived_data()`,
  `rewrite_to_original()`, `representation_profile()`.
- `GapAction`/`route_gap()`/`route_gaps()`.
- `representation_gap` v `SelfModel`, `change_representation` v agendi in
  izvajalcu; izvajalec zamenja le, če nova različica premaga trenutno kakovost.

**Izhodni pogoj:**
- model kompetenc ne trdi uspeha pri nizki gotovosti;
- diagnoza loči `adequate`, `ambiguous` in `insufficient`;
- sprememba reprezentacije je izvršljiva in ohrani originalne vhode;
- če boljša reprezentacija ne obstaja, se zabeleži vrzel in vrne `blocked`.

**Odvisnosti:** Faza 9, Faza 10, Faza 12.

### Faza 14 — Understanding benchmark (izveden)

**Status:** izveden. `benchmarks/understanding_bench.py` meri šest nalog
razumevanja proti prediction-only baselineu.

**Cilj:** dokazati, da napoved ni dovolj; mehanizem mora intervenirati,
abducirati, komponirati, prenesti in priznati nevednost.

**Dobavnine:**
- Intervencijska ekstrapolacija pod confounderjem.
- Kontrafaktualna pravilnost z abdukcijo.
- Prenos na premaknjen režim.
- Kompozicija dveh zakonov.
- Kalibracija “ne vem” zunaj porazdelitve.
- Sample efficiency pri majhnem številu vzorcev.
- Polinomski prediction-only baseline, ki ne more zmagati.

**Izhodni pogoj:**
- mehanizem prestane vseh 6 nalog;
- baseline prestane največ 1;
- rezultat je ekspliciten, ne skrit v eni napovedni metriki.

**Odvisnosti:** Faza 10, Faza 11, Faza 13.

### Faza 15 — Zapiranje vrzeli v continuous toku (izvedeno)

**Status:** izvedeno. Zaprte so preostale vrzeli iz revizije: cikel plan,
spremembe mreže, hierarhični audit, resource-triggered pozabljanje, novi tipi
vprašanj, evolucija v continuous toku, NIA* utezi in CLI.

**Dobavnine:**
- `ContinuousResearcher` beleži načrt cikla, hipoteze, zavrnitve, spremembe
  mreže in hierarhični audit.
- `--max-log-records` omeji in-memory dnevnik; JSONL sidecar ostane trajen.
- Agenda: `compress_for_understanding`, `cross_level_consistency`,
  `evolve_mechanisms`.
- Izvajalec: kompresija, cross-level audit in omejena evolucija z namestitvijo
  le ob izboljšanju.
- ResourceGovernor sproži pozabljanje pri 80 % diska/RAM.
- CLI: `--continuous`, `--status`, `--explain`.
- NIA* utezi: prediction 0.4, causal 1.8, transfer 1.5, intervention 1.8,
  inconsistency 1.8, explanatory depth 1.5, discount 0.6; baseline regeneriran.

**Izhodni pogoj:**
- vsak cikel pove, kaj dela, kaj zavrže in zakaj;
- spremembe mreže so revizijsko sledljive;
- evolucija in kompresija sta del cikla, ne le ločena benchmarka;
- resource pritisk sproži pozabljanje;
- vsi ukazi so dokumentirani in testirani.

**Odvisnosti:** Faze 8–14.

### Faza 16 — Odprti svet: Open World Observer (prvi increment izveden)

**Status:** prvi increment izveden. `nia/web/` omogoča odprt internet brez
allowliste, s prvim realnim stikom: HTML/JSON-LD/tabele/linki, trditve in
konceptni graf. Continuous dobi `--web-seed` in sorodne zastavice.

**Cilj:** NIA ne sme biti zaprta v allowlisto ali sintetične svetove; mora
opazovati odprti svet in svoje trditve preverjati.

**Dobavnine:**
- `WebPolicy` (robots, rate, SSRF, max bytes/content types, brez poverilnic).
- `WebFetcher` (odprt HTTPS, SHA-256, redirect cap, provenance).
- `WebPage` (title/meta/links/JSON-LD/tables/excerpt; brez shranjevanja HTML).
- `WebObserver` (seed + link following; sitemap/RSS je naslednji korak, globina/širina, konceptni graf).
- Web claims z provenance; kandidati, ne resnice.
- CLI `nia.web` in continuous `--web-seed`/`--web-observe-every`.
- ADR-0010, ki razveljavi staro prepoved brskalnika/HTML.

**Izhodni pogoj:**
- noben prevzem ne obide robots/rate/SSRF;
- nobena stran se ne shrani v celoti;
- vsaka trditev ima URL in SHA-256;
- proza je označena kot neustrukturirana; reader je lahko le ne-jedrni senzor.

**Odvisnosti:** Faza 12, Faza 15.

### Faza 17 — Domenske seje in indukcija iz sveta (prvi increment izveden)

**Status:** prvi increment izveden. `nia/domain/` vsebuje trajne seje,
indukcijo iz web tabel, predlaganje poskusov, principe in CLI.

**Cilj:** iz odprtega sveta zgraditi domensko razumevanje, ki se ohrani med
zagoni in se poveže z drugimi domenami.

**Dobavnine:**
- `DomainSession`/`DomainStore` s shranjevanjem, nalaganjem in resume.
- `ClaimTableBuilder` in `MechanismInducer` z validacijo, napovedmi in
  omejitvijo “web-derived candidate”.
- `ExperimentProposer` za mejne probe, miselne eksperimente, diskriminacijo
  in meritve.
- `PrincipleBuilder` za meddomenske principe in povezave.
- `OpenDomainSession` z omejenim ciklom, hierarchy auditom in shranjevanjem.
- CLI `--enter-domain`, `--resume-domain`, `--domain-status`.

**Izhodni pogoj:**
- seja se shrani in nadaljuje;
- vsak induciran mehanizem ima pogoje veljavnosti in napovedi;
- web-only mehanizem se ne promovira brez neodvisne podpore;
- meddomenski princip zahteva skupno strukturo in poravnavo.

**Odvisnosti:** Faza 13, Faza 16.

### Faza 18 — Lokalni brskalnik Selenium (prvi increment izveden)

**Status:** izveden adapter in avtonomno iskanje; resnični zagon zahteva
lokalni Chrome/Firefox in Selenium.

**Dobavnine:**
- `BrowserPolicy` (Chrome/Firefox, headless/headed, ločen profil privzeto).
- `SeleniumBrowser` (lokalni brskalnik, rendered HTML, iskalni rezultati).
- `BrowserObserver` (search → open → extract → follow, brez ročnih seedov).
- CLI `--browser`, `--browser-profile`, `--use-existing-profile`, `--headed`,
  `--search-engine`, `--search-query`.
- `--enter-domain` brez `--seed` generira poizvedbe iz imena domene.
- ADR-0011.

**Izhodni pogoj:**
- brez Selenium se javi `BrowserUnavailable`, ne tiho;
- osebni profil le z eksplicitnim opt-inom;
- brskalnik vrne samo rendered HTML; NIA ga obdela in ovrže;
- iskalni rezultati napolnijo frontier brez ročnih seedov.

**Odvisnosti:** Faza 16, Faza 17.

## 6. Metrike in izhodna vrata

Vsaka faza mora poročati naslednje kategorije. Če kategorija ni relevantna,
mora to eksplicitno navesti in utemeljiti.

| Kategorija | Metrika | Ciljna smer |
| --- | --- | --- |
| Pravilnost | testi, property testi, diferencialni testi | vsi zeleni |
| Napoved | normaliziran RMSE | čim nižje |
| Kalibracija | ECE, empirična pokritost | ECE < 0,05; pokritost ±0,03 |
| Vzročnost | strukturna Hammingova razdalja | čim nižje |
| Intervencija | napaka interventnega povprečja | pod dogovorjeno mejo |
| Kontrafaktual | napaka kontrafaktualnega povprečja | pod dogovorjeno mejo |
| Prenos | RMSE na premaknjenem okolju | čim nižje |
| Konsistenca | stopnja konfliktov | čim nižje |
| Raziskovanje | EIG, entropija posteriorja, število vzorcev | čim višja EIG, čim nižja entropija |
| Kompresija razumevanja | velikost mehanizma, število entitet/zakonov/parametrov, ohranjen NIA* | čim manjši model z enako/boljšo oceno |
| Zmogljivost (pogojno) | zakasnitev p95, throughput, RAM, disk, VRAM | v okviru proračuna; aktivira se ob triggerju |
| Avtonomija | uptime, MTTR, človeške intervencije | čim višji uptime, čim nižji MTTR |
| Reproducibilnost | deterministično poročilo iz seedov | vedno ponovljivo |

## 7. Tveganja in mitigacije

| Tveganje | Verjetnost | Vpliv | Mitigacija | Sprožilec |
| --- | --- | --- | --- | --- |
| Scope creep | visoka | visok | faze z izhodnimi pogoji; zamrznitev obsega faze | nova zahteva brez milestone |
| Shramba kot cilj | visoka | visok | Faza 4 meri razumevanje, ne bajtov; migracija le ob izmerjenem triggerju | vsaka zahteva po več shrambe brez merjene potrebe |
| Slaba kakovost podatkov | visoka | visok | validacija, enote, provenance, karantena | >5 % neveljavnih vrstic |
| Uhajanje referenčne resnice | srednja | kritičen | strogi adapterji, testi uhajanja | vsak sum na pretirano natančnost |
| Napačna vzročna identifikacija | srednja | kritičen | strukturne predpostavke, občutljivost, intervencijski testi | konflikt med grafom in podatki |
| Prepočasno delovanje | srednja | srednji | profiliranje, compiled jedra, omejitve | p95 nad proračunom |
| Varnostni incident | nizka | kritičen | izolacija, odobritve, kill switch, revizija | neodobrena zunanja akcija |
| Upravljavska nedorečenost | srednja | visok | politika, odgovornosti, človek v zanki | akcija z zunanjim učinkom |
| Vzdrževalna kompleksnost | srednja | srednji | ADR, testi, dokumentacija, majhne javne površine | več kot 2 tedna brez zelenega CI |
| Odvisnost od knjižnic | srednja | srednji | verzioniranje, oracle testi, nadomestni načrt | breaking change v ključni knjižnici |

## 8. Backlog z prioritetami

Prioritete: **P0** = nujno za prvi vertikalni rez; **P1** = nujno za
avtonomni sistem; **P2** = optimizacija in utrjevanje.

**Stanje:** P0-01–P0-05 so zaključeni v Fazi 0. P0-06–P0-10 so zaključeni v
Fazi 1. P1-01–P1-03 so zaključeni v Fazi 2. P1-04–P1-05 so zaključeni v
Fazi 3. Faza 3.5 je zaključila uskladitev z vrhovno vizijo. **Faza 4 je
kompresija in konsolidacija razumevanja, ne shramba.** P1-10, P1-11, P1-12 in
P1-13 so zaključeni. Faza 6 je v teku: prvi increment avtonomije je
izveden; P1-14 je zaključen (lokalni scheduler + recovery), P1-15 je izveden
(7-dnevni supervisor, samodejna obnovitev, MTTR) in čaka validiran zagon.
Faza 7.5 (observation layer) je izvedena. Faza 8 (utrjevanje in izdaja
v1.0) je izvedena; licenca GPL-3.0-only je izbrana in zabeležena v
ADR-0007. P1-06 in P1-07 se odpreta šele ob izmerjenem triggerju (5 TB,
sočasni dostop).

| ID | Naloga | Tok | Prioriteta | Sprejemljivost |
| --- | --- | --- | --- | --- |
| P0-01 | CI za Python 3.11–3.13, pytest, pyflakes | W10 | P0 | zelen CI |
| P0-02 | `mypy` strict za javni API | W1 | P0 | brez napak |
| P0-03 | Hypothesis property testi za 4 invariante | W1/W2 | P0 | vsi zeleni |
| P0-04 | Benchmark harness in baseline JSON | W9 | P0 | ponovljivo |
| P0-05 | Profiling `ResearchLoop` in simbolične regresije | W6 | P0 | poročilo |
| P0-06 | Branje CSV/Parquet/Arrow + shema/enote | W4 | P0 | validacija |
| P0-07 | Register datasetov in provenance | W4 | P0 | metapodatki |
| P0-08 | Preverjanje uhajanja referenčne resnice | W4 | P0 | testi uhajanja |
| P0-09 | En resničen dataset od začetka do konca | W4/W9 | P0 | reproducibilno poročilo |
| P0-10 | NIA-Bench | W9 | P0 | vsaj 3 naloge |
| P1-01 | Večparametrska simbolična regresija | W3 | P1 | benchmark zakoni |
| P1-02 | Dimenzijska analiza in omejitve enot | W3 | P1 | veljavne enote |
| P1-03 | SINDy-style odkrivanje ODE | W3 | P1 | obnovljene ODE |
| P1-04 | Nelinearni aditivno-šumni SCM | W2 | P1 | napake v mejah |
| P1-05 | Front-door in instrumentalne spremenljivke | W2 | P1 | identifikacijski testi |
| P1-06 | DuckDB/Parquet backend | W5 | P2 (pogojno) | šele ob 5 TB/sočasnosti |
| P1-07 | Provenance na ravni zapisa | W5 | P2 (pogojno) | šele ob triggerju |
| P1-08 | Razporejevalnik in checkpointing | W8 | P1 (zaključeno: lokalni scheduler) | obnovitev |
| P1-09 | Varnostni nadzornik in odobritvena vrata | W8 | P1 (delno: odobritve, revizija) | revizijski dnevnik |
| P1-14 | Dolgotrajni razporejevalnik in obnovitev po padcu | W8 | P1 (delno: lokalni scheduler + recovery) | 7 dni neprekinjenega delovanja |
| P1-15 | 7-dnevni supervisor, samodejna obnovitev in MTTR | W8 | P1 (delno: supervisor + MTTR; čaka validiran 7-dnevni zagon) | 7 dni uptime, merljiv MTTR |
| P1-10 | Medpodročni benchmark prenosa | W9 | P1 (zaključeno) | merljiv prenos |
| P1-11 | Kompresija in konsolidacija mehanizmov | W1/W3 | P1 (zaključeno) | manjši model z enako/boljšo NIA* oceno |
| P1-12 | Medpodročna unifikacija in prenos | W9 | P1 (zaključeno) | merljiv prenos brez ročnega prilagajanja |
| P1-13 | Politika minimalne dokazne sledi | W5/W1 | P1 (zaključeno) | dokazna sled brez kopičenja surovih podatkov |
| P2-01 | Compiled jedra (Numba/Rust) | W6 | P2 | 3× pospešitev |
| P2-02 | GPU surrogati (4 GB VRAM) | W6 | P2 | pospešitev brez LLM |
| P2-03 | Gosto semantično iskanje | W5 | P2 | boljše parafraze |
| P2-04 | Formalne invariante (TLA+/Lean) | W10 | P2 | dokazani invarianti |
| P2-05 | Izdaja v1.0 | W10 | P2 (izvedeno) | release checklist |

## 9. Ekipa in vloge

| Vloga | Odgovornost |
| --- | --- |
| Arhitekt | skladnost z vizijo, ADR, pregled semantike |
| Vzročni/ML inženir | SCM, identifikacija, kontrafaktuali, indukcija |
| Podatkovni inženir | zajem, shema, enote, provenance, kakovost |
| Zmogljivostni inženir | profiliranje, jedra, FFI, GPU |
| Varnostni/upravljavski inženir | izolacija, odobritve, revizija, politika |
| QA/reproducibilnost | testi, benchmarki, izdajni checklist |
| Domenski strokovnjak | validacija pomena in mej modelov (občasno) |

Če je razvijalec en sam, je vrstni red faz obvezen: 0 → 1 → 2 → 3 → 3.5 →
3.7 → 3.8 → 4 → 6 → 7 → 8. Faza 5 ter W5/W6 se aktivirata šele ob izmerjenem
triggerju.
Vzporedno se lahko izvajata le W9 (benchmarki) in W10
(dokumentacija).

## 10. Odprta vprašanja in ADR

| ADR | Vprašanje | Možnosti | Rok |
| --- | --- | --- | --- |
| ADR-0001 | Baseline arhitektura in omejitve | trenutno jedro + faze | Faza 0 |
| ADR-0002 | Prvi resnični dataseti | sprejeto: `trees` + `airfoil` (`docs/adr/ADR-0002-real-datasets.md`) | Faza 1 — zaključeno |
| ADR-0003 | Predstavitev nelinearnega SCM | sprejeto: aditivno-šumni Gaussov SCM (`docs/adr/ADR-0003-nonlinear-scm.md`) | Faza 3 — zaključeno |
| ADR-0004 | Shramba v velikem obsegu | odloženo do izmerjenega triggerja; DuckDB/Parquet vs PostgreSQL | ob triggerju |
| ADR-0005 | Compiled runtime | Rust vs Numba vs Julia | Faza 5 |
| ADR-0006 | Model odobritev in varnosti | sprejeto: privzeto zavrni zunanje akcije, dnevnik in checkpointi (`docs/adr/ADR-0006-autonomy-safety.md`) | Faza 6 — prvi increment |
| ADR-0007 | Licenca in upravljanje | sprejeto: GPL-3.0-only; `LICENSE` in `NOTICE` | Faza 8 — zaključeno |
| ADR-0008 | Izdajna vrata in reproducibilnost | sprejeto: funkcionalni digesti, release_check, tag CI | Faza 8 — zaključeno |
| ADR-0009 | Neaditivni invertibilni SCM in MCMC | sprejeto: `InvertibleSCM`, eksaktna/MCMC abdukcija, nelinearna občutljivost (`docs/adr/ADR-0009-nonadditive-scm.md`) | Faza 3.7 — zaključeno |
| ADR-0012 | Epistemska, gramatična in evalvacijska razširitev | sprejeto: uteženo konformno, masni zakon, nove agende, lifecycle, external bench, proza-senzor (`docs/adr/ADR-0012-epistemic-grammar-and-evaluation.md`) | Faza 3.7 — zaključeno |
| ADR-0013 | Osemstopenjska vrata razumevanja | sprejeto: `UnderstandingGate`, stroga promocija, revizija sklepanja, `understood`/`not_understood`/`refuted` (`docs/adr/ADR-0013-understanding-gate.md`) | Faza 3.8 — zaključeno |

## 11. Prvi sprint (2 tedna)

**Cilj:** zakleniti baseline in pripraviti merljivo izhodišče za Fazo 1.

**Status:** naloge 1–7 so izvedene; prvi zagon CI na GitHubu je edina
preostala zunanja potrditev.

**Naloge:**
1. [x] Vzpostavi CI (GitHub Actions) za Python 3.11–3.13: `pytest`,
   `pyflakes`, `mypy` (`.github/workflows/ci.yml`).
2. [x] Dodaj `mypy` strict konfiguracijo in odpravi napake na `nia/` in
   `benchmarks/` (`pyproject.toml`).
3. [x] Dodaj `hypothesis` property teste za:
   - roundtrip mehanizma (`to_dict`/`from_dict`),
   - SCM kontrafaktualno konsistentnost,
   - serijalizacijo Gaussovih in empiričnih porazdelitev,
   - d-separacijo na znanih grafih.
4. [x] Zgradi `benchmarks/run.py`, ki izmeri `ResearchLoop`, simbolično
   regresijo, iskanje po pomnilniku in prilagajanje nihala ter zapiše JSON.
5. [x] Profiliraj `ResearchLoop`, simbolično regresijo in iskanje po
   pomnilniku; zapiši poročilo.
6. [x] Napiši ADR-0001.
7. [x] Posodobi README/ARCHITECTURE z baseline meritvami.

**Sprejemljivost:**
- CI zelen na vseh podprtih verzijah — *workflow pripravljen; prvi zagon
  na GitHubu.*
- `mypy` brez napak na `nia/` in `benchmarks/` — *izpolnjeno lokalno.*
- Property testi zeleni — *izpolnjeno.*
- Baseline JSON je shranjen in ponovljiv — *izpolnjeno.*
- ADR-0001 je zaključen — *izpolnjeno.*
- Nobena obstoječa funkcija ni oslabljena — *izpolnjeno; 228 testov.*

## 12. Povezave

- `README.md` — uporabniški pregled in hiter začetek.
- `docs/ARCHITECTURE.md` — preslikava vizije v kodo in formalne definicije.
- `AGENTS.md` — repozitorijska pravila, invariante in matrika jezikov.
- Vizija NIA — temeljna načela in meje.

## 13. Zaključek

Ta načrt ni linearen seznam nalog, ampak **pogodba o kakovosti**: vsaka faza
mora dokazati napredek z meritvami, vsaka trditev mora imeti dokaz, vsak
model mora imeti meje veljavnosti. Če faza ne doseže izhodnega pogoja, se ne
preide naprej; namesto tega se zabeleži odstopanje in načrt se popravi.

NIA ne bo dokončana, ko bo vedela vse. Bila bo dokončana, ko bo **zanesljivo
znala odkrivati, preverjati in popravljati svoje razumevanje** — in ko bo to
počela varno, pregledno in ponovljivo. Uspeh se ne meri v zapisih, bajtih ali
shranjenih primerih, ampak v pravilno pojasnjeni realnosti z manjšim modelom.
