# ADR-0012 — Epistemska, gramatična in evalvacijska razširitev

- **Status:** sprejeto (Faza 3.7)
- **Datum:** 2026-12-06
- **Povezave:** `nia/metacognition/conformal.py`,
  `nia/discovery/parametric.py`, `nia/core/invariants.py`,
  `nia/discovery/sindy.py`, `nia/domains/chemistry.py`,
  `nia/research/agenda.py`, `nia/research/execution.py`,
  `nia/core/mechanism.py`, `nia/core/network.py`, `nia/memory/store.py`,
  `benchmarks/external_bench.py`, `nia/web/prose.py`,
  `docs/adr/ADR-0009-nonadditive-scm.md`

## Kontekst

ADR-0009 je zaprl vzročno vrzel z neaditivnim invertibilnim SCM.  Ostale
vrzeli med vizijo in kodo so bile: kalibracija pod spremembo porazdelitve,
razdelitev epistemske in aleatorične negotovosti za nelinearne modele, širša
gramatika odkritja, nova deterministična raziskovalna vprašanja, življenjski
cikel mehanizmov, neodvisno vrednotenje in proza kot ne-jedrni senzor.

## Odločitve

### 1. Kalibracija pod spremembo porazdelitve

`nia/metacognition/conformal.py` doda uteženo split-conformal napoved
(Tibshirani et al.): razmerje gostot `p_test(x)/p_calibration(x)` se oceni z
ridge logistično regresijo, kalibracijski ostanki se utežijo, uteženi kvantil
pa vključi tudi utež testne točke.  `MechanismConformal` ovije izvršljiv
mehanizem v interval, ki ima finite-sample pokritost.  To ni garancija za
poljubno porazdelitev; je garancija pod eksplicitno ocenjenim razmerjem gostot.

### 2. Epistemska in aleatorična negotovost

`decompose_predictive_variance` razdeli napovedno varianco na
`g^T C g` (epistemska, parameter) in rezidualni šum (aleatorična).
`decompose_ensemble` uporabi med-člansko varianco kot epistemsko in povprečno
znotraj-člansko varianco kot aleatorično.  `ParametricModel.predictive_components`
to uporabi neposredno; poročanje same vsote ni več dovolj.

### 3. Širša gramatika

- `fit_mass_action` išče `rate = k * Π c_i^{n_i}` z nenegativnimi celimi
  redovi.  V `parametric_regression` se doda le za več reaktantov, ker je
  enoreaktantski masni zakon že potenčni zakon.
- `classify_form` prepozna `mass_action` kot ločeno strukturno obliko.
- `discover_polynomial_invariants` išče ničelni prostor centrirane knjižnice
  monomov in tako najde invariante, kot je `x^2 + v^2 = const`.
- `local_polynomial_derivative` nadomesti centralne razlike z lokalnim
  polinomskim prileganjem, ki deluje tudi pri neenakomernih časih.

### 4. Nova raziskovalna vprašanja

Agenda ostaja deterministična in pravilo-based.  Dodana so tri konkretna
pravila z izvršljivimi handlerji:

- `probe_validity_boundary` — empirično preveri deklarirano območje veljavnosti
  in ga po potrebi zoži;
- `resolve_level_conflict` — zabeleži konkretno neskladje med nivoji kot
  protidokaz in omejitev;
- `merge_mechanisms` — združi dve povezani aktivni mehanizmi v enega.

Agenda ne dovoli poljubnih vprašanj onkraj tabele; vsako novo pravilo je
deterministična veja z lastnim handlerjem.

### 5. Življenjski cikel mehanizmov

`Mechanism.diff` vrne strukturirano razliko (entitete, zakoni, parametri,
povezave, pogoji, napovedi).  `Mechanism.merge` združi dve aktivni mehanizmi in
zavrne vsak tihi konflikt (zakon, izhod, enota, entiteta, pogoj, napoved,
invarianta, simetrija).  `MemoryStore.propagate_confidence` spremeni salienco
in poveže dokaz kot `supports`/`contradicts`; `MechanismNetwork.propagate_confidence`
razširi spremembo na odvisnike z upadanjem.

### 6. Neodvisno vrednotenje

`benchmarks/external_bench.py` uporabi priložene resnične meritve in
**held-out** delitev.  Mehanizem se primerja s konstantno in OLS osnovo.
`trees` mora prestati vse kriterije; `airfoil` sme pošteno pasti, a mora še
vedno premagati konstantno osnovo in to jasno zapisati.  Pragovi so v
`benchmarks/external_baseline.json` in so del `release_check`.

### 7. Proza kot senzor

`nia/web/prose.py` je deterministični senzor, ki iz omejenega odseka besedila
izlušči `quantity ... value unit` trditve.  Vsaka trditev je `record` z
`candidate=True`, confidence 0.3 in omejenim besednjakom enot.  Senzor ne
izvaja vsebine, ne uporablja LLM in ne vstavi mehanizma.

## Utemeljitev

- Vsaka razširitev je merljiva in ima test; nobena ni placeholder.
- Negotovost je eksplicitna in razložena, ne skrita v eni številki.
- Gramatika se širi z novimi strukturiranimi operatorji, ne z nevronskim
  učenjem.
- Agenda ostaja deterministična in revizijsko sledljiva.
- Neodvisno vrednotenje ne more biti uglašeno na testno množico.
- Proza ostaja senzor, nikoli jedro.

## Posledice

**Pozitivne:** kalibracija je poštena pod znanim premikom; negotovost ima
izvor; kemijska kinetika in nelinearne invariante so v gramatiki; mehanizmi se
lahko varno združujejo in ojačijo zaupanje; resnični podatki imajo neodvisno
preverjanje; besedilo prispeva le kandidate.

**Cena:** uteženo konformalno napoved je odvisna od ocene razmerja gostot;
masni zakon je omejen na cele rede in štiri reaktante; MCMC in občutljivost sta
računsko dražja; `airfoil` ostaja poštena omejitev gramatike; proza pokrije le
eksplicitne numerične stavke.

## Alternativne možnosti

| Možnost | Odločitev | Razlog |
| --- | --- | --- |
| Neuteženo konformalno napoved pod premikom | zavrnjeno | Garancija exchangeability ne velja. |
| Ena sama negotovostna številka | zavrnjeno | Skrije razliko med pomanjkanjem podatkov in šumom. |
| Nevronski bralec proze | zavrnjeno | Krši invarianto „brez LLM v jedru“. |
| Poljubna nova vprašanja agende | zavrnjeno | Agenda mora ostati deterministična in revizijska. |
| Uglaševanje na testni del external benchmarka | zavrnjeno | Uniči neodvisnost vrednotenja. |

## Pregled

ADR se pregleda ob naslednji širitvi gramatike, ob prehodu na večje število
latentnih confounderjev ali ko external benchmark dobi nove resnične datasete.
