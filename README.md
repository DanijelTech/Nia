# NIA — Native Intelligence Architecture

NIA je na mehanizmih temelječ, vzročni in samopreverljiv razumski stroj. Ni
jezikovni model in ne napoveduje naslednjega tokena. Njegova osnovna enota
znanja je izvršljiv **mehanizem**: entitete, relacije, zakoni, vzročne
povezave, pogoji veljavnosti, ovržljive napovedi, dokazi, negotovost
parametrov in znane omejitve. Sistem inducira mehanizme iz opazovanj, jih
preizkuša po različnih okoljih, poskuša jih ovreči in med konkurenčnimi
mehanizmi izbira z eksplicitno ciljno funkcijo.

Zasnova sledi enemu pravilu nad vsemi drugimi: **razumeti, ne zapomniti**.
Mehanizem mora znati napovedovati pod spremenjenimi pogoji, podpirati
intervencije in kontrafaktuale ter razkriti, kje ni veljaven. Model, ki samo
reproducira podatke, na katerih je bil prilagojen, je zavrnjen.

> **Vrhovna usmeritev:** `docs/VISION.md`. NIA ne sme biti sistem, ki ve čim
> več o svetu; biti mora sistem, ki razume, zakaj in kako svet obstaja ter
> deluje. Podatki so dokazno gradivo, napoved ni dokaz razumevanja, benchmark
> ni namen. Če koda ali načrt odstopata od vizije, se popravi koda ali načrt —
> ne vizija.

## Kaj je implementirano

Ta repozitorij je popolna, izvedljiva Python implementacija jedra
arhitekture NIA. Vsak spodnji modul vsebuje resnične algoritme s testi; ni
placeholderjev, stubov ali simuliranih rezultatov.

| Sposobnost (vizija §4) | Implementacija |
| --- | --- |
| 4.1 Zaznavanje zakonitosti in invariantnosti | `nia/discovery/invariance.py`, `nia/discovery/symbolic.py`, `nia/core/network.py` |
| 4.2 Razumevanje vzročnosti | `nia/causal/graph.py` (d-separacija, backdoor množice), `nia/causal/scm.py` (do-račun, kontrafaktuali), `nia/causal/nonlinear.py`, `nia/causal/invertible.py` (neaditivni SCM, MCMC abdukcija, občutljivost), `nia/causal/discovery.py` (PC) |
| 4.3 Univerzalna načela | `nia/core/network.py` (`find_shared_structure`, vzročni motivi), `nia/discovery/symbolic.py` (`classify_form`, `mass_action`), `nia/core/invariants.py` (polinomske invariante) |
| 4.4 Notranji modeli in simulacija | `nia/core/mechanism.py`, `nia/models/dynamical.py` (RK4 ODE, prilagajanje) |
| 4.5 Samostojno odkrivanje | `nia/research/loop.py`, `nia/research/falsification.py` |
| 4.6 Metakognicija in prepoznavanje neznanega | `nia/metacognition/` (kalibracija, utežena konformalna napoved pod premikom, epistemična/aleatorična razdelitev, novost, konflikt) |
| 4.7 Medpodročno povezovanje | `nia/core/network.py` (`cross_domain_links`, `unify`, `build_hierarchy`), `nia/domains/` (idealni plin, elektrika, kemijska kinetika, Darcyjev tok, nihalo) |
| 4.8 Večnivojsko razumevanje | `Mechanism.abstraction_level`, `derived_from`, `explain_from_deeper_principles`, `detect_inconsistencies_across_levels` |
| 4.9 Opazovanje sveta | `nia/observation/` (omejeni dokazi, indukcija in ovržba, vprašanja) |
| 4.10 Kvalitativni mehanizmi | `QualitativeRelation`, `nia/discovery/qualitative.py`, `quantify_mechanism` |
| 4.11 Evolucija mehanizmov | `nia/evolution/`, `benchmarks/evolution_bench.py` |
| 4.12 Strukturni poskusi | `nia/experiment/`, `benchmarks/experiment_bench.py` |
| 4.13 Večnivojska izgradnja | `nia/core/coarse_grain.py`, `invariants.py`, `explanation.py` |
| 4.14 Grounded observation broker | `nia/observation/broker.py`, `concepts.py`, `claims.py` |
| 4.15 Kompetence in reprezentacija | `nia/metacognition/competence.py`, `representation.py`, `gaps.py` |
| 4.16 Understanding benchmark | `benchmarks/understanding_bench.py` |
| 4.17 Neprekinjena observabilnost | `ContinuousResearcher`, `VerboseJournal`, `--status`, `--explain` |
| 4.18 Življenjski cikel mehanizmov | `Mechanism.diff/merge`, `MemoryStore.propagate_confidence`, `MechanismNetwork.propagate_confidence` |
| 4.19 Neodvisno vrednotenje | `benchmarks/external_bench.py`, `benchmarks/external_baseline.json` |
| 4.20 Proza kot senzor | `nia/web/prose.py` (deterministične kandidatne trditve, brez LLM) |

## Izdaja 1.0.0

Prva izdaja je označena v `CHANGELOG.md` in `docs/RELEASE_NOTES_v1.0.md`.
Izdajna vrata so strojno preverljiva:

```bash
python -m benchmarks.release_check --full
python -m benchmarks.reproduce --check
```

- `benchmarks/release_report.json` beleži vsak prehod (verzija, dokumenti,
  baseline, NIA-Bench, law, causal, external, reproducibilnost, pytest,
  pyflakes, mypy).
- `benchmarks/reproducibility.json` beleži okolje in funkcionalne digeste
  (brez strojno odvisnih časov).
- `docs/REPRODUCIBILITY.md` opisuje deterministične dele in neodvisno ponovitev.
- `docs/RELEASE_CHECKLIST.md` je človeški izdajni checklist, vključno z
  oznako `v1.0.0`.

**Licenca:** **GPL-3.0-only**.  Polno besedilo je v `LICENSE`, obvestilo o
avtorskih pravicah in GPL pogojih pa v `NOTICE`.  Odločitev je zapisana v
`docs/adr/ADR-0007-license-and-governance.md` (sprejeto).  GPL-3.0 je
distribucijski copyleft; ne vsebuje AGPL klavzule o omrežni uporabi.

## Namestitev

Zahteve: Python 3.11+, NumPy, SciPy. Za razvoj in preverjanje:

```bash
pip install -e ".[test]"
# testni paket vključuje pytest, pyflakes, mypy, hypothesis in scipy-stubs
```

## Hiter začetek

Zaženi zaprti raziskovalni krog na referenčni domeni idealnega plina:

```bash
python -m nia --domain ideal_gas
```

Izpiši celotno revizijsko poročilo v JSON:

```bash
python -m nia --domain electrical --json
```

Zaženi krog na kemijski referenčni domeni (bimolekularni masni zakon):

```bash
python -m nia --domain chemical_kinetics
```

Zaženi krog na geološki referenčni domeni (Darcyjev zakon):

```bash
python -m nia --domain darcy_flow
```

Prilagodi parametre nihala iz simulirane trajektorije:

```bash
python -m nia --domain pendulum
```

Zaženi krog in takoj izvedi naslednje raziskovalno vprašanje iz agende:

```bash
python -m nia --domain ideal_gas --execute-next
```

Zaženi vertikalni rez na resničnih meritvah (brez referenčne resnice):

```bash
python -m nia --dataset trees
python -m nia --dataset airfoil --json
```

Uporabi knjižnico neposredno:

```python
import numpy as np
from nia.domains import IdealGasDomain
from nia.research import ResearchLoop

result = ResearchLoop(IdealGasDomain(), rng=np.random.default_rng(0)).run()
print(result.discovered_mechanism.description)
print(result.objective.terms.as_dict())
```

Krog odkrije `P = k·T/V`, obnovi `k ≈ 8.314`, prestane aktivno
falsifikacijo, se prenese na premaknjeno okolje, prepozna enako strukturo
`ratio_law` v Ohmovem zakonu in poroča vseh devet členov ciljne funkcije NIA*.

## Arhitektura

```
nia/
  expression.py        serijalizirajoč jezik simbolnih izrazov
  uncertainty.py       Gaussove / empirične porazdelitve, kredibilni intervali
  numerics/            linearna algebra, parcialna korelacija, entropija
  core/                Evidence, Mechanism, MechanismNetwork
  causal/              CausalGraph, LinearGaussianSCM, NonlinearSCM,
                       identifikacija (front-door/IV) in PC odkrivanje
  discovery/           invariantno vzročno napovedovanje, simbolična regresija
  models/              Bayesova linearna regresija, ODE na izrazih
  exploration/         množice hipotez, Bayesova primerjava, aktivno načrtovanje
  metacognition/       kalibracija, konformalna napoved, novost, konflikt
  consistency/         preverjanje trditev in napovedi med mehanizmi
  memory/              štiristopenjska shramba SQLite z iskanjem in promocijo
  optimize/            ciljna funkcija NIA* in vseh devet členov napake
  research/            falsifikacija, zaprti raziskovalni krog, agenda,
                       izvrševalnik, varna avtonomija in trajni razporejevalnik
  evolution/           genom mehanizma, variacija, selekcija, arhiv in rodovnik
  experiment/          strukturni EIG, diskriminacija mehanizmov in meje veljavnosti
  domains/             referenčne domene idealnega plina, Ohmovega zakona, nihala
  data/                resnični podatki: shema/enote, CSV/Parquet/Arrow, registry,
                       leakage, adapterji in podatkovni raziskovalni krog
  observation/         omejeno opazovanje allowlisted virov: dokazi, indukcija,
                       ovržba in raziskovalna vprašanja brez surovih podatkov
  resources.py         izvršljivi proračuni 32 GB RAM / 5 TB disk / 4 GB VRAM
  __main__.py          vstopna točka CLI

benchmarks/            baseline (run.py), profiling (profile.py), NIA-Bench
                       (nia_bench.py), law bench in causal bench
.github/workflows/     CI za Python 3.11–3.13: pytest, pyflakes, mypy,
                       NIA-Bench in baseline drift check
docs/VISION.md         vrhovna vizija in smer projekta
docs/adr/              arhitekturne odločitve (ADR-0001, ADR-0002, ADR-0003, ADR-0006)
```

### Mreža razumevanja

`MechanismNetwork` ni le seznam modelov:

- `replace()` ustvari novo revizijo, arhivira staro in rekurzivno invalidira
  odvisnike; nova revizija ostane aktivna;
- `invalidate()` označi model in vse, kar je od njega odvisno;
- `history()` razkrije arhiv revizij;
- `explain(quantity)` pove, kateri mehanizmi proizvajajo količino, od česa so
  odvisni in kateri dokazi jih podpirajo;
- `hierarchy()` pokaže kompozite in njihove dele;
- `build_hierarchy()` zgradi in preveri eksplicitno večnivojsko hierarhijo iz
  `derived_from` in kompozicijskih povezav; neznan starš, cikel ali napačna
  raven vržejo napako, namesto da bi nastala tiha vrzel;
- `detect_inconsistencies_across_levels()` preveri, ali mikro mehanizmi na
  projektni mreži res reproducirajo makro napovedi, in poroča relativno
  odstopanje;
- `compress_for_understanding()` poleg nevtralnih parametrov odstrani
  redundantne pogoje veljavnosti in entity brez vloge, vendar le če se
  napovedi in sprejemno območje ne spremenijo;
- `register_principle()` shrani `SharedPrinciple`, `principle_for()` in
  `has_principle()` pa preprečita ponovno unifikacijo istega para;
- `specialize(principle, train, holdout)` iz skupnega principa zgradi in
  vstavi ciljni mehanizem: vloge preslika v ciljna imena, konstante ponovno
  fitira z negotovostjo iz Jacobiana in mehanizem vstavi le, če prenos premaga
  konstantni baseline in ostane v toleranci. Tako nastane izpeljava navzdol iz
  splošnega principa v specializiran zakon;
- `abstract()` simbolično eliminira notranje spremenljivke in ustvari
  eksplicitni vmesnik (npr. `x -> y -> z` v eno zakonito zvezo `z = f(x)`);
- `ResearchExecutor` izvede naslednje vprašanje: testira napoved, zbere dokaze,
  izpelje nove napovedi, preveri skupno strukturo, zmanjša negotovost z refitom
  ali popravi model z refitom in novo revizijo. Vsako spremembo zapiše nazaj v
  pomnilnik. Za razrešitev konflikta brez neodvisnega dokaza vrne `blocked`
  z razlogom, ne ponaredka.

Medpodročna podobnost ne primerja le oznak zakonov, ampak tudi kanonično obliko
izrazov, brezdimenzijske skupine in izmerjeno kvalitativno vedenje (naraščanje,
padanje, konstantnost, ne-monotonost). Kvalitativni signal se izmeri le, kadar
ima vsak vhod zakona ekspliciten pogoj veljavnosti; sicer je označen kot
*neizmerjen* in se ne ugiba. Tako idealni plin in Ohmov zakon delita
`ratio_law`, obliko `(param * (var / var))`, isto brezdimenzijsko signaturo in
vzorec enega naraščajočega ter enega padajočega vhoda. Enote se preverjajo z
`check_mechanism_units()`.

### Mehanizem

`nia/core/mechanism.py` implementira dvanajstdelno enoto znanja iz vizije:
entitete, lastnosti, relacije, izvršljive zakone, vzročne povezave,
matematični opis, začetne in robne pogoje, pogoje veljavnosti, ovržljive
napovedi, dokaze, negotovost in omejitve. Zakoni so serijalizirajoča izrazna
drevesa, zato mehanizem preživi pot skozi pomnilnik in ostane izvršljiv.

`Mechanism.predict()` izvaja zakone v odvisnostnem redu, preverja pogoje
veljavnosti in lahko deluje v strogi način, kjer klic zunaj veljavnosti vrže
napako, namesto da vrne označen rezultat. `derive_predictions()` pretvori
točkovne napovedi v intervalne z propagacijo negotovosti parametrov prek
končnih diferenc.

### Vzročni sloj

`nia/causal/graph.py` nudi d-separacijo z moralizacijo predniškega grafa,
množice potomcev in iskanje množic za prilagoditev zadnjih vrat (backdoor). `nia/causal/scm.py`
nudi linearno-Gaussov strukturni vzročni model z eksaktnimi intervencijami
(`do`), eksaktnimi porazdelitvami kontrafaktualov (abdukcija → akcija →
napoved) in analitičnimi totalnimi vzročnimi učinki. `nia/causal/discovery.py`
implementira PC algoritem s Fisher-z testi parcialnih korelacij in Meekovimi
pravili orientacije; vrne delno usmerjen graf in nikoli ne izmisli smeri, ki
jih podatki ne morejo določiti.

### Odkrivanje

`nia/discovery/invariance.py` implementira invariantno vzročno napovedovanje
(ICP): išče podmnožice napovednikov, katerih regresijski koeficienti in
varianca ostankov sta stabilna po okoljih. Poroča presek vseh invariantnih
množic kot ocenjene vzročne starše in ne skriva praznih ali šibko napovednih
množic. `nia/discovery/symbolic.py` izvaja simbolično regresijo po omejeni
gramatiki, zaprto izračuna multiplikativno konstanto in izbira po BIC. Vrne
serijalizirajoč izraz, ki se vgradi neposredno v zakon mehanizma.

### Modeli

`nia/models/bayesian.py` je konjugirana Bayesova linearna regresija z
eksplicitno razdelitvijo aleatorične/epistemične negotovosti in marginalnim
verjetjem za primerjavo modelov. `nia/models/dynamical.py` predstavlja zvezne
mehanizme kot ODE na izrazih, jih integrira z RK4 podkoraki in prilagaja
parametre z omejenimi nelinearnimi najmanjšimi kvadrati ter negotovostjo,
izpeljano iz Jacobiana.

### Raziskovanje in metakognicija

`nia/exploration/active.py` izračuna pričakovani informacijski prispevek
(EIG) z Monte-Carlo medsebojno informacijo (Gaussove hipoteze), eksaktno
diskretno entropijo (končni izidi) in zaprto Gaussovo zasnovo (linearni
modeli). `nia/metacognition/` meri kalibracijo (ECE in empirično pokritost),
nudi razdeljeno konformalno napoved s pokritostjo na končnem vzorcu, označi vhode
izven porazdelitve z Mahalanobisovim detektorjem, loči epistemično od
aleatorične negotovosti in zazna nerazrešena konkurenčna pojasnila.
`understanding_assessment.py` loči napovedno uspešnost od razumevanja: šteje
vzročno podporo (intervencija/simulacija), intervencijske dokaze, prenos,
izpeljavo iz globljih mehanizmov, kompresijo in falsifikacijsko uspešnost;
prediction-only mehanizmi so izrecno prijavljeni. `self_model.py` vzdržuje
znane neznanke, nerazrešene konflikte, ovržene in nepreverjene mehanizme ter
prediction-only vrzeli. `unknown_detector.py` razdeli točke na `known`,
`uncertain` in `unknown` z novelty p-vrednostjo in epistemično širino.

### Pomnilnik

`nia/memory/store.py` je štiristopenjska shramba na SQLite:

1. **core** — preverjena splošna načela,
2. **specialized** — domenski mehanizmi,
3. **working** — aktivne hipoteze in stanje raziskave,
4. **evidence** — meritve in izvorna sled.

Iskanje je IDF-uteženo leksikalno ujemanje s prioritetama pomembnosti in
nedavnosti. Shramba podpira promocijo (working → specialized → core),
izpodrivanje zaradi omejene kapacitete delovnega spomina, eksaktno
deduplikacijo z ohranjeno povezavo `supersedes` in zaprtje izvorne sledi po
grafu povezav. Promocija zdaj zahteva dejansko razumevalno podporo (vzročno,
intervencijsko, prenosno, izpeljavo ali kompresijo), ne le števila dokazov.
`summarize_and_forget()` nadomesti redundantne surove dokaze s povzetkom,
poveže provenance na povzetek, ohrani dokaze, ki jih citira podprta napoved,
in izmeri sproščene bajte; mehanizmi z ovrženo napovedjo ali proti-dokazi se
ne stiskajo. Raven 4 je dokazni arhiv, ne podatkovno jezero: `Evidence.summarized()`
in `Dataset.to_evidence()` hranita največ 32 vrstic (nastavljivo) — prvo,
zadnjo, ekstreme in enakomerno zapolnitev — ter v kontekstu polne statistike
(`n_rows`, povprečje, std, min, max). Polni podatki ostanejo zunaj arhiva.
Uspeh NIA se meri z razumevanjem, ne s količino shranjenih zapisov.

### Kompresija razumevanja

NIA ne hrani večjega modela, če manjši model pojasni isto. `Mechanism.compressed()`
odstrani parameter, katerega 95% kredibilni interval vsebuje nevtralno vrednost
(1 pri množenju/potenciranju, 0 pri seštevanju) in ki nastopa samo v tej
nevtralni vlogi. Kandidat je sprejet le, če je strukturno manjši in na
projektni mreži iz pogojev veljavnosti reproducira napovedi izvirnika znotraj
tolerance. `MechanismNetwork.compress()` ga vstavi kot novo revizijo; neuspešen
poskus pusti omrežje nespremenjeno. `MechanismNetwork.compress_for_understanding()`
doda še odstranitev pogojev veljavnosti, ki jih implicira strožji pogoj, in
entitet, ki jih ne uporablja noben zakon, povezava, relacija ali enota; vsak
korak mora ohraniti napovedi in ne sme razširiti sprejemnega območja. To je
kompresija **modela zaradi razumevanja**, ne shrambe podatkov.

### Medpodročna unifikacija in prenos

`MechanismNetwork.unify(id_a, id_b)` iz dveh mehanizmov z isto globljo
strukturo zgradi `SharedPrinciple`: zakon z **vlogami** (`output`, `input_i`,
`parameter_i`) namesto konkretnih imen. Unifikacija zahteva več neodvisnih
strukturnih signalov — skupno obliko zakona, obliko izraza, vzročni motiv ali
brezdimenzijsko signaturo ter, kadar je izmerjeno, tudi kvalitativno vedenje —
in **natančno rekurzivno poravnavo** izrazov. Površinska podobnost se zavrne.

`SharedPrinciple.transfer(train, holdout)` preslika vloge v ciljne količine,
ponovno fitira samo proste konstante in izmeri napako na holdoutu. Poroča tudi
napako konstantnega baselinea; prenos je uspešen le, če je boljši od baselinea
in znotraj tolerance. Tako idealni plin prenese strukturo `P = k·T/V` v Ohmov
zakon `I = a·V/R`, kjer se fitira `a ≈ 1`.

## Zaprti raziskovalni krog

`nia/research/loop.py` izvaja desetstopenjski proces: osem faz iz vizije §6,
razširjenih z eksplicitnim testom invariantnosti med ustvarjanjem hipotez in
načrtovanjem ter s končno oceno ciljne funkcije:

1. **opazuj** — zberi učne podatke, izločeno množico in več premaknjenih
   okolij; shrani dokaze v raven 4.
2. **analiziraj** — zaženi linearni in log-linearni ICP ter PC skelet;
   pošteno poročaj kandidate, tudi ko je ICP nedoločen.
3. **oblikuj hipoteze** — induciraj konkurenčne simbolične zakone po BIC in
   oblikuj Bayesovo množico hipotez.
4. **preizkusi invariantnost** — drži vodilno funkcijsko obliko fiksno in v
   vsakem okolju ponovno oceni njeno konstanto; vzročni zakon mora to
   konstanto obdržati.
5. **načrtuj** — izberi poskus z največjim pričakovanim informacijskim
   prispevkom med konkurenčnimi hipotezami.
6. **preveri** — izvedi poskus, posodobi posterior in preveri napovedani
   interval proti opazovanim ponovitvam.
7. **kritiziraj** — aktivno ovrzi začasni mehanizem z naključnim iskanjem in
   lokalnim vzpenjanjem (hill-climbing) po območju veljavnosti ter preveri izločeno
   množico.
8. **posodobi** — priloži dokaze, validiraj, dodaj v omrežje mehanizmov,
   shrani v delovni spomin, promoviraj, ko je podprt z dokazi, in preveri
   konsistenco z neodvisno referenco tako po parametrih kot po napovedih.
9. **posploši** — izmeri napako prenosa na premaknjenem okolju in poišči
   skupno strukturo z referenčnim mehanizmom iz *druge* domene.
10. **ovrednoti** — izračunaj vsak člen ciljne funkcije NIA* in porazdelitev
    metakognitivnih statusov.

Referenčna resnica se uporablja samo za ocenjevanje in falsifikacijo, nikoli
za prilagajanje.

## Avtonomno raziskovanje

`nia/research/autonomy.py` doda varno avtonomno sejo:

- `ResearchJournal` — SQLite append-only dnevnik odločitev, izidov in
  prekoračitev virov ter checkpoint končanih nalog;
- `AutonomousResearcher` — izbere naslednje vprašanje iz agende, preveri
  odobritev, izvede korak in zabeleži izid;
- `ResearchScheduler` — trajna prioritetna čakalna vrsta z obnovitvijo po
  padcu; prekinjene interne naloge varno ponovi, prekinjene zunanje akcije
  prestavi v `needs_review` in zahteva človeško odobritev;
- `task_id_for_question()` — deterministični ID naloge za idempotentno
  nadaljevanje po ponovnem zagonu;
- `DenyExternalActions` — privzeto zavrne zunanje poskuse; interne simulacije
  in zgodovinski podatki so dovoljeni;
- `FileStopSwitch` — kill switch; seja se ustavi, ko datoteka obstaja;
- `max_steps`, `max_seconds` in `ResourceGovernor` omejujejo vsako sejo.

```bash
python -m nia --domain ideal_gas --autonomous-steps 3
python -m nia --domain ideal_gas --scheduler-steps 3
python -m nia --domain ideal_gas --scheduler-steps 3 --journal /tmp/nia.db
python -m nia --domain ideal_gas --scheduler-steps 3 --stop-file /tmp/STOP
```

Končane naloge se ob ponovnem zagonu preskočijo; prekinjene interne naloge se
varno ponovijo, prekinjene zunanje akcije pa čakajo na `resolve_review()`.
Zunanje akcije zahtevajo `--allow-external` ali lastno `ApprovalPolicy`.
Dnevnik je majhen revizijski artefakt, ne shramba podatkov.

## Ciljna funkcija NIA*

```
NIA* = argmin_M [ L(M) + αE_p + βE_c + γE_t + δE_i + εE_k + ζE_u + ηE_r
                  + θ(1 - D(M)) ]
```

| Člen | Pomen | Implementacija |
| --- | --- | --- |
| `L(M)` | kompleksnost modela | `Mechanism.complexity()` |
| `E_p` | napaka napovedovanja | normaliziran RMSE na izločenih podatkih |
| `E_c` | vzročna napaka | normalizirana strukturna Hammingova razdalja |
| `E_t` | napaka prenosa | normaliziran RMSE na premaknjenem okolju |
| `E_i` | napaka intervencije/kontrafaktuala | odstopanje interventnega povprečja |
| `E_k` | nekonsistentnost | `ConsistencyReport.penalty()` |
| `E_u` | napačna ocena negotovosti | `CalibrationReport.ece` |
| `E_r` | neučinkovitost raziskovanja | normalizirana entropija posteriorja po preverjanju |
| `D(M)` | razlagalna globina | utežena vsota vzročne, intervencijske, prenosne, izpeljavne in kompresijske podpore |

Uteži so nastavljive prek `ObjectiveWeights`; privzeto so razumevalni členi
(vzročnost, intervencija, prenos, konsistenca) težji od čiste napovedi, napaka
napovedi pa se dodatno diskontira z razlagalno globino. Model, ki samo napoveduje,
zato ne more zmagati le na podlagi fita. Vsak člen se izračuna iz konkretne
ocene; `evaluate_model()` zahteva `support_sources` in vrže napako, če manjka
zahtevani vhod, namesto da bi tiho nadomestil z ničlo.

## Referenčne domene

- `IdealGasDomain` — `P = k·T/V` z aditivnim šumom in premaknjenimi okolji.
- `OhmDomain` — `I = V/R`, strukturno enak `ratio_law`.
- `PendulumDomain` — nelinearna ODE `θ'' = -(g/L)sin θ - c θ'`;
  `sample_trajectory()` generira meritve, `fit_from_trajectory()` pa iz njih
  oceni `g/L` in dušenje z negotovostjo.

Prvi dve sta tabelarični in poganjata raziskovalni krog. Nihalo preizkusi
dinamični model in prilagajanje parametrov. Referenčne domene so po zasnovi
sintetične: nudijo referenčno resnico, da je mogoče trditve učenca objektivno
oceniti, kar bi bilo na resničnih podatkih brez referenčnega vira nemogoče.

## Resnični podatki

`nia/data/` je vertikalni rez na resničnih meritvah. Podatki nikoli ne
uporabljajo referenčne resnice; shema, enote, meje in izvor so eksplicitni.

- **Shema in validacija** (`schema.py`): vsak stolpec ima ime, enoto, vlogo
  (`input`/`target`/`context`/`time`) in neobvezne trde meje. Manjkajoči,
  dodatni, nekončni ali izvenmejni podatki so zavrnjeni.
- **Branje** (`io.py`): CSV in whitespace tabele vedno; Parquet/Arrow/Feather
  prek neobveznega `pyarrow` (`pip install -e ".[data]"`).
- **Register** (`registry.py`): SQLite register z shemo, potjo, izvorom in
  metapodatki; ne shranjuje meritev, samo provenance.
- **Leakage** (`leakage.py`): zazna vhod, ki je prepovedan ali izpeljan iz
  imena cilja, skoraj popolno korelacijo s ciljem in časovno uhajanje
  (učenje na prihodnosti).
- **Adapterji** (`adapters.py`): `SimulationAdapter`,
  `HistoricalDatasetAdapter` (ne more izvajati novih poskusov) in
  `CallableExperimentAdapter` (izvaja uporabniško podano eksperimentno
  funkcijo).
- **Oddaljeni viri** (`remote.py`): strukturirani viri vstopajo samo prek
  eksplicitnega allowlista gostiteljev (`RemotePolicy`, brez privzetega vira),
  privzeto `https`, brez poverilnic, fragmentov, neprivzetih vrat in
  preusmeritev, z trdo mejo `max_bytes`. Vsak sprejet prevzem ima SHA-256
  odtis in čas UTC; telo se obdela v pomnilniku in se ne arhivira kot surov
  podatek.
- **Allowlisted viri** (`sources.py`): `RemoteSource` deklarira URL, shemo,
  enote, licenco, citat in `CsvLayout`; `SourceRegistry` izpelje allowlist iz
  teh deklaracij in zavrne vir brez licence ali citata. `CsvLayout` obravnava
  metapodatkovno preambulo, komentarje in oznake manjkajočih vrednosti (npr.
  `-999`), ki jih oddajajo resnični znanstveni API-ji.
  `nasa_power_daily_source` zgradi dnevni vir NASA POWER z objavljenimi
  enotami in mejami. Privzete produkcijske meritve ne vključujejo zamudnih
  CERES solarnih produktov; vrstice z oznako `-999` se zavržejo in preštejejo
  v `Dataset.metadata`, ne pa tiho interpretirajo.
- **Podatkovni krog** (`pipeline.py`): observe → validate → split → discover
  → select → falsify → calibrate → evaluate. Ker ni referenčne resnice,
  poroča samo razpoložljive člene (napoved, negotovost, kompleksnost,
  raziskovanje) in izrecno navede, da so vzročnost, prenos, intervencija in
  konsistenca brez resnice neizračunljivi.

### Opazovanje zunanjega sveta

`nia/observation/` je previden vmesnik med allowlistanimi viri in mrežo
mehanizmov. Vsak prevzem ima ime vira, licenco, citat, SHA-256 in čas; surovi
podatki se nikoli ne shranjujejo. `ObservationPipeline.observe_dataset()`
najprej zmanjša opazovanje na omejen dokaz (`max_rows`, privzeto 32 vrstic s
polno statistiko), nato pa:

1. če obstoječi mehanizem pokriva shemo, ga preizkusi z
   `falsify_against_data` in zabeleži `supports` ali `contradicts`; pri
   protislovju doda proti-dokaz in vprašanje `repair`;
2. izmeri, koliko območja veljavnosti mehanizma opazovanje pokriva
   (`novelty_coverage`); velika neprekrita regija rodi vprašanje
   `gather_evidence`;
3. če mehanizem ne pokriva sheme, izvede `DataResearchPipeline` (indukcija →
   falsifikacija na holdoutu) in mehanizem vstavi le, če falsifikacija uspe;
   sicer zabeleži `observation_gap`, ki ga `SelfModel` prikaže kot
   `unexplained_observation`;
4. vrne konkretna `ResearchQuestion` (popravek, dokaz, izpeljava napovedi);
   continuous tok jih zabeleži, čakalno vrsto pa polni agenda, ki je edini
   vir razporejenih nalog.

Vgrajeni viri in manifesti ostajajo edini vhod; ni brskalnika, crawlerja ali
branja proze. `ObservationBatch` izolira napako enega vira, da ostali naprej
tečejo.

### Evolucija mehanizmov

Faza 9 uvaja `nia/evolution/`: mehanizmi postanejo **genom**, ki ga je mogoče
varirati, križati, sestavljati in selekcionirati. Evolucija je omejena in
revizijska: vsak otrok je validiran `Mechanism`, nikoli generirana koda.

- `MechanismGenome` — mehanizem + generacija, starši, izvor, mutacijski dnevnik,
  strukturni fingerprint in vedenjski deskriptor.
- `MechanismVariator` — mutacija parametrov, sprememba pogojev veljavnosti,
  dodajanje/odvzemanje vzročne povezave, zamenjava zakona iz podatkov,
  crossover, kompozicija in abstrakcija. Kompozicija se poskusi prva, kadar
  partner dopolnjuje vhode.
- `EvolutionArchive` — omejen quality-diversity arhiv, najboljši mehanizem na
  vedenjsko celico; novelty je strukturna Jaccard razdalja.
- `EvolutionEngine` — turnirska selekcija, elitizem, omejena populacija,
  proračun evaluacij/časa, stop-switch, resource governor in rodovnik.
- Selekcijska ocena ni samo napoved: 30 % napoved, 15 % kompleksnost, 25 %
  falsifikacijsko preživetje, 15 % razlagalna globina, 10 % pokritost
  veljavnosti, 5 % novost.

Kontrolirani benchmark:

```bash
python -m benchmarks.evolution_bench
```

Svet je `z = sin(x²) + šum`. Začetna mehanizma sta `u = x²` in `z = sin(u)`;
noben sam ne napove `z` iz `x`. Evolucija ju sestavi in abstrahira v en zakon.
Rezultat na tem commitu: **PASS**, `best_total ≈ 0,0807`,
`prediction ≈ 0,0141`, `derived_from` kaže na kompozicijo, 35 evaluacij,
10 generacij.

To je prvi increment evolucije, ne odprto samo-raziskovanje: evolucija
mehanizmov je varna, ker so mehanizmi podatki; evolucija kode ali operatorjev
bi zahtevala sandbox, ADR in ločeno varnostno obravnavo.

### Strukturno načrtovanje poskusov

Faza 10 uvaja `nia/experiment/`: poskus ne služi več samo oceni parametra,
ampak **razlikovanju mehanizmov**.

- `structural_information_gain()` izračuna pričakovano zmanjšanje entropije
  nad diskretno množico hipotez. Točka, kjer se zakona ujemata, je
  neinformativna, tudi če je optimalna za parameter.
- `design_discrimination()` rangira kandidate po strukturnem EIG in poroča
  standardizirano razhajanje med napovedmi.
- `discriminate()` izvaja sekvenčno diskriminacijo: izbere točko, pridobi
  opazovanje prek adapterja, posodobi posterior in se ustavi ob doseženi
  gotovosti ali porabljenem proračunu.
- `search_validity_boundary()` aktivno išče meje veljavnosti zunaj in znotraj
  deklariranega območja; točke zunaj območja se zavrnejo, ne pa tiho štejejo
  kot veljavne.
- Agenda dobi `discriminate_mechanisms`, izvajalec pa zanjo zabeleži dokaz,
  zmagovalcu doda podporo, poražencu proti-dokaz in omejitev.

Kontrolirani benchmark:

```bash
python -m benchmarks.experiment_bench
```

Dva mehanizma delita `y` in `x`: `y = 2x` in `y = x²`; resnica je kvadratna.
Strukturni dizajn potrebuje **1 poskus**, fiksna naključna sekvenca pa **3**.
To je merljiv dokaz, da strukturni EIG ni le parameter EIG.

### Večnivojska izgradnja: coarse-graining, invariante, simetrije in razlaga

Faza 11 doda tri stvari, ki ločijo “zna” od “razume”:

- **Coarse-graining** (`nia/core/coarse_grain.py`) — mikro spremenljivke se
  združijo v makro spremenljivke (sum/mean/first), na agregiranih podatkih se
  fitira makro zakon, nastali mehanizem pa ima `derived_from` na mikro
  mehanizme in višjo `abstraction_level`. Makro zakon je fit, ne dokaz
  emergentnosti; omejitev je zapisana.
- **Invariante in simetrije** (`nia/core/invariants.py`) — linearne
  ohranitvene zakone odkrijemo iz ničelnega prostora centrirane matrike;
  izmenjalne simetrije preverimo tako, da zamenjamo dva vhoda in primerjamo
  izhode. `Mechanism` ju nosi kot prvorazredna, serializabilna polja in ju
  preverja v `validate()`.
- **Razlaga** (`nia/core/explanation.py`) — kontrastivna, kontrafaktualna in
  poti-vzročna razlaga. Kontribucije so ena-na-enkrat; če seštevek ne ustreza
  skupni spremembi, je to eksplicitno zapisano kot interakcija.

Kontrolirani benchmark:

```bash
python -m benchmarks.multilevel_bench
```

Mikro svet `y1 = 2x1`, `y2 = 2x2`; agregacija da `Y = 2X`; odkrita sta
invarianta `y1 - 2x1 = 0` in simetrija `x1 <-> x2`; razlaga pripiše
spremembo `X`. Rezultat: **PASS**, `macro ≈ 6`, invariant `['x1', 'y1']`,
symmetry `x1 <-> x2`.

### Grounded observation broker

Faza 12 poveže allowlistane strukturirane vire v nadzorovan tok:

1. **`ObservationNeed`** — domena, cilj, vhodi, enote in minimalno število vrstic.
2. **`ObservationBroker.rank_sources()`** — rangira allowlistane vire po pokritosti
   vhodov, ujemanju cilja in enotah; vir z drugim ciljem retargetira, ne pa
   izmisli.
3. **`ConceptMapper`** — iz deklarirane sheme zgradi konceptni graf: vir,
   količine, enote in relacije `provides`, `has_unit`, `declared_input_of`.
4. **`ClaimExtractor`** — iz sheme izlušči trditve o enotah, območjih, vlogah
   in cilju; `check_claim()` jih preizkusi na podatkih in vrne
   `supported`/`refuted`/`untestable`/`declared`.
5. **`ObservationBroker.observe()`** — omeji dokaze, shrani konceptni graf in
   poročilo trditev v pomnilnik ter vrne `BrokerResult`.

Brez brskalnika, brez HTML-ja, brez surovih podatkov kot znanja. Vsaka trditev
ima vir, licenco, citat in SHA-256.

Kontrolirani benchmark:

```bash
python -m benchmarks.observation_bench
```

Rezultat: **PASS**, 60 opazovanih vrstic, 8 arhiviranih, 2 podprti trditvi,
5 deklariranih, 0 napak.

### Kompetence in zamenjava reprezentacije

Faza 13 doda model tega, **kaj sistem zna in kdaj njegova reprezentacija ne
zadošča**:

- **`CompetenceModel`** — beleži uspehe/neuspehe operatorjev po režimih
  (število vrstic, linearity, pozitivnost, variacija, korelacija, manjkajoče
  vrednosti). Predikcija je podobnostno utežen Beta-Bernoulli posterior;
  priporočilo je `exploit`, `uncertain` ali `explore`.
- **`diagnose_representation()`** — vrne `adequate`, `ambiguous` ali
  `insufficient`. Ob nezadostni reprezentaciji predlaga konkretne spremembe:
  več podatkov, interakcije, kvadrate, trigonometrijo, več parametrov, drug
  operator ali novo meritev.
- **`build_derived_data()` / `rewrite_to_original()`** — sprememba je
  izvršljiva: doda izpeljane spremenljivke in jih po fitiranju prepiše nazaj v
  originalne vhode.
- **`route_gap()`** — vrzel pretvori v konkretno `ResearchQuestion`; neznana
  vrzel postane `investigate`, ne tiho izpuščena.
- **`SelfModel` + agenda + izvajalec** — `representation_gap` se prikaže kot
  vrzel, agenda zahteva `change_representation`, izvajalec pa reprezentacijo
  zamenja le, če nova različica premaga trenutno kakovost; sicer zabeleži
  vrzel in vrne `blocked`.

Kontrolirani benchmark:

```bash
python -m benchmarks.competence_bench
```

Rezultat: **PASS**, `linear → linear`, `quadratic → power`,
`sinusoidal → trig`, diagnoza `insufficient`, vrzel →
`change_representation`.

### Understanding benchmark

Faza 14 meri **razumevanje, ne napovedi**. Šest nalog:

1. **Intervencijska ekstrapolacija** pod confounderjem.
2. **Kontrafaktualna pravilnost** z abdukcijo.
3. **Prenos** na premaknjen vhodni režim.
4. **Kompozicija** dveh zakonov (`u = x²`, `z = sin(u)`).
5. **Kalibracija “ne vem”** zunaj porazdelitve.
6. **Sample efficiency** pri majhnem številu vzorcev.

Prediction-only baseline je polinomski regresor. Vsaka naloga zahteva
mehanizem, ki zna več kot le prilagoditi krivuljo.

```bash
python -m benchmarks.understanding_bench
```

Rezultat na tem commitu:

```
PASS understanding_vs_prediction: mechanism=6/6 baseline=0/6
```

| Naloga | Mehanizem | Baseline |
| --- | ---: | ---: |
| intervention_extrapolation | 0.019 | 0.319 |
| counterfactual_correctness | 0.009 | 0.211 |
| transfer_to_shifted_regime | 0.036 | 2.34e5 |
| composition_of_two_laws | 0.017 | 0.323 |
| calibration_of_unknown | 1.000 | 0.000 |
| sample_efficiency | 0.008 | 0.111 |

Baseline ne pade na vseh nalogah zato, ker je “napoved” napačna definicija
uspeha; pade zato, ker ne zna intervenirati, abducirati, komponirati,
prenesti ali priznati nevednosti.

### Kdaj NIA sme reči “razumem”

Od Faze 3.8 je razumevanje **izvršljiva vrata**, ne ocena. Mehanizem je
`understood` samo, ko je izpolnjenih vseh osem korakov:

1. **hipoteza** — zapisane so konkurenčne hipoteze ali alternative;
2. **mehanizem** — ekspliciten, veljaven mehanizem z zakoni, pogoji veljavnosti
   in strukturo;
3. **razlaga** — vsaj ena podprta napoved in neničelna razlagalna globina;
4. **nova napoved** — napoved je bila podprta z neodvisnim dokazom;
5. **neodvisni preizkus** — intervencijski, prenosni ali cross-source dokaz;
6. **alternative** — alternative so zapisane ali diskriminirane;
7. **revizija sklepanja** — koraki, predpostavke in pogoji odpovedi so zapisani;
8. **epistemski status** — vsi prejšnji koraki držijo in ni ovržbe.

Rezultat je `understood`, `not_understood` ali `refuted`. `not_understood` je
pošteno stanje “ne razumem”, ne napaka. `support_score` ni razumevanje;
`understanding_score` je le združljivostni alias zanj.

Promocija v specializirani in temeljni pomnilnik zahteva ta gate. Raziskovalni
krog zabeleži iskanje hipotez, verifikacijsko napoved, intervencijo, prenos in
razlogovalno sled ter promovira šele po `evaluate()`. `nia --status` in
supervisor poročata `understood`, `not_understood` in `refuted` po mehanizmih.

Gate je adversaren do petih lažnih poti: krožne potrditve (ista tabela/vrstice),
navidezne intervencije (samo oznaka brez `do` in izida), formalnih alternativ
(brez ocen in izbire), prazne razlogovalne sledi (brez sklepa, pogojev odpovedi
in dokazov) in ponovne uporabe istega vira kot “neodvisnega” prenosa.
Simulacija ni neodvisni dokaz; zato simulacijski krog idealnega plina ostane
`not_understood`, dokler ne dobi zunanje meritve. Odločitev je v
`docs/adr/ADR-0013-understanding-gate.md`.


### Neprekinjena observabilnost in revizija

Faza 15 zapira preostale vrzeli v neprekinjenem toku:

- `ContinuousResearcher` na začetku cikla zabeleži **načrt** (najpomembnejše
  vprašanje in razlog), na koncu pa **naslednje vprašanje**.
- Vsak korak zabeleži hipoteze, zavrnitve z razlogom, metakognitivno oceno in
  **spremembe mreže** (registracija, revizija, status, kompleksnost); iste
  spremembe se zapišejo v `ResearchJournal` kot revizijski dogodki `network`,
  tudi če `--verbose` ni vklopljen.
- Vsak cikel zažene **hierarhični audit** (`build_hierarchy`,
  `detect_inconsistencies_across_levels`) in zabeleži rezultat.
- Vsak cikel izvede **agresivno falsifikacijo** najbolje podprtega
  mehanizma; če jo je scheduler že izvedel, jo zabeleži kot preskočeno.
  Podprta sta imena `falsify_aggressively` in `aggressively_falsify`.
- `summarize_and_forget()` se sproži redno **in ob resource pritisku**
  (disk/RAM ≥ 80 % proračuna), ne šele ob napaki.
- Agenda dobi `compress_for_understanding`, `cross_level_consistency` in
  `evolve_mechanisms`; evolucija je tako del cikla, ne le ločen benchmark.
  Evolucijski rodovnik in arhiv zabeležita tudi **odločitve**: kateri genom
  je bil izbran in zakaj je bil drug zavrnjen.
- NIA* uteži so še bolj nagnjene k vzročnosti, intervencijam, prenosu,
  konsistenci in razlagalni globini; baseline je regeneriran.

Uporabniški ukazi:

```bash
python -m nia --continuous --verbose --journal nia_journal.sqlite
python -m nia --status --memory nia_memory.sqlite --journal nia_journal.sqlite
python -m nia --explain P --memory nia_memory.sqlite --at T=300 --at V=1
```

`--max-log-records` omeji in-memory dnevnik (privzeto 10000). Vsi zapisi se
hranijo tudi v JSONL sidecarju, tako da revizijska sled preživi restart.

### Odprti svet: `nia/web/`

Faza 16 doda odprt internet, ne le allowlistanih virov:

```bash
python -m nia.web --seed https://example.org/ --max-pages 5 --max-depth 1
python -m nia --continuous --allow-external --web-seed https://example.org/ \
  --web-observe-every 1 --web-max-pages 10 --web-depth 1
```

- `WebPolicy` — javni HTTPS, brez allowliste; robots.txt, rate limit,
  `max_bytes`, content-type allowlist, SSRF zaščita (loopback/zasebni hosti
  zavrnjeni), brez poverilnic in paywall obhoda.
- `WebFetcher` — odprt prevzem s SHA-256, končnim URL-jem in časom.
- `WebPage` — title, meta, linki, JSON-LD, HTML tabele in kratek odsek besedila;
  **celo HTML se ne shranjuje**.
- `WebObserver` — seed + sledenje linkom (sitemap/RSS je naslednji korak), omejena globina/širina,
  konceptni graf in trditve z provenance; strani se cache-irajo
  (`cache_seconds`, privzeto 300), da sedemdnevni tok ne ponavlja istih
  prevzemov vsak cikel.
- `Claim` (web) — kandidat, ne resnica; mehanizem ga mora preveriti ali ovreči.
- Proza je za zdaj kratek odsek; za branje poljubne proze je potreben
  ne-jedrni reader (NLP/LLM kot senzor), ki vrne trditve v preverjanje.

To je prvi realni stik s svetom: NIA vidi več, a mora vse ovreči in povezati.
Sintetični benchmarki ostajajo le unit testi.

### Domenske seje: od odprtega sveta do mehanizmov

Faza 17 doda `nia/domain/` — trajne raziskovalne seje po domenah:

```bash
python -m nia --enter-domain "phase transitions" \
  --seed https://en.wikipedia.org/wiki/Phase_transition \
  --mode domain-only --continuous

python -m nia --enter-domain "fluid dynamics" \
  --seed https://en.wikipedia.org/wiki/Fluid_dynamics \
  --mode general --continuous

python -m nia --resume-domain phase_transitions_2026-12-05 --continuous
python -m nia --domain-status phase_transitions_2026-12-05
```

- `DomainSession` — ime, način (`domain-only`/`general`), seed URL-ji,
  mehanizmi, odprta vprašanja, vrzeli in meddomenske povezave.
- `DomainStore` — shranjevanje v `MemoryStore`, nalaganje in nadaljevanje.
- `ClaimTableBuilder` — iz HTML/JSON-LD tabel zgradi numerične tabele z
  enotami iz glav.
- `KnownLawMatcher` — pred splošno regresijo poskusi znane zakone (idealni
  plin, Ohm, Kepler, eksponentni razpad, masni zakon, Darcy), če se imena in
  enote stolpcev ujemajo.
- `MechanismInducer` — inducira iz **numeričnih tabel, trditev in
  kvalitativnih odnosov**: tabele dajo kvantitativne zakone, prozne relacije
  kvalitativne mehanizme, ponovljene numerične trditve pa konstante meritve.
  Vsak tabelni mehanizem dobi dokaz z virom, SHA-256, enotami in številom vrstic.
- **Filtri kakovosti** — inducer zavrne identitetne zakone (`y=x`, čisti
  premik, skaliranje z 1), obratne dvojnike enovhodnih zakonov, nefinitne
  zakone na meji veljavnosti in modele, ki ne premagajo konstante po BIC.
  Web-only mehanizmi ne razglašajo vzročnih povezav.
- `DomainExplorer.explore_pages()` — poskusi tri strategije v vrstnem redu:
  znani zakoni → numerične tabele → trditve/kvalitativno. Če vse odpovejo,
  zabeleži `strategy_exhausted` z poskusi in `next_queries`, namesto da bi se
  samo predal.
- `ExperimentProposer` — predlaga mejne probe, miselne eksperimente,
  strukturne diskriminacije, meritve, kvantifikacijo kvalitativnih mehanizmov
  ter ciljna iskanja/preglede, ko je indukcija izčrpana.
- `PrincipleBuilder` — išče skupne principe med domenami in zabeleži
  meddomenske povezave.
- `OpenDomainSession` — požene omejen domenski krog, zabeleži predloge in
  shrani stanje.

Web-only mehanizem se **ne promovira** v core brez neodvisnega vira ali
meritve. To je vgrajeno v `promote_supported` in preverjeno s testom.

### Lokalni brskalnik: Selenium + Chrome/Firefox

Faza 18 doda `nia/browser/` za avtonomno iskanje v **tvojem lokalnem
Chrome/Firefox**:

```bash
pip install -e ".[browser]"

python -m nia --enter-domain "phase transitions" \
  --browser chrome --mode domain-only \
  --max-pages 20 --max-depth 1 \
  --memory /tmp/nia_domain.sqlite \
  --journal /tmp/nia_domain_journal.sqlite --json
```

- `--browser chrome|firefox`
- `--browser-binary /pot/do/brskalnika`
- `--browser-profile /pot/do/profila`
- `--use-existing-profile` — eksplicitni opt-in za tvoj profil; brez tega se
  uporabi ločen profil
- `--headed` — vidiš brskalnik
- `--no-sandbox --disable-dev-shm` — za container/CI okolja; na lokalnem
  namizju tega ne potrebuješ
- `--search-engine duckduckgo|bing|google` (privzeto Bing; DuckDuckGo v
  headless okolju pogosto vrne prazno stran)
- `--search-query "..."` — lastne poizvedbe; brez `--seed` jih NIA sestavi iz
  imena domene

Tok: domena → iskalne poizvedbe → lokalni brskalnik → rezultati → strani →
tabele/JSON-LD/claimi → mehanizmi → predlogi.

**Preverjeno:** headless Chromium + Bing je resnično vrnil rezultate in odprl
3 strani (32 claimov); domenski zagon je odprl 8 strani (82 claimov). Brez
numeričnih tabel indukcija pošteno vrne `no_mechanisms`, ne ponarejenega
mehanizma.

**Varnost:** tvoj osebni profil vsebuje piškotke in seje. Uporabi ga le z
`--use-existing-profile`; privzeto je ločen profil. Brskalnik je senzor, ne
jedro; proza še vedno zahteva reader.

Priložena sta dva resnična dataseta z virom in citatom:

- `trees` — 31 meritev black cherry dreves; krog odkrije
  `Volume ≈ a · Girth²` in prestane normalizirano falsifikacijo na
  stratificiranem holdoutu.
- `airfoil` — 1503 meritev UCI Airfoil Self-Noise; preprosta gramatika ne
  zadosti toleranci, zato krog pošteno poroča neuspeh falsifikacije in visoko
  napako napovedi, namesto da bi jo prikril.

## Oddaljeni viri in 7-dnevni supervisor

NIA zna brati strukturirane vire prek neposrednega HTTPS, brez brskalnika in
brez HTML-ja. Vsak vir mora biti na eksplicitnem allowlistu, imeti shemo z
enotami, licenco in citat. Prevzem je omejen z `max_bytes`, brez preusmeritev,
brez poverilnic in z zapisom SHA-256 v provenance.

Vgrajeni viri:

- **NASA POWER** (`nasa_power_daily`) — dnevne fizikalne meritve.
- **Open-Meteo** (`open_meteo_archive`) — urne vremenske meritve, CC BY 4.0,
  nekomercialna uporaba z navedbo vira.
- **USGS Water Services** (`usgs_water`) — RDB tabele z meritvami pretoka in
  višine vodostaja.

```bash
python -m nia.supervise --allow-external --duration 7d --clear-stop
```

Supervisor ob zagonu iz vsakega vira inducira mehanizem, nato pa v ciklih
poganja `ResearchScheduler`. Ko dokazi postanejo starejši od
`--evidence-max-age`, agenda zahteva sveže dokaze, `RemoteSourceResolver`
izbere ujemajoč vir, odobritvena vrata pa se izvedejo **pred** omrežnim
klicem. Supervisor beleži napake, nadaljuje z naslednjim ciklom in poroča
MTTR. Zaustavitev je nadzorovana z datoteko `NIA_STOP`.

Pomembne omejitve:

- odprti web observer (`nia/web/`) spoštuje robots.txt, rate limit in SSRF
  zaščito; ni headless prijave, paywall obhoda ali shranjevanja celih strani;
- proza je za zdaj le kratek odsek; za razumevanje proze je potreben ne-jedrni
  reader, ki vrača trditve v preverjanje;
- surovi podatki se ne shranjujejo; hrani se le SHA-256 in provenance;
- observacijski viri ne dopuščajo `do()`; vzročne trditve ostanejo pogojne;
- USGS rating curve (`discharge` iz `gage_height`) ima skoraj popolno
  korelacijo (r≈0.9993). Za ta vir je correlation guard eksplicitno popuščen
  na 0.9999; preverjanje imen in časovnega uhajanja ostane aktivno. Vrstice z
  manjkajočimi vrednostmi se zavržejo in preštejejo v `Dataset.metadata`
  (`dropped_rows`, `total_rows`), ne izginejo tiho.

### Produkcijski zagon

Podrobni ukazi za namestitev, systemd, Docker, spremljanje in obnovitev so v
[`docs/PRODUCTION.md`](docs/PRODUCTION.md). Najkrajša pot:

```bash
./deploy/install.sh --with-test
. .venv/bin/activate
python -m pytest -q
python -m nia.supervise --allow-external --duration 7d --clear-stop
```

Trajanje izbereš z `--duration`: `1h`, `6h`, `1d`, `7d`. Vsak cikel izpiše
vsak korak (`step 1: derive_predictions -> ...`) in nato `understanding:`
snapshot. Podrobnosti mehanizmov in zadnje dogodke prikaže
`python -m nia.status --memory nia_memory.sqlite --journal nia_journal.sqlite`.

Trije vgrajeni viri so **seme, ne meja**. Privzeto `--multi-target` poskusi
vsak merjeni stolpec kot cilj, zato en vir rodi več mehanizmov. Za poljubno
novo domeno uporabi JSON manifest, npr.
`--source-config deploy/sources.catalog.json` (astronomija, klima, družba,
ekonomija, demografija, biologija, zdravje, kemija, genomika, transport);
manifest je podatek, ne koda. CSV/TSV/Parquet/Arrow in JSON (z eksplicitnim
`record_path`/`field_map`) so podprti. Navodila so v
[`docs/SOURCES.md`](docs/SOURCES.md).

Za neprekinjen način z zgovornimi logi:

```bash
python -m nia --continuous --verbose --allow-external \
  --source-config deploy/sources.catalog.json \
  --journal nia_journal.sqlite
```

`nia_verbose.log` vsebuje človeško berljive korake, `nia_verbose.jsonl` pa
strukturirane zapise. Vsak cikel zapiše metakognitivno oceno in vrzeli, vsak
korak pa oceno razumevanja po koraku, izbrane hipoteze, zavrnitve in
falsifikacijske probe; ob koncu cikla se zapiše še naslednje vprašanje z
razlogom. `--continuous` sam odstrani staro `NIA_STOP`, a še vedno zahteva
`--allow-external`.

Proračun in pozabljanje sta izrecna:

```bash
python -m nia --continuous --verbose --allow-external \
  --branch-max-steps 100 --branch-max-seconds 1800 \
  --forget-every 1 --max-evidence 2000 --working-capacity 50 \
  --observe-every 1 --observe-source nasa_power_daily
```

Ko raziskovalna veja (ciljni mehanizem) porabi svoj proračun, jo razporejevalnik
označi kot blokirano in sredstva preusmeri drugam. `--observe-every N` vsakih
N ciklov izvede omejeno opazovanje; `--observe-source` izbere vire (privzeto
tisti, iz katerih je bil narejen bootstrap). `--forget-every` izvaja
omejeno pozabljanje: podprti mehanizmi obdržijo ključne dokaze in povzetek,
ostali ostanejo nedotaknjeni. Dnevnik ima omejeno število zapisov v pomnilniku,
zato dolgotrajni zagon ne raste neomejeno.

Za neprekinjeno delovanje pod systemd:

```bash
sudo cp deploy/nia-supervisor.service /etc/systemd/system/
sudo systemctl daemon-reload
sudo systemctl enable --now nia-supervisor
sudo tail -f /var/log/nia/supervisor.log
```

Ali Docker:

```bash
docker compose up -d --build
docker compose logs -f
```

## NIA-Bench

`benchmarks/nia_bench.py` je reproducibilni NIA-Bench z **11 nalogami**:
prediction, causality, intervention, calibration, transfer, exploration,
compression (odstranitev redundančnega parametra), cross_domain_transfer
(prenos principa med domenama), real_data_trees, laws (5 referenčnih zakonov)
in causal_phase3. Poročilo
ločuje `measurement` in `understanding` ter objavi `understanding_pass_rate`,
da napoved in kalibracija ne moreta dominirati nad razumevanjem. Vsaka naloga
mora kategorijo `measurement` ali `understanding` navesti eksplicitno; privzete
vrednosti ni, merilne naloge pa nikoli ne vstopajo v `understanding_pass_rate`.
Vsaka naloga ima fiksen seed, deklarirano metriko, prag in
strojno berljiv PASS/FAIL. Rezultat se zapiše v `benchmarks/nia_bench.json`;
ukaz vrne ne-nič, če katera naloga pade.

```bash
python -m benchmarks.nia_bench
python -m benchmarks.nia_bench --seed 0 --json
```

`benchmarks/budgets.json` določa eksplicitno p95 mejo za vsako delovno
obremenitev (`max(1 s, 3 x referenčni p95)`). `python -m benchmarks.run
--check-performance` pade, ko je meja presežena. To je številčna oblika
latency triggerja, ne SLO: prekoračitev odpre ADR-0005 in odločitev o
compiled jedrih.

## Nelinearna vzročnost in kontrafaktuali

Faza 3 doda:

- `nia/causal/nonlinear.py` — aditivno-šumni nelinearni SCM z `Expr`
  strukturnimi enačbami, `do`, interventnimi porazdelitvami,
  multi-start penalizirano najmanjšo-kvadratno abdukcijo,
  importance-sampling posteriorjem in kontrafaktuali z ESS guardom.
- `nia/causal/identification.py` — front-door množice, instrumentalne
  spremenljivke, linearni front-door/Wald IV estimatorja in meje
  občutljivosti za linearni model.
- `benchmarks/causal_bench.py` — 8 nalog: nelinearna intervencija,
  nelinearni kontrafaktual, neaditivni invertibilni kontrafaktual, front-door/IV
  identifikacija, front-door/IV ocena in meje občutljivosti.

```bash
python -m benchmarks.causal_bench
```

## Večparametrska indukcija, enote in SINDy

Faza 2 presega eno multiplikativno konstanto:

- `nia/discovery/qualitative.py` — indukcija kvalitativnih mehanizmov iz
monotonih znakov (`+`, `-`, `0`, `?`) z eksplicitno konsistenco;
`falsify_qualitative_against_data()` preveri vsak deklarirani znak na novih
podatkih. Znaki so marginalne monotone asociacije, ne identificirani vzročni
učinki; zato so tako tudi označeni.
`nia/discovery/parametric.py` — omejena knjižnica interpretabilnih šablonov
  (potenčni zakon, produkt potenc, eksponentna rast/razpad, sinusoida,
  afina/kvadratna oblika, razmerje) z nelinearnim najmanjšimi kvadrati,
  polno kovarianco parametrov, BIC in permutacijskim testom lažnih odkritij.
- `nia/discovery/units.py` — sedemdimenzijska analiza enot; seštevanje zahteva
  enake dimenzije, transcendentalne funkcije zahtevajo brezdimenzijski argument,
  potence zahtevajo numerično konstanto.
- `nia/discovery/sindy.py` — SINDy/STLSQ iz časovnih vrst; knjižnica
  polinomov in `sin` členov, pretvorba v izvršljiv `ODEModel`.

Pet referenčnih zakonov preverja `benchmarks/law_bench.py`:

```bash
python -m benchmarks.law_bench
```

| Zakon | Preverjanje |
| --- | --- |
| ideal gas | `P = k·T/V`, `k ≈ 8.314`, enote Pa |
| Ohm | `I = a·V/R`, `a ≈ 1`, enote A |
| Kepler | `T² = k·a³`, eksponent ≈ 3, enote s² |
| exponential decay | `y = y0·exp(-k t)`, `y0 ≈ 3`, `k ≈ 0.7`, enote |
| pendulum | SINDy: `θ' = ω`, `ω' = -(g/L)sin θ - c ω` |

## Epistemska zrelost, širša gramatika in neodvisno vrednotenje

Faza 3.7 zapira vrzeli, ki niso bile vzročne narave, ne da bi spremenila
vizijo:

- **Neaditivna vzročnost.** `nia/causal/invertible.py` predstavlja
  `X = f(parents, U)`, kjer je `f` monotona v `U`. Eksaktna abdukcija z
  bisekcijo je na voljo, ko so opazovana vsa vozlišča; pri delni evidenci
  `mcmc_abduction` vrne posteriorni vzorec, sprejemno stopnjo in ESS.
  `latent_confounder_sensitivity` doda eksplicitno latentno vozlišče in
  poroča opazovalni nagib, intervencijski učinek in njuno razliko.
- **Kalibracija pod premikom.** `nia/metacognition/conformal.py` doda uteženo
  split-conformal napoved z razmerjem gostot, `MechanismConformal` za
  izvršljive mehanizme in eksplicitno razdelitev na epistemično
  (parameter) in aleatorično (šum) negotovost.
- **Širša gramatika.** `fit_mass_action` odkrije celoštevilski masni zakon
  `rate = k Π c_i^{n_i}`, `discover_polynomial_invariants` najde invariante,
  kot je `x² + v² = const`, SINDy pa lahko uporabi robustni lokalni
  polinomski odvod namesto centralnih razlik.
- **Kemijska in geološka domena.** `nia/domains/chemistry.py` doda
  bimolekularni masni zakon `rate = k [A][B]` z enotami koncentracije in
  hitrostne konstante; `nia/domains/geology.py` doda Darcyjev zakon
  `Q = K A i`. Zaženi ju z `--domain chemical_kinetics` oziroma
  `--domain darcy_flow`.
- **Nova vprašanja in življenjski cikel.** Agenda doda
  `probe_validity_boundary`, `resolve_level_conflict` in `merge_mechanisms`;
  `Mechanism.diff/merge` in `propagate_confidence` omogočata varen diff,
  združevanje in širjenje zaupanja skozi odvisnike.
- **Neodvisno vrednotenje.** `benchmarks/external_bench.py` oceni mehanizem na
  held-out delitvi priloženih resničnih meritev proti konstantni in OLS osnovi.
  `trees` mora prestati vse kriterije; `airfoil` se pošteno poroča kot
  omejitev gramatike.
- **Proza kot senzor.** `nia/web/prose.py` deterministično izlušči eksplicitne
  numerične trditve iz omejenega odseka besedila. Vsaka trditev je kandidat z
  `candidate=True`; senzor ne uporablja LLM in ne vstavi mehanizma.


## Testiranje in kakovost

```bash
python -m pytest -q                  # 561 testov, vključno s Hypothesis
python -m pyflakes nia tests benchmarks
python -m mypy nia benchmarks        # strict iz pyproject.toml
python -m benchmarks.run             # zapiše benchmarks/baseline.json
python -m benchmarks.run --check     # primerja funkcionalne metrike z baseline
python -m benchmarks.profile         # zapiše benchmarks/PROFILING.md
python -m benchmarks.nia_bench       # zapiše benchmarks/nia_bench.json
python -m benchmarks.law_bench       # zapiše benchmarks/law_bench.json
python -m benchmarks.causal_bench    # zapiše benchmarks/causal_bench.json
python -m benchmarks.external_bench  # neodvisno vrednotenje na resničnih meritvah
python -m benchmarks.external_bench --check  # primerja s committed pragovi
```

CI (`.github/workflows/ci.yml`) izvaja pytest, pyflakes in mypy na Python
3.11, 3.12 in 3.13.

Suite pokriva vsak sloj: numerične primitive, izraze, porazdelitve (vključno
z validacijo uteži in večrazsežno kondicioniranje), mehanizme, popolno
kompozicijo omrežja mehanizmov brez izgube polj, d-separacijo, SCM
intervencije in eksaktne kontrafaktuale, PC odkrivanje, ICP, simbolično
regresijo brez kolizije imen parametrov, Bayesovo regresijo, ODE prilagajanje
s skupno kovarianco parametrov, aktivno načrtovanje, kalibracijo, konformalno
napoved, zaznavanje novosti, preverjanje konsistence po parametrih in
napovedih, obstojnost in promocijo pomnilnika, ciljno funkcijo ter celoten
raziskovalni krog na dveh tabelaričnih domenah in prilagajanje nihala.
Property testi (`tests/test_properties.py`) pokrivajo roundtrip mehanizma,
eksaktnost kontrafaktualne intervencije, serializacijo porazdelitev in
d-separacijo na kanoničnih motivih. Podatkovni sloj (`tests/test_data.py`)
pokriva shemo/enote, CSV/whitespace/Parquet/Arrow, register, leakage,
adapterje ter oba resnična dataseta od začetka do konca. NIA-Bench
(`tests/test_nia_bench.py`) preverja, da vseh 11 nalog ostane zelenih in da je
poročilo deterministično ter JSON-varno. Faza 2 je pokrita s
`tests/test_units.py`, `tests/test_parametric.py`, `tests/test_sindy.py` in
`tests/test_law_bench.py`; Faza 3 z `tests/test_nonlinear.py`,
`tests/test_identification.py` in `tests/test_causal_bench.py`.

## Razvojni plan

Razvojni plan je v `docs/DEVELOPMENT_PLAN.md`: faze 0–8, delovni tokovi,
merljivi izhodni pogoji, backlog s prioritetami, tveganja in prvi sprint.

## Licenca

NIA je izdan pod **GNU General Public License, različica 3 only**
(`GPL-3.0-only`).

- `LICENSE` — uradno besedilo GPL-3.0 (29. junij 2007).
- `NOTICE` — avtorske pravice in GPL obvestilo.
- `pyproject.toml` — `license = { text = "GPL-3.0-only" }` in GPLv3 klasifikator.
- SPDX: `GPL-3.0-only`.

Če distribuiraš spremenjeno različico, moraš zagotoviti ustrezen izvajalni
kod pod GPL-3.0.  GPL-3.0 ne vsebuje AGPL klavzule o omrežni uporabi; če bi
lastnik želel tudi to, bi bil potreben nov ADR za AGPL-3.0.

## Znane omejitve

Vizija zahteva, da NIA pozna meje lastnega razumevanja. Implementacija zato
svoje meje izrecno navaja, namesto da bi približke predstavljala kot
gotovost:

- **Observation layer.** `nia/observation/` je implementiran, a namenoma
  konzervativen: bere samo allowlisted strukturirane vire, vsako opazovanje
  takoj zmanjša na omejen dokaz in ga uporabi za preverjanje ali indukcijo;
  če indukcija ne prestane holdout falsifikacije, mehanizma ne vstavi, ampak
  zabeleži `observation_gap`. Ne shranjuje surovih podatkov in ne brska po
  spletu.
- **Simbolična gramatika.** Indukcija išče po omejeni, interpretabilni
  knjižnici (potence, produkti potenc, masni zakon, eksponentne, sinusoidne,
  afine/kvadratne in razmerja). Ne pokrije poljubnega prostora izrazov ali
  poljubnih nelinearnih ODE knjižnic.
- **PC odkrivanje.** Testi pogojne neodvisnosti uporabljajo Fisher-z
  parcialne korelacije, ki predpostavljajo linearno-Gaussovo odvisnost. PC
  vrne delno usmerjen graf; smeri, ki jih podatki ne morejo določiti,
  ostanejo neusmerjene.
- **ICP.** Invariantno vzročno napovedovanje je linearni/log-linearni test
  koeficientov in variance. Ob napačni specifikaciji modela ali majhni moči
  je lahko nedoločeno; raziskovalni krog to poroča in se vrne na PC
  asociacije kot *kandidate* starše, ki se nato preizkusijo z intervencijo.
- **Vzročni modeli.** `LinearGaussianSCM` daje eksaktne intervencije in
  kontrafaktuale za linearno-Gaussove mehanizme. `InvertibleSCM` ponuja
  eksaktno abdukcijo pri polni evidenci in MCMC posterior pri delni; nobena
  od teh poti ni splošna identifikacija poljubnega nelinearnega sistema z
  neznanim confounderjem.
- **Dinamično prilagajanje.** Ocena parametrov ODE je lokalna nelinearna
  metoda najmanjših kvadratov; ni garancije globalnega optimuma.
- **Iskanje po pomnilniku.** Iskanje je leksikalno (IDF-uteženo), ne gosto
  semantično vgnezdenje. Namenoma je pregledno, a šibkejše pri parafrazah.
- **Zajem podatkov.** Sistem bere tabelarične CSV/whitespace/Parquet/Arrow
  datasete in podpira adapter za klicno eksperimentno funkcijo. Še ne zajema
  zunanjih znanstvenih korpusov, avtomatskega nalaganja z interneta ali
  fizičnih instrumentov.
- **Podatkovni krog brez resnice.** Na resničnih podatkih ni referenčnega
  mehanizma, zato vzročnost, prenos, intervencija in konsistenca niso
  izračunljivi. Krog jih izrecno označi kot nedostopne in ne vstavi ničel.
- **Preprosta gramatika na resničnih podatkih.** Ista omejena simbolična
  gramatika se uporablja tudi na resničnih meritvah; na kompleksnih datasetih
  (npr. airfoil) lahko pošteno odpove. To je rezultat, ne skriti fallback.
- **NIA-Bench.** To je 11-nalogni interni NIA-Bench. Neodvisni
  `benchmarks/external_bench.py` doda held-out resnične meritve in committed
  pragove, a še ni javni benchmark z zunanjo recenzijo in večjim korpusom.
- **Parametrična indukcija.** Išče po omejeni knjižnici šablonov
  (potence, produkti potenc, celoštevilski masni zakon, eksponentne,
  sinusoidne, afine/kvadratne in razmerja), ne po poljubnem prostoru izrazov.
  Večparametrsko nelinearno prilagajanje je lokalno in nima garancije
  globalnega optimuma.
- **Enote.** Numerične konstante so pri analizi enot brezdimenzijske; parametri
  morajo imeti eksplicitno deklarirane enote, sicer analiza ni smiselna.
- **SINDy.** Odkritje ODE uporabi centralne razlike ali robustni lokalni
  polinomski odvod in izbrano knjižnico (polinomi in `sin`). Na zelo šumnih,
  togih ali redkih časovnih vrstah lahko odpove; rezultat je treba preveriti z
  neodvisno simulacijo.
- **Nelinearni SCM.** Aditivno-šumni SCM uporablja importance sampling;
  neaditivni `InvertibleSCM` uporablja bisekcijo pri polni evidenci in MCMC
  pri delni. MCMC je počasnejši in zahteva `u_bounds`, ki zajame relevantno
  območje šuma. Občutljivostna analiza je mrežna in ni analitična meja.
- **Identifikacija.** Front-door in IV se preverjata grafično; linearni
  front-door/Wald estimatorja sta diagnostična, ne splošna nelinearna
  identifikacija. Meje občutljivosti veljajo za linearni model.
- **Proza.** `nia/web/prose.py` je deterministični senzor z omejenim
  besednjakom enot; ne razume prostega jezika in ne vstavi mehanizma. Prozne
  trditve so kandidati, ki jih je treba preizkusiti ali ovreči.
- **Dolgotrajni zagon.** Supervisor, razporejevalnik, obnovitev in MTTR so
  implementirani, a validiran 7-dnevni neprekinjen zagon na resničnem okolju
  še ni izveden.
- **Geologija in drugi viri.** Katalog pokriva astronomijo, podnebje, družbo,
  ekonomijo, demografijo, biologijo in kemijo; geološka referenčna domena
  `DarcyDomain` obstaja, geološki oddaljeni viri pa še niso vključeni.
- **Pomen "razumevanja".** Trditev NIA je operacionalna: gradi izvršljive,
  ovržljive modele, ki podpirajo intervencije. Ne trdi zavesti, čutečnosti
  ali splošne inteligence.
- **Viri.** Cilji 32 GB RAM / 5 TB diska / 4 GB VRAM so načrtovalske
  omejitve; trenutna implementacija je samo CPU in majhnega obsega.

## Razširjanje NIA

- **Nova domena:** podeduj `TabularDomain` (`nia/domains/base.py`),
  implementiraj `_true()` in `ground_truth_mechanism()`, nato zaženi
  `ResearchLoop(domain)`.
- **Nova oblika zakona:** dodaj konstruktor ali vzorec izraza in oznako
  `form`; `classify_form()` v `nia/discovery/symbolic.py` preslika strukture
  v oznake za medpodročno analogijo.
- **Nova politika pomnilnika:** dodaj metodo v `MemoryStore`, ki bere in piše
  `items`/`links`; promocijo in izvorno sled ohrani eksplicitno.
- **Nov člen ciljne funkcije:** dodaj polje v `ObjectiveTerms` in utež v
  `ObjectiveWeights`, izračunaj ga iz konkretne ocene in ga dokumentiraj
  tukaj.

## Stanje

Jedro arhitekture je implementirano in preizkušeno od začetka do konca.
Sistem odkrije zakona idealnega plina in Ohma, obnovi njuni konstanti,
prestane aktivno falsifikacijo, se prenese med okolji, poveže skupno
strukturo `ratio_law` in poroča kalibrirano negotovost.

Faza 0 (stabilizacija in baseline) je izvedena in lokalno preverjena:
`mypy --strict`, `pyflakes`, 561 testov vključno s Hypothesis property testi,
ponovljiv baseline (`benchmarks/baseline.json`), profiling poročilo in
ADR-0001. CI workflow za Python 3.11–3.13 je pripravljen; prvi zagon na
GitHubu potrdi celotno matriko.

Faza 1 je izvedena kot prvi vertikalni rez na resničnih podatkih: shema/enote,
CSV/Parquet/Arrow, register s provenance, leakage preverjanja, adapterji in
podatkovni krog. Na `trees` krog odkrije `Volume ≈ a · Girth²`; na `airfoil`
preprosta gramatika pošteno odpove. NIA-Bench pokriva 11 nalog in je
del CI/preverjanja.

Faza 2 je izvedena: večparametrska indukcija, dimenzijska analiza, SINDy ODE
in pet referenčnih zakonov (ideal gas, Ohm, Kepler, eksponentni razpad,
nihalo).

Faza 3 je izvedena: aditivno-šumni nelinearni SCM, multi-start penalizirana
abdukcija, importance-sampling kontrafaktuali, front-door/IV identifikacija in
meje občutljivosti.

Faza 3.7 je izvedena: neaditivni invertibilni SCM z MCMC abdukcijo,
utežena konformalna napoved pod premikom in epistemična/aleatorična
razdelitev, celoštevilski masni zakon, polinomske invariante, robustni SINDy
odvodi, kemijska domena, nova vprašanja agende, `Mechanism.diff/merge`,
propagacija zaupanja, neodvisni external benchmark in deterministični
proza-senzor. Neodvisni benchmark na `trees` prestane vse kriterije; `airfoil`
se pošteno poroča kot omejitev gramatike.

Sledi uskladitev z vrhovno vizijo: `docs/VISION.md` je zakon; mreža mehanizmov
ima revizije, arhiv, propagacijo invalidacije in simbolično abstrakcijo;
medpodročna podobnost uporablja obliko izrazov in brezdimenzijske skupine;
konsistenca preverja enote; `ResearchAgenda` izbere naslednje raziskovalno
vprašanje in `ResearchExecutor` ga izvede; `ResourceGovernor` izvršuje
32 GB / 5 TB / 4 GB; NIA-Bench poroča `understanding_pass_rate`.

**Naslednji korak ni shramba.** Faza 4 je kompresija in konsolidacija
razumevanja: manjši mehanizem z enako ali boljšo razlago, intervencijami,
kontrafaktuali in prenosom. Migracija na DuckDB/Parquet in compiled jedra se
aktivirata šele ob izmerjenem triggerju (5 TB, sočasni dostop, p95 nad mejo).
Uspeh NIA se meri v pravilno pojasnjeni realnosti z manjšim modelom, ne v
količini shranjenih zapisov.
