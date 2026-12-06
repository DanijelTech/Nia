# Changelog

Vse pomembne spremembe projekta NIA.  Format sledi načelu "Added / Changed /
Fixed / Security / Verification"; različice so označene z datumom.

## [Unreleased]

### Added

- **Osemstopenjska vrata razumevanja.** `UnderstandingGate` zahteva hipotezo,
  ekspliciten mehanizem, razlago, novo napoved, neodvisni preizkus,
  alternative, revizijo sklepanja in neovržen epistemski status. Rezultat je
  `understood`, `not_understood` ali `refuted`; `support_score` ni
  razumevanje. `promote_supported` in `promote_to_core` privzeto zahtevata
  gate. Raziskovalni krog zabeleži dokaze in promovira šele po `evaluate()`.
  `nia --status` in supervisor poročata `understood`/`not_understood`/
  `refuted`. ADR-0013.
- **Revizija sklepanja.** `audit_reasoning` zabeleži predpostavke, korake in
  pogoje odpovedi; gate še vedno odloča o razumevanju.
- **Domenska indukcija iz več virov.** `MechanismInducer` zdaj inducira iz
  numeričnih tabel, proznih relacijskih trditev (kvalitativni mehanizmi) in
  ponovljenih numeričnih proznih trditev (konstantne meritve). Tabelni
  mehanizmi dobijo dokaz z virom, SHA-256, enotami in številom vrstic.
- **Znani zakoni kot semantični prior.** `KnownLawMatcher` poskusi idealni
  plin, Ohm, Kepler, eksponentni razpad, masni zakon in Darcyjev zakon, preden
  splošna regresija izbere neinterpretabilno kompozicijo.
- **Metakognitivna strategija domene.** `DomainExplorer.explore_pages()`
  poskusi znane zakone, numerične tabele in trditve/kvalitativno; ob neuspehu
  zabeleži `strategy_exhausted` s poskusi in `next_queries`. Proposer doda
  iskanje, pregled in kvantifikacijo kvalitativnih mehanizmov.
- **Filtri kakovosti.** Inducer zavrne identitetne zakone, čiste premike,
  skaliranje z 1, obratne enovhodne dvojnike, nefinitne mejne zakone in
  modele, ki ne premagajo konstante po BIC. Web-only mehanizmi ne razglašajo
  vzročnih povezav.
- **Prozne relacije.** `extract_prose_relations()` deterministično izlušči
  “X povečuje Y” / “Y pada z X” kot kandidatne kvalitativne trditve.
- **Brskalnik.** `BrowserObserver` filtrira login/cart/privacy/search/tag/
  binarne/socialne povezave in omeji število strani na gostitelja.
- **Faza 3.7 — neaditivna vzročnost.** `nia/causal/invertible.py` z
  `InvertibleSCM` (`X = f(parents, U)`), eksaktno bisekcijsko abdukcijo,
  MCMC abdukcijo z ESS, kontrafaktuali z odstranitvijo šuma interveniranih
  vozlišč in `latent_confounder_sensitivity` z eksplicitnim latentnim
  confounderjem. ADR-0009.
- **Faza 3.7 — epistemska zrelost.** `nia/metacognition/conformal.py` z
  uteženo konformalno napovedjo pod premikom porazdelitve,
  `MechanismConformal` in eksplicitno epistemično/aleatorično razdelitvijo;
  `ParametricModel.predictive_components`.
- **Faza 3.7 — širša gramatika.** `fit_mass_action` (celoštevilski masni
  zakon), `discover_polynomial_invariants` (npr. `x² + v² = const`) in
  `local_polynomial_derivative` za robustni SINDy.
- **Faza 3.7 — kemijska in geološka domena.** `MassActionDomain`
  (`python -m nia --domain chemical_kinetics`) z bimolekularnim masnim
  zakonom in `DarcyDomain` (`python -m nia --domain darcy_flow`) z Darcyjevim
  zakonom `Q = K A i`, oba s preverjenimi enotami.
- **Faza 3.7 — agenda in življenjski cikel.** `probe_validity_boundary`,
  `resolve_level_conflict` in `merge_mechanisms` z resničnimi handlerji;
  `Mechanism.diff/merge`, `MemoryStore.propagate_confidence` in
  `MechanismNetwork.propagate_confidence`.
- **Faza 3.7 — neodvisno vrednotenje.** `benchmarks/external_bench.py` na
  held-out resničnih meritvah s konstantno/OLS osnovo, konformalno pokritostjo,
  falsifikacijo in `external_baseline.json`; vključen v `release_check`.
- **Faza 3.7 — proza kot senzor.** `nia/web/prose.py` deterministično izlušči
  kandidatne numerične trditve; brez LLM in brez vstavljanja mehanizmov.
- **Faza 9 — evolucija mehanizmov.** `nia/evolution/` z `MechanismGenome`,
  `MechanismVariator`, `EvolutionArchive`, `LineageStore` in
  `EvolutionEngine`. Mutacija parametrov/veljavnosti/povezav, zamenjava zakona
  iz podatkov, crossover, kompozicija in abstrakcija; turnirska selekcija,
  quality-diversity arhiv, rodovnik in omejeni proračuni.
- **Evolucijski benchmark.** `benchmarks/evolution_bench.py` na svetu
  `z = sin(x²)` sestavi in abstrahira `u = x²` ter `z = sin(u)` v en zakon.
- **Selekcija, ki ni samo napoved.** 30 % napoved, 15 % kompleksnost, 25 %
  falsifikacijsko preživetje, 15 % razlagalna globina, 10 % pokritost
  veljavnosti, 5 % novost.
- **Faza 10 — strukturni poskusi.** `nia/experiment/` s strukturnim EIG nad
  množico mehanizmov, sekvenčno diskriminacijo, posteriorjem in aktivnim
  iskanjem mej veljavnosti. Agenda dobi `discriminate_mechanisms`.
- **Experiment benchmark.** `benchmarks/experiment_bench.py` pokaže, da
  strukturni dizajn potrebuje 1 poskus, fiksna naključna sekvenca pa 3.
- **Faza 11 — večnivojska izgradnja.** `nia/core/coarse_grain.py` z
  mikro→makro agregacijo, `nia/core/invariants.py` z `Invariant`/`Symmetry`
  in odkrivanjem linearnih ohranitvenih zakonov ter simetrij,
  `nia/core/explanation.py` s kontrastivno, kontrafaktualno in poti-vzročno
  razlago.
- **Multi-level benchmark.** `benchmarks/multilevel_bench.py` preveri makro
  zakon `Y=2X`, invarianto `y1-2x1=0`, simetrijo `x1<->x2` in razlago.
- **Faza 12 — grounded observation broker.** `ObservationNeed`,
  `ObservationBroker`, `ConceptGraph`/`ConceptMapper` in
  `Claim`/`ClaimExtractor`/`ClaimReport`. Broker rangira allowlistane
  strukturirane vire, omeji dokaze, zgradi konceptni graf in preizkusi
  trditve; brez brskalnika, HTML-ja in surovih podatkov.
- **Observation benchmark.** `benchmarks/observation_bench.py` preveri
  rangiranje, 60 opazovanih/8 arhiviranih vrstic, koncepte, trditve in
  shranjevanje v pomnilnik.
- **Faza 13 — kompetence in reprezentacija.** `CompetenceModel` z režimi in
  podobnostno uteženim Beta posteriorjem; `diagnose_representation` z
  `adequate`/`ambiguous`/`insufficient`; izvedljiva zamenjava z
  `build_derived_data`/`rewrite_to_original`; `route_gap` in
  `representation_gap` v `SelfModel`/agendi/izvajalcu.
- **Competence benchmark.** `benchmarks/competence_bench.py` preveri
  `linear→linear`, `quadratic→power`, `sinusoidal→trig`, diagnozo
  `insufficient` in usmeritev v `change_representation`.
- **Faza 14 — understanding benchmark.** `benchmarks/understanding_bench.py`
  meri intervencijsko ekstrapolacijo, kontrafaktualno pravilnost, prenos,
  kompozicijo, kalibracijo “ne vem” in sample efficiency proti
  prediction-only baselineu.
- **Rezultat:** mehanizem 6/6, baseline 0/6; vsaka naloga je eksplicitno
  merjena, ne skrita v eni napovedni metriki.
- **Faza 15 — zapiranje vrzeli.** `ContinuousResearcher` beleži načrt cikla,
  spremembe mreže, hierarhični audit in resource-triggered pozabljanje;
  `--max-log-records`, `--status` in `--explain`; agenda dobi
  `compress_for_understanding`, `cross_level_consistency` in
  `evolve_mechanisms`; NIA* utezi so povečane in baseline regeneriran.
- Vsak continuous cikel izvede agresivno falsifikacijo najbolje podprtega
  mehanizma; evolucijski rodovnik zabeleži izbiro/zavrnitev z razlogom.
- Spremembe mreže, načrtovana vprašanja, hierarhični audit in falsifikacijski
  izidi se zapišejo v `ResearchJournal`, tudi brez `--verbose`.
- **Faza 16 — odprti svet.** `nia/web/` z odprtim HTTPS fetcherjem (brez
  allowliste), robots/rate/SSRF zaščito, HTML/JSON-LD/tabelami/linki,
  web trditvami in konceptnim grafom; `nia.web` CLI in continuous
  `--web-seed`. Celo HTML se ne shranjuje; trditve so kandidati.
- **ADR-0010** razveljavi staro prepoved brskalnika/HTML in določi odprt web
  policy. Headless login, paywall obhod in shranjevanje celih strani ostajajo
  prepovedani.
- Web observer cache (`cache_seconds`, privzeto 300), da 7-dnevni tok ne
  ponavlja istih prevzemov vsak cikel.
- **Faza 17 — domenske seje.** `nia/domain/` z `DomainSession`/`DomainStore`,
  `ClaimTableBuilder`/`MechanismInducer`, `ExperimentProposer`,
  `PrincipleBuilder` in `OpenDomainSession`; CLI `--enter-domain`,
  `--resume-domain`, `--domain-status`. Web-only mehanizmi ostanejo kandidati.
- **Faza 18 — lokalni brskalnik.** `nia/browser/` s Selenium Chrome/Firefox,
  avtonomnim iskanjem, `BrowserObserver` in CLI `--browser`; ločen profil
  privzeto, osebni le z eksplicitnim opt-inom. ADR-0011. Bing je privzeti in
  testirani iskalnik; headless Chromium je resnično odprl strani in vrnil
  claimе; containerji uporabijo `--no-sandbox --disable-dev-shm`.

### Fixed

- `Mechanism.predict()` zdaj preverja pogoje veljavnosti tudi na izračunanih
  vmesnih vrednostih, ne le na vhodih in kontekstu. Sestavljeni mehanizmi tako
  pravilno zavrnejo vrednosti, kjer je vmesna količina zunaj območja.
- **Živi zaklep pri agresivni falsifikaciji.** Mehanizem s strukturno napako
  (npr. `sqrt(negativna vrednost)` na meji veljavnosti) se zdaj invalidira in
  ne ostane aktiven za ponovno falsifikacijo v vsakem ciklu. Per-ciklična
  falsifikacija je round-robin, ne "največ dokazov zmaga".
- **Zvezditev agende zaradi blokiranega vprašanja.** `_enqueue_agenda()` zdaj
  preskoči blokirana/duplicirana vprašanja in nakaže nove do `max_steps`,
  namesto da bi se ustavil na prvem blokiranem popravilu.
- **Neomejeno ponavljanje omejitev.** `Mechanism.add_limitation()` in
  `add_counter_evidence()` deduplicirata in omejita seznama; enaka sporočila
  se ne kopičijo več.
- **Nefinitni zakoni na meji veljavnosti.** `Mechanism.finite_on_validity_grid()`
  in `DataResearchPipeline` zavrneta mehanizem, ki na deklarirani meji vrne
  `nan`/`inf` (npr. `log(0)`, `sqrt(-1)`).
- **Vzročne povezave iz opazovalnih podatkov.** Data-only pipeline ne
  razglasi več `causal_edges`; zakon je le funkcijska odvisnost, dokler
  intervencija ali neodvisen dokaz ne podpre smeri.
- **Privzeti obseg gramatike v supervisorju.** `--max-nodes 3` in `--cap 400`
  sta zdaj skladna s testiranim pipelineom in preprečujeta prekomerno
  zapletene zakone.
- **Adversarna vrata razumevanja.** Gate zdaj zavrne krožno potrditev (ista
  tabela/vrstice), navidezno intervencijo (brez `do` in izida), formalne
  alternative (brez ocen in izbire), prazno razlogovalno sled (brez sklepa,
  pogojev odpovedi in dokazov) in ponovno uporabo istega vira kot
  “neodvisnega” prenosa. Simulirana intervencija in prenos z istega modela ne
  štejeta kot neodvisni dokaz; simulacijski krog idealnega plina zato ostane
  `not_understood`.
- **Blokiran `probe_validity_boundary`.** `RemoteSourceResolver` zdaj rešuje
  tudi to vprašanje; prej je vsak tak poskus vrnil "requires an observation
  source".
- **Ponovno izvajanje `derive_predictions` po popravilu.** Task id vključuje
  revizijo mehanizma, zato popravljen mehanizem dobi novo vprašanje in ne
  ostane brez napovedi zaradi starega zaključenega opravila.
- **Šum pri medpodročni unifikaciji.** Agenda zahteva vsebinsko skupno
  strukturo (obliko, dimenzijsko signaturo ali kvalitativni podpis), ne le
  splošne oznake `symbolic`.

## [1.0.0] - 2026-12-05

Prva izdaja celotne arhitekture: mehanizmi, vzročnost, aktivna falsifikacija,
metakognicija, avtonomno raziskovanje, medpodročna unifikacija, omejeno
opazovanje in reproducibilna izdajna vrata.

### Added

- **Večnivojski mehanizmi.** `abstraction_level`, `derived_from`,
  `explain_from_deeper_principles()`, `build_hierarchy()` in
  `detect_inconsistencies_across_levels()`.
- **Izvršljiva falsifikacija.** `generate_falsifying_conditions()` z mejnimi,
  zunanjimi, parametričnimi, vzročnimi in kvalitativnimi probami;
  `FalsificationCondition.evaluate()`.
- **Razumevanje namesto napovedi.** `UnderstandingAssessment`, `SelfModel`,
  `UnknownDetector`, `novelty_coverage`, razlagalna globina v NIA* in
  diskont čiste napovedi.
- **Agenda in izvajalec.** `deepen_mechanism`, `seek_deeper_principle`,
  `cross_domain_unification`, `metacognitive_gap` in `quantify_mechanism`;
  prediction-only kazen; registracija skupnih principov.
- **Kvalitativni mehanizmi.** `QualitativeRelation` z znaki `+`, `-`, `0`, `?`;
  `nia/discovery/qualitative.py`; holdout preverjanje znakov; kvantifikacija v
  zakon z zavrnitvijo prešibkega fita (`R² < 0.5`).
- **Izpeljava navzdol.** `MechanismNetwork.specialize()` z `parameter_sd` iz
  Jacobiana in `SharedPrinciple.target_expression()`.
- **Omejeno opazovanje.** `nia/observation/` z allowlistanimi viri, omejenimi
  dokazi, indukcijo/ovržbo, `observation_gap` in per-virom izolacijo napak.
- **Pomnilnik.** `summarize_and_forget()`, `ForgettingPolicy`,
  `ForgettingReport`, prevezava provenance, stiskanje kvalitativnih
  mehanizmov in promocija, ki zahteva razumevalno podporo.
- **Kontinuirani tok.** `ContinuousResearcher` v produkcijski poti,
  metakognitivni zapis na cikel in korak, hipoteze/zavrnitve/falsifikacijske
  probe, naslednje vprašanje z razlogom, omejen dnevnik.
- **Viri.** `BranchLimit` za raziskovalne veje, dejanski čas koraka, queue
  hygiene in omejeno polnjenje agende.
- **Licenca.** `GPL-3.0-only` v `LICENSE` in `NOTICE`; ADR-0007 sprejet.
- **Izdajna infrastruktura.** `SECURITY.md`, `GOVERNANCE.md`,
  `docs/REPRODUCIBILITY.md`, `docs/RELEASE_CHECKLIST.md`,
  `docs/RELEASE_NOTES_v1.0.md`, ADR-0007, ADR-0008,
  `benchmarks/reproduce.py` in `benchmarks/release_check.py`.

### Changed

- Verzija paketa in `pyproject.toml` sta `1.0.0`.
- Baseline je regeneriran zaradi novih uteži NIA* in kvalitativnega signala.
- NASA POWER produkcijski nabor parametrov izključuje zamudne CERES solarne
  produkte; vrstice z `-999` se zavržejo in preštejejo.
- Agenda je edini vir razporejenih raziskovalnih vprašanj; observation
  predloge samo beleži.
- `evaluate_model()` zahteva `support_sources`; `ObjectiveTerms` zahteva
  `explanatory_depth`.

### Fixed

- `ContinuousResearcher` je zdaj dejansko uporabljen v `nia.supervise`;
  podvojeni observer je odstranjen.
- `VerboseJournal` je omejen (`max_records`), da sedemdnevni zagon ne raste
  neomejeno.
- `BranchLimit.max_seconds` se zaračuna iz dejanskega časa koraka.
- Zastarele queued naloge se počistijo v enem `queue_hygiene` koraku.
- Proti-dokazi imajo stabilen task id in ne ustvarjajo nove naloge vsak cikel.
- Zasebni/loopback gostitelji so privzeto zavrnjeni (SSRF guard).

### Security

- Allowlist, HTTPS, brez preusmeritev/poverilnic/fragmentov/neprivzetih vrat.
- Zavrnitev zasebnih, loopback, link-local, rezerviranih in multicast
  gostiteljev brez eksplicitnega `allow_private_hosts=True`.
- Parameterizirani SQL, JSON-only serializacija, validacija izraznih
  operatorjev, privzeto zavrnjene zunanje akcije, kill switch in proračuni.
- `tests/test_security.py` pokriva te meje.

### Verification

- 372 testov, pyflakes in `mypy --strict` (92 datotek).
- Baseline in performance check.
- NIA-Bench 11/11, law bench 5/5, causal bench 7/7.
- Realni 1-minutni NASA POWER zagon z opazovanjem: 10 mehanizmov, 0 napak,
  0 cancelled.
- Realni airfoil zagon: kvalitativna indukcija in pošteno zavrnjena
  kvantifikacija (`R²=0.093`).

### Known limitations

- GPL-3.0 je distribucijski copyleft; zaprta proprietary vgradnja ni dovoljena
  brez ločene lastnikove licence.
- Simbolična gramatika, PC/ICP in linearni SCM ostajajo omejeni, kot je
  opisano v `README.md`.
- Observation layer ne brska po spletu in ne hrani surovih podatkov.
- Sedemdnevni produkcijski zagon na resničnem okolju še ni validiran v celoti.
