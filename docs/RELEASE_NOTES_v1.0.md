# NIA 1.0.0 - izdajne opombe

**Datum:** 2026-12-05
**Verzija:** 1.0.0
**Licenca:** GPL-3.0-only
**Vrh:** `main` (glej `benchmarks/reproducibility.json` za commit)

NIA 1.0.0 je prva izdaja celotne arhitekture: mehanizmi so izvršljivi,
vzročnost je eksplicitna, falsifikacija je aktivna, metakognicija je merjena,
raziskovanje je avtonomno in medpodročno, opazovanje pa je omejeno na
allowlistane strukturirane vire.

## Kaj je v izdaji

- **Mehanizmi z več nivoji.** `abstraction_level`, `derived_from`,
  `explain_from_deeper_principles()`, `build_hierarchy()` in
  `detect_inconsistencies_across_levels()`.
- **Aktivna falsifikacija.** Strukturne probe (meje, zunanjost, 2σ parametri,
  vzročne povezave, kvalitativni znaki) in empirično iskanje protiprimerov.
- **Razumevanje, ne samo napoved.** `UnderstandingAssessment`, `SelfModel`,
  `UnknownDetector`, `novelty_coverage`, razlagalna globina v NIA* in diskont
  čiste napovedi.
- **Avtonomna agenda.** `deepen_mechanism`, `seek_deeper_principle`,
  `cross_domain_unification`, `metacognitive_gap` in `quantify_mechanism`;
  prediction-only mehanizmi so kaznovani.
- **Kvalitativni mehanizmi.** Znaki `+`, `-`, `0`, `?`; holdout preverjanje;
  kvantifikacija v zakon z zavrnitvijo prešibkega fita.
- **Izpeljava navzdol.** `MechanismNetwork.specialize()` iz skupnega principa
  zgradi ciljni mehanizem z negotovostjo parametrov.
- **Omejeno opazovanje.** `nia/observation/` bere samo allowlistane vire,
  zmanjša vsako opazovanje na omejen dokaz in ga takoj preizkusi ali uporabi
  za indukcijo/ovržbo.
- **Pomnilnik.** `summarize_and_forget()`, povzetki s provenance, stiskanje
  kvalitativnih mehanizmov, promocija, ki zahteva razumevalno podporo.
- **Kontinuirani tok.** `ContinuousResearcher` v produkcijski poti,
  metakognitivni zapisi, hipoteze/zavrnitve, naslednje vprašanje, omejen
  dnevnik, per-veja proračun.
- **Izdajna vrata.** `benchmarks/reproduce.py`, `benchmarks/release_check.py`,
  `SECURITY.md`, `GOVERNANCE.md`, ADR-0007, ADR-0008.

## Preveritev

| Preveritev | Rezultat |
| --- | --- |
| pytest | 372 testov |
| pyflakes | čist |
| mypy --strict | čist (92 datotek) |
| baseline + performance | passed |
| NIA-Bench | 11/11 |
| law bench | 5/5 |
| causal bench | 7/7 |
| realni NASA POWER 1 min | 10 mehanizmov, 0 napak, 0 cancelled |
| realni airfoil | kvalitativna indukcija; kvantifikacija zavrnjena (`R²=0.093`) |

## Namestitev

```bash
python -m venv .venv
. .venv/bin/activate
python -m pip install -e ".[test]"
python -m nia --domain ideal_gas
python -m benchmarks.release_check --full
```

## Nadgradnja z 0.x

- `ObjectiveTerms` zdaj zahteva `explanatory_depth`; `evaluate_model()` zahteva
  `support_sources`.
- `Mechanism.validate()` preverja `derived_from` in `qualitative_relations`.
- Agenda je edini vir razporejenih vprašanj; observation predloge samo beleži.
- NASA POWER privzeto ne vključuje zamudnih CERES solarnih produktov.
- `BranchLimit` privzeto omeji eno raziskovalno vejo na 100 korakov in 1800 s.

## Znane omejitve

- **Licenca je GPL-3.0-only.** Polno besedilo je v `LICENSE`, obvestilo v
  `NOTICE`, odločitev v ADR-0007.  Distribucija spremenjenih različic zahteva
  izvajalni kod pod GPL-3.0; zaprta proprietary vgradnja ni dovoljena brez
  ločene lastnikove licence.
- Simbolična gramatika, PC/ICP in linearni SCM ostajajo omejeni, kot opisuje
  `README.md`.
- Sedemdnevni produkcijski zagon na resničnem okolju še ni v celoti validiran;
  kratki realni zagoni so dokumentirani zgoraj.
- Observation layer ne brska po spletu, ne bere HTML-ja in ne hrani surovih
  podatkov kot znanja.

## Povezave

- `README.md` - slovenski pregled in hitri začetek.
- `docs/ARCHITECTURE.md` - preslikava vizije v kodo.
- `docs/DEVELOPMENT_PLAN.md` - faze in status.
- `docs/PRODUCTION.md` - namestitev, systemd, Docker, spremljanje.
- `docs/REPRODUCIBILITY.md` - reproducibilni ukazi.
- `docs/RELEASE_CHECKLIST.md` - izdajni checklist.
- `SECURITY.md` in `GOVERNANCE.md` - varnost in upravljanje.
