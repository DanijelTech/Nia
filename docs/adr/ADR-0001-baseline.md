# ADR-0001 — Baseline arhitektura in omejitve

- **Status:** sprejeto (Faza 0)
- **Datum:** 2026-12-03
- **Povezave:** `AGENTS.md`, `docs/ARCHITECTURE.md`, `docs/DEVELOPMENT_PLAN.md`,
  `benchmarks/baseline.json`, `benchmarks/PROFILING.md`

## Kontekst

NIA je mehanizemski, vzročni in samopreverljiv raziskovalni sistem. Jedro je
že izvedljivo v čistem Pythonu z NumPy/SciPy: mehanizmi, izrazi, porazdelitve,
vzročni grafi, linearno-Gaussov SCM, ICP, simbolična regresija, Bayesova
regresija, ODE modeli, aktivno načrtovanje, metakognicija, štiristopenjski
pomnilnik, ciljna funkcija NIA* in zaprti raziskovalni krog.

Faza 0 mora zakleniti to jedro, preden se odpre Faza 1 (resnični podatki).
Vprašanje ADR-0001 je: **katero izvajalno okolje in arhitekturo vzamemo kot
referenčno za vse nadaljnje faze, in katere omejitve so zavestne?**

## Odločitev

1. **Python ostane referenčna implementacija.** Vsa semantika — mehanizmi,
   zakoni, pogledi na negotovost, vzročne trditve in raziskovalni krog — je
   izražena v Pythonu in mora ostati berljiva ter revizijsko sledljiva.
2. **NumPy/SciPy ostaneta edina runtime odvisnost.** Numerične primitive,
   linearne rešitve, kovariance, kondicioniranje in entropija so v
   vektorski obliki; nobenih skritih numeričnih knjižnic.
3. **Ni prevajalskih jeder, GPU ali zunanjih solverjev v Fazi 0.** Migracija
   je dovoljena šele ob izmerjenem proračunu, skladno z matriko v `AGENTS.md`.
4. **SQLite ostane pomnilnik Faze 0.** 5 TB in sočasni dostop sta pogoja za
   kasnejšo migracijo na DuckDB/Parquet/PostgreSQL.
5. **Kakovost je izvršljiva, ne deklarativna.** Faza 0 zaklene:
   - CI za Python 3.11–3.13,
   - `mypy --strict` za `nia/` in `benchmarks/`,
   - `pyflakes` čist,
   - property teste s Hypothesis za štiri kritične invariante,
   - ponovljiv benchmark harness in baseline JSON,
   - profiling poročilo,
   - to ADR.
6. **Ground truth ostane samo za ocenjevanje.** Noben učni korak se ne sme
   prilagajati na `_true()` ali `ground_truth_mechanism()`.

## Utemeljitev

- **Revizijska sled.** Mehanizem mora ostati serializirajoč in izvršljiv;
  Python + `Expr` drevesa to omogočata brez skritega stanja.
- **Brez prezgodnje optimizacije.** Profiling kaže, da raziskovalni krog
  trenutno porabi največ časa v `ResearchLoop.plan` in Monte-Carlo EIG, ne v
  prevajalskih jedrih. Migracija brez meritve bi bila šum.
- **Ponovljivost.** Fiksni seedi, deterministicne funkcionalne metrike in
  baseline JSON omogočajo primerjavo med fazami.
- **Varnost in preglednost.** Ni LLM v jedru, ni skritih odvisnosti, vsaka
  javna funkcija ima tip in test.

## Posledice

**Pozitivne:**
- en sam referenčni runtime za vse faze;
- vsaka trditev je izvedljiva in testirana;
- CI in `mypy --strict` preprečita tihe regresije;
- benchmark in profiling dajeta merljivo izhodišče.

**Cena:**
- tipizacija je obvezna in poveča začetni napor;
- CI teče na treh Python verzijah in je počasnejši;
- property testi zahtevajo vzdrževanje strategij;
- absolutne meritve so strojno odvisne.

**Tveganja in mitigacije:**
- *`mypy --strict` zavira hitro prototipiranje.* Mitigacija: stroga pravila
  veljajo za `nia/` in `benchmarks/`; eksperimentalne veje morajo prav tako
  ostati tipizirane, preden se združijo.
- *Benchmark šum.* Mitigacija: mediane več ponovitev, fiksni seedi in
  primerjava na istem stroju.
- *Property testi so počasni.* Mitigacija: omejeno število primerov in
  `deadline=None`; invariante so majhne in ciljne.

## Alternativne možnosti

| Možnost | Odločitev | Razlog |
| --- | --- | --- |
| Rust/C++ jedro takoj | zavrnjeno | Ni izmerjenega proračuna; Python referenca je potrebna kot oracle. |
| JAX/PyMC/Stan takoj | zavrnjeno | Konjugirani in zaprti primeri zadoščajo; migracija ob prekoračitvi modelov. |
| LLM v jedru | zavrnjeno | Krši arhitekturno pravilo 2; jedro ni token model. |
| DuckDB/Parquet takoj | zavrnjeno | 5 TB in sočasnost nista dosežena; SQLite zadošča Fazi 0. |
| Brez `mypy`/CI | zavrnjeno | Tihe regresije in nepopolne poti so nesprejemljive. |

## Invariante, ki jih ta ADR zaklepa

1. Noben placeholder, stub ali simulirana funkcionalnost.
2. Mehanizmi so serializirajoči in po nalaganju izvršljivi.
3. Vsak model ima pogoje veljavnosti in eksplicitno negotovost.
4. Referenčna resnica je samo za ocenjevanje in falsifikacijo.
5. Dokumentacija se ujema s kodo; vsaka semantična sprememba posodobi
   `README.md`, `docs/ARCHITECTURE.md` in ta načrt.
6. Vsaka javna funkcija je tipizirana in pokrita s testom.

## Pregled in migracijski sprožilci

ADR se ponovno pregleda ob vsakem zaključenem milestoneu in ob vsakem
sprožilcu iz matrike v `AGENTS.md` (npr. simbolična regresija preseže
latency budget, graf algoritmi presežejo budget, ODE postane tog/velik,
pomnilnik doseže 5 TB). Do takrat velja: **Python referenca, NumPy/SciPy,
SQLite, brez GPU in brez prevajalskih jeder.**

Latency budget ni več proza: `benchmarks/budgets.json` določa p95 mejo na
delovno obremenitev (`max(1 s, 3 x referenčni p95)`), `python -m
benchmarks.run --check-performance` pa jo uveljavi v CI. Prekoračitev je
izmerjen trigger za ta pregled in za ADR-0005.
