# ADR-0003 — Predstavitev nelinearnega SCM

- **Status:** sprejeto (Faza 3)
- **Datum:** 2026-12-03
- **Povezave:** `nia/causal/nonlinear.py`,
  `nia/causal/identification.py`, `benchmarks/causal_bench.py`,
  `docs/DEVELOPMENT_PLAN.md`

## Kontekst

Linearno-Gaussov SCM (`LinearGaussianSCM`) omogoča eksaktne intervencije in
kontrafaktuale, ne more pa predstaviti nelinearnih mehanizmov, kot so
`Y = sin(X) + U`, `Y = a·X^b + U` ali mešani produkti.  Faza 3 potrebuje
nelinearno vzročnost, hkrati pa mora ohraniti:

- serializirajoče in izvršljive mehanizme;
- ponovljivo abdukcijo in kontrafaktuale;
- identifikacijske kriterije (front-door, instrumentalne spremenljivke);
- meje občutljivosti;
- benchmark z znano referenčno resnico.

## Odločitev

1. **Aditivno-šumni nelinearni SCM.** Vsak node je
   `X = f(parents) + U`, kjer je `f` serializirajoče `Expr` drevo in
   `U ~ N(0, σ²)` neodvisen šum.  To je najmanjša predstavitev, ki omogoča
   nelinearne mehanizme in eksaktno abdukcijo pogojno na starše.
2. **Abdukcija z več rešitvami.** `abduction()` izvede multi-start
   optimizacijo (`scipy.optimize.least_squares`) po vektorju šuma z zelo
   šibkim priorjem in vrne več penaliziranih rešitev z utežmi.  Rešitve niso
   polni Bayesov MAP; prior služi le za razreševanje nerazločljivih smeri.
   `posterior_noise_samples()` uporabi importance sampling iz priorja z
   Gaussovim mehkim jedrom evidence (širina = strukturni šum); to je
   eksplicitni približek posteriorja, ki poroča efektivno velikost vzorca
   (ESS).
3. **Kontrafaktuali.** Abducirani šum se potisne skozi mutiliran model
   (`do`).  Šum interveniranih spremenljivk se pred napovedjo odstrani, zato
   je intervenirana vrednost eksaktna tudi pri nelinearnem SCM.
4. **Identifikacija.** Front-door in instrumentalne spremenljivke se
   preverjajo grafično (`front_door_sets`, `instrumental_variables`).
   Linearni front-door in Wald IV estimatorja sta diagnostična, ne splošna
   identifikacijska trditev.
5. **Meje občutljivosti.** `linear_omitted_bias_bounds` vrne interval
   linearnega učinka ob omejenem vplivu neizmerjenega confounderja na
   zdravljenje in izid (`effect ± |γ_max·δ_max|`).
6. **Fit iz podatkov.** `fit_nonlinear_scm` oceni eno parametrično strukturno
   enačbo na node z omejeno knjižnico iz Faze 2; korenski node dobi konstanto
   in ocenjen šum.

## Utemeljitev

- **Serializabilnost.** `Expr` + `noise_sd` se v celoti shranita v
  `to_dict()`/`from_dict()`; ni skritih callable-ov.
- **Eksaktna abdukcija, kjer je mogoča.** Pri aditivnem šumu in znanih starših
  je `U = X − f(parents)` eksakten; importance sampling z mehkim jedrom to
  približno posploši na latentne starše.
- **Poštena negotovost.** Multi-start penalizirane rešitve in ESS razkrijejo,
  kdaj je posterior slabo določen, namesto da bi vrnili eno samozavestno točko.
- **Identifikacija pred oceno.** Front-door in IV se preverita na grafu, preden
  se estimator sploh uporabi.
- **Brez skritih aproksimacij.** Linearne estimatorje in meje občutljivosti
  dokumentiramo kot linearne/diagnostične.

## Posledice

**Pozitivne:**
- nelinearne intervencije in kontrafaktuali so izvedljivi in testirani;
- front-door/IV in meje občutljivosti so eksplicitni;
- benchmark `causal_bench.py` pokriže 7 nalog z znano resnico.

**Cena:**
- importance sampling je lahko neučinkovit pri zelo ekstremni evidenci;
  ESS guard to zazna in zahteva več vzorcev;
- multi-start optimizacija ni garancija globalnega posteriorja;
- linearni front-door/IV estimatorji ne pokrižejo poljubnih nelinearnih
  učinkov;
- meje občutljivosti veljajo za linearni model.

## Alternativne možnosti

| Možnost | Odločitev | Razlog |
| --- | --- | --- |
| Splošni nelinearni SCM z neaditivnim šumom | odloženo | Zahteva splošno abdukcijo in verjetnostne modele; aditivni šum pokrije Fazo 3. |
| Invertibilni SCM | odloženo | Bolj splošen, a težji za serializacijo in testiranje. |
| Polni Bayesian MCMC | odloženo | Prevelik korak za Fazo 3; importance sampling z ESS guardom zadošča. |
| Samo linearni SCM | zavrnjeno | Ne more predstaviti `sin`, potenc in produktov. |
| Nelinearni kontrafaktuali brez abdukcije | zavrnjeno | To bi bila pogojna napoved, ne kontrafaktual. |

## Pregled

ADR se pregleda v Fazi 5/6, ko se pojavi potreba po večjem številu vozlišč,
togih ali neaditivnih mehanizmih, ali ko importance sampling ne doseže
postavljenega ESS/proračuna.  Takrat se preuči splošni nelinearni SCM,
invertibilne mehanizme ali MCMC.
