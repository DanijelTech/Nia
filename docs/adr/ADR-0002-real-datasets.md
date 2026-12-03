# ADR-0002 — Prvi resnični dataseta

- **Status:** sprejeto (Faza 1)
- **Datum:** 2026-12-03
- **Povezave:** `nia/data/`, `nia/data/files/README.md`,
  `docs/DEVELOPMENT_PLAN.md`, `tests/test_data.py`

## Kontekst

Faza 1 mora dokazati, da jedro deluje na resničnih meritvah, ne le na
sintetičnih domenah.  Pri tem veljajo trde omejitve:

- referenčna resnica se ne sme uporabljati za prilagajanje;
- vsak dataset mora imeti shemo, enote in provenance;
- rezultat mora biti ponovljiv brez skritega nalaganja z interneta;
- testi morajo teči brez zunanjih storitev.

Izbrani dataseta morata pokriti dva različna scenarija: enega, kjer preprosta
simbolična gramatika zadošča, in enega, kjer pošteno odpove.

## Odločitev

V repozitorij se priložita dva resnična, javno dokumentirana dataseta:

1. **`trees`** — 31 meritev black cherry dreves (R `datasets::trees`).
   Cilj `Volume`, vhoda `Girth` in `Height`; klasična alometrijska zveza
   `Volume ≈ a · Girth²`.  Služi kot uspešni vertikalni rez.
2. **`airfoil`** — 1503 meritev UCI Airfoil Self-Noise.  Cilj
   `sound_pressure_level`, pet aerodinamičnih vhodov.  Služi kot težji
   dataset, kjer preprosta gramatika ne zadosti toleranci; krog to pošteno
   poroča.

Dataseta sta shranjena nespremenjena v `nia/data/files/`, z virom, citatom in
licenco v `nia/data/files/README.md`.  Nalagata se prek eksplicitnih shem v
`nia/data/reference.py`; ob zagonu ni nobenega omrežnega dostopa.

## Utemeljitev

- **Ponovljivost.** Dataseta sta del repozitorija, zato testi in CLI ne
  potrebujejo omrežja.
- **Provenance.** Vsak dataset ima znan vir in citat; shema navaja enote in
  trde meje.
- **Kontrast.** `trees` pokaže uspeh, `airfoil` pokaže mejo preproste
  gramatike brez prikrivanja neuspeha.
- **Majhnost.** Skupna velikost je majhna in primerna za testni suite.
- **Brez referenčne resnice.** Noben podatkovni korak ne kliče
  `ground_truth_mechanism()`; falsifikacija in kalibracija uporabljata samo
  holdout.

## Posledice

**Pozitivne:**
- reproducibilen vertikalni rez brez zunanjih odvisnosti;
- jasen uspeh in jasen neuspeh, oba merljiva;
- testi pokrijejo CSV, whitespace in resnične sheme.

**Cena:**
- repozitorij se poveča za približno 100 KB;
- citate in licenčne pogoje je treba ohraniti ob posodobitvi;
- dataseta nista reprezentativna za vsa področja.

## Alternativne možnosti

| Možnost | Odločitev | Razlog |
| --- | --- | --- |
| Nalaganje z interneta ob zagonu | zavrnjeno | Krši ponovljivost in deluje brez omrežja. |
| Sintetični podatki | zavrnjeno | Faza 1 zahteva resnične meritve. |
| Samo `airfoil` | zavrnjeno | Brez uspešnega primera bi bil vertikalni rez neprepričljiv. |
| Samo `trees` | zavrnjeno | Brez težjega primera bi skrili mejo gramatike. |
| Večji korpusi (npr. C-MAPSS) | odloženo | Preveliki za testni suite; kandidati za kasnejše faze. |

## Pregled

ADR se pregleda ob vsaki novi družini podatkov ali ko se pojavi potreba po
večjem/težjem resničnem datasetu.  Nova dataseta morajo imeti enako raven
provenance in ne smejo uvesti skritega omrežnega dostopa.
