# ADR-0013 — The eight-step understanding gate

- **Status:** sprejeto
- **Datum:** 2026-12-06
- **Povezave:** `nia/metacognition/understanding_assessment.py`,
  `nia/memory/store.py`, `nia/research/loop.py`,
  `nia/research/agenda.py`, `nia/research/execution.py`,
  `nia/metacognition/growth.py`, `nia/status.py`,
  `docs/VISION.md`

## Kontekst

NIA je imela ločene zmogljivosti za vzročnost, kontrafaktuale, razlago,
kalibracijo in falsifikacijo, vendar niso bile povezane v en sam obvezen in
preverljiv proces.  Mehanizem je lahko veljal za “aktiven” ali “podprt”, tudi
ko je imel le dober fit in nobene neodvisne preveritve.  Vizija pravi:
**uspešna napoved ni dokaz razumevanja.**  Zato je treba spremeniti, kaj NIA
sploh sme imenovati razumevanje.

## Odločitev

1. **Osem korakov je pogoj, ne slogan.** Mehanizem je `understood` samo, če
   so izpolnjeni vsi koraki:
   1. `hypothesis` — konkurenčne hipoteze so **primerjane** (ocene/posterior
      in izbrana/zavrnjena hipoteza), ne le naštete;
   2. `mechanism` — mehanizem je ekspliciten, veljaven in ima strukturo;
   3. `explanation` — vsaj ena podprta napoved in neničelna razlagalna
      globina;
   4. `novel_prediction` — podprta napoved je bila preverjena na dokazu, ki
      ni učni/indukcijski zapis; ista tabela ali iste vrstice ne štejejo;
   5. `independent_test` — obstaja **zunanji/neodvisni** dokaz. Simulirana
      intervencija in prenos z istega modela ali vira ne štejeta; cross-source
      dokaz šteje le, če sta vira res različna;
   6. `alternatives` — alternative so bile primerjane ali diskriminirane, ne
      le formalno zapisane;
   7. `reasoning_audit` — vsaj trije podrobni koraki, predpostavke, sklep,
      pogoji odpovedi in sklici na dokaze; prazna sled ne šteje;
   8. `epistemic_status` — vsi prejšnji koraki držijo in ni ovržbe.
2. **`UnderstandingGate` je izvršljiva avtoriteta.** Rezultat je
   `understood`, `not_understood` ali `refuted`.  `not_understood` je
   pošteno stanje “ne razumem”, ne napaka.
3. **`support_score` ni razumevanje.** Obstajajoči agregatni score je
   preimenovan v `support_score`; `understanding_score` ostaja le
   združljivostni alias in se ne sme uporabljati kot dokaz razumevanja.
4. **Promocija zahteva gate.** `promote_supported()` in
   `promote_to_core()` privzeto zahtevata `understood`.  Parameter
   `require_understanding=False` je samo za pregledovanje starih shramb in
   ni dovoljen v produkcijskem toku.
5. **Raziskovalni krog zapiše dokaze za gate.** Krog zabeleži iskanje hipotez,
   verifikacijsko napoved, intervencijo, prenos in razlogovalno sled; nato
   požene gate in promovira šele po `evaluate()`.
6. **Agenda zaprosi za manjkajoče korake.** `audit_reasoning` zabeleži
   predpostavke, korake in pogoje odpovedi; `derive_predictions`,
   `test_prediction`, `falsify_aggressively`, `discriminate_mechanisms` in
   `gather_evidence` pokrijejo preostale korake.
7. **Opazljivost je eksplicitna.** `nia.status` in supervisor poročata
   `understood`, `not_understood` in `refuted` po mehanizmih, ne le
   agregatnega scorea.

## Adversarialni preizkusi

Gate mora zavrniti pet načinov lažnega razumevanja:

| Vzorec | Kako ga gate zavrne |
| --- | --- |
| Krožna potrditev | `novel_prediction` zahteva dokaz z `role=test`/`environment=verify`, ki ni učni zapis; iste vrstice (SHA/URL/tabela) so izključene. |
| Navidezna intervencija | `independent_test` zahteva `intervention` z dejansko spremenjeno spremenljivko, `design=do`/`controlled` in izid; gola oznaka `source=intervention` ne zadošča. |
| Formalne alternative | `hypothesis`/`alternatives` zahtevata vsaj dve alternativi, ocene/posterior in izbrano/zavrnjeno hipotezo. |
| Prazna razlogovalna sled | `reasoning_audit` zahteva tri podrobne korake, predpostavke, sklep, pogoje odpovedi in sklice na dokaze. |
| Napačno razumljen prenos | `independent_test` zavrne `simulated=True`, `independent_source=False` in vsak prenos z istim virom/SHA; cross-source šteje le ob dveh različnih virih. |

Zato simulacijski krog idealnega plina ostane `not_understood`: simulacija je
dobra za indukcijo in falsifikacijo, ni pa neodvisni dokaz.

## Utemeljitev

- **Razumevanje je proces, ne število.** Gate zahteva hipoteze, neodvisno
  preveritev, alternative in revizijo lastnega sklepanja.
- **Poštenost.** Mehanizem brez neodvisnega dokaza ostane `not_understood`,
  tudi če ima odličen R².
- **Povezava obstoječih delov.** Vzročnost, kontrafaktuali, kalibracija in
  falsifikacija postanejo obvezni členi istega cikla.
- **Revizijska sled.** Vsak korak je dokaz z virom in kontekstom, ne skrita
  ocena.

## Posledice

**Pozitivne:**
- NIA ne more več imenovati predikcijskega modela “razumljenega”;
- promocija v specializirani in temeljni pomnilnik je strožja in poštena;
- status in dnevnik kažeta, kateri koraki manjkajo;
- agenda ima konkreten cilj: zapreti manjkajoče korake.

**Cena:**
- manj mehanizmov je promoviranih;
- več dokazov in časa je potrebnega;
- gate je konzervativen in lahko zavrne model, ki bi bil uporaben, a ni
  neodvisno preverjen;
- `require_understanding=False` ostaja nevaren priklop za stare shrambe.

## Alternativne možnosti

| Možnost | Odločitev | Razlog |
| --- | --- | --- |
| Obdržati “podprt” kot razumevanje | zavrnjeno | Meša fit s kavzalnim razumevanjem. |
| Ročna presoja razumevanja | zavrnjeno | Ni ponovljiva in ni revizijska. |
| En sam opaque score | zavrnjeno | Skrije, kateri korak manjka. |
| Zahtevati vse korake samo za core | zavrnjeno | Specializirani pomnilnik je še vedno znanje, ne predikcija. |

## Pregled

ADR se pregleda, ko se pojavijo nove vrste dokazov (npr. neodvisni
instrumenti), ko gate postane ozko grlo, ali ko je treba razlikovati več
stopenj razumevanja (npr. lokalno, meddomensko, principno).
