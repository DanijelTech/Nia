# ADR-0006 — Varna avtonomija, checkpointing in revizijska sled

- **Status:** sprejeto (Faza 6, prvi increment)
- **Datum:** 2026-12-03
- **Povezave:** `nia/research/autonomy.py`, `nia/research/agenda.py`,
  `nia/research/execution.py`, `nia/resources.py`,
  `docs/DEVELOPMENT_PLAN.md`

## Kontekst

Faza 6 zahteva dolgotrajno avtonomno raziskovanje, ki se po padcu obnovi,
ne ponavlja že opravljenih korakov in ne izvaja zunanjih akcij brez odobritve.
NIA mora ostati pregledna in varna, hkrati pa ne sme postati shramba podatkov
ali nepregleden agent brez revizijske sledi.

Prvi increment ne uvaja razporejevalnika v oblaku. Uvaja izvršljivo jedro, na
katerem lahko kasnejši razporejevalnik temelji:

- dnevnik odločitev in izidov,
- checkpoint končanih raziskovalnih nalog,
- idempotentno nadaljevanje po ponovnem zagonu,
- odobritvena vrata za zunanje poskuse,
- kill switch ter omejitve korakov in časa,
- preverjanje proračuna virov pred vsakim korakom.

## Odločitev

1. **SQLite dnevnik.** `ResearchJournal` hrani append-only dogodke
   (`approval`, `task`, `resource`) in ločeno tabelo končanih nalog. Dnevnik je
   majhen revizijski artefakt, ne podatkovno jezero.
2. **Deterministični ID naloge.** `task_id_for_question()` izračuna ID iz
   vrste vprašanja, cilja in podrobnosti. Enako vprašanje v enakem stanju ima
   enak ID; sprememba stanja ustvari novo nalogo.
3. **Idempotentno nadaljevanje.** Naloga, označena kot končana
   (`completed`, `supported`, `refuted`), se ob ponovnem zagonu preskoči.
   Blokirane ali nedokončane naloge se ne označijo kot končane in se lahko
   ponovijo v novi seji.
4. **Odobritvena vrata.** `ApprovalPolicy` odloča pred vsako nalogo. Privzeta
   politika `DenyExternalActions` dovoli interne adapterje (simulacija,
   zgodovinski podatki) in zavrne zunanje akcije, razen če je zunanji dostop
   izrecno odobren. Vsaka odločitev se zabeleži.
5. **Kill switch in omejitve.** `stop_requested` (npr. `FileStopSwitch`) se
   preveri pred vsakim korakom; `max_steps` in `max_seconds` omejujeta sejo.
6. **Proračun virov.** Pred vsakim korakom se preveri `ResourceGovernor` in
   `MemoryStore.enforce_budget()`; prekoračitev ustavi sejo in se zabeleži.
7. **Obnovitev omrežja.** `load_network_from_memory()` rekonstruira aktivno
   omrežje iz trajnih mehanizmov v pomnilniku. Checkpointi skrbijo, da se
   končane naloge ne ponovijo.
8. **Brez shrambnega širjenja.** Dnevnik in checkpointi so majhni; ADR ne
   uvaja DuckDB/Parquet, 10M zapisov ali kopičenja surovih podatkov. To ostaja
   pogojno ob izmerjenem triggerju.

## Utemeljitev

- **Varnost pred avtonomijo.** Zunanji poskus se ne izvede brez eksplicitne
  odločitve; privzeto je zavrnjen.
- **Ponovljivost.** Deterministični ID-ji in checkpointi omogočajo varen
  restart brez podvajanja raziskovalnih korakov.
- **Revizijska sled.** Vsaka odobritev, izid in prekoračitev virov je
  zapisana; človek lahko rekonstruira pot odločitev.
- **Ločitev od shrambe.** Dnevnik je dokaz o odločitvah, ne zbirka podatkov.
- **Skromen prvi korak.** Jedro je dovolj majhno za teste in kasnejši
  razporejevalnik, ne da bi zamenjalo vizijo razumevanja.

## Posledice

**Pozitivne:**
- varen restart in idempotentni koraki;
- privzeto zavrnjene zunanje akcije;
- popolna revizijska sled odločitev;
- kill switch in omejitve korakov/časa;
- osnova za kasnejši razporejevalnik in človeka v zanki.

**Cena:**
- SQLite dnevnik je dodatna majhna odvisnost znotraj obstoječe SQLite
  infrastrukture;
- deterministični ID-ji so odvisni od stabilne serializacije vprašanja;
- blokirane naloge se v isti seji ne ponavljajo, v novi seji pa se lahko
  ponovijo (namerno).

## Alternativne možnosti

| Možnost | Odločitev | Razlog |
| --- | --- | --- |
| Samodejno odobri vse zunanje akcije | zavrnjeno | Krši varnostna vrata in človeka v zanki. |
| Checkpoint celotnega `ResearchLoop` z RNG in NumPy stanjem | odloženo | Krhko in veliko; checkpointi na ravni nalog zadoščajo za prvi increment. |
| Dnevnik v JSONL brez transakcij | zavrnjeno | SQLite daje atomarne zapise in poizvedbe po končanih nalogah. |
| Razporejevalnik v oblaku takoj | odloženo | Najprej lokalno jedro z auditem in obnovitvijo. |
| Shramba 10M zapisov za avtonomijo | zavrnjeno | Avtonomija ne potrebuje več shrambe; potrebuje varne odločitve in sled. |

## Pregled

ADR se pregleda ob uvedbi razporejevalnika, človeka v zanki za zunanje akcije
in dolgotrajnega nadzora. Takrat se odloči, ali checkpointi na ravni nalog
zadostujejo ali je potreben boljši mehanizem obnovitve.
