# Katalog virov in dodajanje novih domen

NIA ni omejena na tri vgrajene vire. Vir je **podatek, ne koda**: vsak vir
deklarira URL, shemo z enotami, licenco, citat in layout. Katalog je zato
razširljiv brez spremembe jedra.

## 1. Katalog, ki je na voljo

`deploy/sources.catalog.json` vsebuje strukturirane vire iz več domen:

| Vir | Domena | Format | Licenca |
|---|---|---|---|
| `nasa_exoplanet` | astronomija | CSV (NASA Exoplanet TAP) | NASA public data |
| `noaa_co2` | klima | CSV (NOAA GML) | NOAA GML, citation required |
| `owid_life_expectancy` | družba in zdravje | CSV (OWID) | CC BY 4.0 |
| `owid_gdp_per_capita` | ekonomija | CSV (OWID / World Bank) | CC BY 4.0 |
| `owid_population` | demografija | CSV (OWID) | CC BY 4.0 |
| `uniprot_human` | biologija | TSV (UniProt REST) | CC BY 4.0 |

Poleg tega so vgrajeni `nasa_power_daily`, `open_meteo_archive` in
`usgs_water` (Zemlja, vreme, hidrologija).

Zagon samo s katalogom:

```bash
python -m nia.supervise --allow-external --duration 1h \
  --source-config deploy/sources.catalog.json
```

Če dodaš še `--source nasa_power`, se vgrajeni in katalog združijo. Če podaš
samo `--source-config`, se uporabi samo katalog.

## 2. Kako dodati nov vir

V `deploy/sources.catalog.json` (ali v svojem manifestu) dodaj objekt:

```json
{
  "name": "my_source",
  "url": "https://example.org/data.csv",
  "license": "CC BY 4.0",
  "citation": "Author, dataset title.",
  "format_suffix": ".csv",
  "layout": {
    "delimiter": ",",
    "header_prefix": "time,",
    "strip_header_units": true,
    "header_renames": {"temperature_2m": "T2M"},
    "keep_columns": ["T2M", "RH2M"],
    "skip_missing_rows": true,
    "missing_values": ["", "-999"]
  },
  "schema": {
    "name": "my_source",
    "target": "T2M",
    "columns": [
      {"name": "T2M", "unit": "degC", "role": "target",
       "minimum": -90.0, "maximum": 60.0},
      {"name": "RH2M", "unit": "%", "role": "input",
       "minimum": 0.0, "maximum": 100.0}
    ]
  }
}
```

Pravila:

1. **URL mora biti na allowlistu** prek vira samega; ni globalnega allowlista.
2. **Licenca in citat sta obvezna.** Brez njiju se vir ne naloži.
3. **Vsak stolpec ima enoto in vlogo** (`input`, `target`, `context`, `time`).
4. **Meje so trde.** Podatek zunaj mej se zavrne; sistem ga ne popravi tiho.
5. **Manjkajoče vrednosti** se zavrnejo ali zavržejo s štetjem v
   `Dataset.metadata` (`skip_missing_rows=True`), nikoli tiho.
6. **Layout je ekspliciten.** Za CSV/TSV/RDB uporabi `CsvLayout`; za
   Parquet/Arrow je potreben `pyarrow`.

## 3. Podprti formati

- CSV, TSV, whitespace in RDB (tab-separated) prek standardne knjižnice.
- Parquet, Arrow IPC in Feather prek neobveznega `pyarrow`.
- JSON API-ji **še niso podprti** v splošnem manifestu. Za JSON je potreben
  ekspliciten JSON-records adapter z mapiranjem zapisov v shemo; dokler tega
  ni, se JSON vir zavrne, namesto da bi ga sistem ugibal.

## 4. Preverjanje vira

```bash
python -m nia.supervise --allow-external --duration 1h \
  --source-config deploy/sources.catalog.json --log-level DEBUG
```

V logu so vsi koraki bootstrapa (`observe`, `validate`, `split`, `discover`,
`select`, `falsify`, `calibrate`, `evaluate`), SHA-256 snapshot in razlog
morebitne zavrnitve. Po zagonu:

```bash
python -m nia.status --memory nia_memory.sqlite \
  --journal nia_journal.sqlite --events 100
```

## 5. Poštene meje

- Katalog ni „vse, kar obstaja“. Je **kuriran, razširljiv seznam**; vsaka nova
  domena je nov vnos, ne nova koda.
- Viri so večinoma **zgodovinski ali periodični**, ne neprekinjeni senzorski
  tokovi. Za živo opazovanje so potrebni viri, ki objavljajo nove meritve
  (npr. USGS P1D), ali lastni senzorji.
- Observacijski viri ne dopuščajo `do()`; vzročne trditve ostanejo pogojne.
- Preprosta gramatika ne najde vsakega zakona. Cilji, za katere obstaja samo
  konstantni model, se zavrnejo z jasnim sporočilom; to ni napaka, ampak meja
  odkrivanja.
- JSON API-ji (WHO, World Bank JSON, PubChem, GBIF, ...) čakajo na JSON-records
  adapter. To je naslednji korak za širjenje, ne skriti placeholder.
