# NIA v produkciji

Ta dokument vsebuje **vse ukaze** za namestitev, zagon, spremljanje in
zaustavitev NIA v neprekinjenem delovanju. Izberi eno od treh poti:

1. **systemd** (priporočeno na namenskem Linux strežniku ali računalniku),
2. **Docker** (prenosljivo, brez skrbi o Python okolju),
3. **foreground** (ročni zagon za razvoj ali kratke preizkuse).

NIA v produkciji poganja `nia.supervise`: ob zagonu iz allowlistanih virov
inducira mehanizme, nato pa v ciklih poganja deterministični raziskovalni
razporejevalnik, osvežuje dokaze in meri MTTR. Ni brskalnika, HTML-ja,
crawlerja ali shranjevanja surovih podatkov.

---

## 0. Predpogoji

- Linux (systemd ali Docker), Python **3.11+**.
- Omrežni dostop do allowlistanih virov:
  `power.larc.nasa.gov`, `archive-api.open-meteo.com`,
  `waterservices.usgs.gov`.
- Dovolj prostora za `journal.sqlite`, `memory.sqlite` in loge (nekaj 100 MB
  zadostuje; surovi podatki se ne shranjujejo).
- Upoštevaj pogoje virov:
  - **Open-Meteo**: CC BY 4.0, brezplačno samo za nekomercialno uporabo z
    navedbo vira.
  - **USGS**: začasni (provisional) podatki, primerni za raziskovanje, ne za
    operativne odločitve.
  - **NASA POWER**: odprti podatki; preveri pogoje na `power.larc.nasa.gov`.

---

## 1. systemd (priporočeno)

### 1.1 Sistemski paketi (Debian/Ubuntu)

```bash
sudo apt-get update
sudo apt-get install -y python3 python3-venv python3-pip git ca-certificates
```

### 1.2 Uporabnik in mapa

```bash
sudo useradd --system --create-home --home-dir /var/lib/nia \
  --shell /usr/sbin/nologin nia || true
sudo mkdir -p /opt/nia
sudo git clone https://github.com/DanijelTech/Nia.git /opt/nia
sudo chown -R nia:nia /opt/nia
```

Če mapo že imaš, jo sinhroniziraj namesto kloniranja:

```bash
sudo rsync -a --delete --exclude .venv --exclude .git \
  /pot/do/Nia/ /opt/nia/
sudo chown -R nia:nia /opt/nia
```

### 1.3 Namestitev odvisnosti

```bash
sudo -u nia /opt/nia/deploy/install.sh --with-test
```

To ustvari `/opt/nia/.venv`, namesti NumPy, SciPy, pyarrow in testne
odvisnosti. Brez testov uporabi `deploy/install.sh` brez `--with-test`.

### 1.4 Preverjanje pred zagonom

```bash
sudo -u nia /opt/nia/.venv/bin/python -m pytest -q
sudo -u nia /opt/nia/.venv/bin/python -m pyflakes nia tests benchmarks
sudo -u nia /opt/nia/.venv/bin/python -m mypy nia benchmarks
```

### 1.5 Namestitev storitve

```bash
sudo cp /opt/nia/deploy/nia-supervisor.service /etc/systemd/system/
sudo systemctl daemon-reload
sudo systemctl enable --now nia-supervisor
```

### 1.6 Spremljanje

```bash
sudo systemctl status nia-supervisor
sudo journalctl -u nia-supervisor -f
sudo tail -f /var/log/nia/supervisor.log
sudo /opt/nia/deploy/status.sh
```

V logu so vrstice na cikel, na primer:

```text
2026-12-03 18:00:01,123 INFO nia.supervise: bootstrapped nasa_power_daily
2026-12-03 18:00:05,456 INFO nia.research.supervisor: cycle 1 completed: completed=1 blocked=0 needs_review=0 cancelled=0 recovered=0 queued=3
2026-12-03 19:00:05,789 INFO nia.research.supervisor: cycle 2 completed: ...
```

### 1.7 Zaustavitev in ponovni zagon

```bash
sudo /opt/nia/deploy/stop.sh          # pošlje stop datoteko, počaka na čist izhod
sudo /opt/nia/deploy/start.sh         # odstrani stop datoteko in zažene
sudo systemctl restart nia-supervisor
```

Ročno:

```bash
sudo touch /var/lib/nia/NIA_STOP
sudo systemctl stop nia-supervisor
```

### 1.8 Nadgradnja

```bash
sudo /opt/nia/deploy/stop.sh
sudo rsync -a --delete --exclude .venv --exclude .git \
  /pot/do/Nia/ /opt/nia/
sudo chown -R nia:nia /opt/nia
sudo -u nia /opt/nia/deploy/install.sh --with-test
sudo -u nia /opt/nia/.venv/bin/python -m pytest -q
sudo systemctl daemon-reload
sudo /opt/nia/deploy/start.sh
```

---

## 2. Docker

### 2.1 Zagon

```bash
cd /pot/do/Nia
mkdir -p data
docker compose up -d --build
```

### 2.2 Spremljanje

```bash
docker compose ps
docker compose logs -f
docker compose exec nia tail -f /data/logs/supervisor.log
```

### 2.3 Zaustavitev

```bash
touch data/NIA_STOP
docker compose down
```

Pred ponovnim zagonom odstrani stop datoteko:

```bash
rm -f data/NIA_STOP
docker compose up -d
```

Podatki ostanejo v `./data` (`journal.sqlite`, `memory.sqlite`, `logs/`).

---

## 3. Foreground (ročno)

Trajanje izbereš z `--duration`: `30m`, `1h`, `6h`, `1d`, `7d`. `--days` ostaja
združljivostna alternativa (`--days 0.0416667` ≈ 1 ura).

### 3.1 Trije vgrajeni viri so seme, ne meja

NIA ni omejena na tri vire. Vsak vir lahko rodi **več mehanizmov**: privzeto
`--multi-target` poskusi vsak merjeni stolpec kot cilj. Za vsak cilj se zgradi
derivirana shema z istim URL-jem in layoutom; če preprosta gramatika ne najde
zakona (samo konstantni model), se ta cilj pošteno zavrne, ostali pa se
nadaljujejo. `--single-target` vrne staro vedenje (en cilj na vir).

Za poljubno novo domeno uporabi JSON manifest. Širši katalog je
`deploy/sources.catalog.json` (astronomija, klima, družba, ekonomija,
demografija, biologija, zdravje, kemija, genomika, transport); navodila za
dodajanje so v [`docs/SOURCES.md`](SOURCES.md). Podprti so CSV/TSV/RDB,
Parquet/Arrow in JSON z eksplicitnim `record_path`/`field_map`. Primer je tudi
`deploy/sources.example.json`.

```bash
python -m nia.supervise --allow-external --duration 1h \
  --source-config deploy/sources.catalog.json \
  --clear-stop
```

Če podaš samo `--source-config` (brez `--source`), se uporabijo samo viri iz
manifesta. Če podaš oba, se vgrajeni in manifestni viri združijo. Manifest je
**podatek, ne koda**: dodajanje domene ne zahteva spremembe jedra.

Meja trenutnega odkrivanja ni v številu virov, ampak v **gramatiki**. Preprosta
simbolična regresija najde zakone majhne kompleksnosti; ko zakon ne obstaja v
tej gramatiki, sistem to pove (`symbolic regression found only constant
models`) in ne izmisli mehanizma. Širjenje gramatike in strukturnih enačb je
naslednji raziskovalni korak, ne skriti placeholder.

```bash
cd /pot/do/Nia
./deploy/install.sh --with-test
. .venv/bin/activate

python -m nia.supervise \
  --allow-external \
  --duration 7d \
  --cycle-seconds 3600 \
  --evidence-max-age 3600 \
  --max-steps 5 \
  --max-seconds 300 \
  --branch-max-steps 100 \
  --branch-max-seconds 1800 \
  --forget-every 1 \
  --max-evidence 2000 \
  --working-capacity 50 \
  --observe-every 1 \
  --observe-source nasa_power_daily \
  --journal nia_journal.sqlite \
  --memory nia_memory.sqlite \
  --stop-file NIA_STOP \
  --clear-stop \
  --log-file nia_supervisor.log \
  --log-level INFO
```

`--clear-stop` odstrani morebitno staro `NIA_STOP` datoteko pred zagonom.
Zaustavitev: `touch NIA_STOP` v drugi terminalski seji.

---

### 3.2 Kontinuirani način z zgovornimi logi

```bash
python -m nia --continuous --verbose --allow-external \
  --source-config deploy/sources.catalog.json \
  --journal nia_journal.sqlite \
  --memory nia_memory.sqlite
```

- `--continuous` teče neprekinjeno do stop-switcha ali časovnega proračuna.
- `--verbose` piše `nia_verbose.log` (človeško) in `nia_verbose.jsonl`
- `--max-log-records N` omeji in-memory dnevnik (privzeto 10000); JSONL
  sidecar ostane trajen
- `--web-seed URL` (repeatable), `--web-observe-every`, `--web-max-pages`,
  `--web-depth`, `--web-cross-site`, `--web-request-delay` vklopijo odprti
  internet; vsak prevzem gre skozi robots/rate/SSRF in se zabeleži
  (strukturirano). Dnevnik ima omejeno število zapisov v pomnilniku.
- Vsak cikel zapiše metakognitivno oceno in vrzeli; vsak korak oceno
  razumevanja po koraku, hipoteze, zavrnitve in falsifikacijske probe; ob
  koncu cikla še naslednje vprašanje z razlogom.
- `--branch-max-steps` / `--branch-max-seconds` omejita eno raziskovalno vejo
  (ciljni mehanizem); ko je proračun porabljen, se veja blokira in sredstva se
  preusmerijo.
- `--forget-every N` izvaja omejeno pozabljanje vsakih N ciklov; `0` ga
  izklopi. `--max-evidence` je neobvezna globalna meja arhiva dokazov, ki
  odstrani le nedosežene dokaze; `--working-capacity` omeji raven 3.
- `--observe-every N` vsakih N ciklov izvede omejeno opazovanje allowlistanih
  virov: dokazi se takoj zmanjšajo na največ 32 vrstic, mehanizmi se
  preizkusijo ali inducirajo, neuspešna indukcija pa se zabeleži kot
  `observation_gap`. `0` opazovanje izklopi. `--observe-source` izbere vire
  (privzeto tisti, iz katerih je bil narejen bootstrap).
- `--continuous` sam odstrani staro `NIA_STOP`; neposredni `nia.supervise`
  še vedno zahteva `--clear-stop`.
- `--allow-external` ostaja obvezen za omrežne vire.

## 4. Konfiguracija

Systemd enota in `deploy/run-supervisor.sh` bereta te spremenljivke:

| Spremenljivka | Privzeto | Pomen |
|---|---|---|
| `NIA_DURATION` | `7d` | dolžina enega zagona: `1h`, `6h`, `1d`, `7d` |
| `NIA_CYCLE_SECONDS` | `0` | premor med cikli; `0` pomeni neprekinjeno |
| `NIA_IDLE_SECONDS` | `30` | premor, ko je vrsta prazna |
| `NIA_EVIDENCE_MAX_AGE` | `900` | starost dokazov, po kateri agenda zahteva sveže |
| `NIA_MAX_STEPS` | `10` | nalog na cikel |
| `NIA_MAX_SECONDS` | `300` | časovna meja enega cikla |
| `NIA_CROSSCHECK` | `0` | `1` vklopi merjenje prenosa med viri |
| `NIA_LOG_LEVEL` | `INFO` | `DEBUG`, `INFO`, `WARNING`, `ERROR` |
| `NIA_STATE` | `/var/lib/nia` | journal, memory, stop datoteka |
| `NIA_LOGS` | `/var/log/nia` | rotirajoči log |
| `NIA_MEMORY` | `$NIA_STATE/memory.sqlite` | trajni pomnilnik mehanizmov |
| `NIA_JOURNAL` | `$NIA_STATE/journal.sqlite` | revizijski dnevnik in vrsta |
| `NIA_STOP` | `$NIA_STATE/NIA_STOP` | stop datoteka |

Spremembe za systemd:

```bash
sudo systemctl edit nia-supervisor
```

ali uredi `Environment=` vrstice v
`/etc/systemd/system/nia-supervisor.service`, nato:

```bash
sudo systemctl daemon-reload
sudo systemctl restart nia-supervisor
```

---

## 5. Spremljanje napredka

### 5.1 Log

```bash
sudo tail -f /var/log/nia/supervisor.log
```

Log se samodejno rotira (`--log-file`, privzeto 10 MiB × 5). Če uporabljaš
zunanji `logrotate`, uporabi `deploy/logrotate-nia`, ne obeh hkrati.

### 5.2 Revizijski dnevnik

```bash
sudo -u nia /opt/nia/.venv/bin/python - <<'PY'
import sqlite3
con = sqlite3.connect("/var/lib/nia/journal.sqlite")
for row in con.execute(
        "select timestamp, kind, status, detail from events "
        "order by event_id desc limit 20"):
    print(" | ".join(str(value) for value in row))
PY
```

### 5.3 Stanje storitve

```bash
sudo systemctl status nia-supervisor
sudo systemctl show nia-supervisor -p ActiveState -p SubState -p NRestarts
```

### 5.4 MTTR

Ob koncu vsakega zagona supervisor zapiše v log:

```text
supervisor stop: time_budget uptime=604800.0s cycles=168 completed=... errors=... recoveries=... mttr=...
```

`mttr` je povprečni čas od napake do naslednjega uspešnega cikla.

### 5.5 Rast razumevanja

Vsak cikel zapiše **vsak korak** in nato snapshot razumevanja:

```text
cycle 1 completed: completed=1 blocked=1 needs_review=0 cancelled=0 recovered=0 queued=3
  step 1: derive_predictions -> data_nasa_power_daily: completed (approved) | derived 1 falsifiable predictions for data_nasa_power_daily
  step 2: test_prediction -> data_nasa_power_daily: blocked (approved) | testing a prediction requires an adapter that can intervene
understanding: mechanisms=3 evidence=3 predictions=1 supported=0 refuted=0 untested=1 mean_rel_uncertainty=0.0136
```

Za še več podrobnosti (rationale in celoten `outcome`) uporabi
`--log-level DEBUG`. Bootstrap prav tako izpiše vseh osem korakov
(`observe`, `validate`, `split`, `discover`, `select`, `falsify`,
`calibrate`, `evaluate`), SHA-256 snapshot in izid falsifikacije.

Pomen polj:

- `mechanisms` — število mehanizmov v mreži;
- `evidence` — število dokaznih zapisov v pomnilniku;
- `predictions` — število napovedi, s `supported`, `refuted` in `untested`;
- `mean_rel_uncertainty` — povprečna relativna negotovost parametrov
  (`std/|mean|`); manjša vrednost pomeni ostrejše parametre.

Enkratni pregled:

```bash
python -m nia.status --memory nia_memory.sqlite --journal nia_journal.sqlite
python -m nia.status --memory nia_memory.sqlite --journal nia_journal.sqlite --json
python -m nia.status --memory nia_memory.sqlite --journal nia_journal.sqlite --events 100
python -m nia --status --memory nia_memory.sqlite --journal nia_journal.sqlite
python -m nia --explain P --memory nia_memory.sqlite --at T=300 --at V=1
```

Izpise tudi vsak mehanizem posebej: zakon, parametre z negotovostjo, pogoje
veljavnosti, število dokazov, napovedi in omejitve, ter zadnje revizijske
dogodke (`approval`, `task`, `supervisor_cycle`, ...).

Na systemd namestitvi:

```bash
sudo /opt/nia/deploy/understanding.sh
sudo /opt/nia/deploy/understanding.sh --json
```

Spremljanje vsakih 60 sekund:

```bash
watch -n 60 'python -m nia.status --memory nia_memory.sqlite --journal nia_journal.sqlite'
```

Rast je vidna kot povečanje `mechanisms`, `evidence` in `predictions`, ter kot
upadanje `mean_rel_uncertainty`. To ni nadomestilo za falsifikacijo: mehanizem,
ki ne prestane falsifikacije, ostane viden kot neuspeh, ne kot rast.

---

## 6. Podatki in varnostne kopije

- `/var/lib/nia/journal.sqlite` — revizijski dnevnik, vrsta in checkpointi.
- `/var/lib/nia/memory.sqlite` — štiristopenjski pomnilnik mehanizmov.
- `/var/log/nia/supervisor.log` — človeško berljiv napredek.

Varnostna kopija (storitev najprej ustavi, da sta SQLite datoteki konsistentni):

```bash
sudo /opt/nia/deploy/stop.sh
sudo tar -czf "nia-backup-$(date +%F).tar.gz" /var/lib/nia /var/log/nia
sudo /opt/nia/deploy/start.sh
```

Surovi podatki se ne shranjujejo; v pomnilniku so mehanizmi, v dnevniku pa
revizijska sled in SHA-256 odtisi prevzemov.

---

## 7. Varnost in pogoji uporabe

- `--allow-external` je obvezen in je vgrajen v `deploy/run-supervisor.sh`.
- Vsak vir je na eksplicitnem allowlistu; ni privzetega gostitelja.
- Preusmeritve, poverilnice v URL-ju, neprivzeta vrata in prevelika telesa so
  zavrnjeni.
- Odprti web observer (`nia/web/`) spoštuje robots.txt, rate limit in SSRF
  zaščito; ni headless prijave, paywall obhoda ali shranjevanja celih strani.
- Za odprti web uporabi `--web-seed URL --web-observe-every 1 --allow-external`.
- Open-Meteo je dovoljen samo za nekomercialno uporabo z navedbo vira.
- USGS podatki so začasni; ne uporabljaj jih za operativne odločitve.
- Observacijski viri ne dopuščajo `do()`; vzročne trditve so pogojne.

---

## 8. Odpravljanje težav

**`refusing to fetch remote sources without --allow-external`**
Zaženi prek `deploy/run-supervisor.sh` ali dodaj `--allow-external`.

**Bootstrap enega vira pade**
V logu je točen razlog. Pogosti vzroki: nedosegljiv vir, spremenjena shema,
manjkajoče vrednosti (USGS jih zavrže in prešteje), prekoračen `max_bytes`.
Ostali viri se bootstrappajo naprej.

**Storitev se ponovno zažene v zanki**
`Restart=on-failure` restarta samo ob napaki. Preveri:

```bash
sudo journalctl -u nia-supervisor -n 100 --no-pager
sudo tail -n 100 /var/log/nia/supervisor.log
```

**Po 7 dneh se storitev ustavi**
To je načrtovan čist izhod (`--duration 7d`). Za nov blok:

```bash
sudo /opt/nia/deploy/start.sh
```

Za daljši neprekinjen blok povečaj `NIA_DURATION` (npr. `30d`).

**Stop datoteka blokira zagon**
Supervisor se ne zažene, če `NIA_STOP` obstaja; v logu piše
`stop file ... exists`. `deploy/start.sh` jo odstrani. Ročno:
`sudo rm -f /var/lib/nia/NIA_STOP`, ali za foreground dodaj `--clear-stop`.
Sistemd enota ima `RestartPreventExitStatus=2`, zato blokada ne povzroči
restart zanke.

**Dva superviserja hkrati**
Ne zaganjaj dveh procesov z istim `NIA_STATE`; SQLite bo zaklenjen. Uporabi
ločene mape ali eno storitev.

---

## 9. Kaj 7-dnevni zagon dokaže in česa ne

Dokaže:

- neprekinjeno delovanje skozi cikle, z obnovitvijo po napakah in meritvijo
  MTTR;
- ponovljivo pridobivanje dokazov iz allowlistanih strukturiranih virov;
- indukcijo, falsifikacijo in kalibracijo mehanizmov v živi zanki;
- revizijsko sled s SHA-256 in časom vsakega prevzema.

Ne dokaže:

- vzročnosti iz observacijskih podatkov brez identifikacijskih predpostavk;
- da se vsak mehanizem prenese na vsak vir (crosscheck to izmeri, ne ugiba);
- da je sistem razumel ves svet; dokazuje le, da je infrastruktura za
  razumevanje živa in merljiva.

## 10. Izdajna vrata

Pred vsako izdajo poženi polna vrata iz čistega okolja:

```bash
python -m pip install -e ".[test]"
python -m benchmarks.release_check --full
python -m benchmarks.reproduce --check
```

- `benchmarks/release_report.json` vsebuje verzijo, okolje in vsak prehod.
- `benchmarks/reproducibility.json` vsebuje okolje in funkcionalne digeste.
- `docs/RELEASE_CHECKLIST.md` je človeški checklist, vključno z oznako
  `v1.0.0`.
- CI zažene polna vrata na vsaki oznaki `v*` in naloži poročilo kot artefakt.

**Licenca:** pred formalno distribucijo mora lastnik izbrati licenco in jo
dodati (ADR-0007).  Do takrat `v1.0.0` označuje kodo za pregled in testiranje,
ne podeljuje pa pravice do redistribucije.
