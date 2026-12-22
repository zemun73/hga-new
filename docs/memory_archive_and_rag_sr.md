# Arhiva memorije i RAG (grana `memory-archive`, nije instalirano)

## Arhitektura

```
HGA mozak ──> MemoryStore (aktivno, do 1000; .storage)        nepromenjeni algoritmi
                 │ limit / starost / zamena / zaboravljanje / pad pouzdanosti / oštećen zapis
                 ▼
              outbox (u istom .storage upisu) ──> /config/hga_archive/memory-archive.jsonl
                                                   samo dopisivanje, fsync, pun originalni zapis
                                                        │ scripts/hga_rag.py ingest (ručno)
                                                        ▼
                                             PostgreSQL, zasebna šema hga_rag
                                             record · vector(1024) · edge · meta
```

- Zapis napušta outbox tek kada je na disku. Ako upis ne uspe, ostaje sačuvan i pokušava se ponovo.
- Uključuje se opcijom **Arhiviraj stare uspomene** (HGA NEW podešavanja). Podrazumevano je isključena.
- Servis `hga_memory` (samo admin): `search_archive`, `reactivate`; `forget` skriva i arhivirani zapis.
- Vraćeni zapis zadržava ID, tekst, metapodatke i vreme nastanka; `uses` i `last_used` se uvećavaju.

## Šta je povezano sa HGA, a šta nije

| Deo | Stanje |
|---|---|
| Arhiva, pretraga arhive po tekstu, vraćanje | povezano (iza opcije) |
| `rag.Retriever` (ruter, keš, limit konteksta, live senzori, merenje) | biblioteka i testovi; **ne poziva ga LLM tok** |
| Graf relacija (`hga_rag.edge`) | puni se pri uvozu; čita se funkcijom `related` |
| `decision.decision_brief`, `decision.recurring` | biblioteka i testovi; ništa ne izvršava |

Izvršavanje, odobrenja i provera rezultata ostaju isključivo u postojećem Tool Gateway-u.

## Uvoz i pretraga (tek posle odobrenja za bazu)

Lozinka ide iz `~/.pgpass`, nikada u komandu.

```
python scripts/hga_rag.py ingest --archive /config/hga_archive --dsn "host=H port=5433 dbname=hga user=U"
python scripts/hga_rag.py search "upit" --dsn "..."
```

`--ollama http://PC:11434` dodaje BGE-M3 vektore. Bez toga radi samo tekstualna pretraga.
Korisniku treba pravo da napravi šemu i ekstenzije `vector` i `pg_trgm`.

## Potpun PostgreSQL backup

Obuhvata sve tabele (`store`, `store_vectors`, `store_migrations`, `vector_migrations`,
`checkpoints`, `checkpoint_blobs`, `checkpoint_writes`, `checkpoint_migrations`,
`hga_embedding_model`, tabele za lica i opise, `hga_rag.*`), originalne tekstove, vektore,
indekse, sekvence i ekstenzije. Uzima se cela baza, bez biranja tabela.

```
pg_dump    -h 192.168.1.21 -p 5433 -U KORISNIK -d hga -Fc -f hga_DATUM.dump
pg_dumpall -h 192.168.1.21 -p 5433 -U KORISNIK --globals-only --no-role-passwords -f hga_globals.sql
pg_restore --list hga_DATUM.dump        # provera da se arhiva čita
sha256sum hga_DATUM.dump > hga_DATUM.sha256
```

- `pg_dump` mora biti iste ili novije verzije od servera.
- `pg_dumpall` obično traži superkorisnika; bez njega preskočite taj red.
- Dump sadrži lične podatke: čuvajte ga kao poverljiv.

**Provera vraćanjem, u novu praznu bazu (nikada preko postojeće):**

```
createdb   -h H -p 5433 -U K hga_restore_test
pg_restore -h H -p 5433 -U K -d hga_restore_test --exit-on-error hga_DATUM.dump
psql ... -d hga_restore_test -c "select count(*) from store" -c "select count(*) from store_vectors"
```

Brojevi moraju odgovarati izvoru. Ciljni server mora imati `pgvector`.

**Van baze** (dump ih ne sadrži): aktivna memorija (`/config/.storage/…hga_new_memory`),
`/config/hga_archive/`, `/config/hga_backups/`. Pokriva ih pun HA backup.

## Vraćanje prethodnog stanja

1. Isključite opciju arhive. Pre toga proverite da u `.storage` zapisu nema ključa `outbox`;
   stariji kod bi ga odbacio.
2. Instalirajte prethodnu verziju (`main`, `12caaeb`).
3. `hga_rag` je samo kopija; `DROP SCHEMA hga_rag CASCADE` ne dira postojeće tabele.
4. Fajlove u `hga_archive` i `hga_backups` ne brišite.

## Benchmark

`scripts/hga_rag_bench.py --dsn …` (baca šemu `hga_rag` — samo za probnu bazu!).

10.000 sintetičkih zapisa, 200 zahteva (pola pitanja o istoriji iz skupa od 20, pola komande,
pozdravi i senzori), PostgreSQL 16 + pgvector 0.6, 2 CPU jezgra:

| | pre | samo indeksi | posle |
|---|---|---|---|
| medijana | 233–261 ms | 102–107 ms | 0,3–0,4 ms |
| p95 | 364–377 ms | 128–264 ms | 105–121 ms |
| ukupno | 47–49 s | 15–17 s | 2,0–2,4 s |
| pozivi modela | 200 | 200 | 19 |
| znakova konteksta | 88.001 | 88.001 | 72.408 |
| pogodak u prvih 8 | 100/100 | 100/100 | 100/100 |

"Pre" je ista nova pretraga bez indeksa, keša i rutera; to **nije** merenje sadašnjeg HGA.
Model za embedding je zamena, pa njegovo vreme nije izmereno. Medijana "posle" je mala jer se
većina zahteva preskoči ili dođe iz keša; hladna pretraga traje oko 100 ms. NAS će dati druge brojke.
