# AI a törvényhozásban: Jogszabályi koherencia és mintázatok vizsgálata LLM-ekkel 

**Ipari partner:** Nemzeti Adó- és Vámhivatal	

A modern jogrendszerekben a jogszabályok folytonos növekedése és azok folyamatos, időbeli változása olyan komplexitást eredményez, amely manuális módszerekkel már nem kezelhető hatékonyan. Gyakoriak a rejtett ellentmondások és a strukturális anomáliák. A projekt célja ezen problémák orvoslása a legújabb, lokálisan futtatható nagy nyelvi modellek (LLM-ek) és szemantikus elemzési módszerek alkalmazásával. A fejlesztés eredményeként egy olyan prototípus jön létre, amely képes jelezni a potenciális koherencia-hibákat, illetve segíti a felhasználót az adott ügyhöz kapcsolódó releváns jogszabályok megtalálásában. A hallgató feladata a témához kapcsolódó nemzetközi szakirodalom megismerése után a releváns jogszabályi adatbázisok beszerzése, tisztítása, szegmentálása, vizualizációja és előkészítése a tanításhoz. A kísérletezés és fejlesztés során széleskörű teszteket kell végezni különböző szövegbeágyazási (embedding) technikákkal, klaszterezési eljárásokkal, valamint modell-finomhangolást (fine-tuning) kell végrehajtani jogi szöveg segítségével. A folyamat magában foglalja a modellek tervezését és objektív kiértékelését is, végül pedig az elért eredmények precíz dokumentálása és prezentálása zárja a projektet. Elvárások a jelentkezővel szemben: - Középhaladó szintű Python programozási ismeret. - Elkötelezettség a gépi tanulás és az adatelemzés iránt. - A nemzetközi szakirodalom és dokumentációk feldolgozásához elengedhetetlen az olvasási szintű angol nyelvtudás. - Heti rendszerességű, kitartó munkavégzés. - Precíz forráskód és dokumentáció készítése, az etikus adatkezelési elvek szigorú betartása. A munka együttműködésben zajlik a Nemzeti Adó- és Vámhivatal (NAV) Mesterséges Intelligencia Munkacsoportjával, így a hallgató valós, ipari és közigazgatási problémák megoldásán dolgozhat.

**BME VIK - Önálló laboratórium (vitmal01)**

**Készítette:** Horváth Benedek Ferenc ( NHIFES )

---

## Projektleírás
A modern jogrendszerekben a jogszabályok folytonos növekedése olyan komplexitást eredményez, amely manuális módszerekkel már nem kezelhető. A projekt célja egy olyan prototípus létrehozása lokálisan futtatható nagy nyelvi modellekkel (LLM), amely képes jelezni a potenciális koherencia-hibákat, és segíti a releváns jogszabályok megtalálásában.

## Technikai Architektúra
A rendszer mikroszolgáltatás-alapú, konténerizált környezetben működik:
* **Adatbázis:** PostgreSQL 15 + pgvector & pgadmin bővítmény
* **Feldolgozó egység:** Python 3 alapú szkriptek
* **Embedding modell:** `intfloat/multilingual-e5-large` (1024 dimenzió, GPU-n fut)
* **LLM (lokálisan, Ollama):** `gemma3:4b` a válaszgeneráláshoz és a KG-kapcsolatokhoz, `qwen2.5:7b` a RAG-triád bírájaként
* **Reranker:** `BAAI/bge-reranker-v2-m3` (többnyelvű cross-encoder, CPU-n, bemenet max. 1024 token); a korábbi `cross-encoder/ms-marco-MiniLM-L-6-v2` abláció (`RERANK_MODEL` környezeti változó)
* **NLI modell:** `MoritzLaurer/mDeBERTa-v3-base-mnli-xnli` - Groundedness méréséhez, lokálisan futtatva
* **Adatforrás:** Nemzeti Jogszabálytár (njt.hu) — ÁFA és SZJA törvények 2010–2027 közötti PDF verziói (48 verzió: 22 ÁFA + 26 SZJA), az njt.hu **új exportformátumában** (oldalankénti lábjegyzet-apparátus, tipográfiailag kódolt jogszabály-hierarchia)

---

## Előfeltételek
 
A rendszer futtatásához az alábbiak szükségesek:
 
| Szoftver | Verzió | Leírás |
| :--- | :--- | :--- |
| Docker Desktop | legújabb | Konténerek futtatásához |
| NVIDIA Container Toolkit | legújabb | GPU hozzáférés Dockerből |
 
### Környezeti változók

A repó gyökerében kell egy `.env` fájl ezekkel a kulcsokkal: `POSTGRES_USER`, `POSTGRES_PASSWORD`, `POSTGRES_DB`, `HF_TOKEN`.

### Ollama (Docker-konténerként fut, külön telepítés nem kell)

Az Ollama a `docker-compose.yml`-ben önálló szolgáltatásként (`ollama`) fut, GPU-val. A modelleket az `E:/Ollama` mappában tárolja, ennek léteznie kell. A többi konténer a Docker belső hálóján, az `ollama:11434` címen éri el; a hostra kitett port (`127.0.0.1:11435`) csak diagnosztikára való. Biztonsági okból minden kitett port csak a `127.0.0.1` címen figyel, így a szolgáltatások kívülről nem érhetők el.

```bash
docker compose up -d db ollama
docker exec szakdoga_ollama ollama pull gemma3:4b    # generálás, KG-kapcsolatok
docker exec szakdoga_ollama ollama pull qwen2.5:7b   # RAG-triád bíró
docker exec szakdoga_ollama ollama list
```

A Hugging Face modellek első használatkor töltődnek le a `model_cache` mappába.

---

## Adatbázis séma

Az alap 7 táblát a `database/schema.sql` hozza létre, **csak üres `postgres_data` mappánál**, a konténer első indításakor:

| Tábla | Szerepe |
| :--- | :--- |
| `laws` | A törvények statikus metaadatai (név, azonosító, témakör) |
| `law_versions` | Egy törvény időbeli verziói — melyik PDF mettől meddig volt hatályos |
| `law_sections` | Paragrafus szintű bontás, tisztított szöveg, MD5 hash és a **jogszabályi hierarchia** (`part`, `chapter`, `chapter_title`, `section_title`) |
| `section_changes` | Verzióközi változáskövetés — mi változott, mi maradt ugyanaz |
| `document_chunks` | Feldarabolt, vektorizált szövegegységek metaadatokkal és embedding vektorral |
| `section_references` | GraphRAG gráf-élek: „az X szakasz hivatkozik az Y szakaszra" |
| `graph_metrics` | Hálózatelemzési metrikák szakaszonként (fokszám, PageRank, betweenness, komponens) |

A tudásgráf 4 táblája külön fájlban van (`database/kg_schema.sql`), és **kézzel kell alkalmazni** (lásd [Tudásgráf](#tudásgráf-kg)):

| Tábla | Szerepe |
| :--- | :--- |
| `kg_runs` | Egy KG-építés egy hatályállapotra (`snapshot_date`) |
| `kg_nodes` | Csomópontok: törvény, rész, fejezet, szakasz, fogalom, külső jogszabály, összeg |
| `kg_edges` | Típusos élek forrásszakasszal és szövegrészlettel |
| `kg_node_metrics` | A KG hálózati metrikái (fokszám, PageRank, betweenness, komponens) |

A részletes tábla- és mezőleírásokat a [`database/database_readme.md`](database/database_readme.md) tartalmazza.

Az adatbázis kiegészítve `pgadmin` bővítménnyel, az adatbázis egyszerűbb, webes kezelése érdekében.

## Adatfeldolgozási pipeline

A szkripteket az alábbi sorrendben kell futtatni. Minden lépés a megelőző lépés eredményére épül. Nulláról indulva a teljes sor:

```bash
docker compose build
docker compose up -d db ollama

docker compose run --rm scraper python main.py
docker compose run --rm scraper python parser.py
docker compose run --rm scraper python data_analyzer.py
docker compose run --rm scraper python gap_analysis.py
docker compose run --rm scraper python reference_extractor.py
docker compose run --rm scraper python reference_extractor.py --all-versions   # historikus keresés
docker compose run --rm scraper python graph_analysis.py
docker compose run --rm scraper python chunker.py
docker compose run --rm scraper python chunker.py --all-versions               # historikus keresés
docker compose run --rm embedder python embedder.py
docker exec szakdoga_db psql -U onlab_user -d jogszabaly_db -c "REINDEX INDEX idx_document_chunks_embedding;"
```

Utána a [Tudásgráf](#tudásgráf-kg) lépései, majd a felület és a [kiértékelés](#kiértékelés) következik. A parancsokat PowerShellből futtasd: a Git Bash átírja a konténeren belüli `/app/...` útvonalakat.

> **Dátumfüggés:** a `reference_extractor.py` és a `chunker.py` alapmódja a futás napján hatályos szöveget dolgozza fel; az `--all-versions` mód a többi verziót additívan hozzáteszi (lásd [Historikus keresés](#historikus-keresés)). Az állományban van `2027-01-01`-es ÁFA-verzió, ezért ettől a naptól más lesz a korpusz, és az [ellenőrző számok](#ellenőrző-számok) és a gold kérdéssor szakaszai is eltérhetnek.

### 1. `main.py` — PDF-ek regisztrálása
Beolvassa a `/app/data/afa` és `/app/data/szja` mappákban található PDF fájlokat, és felveszi őket az adatbázisba (`laws` és `law_versions` táblák). A fájlnévből kinyeri a hatálybalépés dátumát (pl. `2024-01-01_afa.pdf`). Minden újonnan felvett verzió `pending` státusszal kerül be.

**Lemez ↔ adatbázis konzisztencia-ellenőrzés:** a futás végén összeveti a mappában lévő fájlokat a DB-ben regisztrált verziókkal, és nevesítve jelzi, ha egy fájl nem került be, vagy ha egy DB-rekord már nem létező fájlra mutat. A `cursor.rowcount` alapján a *tényleges* beszúrásokat számolja (a korábbi verzió az `ON CONFLICT DO NOTHING` esetén is „Hozzáadva"-t írt ki, így a kimenet nem a valóságot mutatta). Erre azért van szükség, mert ha a PDF-letöltés még folyamatban van — vagy a Docker Desktop bind-mountja még nem propagálta a friss fájlt a konténerbe —, csendben hiányos inventárium keletkezne.

```bash
docker compose run --rm scraper python main.py
```

### 2. `parser.py` — Szöveg kinyerése és paragrafusokra bontás
A `pending` státuszú PDF verziókat feldolgozza, és a `law_sections` táblába menti. A kinyerés **tipográfia-alapú, span-szintű** (PyMuPDF `get_text("dict")`), nem a nyers szövegen futó regex-heurisztika.

**Miért:** az njt.hu új exportformátumában a teljes állományon (48 PDF) mindössze **öt font** szerepel, és a fontnév maga kódolja a jogszabály hierarchiáját:

| Font | Szerepe |
| :--- | :--- |
| `TimesNewRomanPSMT` | törzsszöveg |
| `TimesNewRomanPS-BoldMT` | § jelölés (szakasz-fejléc) |
| `TimesNewRomanPS-ItalicMT` | Fejezet, fejezet-alcím, melléklet-fejléc |
| `TimesNewRomanPS-BoldItal` | szakaszcím (a § feletti cím) |
| `Inter-Bold` | a dokumentum főcíme |

A sor típusát az **első látható span** fontja és a sor legnagyobb betűmérete dönti el. Ez négy problémát old meg a gyökerénél:

1. **Oldalankénti lábjegyzet-apparátus:** a jegyzetek 9,0 pt-osak, a fejléc/oldalszám 7,7 pt, a törzs 10,2–10,3 pt — a 10 pt alatti sorok egyszerűen kimaradnak. (A korábbi, végblokkos horgonyra épülő `strip_footnote_apparatus` az új formátumon használhatatlan volt: a nyitóformula az **1. oldal láblécében** illeszkedik, így a törvény 0,2%-át hagyta volna meg.)
2. **Beragadt lábjegyzetszámok:** a felső indexű span-ok (`flags & 1`) nem kerülnek a szövegbe, tehát nincs több `(3)552 A viszonteladó` típusú szennyezés.
3. **Hamis szakaszok:** a valódi szakasz-fejléc **bold**, a sor elejére csúszott § *hivatkozás* nem — így a korábbi `253/I. §` típusú hamis szakasz nem keletkezhet.
4. **Jogszabályi hierarchia:** ugyanabban a bejárásban kinyeri a `part` / `chapter` / `chapter_title` / `section_title` értékeket. A többsoros szakaszcím sorait összefűzi: folytatósor a kisbetűvel kezdődő, illetve a szimpla sorközzel következő címsor; a nagybetűs, dupla sorközű címsor új, alárendelt alcím (pl. „Teljesítés helye termék értékesítése esetében” / „Általános szabály”), ilyenkor az alsó a § címe.

**Mellékletek:** az első `N. számú melléklet a(z) … törvényhez` fejlécnél a feldolgozás megáll — a mellékletek **szándékosan nem kerülnek az adatbázisba**. A `törvényhez` szó kötelező elem a mintában, különben a törzsszöveg hivatkozásai (`"az 1. számú mellékletben meghatározottak"`) is illeszkednének, és a feldolgozás már a 2. oldalon leállna.

**Formátum-védelem:** ha a PDF-ben nincs `Lekérdezés ideje:` marker (tehát nem az új export), a parser **hibát jelez és kihagyja a fájlt** — nem gyárt csendben rossz adatot a nem érvényes tipográfiai feltevésekkel.

**Idempotens mentés:** `ON CONFLICT (version_id, section_number) DO UPDATE`, tehát az újrafuttatás felülírja a korábbi betöltést. (A korábbi `DO NOTHING` miatt egy javított parser nem frissítette a már betöltött adatot, csak teljes `DELETE` után.) A `--all` kapcsoló minden verziót újrafeldolgoz, nem csak a `pending`-eket.

```bash
docker compose run --rm scraper python parser.py
docker compose run --rm scraper python parser.py --all   # minden verzió újra
```

### 3. `data_analyzer.py` — Szövegtisztítás
A már kinyert szövegeken futtatja a tisztítási pipeline-t:
- **Sorvégi elválasztások javítása:** pl. `"adó-\nalany"` → `"adóalany"`
- **Whitespace normalizálás:** dupla szóközök, sortörések egységesítése
- **§-jel formázás:** pl. `"1§"` → `"1. §"`
- **Bekezdésszámozás:** pl. `"(1)Az adóalany"` → `"(1) Az adóalany"`

A tipográfia-alapú parser már eleve tiszta szöveget ad, így ez a lépés ma inkább **védőháló**, mint érdemi tisztítás.

> **Kivett lépés — keresztbeutalások egységesítése.** A `normalize_cross_references` **ragokat vágott le**, és ezzel nyelvtanilag hibás szöveget hagyott a RAG-korpuszban: `"121. §-on alapul"` → `"121. § alapul"`, `"(4) bekezdésben meghatározott"` → `"(4) bek. meghatározott"`, `"161. §-ban nem szabályozott"` → `"161. § nem szabályozott"`. A hivatkozás-kinyerés **nem igényli**: a `reference_extractor.py` a `SECTION_REF_PATTERN` `num` csoportjából képzi a gráf-élt, ami a ragtól független — a normalizált `bek.` forma csak a `raw_match` diagnosztikai mezőt gazdagította. Az alkalmazott elv: a **tárolt szöveg legyen forráshű**, a normalizálást a fogyasztó végezze a saját olvasásán. A függvény azóta a kódból is kikerült.

A szkript alapértelmezésben **azonnal ment** (`run_cleaning(dry_run=False)`). Ha előbb csak a változásokat akarod látni, a fájl végén állítsd `dry_run=True`-ra.

```bash
docker compose run --rm scraper python data_analyzer.py
```

### 4. `gap_analysis.py` — Verzióközi változáskövetés
Összehasonlítja az egymást követő törvényverziókat hash alapján, és feltölti a `section_changes` táblát. Minden szakaszt besorol:
- `unchanged` — a szöveg nem változott
- `modified` — a tartalom módosult
- `added` — az előző verzióban még nem szerepelt
- `removed` — az aktuális verzióból hiányzik



```bash
docker compose run --rm scraper python gap_analysis.py
```

### 5. `reference_extractor.py` — Hivatkozási gráf
A ma hatályos szakaszok szövegéből kinyeri a jogszabályi hivatkozásokat (`internal`, `cross_law`, `external`), és a `section_references` táblába menti. Az él hatályossága a forrásverzióé (`valid_from`, `valid_to`).

Az `--all-versions` mód (historikus keresés) azokat a verziókat dolgozza fel, amelyeknek még nincs éle. Additív: a meglévő éleket nem törli, a mai gráf nem változik. A `--dry-run` csak kiírja az eredményt.

```bash
docker compose run --rm scraper python reference_extractor.py
docker compose run --rm scraper python reference_extractor.py --all-versions
```

### 6. `graph_analysis.py` — Hálózatelemzés
A hivatkozásokból irányított gráfot épít, és a metrikákat a `graph_metrics` táblába írja.

```bash
docker compose run --rm scraper python graph_analysis.py
```

> **Az 5. lépés nem hagyható ki:** a `kg/build.py` a `section_references`-ből építi a `CITES` éleket. Ha a tábla üres, a KG hibaüzenet nélkül 0 `CITES` éllel épül.

### 7. `chunker.py` — Darabolás és vektorizálás előkészítése
**Hierarchikus chunkolási stratégia** — a szöveg logikai struktúráját követi a jogi szövegek sajátosságaihoz igazodva:
1. Bekezdés szinten vág (`(1)`, `(2)` számozás alapján)
2. Bekezdésen belül alpont szinten vág (`a)`, `b)` jelölések alapján), a szülő bekezdés kontextusát minden alponthoz örökítve
3. Ha egy egység még így is meghaladja az 1600 karaktert, mondathatáron vágja tovább átfedéssel; az ennél hosszabb mondatot pontosvesszőnél, vesszőnél, végső esetben szóközön darabolja. Így egy chunk sem lépi át az e5 512 tokenes bemenetét (a leghosszabb 439 token)

Alapmódban csak a jelenleg hatályos szakaszokat (`valid_from <= ma` és `valid_to >= ma`) tölti be; a meglévő chunkot felülírja, az embeddingjét törli. Az `--all-versions` mód minden feldolgozott verzió szakaszait chunkolja (historikus keresés); a már chunkolt szakasz-verzióhoz nem nyúl (`ON CONFLICT DO NOTHING`), így a meglévő embeddingek megmaradnak. Hogy egy chunk melyik dátumon kereshető, azt a `rag.py` a verzió hatályából (`valid_from`, `valid_to`) dönti el. Az eredmény a `document_chunks` táblába kerül metaadatokkal együtt; a `--dry-run` csak kiírja.

**Hierarchia-előtag a chunk szövegében (contextual retrieval).** Minden chunk szövege egy kontextus-sorral kezdődik, pl. `ÁFA törvény | ADÓ MÉRTÉKE | 82. § | Adó mértéke`. Ez **szándékosan a `chunk_text`-be** kerül, nem csak a `metadata_text`-be: az `embedder.py` kizárólag a `chunk_text`-et vektorizálja (`passage: {chunk_text}`), tehát a `metadata_text` nem jutna be az embeddingbe. A hierarchia viszont pont azokat a kulcsszavakat hordozza, amiket a felhasználó kérdez („mennyi az áfakulcs" → `ADÓ MÉRTÉKE`), miközben a `law_sections.content` tiszta normatív szöveg marad — így a `content_hash`, a `gap_analysis.py` változáskövetése és a gráf-kinyerés érintetlen.

```bash
docker compose run --rm scraper python chunker.py
docker compose run --rm scraper python chunker.py --all-versions
```

### 8. `embedder.py` — Vektorizálás
A `document_chunks` táblában lévő szövegdarabokat az `intfloat/multilingual-e5-large` embedding modellel vektorizálja, és az eredményt visszamenti a táblába (`embedding` oszlop). Csak az `embedding IS NULL` státuszú chunkokat dolgozza fel, így újrafuttatás esetén csak az új chunkokat vektorizálja újra. Előbb átveszi a vektort, ha egy már vektorizált chunknak szó szerint ugyanaz a `chunk_text`-je (változatlan szakasz egy másik verzióban), a maradékot pedig szövegenként egyszer kódolja. GPU-n fut, batch mérete 64.

```bash
docker compose run --rm embedder python embedder.py
```

Az IVFFlat index az üres táblán jön létre, ezért az első vektorizálás után újra kell építeni. A `rag.IVFFLAT_PROBES = 100` megegyezik a `lists = 100` értékkel, így a keresés minden listát bejár, azaz pontos; a historikus chunkok hozzáadása után ezért nem kell REINDEX. Ha a `lists` nő, a keresés közelítővé válik, és a mai találatok is változhatnak.

```bash
docker exec szakdoga_db psql -U onlab_user -d jogszabaly_db -c "REINDEX INDEX idx_document_chunks_embedding;"
```

**Gyorsabb út:** egy korábbi `pg_dump` mentésből a teljes adatbázis, a KG-futásokkal együtt, néhány perc alatt visszaállítható (lásd [Mentés és export](#mentés-és-export)).

### Mentés és export

Az adatbázis a `data/afa` és `data/szja` PDF-jeiből a fenti sorral bármikor újraépíthető. A mentés ezért két célt szolgál: gyors visszaállítást, és egy mérésekhez tartozó állapot rögzítését (a `kg_run_id`-k újraépítéskor újraszámozódnak).

**Mentés és visszaállítás: `pg_dump`.** Mindent pontosan megőriz (séma, kényszerek, azonosítók, vektorok, KG). A fájl a gitignore-olt `data/snapshots/` mappába kerül.

```bash
docker exec szakdoga_db sh -c 'pg_dump -U "$POSTGRES_USER" -d "$POSTGRES_DB" -Fc -f /tmp/db.dump'
docker cp szakdoga_db:/tmp/db.dump data/snapshots/db_full_<dátum>.dump

# visszaállítás (a meglévő táblákat felülírja)
docker cp data/snapshots/db_full_<dátum>.dump szakdoga_db:/tmp/db.dump
docker exec szakdoga_db sh -c 'pg_restore -U "$POSTGRES_USER" -d "$POSTGRES_DB" --clean --if-exists /tmp/db.dump'
```

**Elemzés és archiválás: Parquet.** A `database/parquet_manager.py` minden táblát minden oszloppal külön Parquet-fájlba ment (`data/snapshots/parquet_<időbélyeg>/`), pandasból, DuckDB-ből közvetlenül olvasható. A vektor helyén `embedding_id` áll, maga a vektor értékenként egyszer, `float32[1024]`-ként a `<tábla>_embeddings.parquet` fájlban; a `jsonb` oszlopok JSON-szövegként. A `manifest.json` rögzíti a sorszámokat, az sha256-ot és a git commitot. Visszatölteni nem tud, arra a `pg_dump` való. Lokálisan fut, a `.env`-ből olvassa az elérést.

```bash
python database/parquet_manager.py export
python database/parquet_manager.py info --db    # sha256- és sorszám-ellenőrzés az élő adatbázissal
```

---

## Tudásgráf (KG)

A hivatkozási gráf mellé épülő hibrid jogi tudásgráf a projekt jelenlegi prioritása. A fogalmakat determinisztikus kinyerés adja (értelmező rendelkezések, „a továbbiakban” rövidítések, alcímek, összegek). A fogalom–fogalom élek két rétegből jönnek: együttes előfordulás (`RELATED`, PMI-súllyal) és mintaalapú típusos élek, amelyekből csak a vak mintán egyenként ellenőrzöttek kerülnek a gráfba. Él csak szó szerint igazolt szövegrészlettel kerülhet be; az LLM-es kapcsolattipizálás lezárt negatív eredmény. Az ontológia, a döntések és a mérési terv: [`KG_TERV.md`](KG_TERV.md).

| Fájl | Szerep | DB-be ír? |
| :--- | :--- | :--- |
| `database/kg_schema.sql` | A KG táblái | igen |
| `embedder/kg/lexicon.py` | Determinisztikus kinyerés, tő-alapú fogalom-felismerés | nem |
| `embedder/kg/patterns.py` | Mintaalapú típusos fogalom–fogalom élek | nem |
| `embedder/kg/cooccur.py` | Együttes előfordulási `RELATED` élek | nem |
| `embedder/kg/patterns_verified.tsv` | A vak mintákon ellenőrzött típusos élek, a build bemenete | nem |
| `embedder/kg/build.py` | KG-építés, fogalom-embedding | igen, kivéve `--dry-run` |
| `embedder/kg/analysis.py` | Hálózati metrikák, összevetés a hivatkozási gráffal | igen, kivéve `--dry-run` |
| `embedder/kg/search.py` | A `kg` keresési mód | nem |

```bash
# séma: mindig fájlból, a § és az ékezetek miatt
docker cp database/kg_schema.sql szakdoga_db:/tmp/kg_schema.sql
docker exec szakdoga_db psql -U onlab_user -d jogszabaly_db -f /tmp/kg_schema.sql

# próba írás nélkül
docker compose run --rm embedder python /app/kg/build.py --dry-run

# építés (minden futás új kg_runs sor)
docker compose run --rm embedder python /app/kg/build.py
docker compose run --rm embedder python /app/kg/analysis.py

# historikus hatályállapot: a --date napján hatályos szövegből
docker compose run --rm embedder python /app/kg/build.py --date 2018-01-01
docker compose run --rm embedder python /app/kg/analysis.py --run-id <id>
```

A `kg` mód a kérdés dátumáig kész legutóbbi `ready` futást használja (`snapshot_date <= dátum`); ha nincs ilyen, rerankra vált vissza. Historikus kereséshez ezért minden verzióváltás dátumára kell egy futás (lásd [Historikus keresés](#historikus-keresés)).

---

## RAG rendszer

### `rag.py`
A teljes RAG pipeline egy fájlban. Természetes nyelvű kérdést kap, visszakeresi a releváns törvényszakaszokat, majd a `gemma3:4b` modellel magyar nyelvű választ generál kizárólag a forrásszövegek alapján.

**Automatikus törvény-felismerés:** ha a kérdésben szerepel az "áfa" vagy "szja" szó, automatikusan az adott törvényre szűr. Egyéb esetben mindkét törvényben keres.

**Hallucináció ellen:** `temperature=0.1` és determinisztikus küszöb-gárda: ha a legjobb koszinusz-hasonlóság `MIN_SIMILARITY = 0,78` alatt van, a rendszer nem generál, hanem elutasít. A korpuszon kívüli, de adó-témájú kérdéseket (0,80–0,84) ez nem szűri ki megbízhatóan.

**Keresési módok** (`SEARCH_MODE` a fájl tetején, a felületen választóval):

| Mód | Működés |
| :--- | :--- |
| `dense` | tisztán vektoros koszinusz-hasonlóság |
| `hybrid` | vektoros + kulcsszavas |
| `rerank` | vektoros jelöltek + cross-encoder újrarangsorolás |
| `mmr` | diverzitás-alapú válogatás |
| `graphrag` | rerank seedek + a hivatkozási gráf szomszédai (`graph_rag.py`) |
| `kg` | rerank seedek + a tudásgráf fogalmai, szakaszonként a kérdéshez legközelebbi chunk, 8 000 karakteres kerettel (`kg/search.py`) |

Teszt kérdéssel:
```bash
docker compose run --rm embedder python rag.py "Hogyan kell meghatározni az adó alapját termékértékesítésnél?"
```

Vagy begépelt kérdéshez:
```bash
docker compose run --rm embedder python rag.py
```

### `validator.py` — RAG Triad validáció
Minden kérdés-válasz párt három metrika szerint értékel, hibrid architektúrával: 
| Metrika | Módszer | Mit mér |
| :--- | :--- | :--- |
| **Context Relevance** | `qwen2.5:7b` + Chain-of-Thought | Mennyire releváns a visszakeresett szöveg a kérdéshez? |
| **Groundedness** | `mDeBERTa-v3-base-mnli-xnli` NLI modell | A generált válasz kizárólag a forrásból következik-e? |
| **Answer Relevance** | `qwen2.5:7b` + Chain-of-Thought | A válasz megválaszolja-e a feltett kérdést? |

A Groundedness mérése lokális NLI modellel történik (`nli-window-v1`): a válasz minden mondata hipotézis, a premissza a kontextus átfedő, 381 tokenes ablaka (így a hosszú gráfos kontextus vége is számít, nem csak az első 512 token); mondatonként a legjobb ablak pontja (`entailment − 0,8·contradiction − 0,3·neutral`), a végső pont a mondatok átlaga. Az NLI a GPU-n fut, de csak a betöltött Ollama-modell kiürítése után, utána a VRAM felszabadul. A 2026-11-03 előtti groundedness-számok (zero-shot pipeline, amely a gráfos kontextusnál a választ le is vágta) érvénytelenek, lásd `munkanaplo.md`. A Context Relevance és Answer Relevance méréséhez Chain-of-Thought promptokat használ, amelyek először indoklást generálnak, majd abból adnak pontszámot.

A validáció automatikusan fut minden kérdésnél (`SHOW_VALIDATION = True`), de kikapcsolható.

### Felület

```bash
docker compose up -d frontend
```

A Streamlit-felület a http://localhost:8501 címen érhető el. A `rag.py` vagy a `kg_*.py` módosítása, illetve új KG-futás után: `docker compose restart frontend`.

### Historikus keresés

A felület „Historikus keresés” kapcsolójával választott dátum `target_date`-ként megy a keresésbe; minden mód az azon a napon hatályos szövegből válaszol.

- **Adat:** a `document_chunks` minden verzió szakaszait tartalmazza (`chunker.py --all-versions`, `embedder.py`), a `section_references` minden verzió hivatkozásait (`reference_extractor.py --all-versions`), és minden verzióváltás dátumára van `kg_runs` futás (`kg/build.py --date`).
- **Szűrés:** a vektoros keresés (`search_dense`, `search_hybrid`, és az erre épülő `rerank`, `mmr`, `rerank_budget`) csak a dátumon hatályos verzió chunkjait adja: `valid_from <= dátum` és (`valid_to IS NULL` vagy `valid_to >= dátum`). A `graphrag` a dátumon hatályos hivatkozási éleket és szomszéd-szövegeket, a `kg` a dátumig kész legutóbbi futást használja.
- **Rangsor a `graphrag`-ban:** a PageRank csak akkor számít, ha van `graph_metrics` pillanatkép pontosan a dátumra; különben a futásidőben számolt be-fok dönt.
- **Ellenőrzés:** a mai dátumra a visszakeresés a historikus adatok mellett bitre azonos a korábbival (a dátumfüggő `stats.graph.snapshot_matches` kivételével).

---

## Kiértékelés

Az `evaluate_batch.py` a `rerank`, `graphrag` és `kg` módokat méri az `embedder/tesztkerdesek.json` 36 kérdésén (gold szakaszokkal, egy- és többszakaszos típus szerint bontva). A mérés kétkörös, mert a 6 GB VRAM-on a generátor és a bíró egymást kiléptetné:

```bash
docker compose run --rm embedder python /app/evaluate_batch.py --phase generate
docker compose run --rm embedder python /app/evaluate_batch.py --phase score
docker compose run --rm embedder python /app/evaluate_batch.py --phase report
```

A kimenet az `embedder/eval_out` mappába kerül, a meglévő rekordok megmaradnak. Füstteszthez külön mappa adható: `--phase generate --modes kg --repeats 1 --out-dir /app/eval_out_kg_smoke`.

---

## Használati Útmutató

### Rendszer indítása és leállítása
| Feladat | Parancs |
| :--- | :--- |
| Konténerek indítása (háttérben) | `docker compose up -d` |
| Konténerek leállítása | `docker compose down` |
| Új függőség után | `docker compose up --build -d` |

### Hasznos lekérdezések (adatbázis ellenőrzés)
| Mit ellenőrzünk | Lekérdezés |
| :--- | :--- |
| Törvények listája | `SELECT * FROM laws;` |
| Verziók és státuszok | `SELECT valid_from, processing_status FROM law_versions ORDER BY valid_from;` |
| Feldolgozott szakaszok száma | `SELECT count(*) FROM law_sections;` |
| Hierarchia kitöltöttsége | `SELECT count(*) AS szakasz, count(part) AS van_resz, count(chapter) AS van_fejezet, count(section_title) AS van_cim FROM law_sections;` |
| Változáskövetés eredménye | `SELECT change_status, count(*) FROM section_changes GROUP BY change_status;` |
| Generált chunkok száma | `SELECT count(*) FROM document_chunks;` |
| Vektorizált chunkok száma | `SELECT count(*) FROM document_chunks WHERE embedding IS NOT NULL;` |

```bash
docker compose exec db psql -U onlab_user -d jogszabaly_db -c "<lekérdezés>"
```

A `§`-t vagy ékezetet tartalmazó lekérdezést PowerShellből fájlból futtasd (`docker cp`, majd `psql -f`), mert a pipe elnyeli ezeket a karaktereket, és a szűrő hamisan 0 sort ad.

### Ellenőrző számok

A 2026 novemberi állapot (a 2026-11-01-i hatályállapotra):

| Mit | Érték |
| :--- | :---: |
| `law_versions` | 48 |
| `law_sections` | 12 164 |
| `section_changes` | 11 823 |
| `section_references` | 1 108 (ma hatályos); `--all-versions` után 20 572 (48 verzió) |
| `graph_metrics` | 622 |
| `document_chunks` (mind vektorizálva) | 6 075 (ma hatályos); `--all-versions` után 122 119, 10 150 különböző szöveg |
| `kg/build.py --dry-run`: csomópontok | 622 szakasz, 433 fogalom, 75 összeg, 41 fejezet, 38 külső jogszabály, 7 rész, 2 törvény |
| `kg/build.py --dry-run`: főbb élek | 3 202 `MENTIONS`, 992 `CITES`, 693 `ABOUT`, 301 `DEFINES` |

Ha a ma hatályos `document_chunks` 2 313, a `graph_metrics` 164, az azt jelenti, hogy kiesett az ÁFA. Tipikus ok egy `pending` vagy 0 szakaszos verzió a `data/afa` mappában: ezt választja a hatályossági szűrő, ha ez a legfrissebb a mai napra. A `parser.py` a szöveg nélküli (például nyomtatott vagy szkennelt) PDF-et kihagyja, és az ilyen fájl `pending` marad.

---

## Elkészült mérföldkövek

### Alapozás
* **Docker környezet:** Multi-container architektúra kialakítása kód-szinkronizációval (volumes).
* **Adatgyűjtés:** Törvényverziók automatizált adatbázisba vétele (jelenleg 48 verzió: 22 ÁFA + 26 SZJA).
* **Alapszintű szegmentálás:** Sikeres bontás paragrafus (`§`) szinten.

### Tipográfia-alapú kinyerés és jogszabály-hierarchia
* **Formátumváltás kezelése:** az njt.hu új exportformátumára átállás — a `parser.py` teljes újraírása span-szintű, tipográfia-alapú kinyerésre a nyers szöveg + regex helyett.
* **Determinisztikus apparátus-szűrés:** az oldalankénti lábjegyzetek, az ismétlődő oldal-fejléc és a felső indexű jegyzetszámok betűméret, illetve `flags` alapján maradnak ki — empirikus küszöb és LLM nélkül.
* **Jogszabály-hierarchia kinyerése:** `part` / `chapter` / `chapter_title` / `section_title` oszlopok a `law_sections`-ben, a fontnévből levezetve (3 RÉSZ, 27 Fejezet az ÁFA-ban).
* **Contextual retrieval:** a hierarchia a chunk szövegének előtagjaként kerül az embeddingbe, miközben a forrásszöveg tiszta marad.
* **Idempotens pipeline:** a `parser.py` `ON CONFLICT DO UPDATE`-tel ír és `--all` kapcsolóval újrafuttatható, tehát egy javított parser nem igényel teljes adatbázis-törlést.
* **Inventárium-ellenőrzés:** a `main.py` összeveti a lemezt és az adatbázist, így a hiányosan letöltött állomány nem okoz csendben hiányos korpuszt.
* **Eredmény:** 12 164 szakasz, hierarchia mindenhol kitöltve, 0 szakasz nélküli verzió.

### Adatminőség és redundancia-analízis
* **Szemantikai hash-generáló:** MD5 alapú hashing bevezetése az átfedések azonosítására.
* **Szövegtisztítás:** Algoritmus a szekciók végén ragadt fejezetcímek automatikus eltávolítására.
* **Teljesítmény-optimalizálás:** A regex darabolás fájlszintűre gyorsítva.
* **Adatbázis séma:** `content_hash`, `created_at` mezők implementálása és indexelése.

### Gap analysis és vektorizálás-előkészítés
* **Gap analysis** (`gap_analysis.py`): verzióközi változáskövetés hash alapján, `section_changes` tábla feltöltése.
* **Hierarchikus chunking** (`chunker.py`): bekezdés → alpont → mondat szintű darabolás, hatályossági szűréssel — csak a jelenleg érvényes szakaszok kerülnek az indexbe.
* **pgvector integráció:** PostgreSQL vektoros keresési bővítmény, IVFFlat index cosine similarity alapú kereséshez.
* **Embedding modell:** `intfloat/multilingual-e5-large` — 1024 dimenziós vektorok, GPU-n futtatva.
* **Inkrementális vektorizálás** (`embedder.py`): csak az `embedding IS NULL` státuszú chunkokat dolgozza fel újra.

### RAG prototípus
* **Szemantikus keresés:** négy keresési mód — dense, hybrid, rerank, MMR.
* **RAG rendszer** (`rag.py`): automatikus törvény-felismerés, hallucinációvédelem, lokális LLM Ollama-val.
* **RAG Triad validáció** (`validator.py`): hibrid architektúra - Groundedness mérése lokális NLI modellel (mDeBERTa), Context Relevance és Answer Relevance Chain-of-Thought promptokkal LLM-mel.

### GraphRAG és tudásgráf
* **Hivatkozási gráf** (`reference_extractor.py`, `graph_analysis.py`): szakasz-szakasz élek és hálózati metrikák.
* **`graphrag` mód** (`graph_rag.py`): rerank seedek + dátumra szűrt gráf-szomszédok, karakter-kerettel.
* **Kiértékelés** (`evaluate_batch.py`, `retrieval_metrics.py`): 36 gold kérdés, Recall@k, MRR, nDCG, Graph Utilization, kétkörös RAG-triád.
* **Hibrid tudásgráf** (`kg_*.py`): determinisztikus fogalmak, LLM-es kapcsolattipizálás zárt szókinccsel, `kg` keresési mód. A szakaszhalmaz a hivatkozási gráfban 97, a KG-ben 29 komponensre esik, és a legnagyobb komponens mindkét törvényt átfogja. Az LLM-réteg és a `kg` mód éles mérése még hátravan.


---

## Redundancia vizsgálat eredménye (adattisztítás előtt)

> **Megjegyzés:** az alábbi számok a **korábbi, régi formátumú** PDF-állományon (120 verzió) készültek, és történeti referenciaként maradtak itt. Az állomány cseréje és a tipográfia-alapú kinyerés után az aktuális korpusz 48 verzió / 12 164 szakasz.

```sql
SELECT 
    count(*) as osszes_sor, 
    count(DISTINCT content_hash) as egyedi_paragrafusok,
    count(*) - count(DISTINCT content_hash) as megsporolt_vektorizalas
FROM law_sections;
```

| Összes sor | Egyedi paragrafusok | Megspórolt vektorizálás |
| :---: | :---: | :---: |
| 19870 | 6883 | 12987 |

A 10 legtöbbet módosított paragrafus:

| Törvény | Paragrafus | Változások száma |
| :---: | :---: | :---: |
| ÁFA törvény | 15. § | 48 |
| SZJA törvény | 208. § | 44 |
| ÁFA törvény | 220. § | 43 |
| SZJA törvény | 105. § | 41 |
| ÁFA törvény | 200. § | 41 |
| ÁFA törvény | 210. § | 41 |
| ÁFA törvény | 212. § | 41 |
| ÁFA törvény | 217. § | 41 |
| ÁFA törvény | 218. § | 41 |
| SZJA törvény | 26. § | 40 |

---
### Jövőbeli tervek:
A következő lépések részletesen: [`KG_TERV.md`](KG_TERV.md), [`FOLYTATASI_TERV.md`](FOLYTATASI_TERV.md).

- Keresési rangsorolás finomhangolása dátum alapján
- **Mellékletek feldolgozása** — jelenleg a parser az első melléklet-fejlécnél megáll, a mellékletek nem kerülnek az adatbázisba. Nyitott kérdés, hogy milyen egységként kerüljenek be (a 82. § az 5%-os kulcshoz a 3. számú mellékletre hivatkozik, tehát a gráf-élek egy része emiatt nem teljes).
- **Historikus visszakeresés** — a levágott lábjegyzet-apparátus módosítás-történeti metaadatot hordoz („a 6. § (4) bek. b) pontja a 2022: XLV. törvény 35. §-ával megállapított szöveg"); ez a forrás-PDF-ekből bármikor újra kinyerhető egy `law_versions.footnote_apparatus` oszlopba, majd egy `law_change_notes` táblába strukturálható.
- **Hatályon kívül helyezett szakaszok nyilvántartása** — a parser jelenleg kihagyja az üres törzsű szakaszokat (ÁFA 26, SZJA 32 darab). A historikus funkcióhoz érdemes lenne egy `status` oszloppal megőrizni őket, mert a rájuk mutató hivatkozások valódiak.
- Ellentmondások automatikus detektálása