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
* **LLM:** `qwen2.5:7b` & `llama3.2:3b` lokálisan futtatva Ollama-val
* **NLI modell:** `mDeBERTa-v3-base-mli-xnli` - Groundedness méréséhez, lokálisan futtatva
* **Adatforrás:** Nemzeti Jogszabálytár (njt.hu) — ÁFA és SZJA törvények 2010–2027 közötti PDF verziói (48 verzió: 22 ÁFA + 26 SZJA), az njt.hu **új exportformátumában** (oldalankénti lábjegyzet-apparátus, tipográfiailag kódolt jogszabály-hierarchia)

---

## Előfeltételek
 
A rendszer futtatásához az alábbiak szükségesek:
 
| Szoftver | Verzió | Leírás |
| :--- | :--- | :--- |
| Docker Desktop | legújabb | Konténerek futtatásához |
| NVIDIA Container Toolkit | legújabb | GPU hozzáférés Dockerből |
 
### Ollama (Docker-konténerként fut, külön telepítés nem kell)
 
Az Ollama a `docker-compose.yml`-ben önálló szolgáltatásként (`ollama`) fut, GPU-val,
a modelleket egy perzisztens Docker volume (`ollama_models`) tárolja. A többi konténer
a Docker belső hálóján, az `ollama:11434` címen éri el — **nincs Dockeren kívüli
(host) hálózati kommunikáció**.
 
1. Indítsd el a stacket (ez elindítja az `ollama` konténert is):
```bash
docker-compose up -d
```
2. Húzd be a szükséges modelleket **a konténerbe** (egyszeri lépés, a volume megőrzi):
```bash
docker exec szakdoga_ollama ollama pull qwen2.5:7b    # RAG generáláshoz
docker exec szakdoga_ollama ollama pull llama3.2:3b   # RAG Triad validációhoz
```
3. Ellenőrizd, hogy megvannak-e:
```bash
docker exec szakdoga_ollama ollama list
```
 
A szolgáltatások az `OLLAMA_HOST=http://ollama:11434` környezeti változón keresztül
érik el az Ollamát (a compose állítja be). A `11434`-es port a hostra is ki van
téve, de ez csak kényelmi/diagnosztikai célt szolgál — a konténerek egymással a
Docker belső hálóján kommunikálnak.
 
---

## Adatbázis séma

Az adatbázis 7 táblából áll, amelyek a feldolgozási pipeline egyes lépéseit fedik le:

| Tábla | Szerepe |
| :--- | :--- |
| `laws` | A törvények statikus metaadatai (név, azonosító, témakör) |
| `law_versions` | Egy törvény időbeli verziói — melyik PDF mettől meddig volt hatályos |
| `law_sections` | Paragrafus szintű bontás, tisztított szöveg, MD5 hash és a **jogszabályi hierarchia** (`part`, `chapter`, `chapter_title`, `section_title`) |
| `section_changes` | Verzióközi változáskövetés — mi változott, mi maradt ugyanaz |
| `document_chunks` | Feldarabolt, vektorizált szövegegységek metaadatokkal és embedding vektorral |
| `section_references` | GraphRAG gráf-élek: „az X szakasz hivatkozik az Y szakaszra" |
| `graph_metrics` | Hálózatelemzési metrikák szakaszonként (fokszám, PageRank, betweenness, komponens) |

A részletes tábla- és mezőleírásokat a [`database_readme.md`](database_readme.md) tartalmazza.

Az adatbázis kiegészítve `pgadmin` bővítménnyel, az adatbázis egyszerűbb, webes kezelése érdekében.

## Adatfeldolgozási pipeline

A szkripteket az alábbi sorrendben kell futtatni. Minden lépés a megelőző lépés eredményére épül.

### 1. `main.py` — PDF-ek regisztrálása
Beolvassa a `/app/data/afa` és `/app/data/szja` mappákban található PDF fájlokat, és felveszi őket az adatbázisba (`laws` és `law_versions` táblák). A fájlnévből kinyeri a hatálybalépés dátumát (pl. `2024-01-01_afa.pdf`). Minden újonnan felvett verzió `pending` státusszal kerül be.

**Lemez ↔ adatbázis konzisztencia-ellenőrzés:** a futás végén összeveti a mappában lévő fájlokat a DB-ben regisztrált verziókkal, és nevesítve jelzi, ha egy fájl nem került be, vagy ha egy DB-rekord már nem létező fájlra mutat. A `cursor.rowcount` alapján a *tényleges* beszúrásokat számolja (a korábbi verzió az `ON CONFLICT DO NOTHING` esetén is „Hozzáadva"-t írt ki, így a kimenet nem a valóságot mutatta). Erre azért van szükség, mert ha a PDF-letöltés még folyamatban van — vagy a Docker Desktop bind-mountja még nem propagálta a friss fájlt a konténerbe —, csendben hiányos inventárium keletkezne.

```bash
docker-compose run --rm scraper python main.py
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
4. **Jogszabályi hierarchia:** ugyanabban a bejárásban kinyeri a `part` / `chapter` / `chapter_title` / `section_title` értékeket.

**Mellékletek:** az első `N. számú melléklet a(z) … törvényhez` fejlécnél a feldolgozás megáll — a mellékletek **szándékosan nem kerülnek az adatbázisba**. A `törvényhez` szó kötelező elem a mintában, különben a törzsszöveg hivatkozásai (`"az 1. számú mellékletben meghatározottak"`) is illeszkednének, és a feldolgozás már a 2. oldalon leállna.

**Formátum-védelem:** ha a PDF-ben nincs `Lekérdezés ideje:` marker (tehát nem az új export), a parser **hibát jelez és kihagyja a fájlt** — nem gyárt csendben rossz adatot a nem érvényes tipográfiai feltevésekkel.

**Idempotens mentés:** `ON CONFLICT (version_id, section_number) DO UPDATE`, tehát az újrafuttatás felülírja a korábbi betöltést. (A korábbi `DO NOTHING` miatt egy javított parser nem frissítette a már betöltött adatot, csak teljes `DELETE` után.) A `--all` kapcsoló minden verziót újrafeldolgoz, nem csak a `pending`-eket.

```bash
docker-compose run --rm scraper python parser.py
docker-compose run --rm scraper python parser.py --all   # minden verzió újra
```

### 3. `data_analyzer.py` — Szövegtisztítás
A már kinyert szövegeken futtatja a tisztítási pipeline-t:
- **Sorvégi elválasztások javítása:** pl. `"adó-\nalany"` → `"adóalany"`
- **Whitespace normalizálás:** dupla szóközök, sortörések egységesítése
- **§-jel formázás:** pl. `"1§"` → `"1. §"`
- **Bekezdésszámozás:** pl. `"(1)Az adóalany"` → `"(1) Az adóalany"`

A tipográfia-alapú parser már eleve tiszta szöveget ad, így ez a lépés ma inkább **védőháló**, mint érdemi tisztítás.

> **Kivett lépés — keresztbeutalások egységesítése.** A `normalize_cross_references` **ragokat vágott le**, és ezzel nyelvtanilag hibás szöveget hagyott a RAG-korpuszban: `"121. §-on alapul"` → `"121. § alapul"`, `"(4) bekezdésben meghatározott"` → `"(4) bek. meghatározott"`, `"161. §-ban nem szabályozott"` → `"161. § nem szabályozott"`. A hivatkozás-kinyerés **nem igényli**: a `reference_extractor.py` a `SECTION_REF_PATTERN` `num` csoportjából képzi a gráf-élt, ami a ragtól független — a normalizált `bek.` forma csak a `raw_match` diagnosztikai mezőt gazdagította. Az alkalmazott elv: a **tárolt szöveg legyen forráshű**, a normalizálást a fogyasztó végezze a saját olvasásán. A függvény a fájlban maradt, csak a pipeline-ból van kivéve.

Először mindig `dry_run=True` módban futtatandó, hogy ellenőrizhetők legyenek a változások mentés előtt.

```bash
docker-compose run --rm scraper python data_analyzer.py
```

### 4. `gap_analysis.py` — Verzióközi változáskövetés
Összehasonlítja az egymást követő törvényverziókat hash alapján, és feltölti a `section_changes` táblát. Minden szakaszt besorol:
- `unchanged` — a szöveg nem változott
- `modified` — a tartalom módosult
- `added` — az előző verzióban még nem szerepelt
- `removed` — az aktuális verzióból hiányzik



```bash
docker-compose run --rm scraper python gap_analysis.py
```

### 5. `chunker.py` — Darabolás és vektorizálás előkészítése
**Hierarchikus chunkolási stratégia** — a szöveg logikai struktúráját követi a jogi szövegek sajátosságaihoz igazodva:
1. Bekezdés szinten vág (`(1)`, `(2)` számozás alapján)
2. Bekezdésen belül alpont szinten vág (`a)`, `b)` jelölések alapján), a szülő bekezdés kontextusát minden alponthoz örökítve
3. Ha egy egység még így is meghaladja az 1600 karaktert, mondathatáron vágja tovább átfedéssel

Csak a jelenleg hatályos szakaszokat (`valid_from <= ma` és `valid_to >= ma`) tölti be, így a `rag.py` lekérdezésénél nem kerülnek be lejárt vagy jövőbeli verziók. Az eredmény a `document_chunks` táblába kerül metaadatokkal együtt.

**Hierarchia-előtag a chunk szövegében (contextual retrieval).** Minden chunk szövege egy kontextus-sorral kezdődik, pl. `ÁFA törvény | ADÓ MÉRTÉKE | 82. § | Adó mértéke`. Ez **szándékosan a `chunk_text`-be** kerül, nem csak a `metadata_text`-be: az `embedder.py` kizárólag a `chunk_text`-et vektorizálja (`passage: {chunk_text}`), tehát a `metadata_text` nem jutna be az embeddingbe. A hierarchia viszont pont azokat a kulcsszavakat hordozza, amiket a felhasználó kérdez („mennyi az áfakulcs" → `ADÓ MÉRTÉKE`), miközben a `law_sections.content` tiszta normatív szöveg marad — így a `content_hash`, a `gap_analysis.py` változáskövetése és a gráf-kinyerés érintetlen.

```bash
docker-compose run --rm scraper python chunker.py
```

### 6. `embedder.py` — Vektorizálás
A `document_chunks` táblában lévő szövegdarabokat az `intfloat/multilingual-e5-large` embedding modellel vektorizálja, és az eredményt visszamenti a táblába (`embedding` oszlop). Csak az `embedding IS NULL` státuszú chunkokat dolgozza fel, így újrafuttatás esetén csak az új chunkokat vektorizálja újra. GPU-n fut, batch mérete 64.

```bash
docker-compose run --rm embedder python embedder.py
```

---

## RAG rendszer

### `rag.py`
A teljes RAG pipeline egy fájlban. Természetes nyelvű kérdést kap, visszakeresi a releváns törvényszakaszokat, majd a `qwen2.5:7b` modellel magyar nyelvű választ generál kizárólag a forrásszövegek alapján.

**Automatikus törvény-felismerés:** ha a kérdésben szerepel az "áfa" vagy "szja" szó, automatikusan az adott törvényre szűr. Egyéb esetben mindkét törvényben keres.

**Hallucináció ellen:** `temperature=0.1` és explicit prompt utasítás — ha a válasz nem található a forrásban, a modell ezt jelzi ahelyett hogy kitalálná.

Teszt kérdéssel:
```bash
docker-compose run --rm embedder python rag.py "Hogyan kell meghatározni az adó alapját termékértékesítésnél?"
```

Vagy begépelt kérdéshez:
```bash
docker-compose run --rm embedder python rag.py
```

### `validator.py` — RAG Triad validáció
Minden kérdés-válasz párt három metrika szerint értékel, hibrid architektúrával: 
| Metrika | Módszer | Mit mér |
| :--- | :--- | :--- |
| **Context Relevance** | `llama3.2:3b` + Chain-of-Thought | Mennyire releváns a visszakeresett szöveg a kérdéshez? |
| **Groundedness** | `mDeBERTa-v3-base-mnli-xnli` NLI modell | A generált válasz kizárólag a forrásból következik-e? |
| **Answer Relevance** | `llama3.2:3b` + Chain-of-Thought | A válasz megválaszolja-e a feltett kérdést? |

A Groundedness mérése lokális NLI modellel történik, ez gyorsabb és megbízhatóbb mint az LLM-alapú megközelítés, mivel az entailment/neutral/contradiction osztályozás matematikailag jól definiált feladat. A Context Relevance és Answer Relevance méréséhez Chain-of-Thought promptokat használ, amelyek először indoklást generálnak, majd abból adnak pontszámot.

A validáció automatikusan fut minden kérdésnél (`SHOW_VALIDATION = True`), de kikapcsolható.

### `search_test.py` — Keresési módok tesztelése
Négy keresési stratégia közül választható a fájl tetején:

```python
SEARCH_MODE = "dense"    # tisztán vektoros cosine similarity
SEARCH_MODE = "hybrid"   # vektoros + kulcsszavas (70/30 arány)
SEARCH_MODE = "rerank"   # vektoros jelöltek + cross-encoder újrarangsorolás
SEARCH_MODE = "mmr"      # diverzitás-alapú, kiszűri a duplikált verziókat
```

```bash
docker-compose run --rm embedder python search_test.py
```
---

## Használati Útmutató

### Rendszer indítása és leállítása
| Feladat | Parancs |
| :--- | :--- |
| Konténerek indítása (háttérben) | `docker-compose up -d` |
| Konténerek leállítása | `docker-compose down` |
| Új függőség / Séma módosítás után | `docker-compose up --build -d` |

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
docker-compose exec db psql -U onlab_user -d jogszabaly_db -c "<lekérdezés>"
```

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
* **Eredmény:** 12 176 szakasz (ÁFA 8425 + SZJA 3751), hierarchia mindenhol kitöltve, 0 szakasz nélküli verzió.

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
* **Szemantikus keresés** (`search_test.py`): négy keresési mód — dense, hybrid, rerank, MMR.
* **RAG rendszer** (`rag.py`): automatikus törvény-felismerés, hallucinációvédelem, `qwen2.5:7b` lokális LLM Ollama-val.
* **RAG Triad validáció** (`validator.py`): hibrid architektúra - Groundedness mérése lokális NLI modellel (mDeBERTa), Context Relevance és Answer Relevance Chain-of-Thought promptokkal LLM-mel.


---

## Redundancia vizsgálat eredménye (adattisztítás előtt)

> **Megjegyzés:** az alábbi számok a **korábbi, régi formátumú** PDF-állományon (120 verzió) készültek, és történeti referenciaként maradtak itt. Az állomány cseréje és a tipográfia-alapú kinyerés után az aktuális korpusz 48 verzió / 12 176 szakasz.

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
- Keresési rangsorolás finomhangolása dátum alapján
- **Mellékletek feldolgozása** — jelenleg a parser az első melléklet-fejlécnél megáll, a mellékletek nem kerülnek az adatbázisba. Nyitott kérdés, hogy milyen egységként kerüljenek be (a 82. § az 5%-os kulcshoz a 3. számú mellékletre hivatkozik, tehát a gráf-élek egy része emiatt nem teljes).
- **Historikus visszakeresés** — a levágott lábjegyzet-apparátus módosítás-történeti metaadatot hordoz („a 6. § (4) bek. b) pontja a 2022: XLV. törvény 35. §-ával megállapított szöveg"); ez a forrás-PDF-ekből bármikor újra kinyerhető egy `law_versions.footnote_apparatus` oszlopba, majd egy `law_change_notes` táblába strukturálható.
- **Hatályon kívül helyezett szakaszok nyilvántartása** — a parser jelenleg kihagyja az üres törzsű szakaszokat (ÁFA 26, SZJA 32 darab). A historikus funkcióhoz érdemes lenne egy `status` oszloppal megőrizni őket, mert a rájuk mutató hivatkozások valódiak.
- Ellentmondások automatikus detektálása