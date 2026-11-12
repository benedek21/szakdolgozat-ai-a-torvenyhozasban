# Magyar adójogszabályok hivatkozási hálózatának elemzése GraphRAG architektúrával

A hatályos jogszabályi környezet – különös tekintettel a dinamikusan fejlődő hazai adójogi normákra – kiterjedt hierarchiával és sűrű belső hivatkozáshálózattal rendelkező szövegkorpuszt alkot. A jogszabályi szakaszok közötti keresztbeutalások és a módosításokból adódó historikus hatályossági állapotok felderítése komoly kihívást jelent a jogalkalmazók és a hagyományos informatikai visszakereső rendszerek számára. A tisztán szemantikus hasonlóságon alapuló vektoros visszakeresési eljárások korlátozottan képesek a jogi normák relációs struktúrájának és időbeli dimenziójának leképezésére. A tudásgráfok integrálásával működő GraphRAG architektúra hatékony keretet nyújthat a jogszabályi hivatkozáshálózatok modellezésére és a keresési kontextus strukturált bővítésére. 

A hallgató feladatának a következőkre kell kiterjednie: 

Szakirodalmi áttekintés keretében tanulmányozza a jogi informatikai szövegfeldolgozás korszerű módszereit, a GraphRAG- és tudásgráf-alapú információ-visszakeresést. 

Dolgozza fel a kijelölt magyar adójogszabályi korpuszt (elsődlegesen a személyi jövedelemadóról és az általános forgalmi adóról szóló törvényt): nyerje ki a jogszabályi egységek (szakaszok, bekezdések) közötti hivatkozásokat, és építsen historikus állapotokat is kezelni képes gráfadatmodellt. 

Elemezze a hivatkozási hálózat szerkezetét (pl. központi jogszabályhelyek, hivatkozási láncok és csoportok). 

Tervezzen meg és implementáljon egy GraphRAG-alapú információ-visszakereső architektúrát. 

Valósítson meg egy konténerizált, interaktív demonstrációs felületet, amely biztosítja a lekérdezések vizuális megjelenítését. 

Dolgozzon ki kvantitatív kiértékelési és visszamérési metodikát a rendszer hatékonyságának igazolására, és mutassa be a megoldás működését. 

Munkáját részletesen dokumentálja, és tegye közzé az implementációt reprodukálható formában (pl. GitHubon).  

## Telepítés

**Előfeltételek**
- Docker, Compose v2-vel
- NVIDIA GPU | NVIDIA Container Toolkit
- Git LFS: a `data/` mappa PDF-jei LFS-ben vannak
- Legalább 50 GB szabad hely (image-ek, modellek, adatbázis)

**1. Klónozás**

```bash
git clone https://github.com/benedek21/szakdoga-ai-a-torvenyhozasban.git
cd szakdoga-ai-a-torvenyhozasban
git lfs pull
```

**2. `.env`.** A repó gyökerében lévő `.env` adja az adatbázis belépési adatait (`POSTGRES_USER`, `POSTGRES_PASSWORD`,
`POSTGRES_DB`), változtatás nélkül működik; az adatbázis csak a helyi gépről érhető el. Más jelszóhoz az építés előtt írd át.
A Hugging Face-modellek nyilvánosak, token nem kell hozzájuk.

**3. Építés Windowson: `build_all.bat`**

Indítsd el a Docker Desktopot (WSL 2 háttérrel, GPU-támogatással), majd a repó gyökeréből:

```bat
build_all.bat
```

PowerShellből `.\build_all.bat`. A szkript megkérdezi, hogy törölheti-e az adatbázist; az `igen` válasszal indul. Kérdés
nélkül: `build_all.bat /y`.

A szkript sorban:
1. ellenőrzi, hogy van-e `.env`, és hogy a PDF-ek valódi fájlok-e, nem LFS-mutatók (ha azok, `git lfs pull` kell);
2. megépíti az image-eket, elindítja a `db` és az `ollama` szolgáltatást, és megvárja az adatbázist;
3. letölti az Ollama-modelleket (`gemma3:4b`, `qwen2.5:7b`);
4. mentést készít a meglévő adatbázisról: `data\snapshots\db_full_<időbélyeg>_build_all_elott.dump`;
5. törli az adatbázist, és fájlból újra létrehozza a sémát (`schema.sql`, `kg_schema.sql`);
6. lefuttatja a scraper-láncot (PDF-feldolgozás, verzióváltozások, hivatkozások, hivatkozási metrikák, chunkolás) és az
   embeddinget;
7. felépíti a tudásgráfot minden verziódátumra és a mai napra, és kiszámolja a gráfmetrikákat;
8. elindítja a felületet.

A lépések teljes kimenete a `data\snapshots\build_all.log` fájlba kerül. Ha egy lépés hibával áll le, a szkript megáll, és
kiírja a hibás lépés kimenetének utolsó 30 sorát. A mérést nem futtatja újra: az Eredmények oldal a repóban lévő
`embedder/eval_out` és `embedder/eval_out_ablacio` mappából tölt.

**Más rendszeren** ugyanezek a lépések, a repó gyökeréből:

```bash
docker compose build
docker compose up -d db ollama          # üres adatbázisra a schema.sql magától lefut
until docker exec szakdoga_db pg_isready -q; do sleep 2; done
docker exec szakdoga_ollama ollama pull gemma3:4b
docker exec szakdoga_ollama ollama pull qwen2.5:7b
docker cp database/kg_schema.sql szakdoga_db:/tmp/kg_schema.sql
docker exec szakdoga_db sh -c 'psql -U "$POSTGRES_USER" -d "$POSTGRES_DB" -f /tmp/kg_schema.sql'
for s in main.py parser.py gap_analysis.py reference_extractor.py "reference_extractor.py --all-versions" graph_analysis.py "graph_analysis.py --all-versions" chunker.py "chunker.py --all-versions"; do docker compose run --rm -T scraper python $s; done
docker compose run --rm -T embedder python embedder.py
docker exec szakdoga_db sh -c 'psql -U "$POSTGRES_USER" -d "$POSTGRES_DB" -c "REINDEX INDEX idx_document_chunks_embedding;"'
for d in $(docker exec szakdoga_db sh -c 'psql -At -U "$POSTGRES_USER" -d "$POSTGRES_DB" -c "SELECT DISTINCT valid_from FROM law_versions ORDER BY 1"'); do docker compose run --rm -T embedder python /app/kg/build.py --date $d; done
docker compose run --rm -T embedder python /app/kg/build.py
for i in $(docker exec szakdoga_db sh -c 'psql -At -U "$POSTGRES_USER" -d "$POSTGRES_DB" -c "SELECT id FROM kg_runs WHERE status = '\''ready'\'' ORDER BY id"'); do docker compose run --rm -T embedder python /app/kg/analysis.py --run-id $i; done
docker compose up -d frontend
```

**4. Felület:** http://localhost:8501, pgAdmin: http://localhost:5050 (mindkettő csak a helyi gépről érhető el).

**Rögzített verziók.** A Python-csomagok a `requirements.txt` fájlokban, a Python-alapimage és a compose image-ei digesttel, a
Hugging Face-modellek commit-revízióval (`embedder/rag.py`, `MODEL_REVISIONS`). Az Ollama-modellek csak címkével tölthetők le;
a `docker exec szakdoga_ollama ollama list` kimenetén az azonosító a mérésekkor: `gemma3:4b` = `68ceab7e468a`,
`qwen2.5:7b` = `845dbda0ea48`.

**BME VIK - Szakdolgozat (vitmal01)**

**Készítette:** Horváth Benedek Ferenc ( NHIFES )
Konzulens: dr. Gyires-Tóth Bálint

---
