# Adatbázis dokumentáció

## 1. `laws` tábla
Ez a tábla a dokumentumok statikus metaadatait tárolja, amelyek nem változnak a módosítások során.

**`law_identifier`**: Egyedi technikai azonosító (pl. `2007_CXXVII_tv`). Erre hivatkozik a kód a fájlok és mappák párosításakor.

**`short_name`**: Emberi fogyasztásra szánt név (pl. `ÁFA törvény`). A chatbot válaszaiban és a UI-on ezt jelenítjük meg.

**`full_title`**: A PDF-ből kinyert hivatalos jogi megnevezés. A kutatás tudományos precizitása és a pontos hivatkozhatóság miatt kötelező.

**`topic`**: Kategorizációs címke (`AFA` | `SZJA`). Lehetővé teszi, hogy a RAG rendszer csak egy adott témakör dokumentumai között keressen (szűrés).

---

## 2. `law_versions` tábla — időbeliség

**`law_id`**: Idegen kulcs, amely a verziót a megfelelő törvényhez köti. Biztosítja az adatintegritást (ha töröljük a törvényt, törlődnek a verziók is).

**`valid_from`**: A hatályosság kezdőnapja. A RAG lekérdezések alapja: megmondja, melyik szöveg volt érvényes egy adott dátumon.

**`source_pdf_path`**: A fájl relatív elérési útja (pl. `afa/2025-12-20_afa.pdf`). Nem magát a fájlt tároljuk az SQL-ben a sebesség és az adatbázis méretének optimalizálása miatt.

**`processing_status`**: Állapotjelző, amely nyomon követi a fájl feldolgozási folyamatát. Hiba esetén a rendszer onnan folytatja a munkát, ahol abbahagyta:
- `pending` — regisztrálva, feldolgozás még nem történt
- `extracted` — szöveg kinyerve, paragrafusokra bontva (`parser.py` lefutott)
- `processed` — chunkolva, vektorizálásra kész (`chunker.py` lefutott)

---

## 3. `law_sections` tábla — paragrafus szintű bontás

**`version_id`**: Idegen kulcs a `law_versions` táblára. Megmondja, melyik hatályossági időszakhoz tartozik az adott szöveg.

**`section_number`**: A paragrafus azonosítója (pl. `1. §`, `14. §`). Az egyedi kényszer (`UNIQUE(version_id, section_number)`) megakadályozza, hogy ugyanaz a paragrafus kétszer kerüljön be ugyanabba a verzióba.

**`content`**: A paragrafus tisztított szövege. A `data_analyzer.py` tisztítási pipeline-ja fut rajta (sorvégi elválasztások, whitespace, §-jelek, bekezdésszámozás és keresztbeutalások normalizálása) mielőtt ide kerül.

**`content_hash`**: MD5 hash a `law_id|section_number|content` hármasból (a `content` kisbetűsítve és trimmelve). Két célja van: duplikáció-szűrés beszúrásnál, illetve a verzióközi változáskövetés alapja (lásd `section_changes` tábla).

*Hogyan detektálja a változást:* a `gap_analysis.py` két egymást követő verzió **azonos `section_number`-ű** szakaszait párosítja, és a `content_hash`-eket veti össze. Ha a paragrafus szövege változik, más lesz a hash → `modified`; ha egyezik → `unchanged`. Mivel a hash a szövegből (is) képződik, minden érdemi tartalmi változás új hash-t eredményez.

*Séma-konzisztencia (fontos):* a hash-t két helyen számoljuk — a `parser.py` (`generate_hash`) az első kinyeréskor, a `data_analyzer.py` (`generate_section_hash`) a tisztítás után. A két függvénynek **azonos sémát kell használnia** (`law_id|section_number|text.lower().strip()`), különben a `gap_analysis` kétféle hash-t hasonlítana össze és a besorolás elromlana. A `data_analyzer` id alapján (`WHERE id = %s`), soronként frissít, így egy tisztítás nem érint véletlenül azonos szövegű más szakaszt.

*Ismert korlát:* mivel a `section_number` része a hash-nek, a paragrafusszám formázási eltérése (`"14. §"` vs `"14 .§"`) önmagában eltérő hash-t okozhat, és ilyenkor a `gap_analysis` egy valójában változatlan szakaszt tévesen `modified`-nak minősíthet. Ezért a `section_number` beszúrás előtti normalizálása javítja a változáskövetés pontosságát. Ebből következően a redundancia-statisztika (`count(DISTINCT content_hash)`) nem tiszta szöveg-duplikációt mér, hanem a `(law_id, section_number, content)` hármas egyediségét.

**`page_number`**: A forrás PDF-ben lévő oldalszám. Visszakereshetőséget biztosít: az eredmény mellé meg lehet jeleníteni, hogy az eredeti dokumentum melyik oldalán található az adott szöveg.

---

## 4. `section_changes` tábla — redundancia-vizsgálat és gap analysis

Ez a tábla a `law_sections` tábla változáskövetési rétegeként funkcionál. Két egymást követő verzió azonos sorszámú paragrafusait hasonlítja össze hash alapján, és az eredményt elmenti — így a vektorizálási lépés nem kell minden verziót teljes terjedelemben feldolgozzon, csak a ténylegesen megváltozott szakaszokat.

**`law_id`**: Melyik törvényről van szó. Gyors szűrést tesz lehetővé (pl. "csak az ÁFA változásai").

**`section_number`**: Az összehasonlított paragrafus azonosítója. A `law_id`-val együtt egyértelműen azonosítja a szakaszt törvényen belül.

**`prev_version_id`** / **`curr_version_id`**: Az összehasonlított verziókat azonosítja. A `law_versions.valid_from` mezőn keresztül visszakereshetők a pontos dátumok.

**`change_status`**: Az összehasonlítás eredménye négy lehetséges értékkel:
- `unchanged` — a hash egyezik, a szöveg nem változott
- `modified` — a hash eltér, a tartalom módosult
- `added` — az adott paragrafus az előző verzióban még nem szerepelt
- `removed` — az adott paragrafus a jelenlegi verzióból hiányzik

**`prev_hash`** / **`curr_hash`**: A két verzió hash-e. Elmentése azért indokolt, mert ha a `law_sections` tartalma utólag módosul (pl. újabb tisztítási futtatás után), az eredeti összehasonlítás alapja rekonstruálható marad.

---

## 5. `document_chunks` tábla — vektorizálás alapja

Ez a tábla a `law_sections` tartalmának feldarabolt, embedding modell által közvetlenül feldolgozható változatát tárolja. A `chunker.py` a **jelenleg hatályos** szakaszokat darabolja fel ide (`valid_from <= CURRENT_DATE` és `valid_to >= CURRENT_DATE`), függetlenül a `change_status`-tól — így a szemantikus keresés minden aktuálisan érvényes jogszabályi szöveget megtalál. A lejárt és a jövőbeli verziók nem kerülnek az indexbe.

**`section_id`**: Idegen kulcs a `law_sections` táblára. Visszakövethetővé teszi, melyik eredeti paragrafusból származik a chunk.

**`chunk_index`**: Ha egy paragrafus több részre bomlik, ez a sorszám azonosítja az egyes darabokat (0, 1, 2...). Az egyedi kényszer (`UNIQUE(section_id, chunk_index)`) megakadályozza a duplikációt újrafuttatás esetén.

**`metadata_text`**: Strukturált metaadat-string, amely az embedding mellé kerül a vektoros kereséshez. Tartalmazza a törvény nevét, a szakasz számát és a hatályossági időszakot — pl. `"Törvény: ÁFA törvény | Szakasz: 14. § | Hatályos: 2024.01.01 - 2024.12.31"`.

**`chunk_text`**: A tényleges szöveg, amelyet az embedding modell feldolgoz. Maximum 1600 karakter, mondathatáron vágva, egy mondat átfedéssel a szomszédos chunkokkal a kontextus megőrzéséhez.

**`token_count`**: Jelenleg karakterszám-alapú becslés. Később lecserélhető pontos token-számlálásra (pl. `tiktoken` könyvtárral), ha az embedding modell token-korlátja megköveteli.

---

## Főbb tervezési elvek

**Szétválasztott tárolás**: A kód, az adatséma és a nyers adatok elkülönülnek

**Skálázhatóság**: A `topic` és `short_name` különválasztásával a rendszer később bármilyen új törvénnyel bővíthető a kód módosítása nélkül.

**Traceability**: Minden adatbázis-sor visszavezethető egy fizikai PDF fájlra. A lánc: `document_chunks` → `law_sections` → `law_versions` → `source_pdf_path`.

**Vektorizálás**: A `chunker.py` a hatályossági szűrés (`valid_from`/`valid_to`) alapján csak a jelenleg érvényes szakaszokat tölti be a `document_chunks` táblába, az `embedder.py` pedig inkrementálisan csak az `embedding IS NULL` státuszú chunkokat dolgozza fel — így újrafuttatáskor nem vektorizálja újra a teljes adathalmazt. A `section_changes` tábla emellett a verzióközi változástörténetet dokumentálja.
