# Jogi informatika és szövegfeldolgozás korszerű módszereinek szakirodalmi áttekintése

**Szerző:** Horváth Benedek Ferenc (NHIFES)  
**Téma:** AI a törvényhozásban: Jogszabályi koherencia és mintázatok vizsgálata LLM-ekkel  
**Konzulens:** Dr. Gyires-Tóth Bálint  
**Dátum:** 2026. március  

---

## Bevezetés és kutatási kontextus

A modern jogállamok működésének egyik alapvető kihívása a jogszabályi környezet folyamatos és exponenciális volumennövekedése (*legislative inflation*). A hatályos jogszabályok mennyisége, az egymásra épülő módosító törvények komplexitása, valamint a szektorális szabályozások közötti szerteágazó kapcsolatrendszer mára elérte azt a szintet, ahol a jogszabályok közötti koherencia fenntartása és az anomáliák (rejtett ellentmondások, körkörös vagy vak hivatkozások, fogalmi inkonzisztenciák) felderítése tisztán manuális humán elemzéssel szinte lehetetlenné vált.

Különösen igaz ez a fiskális jogterületekre – mint az általános forgalmi adó (Áfa tv. – 2007. évi CXXVII. tv.) és a személyi jövedelemadó (Szja tv. – 1995. évi CXVII. tv.) –, ahol az Európai Uniós jogharmonizáció, az éves adócsomagok és az eseti mentességek rendkívül sűrű és dinamikusan változó normatív hálót alkotnak.

A jelen szakirodalmi áttekintés a feladatkiírás első szakaszának megfelelően négy kritikus terület korszerű módszertanát, elméleti hátterét és alkalmazási lehetőségeit tárgyalja részletesen:
1. **GraphRAG és tudásgráf-alapú információ-visszakeresés** jogi korpuszokon;
2. **Lekérdezés-transzformációs technikák (HyDE, Query Expansion) és fejlett darabolási (chunking) stratégiák**;
3. **NLI (Natural Language Inference) modellek (kiemelten az mDeBERTa)** alkalmazása normatív inkonzisztenciák és groundedness vizsgálatára;
4. **Historikus és időbeli dimenziójú visszakeresési technikák** a jogszabályi verziókövetésben.

---

## 1. GraphRAG és tudásgráf-alapú információ-visszakeresési módszertanok jogi korpuszon

### 1.1 A jogi korpusz hálózatos természete
A jogszabályok szerkezete alapvetően különbözik a kötetlen szövegektől (regények, cikkek):
- **Hierarchikus felépítés:** Törvény $\rightarrow$ Fejezet $\rightarrow$ Cím/Alcím $\rightarrow$ Paragrafus/Szakasz (§) $\rightarrow$ Bekezdés $\rightarrow$ Pont $\rightarrow$ Alpont.
- **Hivatkozási hálózat (*Citation Network*):** A jogszabályok belső (ugyanazon törvényen belüli) és külső (más törvényekre, uniós irányelvekre, kormányrendeletekre mutató) kereszthivatkozásokkal operálnak.
- **Relációs szemantika:** A hivatkozások nem csupán bibliográfiai jellegűek, hanem szigorú funkcionális és joghatást kiváltó jelentéssel bírnak (pl. *„kivételt képez”*, *„módosítja”*, *„felhatalmazást ad”*, *„értelmében alkalmazandó”*).

A hagyományos, pusztán vektoros szemantikus keresés (Dense Retrieval) ezen a területen gyakran kudarcot vall: ha egy felhasználó egy adott szakasz joghatására kérdez rá, a vektoros kereső megtalálhatja magát a szakaszt, de figyelmen kívül hagyja azt a távoli paragrafust, amely az adott rendelkezés alól kifejezett mentességet vagy felhatalmazást biztosít.

### 1.2 A GraphRAG architektúra alapelvei
A Microsoft Research által publikált GraphRAG keretrendszer (*Edge et al., 2024: "From Local to Global: A Graph RAG Approach to Query-Focused Summarization"*) áttörést hozott az összetett relációkat tartalmazó korpuszok visszakeresésében. A GraphRAG lényege:
1. **Entitás- és reláció-extrakció:** LLM segítségével a szövegből entitásokat (pl. fogalmak, jogi alanyok, intézmények) és relációkat (éleket) nyer ki.
2. **Közösségdetektálás (*Community Detection*):** A gráf strukturális sűrűsége alapján hierarchikus közösségeket képez (jellemzően a Leiden-algoritmussal).
3. **Közösségi összefoglalók generálása:** Minden közösségre az LLM előre szintetizált összefoglalót (*community summary*) készít.
4. **Globális és lokális lekérdezés:** Képes globális szintetizáló kérdésekre válaszolni (*Global Search* – pl. „Milyen típusú adómentességek léteznek az Áfa törvényben?”) a közösségi összefoglalók aggregálásával, valamint lokális részletkérdésekre (*Local Search*) a szomszédsági gráf kinyerésével.

### 1.3 Jogspecifikus tudásgráfok (Legal Knowledge Graphs - LKG)
A jogi területen a GraphRAG tiszta formája kiegészítésre vagy módosításra szorul:
- **Determinisztikus vs. generatív élek:** Míg az általános GraphRAG LLM-re bízza a relációk feltárását (ami költséges és hallucinációra hajlamos), a jogszabályok belső hivatkozásai (pl. *„a 4. § (2) bekezdésében meghatározott”*) formális szintaktikai szabályok és reguláris kifejezések (Regex) mentén **100%-os determinizmussal és hiba nélkül kinyerhetők**.
- **Ontológiai szabványok:** Nemzetközileg elterjedt jogi ontológiák az **LKIF-Core** (*Legal Knowledge Interchange Format*), az **Akoma Ntoso** (strukturált jogszabályi XML szabvány) és az **ELI** (*European Legislation Identifier*).
- **Csomóponttípusok:** Törvény, Szakasz, Bekezdés, Jogi Fogalom (*Term*), Jogalany (*Actor*), Normatív Kötelezettség (*Deontic Rule*).
- **Éltípusok:** `hivatkozik_rá` (*cites*), `értelmezi` (*defines*), `módosítja` (*amends*), `kivételt_képez` (*derogates/exempts*), `tartalmazza` (*contains*).

### 1.4 Hibrid visszakeresési módszertan (Dense Vector + Graph Traversal)
A korszerű jogi IR nem választ a vektoros és a gráfos keresés között, hanem integrálja azokat:
1. **Fókuszpont azonosítása (Dense Seed Retrieval):** A felhasználói kérdés beágyazási vektorával (pl. `multilingual-e5-large`) megtaláljuk a $k$ leginkább releváns paragrafust a pgvector/vektoradatbázisban.
2. **Környezet kiterjesztése gráfbejárással ($k$-hop Graph Expansion):** A megtalált csomópontokból kiindulva a tudásgráfban (pl. Neo4j vagy relációs gráf tároló) 1 vagy 2 lépés mélységben kinyerjük a kapcsolódó éleket és csomópontokat (különös tekintettel a `kivételt_képez` és `értelmezi` élekre).
3. **Újrarangsorolás (Graph-augmented Re-ranking / PPR):** A kiterjesztett részgráf elemeit Personalized PageRank (PPR) vagy kereszt-kódoló (*Cross-Encoder*) segítségével rangsoroljuk a kontextusablak optimális kihasználása érdekében.

---

## 2. Lekérdezés-transzformáció és fejlett darabolási stratégiák

### 2.1 A jogi lekérdezések szemantikai szakadéka
A jogi információ-visszakeresés klasszikus nehézsége az úgynevezett **laikus-szakmai lexikális és fogalmi szakadék** (*Vocabulary & Conceptual Gap*):
- A felhasználó természetes nyelven, életszerű szituációt fogalmaz meg:  
  *„Mennyi adót kell fizetnem, ha eladom az 5 éve örökölt nagymama lakását?”*
- A jogszabály normatív, absztrakt kifejezésekkel operál:  
  *„Ingatlan átruházásából származó jövedelem megállapítása, az adóalap csökkentése a megszerzés évét követő évek arányában (Szja tv. 61–63. §).”*

A direkt kulcsszavas keresés (BM25) ilyen esetekben teljesen elbukik, de a standard sűrű vektoros keresés (Dense Retrieval) is pontatlan lehet, mivel a kérdés szavai és a törvényi absztrakció embeddingjei távol eshetnek egymástól a szemantikus térben.

### 2.2 Lekérdezés-transzformáció: HyDE (Hypothetical Document Embeddings)
A Gao et al. (2022) által publikált **HyDE** módszertan alapelve:
1. Ahelyett, hogy a rövid és közvetlen felhasználói kérdést kódolnánk be közvetlenül a beágyazó modellel, egy generatív nyelvi modellt (LLM) utasítunk: generáljon egy **hipotetikus dokumentumot** (egy fiktív jogszabályhelyet vagy hivatalos indoklást), amely választ ad a kérdésre.
2. A generált szöveg ténybeli pontossága másodlagos; a kulcs az, hogy az LLM által generált hipotetikus válasz **stílusában, szókincsében, jogi kifejezéstárában és mondatszerkezetében már a jogszabályi szövegek eloszlását követi**.
3. A keresőmotor a hipotetikus dokumentum beágyazási vektorát használja a tényleges korpuszban lévő dokumentumok visszakeresésére.

#### Kritikai elemzés jogi környezetben:
- **Előny:** Hatékonyan hidalja át a laikus kérdés és a jogi szaknyelv közötti stilisztikai távolságot.
- **Kockázat:** Az LLM hajlamos fiktív paragrafusszámokat vagy nem létező törvényi cikkelyeket hallucinálni a hipotetikus szövegbe (pl. „az Szja tv. 142/A. § alapján...”). Ha az embedding modell túlságosan érzékeny az ilyen tokenekre, félrevezetheti a visszakeresést.
- **Megoldás (Guided / Constrained HyDE):** Szigorú rendszerutasítással tiltani kell a konkrét paragrafusszámok generálását, kifejezetten a jogi fogalmi definíciók és szakkifejezések szintetizálására korlátozva a modellt.

### 2.3 Lekérdezés-bővítés (Query Expansion) és lekérdezés-dekompozíció
- **Query Expansion:** Szinonimákkal, jogi szakfogalmakkal való automatikus kiegészítés (pl. „autó eladása” $\rightarrow$ „gépjármű átruházása, vagyonszerzési illeték, ingó vagyontárgy elidegenítése”).
- **Sub-Query Decomposition (Lekérdezés-dekompozíció):** Összetett jogi kérdések elemi jogi előfeltételekre bontása. Például egy adókedvezményre vonatkozó kérdés esetén:
  1. *Ki minősül jogosult adóalanynak?*
  2. *Milyen jogcímeken érvényesíthető a kedvezmény?*
  3. *Milyen igazolások és határidők szükségesek?*

### 2.4 Fejlett darabolási (Chunking) stratégiák jogszabályokon
A jogi szövegek darabolása alapvető minőségi tényező a RAG rendszerekben:
- **A naiv fix-méretű darabolás hibái:** A karakterszám vagy tokenszám alapú csúszóablakos (sliding window) vágás elvágja a mondatokat, kiszakítja a bekezdéseket a paragrafus kontextusából, és értelmezhetetlenné teszi az utaló szabályokat.
- **Strukturális/Szintaktikai darabolás:** A jogszabályi hierarchia határvonalai mentén történő szegmentálás. A legkisebb önálló jogi normatív egység a **paragrafus (§)** vagy a számozott **bekezdés ((1), (2)...)**.
- **Hierarchikus darabolás (Parent-Document / Small-to-Big Retrieval):**
  - Az indexelés és vektoros keresés szintjén kisebb egységeket (pl. bekezdéseket vagy mondatokat) használunk, mert ezek szűk, fókuszált szemantikai reprezentációt adnak.
  - Visszakereséskor azonban a rendszer a találathoz tartozó **szülő egységet (a teljes paragrafust, vagy az alcím alatti összes bekezdést)** adja át az LLM kontextusába. Így a modell nem veszíti el a környező megszorításokat és feltételeket.
- **Kontextus-injektálás (Context Enrichment):** Minden egyes chunk fejlécébe determinisztikusan be kell ágyazni a metaadat-hierarchiát a vektorizálás előtt:  
  `[Törvény: 2007. évi CXXVII. tv. | Alcím: Adómentesség termékimport esetén | Szakasz: 93. § (1) bek. b) pont]`  
  Ez drasztikusan javítja a szemantikus hasonlóságot anélkül, hogy a jogszabály törzsszövegét módosítanánk.

---

## 3. Természetes nyelvi következtetés (NLI) és mDeBERTa jogszabályi ellentmondások felderítésére

### 3.1 Az NLI feladat és jogi relevanciája
A természetes nyelvi következtetés (*Natural Language Inference* - NLI / *Recognizing Textual Entailment* - RTE) feladata annak megállapítása, hogy egy adott premissza (*Premise* - $P$) és egy hipotézis (*Hypothesis* - $H$) között milyen logikai viszony áll fenn:
- **Entailment (Következmény/Itt: Megerősítés):** Ha $P$ igaz, akkor $H$ szükségszerűen igaz.
- **Contradiction (Ellentmondás):** Ha $P$ igaz, akkor $H$ lehetetlen vagy logikailag kizárt.
- **Neutral (Független):** $P$ és $H$ igazságtartalma nem zárja ki és nem implikálja egymást.

A jogszabályi elemzésben az NLI két kritikus ponton alkalmazható:
1. **Belső koherencia-vizsgálat:** Két kapcsolódó vagy átfedő hatályú jogszabályhely ütközésének vizsgálata.
2. **RAG Groundedness validáció:** Az LLM által adott válasz és a forrásként szolgáló jogszabályrészlet közötti hűség ellenőrzése (hallucinációkiszűrés).

### 3.2 Miért az mDeBERTa? (Architekturális előnyök)
A He et al. (2021) által bemutatott **DeBERTa** (*Decoding-enhanced BERT with Disentangled Attention*), és annak többnyelvű változata, az **mDeBERTa-v3** (különösen az `mDeBERTa-v3-base-mnli-xnli` modell) szignifikánsan felülmúlja a klasszikus BERT és RoBERTa modelleket az NLI feladatokon:
1. **Szétválasztott figyelemmechanizmus (*Disentangled Attention*):**  
   Míg a hagyományos Transformer modellek a szó beágyazásához egyszerűen hozzáadják a pozíciós vektort, a DeBERTa két külön vektorral reprezentálja a szavakat: a tartalmi vektorral ($c_i$) és a relatív pozíciós vektorral ($p_{i|j}$). A figyelem mátrix négy komponens összegeként áll elő:
   $$\text{Attention Score}(i, j) = c_i c_j^T + c_i p_{j|i}^T + p_{i|j} c_j^T + p_{i|j} p_{j|i}^T$$
   Ez a megoldás kiemelkedően fontos a jogi szövegekben, ahol a szavak közötti szintaktikai távolság és a relációk helyzete (pl. többszörösen összetett mondatok, közbevetések, „kivéve ha...” szerkezetek) határozza meg a normatív jelentést.
2. **Továbbfejlesztett maszk dekóder (*Enhanced Mask Decoder*):**  
   A relatív pozíciókon túl az abszolút pozíciókat is figyelembe veszi a dekódolás során, ami szintén segíti a jogi felsorolások és hierarchikus pontok strukturális megértését.
3. **Keresztnyelvi transzfer (XNLI):**  
   Az mDeBERTa-v3 többnyelvű előtanítása és XNLI finomhangolása miatt kiemelkedő null-lövéses (*zero-shot*) következtetési képességekkel rendelkezik magyar nyelven is, jól kezelve a magyar nyelv ragozó (agglutináló) sajátosságait.

### 3.3 Jogi ellentmondás-detektálás: Kihívások és deontikus logika
A formális logikai ellentmondás és a jogi normaütközés nem azonos:
- **A deontikus modalitások ütközése:**  
  A jogi normák deontikus operátorokkal írhatók le: Kötelező ($O$), Tiltott ($F$), Megengedett ($P$). Normaütközés akkor áll fenn, ha ugyanazon szituációban és jogalanyra:
  $$O(A) \wedge F(A) \quad \text{vagy} \quad F(A) \wedge P(A)$$
- **Kollíziós szabályok kezelése (A látszólagos ellentmondás esete):**  
  A jogrendszerek beépített feloldási mechanizmusokkal rendelkeznek a normák ütközésére:
  - *Lex specialis derogat legi generali:* A különös szabály lerontja az általános szabályt. Ha az Áfa törvény 85. §-a szerint egy tevékenység adómentes, de a 86. § kivételt tesz bizonyos feltételekkel, az standard NLI szemmel „contradiction”-nek tűnhet, jogilag azonban teljesen koherens kivételszabály.
  - *Lex posterior derogat legi priori:* A későbbi jogszabály felülírja a korábbit.
  - *Lex superior derogat legi inferiori:* A magasabb szintű jogszabály felülírja az alacsonyabb szintűt.
- **Alkalmazási javaslat a kutatásban:** Az NLI modell nem önmagában döntőbíró, hanem egy érzékeny **szűrő és anomália-jelző modul**. A gráfban vagy a szemantikus keresésben egymáshoz rendelt szabálypárokat vizsgálva a modell `contradiction` kimeneteit egy szabályalapú kivételkezelő szűrővel (pl. „kivéve”, „eltérően” kulcsszavak vizsgálata) kombinálva kapjuk meg a valós koherencia-kockázatokat.

---

## 4. Historikus és időbeli dimenziójú visszakeresési technikák

### 4.1 A jogi időbeliség többdimenziós modellje
A jogszabályok időbeli dimenziója nem kezelhető egyszerű időbélyegként. A jogi informatikában és az időbeli adatbázisokban (*Temporal Databases*) a **bitemporális vagy multitemporális modellezés** a standard:
1. **Kihirdetés időpontja (*Assertion / Publication Time*):** Amikor a Magyar Közlönyben megjelent a jogszabály vagy annak módosítása.
2. **Hatályossági intervallum (*Valid Time Interval*):** Az az időtartam $[t_{\text{kezd}}, t_{\text{zár}})$, amely alatt a jogszabály alkalmazandó és joghatás kiváltására alkalmas.
3. **Tényállási / Elévülési idő (*Transaction / Occurrence Time*):** Az adózásban különösen kritikus: egy 2021-ben elkövetett gazdasági esemény adójogi következményeit a 2021-ben hatályos szabályok szerint kell megítélni egy 2025-ben lefolytatott NAV revízió során.

### 4.2 Időérzékeny visszakeresési architektúra (Time-Aware RAG)
A korszerű historikus RAG rendszerek kétféle módon kezelik az időt:

#### A) Metaadat-alapú pont-időbeli szűrés (*Point-in-Time Filtering*)
- Minden egyes jogszabály-szakasz vagy vektor-chunk el van látva érvényességi intervallummal: `valid_from` és `valid_to` dátumokkal.
- Ha a felhasználó egy adott időpontra kérdez rá (pl. *„2022. júniusi állapot szerint...”*), a lekérdezés SQL szinten kiegészül egy temporális predikátummal:
  ```sql
  WHERE valid_from <= '2022-06-01' 
    AND (valid_to IS NULL OR valid_to > '2022-06-01')
  ```
- **Előnye:** Determinisztikus, gyors és garantálja, hogy anakronisztikus (időben nem odaillő) normák ne kerüljenek az LLM kontextusába.

#### B) Differenciális és evolúciós modellezés (*Diff-based Temporal Graphs*)
- A törvények ritkán születnek teljesen újjá; a legtöbb jogalkotási aktus **módosítás** (*amendment*).
- A `section_changes` táblában tárolt módosítási történet (szöveges különbségek, lebegtetett hatálybalépések) lehetővé teszi a normák evolúciójának elemzését:
  - *„Mikor és hogyan változott a fordított adózás szabályozása 2015 és 2020 között?”*
  - Az ilyen kérdésekre a rendszer nem egyetlen állapotot keres vissza, hanem a verziók közötti **diff-láncolatot**, amelyet az LLM strukturált összehasonlító elemzésként prezentál.

### 4.3 Temporális lekérdezés-feloldás (Temporal Query Parsing)
A felhasználói lekérdezések gyakran közvetett időbeli referenciákat tartalmaznak:
- *„A kata módosításakor...”* $\rightarrow$ 2022. szeptember 1.
- *„A veszélyhelyzet első évében...”* $\rightarrow$ 2020.
- *„Tavalyi adóévben...”* $\rightarrow$ az aktuális évhez képest $t - 1$.

Az LLM-alapú lekérdezés-transzformációnak tartalmaznia kell egy **Temporal Resolver** komponenst, amely a lekérdezés feldolgozásakor normalizált ISO formátumú dátumintervallumra képezi le a szöveges időutalásokat a vektoros és metaadat-keresés számára.

---

## 5. Szintézis és javasolt architektúra a szakdolgozathoz

Az áttekintett nemzetközi szakirodalom és a korszerű módszertanok alapján a projektben megvalósítandó rendszer a következő integrált architektúrára támaszkodik:

```
[Felhasználói lekérdezés]
         │
         ▼
[1. Lekérdezés-transzformáció]
  ├── Időbeli entitások feloldása (Temporal Resolver: [valid_from, valid_to])
  ├── Fogalmi bővítés (Query Expansion / Guided HyDE fiktív cikkelyek nélkül)
  └── Dekompozíció több célzott al-kérdésre
         │
         ├─────────────────────────────────────────┐
         ▼                                         ▼
[2. Vektoros visszakeresés]               [3. Tudásgráf bővítés]
  (Dense Retrieval: pgvector)               (Legal Knowledge Graph)
  ├── multilingual-e5-large beágyazás       ├── Determinisztikus kereszthivatkozások
  ├── Pont-időbeli metaadat szűrés          ├── Hierarchikus szülő-gyermek relációk
  └── Small-to-Big (Bekezdés -> Paragrafus) └── Kétlépéses szomszédság kinyerése
         │                                         │
         └────────────────────┬────────────────────┘
                              ▼
           [4. Hibrid egyesítés és újrarangsorolás]
             (Re-ranking & Context Selection)
                              │
                              ▼
           [5. NLI / Koherencia és Minőségellenőrzés]
             (mDeBERTa-v3-base-mnli-xnli)
             ├── Normaütközések jelzése (Contradiction flags)
             └── RAG Groundedness (válasz ↔ forrás hűségmérés)
                              │
                              ▼
           [6. Válaszgenerálás & Forrásmegjelölés]
             (Qwen-2.5-7b helyi LLM)
```

---

## 6. Kulcsfontosságú szakirodalmi források (Bibliográfia)

1. **Edge, D., Trinh, H., Cheng, N., Bradley, J., Chao, A., Mody, A., Truitt, S., & Larson, J.** (2024). *From Local to Global: A Graph RAG Approach to Query-Focused Summarization.* arXiv preprint arXiv:2404.16130.
2. **Gao, L., Ma, X., Lin, J., & Callan, J.** (2022). *Precise Zero-Shot Dense Retrieval without Relevance Labels (HyDE).* arXiv preprint arXiv:2212.10496.
3. **He, P., Gao, J., & Chen, W.** (2021). *DeBERTaV3: Improving DeBERTa using ELECTRA-Style Pre-Training with Disentangled Attention.* arXiv preprint arXiv:2111.09543.
4. **Guha, N. et al.** (2023). *LegalBench: A Collaboratively Built Benchmark for Measuring Legal Reasoning in Large Language Models.* NeurIPS 2023 Datasets and Benchmarks Track.
5. **Savelka, J., & Ashley, K. D.** (2023). *Legal Information Retrieval and Cross-lingual Transfer with Deep Language Models.* Artificial Intelligence and Law, Springer.
6. **Westermann, H., Jarocki, M., & Benyekhlef, K.** (2023). *LLMs in the Law: Developing Legal Knowledge Systems with Hybrid RAG.* Proceedings of the International Conference on Artificial Intelligence and Law (ICAIL).
7. **Boella, G., & van der Torre, L.** (2004). *Defeasible Deontic Logic and Legal Knowledge Bases.* JURIX 2004: The Seventeenth Annual Conference on Legal Knowledge and Information Systems.
8. **Campos, R., Mangaravite, V., Pasquali, A., Jorge, A., Nunes, C., & Jatowt, A.** (2020). *A survey of temporal information retrieval and related applications.* ACM Computing Surveys (CSUR), 53(2), 1-37.
