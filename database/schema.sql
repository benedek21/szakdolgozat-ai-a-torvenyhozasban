-- pgvector bővítmény betöltése
CREATE EXTENSION IF NOT EXISTS vector;

-- jogszabályok
CREATE TABLE IF NOT EXISTS laws (
    id SERIAL PRIMARY KEY,
    law_identifier VARCHAR(100) NOT NULL UNIQUE,
    short_name VARCHAR(100) NOT NULL,
    full_title TEXT NOT NULL,
    topic VARCHAR(30) NOT NULL
);

-- jogszabályok verziói
CREATE TABLE IF NOT EXISTS law_versions (
    id SERIAL PRIMARY KEY,
    law_id INTEGER NOT NULL REFERENCES laws(id),
    valid_from DATE NOT NULL,
    source_pdf_path TEXT NOT NULL,
    processing_status VARCHAR(20) DEFAULT 'pending',
    UNIQUE(law_id, valid_from)
);

-- paragrafus szintű bontás a kereséshez és elemzéshez
CREATE TABLE IF NOT EXISTS law_sections (
    id SERIAL PRIMARY KEY,
    version_id INTEGER NOT NULL REFERENCES law_versions(id) ON DELETE CASCADE,
    section_number VARCHAR(50) NOT NULL,        -- pl "1. §", "2. § (1)", "3. § (2) bekezdés"
    content TEXT NOT NULL,                      -- a paragrafus szövege
    content_hash TEXT,
    page_number INTEGER,                        -- melyik oldalon van?
    part VARCHAR(50),                           -- pl. "MÁSODIK RÉSZ"
    chapter VARCHAR(50),                        -- pl. "VIII. Fejezet"
    chapter_title VARCHAR(255),                 -- pl. "ADÓ MÉRTÉKE"
    section_title VARCHAR(255),                 -- pl. "Adó mértéke" (a § feletti cím)
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    UNIQUE(version_id, section_number)
);

-- verzióközi változáskövetés
CREATE TABLE IF NOT EXISTS section_changes (
    id SERIAL PRIMARY KEY,
    law_id INTEGER NOT NULL REFERENCES laws(id),
    section_number VARCHAR(50) NOT NULL,
    prev_version_id INTEGER NOT NULL REFERENCES law_versions(id),
    curr_version_id INTEGER NOT NULL REFERENCES law_versions(id),
    change_status VARCHAR(20) NOT NULL,         -- 'unchanged' / 'modified' / 'added' / 'removed'
    prev_hash TEXT,                             -- NULL ha 'added'
    curr_hash TEXT,                             -- NULL ha 'removed'
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- darabolás eredménye, vektorizálás alapja
CREATE TABLE IF NOT EXISTS document_chunks (
    id SERIAL PRIMARY KEY,
    section_id INTEGER NOT NULL REFERENCES law_sections(id) ON DELETE CASCADE,
    chunk_index INTEGER NOT NULL DEFAULT 0,     -- ha egy szakasz több részre bomlik: 0, 1, 2...
    metadata_text TEXT NOT NULL,                -- pl. "Törvény: ÁFA törvény | Szakasz: 14. § | Hatályos: 2024.01.01 - 2024.12.31"
    chunk_text TEXT NOT NULL,                   -- a tényleges szöveg, amit az embedding modell kap
    token_count INTEGER,                        -- karakter alapú becslés egyelőre, később cserélhető tiktoken-re
    embedding vector(1024),                     -- intfloat/multilingual-e5-large által generált 1024 dimenziós vektor
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    UNIQUE(section_id, chunk_index)
);

-- indexek a gyorsabb kereséshez
CREATE INDEX IF NOT EXISTS idx_law_sections_version ON law_sections(version_id);
CREATE INDEX IF NOT EXISTS idx_law_sections_hash ON law_sections(content_hash);

CREATE INDEX IF NOT EXISTS idx_section_changes_law ON section_changes(law_id);
CREATE INDEX IF NOT EXISTS idx_section_changes_status ON section_changes(change_status);
CREATE INDEX IF NOT EXISTS idx_section_changes_curr_version ON section_changes(curr_version_id);
CREATE INDEX IF NOT EXISTS idx_section_changes_prev_version ON section_changes(prev_version_id);

CREATE INDEX IF NOT EXISTS idx_document_chunks_section ON document_chunks(section_id);

-- IVFFlat index a közelítő vektoros kereséshez (cosine similarity)
-- a lists értéke kb. sqrt(sorok száma) - újraindexelés javasolt ha az adatmennyiség jelentősen nő
CREATE INDEX IF NOT EXISTS idx_document_chunks_embedding 
    ON document_chunks USING ivfflat (embedding vector_cosine_ops)
    WITH (lists = 100);


-------------------
-- GraphRAG rész --
-------------------

-- gráf él: "src szakasz hivatkozik a dst szakaszra"
-- csomópont kanonikus azonosítója: "law_id + section_number"
-- szöveg a law_sections-ből
CREATE TABLE IF NOT EXISTS section_references (
    id  SERIAL PRIMARY KEY,
    law_id INTEGER NOT NULL REFERENCES laws(id),
    src_section_number VARCHAR(50) NOT NULL,  -- hivatkozó szakasz
    dst_law_topic VARCHAR(30),                -- a cél törvénye; NULL = ugyanaz a törvény
    dst_section_number VARCHAR(50) NOT NULL,  -- hivatkozott szakasz
    ref_type VARCHAR(20) NOT NULL,            -- 'internal' / 'cross_law' / 'external'
    raw_match TEXT,                           -- nyers hivatkozási szövegrész
    valid_from DATE NOT NULL,                 -- az él hatályossága = a forrás verzió hatálya
    valid_to DATE,                            -- NULL = visszavonásig
    src_version_id INTEGER REFERENCES law_versions(id),
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE INDEX IF NOT EXISTS idx_section_refs_src
    ON section_references(law_id, src_section_number);
CREATE INDEX IF NOT EXISTS idx_section_refs_dst
    ON section_references(law_id, dst_section_number);
CREATE INDEX IF NOT EXISTS idx_section_refs_validity
    ON section_references(valid_from, valid_to);

-- metrikák
CREATE TABLE IF NOT EXISTS graph_metrics (
    id SERIAL PRIMARY KEY,
    law_id INTEGER NOT NULL REFERENCES laws(id),
    section_number VARCHAR(50) NOT NULL,
    snapshot_date DATE NOT NULL,                -- a metrika snapshot dátuma
    in_degree INTEGER DEFAULT 0,                
    out_degree INTEGER DEFAULT 0,
    pagerank DOUBLE PRECISION,
    betweenness DOUBLE PRECISION,
    component_id INTEGER,                       -- összefüggő csoport / komponens
    UNIQUE(law_id, section_number, snapshot_date)
);

CREATE INDEX IF NOT EXISTS idx_graph_metrics_lookup
    ON graph_metrics(law_id, snapshot_date);