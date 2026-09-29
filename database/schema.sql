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