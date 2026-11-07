-- Hibrid jogi tudásgráf séma 
-- Alkalmazás a futó adatbázison
--   docker cp database/kg_schema.sql szakdoga_db:/tmp/kg_schema.sql
--   docker exec szakdoga_db psql -U onlab_user -d <POSTGRES_DB> -f /tmp/kg_schema.sql

CREATE EXTENSION IF NOT EXISTS vector;

-- egy KG-építés: egy hatályállapotra épített teljes gráf
CREATE TABLE IF NOT EXISTS kg_runs (
    id SERIAL PRIMARY KEY,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    finished_at TIMESTAMP,
    snapshot_date DATE NOT NULL,               -- melyik napon hatályos szövegből épült
    builder_version VARCHAR(30) NOT NULL,      -- pl. kg-det-v1
    status VARCHAR(20) NOT NULL DEFAULT 'building',   -- building / ready / failed
    params JSONB,                              -- a futás paraméterei 
    stats JSONB,                               -- csomópont/él-számok típusonként
    notes TEXT
);

-- csomópont: law / part / chapter / section / concept / external_act / amount
CREATE TABLE IF NOT EXISTS kg_nodes (
    id SERIAL PRIMARY KEY,
    run_id INTEGER NOT NULL REFERENCES kg_runs(id) ON DELETE CASCADE,
    node_type VARCHAR(20) NOT NULL,
    node_key TEXT NOT NULL,                    -- determinisztikus kulcs, pl. "concept:AFA:adóalany"
    label TEXT NOT NULL,
    law_id INTEGER REFERENCES laws(id),
    section_number VARCHAR(50),                -- csak section típusnál
    properties JSONB DEFAULT '{}'::jsonb,      -- definíció, eredet, hatókör, df/idf, ...
    embedding vector(1024),                    -- concept: "passage: címke: definíció" (e5-large)
    UNIQUE(run_id, node_key)
);

-- él: PART_OF, DEFINES, ABOUT, MENTIONS, DEFINED_USING, SAME_TERM, CITES, REFERS_TO, STATES_AMOUNT, AMOUNT_OF, valamint a fogalom–fogalom élek: RELATED (együttes előfordulás) és a típusos minták (EXEMPTS, SUBTYPE_OF, ...)
CREATE TABLE IF NOT EXISTS kg_edges (
    id SERIAL PRIMARY KEY,
    run_id INTEGER NOT NULL REFERENCES kg_runs(id) ON DELETE CASCADE,
    src_node_id INTEGER NOT NULL REFERENCES kg_nodes(id) ON DELETE CASCADE,
    dst_node_id INTEGER NOT NULL REFERENCES kg_nodes(id) ON DELETE CASCADE,
    edge_type VARCHAR(30) NOT NULL,
    method VARCHAR(20) NOT NULL,               -- structure / regex / lexicon / citation / cooccurrence / llm
    weight DOUBLE PRECISION DEFAULT 1.0,       -- pl. említésszám
    evidence TEXT,                             -- a szövegrészlet, amiből az él származik
    source_law_id INTEGER REFERENCES laws(id),
    source_section_number VARCHAR(50) NOT NULL DEFAULT '',   -- melyik szakaszból (bizonyíthatóság)
    properties JSONB DEFAULT '{}'::jsonb,
    UNIQUE(run_id, src_node_id, dst_node_id, edge_type, method, source_section_number)
);

-- a KG hálózati metrikái
CREATE TABLE IF NOT EXISTS kg_node_metrics (
    id SERIAL PRIMARY KEY,
    run_id INTEGER NOT NULL REFERENCES kg_runs(id) ON DELETE CASCADE,
    node_id INTEGER NOT NULL REFERENCES kg_nodes(id) ON DELETE CASCADE,
    degree INTEGER DEFAULT 0,
    in_degree INTEGER DEFAULT 0,
    out_degree INTEGER DEFAULT 0,
    pagerank DOUBLE PRECISION,
    betweenness DOUBLE PRECISION,
    component_id INTEGER,
    UNIQUE(run_id, node_id)
);
-- Leiden-közösség (analysis.py, seed 42, a strukturális réteg nélküli gráfon); régi táblához pótlólag
ALTER TABLE kg_node_metrics ADD COLUMN IF NOT EXISTS community_id INTEGER;

-- a kg_nodes-ra mutató FK-k indexei: nélkülük a csomópont-kaszkádtörlés soronként a teljes táblát olvassa
CREATE INDEX IF NOT EXISTS idx_kg_edges_src ON kg_edges (src_node_id);
CREATE INDEX IF NOT EXISTS idx_kg_edges_dst ON kg_edges (dst_node_id);
CREATE INDEX IF NOT EXISTS idx_kg_node_metrics_node ON kg_node_metrics (node_id);
