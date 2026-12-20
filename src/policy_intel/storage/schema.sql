CREATE TABLE IF NOT EXISTS documents (
    id INTEGER PRIMARY KEY,
    source TEXT NOT NULL,
    external_id TEXT NOT NULL,
    title TEXT,
    subtitle TEXT,
    url TEXT NOT NULL,
    raw_content_path TEXT NOT NULL,
    raw_content_hash TEXT NOT NULL,
    parsed_content TEXT NOT NULL,
    issuing_authority TEXT NOT NULL,
    published_at TEXT NOT NULL, -- ISO-8601: YYYY-MM-DDTHH:MM:SSZ
    created_at TEXT NOT NULL, -- ISO-8601: YYYY-MM-DDTHH:MM:SSZ
    updated_at TEXT NOT NULL, -- ISO-8601: YYYY-MM-DDTHH:MM:SSZ
    UNIQUE(source, external_id)
) STRICT;

CREATE INDEX IF NOT EXISTS idx_documents_authority_published
ON documents(issuing_authority, published_at DESC);

CREATE INDEX IF NOT EXISTS idx_documents_published
ON documents(published_at DESC);

CREATE TABLE IF NOT EXISTS chunks (
    id INTEGER PRIMARY KEY,
    document_id INTEGER NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    chunk_index INTEGER NOT NULL,
    chunk_text TEXT NOT NULL,
    UNIQUE(document_id, chunk_index)
) STRICT;

CREATE INDEX IF NOT EXISTS idx_chunks_document_id
ON chunks(document_id);

-- External-content FTS5 table avoids duplicating chunk_text on disk
CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
    chunk_text,
    content='chunks',
    content_rowid='id',
    tokenize='porter unicode61'
);

CREATE TRIGGER IF NOT EXISTS chunks_ai AFTER INSERT ON chunks BEGIN
    INSERT INTO chunks_fts(rowid, chunk_text) VALUES (new.id, new.chunk_text);
END;

CREATE TRIGGER IF NOT EXISTS chunks_ad AFTER DELETE ON chunks BEGIN
    INSERT INTO chunks_fts(chunks_fts, rowid, chunk_text) VALUES ('delete', old.id, old.chunk_text);
END;

CREATE TRIGGER IF NOT EXISTS chunks_au AFTER UPDATE ON chunks BEGIN
    INSERT INTO chunks_fts(chunks_fts, rowid, chunk_text) VALUES ('delete', old.id, old.chunk_text);
    INSERT INTO chunks_fts(rowid, chunk_text) VALUES (new.id, new.chunk_text);
END;
