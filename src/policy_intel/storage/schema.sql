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
