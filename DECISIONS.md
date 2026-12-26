### The documents table

First working on the `press_releases` table
- id (auto increment)
- external_id (PRID)
- title
- subtitle
- url
- raw_content
- raw_content_hash
- issuing_ministry
- published_at
- created_at
- updated_at

**Generalising** this to a `documents` table:
- id (auto increment)
- source
- external_id
- title
- subtitle
- url
- raw_content_path
- raw_content_hash
- parsed_content
- issuing_authority
- published_at
- created_at
- updated_at

> 1. Dates in ISO-8601 (YYYY-MM-DDTHH:MM:SSZ) format
> 2. Storing parsed content in table because we will allow agents to read that, and we will also use it to show an article in UI. And the press releases are not very large either.
> 3. The image URLs are stored in parsed content (assuming PIB will keep serving those images), and any base64 encoded images embedded in the raw content are dropped (we could change that later). This is for making our v1 simpler, we can just change the parser to store the images too in the storage later, if needed.

Constraint: (source, external_id) is unique


#### When to put in DB vs When to put in separate storage

| Factor         | Put in DB                                        | Put in separate storage                                |
| -------------- | ------------------------------------------------ | ------------------------------------------------------ |
| Querying       | If we need to query based on that content        | We only have to fetch the full blob/file by its ID     |
| Size & Type    | Small to Medium text, a few KB                   | Large/Binary files like images, PDFs, etc.             |
| Access Pattern | Need to access the content often through app/API | Only have to read the content rarely, archival storage |


### Database types and when to use which one

| Category                                         | Mental Model                                           | Examples                                | When to use                                                                            |
| ------------------------------------------------ | ------------------------------------------------------ | --------------------------------------- | -------------------------------------------------------------------------------------- |
| Relational (Online Transaction Processing, OLTP) | Strictly typed tables, row-oriented, ACID transactions | SQLite, MySQL, PostgreSQL               | When storing structured records, relationships, and doing frequent reads/writes        |
| Analytical (Online Analytical Processing, OLAP)  | Column oriented, compressed                            | DuckDB, Bigquery, Snowflake, Clickhouse | When scanning millions of rows, for only a few columns (for dashboards, ML train sets) |
| Key-Value                                        | Hash map in RAM                                        | Redis, DynamoDB                         | For sub-millisecond lookups for a single exact key (caching)                           |
| Document                                         | Nested JSON blobs                                      | MongoDB                                 | messy, nested data which changes shape often                                           |
| Search Engine                                    | Getting doc list from word                             | Elasticsearch, OpenSearch               | For heavy full text search (BM25), fuzzy typo matching etc.                            |
| Vector                                           | Semantic search                                        | Pinecone, Milvus                        | Fast approximate nearest neighbor search across tens of millions of embeddings         |

**General Rules**
- Default to OLTP, move to specialized DB when you hit a bottleneck.

> We will be using OLTP here, with extension for vector search.


### When to use module level constants in config.py vs when to use a class in config.py

Use module level constants when:
- The values do not need complex validation (no inter-dependent validation)
- We do not need multiple configs in the same process (like in pytest), or our functions take the config they need as parameter, so tests do not need to create full config. They need the send just the part the function needs.

Use dataclass/BaseSettings when:
- The values need complex validation (validating one value depending on another value)
- We need multiple configs in the same process


### Some ingestion related stuff

- **Storing relative paths in DB** because that makes it easier to move/rename the location of the project. Like if storage was on S3, we would store object key, so we could swap buckets easily if we wanted, without db migration.
- **Not using ORM here** because we will use BM25 and vector search. And our v1 tables are not complex enough to justify the time it would take to setup an ORM to use with that. Plain SQL is good enough.
- **`REFETCH_STORED_RELEASES` is false by default** because it can increase load on pib servers and we might not need it that often. When enabled, the content hash will guard against rechunking/re-embedding if the content hasn't changed. No force-refresh of unchanged content as of now.
- `init_db` call once per `ingest_pib_releases` runs the db initialization on a fresh repo checkout.


### Model for embedding

Using `opensearch-project/opensearch-neural-embed-v1` for embedding because it is the best model on MTEB leaderboard which is under 1B parameter count and does not require allowing remote code execution. It is also available under apache-2.0 license.
- We are not using insert trigger on chunks table to populate the vector search index because embedding require model execution and takes some time. We are updating the index when we insert chunks in python code.
  - `chunks` table does not store embedding blobs, and storing them there would increase disk usage because vectors would then be stored twice.
  - Even a delete trigger would fail if the connection to the db did not have `vec0` extension loaded. If we used postgres (for example), we would be able to use delete trigger for this.


### Some search related stuff

- **No stopword removal being done** because BM25 uses IDF, so we can let BM25 handle it, and give stopwords less importance.
- **Using stemming** and not lemmatization here because Sqlite has built in stemmer (porter unicode61), but not lemmatizer. So adding lemmatizer would require extra code, not worth the effort at this stage.
- We can also try capping the number of chunks per doc in the search results too, to avoid one doc taking up all available retrieval slots, but not right now. This would need testing to see how it affects results.
- **Why use hybrid search** when eval shows `bm25_only` slightly better at MRR and much better at latency: Because that eval was run on a small set of queries where many questions had exact acronyms and keywords.
