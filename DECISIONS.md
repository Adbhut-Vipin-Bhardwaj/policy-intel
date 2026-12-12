### The documents table

First working on the `press_releases` table
- id (auto increment)
- external_id (PRID)
- title
- subtitle
- url
- raw_text
- raw_text_hash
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
- raw_text_path
- raw_text_hash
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

| Factor         | Put in DB                                            | Put in separate storage                                |
| -------------- | ---------------------------------------------------- | ------------------------------------------------------ |
| Querying       | If we need to query based on that content            | We only have to fetch the full blob/file by its ID     |
| Size & Type    | Small to Medium text, a few KB                       | Large/Binary files like images, PDFs, etc.             |
| Access Pattern | Need to access the the content often through app/API | Only have to read the content rarely, archival storage |


### Database types and when to use which one

| Category                                         | Mental Model                                           | Examples                                | When to use                                                                            |
| ------------------------------------------------ | ------------------------------------------------------ | --------------------------------------- | -------------------------------------------------------------------------------------- |
| Relational (Online Transaction Processing, OLTP) | Strictly typed tables, row-oriented, ACID transactions | SQLite, MySQL, PostgreSQL               | When storing structured records, relationships, and doing frequent reads/writes        |
| Analytical (Online Analytical Processing, OLAP)  | Column oriented, compressed                            | DuckDB, Bigquery, Snowflake, Clickhouse | When scanning millions of rows, for only a few columns (for dashboards, ML train sets) |
| Key-Value                                        | Hash map in RAM                                        | Redis, DynamoDB                         | For sub-millisecond lookups for a single exact key (caching)                           |
| Document                                         | Nested JSON blobs                                      | MongoDB                                 | messy, nested data which changes shape often                                           |
| Search Engine                                    | Getting doc list from word                             | Elasticsearch, OpenSearch               | For heavy full text search (BM25), fuzzy typo matching etc.                            |
| Vector                                           | Semantic search                                        | Pinecone, Milvus                        | Fast approximate nearest meighbor search across tens of millions of embeddings         |

**General Rules**
- Default to OLTP, move to specialized DB when you hit a bottleneck.

> We will be using OLTP here, with extension for vector search.
