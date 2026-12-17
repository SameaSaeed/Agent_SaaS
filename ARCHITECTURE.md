# SaaS Chatbot Code Architecture

This document explains how the current code is organized and how a document moves through the application, from upload to a cited chatbot answer.

## 0. Two independent servers

The code is split into two folders that are deployed separately and can run on different machines. All paths below are relative to the server folder that contains them.

| | `api_server/` | `celery_server/` |
|---|---|---|
| Entry point | `app/main.py` (uvicorn) | `worker/celery_app.py` (Celery worker + beat) |
| Database | SQLite via SQLAlchemy/Alembic — the only owner | none |
| Training code | `modules/chatbots/training.py`: queue, list, cancel, retry, delete; applies worker reports; sweeper | `modules/chatbots/training.py`: claim → download → parse → chunk → embed → index → report |
| Talks to | Redis (sends tasks), Qdrant, LLM, Backblaze | Redis (receives tasks), API internal routes, Qdrant, vLLM/Ollama, Backblaze |

Shared code (`shared/`, `modules/chunking`, `modules/embeddings`, `modules/vector_store`, `modules/retrieval`, `infrastructure/storage`) is copied into both folders so each deploys on its own. `shared/contracts/tasks.py` holds the task names and must stay identical in both.

### Training flow

1. `POST /api/v1/train` creates the job (`queued`) in SQLite, commits, then sends `training.run_job(job_id)` to Redis by name. If Redis is down the job stays queued and the sweeper sends it later.
2. A Celery worker receives the task and calls `POST /internal/v1/training/jobs/{id}/claim`. The claim is an atomic SQL update, so a duplicate delivery or a second worker gets `409` and stops. The response carries everything the worker needs (storage keys, chunking config, documents not yet completed).
3. For each document the worker reports `processing`, then `completed` (with chunk rows) or `failed`. Every response carries `cancel_requested`; a background heartbeat also reports liveness and picks up cancels.
4. The worker finishes the job with `finished`, `cancelled`, or `failed`.
5. Celery beat runs `training.sweep` every 2 minutes, which calls the API's `/sweep`: re-send queued jobs that never reached Redis, re-queue jobs whose worker stopped sending heartbeats (completed documents are kept), fail jobs past `TRAINING_MAX_ATTEMPTS`, and finalize cancels whose worker is gone.

### Failure handling

| Case | Behavior |
|---|---|
| One bad document | Reported `failed`; the job continues; job ends `completed_with_errors` or `failed` |
| API server unreachable | Worker raises; Celery retries the task with backoff. Same task id → it may reclaim and resumes from unfinished documents |
| Worker crash / killed | `acks_late` + `reject_on_worker_lost` re-deliver the task; otherwise the sweeper re-queues after the heartbeat goes stale |
| Stale worker after takeover | Every callback carries `task_id`; the API rejects any task that no longer owns the job (`409 job_not_owned`) |
| Time limit | Soft limit → partial vectors removed, job `failed` with `job_timeout` |
| Cancel | Queued: `cancelled` at once. Running: `cancelling`; worker stops at the next document/zip member, removes the current document's partial vectors, finishes `cancelled`. Completed documents stay trained |

### Design patterns

- **Ports and adapters:** `JobDispatcher` (API) ← `CeleryJobDispatcher`; `TrainingApiClient` (worker) hides HTTP.
- **Repository:** all training SQL, including the atomic claim and sweeper queries, is in `TrainingRepository`.
- **Idempotent consumer + fencing token:** atomic claim and the Celery `task_id` checked on every callback.
- **Heartbeat + watchdog:** worker heartbeat; beat-scheduled sweeper on the API side.
- **Cooperative cancellation:** a flag checked at safe points, never killing a process mid-write.
- **Shared contract:** task names in `shared/contracts/tasks.py`; the API never imports worker code.

## 1. Architecture at a glance

The project separates HTTP handling, domain workflows, infrastructure adapters, and shared contracts:

- **Application** builds the FastAPI instance and provides request dependencies.
- **API** validates HTTP requests and delegates to services.
- **Modules** implement chatbot, document processing, chunking, embedding, retrieval, and chat behavior.
- **Infrastructure** connects the modules to SQLAlchemy, Backblaze, Ollama, and other external systems.
- **Shared** contains configuration, domain types, exceptions, and contracts used across layers.

The central rule is that API endpoints orchestrate work, module services implement workflows, and infrastructure code performs external I/O.

## 2. Source map

| Area | Responsibility | Main entry points |
|---|---|---|
| Application startup | Creates the FastAPI app and mounts the v1 router | [app/main.py](app/main.py), [app/lifespan.py](app/lifespan.py), [app/dependencies.py](app/dependencies.py) |
| API routing | Groups endpoints under `/api/v1` | [api/v1/router.py](api/v1/router.py) |
| API endpoints | Upload, training, chat, health, and conversation routes/schemas | [api/v1/endpoints/upload.py](api/v1/endpoints/upload.py), [api/v1/endpoints/chatbots.py](api/v1/endpoints/chatbots.py), [api/v1/endpoints/chat.py](api/v1/endpoints/chat.py), [api/v1/endpoints/health.py](api/v1/endpoints/health.py), [api/v1/endpoints/conversations.py](api/v1/endpoints/conversations.py) |
| Chatbot workflows | Upload handling, training orchestration, and related services | [modules/chatbots/uploads.py](modules/chatbots/uploads.py), [modules/chatbots/training.py](modules/chatbots/training.py) |
| Document processing | Extracts and normalizes text; supports safe ZIP processing | [modules/document_processing/parsers.py](modules/document_processing/parsers.py), [modules/document_processing/archive.py](modules/document_processing/archive.py), [modules/document_processing/pipeline.py](modules/document_processing/pipeline.py) |
| Chunking | Selects a splitting strategy | [modules/chunking/factory.py](modules/chunking/factory.py), [modules/chunking/strategies/semantic.py](modules/chunking/strategies/semantic.py) |
| Embeddings | Provider abstractions and provider-specific adapters | [modules/embeddings/base.py](modules/embeddings/base.py), [modules/embeddings/providers/ollama.py](modules/embeddings/providers/ollama.py) |
| Vector storage and retrieval | Creates user-scoped Qdrant collections, writes vectors, and searches them | [modules/vector_store/adapters.py](modules/vector_store/adapters.py), [modules/retrieval/base.py](modules/retrieval/base.py) |
| Chat generation | Retrieves context and builds the grounded answer | [modules/chat/chat.py](modules/chat/chat.py), [infrastructure/llm/base.py](infrastructure/llm/base.py), [infrastructure/llm/factory.py](infrastructure/llm/factory.py), [infrastructure/llm/providers.py](infrastructure/llm/providers.py) |
| Database | SQLAlchemy sessions, ORM models, repositories, and migrations | [infrastructure/database/session.py](infrastructure/database/session.py), [infrastructure/database/upload_models.py](infrastructure/database/upload_models.py), [infrastructure/database/training_models.py](infrastructure/database/training_models.py), [infrastructure/database/upload_repository.py](infrastructure/database/upload_repository.py), [infrastructure/database/training_repository.py](infrastructure/database/training_repository.py) |
| Object storage | Backblaze S3-compatible adapter and object-storage contract | [infrastructure/storage/adapters.py](infrastructure/storage/adapters.py), [infrastructure/storage/base.py](infrastructure/storage/base.py) |
| Shared contracts/configuration | Settings, tenant context, shared exceptions, repository/service contracts | [shared/config/config.py](shared/config/config.py), [shared/schemas/models.py](shared/schemas/models.py), [shared/exceptions/exceptions.py](shared/exceptions/exceptions.py), [shared/schemas/repositories.py](shared/schemas/repositories.py) |

## 3. Application startup and API surface

The ASGI application is created in [app/main.py](app/main.py). It imports the aggregate router and mounts it at `/api/v1`. The router in [api/v1/router.py](api/v1/router.py) registers health, training, upload, chat, and conversation routers.

Current endpoints:

| Method | Path | Purpose |
|---|---|---|
| `GET` | `/api/v1/health` | Basic health response |
| `POST` | `/api/v1/uploads` | Upload one or more files, ZIPs, or URLs |
| `GET` | `/api/v1/uploads/{upload_id}` | Get an upload record |
| `DELETE` | `/api/v1/uploads/{upload_id}` | Soft-delete upload metadata |
| `POST` | `/api/v1/train` | Queue new eligible documents for a chatbot |
| `GET` | `/api/v1/train/{job_id}` | Read training progress and per-document outcomes |
| `GET` | `/api/v1/train` | List the caller's training jobs |
| `POST` | `/api/v1/train/{job_id}/cancel` | Cancel a queued or running job |
| `POST` | `/api/v1/train/{job_id}/retry` | Retry failed/cancelled documents as a new job |
| `DELETE` | `/api/v1/train/{job_id}` | Delete a finished job's history |
| `POST` | `/api/v1/chat` | Retrieve relevant content and generate an answer |

The conversations router is currently a placeholder with no conversation endpoints. Chat accepts a `conversation_id`, but the current chat service does not persist conversation history.

## 4. Document upload and Backblaze storage

For a multipart upload, the upload endpoint obtains a `TenantContext`, checks the submitted identity/role against that context, reads the bounded file content, and delegates to `UploadService`.

`UploadService` validates names, sizes, content types, ZIP signatures, and URLs. For a successful object upload it:

1. Builds a tenant-scoped object key.
2. Writes the bytes using the object-storage interface.
3. Persists upload metadata through the upload repository.
4. Returns a safe response without exposing internal storage credentials or object keys.

Completed direct uploads use a key shaped like:

`tenants/<tenant_id>/documents/<upload_id>-<filename>`

Presigned uploads initially use a temporary key under `tenants/<tenant_id>/documents/pending/`; after verification the object is promoted to the completed document key. Backblaze/S3 uses object-key prefixes that appear as folders in its console; these are not physical directories.

The SQL `uploads` row stores the tenant/user owner, filename, status, size, and object key. The file bytes themselves remain in Backblaze.

## 5. Training: download, parse, semantic chunks, embeddings, storage

Training is initiated through `POST /api/v1/train`. The route resolves the supplied development identity, asks `TrainingRepository` to create a job and assign eligible completed uploads, then sends the job to the Celery server through Redis (see section 0).

The worker in `celery_server/modules/chatbots/training.py` claims the job from the API server and processes each assigned upload, reporting every result back over the internal API:

1. **Load bytes:** download the object using the key saved in the upload row.
2. **Expand ZIPs:** if the source is a ZIP, extract only allowed members and reject unsafe paths/archives.
3. **Parse and normalize:** extract supported text from the source and normalize whitespace.
4. **Chunk:** use the configured strategy. For semantic chunking, sentence embeddings are compared to identify topic boundaries, subject to the configured minimum/maximum sizes and breakpoint percentile.
5. **Embed final chunks:** the resulting chunk texts are embedded for vector search.
6. **Store vectors:** Qdrant receives the vectors plus payload fields for tenant, user, chatbot, upload, source, and chunk.
7. **Store audit/progress data:** SQL records chunk text, metadata, model name, vector ID, per-document progress, and final job status.

The semantic strategy is selected in the training request. Other supported canonical strategies include fixed, recursive, agentic, hierarchical, sentence, and Markdown-aware chunking; the training request schema currently permits fixed, recursive, semantic, and agentic.

## 6. User-scoped Qdrant collections and tenant isolation

Qdrant collection names are generated from the verified `TenantContext.user_id`, in the form `collection_<user_id>`. Unsafe ID characters are normalized and a digest is added when normalization is needed. The name is not taken directly from an arbitrary collection name in the request.

Every vector upsert, search, and delete uses that user collection. Operations also retain payload filters for `tenant_id`, `user_id`, `chatbot_id`, and, for deletion, `upload_id`. The adapter creates keyword payload indexes needed by Qdrant Cloud filters.

This means a user collection can contain vectors associated with different tenant values only if the same user ID is reused; the payload filters still apply. The verified identity and tenant ownership checks remain important and must not be replaced by a client-supplied collection name.

## 7. Chat: retrieval and response generation

`POST /api/v1/chat` accepts a chatbot ID, message, and optional conversation ID. The chat service:

1. Loads the chatbot row and rejects missing or not-yet-trained chatbots.
2. Builds tenant/user context from the stored chatbot ownership record.
3. Embeds the query with the configured embedding provider.
4. Searches the user’s Qdrant collection, filtered to the tenant, user, and chatbot.
5. Deduplicates and bounds retrieved text to the configured context limit.
6. Sends the question and source excerpts to the configured chat model with instructions to answer only from the excerpts.
7. Returns an answer with source IDs, names, and scores.

The provider-independent `ChatModel` contract is in [infrastructure/llm/base.py](infrastructure/llm/base.py), and [infrastructure/llm/factory.py](infrastructure/llm/factory.py) resolves provider names through a registry of constructors. Set `LLM_PROVIDER` to `ollama` (default), `vllm`, or `grok`. Ollama uses `OLLAMA_CHAT_MODEL`; vLLM uses its OpenAI-compatible endpoint (`VLLM_BASE_URL`, `VLLM_MODEL`, optional `VLLM_API_KEY`); Grok uses xAI's OpenAI-compatible API (`GROK_BASE_URL`, `GROK_MODEL`, and required `GROK_API_KEY`). New providers can be added by registering a constructor that returns the `ChatModel` protocol, without adding provider branches to chat orchestration. The embedding adapter remains independently selected by `OLLAMA_EMBEDDING_MODEL`. Configuration is loaded from environment variables and `.env` by [shared/config/config.py](shared/config/config.py). Keep credentials in the local environment, not in source files or shared documentation.

## 8. Persistence responsibilities

| Store | Data held |
|---|---|
| Backblaze B2 | Original document/ZIP bytes under tenant document prefixes |
| SQL database | Upload metadata, chatbot ownership/status, training jobs, per-document results, chunk text/metadata, embedding model and vector IDs |
| Qdrant | Chunk vectors and searchable payloads, partitioned by user collection and filtered by tenant/user/chatbot |

The SQL database is configured through `DATABASE_URL`; the default is local SQLite. SQL sessions are created by [infrastructure/database/session.py](infrastructure/database/session.py). Training and upload models share a SQLAlchemy declarative base.

## 9. Cross-cutting patterns

- **Dependency injection:** FastAPI dependencies supply sessions and tenant context.
- **Service layer:** upload, training, and chat services coordinate workflows without putting the full workflow in endpoint functions.
- **Repository:** SQL repositories encapsulate upload and training queries and ownership checks.
- **Adapter:** Backblaze, Ollama embeddings, Ollama chat, and Qdrant implement provider-facing interfaces.
- **Strategy + factory:** chunking and embedding implementations are selected through configuration/registries.
- **Pipeline:** document processing composes parse → chunk → embed → vector write.
- **Tenant isolation:** ownership is checked in SQL and repeated in vector payload filters.

## 10. Authentication and operational limitations

- Development upload/training identity is currently supplied as `userid` and `role`; `get_development_context` only permits that path when `APP_ENV=development`.
- `get_tenant_context()` fails closed with `503` until the production JWT verifier is integrated. Upload lookup/deletion depend on this context.
- Training runs on the separate Celery server through Redis. With `DATABASE_TARGET=local` (SQLite) run a single API host; with `DATABASE_TARGET=aws` (RDS) several API hosts can share the database.
- `DATABASE_TARGET` and `REDIS_TARGET` (`local` | `aws`) in `shared/config/config.py` select the database and broker at runtime. Celery would let a `CELERY_BROKER_URL` environment variable override the broker, so config removes it after reading it.
- `app/lifespan.py` currently provides an empty lifecycle hook; services are constructed through request/worker dependencies.
- Conversation history persistence and the conversation endpoints are not implemented yet.
- New tenant document keys and user-specific Qdrant collections do not automatically migrate existing objects or vectors. Existing records keep their saved object keys; previously trained documents may need retraining to populate their new user collection.

## 11. Running and testing

See [README.md](README.md) for running each server. Tests run per server:

`cd api_server; python -m pytest -q`

`cd celery_server; python -m pytest -q`

The API suite covers uploads, tenant ownership, training job CRUD, the internal worker callbacks, cancellation, and the sweeper. The worker suite covers the training loop against a fake API, the callback client, chunking, parsing, and embeddings. Real integration tests require Redis, Backblaze, Qdrant, and the embedding service.
