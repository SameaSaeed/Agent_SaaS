# saas-chatbot-server

Two independent servers that can run on different machines:

| Folder | Runs | Owns |
|---|---|---|
| [`api_server/`](api_server) | FastAPI (uvicorn) | HTTP API, auth, SQLite database (SQLAlchemy + Alembic), chat, job CRUD |
| [`celery_server/`](celery_server) | Celery workers + beat | Training pipeline: download → parse → chunk → embed → Qdrant. **No database.** |

They share only **Redis** (the API sends `training.run_job` by name) and an **internal HTTP API**:
the worker claims jobs, reports progress and finishes them through `/internal/v1/training/jobs/...`,
authenticated with the shared `INTERNAL_API_TOKEN`. See [ARCHITECTURE.md](ARCHITECTURE.md).

```
Client ──HTTP──► API server ──send_task──► Redis ──► Celery server
                    ▲  SQLite                           │ Backblaze, vLLM, Qdrant
                    └──────── internal HTTP callbacks ──┘
```

## Local or AWS, chosen at runtime

Each server reads its targets from `shared/config/config.py` (values come from `.env`); no code change is needed to switch.

| Setting | Values | Server | Controls |
|---|---|---|---|
| `DATABASE_TARGET` | `local` / `aws` | API | `DATABASE_LOCAL_URL` (SQLite) or Amazon RDS (`AWS_DB_ENGINE` = `mysql`, `postgresql`, `mssql`; `AWS_DB_HOST`, `AWS_DB_NAME`, `AWS_DB_USER`, `AWS_DB_PASSWORD`) |
| `REDIS_TARGET` | `local` / `aws` | both | `REDIS_LOCAL_URL` or ElastiCache (`AWS_REDIS_HOST`, TLS, optional `AWS_REDIS_AUTH_TOKEN`) |

Both servers log the choice at startup (`API server starting: database=... redis=...`, `Celery worker ready: redis=...`) without secrets, and refuse to start if an `aws` target is missing settings. With an AWS database, run `python -m alembic upgrade head` once against it; several API machines can then share it.

## Run the API server (machine A)

```powershell
cd api_server
pip install -r requirements.txt
copy .env.example .env        # set DATABASE_TARGET, REDIS_TARGET, INTERNAL_API_TOKEN, B2_*, QDRANT_*, ...
python -m alembic upgrade head
python -m uvicorn app.main:app --host 0.0.0.0 --port 8000
```

Expose `/internal/v1/*` only on the private network between the two machines.

## Run the Celery server (machine B)

```powershell
cd celery_server
pip install -r requirements.txt
copy .env.example .env        # same INTERNAL_API_TOKEN and Redis; API_INTERNAL_URL=http://<api-host>:8000
python -m celery -A worker.celery_app worker -Q training -c 4 -l info
python -m celery -A worker.celery_app worker -Q maintenance -c 1 -l info
python -m celery -A worker.celery_app beat -l info     # exactly ONE beat in the whole system
```

On Windows add `--pool=solo` to worker commands (Celery's default pool does not run on Windows).
Scale by adding worker machines or raising `-c`.

## Training job API

| Method | Path | Purpose |
|---|---|---|
| `POST` | `/api/v1/train` | Create a job and send it to the workers (`202`) |
| `GET` | `/api/v1/train` | List your jobs (`chatbot_id`, `status`, `limit`, `offset`) |
| `GET` | `/api/v1/train/{job_id}` | Job progress and per-document results |
| `POST` | `/api/v1/train/{job_id}/cancel` | Cancel (queued → `cancelled` now; running → `cancelling`, stops at next document) |
| `POST` | `/api/v1/train/{job_id}/retry` | New job for the failed/cancelled documents of a finished job |
| `DELETE` | `/api/v1/train/{job_id}` | Delete a finished job's history (trained data is kept) |

## Planned dashboard and management APIs

These routes are registered for frontend integration but are placeholders: each
returns HTTP `501` with `{"code":"coming_soon","message":"..."}`. They do not
read or modify data yet; tenant authorization and persistence will be added
with their implementations.

| Method | Path | Planned purpose |
|---|---|---|
| `GET` | `/api/v1/dashboard` | Dashboard overview |
| `GET` | `/api/v1/dashboard/analytics` | Chatbot, training, upload, failed-query, and chat-volume analytics |
| `GET` / `POST` | `/api/v1/chatbots` | List or create chatbots |
| `GET` / `PATCH` / `DELETE` | `/api/v1/chatbots/{chatbot_id}` | Read, update, or delete a chatbot |
| `POST` | `/api/v1/chatbots/{chatbot_id}/activate` | Activate a chatbot |
| `POST` | `/api/v1/chatbots/{chatbot_id}/deactivate` | Deactivate a chatbot |
| `GET` / `POST` | `/api/v1/failed-queries` | List or record failed queries |
| `GET` / `PATCH` / `DELETE` | `/api/v1/failed-queries/{failed_query_id}` | Read, update, or delete a failed query |

## Tests

```powershell
cd api_server; python -m pytest -q
cd celery_server; python -m pytest -q
```
