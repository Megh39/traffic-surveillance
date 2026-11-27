# Deployment

This repository can be deployed as one public dashboard container with an
internal FastAPI process and an external PostgreSQL database. The default
free-tier recipe is **Render Free** for the web service and **Neon Free** for
PostgreSQL.

## Important limits

This is a demonstration deployment. Render's free web service has limited CPU
and memory, sleeps when idle, and provides ephemeral disk. Video uploads,
annotated videos, model caches, and output files are lost on a restart. CPU
vehicle detection is consequently slow and large uploads can exceed available
memory or the request timeout. Do not use this configuration for production,
continuous video processing, or durable evidence storage.

ANPR is disabled in `render.yaml` because PaddleOCR and its plate model add a
large cold-start and memory cost. PaddleOCR's current dependency stack also
requires NumPy 1.26 on Python 3.12, which conflicts with this project's
OpenCV/NumPy 2 runtime. The free deployment is therefore intentionally
detection/tracking/ReID-only; do not set `TVS_ANPR_ENABLED=1` there. FFmpeg is
included, and the ANPR packages remain an optional local-development concern.

## Render + Neon (free)

1. Create a free Neon Postgres project and copy its connection details.
2. In Neon SQL Editor, run the base schema **and then** the additive ReID
   migration, in this order:

   ```sql
   -- First paste src/tvs/db/schema.sql.
   -- Next paste migrations/001_add_reid_identity_tables.sql.
   ```

3. Push this repository to GitHub, GitLab, or Bitbucket. Do not commit `.env`.
4. In Render, choose **New → Blueprint**, select the repository, and accept
   `render.yaml`.
5. Enter the Neon values for `POSTGRES_HOST`, `POSTGRES_DB`, `POSTGRES_USER`,
   and `POSTGRES_PASSWORD`. Keep `POSTGRES_SSLMODE=require`.
6. Deploy. Render exposes the Streamlit dashboard; the dashboard talks to the
   internal FastAPI process on `127.0.0.1:8000`.

The expected health probe is `/_stcore/health`. The API's own probe is
available only inside the container at `http://127.0.0.1:8000/health`.

## Local Docker deployment

Copy `.env.example` to `.env`, set a secure database password, start Postgres,
and initialize the schema once:

```powershell
docker compose -f docker/compose.yml up -d
Get-Content src/tvs/db/schema.sql | docker exec -i traffic-postgres psql -U traffic_app -d traffic_db
Get-Content migrations/001_add_reid_identity_tables.sql | docker exec -i traffic-postgres psql -U traffic_app -d traffic_db
docker build -t traffic-surveillance .
docker run --rm -p 7860:7860 --env-file .env traffic-surveillance
```

Open `http://127.0.0.1:7860`. For a Dockerized local Postgres setup, set
`POSTGRES_HOST=host.docker.internal` in the environment passed to the app
container.
