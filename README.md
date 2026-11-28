# Traffic Surveillance and Analytics System

A video-based traffic surveillance prototype that combines vehicle detection, within-video multi-object tracking, number-plate localization and recognition, vehicle appearance descriptors, persistent storage, API services, and an interactive dashboard.

## Overview

The application processes traffic videos and converts visual information into structured records that can be reviewed through the dashboard.

### Main components

- **Vehicle detection:** YOLO11n detects vehicles in video frames.
- **Multi-object tracking:** ByteTrack associates detections across frames and produces track IDs within a processing run.
- **Number-plate localization and recognition (ANPR):** a plate detector localizes plates; OCR produces candidate plate text for review.
- **Vehicle Re-Identification (ReID):** a pretrained OSNet-AIN x1.0 model generates 512-dimensional appearance descriptors for eligible vehicle tracks.
- **FastAPI:** provides processing and analytics endpoints.
- **PostgreSQL:** stores processing runs, tracks, observations, descriptors, and identity-related records.
- **Streamlit:** provides the interactive dashboard.

The local Python application is developed on Windows. PostgreSQL runs in Docker. The dashboard is hosted on Render; the FastAPI service currently runs on the development PC and is exposed through a Cloudflare Quick Tunnel for remote dashboard access. The Quick Tunnel URL is temporary and must be updated in Render's `API_BASE_URL` environment variable when it changes. Do not expose PostgreSQL publicly or commit API tokens, database credentials, or private tunnel configuration.

## ID definitions

These identifiers are different and must not be treated as interchangeable:

- **ByteTrack internal ID:** the track identifier used internally by the tracker.
- **Published Track ID:** the application-level track identifier assigned to a confirmed track within one processing run.
- **Persistent Vehicle ID:** an application-level identity intended to represent the same physical vehicle across processing runs.

A published track is not automatically a persistent vehicle identity. ReID compares visual descriptors and may produce a candidate match; a candidate is not a confirmed identity.

## ReID model and configuration

The project uses the pretrained Open Model Zoo `vehicle-reid-0001` model.

| Property | Value |
|---|---|
| Architecture | OSNet-AIN x1.0 |
| Format | ONNX |
| Input size | 208 × 208 |
| Descriptor dimension | 512 |
| Runtime provider | CPUExecutionProvider |
| Intra-op threads | 2 |
| Inter-op threads | 1 |
| Descriptor normalization | L2 normalization enabled |
| Model path | `models/reid/osnet_ain_x1_0_vehicle_reid.onnx` |

The model is pretrained; the current workflow does not train or fine-tune it. CPU inference is used to avoid requiring additional GPU memory alongside YOLO.

The matching threshold in `config/reid.yaml` is deliberately unset (`null`). Cosine similarity is a comparison score, not a calibrated probability; it must not be interpreted as a percentage chance that two images show the same vehicle.

### Descriptor collection

The current collector applies these default conditions:

- Detection confidence is at least `0.50`.
- Bounding-box area is at least `1,024` pixels.
- At least 3 valid descriptor samples are required for a track.
- The observation must have a published track ID.
- The descriptor must be finite, non-zero, and 512-dimensional.

Valid samples are aggregated into one normalized descriptor per track. At the end of a video run, the descriptor is stored in PostgreSQL and checked for possible matches against descriptors from earlier runs.

### Identity statuses

| Status | Meaning |
|---|---|
| `new` | A new persistent vehicle identity was created. |
| `candidate` | A possible match to an existing persistent vehicle was found; it is not confirmed. |
| `confirmed` | A candidate identity was explicitly confirmed. |
| `pending` | Identity processing is pending. |
| `not_processed` | Dashboard/API display label when no identity record exists; not a stored database status. |

Candidate identities are not automatically merged. This is intentional until matching thresholds and decisions are validated on suitable held-out footage.

## Evaluation results

The following results come from different datasets and evaluation workflows. Their counts should not be combined.

### UA-DETRAC vehicle tracking

Selected test aggregate:

| Metric | Result |
|---|---:|
| Sequences evaluated | 40 |
| Frames processed | 56,167 |
| Ground-truth detections | 640,996 |
| Total YOLO detections in tracking summary | 1,610,861 |
| Tracker prediction detections | 504,346 |
| Ignored predictions | 150,551 |
| Published track observations | 655,502 |
| Unique published track IDs | 5,706 |
| Processing time | 4,599.30 s |
| Tracking-evaluation pipeline throughput | 12.21 FPS |
| True positives | 432,237 |
| False positives | 72,109 |
| False negatives | 208,759 |
| Precision | 85.70% |
| Recall | 67.43% |
| MOTA | 55.90% |
| MOTP | 83.85% |
| Identity switches | 1,814 |
| Fragmentations | 3,021 |
| ID true positives | 394,954 |
| ID false positives | 109,392 |
| ID false negatives | 246,042 |
| ID precision | 78.31% |
| ID recall | 61.62% |
| IDF1 | 68.97% |

**Throughput note:** 12.21 FPS is calculated from 56,167 frames over 4,599.30 seconds for this tracking-evaluation pipeline. It is not the throughput of the separate 4K dashboard demonstration.

### UA-DETRAC vehicle detection

The separate detection evaluation used `yolo11n.pt`, CPU inference, image size 640, confidence threshold 0.05, NMS IoU 0.50, and matching IoU thresholds of 0.50 and 0.70.

| Matching IoU | TP | FP | FN | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|---:|
| 0.50 | 562,152 | 346,296 | 78,844 | 61.88% | 87.70% | 72.58% |
| 0.70 | 501,315 | 399,652 | 139,681 | 55.64% | 78.21% | 65.03% |

This is a project-defined fixed-threshold precision/recall/F1 evaluation, not official UA-DETRAC AP or mAP. Detection and tracking results come from separate evaluation workflows; their detection counts differ by design.

### IURS_NPD number-plate localization

Evaluation used 802 images and a pretrained plate detector, with confidence threshold 0.40, NMS IoU 0.50, and image size 640.

| Matching IoU | TP | FP | FN | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|---:|
| 0.25 | 495 | 110 | 357 | 81.82% | 58.10% | 67.95% |
| 0.50 | 487 | 118 | 365 | 80.50% | 57.16% | 66.85% |
| 0.75 | 292 | 313 | 560 | 48.26% | 34.27% | 40.08% |

### Number-plate OCR

OCR was evaluated on 1,697 images from the [Zenodo dataset](https://doi.org/10.5281/zenodo.13954136). Three images with unresolved filenames were skipped.

| Metric | Result |
|---|---:|
| Images evaluated | 1,697 |
| Exact predictions | 310 |
| Exact-match accuracy | 18.27% |
| Character error rate (CER) | 58.09% |
| Blank predictions | 491 (28.93%) |
| Non-blank predictions | 1,206 |
| Exact match among non-blank predictions | 25.70% |

OCR output should be treated as a review cue, not a reliable vehicle identifier. Recognition errors, blank outputs, and unrelated text predictions require human verification.

### VeRi cross-camera descriptor retrieval

A custom cross-camera retrieval experiment using the pretrained descriptor model reported:

| Metric | Result |
|---|---:|
| Rank-1 | 98.16% |
| mAP | 85.82% |

This is a project-defined retrieval protocol, not necessarily the official VeRi-776 query/gallery protocol. Model training-data provenance must be checked before interpreting the result as an independent benchmark. Retrieval similarity alone does not establish that two observations depict the same physical vehicle.

### End-to-end dashboard demonstration

A separate 450-frame 4K video demonstration produced:

| Metric | Result |
|---|---:|
| Frames processed | 450 |
| Detections | 1,013 |
| Vehicle tracks | 30 |
| Published observations | 800 |
| End-to-end throughput | 1.93 FPS |

The 1.93 FPS figure is from the complete 4K demonstration and is not directly comparable with the 12.21 FPS tracking-evaluation pipeline rate.

## Current limitations

- Vehicle detection can produce false detections or miss vehicles, especially under occlusion, overlap, blur, and challenging lighting.
- Tracking consistency can decrease during occlusion or among visually similar vehicles, causing identity switches or fragmented tracks.
- Plate detection recall is lower than precision; some plates are missed, and localization quality decreases at stricter IoU.
- OCR accuracy is limited. Plate text must be verified and should not be treated as an automatically trusted identity.
- ReID candidates remain unconfirmed. Similar-looking vehicles can produce false candidates, and the similarity threshold requires calibration on held-out footage.
- The CPU-based workflow is computationally intensive for high-resolution video and does not demonstrate real-time performance for every workload.
- Benchmark results depend on dataset, model, threshold, hardware, and evaluation protocol. They do not establish production or live-camera performance.

## PostgreSQL and Docker

PostgreSQL runs in the existing Docker container:

- Container: `traffic-postgres`
- Image: `postgres:16`
- Database: `traffic_db`
- User: `traffic_app`
- Host port: `5432`
- Persistent Docker volume: `traffic_postgres_data`

The application connects using settings in the project-root `.env` file. It connects to `localhost:5432`; it does not start Docker itself.

**Do not remove the existing Docker volume.** Do not run `docker compose down -v` for normal shutdown or restart. The named volume stores PostgreSQL data across container restarts.

### Start/check PostgreSQL

Run from the project directory in PowerShell:

```powershell
docker start traffic-postgres
docker ps
```

### Open the PostgreSQL shell

```powershell
docker exec -it traffic-postgres psql -U traffic_app -d traffic_db
```

Inside `psql`, list tables with `\dt` and exit with `\q`.

### Apply the ReID migration (only if not already applied)

```powershell
Get-Content .\migrations\001_add_reid_identity_tables.sql | docker exec -i traffic-postgres psql -U traffic_app -d traffic_db
```

The migration adds ReID identity and descriptor tables. It is additive. If the tables already exist, inspect the output rather than deleting or recreating the database.

## Run the application locally

Use the existing project virtual environment. Open separate PowerShell terminals for the API and dashboard.

### Terminal 1 — FastAPI backend

From the project root with the virtual environment active:

```powershell
uvicorn src.tvs.api.main:app --reload
```

- API: http://127.0.0.1:8000
- API documentation: http://127.0.0.1:8000/docs
- Health endpoint: http://127.0.0.1:8000/health

### Terminal 2 — Streamlit dashboard

```powershell
python -m streamlit run dashboard/app.py
```

The dashboard normally opens at http://localhost:8501.

Keep PostgreSQL, FastAPI, and Streamlit running while using the local application. Stop the API and dashboard with `Ctrl + C` in their respective terminals.

### Deployment note

The dashboard is hosted on Render. The API currently runs on the development PC and is exposed through a Cloudflare Quick Tunnel. Quick Tunnel URLs change when the tunnel restarts; update Render's `API_BASE_URL` to the current tunnel origin (without appending `/docs`). Keep the API token in Render environment variables and do not commit it. This setup is intended for demonstration, not production deployment.

## Upload and process a video

1. Open the Streamlit dashboard.
2. Navigate to the video-processing section.
3. Select a supported traffic video.
4. Start processing and wait for the API request to finish.
5. Review processing statistics and the annotated output.
6. Open the relevant analytics, plate-recognition, tracking, or Vehicle Re-ID dashboard view.
7. For ReID, select the completed processing run and review descriptor counts, identity statuses, and candidate similarities.

The ReID view reads persisted descriptor and identity records for the selected run. It distinguishes newly assigned persistent IDs from unconfirmed cross-run candidates.

## Useful development and verification commands

Run from PowerShell at the project root, using the project's active virtual environment.

### Run all unit tests

```powershell
python -m unittest discover -s tests -v
```

### Run selected ReID tests

```powershell
python -m unittest discover -s tests -p "test_track_descriptor_collector.py" -v
python -m unittest discover -s tests -p "test_track_id_lookup.py" -v
python -m unittest discover -s tests -p "test_run_persistence.py" -v
python -m unittest discover -s tests -p "test_reid_pipeline_lookup.py" -v
```

### Compile ReID-related modules

```powershell
python -m py_compile src/tvs/pipeline/video_processor.py src/tvs/pipeline/reid_integration.py src/tvs/db/track_id_lookup.py src/tvs/reid/track_descriptor_collector.py src/tvs/reid/run_persistence.py
```

Check the exit code immediately after compilation:

```powershell
$LASTEXITCODE
```

A value of `0` indicates that compilation succeeded.

### Verify ReID database counts for a run

Replace the run ID with the run being inspected:

```sql
SELECT
    COUNT(*) AS total_tracks,
    COUNT(d.track_id) AS descriptors_stored,
    COUNT(i.track_id) AS identity_records,
    COUNT(DISTINCT i.persistent_vehicle_id) AS persistent_identities
FROM vehicle_tracks t
LEFT JOIN vehicle_reid_descriptors d
    ON t.track_id = d.track_id
LEFT JOIN vehicle_track_identities i
    ON t.track_id = i.track_id
WHERE t.run_id = 'PASTE-RUN-UUID-HERE';
```

### List tracks without stored descriptors

```sql
SELECT
    t.published_track_id,
    t.vehicle_type,
    t.observation_count,
    t.first_frame_id,
    t.last_frame_id
FROM vehicle_tracks t
LEFT JOIN vehicle_reid_descriptors d
    ON t.track_id = d.track_id
WHERE t.run_id = 'PASTE-RUN-UUID-HERE'
  AND d.track_id IS NULL
ORDER BY t.published_track_id;
```

### Inspect identity statuses and candidate similarities

```sql
SELECT
    t.run_id,
    t.published_track_id,
    t.vehicle_type,
    i.match_status,
    i.persistent_vehicle_id,
    i.candidate_vehicle_id,
    i.candidate_similarity
FROM vehicle_tracks t
LEFT JOIN vehicle_track_identities i
    ON t.track_id = i.track_id
ORDER BY t.run_id, t.published_track_id;
```

### Check Docker and PostgreSQL port

```powershell
docker ps
Test-NetConnection localhost -Port 5432
```

## Interpreting missing descriptors

A track without a descriptor is still a tracked vehicle. It means that the ReID collector did not produce a descriptor that passed its collection and validation rules, or that no descriptor was persisted for that track.

The collector's minimum sample count, confidence threshold, and bounding-box area threshold are possible reasons. The current database does not record a detailed rejection reason for each missing descriptor, so the exact cause must be investigated from the track's observations and processing logs. Do not lower all thresholds without checking the cause; low-quality descriptors can increase false candidate matches.

## Project objective

The project combines vehicle detection, within-video multi-object tracking, number-plate localization and recognition, vehicle appearance descriptors, cross-run ReID candidate retrieval, PostgreSQL persistence, API services, and an interactive dashboard into one traffic surveillance application.

The current implementation demonstrates the integrated workflow and benchmarked component behavior. Reliable OCR-based identification and confirmed cross-camera identity performance still require further validation and calibration.
