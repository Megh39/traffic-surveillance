from __future__ import annotations

import base64
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
VIDEO_PROCESSOR = ROOT / "src/tvs/pipeline/video_processor.py"
REPOSITORY = ROOT / "src/tvs/db/repository.py"
SCHEMA = ROOT / "src/tvs/db/schema.sql"
API_MAIN = ROOT / "src/tvs/api/main.py"
DASHBOARD = ROOT / "dashboard/app.py"
ANPR_MODULE = ROOT / "src/tvs/perception/anpr.py"

API_ENDPOINT = base64.b64decode("QGFwcC5nZXQoIi9hbmFseXRpY3MvcGxhdGVzIikKZGVmIHBsYXRlcygKICAgIHJ1bl9pZDogT3B0aW9uYWxbVVVJRF0gPSBOb25lLAogICAgbGltaXQ6IGludCA9IFF1ZXJ5KGRlZmF1bHQ9NTAwLCBnZT0xLCBsZT01MDAwKSwKKToKICAgICIiIlJldHVybiB0aGUgaGlnaGVzdC12b3RlIE9DUiBzdHJpbmcgZm9yIGVhY2ggcHVibGlzaGVkIHZlaGljbGUgdHJhY2suIiIiCiAgICBhbmFseXRpY3MgPSBUcmFmZmljQW5hbHl0aWNzKCkKICAgIHRyeToKICAgICAgICBydW4gPSBfcmVzb2x2ZV9ydW4oYW5hbHl0aWNzLCBydW5faWQpCiAgICAgICAgd2l0aCBhbmFseXRpY3MuY29ubmVjdGlvbi5jdXJzb3Iocm93X2ZhY3Rvcnk9ZGljdF9yb3cpIGFzIGN1cnNvcjoKICAgICAgICAgICAgY3Vyc29yLmV4ZWN1dGUoCiAgICAgICAgICAgICAgICAiIiIKICAgICAgICAgICAgICAgIFdJVEggdm90ZXMgQVMgKAogICAgICAgICAgICAgICAgICAgIFNFTEVDVAogICAgICAgICAgICAgICAgICAgICAgICBwdWJsaXNoZWRfdHJhY2tfaWQsCiAgICAgICAgICAgICAgICAgICAgICAgIHBsYXRlX3RleHQsCiAgICAgICAgICAgICAgICAgICAgICAgIENPVU5UKCopIEFTIHJlYWRpbmdfY291bnQsCiAgICAgICAgICAgICAgICAgICAgICAgIEFWRyhvY3JfY29uZmlkZW5jZSkgQVMgbWVhbl9vY3JfY29uZmlkZW5jZSwKICAgICAgICAgICAgICAgICAgICAgICAgTUFYKG9jcl9jb25maWRlbmNlKSBBUyBtYXhfb2NyX2NvbmZpZGVuY2UsCiAgICAgICAgICAgICAgICAgICAgICAgIFJPV19OVU1CRVIoKSBPVkVSICgKICAgICAgICAgICAgICAgICAgICAgICAgICAgIFBBUlRJVElPTiBCWSBwdWJsaXNoZWRfdHJhY2tfaWQKICAgICAgICAgICAgICAgICAgICAgICAgICAgIE9SREVSIEJZIENPVU5UKCopIERFU0MsCiAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICBBVkcob2NyX2NvbmZpZGVuY2UpIERFU0MsCiAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICBNQVgob2NyX2NvbmZpZGVuY2UpIERFU0MKICAgICAgICAgICAgICAgICAgICAgICAgKSBBUyB2b3RlX3JhbmsKICAgICAgICAgICAgICAgICAgICBGUk9NIHBsYXRlX29ic2VydmF0aW9ucwogICAgICAgICAgICAgICAgICAgIFdIRVJFIHJ1bl9pZCA9ICVzCiAgICAgICAgICAgICAgICAgICAgICBBTkQgcHVibGlzaGVkX3RyYWNrX2lkIElTIE5PVCBOVUxMCiAgICAgICAgICAgICAgICAgICAgICBBTkQgcGxhdGVfdGV4dCA8PiAnJwogICAgICAgICAgICAgICAgICAgIEdST1VQIEJZIHB1Ymxpc2hlZF90cmFja19pZCwgcGxhdGVfdGV4dAogICAgICAgICAgICAgICAgKQogICAgICAgICAgICAgICAgU0VMRUNUCiAgICAgICAgICAgICAgICAgICAgdnQucHVibGlzaGVkX3RyYWNrX2lkLAogICAgICAgICAgICAgICAgICAgIHZ0LnZlaGljbGVfdHlwZSwKICAgICAgICAgICAgICAgICAgICB2b3Rlcy5wbGF0ZV90ZXh0LAogICAgICAgICAgICAgICAgICAgIHZvdGVzLnJlYWRpbmdfY291bnQsCiAgICAgICAgICAgICAgICAgICAgdm90ZXMubWVhbl9vY3JfY29uZmlkZW5jZSwKICAgICAgICAgICAgICAgICAgICB2b3Rlcy5tYXhfb2NyX2NvbmZpZGVuY2UKICAgICAgICAgICAgICAgIEZST00gdm90ZXMKICAgICAgICAgICAgICAgIEpPSU4gdmVoaWNsZV90cmFja3MgQVMgdnQKICAgICAgICAgICAgICAgICAgT04gdnQucnVuX2lkID0gJXMKICAgICAgICAgICAgICAgICBBTkQgdnQucHVibGlzaGVkX3RyYWNrX2lkID0gdm90ZXMucHVibGlzaGVkX3RyYWNrX2lkCiAgICAgICAgICAgICAgICBXSEVSRSB2b3Rlcy52b3RlX3JhbmsgPSAxCiAgICAgICAgICAgICAgICBPUkRFUiBCWSB2dC5wdWJsaXNoZWRfdHJhY2tfaWQKICAgICAgICAgICAgICAgIExJTUlUICVzCiAgICAgICAgICAgICAgICAiIiIsCiAgICAgICAgICAgICAgICAocnVuWyJydW5faWQiXSwgcnVuWyJydW5faWQiXSwgbGltaXQpLAogICAgICAgICAgICApCiAgICAgICAgICAgIHJlY29yZHMgPSBjdXJzb3IuZmV0Y2hhbGwoKQogICAgICAgIHJldHVybiBqc29uYWJsZV9lbmNvZGVyKHsKICAgICAgICAgICAgInJ1bl9pZCI6IHJ1blsicnVuX2lkIl0sCiAgICAgICAgICAgICJjb3VudCI6IGxlbihyZWNvcmRzKSwKICAgICAgICAgICAgImRhdGEiOiByZWNvcmRzLAogICAgICAgIH0pCiAgICBmaW5hbGx5OgogICAgICAgIGFuYWx5dGljcy5jbG9zZSgpCgoK").decode("utf-8")
DASHBOARD_TAB = base64.b64decode("IyAtLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0KIyBUQUIgNDogUExBVEUgUkVDT0dOSVRJT04KIyAtLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0KCndpdGggdGFiX3BsYXRlczoKICAgIHN0LnN1YmhlYWRlcigiQXV0b21hdGljIE51bWJlciBQbGF0ZSBSZWNvZ25pdGlvbiIpCiAgICBzdC53cml0ZSgKICAgICAgICAiVGhlIHRhYmxlIHNob3dzIHRoZSBtb3N0IGZyZXF1ZW50bHkgYWNjZXB0ZWQgT0NSIHN0cmluZyBwZXIgdmVoaWNsZSAiCiAgICAgICAgInRyYWNrLiBPQ1IgY29uZmlkZW5jZSBpcyBhIG1vZGVsIHNjb3JlLCBub3QgdmVyaWZpZWQgcGxhdGUgYWNjdXJhY3kuIgogICAgKQoKICAgIGlmIG5vdCBjb21wbGV0ZWRfcnVuczoKICAgICAgICBzdC5pbmZvKE5PX1JVTl9NRVNTQUdFKQogICAgZWxpZiBzZWxlY3RlZF9ydW5faWQgaXMgTm9uZToKICAgICAgICBzdC5pbmZvKCJTZWxlY3QgYSBjb21wbGV0ZWQgcHJvY2Vzc2luZyBydW4gaW4gdGhlIHNpZGViYXIuIikKICAgIGVsc2U6CiAgICAgICAgdHJ5OgogICAgICAgICAgICBwbGF0ZV9wYXlsb2FkID0gZmV0Y2hfYXBpKAogICAgICAgICAgICAgICAgIi9hbmFseXRpY3MvcGxhdGVzIiwKICAgICAgICAgICAgICAgIGFwaV91cmwsCiAgICAgICAgICAgICAgICBwYXJhbXM9eyJydW5faWQiOiBzdHIoc2VsZWN0ZWRfcnVuX2lkKX0sCiAgICAgICAgICAgICkKICAgICAgICAgICAgcGxhdGVfcmVjb3JkcyA9IHBsYXRlX3BheWxvYWQuZ2V0KCJkYXRhIiwgW10pCiAgICAgICAgICAgIHBsYXRlX2RmID0gcGQuRGF0YUZyYW1lKHBsYXRlX3JlY29yZHMpCiAgICAgICAgICAgIGlmIG5vdCBwbGF0ZV9kZi5lbXB0eToKICAgICAgICAgICAgICAgIGEsIGIgPSBzdC5jb2x1bW5zKDIpCiAgICAgICAgICAgICAgICBhLm1ldHJpYygiVHJhY2tzIHdpdGggT0NSIHJlYWRpbmdzIiwgZm10X2ludChsZW4ocGxhdGVfZGYpKSkKICAgICAgICAgICAgICAgIGIubWV0cmljKAogICAgICAgICAgICAgICAgICAgICJBY2NlcHRlZCBPQ1Igb2JzZXJ2YXRpb25zIiwKICAgICAgICAgICAgICAgICAgICBmbXRfaW50KHBsYXRlX2RmWyJyZWFkaW5nX2NvdW50Il0uc3VtKCkpLAogICAgICAgICAgICAgICAgKQogICAgICAgICAgICAgICAgc3QuZGF0YWZyYW1lKAogICAgICAgICAgICAgICAgICAgIHBsYXRlX2RmLAogICAgICAgICAgICAgICAgICAgIHVzZV9jb250YWluZXJfd2lkdGg9VHJ1ZSwKICAgICAgICAgICAgICAgICAgICBoaWRlX2luZGV4PVRydWUsCiAgICAgICAgICAgICAgICAgICAgaGVpZ2h0PTQ4MCwKICAgICAgICAgICAgICAgICkKICAgICAgICAgICAgICAgIHN0LmRvd25sb2FkX2J1dHRvbigKICAgICAgICAgICAgICAgICAgICAiRG93bmxvYWQgcGxhdGUgcmVzdWx0cyBhcyBDU1YiLAogICAgICAgICAgICAgICAgICAgIGRhdGE9cGxhdGVfZGYudG9fY3N2KGluZGV4PUZhbHNlKS5lbmNvZGUoInV0Zi04IiksCiAgICAgICAgICAgICAgICAgICAgZmlsZV9uYW1lPSJhbnByX3BsYXRlX3Jlc3VsdHMuY3N2IiwKICAgICAgICAgICAgICAgICAgICBtaW1lPSJ0ZXh0L2NzdiIsCiAgICAgICAgICAgICAgICApCiAgICAgICAgICAgIGVsc2U6CiAgICAgICAgICAgICAgICBzdC5pbmZvKCJObyBhY2NlcHRlZCBPQ1IgcmVhZGluZ3Mgd2VyZSBzdG9yZWQgZm9yIHRoaXMgcnVuLiIpCiAgICAgICAgZXhjZXB0IHJlcXVlc3RzLlJlcXVlc3RFeGNlcHRpb24gYXMgZXhjOgogICAgICAgICAgICBzdC53YXJuaW5nKAogICAgICAgICAgICAgICAgIlBsYXRlIHJlc3VsdHMgYXJlIHVuYXZhaWxhYmxlLiBBcHBseSB0aGUgQU5QUiBpbnRlZ3JhdGlvbiBhbmQgIgogICAgICAgICAgICAgICAgImluaXRpYWxpemUgdGhlIHBsYXRlX29ic2VydmF0aW9ucyBkYXRhYmFzZSB0YWJsZSBmaXJzdC4iCiAgICAgICAgICAgICkKICAgICAgICAgICAgc3QuY29kZShzdHIoZXhjKSkKCg==").decode("utf-8")

SCHEMA_SQL = """
-- ANPR: frame-level plate detections and sampled OCR observations.
CREATE TABLE IF NOT EXISTS plate_observations (
    plate_observation_id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    run_id UUID NOT NULL
        REFERENCES processing_runs(run_id) ON DELETE CASCADE,
    track_id BIGINT
        REFERENCES vehicle_tracks(track_id) ON DELETE SET NULL,
    published_track_id INTEGER,
    frame_id BIGINT NOT NULL,
    elapsed_seconds DOUBLE PRECISION NOT NULL,
    bbox_x DOUBLE PRECISION NOT NULL,
    bbox_y DOUBLE PRECISION NOT NULL,
    bbox_width DOUBLE PRECISION NOT NULL,
    bbox_height DOUBLE PRECISION NOT NULL,
    detector_confidence DOUBLE PRECISION NOT NULL,
    plate_text TEXT NOT NULL DEFAULT '',
    ocr_confidence DOUBLE PRECISION NOT NULL DEFAULT 0,
    ocr_performed BOOLEAN NOT NULL DEFAULT FALSE,
    created_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
    CHECK (frame_id >= 0),
    CHECK (elapsed_seconds >= 0),
    CHECK (bbox_width >= 0 AND bbox_height >= 0),
    CHECK (detector_confidence BETWEEN 0 AND 1),
    CHECK (ocr_confidence BETWEEN 0 AND 1),
    CHECK (published_track_id IS NULL OR published_track_id > 0)
);

CREATE INDEX IF NOT EXISTS idx_plate_observations_run
    ON plate_observations(run_id);
CREATE INDEX IF NOT EXISTS idx_plate_observations_track
    ON plate_observations(track_id);
CREATE INDEX IF NOT EXISTS idx_plate_observations_run_frame
    ON plate_observations(run_id, frame_id);
CREATE INDEX IF NOT EXISTS idx_plate_observations_text
    ON plate_observations(plate_text);
"""

REPOSITORY_METHOD = base64.b64decode("ICAgIGRlZiBzYXZlX3BsYXRlX29ic2VydmF0aW9uc19iYXRjaChzZWxmLCBydW5faWQ6IFVVSUQsIHBsYXRlX3Jvd3MpIC0+IGludDoKICAgICAgICAiIiJQZXJzaXN0IGZyYW1lLWxldmVsIEFOUFIgcmVzdWx0cywgcmVzb2x2aW5nIHB1Ymxpc2hlZCBJRHMgdG8gREIgSURzLiIiIgogICAgICAgIGlmIG5vdCBwbGF0ZV9yb3dzOgogICAgICAgICAgICByZXR1cm4gMAoKICAgICAgICBwdWJsaXNoZWRfaWRzID0gewogICAgICAgICAgICBpbnQocm93WyJwdWJsaXNoZWRfdHJhY2tfaWQiXSkKICAgICAgICAgICAgZm9yIHJvdyBpbiBwbGF0ZV9yb3dzCiAgICAgICAgICAgIGlmIHJvdy5nZXQoInB1Ymxpc2hlZF90cmFja19pZCIpIGlzIG5vdCBOb25lCiAgICAgICAgfQogICAgICAgIHRyYWNrX2lkcyA9IHt9CgogICAgICAgIHdpdGggc2VsZi5jb25uZWN0aW9uLnRyYW5zYWN0aW9uKCk6CiAgICAgICAgICAgIHdpdGggc2VsZi5jb25uZWN0aW9uLmN1cnNvcigpIGFzIGN1cnNvcjoKICAgICAgICAgICAgICAgIGlmIHB1Ymxpc2hlZF9pZHM6CiAgICAgICAgICAgICAgICAgICAgY3Vyc29yLmV4ZWN1dGUoCiAgICAgICAgICAgICAgICAgICAgICAgICIiIgogICAgICAgICAgICAgICAgICAgICAgICBTRUxFQ1QgcHVibGlzaGVkX3RyYWNrX2lkLCB0cmFja19pZAogICAgICAgICAgICAgICAgICAgICAgICBGUk9NIHZlaGljbGVfdHJhY2tzCiAgICAgICAgICAgICAgICAgICAgICAgIFdIRVJFIHJ1bl9pZCA9ICVzCiAgICAgICAgICAgICAgICAgICAgICAgICAgQU5EIHB1Ymxpc2hlZF90cmFja19pZCA9IEFOWSglcykKICAgICAgICAgICAgICAgICAgICAgICAgIiIiLAogICAgICAgICAgICAgICAgICAgICAgICAocnVuX2lkLCBsaXN0KHB1Ymxpc2hlZF9pZHMpKSwKICAgICAgICAgICAgICAgICAgICApCiAgICAgICAgICAgICAgICAgICAgdHJhY2tfaWRzID0gZGljdChjdXJzb3IuZmV0Y2hhbGwoKSkKCiAgICAgICAgICAgICAgICBwcmVwYXJlZCA9IFtdCiAgICAgICAgICAgICAgICBmb3Igcm93IGluIHBsYXRlX3Jvd3M6CiAgICAgICAgICAgICAgICAgICAgeCwgeSwgd2lkdGgsIGhlaWdodCA9IHJvd1siYmJveCJdCiAgICAgICAgICAgICAgICAgICAgcHVibGlzaGVkX2lkID0gcm93LmdldCgicHVibGlzaGVkX3RyYWNrX2lkIikKICAgICAgICAgICAgICAgICAgICBwcmVwYXJlZC5hcHBlbmQoKAogICAgICAgICAgICAgICAgICAgICAgICBydW5faWQsCiAgICAgICAgICAgICAgICAgICAgICAgIHRyYWNrX2lkcy5nZXQoaW50KHB1Ymxpc2hlZF9pZCkpIGlmIHB1Ymxpc2hlZF9pZCBpcyBub3QgTm9uZSBlbHNlIE5vbmUsCiAgICAgICAgICAgICAgICAgICAgICAgIGludChwdWJsaXNoZWRfaWQpIGlmIHB1Ymxpc2hlZF9pZCBpcyBub3QgTm9uZSBlbHNlIE5vbmUsCiAgICAgICAgICAgICAgICAgICAgICAgIGludChyb3dbImZyYW1lX2lkIl0pLAogICAgICAgICAgICAgICAgICAgICAgICBmbG9hdChyb3dbImVsYXBzZWRfc2Vjb25kcyJdKSwKICAgICAgICAgICAgICAgICAgICAgICAgZmxvYXQoeCksIGZsb2F0KHkpLCBmbG9hdCh3aWR0aCksIGZsb2F0KGhlaWdodCksCiAgICAgICAgICAgICAgICAgICAgICAgIGZsb2F0KHJvd1siZGV0ZWN0b3JfY29uZmlkZW5jZSJdKSwKICAgICAgICAgICAgICAgICAgICAgICAgc3RyKHJvdy5nZXQoInBsYXRlX3RleHQiKSBvciAiIiksCiAgICAgICAgICAgICAgICAgICAgICAgIGZsb2F0KHJvdy5nZXQoIm9jcl9jb25maWRlbmNlIikgb3IgMC4wKSwKICAgICAgICAgICAgICAgICAgICAgICAgYm9vbChyb3cuZ2V0KCJvY3JfcGVyZm9ybWVkIiwgRmFsc2UpKSwKICAgICAgICAgICAgICAgICAgICApKQoKICAgICAgICAgICAgICAgIGZvciBvZmZzZXQgaW4gcmFuZ2UoMCwgbGVuKHByZXBhcmVkKSwgNTAwKToKICAgICAgICAgICAgICAgICAgICBjaHVuayA9IHByZXBhcmVkW29mZnNldDpvZmZzZXQgKyA1MDBdCiAgICAgICAgICAgICAgICAgICAgc3FsID0gIiIiCiAgICAgICAgICAgICAgICAgICAgICAgIElOU0VSVCBJTlRPIHBsYXRlX29ic2VydmF0aW9ucyAoCiAgICAgICAgICAgICAgICAgICAgICAgICAgICBydW5faWQsIHRyYWNrX2lkLCBwdWJsaXNoZWRfdHJhY2tfaWQsCiAgICAgICAgICAgICAgICAgICAgICAgICAgICBmcmFtZV9pZCwgZWxhcHNlZF9zZWNvbmRzLAogICAgICAgICAgICAgICAgICAgICAgICAgICAgYmJveF94LCBiYm94X3ksIGJib3hfd2lkdGgsIGJib3hfaGVpZ2h0LAogICAgICAgICAgICAgICAgICAgICAgICAgICAgZGV0ZWN0b3JfY29uZmlkZW5jZSwgcGxhdGVfdGV4dCwKICAgICAgICAgICAgICAgICAgICAgICAgICAgIG9jcl9jb25maWRlbmNlLCBvY3JfcGVyZm9ybWVkCiAgICAgICAgICAgICAgICAgICAgICAgICkKICAgICAgICAgICAgICAgICAgICAgICAgVkFMVUVTCiAgICAgICAgICAgICAgICAgICAgIiIiICsgc2VsZi5fdmFsdWVzX3NxbChsZW4oY2h1bmspLCAxMykKICAgICAgICAgICAgICAgICAgICBwYXJhbXMgPSBbdmFsdWUgZm9yIHJvdyBpbiBjaHVuayBmb3IgdmFsdWUgaW4gcm93XQogICAgICAgICAgICAgICAgICAgIGN1cnNvci5leGVjdXRlKHNxbCwgcGFyYW1zKQoKICAgICAgICByZXR1cm4gbGVuKHByZXBhcmVkKQoK").decode("utf-8")

def main():
    if not ANPR_MODULE.is_file():
        raise FileNotFoundError(
            "Extract the integration ZIP at the repository root first; "
            "src/tvs/perception/anpr.py must be present."
        )
    if not all(path.is_file() for path in (VIDEO_PROCESSOR, REPOSITORY, SCHEMA)):
        raise FileNotFoundError("Run this script from the repository root after extracting the ZIP.")

    changes = []
    vp = VIDEO_PROCESSOR.read_text(encoding="utf-8-sig")
    if "from src.tvs.perception.anpr import ANPRProcessor" not in vp:
        shutil.copy2(VIDEO_PROCESSOR, VIDEO_PROCESSOR.with_suffix(".py.pre_anpr.bak"))
        anchors = [
            "from src.tvs.perception.tracker import Tracker, TrackerConfig\n",
            "    repository = TrafficRepository()\n",
            "    pending = []\n",
            '        "reid_persistence_seconds": 0.0,\n',
            "        nonlocal published_observations\n",
            "        pending.clear()\n",
            "            observations = tracker.update(detections, frame)\n",
            "            annotated_frame = renderer.render(frame, observations)\n",
            '            "reid": {\n',
        ]
        if not all(anchor in vp for anchor in anchors):
            raise RuntimeError("Pipeline source differs from the expected main branch; no patch was written.")
        vp = vp.replace(anchors[0], anchors[0] + "from src.tvs.perception.anpr import ANPRProcessor\n", 1)
        vp = vp.replace(anchors[1], anchors[1] + "    anpr = ANPRProcessor.from_environment()\n", 1)
        vp = vp.replace(anchors[2], anchors[2] + (
            "    pending_plate = []\n"
            "    total_plate_rows = 0\n"
            "    total_plate_detections = 0\n"
            "    total_accepted_ocr = 0\n"
            "    total_associated_plates = 0\n"
        ), 1)
        vp = vp.replace(anchors[3], anchors[3] + '        "anpr_seconds": 0.0,\n', 1)
        vp = vp.replace(anchors[4], "        nonlocal published_observations, total_plate_rows\n", 1)
        vp = vp.replace(anchors[5], (
            "        if pending_plate:\n"
            "            plate_started = time.perf_counter()\n"
            "            total_plate_rows += repository.save_plate_observations_batch(\n"
            "                run_id, pending_plate\n"
            "            )\n"
            "            stage_timings['database_seconds'] += (\n"
            "                time.perf_counter() - plate_started\n"
            "            )\n"
            "            pending_plate.clear()\n"
            "        pending.clear()\n"
        ), 1)
        vp = vp.replace(anchors[6], anchors[6] + (
            "            plate_annotations = []\n"
            "            if anpr is not None:\n"
            "                anpr_started = time.perf_counter()\n"
            "                plate_rows, plate_annotations, anpr_stats = anpr.process(\n"
            "                    frame, observations\n"
            "                )\n"
            "                pending_plate.extend(plate_rows)\n"
            "                total_plate_detections += anpr_stats['plate_detections']\n"
            "                total_accepted_ocr += anpr_stats['accepted_ocr_readings']\n"
            "                total_associated_plates += anpr_stats['associated_plate_detections']\n"
            "                stage_timings['anpr_seconds'] += (\n"
            "                    time.perf_counter() - anpr_started\n"
            "                )\n"
        ), 1)
        vp = vp.replace(anchors[7], anchors[7] + (
            "            if anpr is not None:\n"
            "                ANPRProcessor.draw_annotations(\n"
            "                    annotated_frame, plate_annotations\n"
            "                )\n"
        ), 1)
        vp = vp.replace(anchors[8], (
            '            "anpr": {\n'
            '                "enabled": anpr is not None,\n'
            '                "plate_observations_saved": total_plate_rows,\n'
            '                "plate_detections": total_plate_detections,\n'
            '                "accepted_ocr_readings": total_accepted_ocr,\n'
            '                "associated_plate_detections": total_associated_plates,\n'
            '            },\n'
        ) + anchors[8], 1)
        required = [
            "ANPRProcessor.from_environment()",
            "pending_plate.extend(plate_rows)",
            "ANPRProcessor.draw_annotations",
            '"plate_observations_saved": total_plate_rows',
            '"anpr_seconds": 0.0',
        ]
        if not all(token in vp for token in required):
            raise RuntimeError("Pipeline patch verification failed.")
        VIDEO_PROCESSOR.write_text(vp, encoding="utf-8")
        changes.append(str(VIDEO_PROCESSOR.relative_to(ROOT)))

    repo = REPOSITORY.read_text(encoding="utf-8-sig")
    if "def save_plate_observations_batch" not in repo:
        shutil.copy2(REPOSITORY, REPOSITORY.with_suffix(".py.pre_anpr.bak"))
        anchor = "    def save_observations(self, run_id: UUID, frame, observations) -> int:\n"
        if anchor not in repo:
            raise RuntimeError("Repository insertion point not found.")
        repo = repo.replace(anchor, REPOSITORY_METHOD + anchor, 1)
        REPOSITORY.write_text(repo, encoding="utf-8")
        changes.append(str(REPOSITORY.relative_to(ROOT)))


    api = API_MAIN.read_text(encoding="utf-8-sig")
    if '@app.get("/analytics/plates")' not in api:
        shutil.copy2(API_MAIN, API_MAIN.with_suffix(".py.pre_anpr.bak"))
        api_anchor = '@app.get("/analytics/runs")'
        if api_anchor not in api:
            raise RuntimeError("API insertion point not found.")
        api = api.replace(api_anchor, API_ENDPOINT + api_anchor, 1)
        API_MAIN.write_text(api, encoding="utf-8")
        changes.append(str(API_MAIN.relative_to(ROOT)))

    dashboard = DASHBOARD.read_text(encoding="utf-8-sig")
    if "with tab_plates:" not in dashboard:
        shutil.copy2(DASHBOARD, DASHBOARD.with_suffix(".py.pre_anpr.bak"))
        tabs_old = """tab_process, tab_analytics, tab_tracks, tab_reid, tab_history = st.tabs(
    ["Process video", "Analytics", "Vehicle tracks", "Vehicle Re-ID", "History"]
)"""
        tabs_new = """tab_process, tab_analytics, tab_tracks, tab_plates, tab_reid, tab_history = st.tabs(
    ["Process video", "Analytics", "Vehicle tracks", "Plate recognition", "Vehicle Re-ID", "History"]
)"""
        if tabs_old not in dashboard:
            raise RuntimeError("Dashboard tab declaration did not match expected main source.")
        dashboard = dashboard.replace(tabs_old, tabs_new, 1)
        tab_anchor = "# TAB 4: VEHICLE RE-IDENTIFICATION"
        if tab_anchor not in dashboard:
            raise RuntimeError("Dashboard plate tab insertion point not found.")
        dashboard = dashboard.replace(
            tab_anchor,
            "# TAB 5: VEHICLE RE-IDENTIFICATION",
            1,
        )
        dashboard = dashboard.replace(
            "# TAB 5: VEHICLE RE-IDENTIFICATION",
            DASHBOARD_TAB + "# TAB 5: VEHICLE RE-IDENTIFICATION",
            1,
        )
        dashboard = dashboard.replace("# TAB 5: HISTORY", "# TAB 6: HISTORY", 1)
        DASHBOARD.write_text(dashboard, encoding="utf-8")
        changes.append(str(DASHBOARD.relative_to(ROOT)))

    schema = SCHEMA.read_text(encoding="utf-8-sig")
    if "CREATE TABLE IF NOT EXISTS plate_observations" not in schema:
        shutil.copy2(SCHEMA, SCHEMA.with_suffix(".sql.pre_anpr.bak"))
        SCHEMA.write_text(schema.rstrip() + "\n" + SCHEMA_SQL, encoding="utf-8")
        changes.append(str(SCHEMA.relative_to(ROOT)))

    print("ANPR integration patch applied.")
    print("Modified:", ", ".join(changes) if changes else "already integrated")
    print("Next: execute src/tvs/db/schema.sql against PostgreSQL.")
    print("Disable ANPR temporarily with TVS_ANPR_ENABLED=0.")

if __name__ == "__main__":
    main()
