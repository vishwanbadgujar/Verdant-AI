"""SQLite persistence repository for VERDANT AI recovery journeys.

Uses standard-library ``sqlite3`` with foreign keys, WAL mode, busy_timeout,
strict OOD/diagnosis/healthy-baseline CHECK constraints, ``BEGIN IMMEDIATE``
write transactions, plant-ownership and plant-to-journey consistency checks,
and transactional idempotency records.
"""

from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sqlite3
from typing import Any, Final, Iterator
import uuid

from app.services.image_storage_service import DEFAULT_RUNTIME_DIR

DEFAULT_DB_PATH: Final[Path] = DEFAULT_RUNTIME_DIR / "verdant.db"
DEFAULT_OWNER_ID: Final[str] = "local-default"

SCHEMA_SQL: Final[str] = """
CREATE TABLE IF NOT EXISTS plants (
  id              TEXT PRIMARY KEY,
  owner_id        TEXT NOT NULL DEFAULT 'local-default',
  name            TEXT NOT NULL CHECK (length(trim(name)) > 0),
  species         TEXT,
  location        TEXT,
  notes           TEXT NOT NULL DEFAULT '',
  cover_scan_id   TEXT REFERENCES scans(id) ON DELETE SET NULL,
  last_scanned_at TEXT,
  created_at      TEXT NOT NULL,
  updated_at      TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_plants_owner_created ON plants(owner_id, created_at DESC);

CREATE TABLE IF NOT EXISTS scans (
  id                          TEXT PRIMARY KEY,
  owner_id                    TEXT NOT NULL DEFAULT 'local-default',
  plant_id                    TEXT REFERENCES plants(id) ON DELETE SET NULL,
  image_rel_path              TEXT NOT NULL UNIQUE,
  image_sha256                TEXT NOT NULL,
  image_mime_type             TEXT NOT NULL CHECK (image_mime_type IN ('image/jpeg','image/png','image/webp')),
  image_size_bytes            INTEGER NOT NULL CHECK (image_size_bytes > 0),
  image_width                 INTEGER NOT NULL CHECK (image_width > 0),
  image_height                INTEGER NOT NULL CHECK (image_height > 0),
  prediction_status           TEXT NOT NULL CHECK (prediction_status IN ('above_threshold','uncertain')),
  diagnosis_available         INTEGER NOT NULL CHECK (diagnosis_available IN (0,1)),
  predicted_class             TEXT,
  plant_name                  TEXT,
  disease_name                TEXT,
  is_healthy                  INTEGER CHECK (is_healthy IN (0,1) OR is_healthy IS NULL),
  confidence_percent          REAL,
  top_k_json                  TEXT NOT NULL DEFAULT '[]',
  uncertainty_json            TEXT NOT NULL,
  ood_available               INTEGER NOT NULL CHECK (ood_available IN (0,1)),
  ood_status                  TEXT NOT NULL CHECK (ood_status IN ('in_distribution','unavailable')),
  ood_is_ood                  INTEGER CHECK (ood_is_ood = 0 OR ood_is_ood IS NULL),
  ood_score                   REAL,
  ood_threshold               REAL,
  ood_method                  TEXT,
  ood_operating_point         TEXT,
  care_guidance_available     INTEGER NOT NULL CHECK (care_guidance_available IN (0,1)),
  care_guidance_status        TEXT NOT NULL,
  care_guidance_reason        TEXT,
  care_guidance_kb_version    TEXT,
  visual_metrics_json         TEXT NOT NULL,
  visual_metrics_version      TEXT NOT NULL,
  image_quality_json          TEXT NOT NULL,
  model_arch                  TEXT NOT NULL,
  model_num_classes           INTEGER NOT NULL,
  model_device                TEXT NOT NULL,
  inference_time_ms           REAL NOT NULL,
  analysis_json               TEXT,
  captured_at                 TEXT NOT NULL,
  created_at                  TEXT NOT NULL,
  CHECK (
    (ood_available = 1 AND ood_status = 'in_distribution' AND ood_is_ood = 0 AND ood_score IS NOT NULL AND ood_threshold IS NOT NULL)
    OR
    (ood_available = 0 AND ood_status = 'unavailable' AND ood_is_ood IS NULL AND ood_score IS NULL AND ood_threshold IS NULL)
  ),
  CHECK (
    (prediction_status = 'above_threshold' AND diagnosis_available = 1 AND predicted_class IS NOT NULL AND plant_name IS NOT NULL AND disease_name IS NOT NULL)
    OR
    (prediction_status = 'uncertain')
  )
);
CREATE INDEX IF NOT EXISTS idx_scans_owner_created ON scans(owner_id, created_at DESC);
CREATE INDEX IF NOT EXISTS idx_scans_plant_created ON scans(plant_id, created_at DESC);
CREATE INDEX IF NOT EXISTS idx_scans_sha256 ON scans(owner_id, image_sha256);

CREATE TABLE IF NOT EXISTS recovery_journeys (
  id                     TEXT PRIMARY KEY,
  owner_id               TEXT NOT NULL DEFAULT 'local-default',
  plant_id               TEXT NOT NULL REFERENCES plants(id) ON DELETE CASCADE,
  baseline_scan_id       TEXT NOT NULL REFERENCES scans(id) ON DELETE RESTRICT,
  baseline_crop          TEXT NOT NULL CHECK (baseline_crop IN ('Tomato','Potato','Bell Pepper')),
  baseline_class         TEXT NOT NULL CHECK (NOT lower(baseline_class) LIKE '%___healthy'),
  baseline_disease       TEXT NOT NULL,
  status                 TEXT NOT NULL CHECK (status IN ('active','completed')) DEFAULT 'active',
  latest_status          TEXT NOT NULL DEFAULT 'baseline_only',
  latest_comparison_json TEXT,
  started_at             TEXT NOT NULL,
  completed_at           TEXT,
  updated_at             TEXT NOT NULL,
  CHECK (
    (status = 'active' AND completed_at IS NULL)
    OR
    (status = 'completed' AND completed_at IS NOT NULL)
  )
);
CREATE INDEX IF NOT EXISTS idx_journeys_owner_status ON recovery_journeys(owner_id, status, updated_at DESC);
CREATE INDEX IF NOT EXISTS idx_journeys_plant ON recovery_journeys(plant_id, started_at DESC);

CREATE TABLE IF NOT EXISTS journey_observations (
  id                          TEXT PRIMARY KEY,
  journey_id                  TEXT NOT NULL REFERENCES recovery_journeys(id) ON DELETE CASCADE,
  scan_id                     TEXT NOT NULL UNIQUE REFERENCES scans(id) ON DELETE RESTRICT,
  role                        TEXT NOT NULL CHECK (role IN ('baseline','follow_up')),
  eligibility_status          TEXT NOT NULL CHECK (
                                eligibility_status IN (
                                  'eligible',
                                  'unverified_uncertain',
                                  'unverified_ood_unavailable'
                                )
                              ),
  note                        TEXT NOT NULL DEFAULT '',
  idempotency_key             TEXT,
  comparison_vs_baseline_json TEXT NOT NULL,
  comparison_vs_previous_json TEXT,
  observed_at                 TEXT NOT NULL,
  created_at                  TEXT NOT NULL,
  UNIQUE(journey_id, idempotency_key),
  CHECK ((role = 'baseline' AND eligibility_status = 'eligible') OR role = 'follow_up')
);
CREATE INDEX IF NOT EXISTS idx_obs_journey_time ON journey_observations(journey_id, observed_at ASC);

CREATE TABLE IF NOT EXISTS care_notes (
  id          TEXT PRIMARY KEY,
  owner_id    TEXT NOT NULL DEFAULT 'local-default',
  journey_id  TEXT NOT NULL REFERENCES recovery_journeys(id) ON DELETE CASCADE,
  note        TEXT NOT NULL CHECK (length(trim(note)) > 0),
  created_at  TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_notes_journey_time ON care_notes(journey_id, created_at ASC);

CREATE TABLE IF NOT EXISTS idempotency_records (
  owner_id        TEXT NOT NULL,
  endpoint_scope  TEXT NOT NULL,
  idempotency_key TEXT NOT NULL,
  request_sha256  TEXT NOT NULL,
  http_status     INTEGER NOT NULL,
  response_json   TEXT NOT NULL,
  created_at      TEXT NOT NULL,
  PRIMARY KEY (owner_id, endpoint_scope, idempotency_key)
);

CREATE TABLE IF NOT EXISTS users (
  id            TEXT PRIMARY KEY,
  email         TEXT NOT NULL,
  name          TEXT NOT NULL,
  picture       TEXT,
  created_at    TEXT NOT NULL,
  last_login_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS sessions (
  token_hash TEXT PRIMARY KEY,
  user_id    TEXT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
  expires_at TEXT NOT NULL,
  created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_sessions_user ON sessions(user_id);
CREATE INDEX IF NOT EXISTS idx_sessions_expires ON sessions(expires_at);
"""


class RepositoryError(RuntimeError):
    """Base error for recovery persistence failures."""


class NotFoundError(RepositoryError):
    """Raised when a requested resource does not exist for the owner."""


class ConflictError(RepositoryError):
    """Raised on duplicate image submission, idempotency conflict, or invalid state."""


class ConsistencyError(RepositoryError):
    """Raised on plant/journey ownership or eligibility consistency violations."""


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _row_to_plant(row: sqlite3.Row) -> dict[str, Any]:
    return {
        "id": row["id"],
        "name": row["name"],
        "species": row["species"],
        "location": row["location"],
        "notes": row["notes"],
        "cover_scan_id": row["cover_scan_id"],
        "cover_image_url": (
            f"/api/recovery/images/{row['cover_scan_id']}" if row["cover_scan_id"] else None
        ),
        "last_scanned_at": row["last_scanned_at"],
        "created_at": row["created_at"],
        "updated_at": row["updated_at"],
    }


def _row_to_scan_public(row: sqlite3.Row) -> dict[str, Any]:
    """Serialize scan row without exposing internal filesystem paths."""
    return {
        "id": row["id"],
        "plant_id": row["plant_id"],
        "image_url": f"/api/recovery/images/{row['id']}",
        "image_mime_type": row["image_mime_type"],
        "image_size_bytes": row["image_size_bytes"],
        "image_width": row["image_width"],
        "image_height": row["image_height"],
        "image_sha256": row["image_sha256"],
        "prediction_status": row["prediction_status"],
        "diagnosis_available": bool(row["diagnosis_available"]),
        "predicted_class": row["predicted_class"],
        "plant_name": row["plant_name"],
        "disease_name": row["disease_name"],
        "is_healthy": None if row["is_healthy"] is None else bool(row["is_healthy"]),
        "confidence_percent": row["confidence_percent"],
        "top_k": json.loads(row["top_k_json"]),
        "uncertainty": json.loads(row["uncertainty_json"]),
        "ood": {
            "available": bool(row["ood_available"]),
            "status": row["ood_status"],
            "is_ood": None if row["ood_is_ood"] is None else bool(row["ood_is_ood"]),
            "score": row["ood_score"],
            "threshold": row["ood_threshold"],
            "method": row["ood_method"],
            "calibration_operating_point": row["ood_operating_point"],
        },
        "care_guidance_summary": {
            "available": bool(row["care_guidance_available"]),
            "status": row["care_guidance_status"],
            "reason": row["care_guidance_reason"],
            "kb_version": row["care_guidance_kb_version"],
        },
        "visual_metrics": json.loads(row["visual_metrics_json"]),
        "visual_metrics_version": row["visual_metrics_version"],
        "image_quality": json.loads(row["image_quality_json"]),
        "model": {
            "arch": row["model_arch"],
            "num_classes": row["model_num_classes"],
            "device": row["model_device"],
        },
        "inference_time_ms": row["inference_time_ms"],
        "analysis": (
            json.loads(row["analysis_json"])
            if "analysis_json" in row.keys() and row["analysis_json"] is not None
            else None
        ),
        "captured_at": row["captured_at"],
        "created_at": row["created_at"],
    }


def _row_to_journey(row: sqlite3.Row) -> dict[str, Any]:
    return {
        "id": row["id"],
        "plant_id": row["plant_id"],
        "baseline_scan_id": row["baseline_scan_id"],
        "baseline_crop": row["baseline_crop"],
        "baseline_class": row["baseline_class"],
        "baseline_disease": row["baseline_disease"],
        "status": row["status"],
        "latest_status": row["latest_status"],
        "latest_comparison": (
            json.loads(row["latest_comparison_json"])
            if row["latest_comparison_json"] is not None
            else None
        ),
        "started_at": row["started_at"],
        "completed_at": row["completed_at"],
        "updated_at": row["updated_at"],
    }


def _row_to_observation(row: sqlite3.Row) -> dict[str, Any]:
    return {
        "id": row["id"],
        "journey_id": row["journey_id"],
        "scan_id": row["scan_id"],
        "role": row["role"],
        "eligibility_status": row["eligibility_status"],
        "note": row["note"],
        "comparison_vs_baseline": json.loads(row["comparison_vs_baseline_json"]),
        "comparison_vs_previous": (
            json.loads(row["comparison_vs_previous_json"])
            if row["comparison_vs_previous_json"] is not None
            else None
        ),
        "observed_at": row["observed_at"],
        "created_at": row["created_at"],
    }


def _row_to_note(row: sqlite3.Row) -> dict[str, Any]:
    return {
        "id": row["id"],
        "journey_id": row["journey_id"],
        "note": row["note"],
        "created_at": row["created_at"],
    }


class RecoveryRepository:
    """Thread-safe SQLite repository using connection-per-operation + WAL."""

    def __init__(self, db_path: Path | None = None) -> None:
        env_runtime = os.getenv("VERDANT_RUNTIME_DIR")
        if db_path is not None:
            self.db_path = Path(db_path)
        elif env_runtime:
            self.db_path = Path(env_runtime) / "verdant.db"
        else:
            self.db_path = DEFAULT_DB_PATH
        self.is_initialized: bool = False

    def _connect(self) -> sqlite3.Connection:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(
            str(self.db_path),
            timeout=5.0,
            isolation_level=None,  # Explicit BEGIN IMMEDIATE / COMMIT / ROLLBACK
            check_same_thread=False,
        )
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        conn.execute("PRAGMA journal_mode = WAL;")
        conn.execute("PRAGMA synchronous = NORMAL;")
        conn.execute("PRAGMA busy_timeout = 5000;")
        return conn

    @contextmanager
    def _write_tx(self) -> Iterator[sqlite3.Connection]:
        conn = self._connect()
        try:
            conn.execute("BEGIN IMMEDIATE;")
            yield conn
            conn.execute("COMMIT;")
        except Exception:
            try:
                conn.execute("ROLLBACK;")
            except sqlite3.Error:
                pass
            raise
        finally:
            conn.close()

    @contextmanager
    def _read_conn(self) -> Iterator[sqlite3.Connection]:
        conn = self._connect()
        try:
            yield conn
        finally:
            conn.close()

    def initialize(self) -> None:
        """Create schema, apply non-destructive additive columns, and verify integrity."""
        conn = self._connect()
        try:
            conn.executescript(SCHEMA_SQL)
            cols = {
                str(r["name"])
                for r in conn.execute("PRAGMA table_info(scans);").fetchall()
            }
            if "analysis_json" not in cols:
                conn.execute("ALTER TABLE scans ADD COLUMN analysis_json TEXT;")
            self.is_initialized = True
        finally:
            conn.close()

    def integrity_check(self) -> bool:
        """Run SQLite PRAGMA integrity_check."""
        with self._read_conn() as conn:
            row = conn.execute("PRAGMA integrity_check;").fetchone()
            return bool(row and row[0] == "ok")

    def backup_to(self, destination_path: Path) -> None:
        """Perform a WAL-safe online backup to ``destination_path``."""
        destination_path.parent.mkdir(parents=True, exist_ok=True)
        src = self._connect()
        dst = sqlite3.connect(str(destination_path))
        try:
            src.backup(dst)
        finally:
            dst.close()
            src.close()

    def get_all_referenced_image_paths(self) -> set[str]:
        with self._read_conn() as conn:
            rows = conn.execute("SELECT image_rel_path FROM scans;").fetchall()
            return {str(r["image_rel_path"]) for r in rows}

    # --- Idempotency helpers ---

    def lookup_idempotency(
        self,
        owner_id: str,
        endpoint_scope: str,
        idempotency_key: str,
        request_sha256: str,
    ) -> tuple[int, dict[str, Any]] | None:
        """Return ``(http_status, response_dict)`` if matching replay exists; raise 409 on conflict."""
        with self._read_conn() as conn:
            row = conn.execute(
                """
                SELECT request_sha256, http_status, response_json
                FROM idempotency_records
                WHERE owner_id = ? AND endpoint_scope = ? AND idempotency_key = ?;
                """,
                (owner_id, endpoint_scope, idempotency_key),
            ).fetchone()
            if row is None:
                return None
            if row["request_sha256"] != request_sha256:
                raise ConflictError(
                    "Idempotency-Key was already used with a different request payload."
                )
            return int(row["http_status"]), json.loads(row["response_json"])

    def _insert_idempotency_tx(
        self,
        conn: sqlite3.Connection,
        owner_id: str,
        endpoint_scope: str,
        idempotency_key: str,
        request_sha256: str,
        http_status: int,
        response_payload: dict[str, Any],
    ) -> None:
        conn.execute(
            """
            INSERT INTO idempotency_records
              (owner_id, endpoint_scope, idempotency_key, request_sha256, http_status, response_json, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?);
            """,
            (
                owner_id,
                endpoint_scope,
                idempotency_key,
                request_sha256,
                http_status,
                json.dumps(response_payload),
                utc_now_iso(),
            ),
        )

    # --- Plants CRUD ---

    def create_plant(
        self,
        *,
        name: str,
        species: str | None = None,
        location: str | None = None,
        notes: str = "",
        owner_id: str = DEFAULT_OWNER_ID,
    ) -> dict[str, Any]:
        cleaned_name = (name or "").strip()
        if not cleaned_name:
            raise ConsistencyError("Plant name must not be empty.")
        plant_id = uuid.uuid4().hex
        now = utc_now_iso()
        with self._write_tx() as conn:
            conn.execute(
                """
                INSERT INTO plants (id, owner_id, name, species, location, notes, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?);
                """,
                (
                    plant_id,
                    owner_id,
                    cleaned_name,
                    species.strip() if isinstance(species, str) and species.strip() else None,
                    location.strip() if isinstance(location, str) and location.strip() else None,
                    notes.strip() if isinstance(notes, str) else "",
                    now,
                    now,
                ),
            )
            row = conn.execute("SELECT * FROM plants WHERE id = ?;", (plant_id,)).fetchone()
            return _row_to_plant(row)

    def list_plants(
        self,
        *,
        owner_id: str = DEFAULT_OWNER_ID,
        limit: int = 50,
        offset: int = 0,
    ) -> list[dict[str, Any]]:
        with self._read_conn() as conn:
            rows = conn.execute(
                """
                SELECT * FROM plants
                WHERE owner_id = ?
                ORDER BY created_at DESC
                LIMIT ? OFFSET ?;
                """,
                (owner_id, limit, offset),
            ).fetchall()
            return [_row_to_plant(r) for r in rows]

    def get_plant_detail(
        self,
        plant_id: str,
        *,
        owner_id: str = DEFAULT_OWNER_ID,
    ) -> dict[str, Any]:
        with self._read_conn() as conn:
            p_row = conn.execute(
                "SELECT * FROM plants WHERE id = ? AND owner_id = ?;",
                (plant_id, owner_id),
            ).fetchone()
            if p_row is None:
                raise NotFoundError("Plant not found.")
            scans = conn.execute(
                "SELECT * FROM scans WHERE plant_id = ? AND owner_id = ? ORDER BY created_at DESC;",
                (plant_id, owner_id),
            ).fetchall()
            journeys = conn.execute(
                "SELECT * FROM recovery_journeys WHERE plant_id = ? AND owner_id = ? ORDER BY started_at DESC;",
                (plant_id, owner_id),
            ).fetchall()
            return {
                "plant": _row_to_plant(p_row),
                "scans": [_row_to_scan_public(s) for s in scans],
                "journeys": [_row_to_journey(j) for j in journeys],
            }

    def update_plant(
        self,
        plant_id: str,
        *,
        updates: dict[str, Any],
        owner_id: str = DEFAULT_OWNER_ID,
    ) -> dict[str, Any]:
        allowed = {"name", "species", "location", "notes"}
        fields: list[str] = []
        params: list[Any] = []
        for k, v in updates.items():
            if k not in allowed:
                continue
            if k == "name":
                if not isinstance(v, str) or not v.strip():
                    raise ConsistencyError("Plant name must not be empty.")
                v = v.strip()
            elif k in {"species", "location"}:
                v = v.strip() if isinstance(v, str) and v.strip() else None
            elif k == "notes":
                v = v.strip() if isinstance(v, str) else ""
            fields.append(f"{k} = ?")
            params.append(v)

        with self._write_tx() as conn:
            existing = conn.execute(
                "SELECT id FROM plants WHERE id = ? AND owner_id = ?;",
                (plant_id, owner_id),
            ).fetchone()
            if existing is None:
                raise NotFoundError("Plant not found.")
            if fields:
                fields.append("updated_at = ?")
                params.append(utc_now_iso())
                params.extend([plant_id, owner_id])
                conn.execute(
                    f"UPDATE plants SET {', '.join(fields)} WHERE id = ? AND owner_id = ?;",
                    params,
                )
            row = conn.execute(
                "SELECT * FROM plants WHERE id = ? AND owner_id = ?;",
                (plant_id, owner_id),
            ).fetchone()
            return _row_to_plant(row)

    def delete_plant(
        self,
        plant_id: str,
        *,
        owner_id: str = DEFAULT_OWNER_ID,
    ) -> dict[str, Any]:
        """Delete plant, cascading journeys & care notes while retaining scans (plant_id=NULL)."""
        with self._write_tx() as conn:
            existing = conn.execute(
                "SELECT id FROM plants WHERE id = ? AND owner_id = ?;",
                (plant_id, owner_id),
            ).fetchone()
            if existing is None:
                raise NotFoundError("Plant not found.")
            retained_scans = int(
                conn.execute(
                    "SELECT COUNT(*) FROM scans WHERE plant_id = ? AND owner_id = ?;",
                    (plant_id, owner_id),
                ).fetchone()[0]
            )
            removed_journeys = int(
                conn.execute(
                    "SELECT COUNT(*) FROM recovery_journeys WHERE plant_id = ? AND owner_id = ?;",
                    (plant_id, owner_id),
                ).fetchone()[0]
            )
            conn.execute("DELETE FROM plants WHERE id = ? AND owner_id = ?;", (plant_id, owner_id))
            return {
                "deleted": True,
                "plant_id": plant_id,
                "retained_scans": retained_scans,
                "removed_journeys": removed_journeys,
            }

    # --- Scans & Image lookup ---

    def get_scan_image_record(
        self,
        scan_id: str,
        *,
        owner_id: str = DEFAULT_OWNER_ID,
    ) -> tuple[str, str]:
        """Return ``(image_rel_path, image_mime_type)`` for safe streaming."""
        with self._read_conn() as conn:
            row = conn.execute(
                "SELECT image_rel_path, image_mime_type FROM scans WHERE id = ? AND owner_id = ?;",
                (scan_id, owner_id),
            ).fetchone()
            if row is None:
                raise NotFoundError("Scan image not found.")
            return str(row["image_rel_path"]), str(row["image_mime_type"])

    def list_scans(
        self,
        *,
        owner_id: str = DEFAULT_OWNER_ID,
        limit: int = 50,
        offset: int = 0,
    ) -> tuple[list[dict[str, Any]], int]:
        """Return paginated scans owned strictly by ``owner_id`` plus total count."""
        with self._read_conn() as conn:
            total = int(
                conn.execute(
                    "SELECT COUNT(*) FROM scans WHERE owner_id = ?;",
                    (owner_id,),
                ).fetchone()[0]
            )
            rows = conn.execute(
                """
                SELECT s.*, p.name AS linked_plant_name
                FROM scans s
                LEFT JOIN plants p ON p.id = s.plant_id AND p.owner_id = s.owner_id
                WHERE s.owner_id = ?
                ORDER BY s.captured_at DESC, s.created_at DESC
                LIMIT ? OFFSET ?;
                """,
                (owner_id, limit, offset),
            ).fetchall()
            results: list[dict[str, Any]] = []
            for r in rows:
                item = _row_to_scan_public(r)
                item["linked_plant_name"] = r["linked_plant_name"]
                results.append(item)
            return results, total

    def _insert_scan_tx(self, conn: sqlite3.Connection, scan_data: dict[str, Any]) -> dict[str, Any]:
        scan_id = scan_data["id"]
        conn.execute(
            """
            INSERT INTO scans (
              id, owner_id, plant_id, image_rel_path, image_sha256, image_mime_type,
              image_size_bytes, image_width, image_height,
              prediction_status, diagnosis_available, predicted_class, plant_name, disease_name,
              is_healthy, confidence_percent, top_k_json, uncertainty_json,
              ood_available, ood_status, ood_is_ood, ood_score, ood_threshold,
              ood_method, ood_operating_point,
              care_guidance_available, care_guidance_status, care_guidance_reason,
              care_guidance_kb_version,
              visual_metrics_json, visual_metrics_version, image_quality_json,
              model_arch, model_num_classes, model_device, inference_time_ms,
              analysis_json, captured_at, created_at
            ) VALUES (
              ?, ?, ?, ?, ?, ?,
              ?, ?, ?,
              ?, ?, ?, ?, ?,
              ?, ?, ?, ?,
              ?, ?, ?, ?, ?,
              ?, ?,
              ?, ?, ?,
              ?,
              ?, ?, ?,
              ?, ?, ?, ?,
              ?, ?, ?
            );
            """,
            (
                scan_id,
                scan_data["owner_id"],
                scan_data["plant_id"],
                scan_data["image_rel_path"],
                scan_data["image_sha256"],
                scan_data["image_mime_type"],
                scan_data["image_size_bytes"],
                scan_data["image_width"],
                scan_data["image_height"],
                scan_data["prediction_status"],
                1 if scan_data["diagnosis_available"] else 0,
                scan_data["predicted_class"],
                scan_data["plant_name"],
                scan_data["disease_name"],
                None if scan_data["is_healthy"] is None else (1 if scan_data["is_healthy"] else 0),
                scan_data["confidence_percent"],
                json.dumps(scan_data["top_k"]),
                json.dumps(scan_data["uncertainty"]),
                1 if scan_data["ood_available"] else 0,
                scan_data["ood_status"],
                None if scan_data["ood_is_ood"] is None else (1 if scan_data["ood_is_ood"] else 0),
                scan_data["ood_score"],
                scan_data["ood_threshold"],
                scan_data["ood_method"],
                scan_data["ood_operating_point"],
                1 if scan_data["care_guidance_available"] else 0,
                scan_data["care_guidance_status"],
                scan_data["care_guidance_reason"],
                scan_data["care_guidance_kb_version"],
                json.dumps(scan_data["visual_metrics"]),
                scan_data["visual_metrics_version"],
                json.dumps(scan_data["image_quality"]),
                scan_data["model_arch"],
                scan_data["model_num_classes"],
                scan_data["model_device"],
                scan_data["inference_time_ms"],
                (
                    json.dumps(scan_data["analysis"])
                    if scan_data.get("analysis") is not None
                    else None
                ),
                scan_data["captured_at"],
                scan_data["created_at"],
            ),
        )
        row = conn.execute("SELECT * FROM scans WHERE id = ?;", (scan_id,)).fetchone()
        return _row_to_scan_public(row)

    # --- Journeys & Observations ---

    def create_journey_with_baseline(
        self,
        *,
        owner_id: str,
        plant_id: str,
        scan_data: dict[str, Any],
        comparison_dict: dict[str, Any],
        note: str = "",
        idempotency_scope: str | None = None,
        idempotency_key: str | None = None,
        request_sha256: str | None = None,
        response_extra: dict[str, Any] | None = None,
    ) -> tuple[dict[str, Any], bool]:
        """Atomically persist baseline scan, journey, baseline observation, and idempotency record.

        Returns ``(payload_dict, replayed_bool)``.
        """
        now = utc_now_iso()
        journey_id = uuid.uuid4().hex
        obs_id = uuid.uuid4().hex

        with self._write_tx() as conn:
            # Transactional idempotency check inside BEGIN IMMEDIATE prevents race duplicates.
            if idempotency_scope and idempotency_key and request_sha256:
                idem = conn.execute(
                    """
                    SELECT request_sha256, response_json
                    FROM idempotency_records
                    WHERE owner_id = ? AND endpoint_scope = ? AND idempotency_key = ?;
                    """,
                    (owner_id, idempotency_scope, idempotency_key),
                ).fetchone()
                if idem is not None:
                    if idem["request_sha256"] != request_sha256:
                        raise ConflictError(
                            "Idempotency-Key was already used with a different request payload."
                        )
                    return json.loads(idem["response_json"]), True

            plant = conn.execute(
                "SELECT id, cover_scan_id FROM plants WHERE id = ? AND owner_id = ?;",
                (plant_id, owner_id),
            ).fetchone()
            if plant is None:
                raise NotFoundError("Plant not found.")

            if scan_data["owner_id"] != owner_id or scan_data["plant_id"] != plant_id:
                raise ConsistencyError("Baseline scan ownership or plant_id mismatch.")

            # Independent repository-layer baseline eligibility assertions.
            predicted_class = scan_data.get("predicted_class")
            analysis = scan_data.get("analysis") if isinstance(scan_data.get("analysis"), dict) else None
            is_gemini_scan = (
                analysis is not None and analysis.get("provider") == "gemini_vision"
            )
            if is_gemini_scan:
                assert analysis is not None
                if (
                    analysis.get("is_plant_leaf") is not True
                    or analysis.get("image_quality_sufficient") is not True
                    or analysis.get("inconclusive") is True
                    or analysis.get("assessment_status") != "assessed"
                    or analysis.get("certainty") not in ("high", "medium")
                ):
                    raise ConsistencyError(
                        "Gemini baseline scan must be an adequate, conclusive plant leaf assessment."
                    )
            else:
                if (
                    scan_data.get("ood_available") is not True
                    or scan_data.get("ood_status") != "in_distribution"
                    or scan_data.get("ood_is_ood") is not False
                    or scan_data.get("ood_score") is None
                    or scan_data.get("ood_threshold") is None
                ):
                    raise ConsistencyError(
                        "Baseline scan must pass in-distribution OOD screening."
                    )
            if (
                scan_data.get("prediction_status") != "above_threshold"
                or scan_data.get("diagnosis_available") is not True
            ):
                raise ConsistencyError(
                    "Baseline scan must have an above_threshold diagnosis."
                )
            if (
                scan_data.get("is_healthy") is not False
                or not isinstance(predicted_class, str)
                or not predicted_class.strip()
                or predicted_class.lower().endswith("___healthy")
            ):
                raise ConsistencyError(
                    "Healthy predictions cannot be used as a disease-specific baseline."
                )

            scan_public = self._insert_scan_tx(conn, scan_data)

            conn.execute(
                """
                INSERT INTO recovery_journeys (
                  id, owner_id, plant_id, baseline_scan_id, baseline_crop,
                  baseline_class, baseline_disease, status, latest_status,
                  latest_comparison_json, started_at, completed_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, 'active', ?, ?, ?, NULL, ?);
                """,
                (
                    journey_id,
                    owner_id,
                    plant_id,
                    scan_data["id"],
                    scan_data["plant_name"],
                    scan_data["predicted_class"],
                    scan_data["disease_name"],
                    comparison_dict["status"],
                    json.dumps(comparison_dict),
                    scan_data["captured_at"],
                    now,
                ),
            )
            conn.execute(
                """
                INSERT INTO journey_observations (
                  id, journey_id, scan_id, role, eligibility_status, note,
                  idempotency_key, comparison_vs_baseline_json, comparison_vs_previous_json,
                  observed_at, created_at
                ) VALUES (?, ?, ?, 'baseline', 'eligible', ?, ?, ?, NULL, ?, ?);
                """,
                (
                    obs_id,
                    journey_id,
                    scan_data["id"],
                    note.strip() if isinstance(note, str) else "",
                    idempotency_key,
                    json.dumps(comparison_dict),
                    scan_data["captured_at"],
                    now,
                ),
            )
            cover_id = plant["cover_scan_id"] or scan_data["id"]
            conn.execute(
                """
                UPDATE plants
                SET cover_scan_id = ?, last_scanned_at = ?, updated_at = ?
                WHERE id = ? AND owner_id = ?;
                """,
                (cover_id, scan_data["captured_at"], now, plant_id, owner_id),
            )

            j_row = conn.execute("SELECT * FROM recovery_journeys WHERE id = ?;", (journey_id,)).fetchone()
            o_row = conn.execute("SELECT * FROM journey_observations WHERE id = ?;", (obs_id,)).fetchone()
            payload: dict[str, Any] = {
                "journey": _row_to_journey(j_row),
                "baseline_observation": _row_to_observation(o_row),
                "scan": scan_public,
                "comparison": comparison_dict,
                **(response_extra or {}),
            }
            if idempotency_scope and idempotency_key and request_sha256:
                self._insert_idempotency_tx(
                    conn,
                    owner_id,
                    idempotency_scope,
                    idempotency_key,
                    request_sha256,
                    201,
                    payload,
                )
            return payload, False

    def get_journey_context_for_followup(
        self,
        journey_id: str,
        *,
        owner_id: str = DEFAULT_OWNER_ID,
    ) -> dict[str, Any]:
        """Fetch journey + baseline scan + last eligible observation scan for comparison."""
        with self._read_conn() as conn:
            j_row = conn.execute(
                "SELECT * FROM recovery_journeys WHERE id = ? AND owner_id = ?;",
                (journey_id, owner_id),
            ).fetchone()
            if j_row is None:
                raise NotFoundError("Recovery journey not found.")
            b_scan = conn.execute(
                "SELECT * FROM scans WHERE id = ? AND owner_id = ?;",
                (j_row["baseline_scan_id"], owner_id),
            ).fetchone()
            prev_row = conn.execute(
                """
                SELECT s.* FROM journey_observations o
                JOIN scans s ON s.id = o.scan_id
                WHERE o.journey_id = ? AND o.eligibility_status = 'eligible'
                ORDER BY o.observed_at DESC, o.created_at DESC
                LIMIT 1;
                """,
                (journey_id,),
            ).fetchone()
            return {
                "journey": _row_to_journey(j_row),
                "baseline_scan": _row_to_scan_public(b_scan),
                "previous_eligible_scan": _row_to_scan_public(prev_row) if prev_row else None,
            }

    def add_followup_with_observation(
        self,
        *,
        owner_id: str,
        journey_id: str,
        scan_data: dict[str, Any],
        eligibility_status: str,
        comparison_vs_baseline: dict[str, Any],
        comparison_vs_previous: dict[str, Any] | None,
        note: str = "",
        idempotency_scope: str | None = None,
        idempotency_key: str | None = None,
        request_sha256: str | None = None,
        response_extra: dict[str, Any] | None = None,
    ) -> tuple[dict[str, Any], bool]:
        """Atomically persist follow-up scan, observation, and idempotency record.

        Enforces ownership, active status, plant-to-journey consistency, and
        duplicate image SHA-256 protection within a single ``BEGIN IMMEDIATE`` tx.
        """
        now = utc_now_iso()
        obs_id = uuid.uuid4().hex

        with self._write_tx() as conn:
            if idempotency_scope and idempotency_key and request_sha256:
                idem = conn.execute(
                    """
                    SELECT request_sha256, response_json
                    FROM idempotency_records
                    WHERE owner_id = ? AND endpoint_scope = ? AND idempotency_key = ?;
                    """,
                    (owner_id, idempotency_scope, idempotency_key),
                ).fetchone()
                if idem is not None:
                    if idem["request_sha256"] != request_sha256:
                        raise ConflictError(
                            "Idempotency-Key was already used with a different request payload."
                        )
                    return json.loads(idem["response_json"]), True

            j_row = conn.execute(
                "SELECT * FROM recovery_journeys WHERE id = ? AND owner_id = ?;",
                (journey_id, owner_id),
            ).fetchone()
            if j_row is None:
                raise NotFoundError("Recovery journey not found.")
            if j_row["status"] != "active":
                raise ConflictError("Cannot add follow-up observations to a completed journey.")

            # Enforce strict plant-to-journey observation consistency.
            if scan_data["owner_id"] != owner_id or scan_data["plant_id"] != j_row["plant_id"]:
                raise ConsistencyError("Follow-up scan plant_id does not match journey plant_id.")

            # Prevent accidental duplicate uploads of the exact same photo into this journey.
            dup = conn.execute(
                """
                SELECT o.id FROM journey_observations o
                JOIN scans s ON s.id = o.scan_id
                WHERE o.journey_id = ? AND s.image_sha256 = ?
                LIMIT 1;
                """,
                (journey_id, scan_data["image_sha256"]),
            ).fetchone()
            if dup is not None:
                raise ConflictError("This exact image was already recorded in this journey.")

            scan_public = self._insert_scan_tx(conn, scan_data)

            conn.execute(
                """
                INSERT INTO journey_observations (
                  id, journey_id, scan_id, role, eligibility_status, note,
                  idempotency_key, comparison_vs_baseline_json, comparison_vs_previous_json,
                  observed_at, created_at
                ) VALUES (?, ?, ?, 'follow_up', ?, ?, ?, ?, ?, ?, ?);
                """,
                (
                    obs_id,
                    journey_id,
                    scan_data["id"],
                    eligibility_status,
                    note.strip() if isinstance(note, str) else "",
                    idempotency_key,
                    json.dumps(comparison_vs_baseline),
                    json.dumps(comparison_vs_previous) if comparison_vs_previous is not None else None,
                    scan_data["captured_at"],
                    now,
                ),
            )
            # Never overwrite baseline_class, baseline_disease, or baseline_crop.
            conn.execute(
                """
                UPDATE recovery_journeys
                SET latest_status = ?, latest_comparison_json = ?, updated_at = ?
                WHERE id = ? AND owner_id = ?;
                """,
                (
                    comparison_vs_baseline["status"],
                    json.dumps(comparison_vs_baseline),
                    now,
                    journey_id,
                    owner_id,
                ),
            )
            conn.execute(
                """
                UPDATE plants SET last_scanned_at = ?, updated_at = ?
                WHERE id = ? AND owner_id = ?;
                """,
                (scan_data["captured_at"], now, j_row["plant_id"], owner_id),
            )

            j_updated = conn.execute(
                "SELECT * FROM recovery_journeys WHERE id = ?;", (journey_id,)
            ).fetchone()
            o_row = conn.execute(
                "SELECT * FROM journey_observations WHERE id = ?;", (obs_id,)
            ).fetchone()
            payload: dict[str, Any] = {
                "journey": _row_to_journey(j_updated),
                "observation": _row_to_observation(o_row),
                "scan": scan_public,
                "comparison_vs_baseline": comparison_vs_baseline,
                "comparison_vs_previous": comparison_vs_previous,
                **(response_extra or {}),
            }
            if idempotency_scope and idempotency_key and request_sha256:
                self._insert_idempotency_tx(
                    conn,
                    owner_id,
                    idempotency_scope,
                    idempotency_key,
                    request_sha256,
                    201,
                    payload,
                )
            return payload, False

    def list_journeys(
        self,
        *,
        owner_id: str = DEFAULT_OWNER_ID,
        plant_id: str | None = None,
        status: str | None = None,
    ) -> list[dict[str, Any]]:
        clauses = ["owner_id = ?"]
        params: list[Any] = [owner_id]
        if plant_id:
            clauses.append("plant_id = ?")
            params.append(plant_id)
        if status:
            if status not in {"active", "completed"}:
                raise ConsistencyError("Invalid journey status filter.")
            clauses.append("status = ?")
            params.append(status)
        with self._read_conn() as conn:
            rows = conn.execute(
                f"""
                SELECT * FROM recovery_journeys
                WHERE {' AND '.join(clauses)}
                ORDER BY updated_at DESC;
                """,
                params,
            ).fetchall()
            return [_row_to_journey(r) for r in rows]

    def get_journey_detail(
        self,
        journey_id: str,
        *,
        owner_id: str = DEFAULT_OWNER_ID,
    ) -> dict[str, Any]:
        with self._read_conn() as conn:
            j_row = conn.execute(
                "SELECT * FROM recovery_journeys WHERE id = ? AND owner_id = ?;",
                (journey_id, owner_id),
            ).fetchone()
            if j_row is None:
                raise NotFoundError("Recovery journey not found.")
            p_row = conn.execute(
                "SELECT * FROM plants WHERE id = ? AND owner_id = ?;",
                (j_row["plant_id"], owner_id),
            ).fetchone()
            obs_rows = conn.execute(
                """
                SELECT o.*, s.id AS s_id
                FROM journey_observations o
                JOIN scans s ON s.id = o.scan_id
                WHERE o.journey_id = ?
                ORDER BY o.observed_at ASC, o.created_at ASC;
                """,
                (journey_id,),
            ).fetchall()
            observations = []
            for o_row in obs_rows:
                s_row = conn.execute("SELECT * FROM scans WHERE id = ?;", (o_row["scan_id"],)).fetchone()
                obs_dict = _row_to_observation(o_row)
                obs_dict["scan"] = _row_to_scan_public(s_row)
                observations.append(obs_dict)
            note_rows = conn.execute(
                "SELECT * FROM care_notes WHERE journey_id = ? AND owner_id = ? ORDER BY created_at ASC;",
                (journey_id, owner_id),
            ).fetchall()
            journey = _row_to_journey(j_row)
            return {
                "journey": journey,
                "plant": _row_to_plant(p_row) if p_row else None,
                "observations": observations,
                "care_notes": [_row_to_note(n) for n in note_rows],
                "latest_comparison": journey["latest_comparison"],
            }

    def update_journey_status(
        self,
        journey_id: str,
        *,
        status: str,
        owner_id: str = DEFAULT_OWNER_ID,
    ) -> dict[str, Any]:
        if status not in {"active", "completed"}:
            raise ConsistencyError("Status must be 'active' or 'completed'.")
        now = utc_now_iso()
        completed_at = now if status == "completed" else None
        with self._write_tx() as conn:
            existing = conn.execute(
                "SELECT id FROM recovery_journeys WHERE id = ? AND owner_id = ?;",
                (journey_id, owner_id),
            ).fetchone()
            if existing is None:
                raise NotFoundError("Recovery journey not found.")
            conn.execute(
                """
                UPDATE recovery_journeys
                SET status = ?, completed_at = ?, updated_at = ?
                WHERE id = ? AND owner_id = ?;
                """,
                (status, completed_at, now, journey_id, owner_id),
            )
            row = conn.execute(
                "SELECT * FROM recovery_journeys WHERE id = ?;", (journey_id,)
            ).fetchone()
            return _row_to_journey(row)

    # --- Care notes ---

    def add_care_note(
        self,
        journey_id: str,
        *,
        note: str,
        owner_id: str = DEFAULT_OWNER_ID,
    ) -> dict[str, Any]:
        cleaned = (note or "").strip()
        if not cleaned:
            raise ConsistencyError("Care note must not be empty.")
        note_id = uuid.uuid4().hex
        now = utc_now_iso()
        with self._write_tx() as conn:
            j_row = conn.execute(
                "SELECT id FROM recovery_journeys WHERE id = ? AND owner_id = ?;",
                (journey_id, owner_id),
            ).fetchone()
            if j_row is None:
                raise NotFoundError("Recovery journey not found.")
            conn.execute(
                """
                INSERT INTO care_notes (id, owner_id, journey_id, note, created_at)
                VALUES (?, ?, ?, ?, ?);
                """,
                (note_id, owner_id, journey_id, cleaned, now),
            )
            row = conn.execute("SELECT * FROM care_notes WHERE id = ?;", (note_id,)).fetchone()
            return _row_to_note(row)

    def delete_care_note(
        self,
        journey_id: str,
        note_id: str,
        *,
        owner_id: str = DEFAULT_OWNER_ID,
    ) -> dict[str, Any]:
        with self._write_tx() as conn:
            row = conn.execute(
                "SELECT id FROM care_notes WHERE id = ? AND journey_id = ? AND owner_id = ?;",
                (note_id, journey_id, owner_id),
            ).fetchone()
            if row is None:
                raise NotFoundError("Care note not found.")
            conn.execute(
                "DELETE FROM care_notes WHERE id = ? AND journey_id = ? AND owner_id = ?;",
                (note_id, journey_id, owner_id),
            )
            return {"deleted": True, "note_id": note_id}

    # --- Users & Sessions (Google Sign-In) ---

    def upsert_google_user(
        self,
        *,
        user_id: str,
        email: str,
        name: str,
        picture: str | None = None,
    ) -> dict[str, Any]:
        now = utc_now_iso()
        with self._write_tx() as conn:
            conn.execute(
                """
                INSERT INTO users (id, email, name, picture, created_at, last_login_at)
                VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(id) DO UPDATE SET
                  email = excluded.email,
                  name = excluded.name,
                  picture = excluded.picture,
                  last_login_at = excluded.last_login_at;
                """,
                (user_id, email, name, picture, now, now),
            )
            row = conn.execute("SELECT id, email, name, picture FROM users WHERE id = ?;", (user_id,)).fetchone()
            return {
                "id": str(row["id"]),
                "email": str(row["email"]),
                "name": str(row["name"]),
                "picture": row["picture"],
            }

    def create_session(
        self,
        *,
        token_hash: str,
        user_id: str,
        expires_at: str,
    ) -> None:
        now = utc_now_iso()
        with self._write_tx() as conn:
            conn.execute(
                """
                INSERT INTO sessions (token_hash, user_id, expires_at, created_at)
                VALUES (?, ?, ?, ?);
                """,
                (token_hash, user_id, expires_at, now),
            )

    def get_user_by_session_hash(self, token_hash: str) -> dict[str, Any] | None:
        now = utc_now_iso()
        with self._read_conn() as conn:
            row = conn.execute(
                """
                SELECT u.id, u.email, u.name, u.picture, s.expires_at
                FROM sessions s
                JOIN users u ON u.id = s.user_id
                WHERE s.token_hash = ?;
                """,
                (token_hash,),
            ).fetchone()
            if row is None:
                return None
            if str(row["expires_at"]) <= now:
                return None
            return {
                "id": str(row["id"]),
                "email": str(row["email"]),
                "name": str(row["name"]),
                "picture": row["picture"],
            }

    def delete_session(self, token_hash: str) -> None:
        with self._write_tx() as conn:
            conn.execute("DELETE FROM sessions WHERE token_hash = ?;", (token_hash,))

    def prune_expired_sessions(self) -> None:
        now = utc_now_iso()
        with self._write_tx() as conn:
            conn.execute("DELETE FROM sessions WHERE expires_at <= ?;", (now,))
