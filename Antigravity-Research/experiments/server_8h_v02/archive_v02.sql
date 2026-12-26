-- Server-8h v0.2 Coordinator Archive Schema.
-- Key upgrade over Codex archive.sql: replaces per-step `event` blob FKs (which create 600k+ tiny files
-- and fsync storms) with chunked Parquet `event_segment` blobs, and stores pre-training `graph_primitives`.
PRAGMA foreign_keys=ON;
PRAGMA journal_mode=WAL;
PRAGMA synchronous=FULL;

CREATE TABLE IF NOT EXISTS blob (
  sha256 TEXT PRIMARY KEY NOT NULL CHECK(length(sha256)=64),
  path TEXT NOT NULL UNIQUE,
  kind TEXT NOT NULL,
  nbytes INTEGER NOT NULL CHECK(nbytes>=0),
  verified_at TEXT NOT NULL,
  replica_uri TEXT,
  replica_verified_at TEXT
);

CREATE TABLE IF NOT EXISTS run (
  run_id TEXT PRIMARY KEY NOT NULL CHECK(length(run_id)=64),
  manifest TEXT NOT NULL REFERENCES blob(sha256),
  graph_primitives TEXT REFERENCES blob(sha256),
  status TEXT NOT NULL CHECK(status IN ('ready','leased','paused','sealed','failed','excluded')),
  lease_owner TEXT,
  lease_until TEXT,
  attempt INTEGER NOT NULL DEFAULT 0,
  created_at TEXT NOT NULL,
  reason TEXT,
  CHECK(status!='leased' OR (lease_owner IS NOT NULL AND lease_until IS NOT NULL))
);

CREATE TABLE IF NOT EXISTS slot (
  protocol TEXT NOT NULL,
  job TEXT NOT NULL,
  run_id TEXT NOT NULL REFERENCES run(run_id),
  PRIMARY KEY(protocol, job)
);

-- Chunked step telemetry stored as compressed Parquet segments (~256 steps or 2-min boundaries).
CREATE TABLE IF NOT EXISTS event_segment (
  run_id TEXT NOT NULL REFERENCES run(run_id),
  seg_idx INTEGER NOT NULL CHECK(seg_idx>=0),
  step_start INTEGER NOT NULL CHECK(step_start>=0),
  step_end INTEGER NOT NULL CHECK(step_end>=step_start),
  actual_f_end INTEGER NOT NULL CHECK(actual_f_end>=0),
  exposure_end INTEGER NOT NULL CHECK(exposure_end>=0),
  distinct_seen_end INTEGER NOT NULL CHECK(distinct_seen_end BETWEEN 0 AND exposure_end),
  parquet_blob TEXT NOT NULL REFERENCES blob(sha256),
  PRIMARY KEY(run_id, seg_idx)
);

CREATE TABLE IF NOT EXISTS snapshot (
  run_id TEXT NOT NULL REFERENCES run(run_id),
  step INTEGER NOT NULL CHECK(step>=0),
  actual_f INTEGER NOT NULL CHECK(actual_f>=0),
  weights_dtype TEXT NOT NULL CHECK(weights_dtype IN ('bf16','fp16','fp32','sklearn_pickle','sparse_ref')),
  weights TEXT NOT NULL REFERENCES blob(sha256),
  resume_bundle TEXT REFERENCES blob(sha256),
  reason TEXT NOT NULL,
  PRIMARY KEY(run_id, step)
);

CREATE TABLE IF NOT EXISTS evaluation (
  run_id TEXT NOT NULL,
  step INTEGER NOT NULL,
  evaluator TEXT NOT NULL REFERENCES blob(sha256),
  split TEXT NOT NULL,
  target_world TEXT NOT NULL,
  sample_outputs TEXT NOT NULL REFERENCES blob(sha256),
  metrics TEXT NOT NULL REFERENCES blob(sha256),
  eval_f INTEGER CHECK(eval_f>=0),
  PRIMARY KEY(run_id, step, evaluator, split, target_world),
  FOREIGN KEY(run_id, step) REFERENCES snapshot(run_id, step)
);

CREATE TABLE IF NOT EXISTS probe (
  run_id TEXT NOT NULL REFERENCES run(run_id),
  step INTEGER NOT NULL CHECK(step>=0),
  probe_id TEXT NOT NULL,
  content TEXT NOT NULL REFERENCES blob(sha256),
  PRIMARY KEY(run_id, step, probe_id)
);

CREATE TABLE IF NOT EXISTS audit (
  seq INTEGER PRIMARY KEY,
  run_id TEXT REFERENCES run(run_id),
  ts TEXT NOT NULL,
  kind TEXT NOT NULL,
  detail TEXT NOT NULL
);

CREATE TRIGGER IF NOT EXISTS immutable_sealed BEFORE UPDATE ON run
WHEN OLD.status='sealed' BEGIN
  SELECT RAISE(ABORT, 'run is sealed and immutable');
END;

CREATE TRIGGER IF NOT EXISTS monotone_event_segment BEFORE INSERT ON event_segment
WHEN EXISTS(
  SELECT 1 FROM event_segment WHERE run_id=NEW.run_id AND (
    seg_idx>=NEW.seg_idx OR step_end>=NEW.step_start OR
    actual_f_end>NEW.actual_f_end OR exposure_end>NEW.exposure_end OR
    distinct_seen_end>NEW.distinct_seen_end
  )
)
BEGIN
  SELECT RAISE(ABORT, 'nonmonotone or overlapping event_segment');
END;

CREATE TRIGGER IF NOT EXISTS checkpoint_required BEFORE UPDATE OF status ON run
WHEN NEW.status IN ('paused','sealed') AND NOT EXISTS(
  SELECT 1 FROM snapshot s
  WHERE s.run_id=NEW.run_id
    AND s.resume_bundle IS NOT NULL
    AND s.step >= COALESCE((SELECT MAX(step_end) FROM event_segment WHERE run_id=NEW.run_id), 0)
)
BEGIN
  SELECT RAISE(ABORT, 'missing resume bundle covering latest committed step');
END;
