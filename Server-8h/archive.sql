-- Coordinator DB. Only the single writer issues transactions; blobs live on a persistent volume.
PRAGMA foreign_keys=ON;
PRAGMA journal_mode=WAL;
PRAGMA synchronous=FULL;
CREATE TABLE IF NOT EXISTS blob (
  sha256 TEXT PRIMARY KEY NOT NULL CHECK(length(sha256)=64),
  path TEXT NOT NULL UNIQUE, nbytes INTEGER NOT NULL CHECK(nbytes>=0),
  verified_at TEXT NOT NULL, replica_uri TEXT, replica_verified_at TEXT
);
CREATE TABLE IF NOT EXISTS run (
  run_id TEXT PRIMARY KEY NOT NULL CHECK(length(run_id)=64),
  manifest TEXT NOT NULL REFERENCES blob(sha256),
  status TEXT NOT NULL CHECK(status IN ('ready','leased','paused','sealed','failed','excluded')),
  lease_owner TEXT, lease_until TEXT, attempt INTEGER NOT NULL DEFAULT 0,
  created_at TEXT NOT NULL, reason TEXT,
  CHECK(status!='leased' OR (lease_owner IS NOT NULL AND lease_until IS NOT NULL))
);
CREATE TABLE IF NOT EXISTS slot (
  protocol TEXT NOT NULL, job TEXT NOT NULL, run_id TEXT NOT NULL REFERENCES run(run_id),
  PRIMARY KEY(protocol,job)
);
CREATE TABLE IF NOT EXISTS event (
  run_id TEXT NOT NULL REFERENCES run(run_id), step INTEGER NOT NULL CHECK(step>=0),
  actual_f INTEGER NOT NULL CHECK(actual_f>=0), exposure INTEGER NOT NULL CHECK(exposure>=0),
  distinct_seen INTEGER NOT NULL CHECK(distinct_seen BETWEEN 0 AND exposure),
  operator_breakdown TEXT NOT NULL REFERENCES blob(sha256),
  trace TEXT NOT NULL REFERENCES blob(sha256), PRIMARY KEY(run_id,step)
);
CREATE TABLE IF NOT EXISTS snapshot (
  run_id TEXT NOT NULL, step INTEGER NOT NULL, weights TEXT NOT NULL REFERENCES blob(sha256),
  resume_bundle TEXT REFERENCES blob(sha256), reason TEXT NOT NULL,
  PRIMARY KEY(run_id,step), FOREIGN KEY(run_id,step) REFERENCES event(run_id,step)
);
CREATE TABLE IF NOT EXISTS evaluation (
  run_id TEXT NOT NULL, step INTEGER NOT NULL, evaluator TEXT NOT NULL REFERENCES blob(sha256),
  split TEXT NOT NULL, target_world TEXT NOT NULL, sample_outputs TEXT NOT NULL REFERENCES blob(sha256),
  metrics TEXT NOT NULL REFERENCES blob(sha256), eval_f INTEGER CHECK(eval_f>=0),
  PRIMARY KEY(run_id,step,evaluator,split,target_world),
  FOREIGN KEY(run_id,step) REFERENCES snapshot(run_id,step)
);
CREATE TABLE IF NOT EXISTS probe (
  run_id TEXT NOT NULL,step INTEGER NOT NULL,probe_id TEXT NOT NULL,
  content TEXT NOT NULL REFERENCES blob(sha256),PRIMARY KEY(run_id,step,probe_id),
  FOREIGN KEY(run_id,step) REFERENCES event(run_id,step)
);
CREATE TABLE IF NOT EXISTS audit (
  seq INTEGER PRIMARY KEY,run_id TEXT REFERENCES run(run_id),ts TEXT NOT NULL,
  kind TEXT NOT NULL,detail TEXT NOT NULL
);
CREATE TRIGGER IF NOT EXISTS immutable_sealed BEFORE UPDATE ON run
WHEN OLD.status='sealed' BEGIN SELECT RAISE(ABORT,'sealed'); END;
CREATE TRIGGER IF NOT EXISTS increasing BEFORE INSERT ON event
WHEN EXISTS(SELECT 1 FROM event WHERE run_id=NEW.run_id AND
 (step>=NEW.step OR actual_f>NEW.actual_f OR exposure>NEW.exposure OR distinct_seen>NEW.distinct_seen))
BEGIN SELECT RAISE(ABORT,'duplicate or nonmonotone event'); END;
CREATE TRIGGER IF NOT EXISTS checkpoint_required BEFORE UPDATE OF status ON run
WHEN NEW.status IN ('paused','sealed') AND NOT EXISTS(
 SELECT 1 FROM snapshot s WHERE s.run_id=NEW.run_id AND s.resume_bundle IS NOT NULL AND
 s.step=(SELECT MAX(step) FROM event WHERE run_id=NEW.run_id))
BEGIN SELECT RAISE(ABORT,'missing current resume bundle'); END;
