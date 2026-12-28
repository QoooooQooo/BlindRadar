-- BlindRadar Cloud 512-dim OWL-v2 Vector Sync & Multi-Device Aggregation Schema
-- Stores ZERO images and ZERO raw device identifiers (only salted SHA-256 hashes + 512-dim L2-normalized Float32 vectors).

CREATE TABLE IF NOT EXISTS feedback_samples (
  id TEXT PRIMARY KEY,
  device_hash TEXT NOT NULL,
  sample_type TEXT NOT NULL CHECK(sample_type IN ('hard_negative', 'positive_prototype')),
  wrong_target TEXT,
  true_label TEXT NOT NULL,
  material_hint TEXT,
  scene_env TEXT,
  owl_score REAL,
  neg_score REAL,
  dist_m REAL,
  model_version TEXT NOT NULL DEFAULT 'owlv2-base-patch16-640',
  vector_f32 BLOB NOT NULL,
  vector_sha256 TEXT NOT NULL,
  cluster_id TEXT,
  created_at INTEGER NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_samples_dedup ON feedback_samples(device_hash, vector_sha256);
CREATE INDEX IF NOT EXISTS idx_samples_class ON feedback_samples(sample_type, wrong_target, true_label);
CREATE INDEX IF NOT EXISTS idx_samples_cluster ON feedback_samples(cluster_id);

CREATE TABLE IF NOT EXISTS vector_clusters (
  id TEXT PRIMARY KEY,
  sample_type TEXT NOT NULL CHECK(sample_type IN ('hard_negative', 'positive_prototype')),
  target_class TEXT NOT NULL,
  true_label TEXT NOT NULL,
  material_hint TEXT,
  centroid_f32 BLOB NOT NULL,
  sample_count INTEGER NOT NULL DEFAULT 1,
  unique_devices INTEGER NOT NULL DEFAULT 1,
  device_hashes_json TEXT NOT NULL,
  status TEXT NOT NULL DEFAULT 'candidate' CHECK(status IN ('candidate', 'promoted', 'rejected')),
  model_version TEXT NOT NULL DEFAULT 'owlv2-base-patch16-640',
  updated_at INTEGER NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_clusters_lookup ON vector_clusters(target_class, sample_type, model_version);
CREATE INDEX IF NOT EXISTS idx_clusters_status ON vector_clusters(status, unique_devices);

CREATE TABLE IF NOT EXISTS bank_releases (
  version INTEGER PRIMARY KEY AUTOINCREMENT,
  sha256 TEXT NOT NULL,
  model_version TEXT NOT NULL,
  entry_count INTEGER NOT NULL,
  byte_size INTEGER NOT NULL,
  min_device_quorum INTEGER NOT NULL,
  created_at INTEGER NOT NULL
);
