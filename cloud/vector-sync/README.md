# BlindRadar Cloud · 512-dim Vector Sync (`blindradar-vector-sync`)

Cloudflare Workers + D1 + KV backend for privacy-preserving, multi-device aggregation of **512-dimensional OWL-v2 Float32 embeddings** (2 KB per vector, **zero images**, **zero raw device IDs**).

## Live Architecture
- **Worker**: `blindradar-vector-sync` (`https://blindradar-vector-sync.jackgametest.workers.dev`)
- **D1 Database**: `blindradar-vectors-db` (`e49bc0ba-2526-472c-af76-0f00af99bad3`, APAC)
- **KV Namespace**: `blindradar-vector-bank-kv` (`1aa8aa373fb141a3869b2ce4b2dc5aad`)
- **Cron Trigger**: `0 */2 * * *` (rebuilds binary bank snapshot every 2 hours)

## Endpoints

| Method | Path | Auth | Purpose |
|---|---|---|---|
| `GET` | `/` | Public | Live HTML dashboard of aggregated clusters & binary release |
| `GET` | `/health` | Public | Health check (`dbOk`, `bankPublished`, `modelVersion`) |
| `GET` | `/v1/stats` | Public | JSON summary stats & top clusters |
| `POST` | `/v1/feedback` | `X-API-Key` | Ingest 1–32 anonymized 512-dim vectors (JSON float[512] or base64 2048B Float32 LE) |
| `GET` | `/v1/bank/manifest` | Public (KV) | JSON index mapping binary vector slots to `(targetClass, sampleType, trueLabel, materialHint)` |
| `GET` | `/v1/bank/latest.bin` | Public (KV) | Compact binary vector bank (`BRVB-v1`) ready for zero-copy iOS `cblas_sgemm` |
| `POST` | `/v1/admin/aggregate` | `X-API-Key` | Force rebuild snapshot (`?minQuorum=1` optional override for single-device testing) |
| `POST` | `/v1/admin/cluster/status` | `X-API-Key` | Manually approve (`promoted`) or reject (`rejected`) a cluster ID |

## Binary Format (`BRVB-v1`)
Little-endian contiguous layout matching `owlv2_queries.bin`:
- Bytes `0..3`: ASCII magic `"BRVB"`
- Bytes `4..7`: `uint32` format version (`1`)
- Bytes `8..11`: `uint32` entry count (`N`)
- Bytes `12..15`: `uint32` embedding dimension (`512`)
- Bytes `16..(16 + N * 2048 - 1)`: `N` L2-normalized `Float32[512]` centroid vectors
