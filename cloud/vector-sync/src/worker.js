// BlindRadar Cloud Vector Sync & Multi-Device Aggregation Worker
// Receives anonymized 512-dim OWL-v2 Float32 embeddings (2 KB each, zero images),
// deduplicates per device, performs online cosine clustering with multi-device quorum
// anti-poisoning, and publishes compact binary vector banks (BRVB v1) to edge KV.

const EMBED_DIM = 512;
const VECTOR_BYTES = EMBED_DIM * 4;
const MAX_BODY_BYTES = 512 * 1024;
const MAX_BATCH_SIZE = 32;
const MAX_DEVICE_HASHES_STORED = 200;
const KV_MANIFEST_KEY = "bank:v1:manifest";
const KV_BINARY_KEY = "bank:v1:latest.bin";

function jsonResp(data, status = 200, extraHeaders = {}) {
  return new Response(JSON.stringify(data), {
    status,
    headers: {
      "Content-Type": "application/json; charset=utf-8",
      "Access-Control-Allow-Origin": "*",
      "Access-Control-Allow-Headers": "Content-Type, Authorization, X-API-Key",
      "Access-Control-Allow-Methods": "GET, POST, OPTIONS",
      ...extraHeaders,
    },
  });
}

async function sha256Hex(data) {
  const buf = typeof data === "string" ? new TextEncoder().encode(data) : data;
  const digest = await crypto.subtle.digest("SHA-256", buf);
  return Array.from(new Uint8Array(digest))
    .map((b) => b.toString(16).padStart(2, "0"))
    .join("");
}

async function verifyApiKey(request, env) {
  const expected = env.API_KEY;
  if (!expected) return false;
  const headerKey =
    request.headers.get("X-API-Key") ||
    (request.headers.get("Authorization") || "").replace(/^Bearer\s+/i, "").trim();
  if (!headerKey) return false;
  const enc = new TextEncoder();
  const [a, b] = await Promise.all([
    crypto.subtle.digest("SHA-256", enc.encode(headerKey)),
    crypto.subtle.digest("SHA-256", enc.encode(expected)),
  ]);
  return crypto.subtle.timingSafeEqual(a, b);
}

function parseVectorInput(sample) {
  let arr = null;
  if (typeof sample.vectorBase64 === "string" && sample.vectorBase64.length > 0) {
    const bin = atob(sample.vectorBase64);
    if (bin.length !== VECTOR_BYTES) {
      throw new Error(`vectorBase64 decoded to ${bin.length} bytes, expected ${VECTOR_BYTES}`);
    }
    const bytes = new Uint8Array(VECTOR_BYTES);
    for (let i = 0; i < VECTOR_BYTES; i++) bytes[i] = bin.charCodeAt(i);
    arr = new Float32Array(bytes.buffer);
  } else if (Array.isArray(sample.vector)) {
    if (sample.vector.length !== EMBED_DIM) {
      throw new Error(`vector length is ${sample.vector.length}, expected ${EMBED_DIM}`);
    }
    arr = new Float32Array(EMBED_DIM);
    for (let i = 0; i < EMBED_DIM; i++) {
      const v = Number(sample.vector[i]);
      if (!Number.isFinite(v)) throw new Error(`vector[${i}] is non-finite`);
      arr[i] = v;
    }
  } else {
    throw new Error("missing vector (float[512]) or vectorBase64 (2048-byte LE Float32)");
  }

  let sumSq = 0;
  for (let i = 0; i < EMBED_DIM; i++) {
    const v = arr[i];
    if (!Number.isFinite(v)) throw new Error(`vector[${i}] is non-finite`);
    sumSq += v * v;
  }
  const norm = Math.sqrt(sumSq);
  if (norm < 1e-6) throw new Error("vector L2 norm is near zero");

  const normalized = new Float32Array(EMBED_DIM);
  const inv = 1.0 / norm;
  for (let i = 0; i < EMBED_DIM; i++) normalized[i] = arr[i] * inv;
  return normalized;
}

function float32ToUint8(f32) {
  return new Uint8Array(f32.buffer, f32.byteOffset, f32.byteLength);
}

function blobToFloat32(raw) {
  let bytes;
  if (raw instanceof Uint8Array) {
    bytes = raw;
  } else if (raw instanceof ArrayBuffer) {
    bytes = new Uint8Array(raw);
  } else if (ArrayBuffer.isView(raw)) {
    bytes = new Uint8Array(raw.buffer, raw.byteOffset, raw.byteLength);
  } else if (Array.isArray(raw)) {
    bytes = new Uint8Array(raw);
  } else {
    throw new Error("unsupported D1 BLOB representation");
  }
  if (bytes.byteLength !== VECTOR_BYTES) {
    throw new Error(`corrupt vector blob size: ${bytes.byteLength}`);
  }
  const copy = new Uint8Array(VECTOR_BYTES);
  copy.set(bytes);
  return new Float32Array(copy.buffer);
}

function cosineSim(a, b) {
  let dot = 0;
  for (let i = 0; i < EMBED_DIM; i++) dot += a[i] * b[i];
  return dot;
}

function mergeCentroid(oldCentroid, oldCount, newVec) {
  const out = new Float32Array(EMBED_DIM);
  const wOld = oldCount;
  let sumSq = 0;
  for (let i = 0; i < EMBED_DIM; i++) {
    const val = (oldCentroid[i] * wOld + newVec[i]) / (wOld + 1);
    out[i] = val;
    sumSq += val * val;
  }
  const norm = Math.sqrt(sumSq);
  if (norm > 1e-6) {
    const inv = 1.0 / norm;
    for (let i = 0; i < EMBED_DIM; i++) out[i] *= inv;
  }
  return out;
}

function quantizeHashBytes(f32) {
  const q = new Int16Array(EMBED_DIM);
  for (let i = 0; i < EMBED_DIM; i++) {
    q[i] = Math.max(-32767, Math.min(32767, Math.round(f32[i] * 1000)));
  }
  return new Uint8Array(q.buffer);
}

function cleanLabel(str, maxLen = 48) {
  if (typeof str !== "string") return "";
  return str.trim().replace(/\s+/g, " ").slice(0, maxLen);
}

async function upsertCluster({
  env,
  sampleType,
  targetClass,
  trueLabel,
  materialHint,
  deviceHash,
  vec,
  modelVersion,
  simThreshold,
  sameDeviceDedupThreshold,
  minQuorum,
  now,
}) {
  const existing = await env.DB.prepare(
    `SELECT id, true_label, material_hint, centroid_f32, sample_count, unique_devices, device_hashes_json, status
     FROM vector_clusters
     WHERE target_class = ? AND sample_type = ? AND model_version = ? AND status != 'rejected'
     ORDER BY unique_devices DESC, sample_count DESC
     LIMIT 120`
  )
    .bind(targetClass, sampleType, modelVersion)
    .all();

  const rows = existing.results || [];
  let bestRow = null;
  let bestSim = -1;
  let bestCentroid = null;

  for (const row of rows) {
    const cVec = blobToFloat32(row.centroid_f32);
    const sim = cosineSim(vec, cVec);
    if (sim > bestSim) {
      bestSim = sim;
      bestRow = row;
      bestCentroid = cVec;
    }
  }

  if (bestRow && bestSim >= simThreshold) {
    let deviceList = [];
    try {
      deviceList = JSON.parse(bestRow.device_hashes_json || "[]");
    } catch {
      deviceList = [];
    }
    const alreadySeenByDevice = deviceList.includes(deviceHash);

    // Same device spamming nearly identical frames: deduplicate cleanly!
    if (alreadySeenByDevice && bestSim >= sameDeviceDedupThreshold) {
      return {
        clusterId: bestRow.id,
        action: "deduplicated",
        similarity: Number(bestSim.toFixed(4)),
        uniqueDevices: bestRow.unique_devices,
        sampleCount: bestRow.sample_count,
        status: bestRow.status,
        newlyPromoted: false,
      };
    }

    const updatedCentroid = mergeCentroid(bestCentroid, bestRow.sample_count, vec);
    const newSampleCount = bestRow.sample_count + 1;
    if (!alreadySeenByDevice && deviceList.length < MAX_DEVICE_HASHES_STORED) {
      deviceList.push(deviceHash);
    }
    const newUniqueDevices = alreadySeenByDevice
      ? bestRow.unique_devices
      : bestRow.unique_devices + 1;

    const wasPromoted = bestRow.status === "promoted";
    const newStatus =
      wasPromoted || newUniqueDevices >= minQuorum ? "promoted" : "candidate";
    const updatedMaterial = bestRow.material_hint || materialHint || null;

    await env.DB.prepare(
      `UPDATE vector_clusters
       SET centroid_f32 = ?, sample_count = ?, unique_devices = ?, device_hashes_json = ?,
           status = ?, material_hint = ?, updated_at = ?
       WHERE id = ?`
    )
      .bind(
        float32ToUint8(updatedCentroid),
        newSampleCount,
        newUniqueDevices,
        JSON.stringify(deviceList),
        newStatus,
        updatedMaterial,
        now,
        bestRow.id
      )
      .run();

    return {
      clusterId: bestRow.id,
      action: "merged",
      similarity: Number(bestSim.toFixed(4)),
      uniqueDevices: newUniqueDevices,
      sampleCount: newSampleCount,
      status: newStatus,
      newlyPromoted: !wasPromoted && newStatus === "promoted",
    };
  }

  // Spawn a brand-new cluster
  const newId = crypto.randomUUID();
  const initialStatus = 1 >= minQuorum ? "promoted" : "candidate";
  await env.DB.prepare(
    `INSERT INTO vector_clusters
      (id, sample_type, target_class, true_label, material_hint, centroid_f32,
       sample_count, unique_devices, device_hashes_json, status, model_version, updated_at)
     VALUES (?, ?, ?, ?, ?, ?, 1, 1, ?, ?, ?, ?)`
  )
    .bind(
      newId,
      sampleType,
      targetClass,
      trueLabel,
      materialHint || null,
      float32ToUint8(vec),
      JSON.stringify([deviceHash]),
      initialStatus,
      modelVersion,
      now
    )
    .run();

  return {
    clusterId: newId,
    action: "created",
    similarity: bestSim >= 0 ? Number(bestSim.toFixed(4)) : null,
    uniqueDevices: 1,
    sampleCount: 1,
    status: initialStatus,
    newlyPromoted: initialStatus === "promoted",
  };
}

async function rebuildBankSnapshot(env, overrideMinQuorum = null) {
  const modelVersion = env.MODEL_VERSION || "owlv2-base-patch16-640";
  const minQuorum =
    overrideMinQuorum !== null
      ? Math.max(1, Math.min(100, overrideMinQuorum))
      : Math.max(1, Number(env.MIN_DEVICE_QUORUM || 2));
  const now = Date.now();

  // Promote eligible candidates meeting quorum
  await env.DB.prepare(
    `UPDATE vector_clusters
     SET status = 'promoted', updated_at = ?
     WHERE status = 'candidate' AND model_version = ? AND unique_devices >= ?`
  )
    .bind(now, modelVersion, minQuorum)
    .run();

  const promoted = await env.DB.prepare(
    `SELECT id, sample_type, target_class, true_label, material_hint, centroid_f32,
            sample_count, unique_devices, updated_at
     FROM vector_clusters
     WHERE status = 'promoted' AND model_version = ?
     ORDER BY target_class ASC, sample_type ASC, unique_devices DESC, sample_count DESC
     LIMIT 2000`
  )
    .bind(modelVersion)
    .all();

  const rows = promoted.results || [];
  const count = rows.length;
  // Binary format BRVB v1: 16-byte LE header + count * 512 * 4 bytes Float32
  const totalBytes = 16 + count * VECTOR_BYTES;
  const binBuf = new ArrayBuffer(totalBytes);
  const view = new DataView(binBuf);
  const outBytes = new Uint8Array(binBuf);

  // Magic "BRVB"
  outBytes[0] = 0x42; // B
  outBytes[1] = 0x52; // R
  outBytes[2] = 0x56; // V
  outBytes[3] = 0x42; // B
  view.setUint32(4, 1, true); // format version = 1
  view.setUint32(8, count, true); // entry count
  view.setUint32(12, EMBED_DIM, true); // embed_dim = 512

  const entries = [];
  for (let i = 0; i < count; i++) {
    const r = rows[i];
    const f32 = blobToFloat32(r.centroid_f32);
    outBytes.set(float32ToUint8(f32), 16 + i * VECTOR_BYTES);
    entries.push({
      index: i,
      id: r.id,
      targetClass: r.target_class,
      sampleType: r.sample_type,
      trueLabel: r.true_label,
      materialHint: r.material_hint || null,
      uniqueDevices: r.unique_devices,
      sampleCount: r.sample_count,
      updatedAt: r.updated_at,
    });
  }

  const sha256 = await sha256Hex(outBytes);
  const ins = await env.DB.prepare(
    `INSERT INTO bank_releases (sha256, model_version, entry_count, byte_size, min_device_quorum, created_at)
     VALUES (?, ?, ?, ?, ?, ?)`
  )
    .bind(sha256, modelVersion, count, totalBytes, minQuorum, now)
    .run();

  const version = Number(ins.meta?.last_row_id || 1);
  const manifest = {
    format: "BRVB-v1",
    version,
    sha256,
    modelVersion,
    embedDim: EMBED_DIM,
    entryCount: count,
    byteSize: totalBytes,
    minDeviceQuorum: minQuorum,
    binaryPath: "/v1/bank/latest.bin",
    generatedAt: new Date(now).toISOString(),
    entries,
  };

  await Promise.all([
    env.BANK_KV.put(KV_MANIFEST_KEY, JSON.stringify(manifest)),
    env.BANK_KV.put(KV_BINARY_KEY, binBuf, {
      metadata: {
        version,
        sha256,
        entryCount: count,
        byteSize: totalBytes,
      },
    }),
  ]);

  console.log(
    JSON.stringify({
      message: "bank_snapshot_rebuilt",
      version,
      entryCount: count,
      byteSize: totalBytes,
      minQuorum,
      sha256: sha256.slice(0, 12),
    })
  );

  return manifest;
}

async function handleFeedback(request, env, ctx) {
  if (!(await verifyApiKey(request, env))) {
    return jsonResp({ error: "Unauthorized: invalid or missing API key" }, 401);
  }

  const cl = Number(request.headers.get("content-length") || "0");
  if (cl > MAX_BODY_BYTES) {
    return jsonResp({ error: "Payload too large (max 512 KB)" }, 413);
  }

  let body;
  try {
    const text = await request.text();
    if (text.length > MAX_BODY_BYTES) {
      return jsonResp({ error: "Payload too large (max 512 KB)" }, 413);
    }
    body = JSON.parse(text);
  } catch {
    return jsonResp({ error: "Invalid JSON body" }, 400);
  }

  const rawSamples = Array.isArray(body?.samples) ? body.samples : [body];
  if (rawSamples.length === 0 || rawSamples.length > MAX_BATCH_SIZE) {
    return jsonResp(
      { error: `samples count must be between 1 and ${MAX_BATCH_SIZE}` },
      400
    );
  }

  const defaultModelVersion = env.MODEL_VERSION || "owlv2-base-patch16-640";
  const simThreshold = Number(env.CLUSTER_SIM_THRESHOLD || 0.86);
  const sameDeviceDedupThreshold = Number(env.SAME_DEVICE_DEDUP_THRESHOLD || 0.985);
  const minQuorum = Math.max(1, Number(env.MIN_DEVICE_QUORUM || 2));
  const now = Date.now();

  let accepted = 0;
  let deduplicated = 0;
  let newlyPromotedTotal = 0;
  const results = [];

  for (let idx = 0; idx < rawSamples.length; idx++) {
    const s = rawSamples[idx] || {};
    try {
      const rawDevice = cleanLabel(s.deviceId || s.deviceHash || "", 128);
      if (!rawDevice) throw new Error("missing deviceId");
      const trueLabel = cleanLabel(s.trueLabel, 48);
      if (!trueLabel) throw new Error("missing trueLabel");

      const wrongTarget = cleanLabel(s.wrongTarget || "", 48);
      const materialHint = cleanLabel(s.materialHint || "", 48);
      const sceneEnv = cleanLabel(s.sceneEnv || "", 32);
      const modelVersion = cleanLabel(s.modelVersion || defaultModelVersion, 64);

      const vec = parseVectorInput(s);
      const deviceHash = (await sha256Hex(`br-dev-v1:${rawDevice}`)).slice(0, 32);
      const vecHash = (await sha256Hex(quantizeHashBytes(vec))).slice(0, 32);

      // Fast exact-hash dedup for identical vector from same device
      const dupCheck = await env.DB.prepare(
        `SELECT id, cluster_id FROM feedback_samples WHERE device_hash = ? AND vector_sha256 = ? LIMIT 1`
      )
        .bind(deviceHash, vecHash)
        .first();

      if (dupCheck) {
        deduplicated++;
        results.push({
          index: idx,
          status: "deduplicated_exact",
          sampleId: dupCheck.id,
          clusterId: dupCheck.cluster_id,
        });
        continue;
      }

      // Decide which cluster links to update:
      // If wrongTarget is set and differs from trueLabel, automatically update BOTH:
      //   1. hard_negative on wrongTarget (suppress future false positives!)
      //   2. positive_prototype on trueLabel (strengthen recall of the real object!)
      const ops = [];
      const reqType = s.sampleType;
      if (wrongTarget && wrongTarget !== trueLabel) {
        ops.push({ sampleType: "hard_negative", targetClass: wrongTarget });
        if (reqType !== "hard_negative") {
          ops.push({ sampleType: "positive_prototype", targetClass: trueLabel });
        }
      } else if (reqType === "hard_negative" && wrongTarget) {
        ops.push({ sampleType: "hard_negative", targetClass: wrongTarget });
      } else {
        ops.push({ sampleType: "positive_prototype", targetClass: trueLabel });
      }

      const opResults = [];
      let primaryClusterId = null;
      let primarySampleType = ops[0].sampleType;

      for (const op of ops) {
        const res = await upsertCluster({
          env,
          sampleType: op.sampleType,
          targetClass: op.targetClass,
          trueLabel,
          materialHint,
          deviceHash,
          vec,
          modelVersion,
          simThreshold,
          sameDeviceDedupThreshold,
          minQuorum,
          now,
        });
        if (!primaryClusterId) primaryClusterId = res.clusterId;
        if (res.newlyPromoted) newlyPromotedTotal++;
        opResults.push({ ...op, ...res });
      }

      const allDedup = opResults.every((r) => r.action === "deduplicated");
      if (allDedup) {
        deduplicated++;
        results.push({ index: idx, status: "deduplicated_cosine", clusters: opResults });
        continue;
      }

      const sampleId = crypto.randomUUID();
      await env.DB.prepare(
        `INSERT INTO feedback_samples
          (id, device_hash, sample_type, wrong_target, true_label, material_hint, scene_env,
           owl_score, neg_score, dist_m, model_version, vector_f32, vector_sha256, cluster_id, created_at)
         VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)`
      )
        .bind(
          sampleId,
          deviceHash,
          primarySampleType,
          wrongTarget || null,
          trueLabel,
          materialHint || null,
          sceneEnv || null,
          Number.isFinite(Number(s.owlScore)) ? Number(s.owlScore) : null,
          Number.isFinite(Number(s.negScore)) ? Number(s.negScore) : null,
          Number.isFinite(Number(s.distM)) ? Number(s.distM) : null,
          modelVersion,
          float32ToUint8(vec),
          vecHash,
          primaryClusterId,
          now
        )
        .run();

      accepted++;
      results.push({ index: idx, status: "accepted", sampleId, clusters: opResults });
    } catch (err) {
      results.push({
        index: idx,
        status: "rejected",
        error: err instanceof Error ? err.message : String(err),
      });
    }
  }

  if (newlyPromotedTotal > 0) {
    ctx.waitUntil(rebuildBankSnapshot(env));
  }

  console.log(
    JSON.stringify({
      message: "feedback_ingested",
      total: rawSamples.length,
      accepted,
      deduplicated,
      newlyPromotedTotal,
    })
  );

  return jsonResp({
    ok: true,
    accepted,
    deduplicated,
    newlyPromoted: newlyPromotedTotal,
    results,
  });
}

async function handleStats(env) {
  const [counts, clusterSummary, latestRelease, topClusters] = await Promise.all([
    env.DB.prepare(
      `SELECT COUNT(*) AS total_samples, COUNT(DISTINCT device_hash) AS total_devices FROM feedback_samples`
    ).first(),
    env.DB.prepare(
      `SELECT status, COUNT(*) AS cnt FROM vector_clusters GROUP BY status`
    ).all(),
    env.DB.prepare(
      `SELECT version, sha256, model_version, entry_count, byte_size, min_device_quorum, created_at
       FROM bank_releases ORDER BY version DESC LIMIT 1`
    ).first(),
    env.DB.prepare(
      `SELECT id, target_class, sample_type, true_label, material_hint, sample_count, unique_devices, status, updated_at
       FROM vector_clusters
       ORDER BY status = 'promoted' DESC, unique_devices DESC, sample_count DESC
       LIMIT 40`
    ).all(),
  ]);

  const byStatus = {};
  for (const r of clusterSummary.results || []) byStatus[r.status] = r.cnt;

  return {
    service: "blindradar-vector-sync",
    modelVersion: env.MODEL_VERSION || "owlv2-base-patch16-640",
    config: {
      minDeviceQuorum: Number(env.MIN_DEVICE_QUORUM || 2),
      clusterSimThreshold: Number(env.CLUSTER_SIM_THRESHOLD || 0.86),
      sameDeviceDedupThreshold: Number(env.SAME_DEVICE_DEDUP_THRESHOLD || 0.985),
    },
    totals: {
      samples: counts?.total_samples || 0,
      uniqueDevices: counts?.total_devices || 0,
      clustersPromoted: byStatus.promoted || 0,
      clustersCandidate: byStatus.candidate || 0,
      clustersRejected: byStatus.rejected || 0,
    },
    latestRelease: latestRelease || null,
    clusters: topClusters.results || [],
  };
}

function escapeHtml(s) {
  return String(s ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function renderDashboardHtml(stats) {
  const rel = stats.latestRelease;
  const rows = stats.clusters
    .map(
      (c) => `<tr>
        <td><b>${escapeHtml(c.target_class)}</b></td>
        <td><span class="badge ${c.sample_type === "hard_negative" ? "neg" : "pos"}">${
        c.sample_type === "hard_negative" ? "负样本抑制" : "正样本原型"
      }</span></td>
        <td>${escapeHtml(c.true_label)}${c.material_hint ? ` · <span class="muted">${escapeHtml(c.material_hint)}</span>` : ""}</td>
        <td>${c.unique_devices} 台 / ${c.sample_count} 次</td>
        <td><span class="badge ${c.status}">${escapeHtml(c.status)}</span></td>
      </tr>`
    )
    .join("");

  return `<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>BlindRadar Cloud · 512-dim 特征聚合引擎</title>
<style>
  body{font-family:-apple-system,BlinkMacSystemFont,sans-serif;background:#0b1020;color:#e6ecff;margin:0;padding:24px;line-height:1.5}
  .wrap{max-width:960px;margin:0 auto}
  h1{font-size:22px;margin:0 0 6px}
  .sub{color:#8fa3c8;font-size:13px;margin-bottom:20px}
  .grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:12px;margin-bottom:20px}
  .card{background:#141c34;border:1px solid #243256;border-radius:12px;padding:14px}
  .k{color:#8fa3c8;font-size:12px}
  .v{font-size:24px;font-weight:700;margin-top:4px;color:#7ef2c8}
  table{width:100%;border-collapse:collapse;background:#141c34;border-radius:12px;overflow:hidden;border:1px solid #243256}
  th,td{padding:10px 12px;text-align:left;border-bottom:1px solid #1f2b4a;font-size:13px}
  th{color:#8fa3c8;background:#10172b}
  .badge{padding:2px 8px;border-radius:99px;font-size:11px;font-weight:600}
  .neg{background:#47222b;color:#ff8fa3}
  .pos{background:#193d35;color:#7ef2c8}
  .promoted{background:#16422d;color:#6ef7a5}
  .candidate{background:#3c3416;color:#ffd56b}
  .rejected{background:#3c1d24;color:#ff7b8a}
  .muted{color:#8fa3c8}
  code{background:#1c2747;padding:2px 6px;border-radius:6px;font-size:12px}
</style>
</head>
<body>
<div class="wrap">
  <h1>BlindRadar · 512 维多端视觉特征聚合云</h1>
  <div class="sub">模型版本：<code>${escapeHtml(stats.modelVersion)}</code> · 准入门槛：<code>&ge; ${stats.config.minDeviceQuorum} 台独立设备</code> · 零图片隐私上传</div>
  <div class="grid">
    <div class="card"><div class="k">累计样本（条）</div><div class="v">${stats.totals.samples}</div></div>
    <div class="card"><div class="k">贡献设备（台）</div><div class="v">${stats.totals.uniqueDevices}</div></div>
    <div class="card"><div class="k">已准入聚类</div><div class="v">${stats.totals.clustersPromoted}</div></div>
    <div class="card"><div class="k">候选中聚类</div><div class="v">${stats.totals.clustersCandidate}</div></div>
    <div class="card"><div class="k">最新二进制库</div><div class="v">${rel ? `v${rel.version} · ${(rel.byte_size / 1024).toFixed(1)}KB` : "未发布"}</div></div>
  </div>
  <table>
    <thead><tr><th>目标类别</th><th>类型</th><th>2B 核验真身 / 材质</th><th>设备 / 次数</th><th>状态</th></tr></thead>
    <tbody>${rows || `<tr><td colspan="5" class="muted">暂无样本，等待设备上传 512 维纠错向量...</td></tr>`}</tbody>
  </table>
  <p class="sub" style="margin-top:16px">API：<code>GET /health</code> · <code>GET /v1/stats</code> · <code>GET /v1/bank/manifest</code> · <code>GET /v1/bank/latest.bin</code> · <code>POST /v1/feedback</code>（需 X-API-Key）</p>
</div>
</body>
</html>`;
}

export default {
  async fetch(request, env, ctx) {
    try {
      if (request.method === "OPTIONS") {
        return jsonResp({ ok: true }, 204);
      }
      const url = new URL(request.url);
      const path = url.pathname;

      if (request.method === "GET" && path === "/health") {
        const dbCheck = await env.DB.prepare("SELECT 1 AS ok").first();
        const hasManifest = (await env.BANK_KV.get(KV_MANIFEST_KEY)) !== null;
        return jsonResp({
          ok: true,
          service: "blindradar-vector-sync",
          modelVersion: env.MODEL_VERSION || "owlv2-base-patch16-640",
          dbOk: dbCheck?.ok === 1,
          bankPublished: hasManifest,
          timestamp: new Date().toISOString(),
        });
      }

      if (request.method === "GET" && path === "/") {
        const stats = await handleStats(env);
        return new Response(renderDashboardHtml(stats), {
          headers: { "Content-Type": "text/html; charset=utf-8" },
        });
      }

      if (request.method === "GET" && path === "/v1/stats") {
        const stats = await handleStats(env);
        return jsonResp(stats);
      }

      if (request.method === "POST" && path === "/v1/feedback") {
        return await handleFeedback(request, env, ctx);
      }

      if (request.method === "GET" && path === "/v1/bank/manifest") {
        let raw = await env.BANK_KV.get(KV_MANIFEST_KEY);
        if (!raw) {
          const built = await rebuildBankSnapshot(env);
          raw = JSON.stringify(built);
        }
        const parsed = JSON.parse(raw);
        return new Response(raw, {
          headers: {
            "Content-Type": "application/json; charset=utf-8",
            "Cache-Control": "public, max-age=60",
            ETag: `"${parsed.sha256}"`,
            "Access-Control-Allow-Origin": "*",
          },
        });
      }

      if (request.method === "GET" && path === "/v1/bank/latest.bin") {
        let res = await env.BANK_KV.getWithMetadata(KV_BINARY_KEY, { type: "arrayBuffer" });
        if (!res.value) {
          await rebuildBankSnapshot(env);
          res = await env.BANK_KV.getWithMetadata(KV_BINARY_KEY, { type: "arrayBuffer" });
        }
        const meta = res.metadata || {};
        return new Response(res.value, {
          headers: {
            "Content-Type": "application/octet-stream",
            "Content-Disposition": 'attachment; filename="owlv2_dynamic_bank.bin"',
            "Cache-Control": "public, max-age=60",
            ETag: meta.sha256 ? `"${meta.sha256}"` : "",
            "X-Bank-Version": String(meta.version ?? 0),
            "X-Bank-SHA256": String(meta.sha256 ?? ""),
            "X-Entry-Count": String(meta.entryCount ?? 0),
            "Access-Control-Allow-Origin": "*",
          },
        });
      }

      if (request.method === "POST" && path === "/v1/admin/aggregate") {
        if (!(await verifyApiKey(request, env))) {
          return jsonResp({ error: "Unauthorized" }, 401);
        }
        const q = url.searchParams.get("minQuorum");
        const override = q !== null && Number.isFinite(Number(q)) ? Number(q) : null;
        const manifest = await rebuildBankSnapshot(env, override);
        return jsonResp({ ok: true, manifest });
      }

      if (request.method === "POST" && path === "/v1/admin/cluster/status") {
        if (!(await verifyApiKey(request, env))) {
          return jsonResp({ error: "Unauthorized" }, 401);
        }
        const body = await request.json();
        const id = cleanLabel(body?.clusterId, 64);
        const status = body?.status;
        if (!id || !["candidate", "promoted", "rejected"].includes(status)) {
          return jsonResp({ error: "invalid clusterId or status" }, 400);
        }
        await env.DB.prepare(
          `UPDATE vector_clusters SET status = ?, updated_at = ? WHERE id = ?`
        )
          .bind(status, Date.now(), id)
          .run();
        const manifest = await rebuildBankSnapshot(env);
        return jsonResp({ ok: true, clusterId: id, status, version: manifest.version });
      }

      return jsonResp({ error: "Not found", path }, 404);
    } catch (error) {
      const msg = error instanceof Error ? error.message : String(error);
      console.error(
        JSON.stringify({
          message: "unhandled_worker_error",
          error: msg,
          path: new URL(request.url).pathname,
        })
      );
      return jsonResp({ error: "Internal server error" }, 500);
    }
  },

  async scheduled(_controller, env, ctx) {
    ctx.waitUntil(rebuildBankSnapshot(env));
  },
};
