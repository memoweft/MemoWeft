//! SQLite-persisted neural semantic vector index (`semantic_vectors`) versioned by `(model_id, dim)`.
//!
//! Indexes eligible `memories`, `world_cognitions`, `world_relationships`, `world_events`,
//! `world_evidence`, and `episodes` in CPU batches without touching the GPU or blocking chat.

use crate::semantic_onnx::{dot_f32_le, encode_slice_f32_le, OnnxSemanticEncoder};
use rusqlite::{params, Connection};
use std::collections::{HashMap, HashSet};
use weft_core::crypto::sha256_hex;

pub fn ensure_semantic_vectors_table(conn: &Connection) -> rusqlite::Result<()> {
    conn.execute_batch(
        "CREATE TABLE IF NOT EXISTS semantic_vectors (
            owner_id TEXT NOT NULL,
            kind TEXT NOT NULL,
            id TEXT NOT NULL,
            model_id TEXT NOT NULL,
            dim INTEGER NOT NULL,
            content_hash TEXT NOT NULL,
            vec_blob BLOB NOT NULL,
            updated_at TEXT NOT NULL,
            PRIMARY KEY (owner_id, kind, id, model_id)
        );
        CREATE INDEX IF NOT EXISTS ix_semantic_vectors_owner_model
            ON semantic_vectors (owner_id, model_id, kind);",
    )
}

pub fn delete_semantic_vector(
    conn: &Connection,
    owner_id: &str,
    kind: &str,
    id: &str,
) -> rusqlite::Result<()> {
    let _ = ensure_semantic_vectors_table(conn);
    conn.execute(
        "DELETE FROM semantic_vectors WHERE owner_id=?1 AND kind=?2 AND id=?3",
        params![owner_id, kind, id],
    )?;
    Ok(())
}

pub fn prune_deleted_semantic_vectors(conn: &Connection, owner_id: &str) -> rusqlite::Result<usize> {
    ensure_semantic_vectors_table(conn)?;
    let mut removed = 0usize;
    removed += conn.execute(
        "DELETE FROM semantic_vectors WHERE owner_id=?1 AND kind='evidence'
         AND NOT EXISTS (SELECT 1 FROM world_evidence e WHERE e.owner_id=semantic_vectors.owner_id AND e.id=semantic_vectors.id AND e.deleted_at IS NULL)",
        params![owner_id],
    )?;
    removed += conn.execute(
        "DELETE FROM semantic_vectors WHERE owner_id=?1 AND kind='world_cognition'
         AND NOT EXISTS (SELECT 1 FROM world_cognitions c WHERE c.owner_id=semantic_vectors.owner_id AND c.id=semantic_vectors.id AND c.archived_at IS NULL AND c.status != 'retracted')",
        params![owner_id],
    )?;
    removed += conn.execute(
        "DELETE FROM semantic_vectors WHERE owner_id=?1 AND kind='world_relationship'
         AND NOT EXISTS (SELECT 1 FROM world_relationships r WHERE r.owner_id=semantic_vectors.owner_id AND r.id=semantic_vectors.id AND r.invalid_at IS NULL AND r.status != 'retracted')",
        params![owner_id],
    )?;
    removed += conn.execute(
        "DELETE FROM semantic_vectors WHERE owner_id=?1 AND kind='world_event'
         AND NOT EXISTS (SELECT 1 FROM world_events e WHERE e.owner_id=semantic_vectors.owner_id AND e.id=semantic_vectors.id AND e.invalid_at IS NULL)",
        params![owner_id],
    )?;
    removed += conn.execute(
        "DELETE FROM semantic_vectors WHERE owner_id=?1 AND kind IN ('world_entity','entity')
         AND NOT EXISTS (SELECT 1 FROM world_entities e WHERE e.owner_id=semantic_vectors.owner_id AND e.id=semantic_vectors.id AND e.invalid_at IS NULL)",
        params![owner_id],
    )?;
    removed += conn.execute(
        "DELETE FROM semantic_vectors WHERE owner_id=?1 AND kind='episode'
         AND NOT EXISTS (SELECT 1 FROM episodes e WHERE e.owner_id=semantic_vectors.owner_id AND e.id=semantic_vectors.id AND e.private=0)",
        params![owner_id],
    )?;
    removed += conn.execute(
        "DELETE FROM semantic_vectors WHERE owner_id=?1 AND kind IN ('manual','preference','cognition','relationship')
         AND NOT EXISTS (SELECT 1 FROM memories m WHERE m.owner_id=semantic_vectors.owner_id AND m.kind=semantic_vectors.kind AND m.id=semantic_vectors.id)",
        params![owner_id],
    )?;
    Ok(removed)
}

struct PendingRecord {
    kind: String,
    id: String,
    text: String,
    hash: String,
}

fn collect_pending_for_owner(
    conn: &Connection,
    owner_id: &str,
    model_id: &str,
    limit: usize,
) -> rusqlite::Result<Vec<PendingRecord>> {
    ensure_semantic_vectors_table(conn)?;
    let mut existing_hashes: HashMap<(String, String), String> = HashMap::new();
    {
        let mut stmt = conn.prepare(
            "SELECT kind, id, content_hash FROM semantic_vectors WHERE owner_id=?1 AND model_id=?2",
        )?;
        for r in stmt
            .query_map(params![owner_id, model_id], |r| {
                Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?, r.get::<_, String>(2)?))
            })?
            .flatten()
        {
            existing_hashes.insert((r.0, r.1), r.2);
        }
    }

    let mut out = Vec::new();
    let mut push_if_changed = |kind: String, id: String, text: String| {
        if out.len() >= limit {
            return;
        }
        let trimmed = text.trim();
        if trimmed.is_empty() {
            return;
        }
        let h = sha256_hex(trimmed.as_bytes());
        if existing_hashes.get(&(kind.clone(), id.clone())).map(String::as_str) != Some(h.as_str()) {
            out.push(PendingRecord {
                kind,
                id,
                text: trimmed.chars().take(1200).collect(),
                hash: h,
            });
        }
    };

    // 1. Durable memories
    {
        let mut stmt = conn.prepare(
            "SELECT kind, id, topic || ' ' || text FROM memories WHERE owner_id=?1 AND kind != 'episode' ORDER BY updated_at DESC",
        )?;
        for r in stmt
            .query_map(params![owner_id], |r| {
                Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?, r.get::<_, String>(2)?))
            })?
            .flatten()
        {
            push_if_changed(r.0, r.1, r.2);
        }
    }
    // 2. World cognitions
    {
        let mut stmt = conn.prepare(
            "SELECT id, content FROM world_cognitions WHERE owner_id=?1 AND archived_at IS NULL AND status != 'retracted' ORDER BY updated_at DESC",
        )?;
        for r in stmt
            .query_map(params![owner_id], |r| Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?)))?
            .flatten()
        {
            push_if_changed("world_cognition".into(), r.0, r.1);
        }
    }
    // 3. World relationships & events
    {
        let mut stmt = conn.prepare(
            "SELECT id, relation_type || ' ' || content FROM world_relationships WHERE owner_id=?1 AND invalid_at IS NULL",
        )?;
        for r in stmt
            .query_map(params![owner_id], |r| Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?)))?
            .flatten()
        {
            push_if_changed("world_relationship".into(), r.0, r.1);
        }
    }
    {
        let mut stmt = conn.prepare(
            "SELECT id, content FROM world_events WHERE owner_id=?1 AND invalid_at IS NULL",
        )?;
        for r in stmt
            .query_map(params![owner_id], |r| Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?)))?
            .flatten()
        {
            push_if_changed("world_event".into(), r.0, r.1);
        }
    }
    // 4. World evidences (verbatim user quotes!)
    {
        let mut stmt = conn.prepare(
            "SELECT id, raw_content FROM world_evidence WHERE owner_id=?1 AND deleted_at IS NULL ORDER BY occurred_at DESC",
        )?;
        for r in stmt
            .query_map(params![owner_id], |r| Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?)))?
            .flatten()
        {
            push_if_changed("evidence".into(), r.0, r.1);
        }
    }
    // 5. Non-private episodes (ALL of them, no 200 cap!; balance user_quote & assistant_outcome so long replies never dilute the user vector)
    {
        let mut stmt = conn.prepare(
            "SELECT id, CASE WHEN assistant_outcome != '' THEN substr(user_quote, 1, 520) || ' ' || substr(assistant_outcome, 1, 560) ELSE user_quote || ' ' || summary END
             FROM episodes WHERE owner_id=?1 AND private=0 ORDER BY occurred_at DESC",
        )?;
        for r in stmt
            .query_map(params![owner_id], |r| Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?)))?
            .flatten()
        {
            push_if_changed("episode".into(), r.0, r.1);
        }
    }
    Ok(out)
}

/// Encode up to `batch_limit` unindexed or changed records on CPU and persist to `semantic_vectors`.
pub fn index_pending_semantic_vectors(
    conn: &Connection,
    owner_id: &str,
    encoder: &OnnxSemanticEncoder,
    batch_limit: usize,
) -> Result<usize, String> {
    let _ = prune_deleted_semantic_vectors(conn, owner_id);
    let pending = collect_pending_for_owner(conn, owner_id, encoder.model_id(), batch_limit)
        .map_err(|e| e.to_string())?;
    if pending.is_empty() {
        return Ok(0);
    }

    let now = chrono::Utc::now().to_rfc3339();
    let chunk_size = 32;
    let mut written = 0usize;
    for chunk in pending.chunks(chunk_size) {
        let refs: Vec<&str> = chunk.iter().map(|p| p.text.as_str()).collect();
        let vecs = encoder.encode_passages(&refs)?;
        for (rec, vec) in chunk.iter().zip(vecs.iter()) {
            let blob = encode_slice_f32_le(vec);
            conn.execute(
                "INSERT OR REPLACE INTO semantic_vectors
                    (owner_id, kind, id, model_id, dim, content_hash, vec_blob, updated_at)
                 VALUES (?1,?2,?3,?4,?5,?6,?7,?8)",
                params![
                    owner_id,
                    rec.kind,
                    rec.id,
                    encoder.model_id(),
                    encoder.dim() as i64,
                    rec.hash,
                    blob,
                    now
                ],
            )
            .map_err(|e| e.to_string())?;
            written += 1;
        }
    }
    Ok(written)
}

/// Query exact L2-normalized cosine scores across all indexed objects of `allowed_kinds`.
pub fn score_semantic_vectors(
    conn: &Connection,
    owner_id: &str,
    query: &str,
    encoder: &OnnxSemanticEncoder,
    allowed_kinds: Option<&HashSet<&str>>,
    min_score: f32,
) -> Result<HashMap<(String, String), f32>, String> {
    let q = query.trim();
    if q.is_empty() {
        return Ok(HashMap::new());
    }
    ensure_semantic_vectors_table(conn).map_err(|e| e.to_string())?;
    let q_vec = encoder.encode_query(q)?;

    let mut out = HashMap::new();
    let mut stmt = conn
        .prepare(
            "SELECT kind, id, vec_blob FROM semantic_vectors
             WHERE owner_id=?1 AND model_id=?2 AND dim=?3",
        )
        .map_err(|e| e.to_string())?;
    let rows = stmt
        .query_map(
            params![owner_id, encoder.model_id(), encoder.dim() as i64],
            |r| Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?, r.get::<_, Vec<u8>>(2)?)),
        )
        .map_err(|e| e.to_string())?;
    for row in rows.flatten() {
        if let Some(kinds) = allowed_kinds {
            if !kinds.contains(row.0.as_str()) {
                continue;
            }
        }
        let s = dot_f32_le(&q_vec, &row.2);
        if s >= min_score {
            out.insert((row.0, row.1), s);
        }
    }
    Ok(out)
}

pub fn semantic_index_stats(conn: &Connection, owner_id: &str, model_id: &str) -> (usize, usize) {
    let _ = ensure_semantic_vectors_table(conn);
    let indexed: i64 = conn
        .query_row(
            "SELECT COUNT(*) FROM semantic_vectors WHERE owner_id=?1 AND model_id=?2",
            params![owner_id, model_id],
            |r| r.get(0),
        )
        .unwrap_or(0);
    let pending = collect_pending_for_owner(conn, owner_id, model_id, 500)
        .map(|v| v.len())
        .unwrap_or(0);
    (indexed.max(0) as usize, pending)
}
