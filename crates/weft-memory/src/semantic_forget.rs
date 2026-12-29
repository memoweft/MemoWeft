//! Cross-lingual semantic forget sweep and complete World evidence/entity/episode scrubbing.
//!
//! Ensures forgetting a fact in one language (e.g. Chinese "忘掉我冷备份硬盘在 Z 盘")
//! also scrubs semantically equivalent cross-lingual or paraphrased records (e.g. English
//! episode/evidence "Where do I keep my cold archive backups?" / "mounted as the Z: drive"),
//! sets `world_evidence.deleted_at` on exclusively-supporting/matched evidences, invalidates
//! orphaned `world_entities`, and cascades retraction to derived `higher_order_principle`s —
//! without touching unrelated memories.

use crate::semantic_onnx::OnnxSemanticEncoder;
use crate::world_currentness::{invalidate_dependent_commitments_tx, linked_evidence_ids};
use crate::world_forget::{
    cascade_retract_principles_for_cognition_tx, cascade_retract_principles_for_evidence_tx,
};
use chrono::Utc;
use regex::Regex;
use rusqlite::{params, Connection, OptionalExtension, Transaction};
use std::collections::{HashMap, HashSet};
use std::sync::LazyLock;
use uuid::Uuid;
use weft_storage::world_schema::current_world_revision;

static PRESERVE_SPLIT_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)(?:[，,;；]\s*(?:保留|不要删|别删|别动|但是保留|但保留|同时保留|并保留|其他|其余|别的|另外|除了)|(?:其他|其余)(?:信息|记忆|内容|偏好)?[（(]?[^）)]*[）)]?保留|(?:保留|不要删|别删|别动)(?:其他|其余|别的)|(?:keep|preserve|except|do not delete)\b)").unwrap()
});

static FORGET_FRAME_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)(?:请|帮我|麻烦|请你|彻底|完全|永远|全部|所有|一切|只|仅仅|单独|忘掉|忘记|删除|删掉|清除|抹除|移除|关于|有关|以后再也不要再提它?|以后不要再提它?|再也不要提它?|不要再提它?|别再提它?|不要再记|别再记|不要记|别记|不再记|的所有记忆|的记忆|的记录|的信息|这件事|这个事|的事|please|completely|permanently|only|just|forget\s+(?:about\s+|that\s+)?|delete\s+(?:all\s+|any\s+)?(?:memories\s+(?:about\s+)?)?|remove\s+|erase\s+|clear\s+)").unwrap()
});

static IPV4_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"\b(?:[0-9]{1,3}\.){3}[0-9]{1,3}\b").unwrap());

#[derive(Debug, Clone, Default)]
pub struct SemanticForgetCounts {
    pub deleted_memories: usize,
    pub deleted_episodes: usize,
    pub retracted_world_items: usize,
    pub evidences_deleted: usize,
    pub entities_invalidated: usize,
}

impl SemanticForgetCounts {
    pub fn total_world(&self) -> usize {
        self.retracted_world_items + self.evidences_deleted + self.entities_invalidated
    }
}

/// Strip preservation clauses ("其他信息保留不要删") and forget-command framing while keeping
/// the natural target phrase intact for high-accuracy cross-lingual ONNX embedding lookup.
pub fn clean_semantic_forget_query(raw: &str) -> Option<String> {
    let head = match PRESERVE_SPLIT_RE.find(raw) {
        Some(m) => &raw[..m.start()],
        None => raw,
    };
    let stripped = FORGET_FRAME_RE.replace_all(head, " ");
    let collapsed = stripped
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .trim_matches(|c: char| matches!(c, '，' | '。' | ',' | '.' | '；' | ';' | '：' | ':' | '!' | '！' | '?' | '？'))
        .trim()
        .to_string();
    if collapsed.chars().count() < 3 {
        None
    } else {
        Some(collapsed)
    }
}

/// Guard against deleting a record with a distinct IPv4 address when forgetting a specific IP
/// (e.g., forgetting `192.168.88.77` must never semantically touch `192.168.88.99`).
pub(crate) fn has_conflicting_ip(query: &str, candidate: &str) -> bool {
    let q_ips: HashSet<&str> = IPV4_RE.find_iter(query).map(|m| m.as_str()).collect();
    if q_ips.is_empty() {
        return false;
    }
    let c_ips: HashSet<&str> = IPV4_RE.find_iter(candidate).map(|m| m.as_str()).collect();
    !c_ips.is_empty() && q_ips.is_disjoint(&c_ips)
}

/// Flush pending ONNX vectors for `owner_id` (so fresh cross-lingual turns are indexed before
/// forgetting) and score all indexed vectors against the cleaned forget query.
pub fn collect_semantic_forget_hits(
    conn: &Connection,
    owner_id: &str,
    raw_query: &str,
    encoder: &OnnxSemanticEncoder,
) -> HashMap<(String, String), f32> {
    let Some(sem_q) = clean_semantic_forget_query(raw_query) else {
        return HashMap::new();
    };
    let _ = crate::semantic_index::index_pending_semantic_vectors(conn, owner_id, encoder, 64);
    let min_score = encoder.spec().forget_min_score();
    crate::semantic_index::score_semantic_vectors(conn, owner_id, &sem_q, encoder, None, min_score)
        .unwrap_or_default()
}

/// Apply pre-scored semantic forget hits inside an active SQLite transaction.
/// Also accepts deterministic scores directly in tests without requiring ONNX weights.
#[allow(clippy::too_many_arguments)]
pub fn apply_semantic_forget_hits_tx(
    tx: &Transaction<'_>,
    owner_id: &str,
    raw_query: &str,
    hits: &HashMap<(String, String), f32>,
    skip_memory_ids: &HashSet<String>,
    skip_cognition_ids: &HashSet<String>,
    already_redacted_episodes: &HashSet<String>,
    candidate_evidences: &mut HashSet<String>,
    affected_entities: &mut HashSet<String>,
    reason: &str,
) -> rusqlite::Result<SemanticForgetCounts> {
    let mut counts = SemanticForgetCounts::default();
    if hits.is_empty() {
        return Ok(counts);
    }
    let sem_q = clean_semantic_forget_query(raw_query).unwrap_or_else(|| raw_query.trim().to_string());
    let now = Utc::now().to_rfc3339();
    let _ = crate::semantic_index::ensure_semantic_vectors_table(tx);
    let _ = crate::vectors::ensure_vectors_table(tx);

    let mut ordered: Vec<(&(String, String), f32)> = hits.iter().map(|(k, &v)| (k, v)).collect();
    ordered.sort_by(|a, b| b.1.total_cmp(&a.1));

    for ((kind, id), _score) in ordered {
        match kind.as_str() {
            "episode" => {
                if already_redacted_episodes.contains(id) {
                    continue;
                }
                let row: Option<(String, String, String, String, String, Option<String>)> = tx
                    .query_row(
                        "SELECT topic, summary, user_quote, assistant_outcome, session_id, event_id FROM episodes WHERE owner_id=?1 AND id=?2",
                        params![owner_id, id],
                        |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?, r.get(4)?, r.get(5)?)),
                    )
                    .optional()?;
                let Some((topic, summary, quote, outcome, session_id, event_id)) = row else {
                    continue;
                };
                let combined = format!("{topic} {summary} {quote} {outcome}");
                if has_conflicting_ip(&sem_q, &combined) {
                    continue;
                }
                collect_same_turn_evidences_tx(tx, owner_id, &session_id, event_id.as_deref(), &quote, &summary, candidate_evidences)?;
                let n = tx.execute(
                    "DELETE FROM episodes WHERE owner_id=?1 AND id=?2",
                    params![owner_id, id],
                )?;
                tx.execute("DELETE FROM episodes_fts WHERE owner_id=?1 AND id=?2", params![owner_id, id])?;
                crate::vectors::delete_memory_vector(tx, owner_id, "episode", id);
                tx.execute("DELETE FROM semantic_vectors WHERE owner_id=?1 AND kind='episode' AND id=?2", params![owner_id, id])?;
                counts.deleted_episodes += n;
            }
            "evidence" => {
                let raw: Option<String> = tx
                    .query_row(
                        "SELECT raw_content FROM world_evidence WHERE owner_id=?1 AND id=?2 AND deleted_at IS NULL",
                        params![owner_id, id],
                        |r| r.get(0),
                    )
                    .optional()?;
                let Some(raw) = raw else { continue };
                if has_conflicting_ip(&sem_q, &raw) {
                    continue;
                }
                candidate_evidences.insert(id.clone());
            }
            "world_cognition" => {
                if skip_cognition_ids.contains(id) {
                    continue;
                }
                let row: Option<(String, String)> = tx
                    .query_row(
                        "SELECT target_id, content FROM world_cognitions WHERE owner_id=?1 AND id=?2 AND invalid_at IS NULL AND status != 'retracted'",
                        params![owner_id, id],
                        |r| Ok((r.get(0)?, r.get(1)?)),
                    )
                    .optional()?;
                let Some((target_id, content)) = row else { continue };
                if has_conflicting_ip(&sem_q, &content) {
                    continue;
                }
                for eid in linked_evidence_ids(tx, owner_id, "cognition", id)? {
                    candidate_evidences.insert(eid);
                }
                if target_id != "self" {
                    affected_entities.insert(target_id);
                }
                let changed = tx.execute(
                    "UPDATE world_cognitions SET status='retracted', invalid_at=?3, transition_reason=?4, updated_at=?3
                     WHERE owner_id=?1 AND id=?2 AND invalid_at IS NULL",
                    params![owner_id, id, now, reason],
                )?;
                tx.execute("DELETE FROM world_cognitions_fts WHERE owner_id=?1 AND id=?2", params![owner_id, id])?;
                tx.execute("DELETE FROM semantic_vectors WHERE owner_id=?1 AND kind='world_cognition' AND id=?2", params![owner_id, id])?;
                tx.execute("DELETE FROM memory_vectors WHERE owner_id=?1 AND kind='world_cognition' AND id=?2", params![owner_id, id])?;
                if changed > 0 {
                    let tid = format!("trn-{}", Uuid::new_v4().simple());
                    let rev = current_world_revision(tx, owner_id).unwrap_or(1) as i64;
                    tx.execute(
                        "INSERT INTO world_transitions (owner_id, id, object_kind, prior_item_id, replacement_item_id, transition_kind, reason, evidence_id, world_revision, created_at)
                         VALUES (?1,?2,'cognition',?3,NULL,'retract',?4,NULL,?5,?6)",
                        params![owner_id, tid, id, reason, rev, now],
                    )?;
                    counts.retracted_world_items +=
                        changed + cascade_retract_principles_for_cognition_tx(tx, owner_id, id, &now)?;
                }
            }
            "world_relationship" => {
                let row: Option<(String, String, String)> = tx
                    .query_row(
                        "SELECT source_entity_id, target_entity_id, content FROM world_relationships WHERE owner_id=?1 AND id=?2 AND invalid_at IS NULL",
                        params![owner_id, id],
                        |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)),
                    )
                    .optional()?;
                let Some((src, dst, content)) = row else { continue };
                if has_conflicting_ip(&sem_q, &content) {
                    continue;
                }
                for eid in linked_evidence_ids(tx, owner_id, "relationship", id)? {
                    candidate_evidences.insert(eid);
                }
                if src != "self" {
                    affected_entities.insert(src);
                }
                if dst != "self" {
                    affected_entities.insert(dst);
                }
                let changed = tx.execute(
                    "UPDATE world_relationships SET status='retracted', invalid_at=?3, updated_at=?3 WHERE owner_id=?1 AND id=?2 AND invalid_at IS NULL",
                    params![owner_id, id, now],
                )?;
                tx.execute("DELETE FROM semantic_vectors WHERE owner_id=?1 AND kind='world_relationship' AND id=?2", params![owner_id, id])?;
                counts.retracted_world_items += changed;
            }
            "world_event" => {
                let content: Option<String> = tx
                    .query_row(
                        "SELECT content FROM world_events WHERE owner_id=?1 AND id=?2 AND invalid_at IS NULL",
                        params![owner_id, id],
                        |r| r.get(0),
                    )
                    .optional()?;
                let Some(content) = content else { continue };
                if has_conflicting_ip(&sem_q, &content) {
                    continue;
                }
                for eid in linked_evidence_ids(tx, owner_id, "event", id)? {
                    candidate_evidences.insert(eid);
                }
                let changed = tx.execute(
                    "UPDATE world_events SET invalid_at=?3, updated_at=?3 WHERE owner_id=?1 AND id=?2 AND invalid_at IS NULL",
                    params![owner_id, id, now],
                )?;
                tx.execute("DELETE FROM semantic_vectors WHERE owner_id=?1 AND kind='world_event' AND id=?2", params![owner_id, id])?;
                counts.retracted_world_items += changed;
            }
            "world_entity" | "entity" => {
                affected_entities.insert(id.clone());
            }
            mem_kind => {
                if skip_memory_ids.contains(id) {
                    continue;
                }
                let text: Option<String> = tx
                    .query_row(
                        "SELECT text FROM memories WHERE owner_id=?1 AND kind=?2 AND id=?3",
                        params![owner_id, mem_kind, id],
                        |r| r.get(0),
                    )
                    .optional()?;
                let Some(text) = text else { continue };
                if has_conflicting_ip(&sem_q, &text) {
                    continue;
                }
                let n = tx.execute(
                    "DELETE FROM memories WHERE owner_id=?1 AND kind=?2 AND id=?3",
                    params![owner_id, mem_kind, id],
                )?;
                tx.execute(
                    "DELETE FROM memories_fts WHERE owner_id=?1 AND kind=?2 AND id=?3",
                    params![owner_id, mem_kind, id],
                )?;
                crate::vectors::delete_memory_vector(tx, owner_id, mem_kind, id);
                tx.execute(
                    "DELETE FROM semantic_vectors WHERE owner_id=?1 AND kind=?2 AND id=?3",
                    params![owner_id, mem_kind, id],
                )?;
                counts.deleted_memories += n;
            }
        }
    }
    Ok(counts)
}

/// Find any active `world_evidence` rows originating from the exact same turn as a deleted episode
/// (matched by `origin_id == episode.event_id` or same `session_id` with identical user quote/summary).
pub(crate) fn collect_same_turn_evidences_tx(
    tx: &Transaction<'_>,
    owner_id: &str,
    session_id: &str,
    event_id: Option<&str>,
    user_quote: &str,
    summary: &str,
    out: &mut HashSet<String>,
) -> rusqlite::Result<()> {
    let ev_opt = event_id.map(str::trim).filter(|s| !s.is_empty());
    let sid = session_id.trim();
    let quote = user_quote.trim();
    let sum = summary.trim();
    if ev_opt.is_none() && (sid.is_empty() || (quote.is_empty() && sum.is_empty())) {
        return Ok(());
    }
    let mut st = tx.prepare(
        "SELECT id FROM world_evidence
         WHERE owner_id=?1 AND deleted_at IS NULL AND (
             (?2 IS NOT NULL AND origin_id=?2)
             OR (?3 != '' AND session_id=?3 AND (
                 (?4 != '' AND raw_content=?4)
                 OR (?5 != '' AND (raw_content=?5 OR summary=?5))
             ))
         )",
    )?;
    for eid in st
        .query_map(params![owner_id, ev_opt, sid, quote, sum], |r| r.get::<_, String>(0))?
        .flatten()
    {
        out.insert(eid);
    }
    Ok(())
}

/// Scrub candidate `world_evidence` rows: always purge `semantic_vectors` & cascade principles;
/// when an evidence has ZERO surviving active dependents (cognitions/relationships/events/commitments),
/// mark `deleted_at = now`, revoke all read/inference permissions, delete `world_evidence_fts`,
/// and queue any linked entities for orphan invalidation.
pub fn scrub_candidate_evidences_tx(
    tx: &Transaction<'_>,
    owner_id: &str,
    evidence_ids: &HashSet<String>,
    affected_entities: &mut HashSet<String>,
    reason: &str,
) -> rusqlite::Result<(usize, usize)> {
    if evidence_ids.is_empty() {
        return Ok((0, 0));
    }
    let now = Utc::now().to_rfc3339();
    let _ = crate::semantic_index::ensure_semantic_vectors_table(tx);
    let mut deleted_ev = 0usize;
    let mut cascaded_principles = 0usize;

    for ev_id in evidence_ids {
        tx.execute(
            "DELETE FROM semantic_vectors WHERE owner_id=?1 AND kind='evidence' AND id=?2",
            params![owner_id, ev_id],
        )?;
        cascaded_principles += cascade_retract_principles_for_evidence_tx(tx, owner_id, ev_id, &now)?;

        let surviving_world: i64 = tx.query_row(
            "SELECT
                (SELECT COUNT(*) FROM world_item_evidence l
                 JOIN world_cognitions c ON c.owner_id=l.owner_id AND c.id=l.item_id
                 WHERE l.owner_id=?1 AND l.object_kind='cognition' AND l.evidence_id=?2
                   AND c.invalid_at IS NULL AND c.status != 'retracted')
              + (SELECT COUNT(*) FROM world_item_evidence l
                 JOIN world_relationships r ON r.owner_id=l.owner_id AND r.id=l.item_id
                 WHERE l.owner_id=?1 AND l.object_kind='relationship' AND l.evidence_id=?2
                   AND r.invalid_at IS NULL AND r.status != 'retracted')
              + (SELECT COUNT(*) FROM world_item_evidence l
                 JOIN world_events e ON e.owner_id=l.owner_id AND e.id=l.item_id
                 WHERE l.owner_id=?1 AND l.object_kind='event' AND l.evidence_id=?2
                   AND e.invalid_at IS NULL)",
            params![owner_id, ev_id],
            |r| r.get(0),
        )?;
        let surviving_commitments: i64 = {
            let mut st = tx.prepare(
                "SELECT dependency_evidence_ids_json FROM world_commitments WHERE owner_id=?1 AND status='active'",
            )?;
            let count = st
                .query_map(params![owner_id], |r| r.get::<_, String>(0))?
                .flatten()
                .filter(|raw| {
                    serde_json::from_str::<Vec<String>>(raw)
                        .map(|deps| deps.iter().any(|d| d == ev_id))
                        .unwrap_or(false)
                })
                .count();
            count as i64
        };

        if surviving_world == 0 && surviving_commitments == 0 {
            let linked_ents: Vec<String> = {
                let mut st = tx.prepare(
                    "SELECT item_id FROM world_item_evidence
                     WHERE owner_id=?1 AND object_kind='entity' AND evidence_id=?2",
                )?;
                let rows = st.query_map(params![owner_id, ev_id], |r| r.get(0))?.flatten().collect();
                rows
            };
            for ent_id in linked_ents {
                if ent_id != "self" {
                    affected_entities.insert(ent_id);
                }
            }
            let n = tx.execute(
                "UPDATE world_evidence SET deleted_at=?3, allow_local_read=0, allow_cloud_read=0, allow_inference=0
                 WHERE owner_id=?1 AND id=?2 AND deleted_at IS NULL",
                params![owner_id, ev_id, now],
            )?;
            tx.execute(
                "DELETE FROM world_evidence_fts WHERE owner_id=?1 AND id=?2",
                params![owner_id, ev_id],
            )?;
            let _ = invalidate_dependent_commitments_tx(tx, owner_id, ev_id, reason, &now)?;
            deleted_ev += n;
        }
    }
    Ok((deleted_ev, cascaded_principles))
}

/// Invalidate any affected `world_entities` that now have ZERO surviving active cognitions or relationships,
/// purging their vector entries as well.
pub fn scrub_orphaned_entities_tx(
    tx: &Transaction<'_>,
    owner_id: &str,
    entity_ids: &HashSet<String>,
) -> rusqlite::Result<usize> {
    if entity_ids.is_empty() {
        return Ok(0);
    }
    let now = Utc::now().to_rfc3339();
    let _ = crate::semantic_index::ensure_semantic_vectors_table(tx);
    let _ = crate::vectors::ensure_vectors_table(tx);
    let mut invalidated = 0usize;
    for eid in entity_ids {
        if eid == "self" || eid.trim().is_empty() {
            continue;
        }
        let refs: i64 = tx.query_row(
            "SELECT (SELECT COUNT(*) FROM world_cognitions WHERE owner_id=?1 AND target_id=?2 AND invalid_at IS NULL AND status != 'retracted')
                  + (SELECT COUNT(*) FROM world_relationships WHERE owner_id=?1 AND (source_entity_id=?2 OR target_entity_id=?2) AND invalid_at IS NULL AND status != 'retracted')",
            params![owner_id, eid],
            |r| r.get(0),
        )?;
        if refs == 0 {
            let n = tx.execute(
                "UPDATE world_entities SET invalid_at=?3, updated_at=?3 WHERE owner_id=?1 AND id=?2 AND invalid_at IS NULL",
                params![owner_id, eid, now],
            )?;
            tx.execute(
                "DELETE FROM semantic_vectors WHERE owner_id=?1 AND kind IN ('world_entity','entity') AND id=?2",
                params![owner_id, eid],
            )?;
            tx.execute(
                "DELETE FROM memory_vectors WHERE owner_id=?1 AND kind IN ('world_entity','entity') AND id=?2",
                params![owner_id, eid],
            )?;
            invalidated += n;
        }
    }
    Ok(invalidated)
}
