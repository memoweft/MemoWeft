//! Phase 4 World forgetting, hard-deleted origin tombstones, and non-colliding suppression guards.

use crate::suppression::text_matches_terms;
use crate::world_currentness::invalidate_dependent_commitments_tx;
use chrono::Utc;
use rusqlite::{params, Connection, OptionalExtension, Transaction};
use std::collections::HashSet;
use uuid::Uuid;
use weft_core::crypto::sha256_hex;
use weft_storage::world_schema::advance_world_revision;

#[derive(Debug, Clone, Default)]
pub struct WorldForgetCounts {
    pub cognitions_retracted: usize,
    pub relationships_retracted: usize,
    pub events_retracted: usize,
    pub commitments_invalidated: usize,
}

impl WorldForgetCounts {
    pub fn total(&self) -> usize {
        self.cognitions_retracted
            + self.relationships_retracted
            + self.events_retracted
            + self.commitments_invalidated
    }
}

pub fn hash_origin(owner_id: &str, origin_id: &str) -> String {
    sha256_hex(format!("{owner_id}:{origin_id}").as_bytes())
}

pub fn record_hard_deleted_origin_tx(
    tx: &Transaction<'_>,
    owner_id: &str,
    origin_id: &str,
    reason: &str,
) -> rusqlite::Result<()> {
    let trimmed = origin_id.trim();
    if trimmed.is_empty() {
        return Ok(());
    }
    let oh = hash_origin(owner_id, trimmed);
    let now = Utc::now().to_rfc3339();
    tx.execute(
        "INSERT OR REPLACE INTO world_hard_deleted_origins (owner_id, origin_hash, evidence_id, deleted_at)
         VALUES (?1, ?2, ?3, ?4)",
        params![owner_id, oh, reason, now],
    )?;
    Ok(())
}

pub fn is_origin_hard_deleted(
    conn: &Connection,
    owner_id: &str,
    origin_id: &str,
) -> rusqlite::Result<bool> {
    let trimmed = origin_id.trim();
    if trimmed.is_empty() {
        return Ok(false);
    }
    let oh = hash_origin(owner_id, trimmed);
    conn.query_row(
        "SELECT EXISTS(SELECT 1 FROM world_hard_deleted_origins WHERE owner_id=?1 AND origin_hash=?2)",
        params![owner_id, oh],
        |r| r.get(0),
    )
}

/// Filter candidate suppression terms against OTHER surviving active memories, cognitions, and
/// entity names so forgetting a single fact/item NEVER collaterally suppresses unrelated facts
/// (e.g., deleting mixed "大麦茶 + 织星计划-V9" never hides surviving "织星计划-V9", and forgetting
/// "小岚喝拿铁" never bans the entity name "小岚").
pub(crate) fn filter_non_colliding_terms_tx(
    tx: &Transaction<'_>,
    owner_id: &str,
    raw_query: &str,
    raw_terms: &[String],
    skip_memory_ids: &HashSet<String>,
    skip_cognition_ids: &HashSet<String>,
) -> Vec<String> {
    if raw_terms.is_empty() {
        return Vec::new();
    }
    let query_norm = raw_query.trim().to_lowercase();

    // 1. Gather active surviving entity names (protected unless the query is ONLY that bare name).
    let entity_names: HashSet<String> = tx
        .prepare("SELECT canonical_name FROM world_entities WHERE owner_id=?1 AND invalid_at IS NULL")
        .and_then(|mut st| {
            let set = st
                .query_map(params![owner_id], |r| r.get::<_, String>(0))?
                .flatten()
                .map(|s| s.trim().to_lowercase())
                .filter(|s| !s.is_empty())
                .collect();
            Ok(set)
        })
        .unwrap_or_default();

    // 2. Gather OTHER surviving active durable memories and cognitions.
    let mut surviving_texts: Vec<String> = Vec::new();
    if let Ok(mut st) = tx.prepare(
        "SELECT id, text FROM memories WHERE owner_id=?1 AND muted=0 AND expired=0 AND kind!='episode'",
    ) {
        if let Ok(rows) = st.query_map(params![owner_id], |r| Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?))) {
            for (id, txt) in rows.flatten() {
                if !skip_memory_ids.contains(&id) {
                    surviving_texts.push(txt.to_lowercase());
                }
            }
        }
    }
    if let Ok(mut st) = tx.prepare(
        "SELECT id, content FROM world_cognitions WHERE owner_id=?1 AND invalid_at IS NULL AND status='active'",
    ) {
        if let Ok(rows) = st.query_map(params![owner_id], |r| Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?))) {
            for (id, txt) in rows.flatten() {
                if !skip_cognition_ids.contains(&id) {
                    surviving_texts.push(txt.to_lowercase());
                }
            }
        }
    }

    let is_id_only_delete = query_norm.is_empty();
    let mut out: Vec<String> = Vec::new();
    let mut seen: HashSet<String> = HashSet::new();
    for term in raw_terms {
        let low = term.trim().to_lowercase();
        if low.is_empty() || !seen.insert(low.clone()) {
            continue;
        }
        // Protect surviving entity names whenever the forget target is a richer statement about them.
        if entity_names.contains(&low) && (is_id_only_delete || query_norm.chars().count() > low.chars().count() + 1) {
            continue;
        }
        // Check collision against surviving unrelated memories/cognitions.
        let collides_surviving = surviving_texts.iter().any(|s| s.contains(&low));
        if collides_surviving && (is_id_only_delete || low.chars().count() <= 4) {
            continue;
        }
        out.push(term.clone());
    }

    // Also try entity-stripped predicate extraction (e.g., "小岚喝拿铁" -> "喝拿铁" / "拿铁")
    // ONLY when the predicate does not collide with surviving memories!
    for term in raw_terms {
        let mut stripped = term.trim().to_string();
        for ent in &entity_names {
            if !ent.is_empty() && stripped.to_lowercase().starts_with(ent) {
                let tail = stripped[ent.len()..].trim().trim_start_matches('的').trim();
                if tail.chars().count() >= 2 {
                    stripped = tail.to_string();
                }
            }
        }
        let stripped_verb = stripped
            .trim_start_matches(|c| matches!(c, '喝' | '吃' | '爱' | '用' | '住' | '在'))
            .trim()
            .to_string();
        for cand in [stripped, stripped_verb] {
            let clow = cand.to_lowercase();
            let cjk = cand.chars().any(|c| ('\u{4e00}'..='\u{9fff}').contains(&c));
            let min_len = if cjk { 2 } else { 3 };
            if cand.chars().count() < min_len || entity_names.contains(&clow) {
                continue;
            }
            if matches!(clow.as_str(), "花店" | "咖啡" | "茶水" | "饮品" | "饮料" | "习惯" | "偏好" | "公司" | "项目" | "地址" | "位置") {
                continue;
            }
            if !surviving_texts.iter().any(|s| s.contains(&clow)) && seen.insert(clow) {
                out.push(cand);
            }
        }
    }
    out
}

/// Immediately retract EVERY active `higher_order_principle` cognition linked to `evidence_id`
/// in `world_item_evidence`, purging FTS5 + semantic/memory vectors so zero ghost bias remains.
pub(crate) fn cascade_retract_principles_for_evidence_tx(
    tx: &Transaction<'_>,
    owner_id: &str,
    evidence_id: &str,
    now: &str,
) -> rusqlite::Result<usize> {
    let _ = crate::semantic_index::ensure_semantic_vectors_table(tx);
    let _ = crate::vectors::ensure_vectors_table(tx);
    let mut st = tx.prepare(
        "SELECT DISTINCT c.id FROM world_cognitions c
         JOIN world_item_evidence l ON l.owner_id=c.owner_id AND l.object_kind='cognition' AND l.item_id=c.id
         WHERE c.owner_id=?1 AND l.evidence_id=?2
           AND c.content_type='higher_order_principle' AND c.invalid_at IS NULL AND c.status != 'retracted'",
    )?;
    let ids: Vec<String> = st.query_map(params![owner_id, evidence_id], |r| r.get(0))?.flatten().collect();
    let mut count = 0usize;
    for pid in ids {
        count += retract_principle_tx(tx, owner_id, &pid, Some(evidence_id), now)?;
    }
    Ok(count)
}

/// Immediately retract EVERY active `higher_order_principle` synthesized from `cognition_id`
/// (either via `world_transitions` `synthesize` link or shared supporting evidence).
pub(crate) fn cascade_retract_principles_for_cognition_tx(
    tx: &Transaction<'_>,
    owner_id: &str,
    cognition_id: &str,
    now: &str,
) -> rusqlite::Result<usize> {
    let _ = crate::semantic_index::ensure_semantic_vectors_table(tx);
    let _ = crate::vectors::ensure_vectors_table(tx);
    let mut st = tx.prepare(
        "SELECT DISTINCT c.id FROM world_cognitions c
         WHERE c.owner_id=?1 AND c.id!=?2 AND c.content_type='higher_order_principle'
           AND c.invalid_at IS NULL AND c.status != 'retracted'
           AND (EXISTS (
                    SELECT 1 FROM world_transitions t
                    WHERE t.owner_id=c.owner_id AND t.object_kind='cognition'
                      AND t.transition_kind='synthesize' AND t.prior_item_id=?2 AND t.replacement_item_id=c.id
                ) OR EXISTS (
                    SELECT 1 FROM world_item_evidence a
                    JOIN world_item_evidence b ON b.owner_id=a.owner_id AND b.evidence_id=a.evidence_id
                    WHERE a.owner_id=c.owner_id AND a.object_kind='cognition' AND a.item_id=?2
                      AND b.object_kind='cognition' AND b.item_id=c.id AND b.relation='synthesized_from'
                ))",
    )?;
    let ids: Vec<String> = st.query_map(params![owner_id, cognition_id], |r| r.get(0))?.flatten().collect();
    let mut count = 0usize;
    for pid in ids {
        count += retract_principle_tx(tx, owner_id, &pid, None, now)?;
    }
    Ok(count)
}

fn retract_principle_tx(
    tx: &Transaction<'_>, owner_id: &str, pid: &str, evidence_id: Option<&str>, now: &str,
) -> rusqlite::Result<usize> {
    let changed = tx.execute(
        "UPDATE world_cognitions SET status='retracted', invalid_at=?3, transition_reason='source_evidence_retracted', updated_at=?3
         WHERE owner_id=?1 AND id=?2 AND invalid_at IS NULL",
        params![owner_id, pid, now],
    )?;
    tx.execute("DELETE FROM world_cognitions_fts WHERE owner_id=?1 AND id=?2", params![owner_id, pid])?;
    tx.execute("DELETE FROM semantic_vectors WHERE owner_id=?1 AND kind='world_cognition' AND id=?2", params![owner_id, pid])?;
    tx.execute("DELETE FROM memory_vectors WHERE owner_id=?1 AND kind='world_cognition' AND id=?2", params![owner_id, pid])?;
    if changed > 0 {
        let tid = format!("trn-{}", Uuid::new_v4().simple());
        let rev = weft_storage::world_schema::current_world_revision(tx, owner_id).unwrap_or(1) as i64;
        tx.execute(
            "INSERT INTO world_transitions (owner_id, id, object_kind, prior_item_id, replacement_item_id, transition_kind, reason, evidence_id, world_revision, created_at)
             VALUES (?1,?2,'cognition',?3,NULL,'retract','source_evidence_retracted',?4,?5,?6)",
            params![owner_id, tid, pid, evidence_id, rev, now],
        )?;
    }
    Ok(changed)
}

/// Retract all active World cognitions, relationships, events, and commitments matching `terms`,
/// purging their FTS5 and semantic_vectors rows, scrubbing exclusively-supporting evidences and
/// orphaned entities, and recording explicit `retract` transitions.
pub(crate) fn retract_world_items_for_terms_tx(
    tx: &Transaction<'_>,
    owner_id: &str,
    terms: &[String],
    reason: &str,
) -> rusqlite::Result<WorldForgetCounts> {
    let mut counts = WorldForgetCounts::default();
    if terms.is_empty() { return Ok(counts); }
    let now = Utc::now().to_rfc3339();
    let _ = crate::semantic_index::ensure_semantic_vectors_table(tx);
    let _ = crate::vectors::ensure_vectors_table(tx);
    let mut candidate_evidences: HashSet<String> = HashSet::new();
    let mut affected_entities: HashSet<String> = HashSet::new();

    // 1. World Cognitions (+ zero-ghost-bias principle cascade)
    let cogs: Vec<(String, String, String)> = tx
        .prepare("SELECT id, target_id, content FROM world_cognitions WHERE owner_id=?1 AND invalid_at IS NULL")?
        .query_map(params![owner_id], |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)))?.flatten().collect();
    for (id, target_id, content) in cogs {
        if !text_matches_terms(&content, terms) { continue; }
        for eid in crate::world_currentness::linked_evidence_ids(tx, owner_id, "cognition", &id)? {
            candidate_evidences.insert(eid);
        }
        if target_id != "self" { affected_entities.insert(target_id); }
        tx.execute("UPDATE world_cognitions SET status='retracted', invalid_at=?3, transition_reason=?4, updated_at=?3 WHERE owner_id=?1 AND id=?2", params![owner_id, id, now, reason])?;
        tx.execute("DELETE FROM world_cognitions_fts WHERE owner_id=?1 AND id=?2", params![owner_id, id])?;
        tx.execute("DELETE FROM semantic_vectors WHERE owner_id=?1 AND kind='world_cognition' AND id=?2", params![owner_id, id])?;
        tx.execute("DELETE FROM memory_vectors WHERE owner_id=?1 AND kind='world_cognition' AND id=?2", params![owner_id, id])?;
        let tid = format!("trn-{}", Uuid::new_v4().simple());
        let rev_now = weft_storage::world_schema::current_world_revision(tx, owner_id).unwrap_or(1) as i64;
        tx.execute(
            "INSERT INTO world_transitions (owner_id, id, object_kind, prior_item_id, replacement_item_id, transition_kind, reason, evidence_id, world_revision, created_at)
             VALUES (?1,?2,'cognition',?3,NULL,'retract',?4,NULL,?5,?6)",
            params![owner_id, tid, id, reason, rev_now, now],
        )?;
        counts.cognitions_retracted += 1 + cascade_retract_principles_for_cognition_tx(tx, owner_id, &id, &now)?;
    }

    // 2. World Relationships
    let rels: Vec<(String, String, String, String)> = tx
        .prepare("SELECT id, source_entity_id, target_entity_id, content FROM world_relationships WHERE owner_id=?1 AND invalid_at IS NULL")?
        .query_map(params![owner_id], |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?)))?.flatten().collect();
    for (id, src, dst, content) in rels {
        if !text_matches_terms(&content, terms) { continue; }
        for eid in crate::world_currentness::linked_evidence_ids(tx, owner_id, "relationship", &id)? {
            candidate_evidences.insert(eid);
        }
        if src != "self" { affected_entities.insert(src); }
        if dst != "self" { affected_entities.insert(dst); }
        tx.execute("UPDATE world_relationships SET status='retracted', invalid_at=?3, updated_at=?3 WHERE owner_id=?1 AND id=?2", params![owner_id, id, now])?;
        tx.execute("DELETE FROM semantic_vectors WHERE owner_id=?1 AND kind='world_relationship' AND id=?2", params![owner_id, id])?;
        counts.relationships_retracted += 1;
    }

    // 3. World Events
    let evs: Vec<(String, String)> = tx
        .prepare("SELECT id, content FROM world_events WHERE owner_id=?1 AND invalid_at IS NULL")?
        .query_map(params![owner_id], |r| Ok((r.get(0)?, r.get(1)?)))?.flatten().collect();
    for (id, content) in evs {
        if !text_matches_terms(&content, terms) { continue; }
        for eid in crate::world_currentness::linked_evidence_ids(tx, owner_id, "event", &id)? {
            candidate_evidences.insert(eid);
        }
        tx.execute("UPDATE world_events SET invalid_at=?3, updated_at=?3 WHERE owner_id=?1 AND id=?2", params![owner_id, id, now])?;
        tx.execute("DELETE FROM semantic_vectors WHERE owner_id=?1 AND kind='world_event' AND id=?2", params![owner_id, id])?;
        counts.events_retracted += 1;
    }

    // 4. World Commitments
    let comms: Vec<(String, String, String)> = tx
        .prepare("SELECT id, content, raw_quote FROM world_commitments WHERE owner_id=?1 AND status='active'")?
        .query_map(params![owner_id], |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)))?.flatten().collect();
    for (id, content, quote) in comms {
        if !text_matches_terms(&format!("{content} {quote}"), terms) { continue; }
        tx.execute("UPDATE world_commitments SET status='invalidated', invalidated_reason=?3, updated_at=?4 WHERE owner_id=?1 AND id=?2", params![owner_id, id, reason, now])?;
        counts.commitments_invalidated += 1;
    }
    // 5. Collect directly matched world_evidence + scrub all exclusively-supporting/matched evidences & cascade principles.
    let wevs: Vec<(String, String)> = tx
        .prepare("SELECT id, raw_content FROM world_evidence WHERE owner_id=?1 AND deleted_at IS NULL")?
        .query_map(params![owner_id], |r| Ok((r.get(0)?, r.get(1)?)))?.flatten().collect();
    for (ev_id, raw) in wevs {
        if text_matches_terms(&raw, terms) {
            candidate_evidences.insert(ev_id);
        }
    }
    let (ev_deleted, princ_retracted) = crate::semantic_forget::scrub_candidate_evidences_tx(
        tx, owner_id, &candidate_evidences, &mut affected_entities, reason,
    )?;
    counts.cognitions_retracted += ev_deleted + princ_retracted;
    // 6. Invalidate affected or term-matched orphaned entities with zero surviving cognitions/relationships.
    let ents: Vec<(String, String)> = tx
        .prepare("SELECT id, canonical_name FROM world_entities WHERE owner_id=?1 AND invalid_at IS NULL")?
        .query_map(params![owner_id], |r| Ok((r.get(0)?, r.get(1)?)))?.flatten().collect();
    for (eid, cname) in ents {
        if text_matches_terms(&cname, terms) {
            affected_entities.insert(eid);
        }
    }
    counts.cognitions_retracted += crate::semantic_forget::scrub_orphaned_entities_tx(tx, owner_id, &affected_entities)?;
    if counts.total() > 0 { advance_world_revision(tx, owner_id, &now)?; }
    Ok(counts)
}

pub(crate) fn is_world_kind(kind: &str) -> bool {
    matches!(kind, "cognition" | "world_cognition" | "relationship" | "world_relationship"
        | "event" | "world_event" | "entity" | "world_entity" | "evidence" | "world_evidence" | "commitment" | "world_commitment")
}

/// Retract or hard-delete a specific World item inside an existing SQLite transaction.
/// Returns `(changed_count, target_text_for_suppression)`.
pub(crate) fn forget_world_item_tx(
    tx: &Transaction<'_>, owner_id: &str, kind: &str, id: &str, delete_snippets: bool, reason: &str,
) -> rusqlite::Result<(usize, Option<String>)> {
    let now = Utc::now().to_rfc3339();
    let _ = crate::semantic_index::ensure_semantic_vectors_table(tx);
    let _ = crate::vectors::ensure_vectors_table(tx);
    match kind {
        "cognition" | "world_cognition" => {
            let row: Option<(String, String)> = tx.query_row("SELECT target_id, content FROM world_cognitions WHERE owner_id=?1 AND id=?2 AND invalid_at IS NULL", params![owner_id, id], |r| Ok((r.get(0)?, r.get(1)?))).optional()?;
            let (target_id, txt) = match row { Some((tid, c)) => (Some(tid), Some(c)), None => (None, None) };
            let ev_ids: HashSet<String> = crate::world_currentness::linked_evidence_ids(tx, owner_id, "cognition", id)?.into_iter().collect();
            let mut affected_ents: HashSet<String> = target_id.filter(|t| t != "self").into_iter().collect();
            let changed = tx.execute("UPDATE world_cognitions SET status='retracted', invalid_at=?3, transition_reason=?4, updated_at=?3 WHERE owner_id=?1 AND id=?2 AND invalid_at IS NULL", params![owner_id, id, now, reason])?;
            tx.execute("DELETE FROM world_cognitions_fts WHERE owner_id=?1 AND id=?2", params![owner_id, id])?;
            tx.execute("DELETE FROM semantic_vectors WHERE owner_id=?1 AND kind='world_cognition' AND id=?2", params![owner_id, id])?;
            tx.execute("DELETE FROM memory_vectors WHERE owner_id=?1 AND kind='world_cognition' AND id=?2", params![owner_id, id])?;
            let cascaded = cascade_retract_principles_for_cognition_tx(tx, owner_id, id, &now)?;
            if changed > 0 {
                let _ = crate::semantic_forget::scrub_candidate_evidences_tx(tx, owner_id, &ev_ids, &mut affected_ents, reason)?;
                let _ = crate::semantic_forget::scrub_orphaned_entities_tx(tx, owner_id, &affected_ents)?;
                let tid = format!("trn-{}", Uuid::new_v4().simple());
                let rev = advance_world_revision(tx, owner_id, &now)? as i64;
                tx.execute("INSERT INTO world_transitions (owner_id, id, object_kind, prior_item_id, replacement_item_id, transition_kind, reason, evidence_id, world_revision, created_at) VALUES (?1,?2,'cognition',?3,NULL,'retract',?4,NULL,?5,?6)", params![owner_id, tid, id, reason, rev, now])?;
            } else if cascaded > 0 {
                advance_world_revision(tx, owner_id, &now)?;
            }
            Ok((changed + cascaded, txt))
        }
        "relationship" | "world_relationship" => {
            let row: Option<(String, String, String)> = tx.query_row("SELECT source_entity_id, target_entity_id, content FROM world_relationships WHERE owner_id=?1 AND id=?2 AND invalid_at IS NULL", params![owner_id, id], |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?))).optional()?;
            let mut affected_ents: HashSet<String> = HashSet::new();
            let txt = row.map(|(s, d, c)| { if s != "self" { affected_ents.insert(s); } if d != "self" { affected_ents.insert(d); } c });
            let ev_ids: HashSet<String> = crate::world_currentness::linked_evidence_ids(tx, owner_id, "relationship", id)?.into_iter().collect();
            let changed = tx.execute("UPDATE world_relationships SET status='retracted', invalid_at=?3, updated_at=?3 WHERE owner_id=?1 AND id=?2 AND invalid_at IS NULL", params![owner_id, id, now])?;
            tx.execute("DELETE FROM semantic_vectors WHERE owner_id=?1 AND kind='world_relationship' AND id=?2", params![owner_id, id])?;
            if changed > 0 {
                let _ = crate::semantic_forget::scrub_candidate_evidences_tx(tx, owner_id, &ev_ids, &mut affected_ents, reason)?;
                let _ = crate::semantic_forget::scrub_orphaned_entities_tx(tx, owner_id, &affected_ents)?;
                advance_world_revision(tx, owner_id, &now)?;
            }
            Ok((changed, txt))
        }
        "event" | "world_event" => {
            let txt: Option<String> = tx.query_row("SELECT content FROM world_events WHERE owner_id=?1 AND id=?2 AND invalid_at IS NULL", params![owner_id, id], |r| r.get(0)).optional()?;
            let ev_ids: HashSet<String> = crate::world_currentness::linked_evidence_ids(tx, owner_id, "event", id)?.into_iter().collect();
            let changed = tx.execute("UPDATE world_events SET invalid_at=?3, updated_at=?3 WHERE owner_id=?1 AND id=?2 AND invalid_at IS NULL", params![owner_id, id, now])?;
            tx.execute("DELETE FROM semantic_vectors WHERE owner_id=?1 AND kind='world_event' AND id=?2", params![owner_id, id])?;
            if changed > 0 {
                let mut affected_ents = HashSet::new();
                let _ = crate::semantic_forget::scrub_candidate_evidences_tx(tx, owner_id, &ev_ids, &mut affected_ents, reason)?;
                let _ = crate::semantic_forget::scrub_orphaned_entities_tx(tx, owner_id, &affected_ents)?;
                advance_world_revision(tx, owner_id, &now)?;
            }
            Ok((changed, txt))
        }
        "entity" | "world_entity" => {
            let txt: Option<String> = tx.query_row("SELECT canonical_name FROM world_entities WHERE owner_id=?1 AND id=?2 AND invalid_at IS NULL", params![owner_id, id], |r| r.get(0)).optional()?;
            let changed = tx.execute("UPDATE world_entities SET invalid_at=?3, updated_at=?3 WHERE owner_id=?1 AND id=?2 AND invalid_at IS NULL", params![owner_id, id, now])?;
            tx.execute("DELETE FROM semantic_vectors WHERE owner_id=?1 AND kind IN ('world_entity','entity') AND id=?2", params![owner_id, id])?;
            tx.execute("DELETE FROM memory_vectors WHERE owner_id=?1 AND kind IN ('world_entity','entity') AND id=?2", params![owner_id, id])?;
            if changed > 0 { advance_world_revision(tx, owner_id, &now)?; }
            Ok((changed, txt))
        }
        "commitment" | "world_commitment" => {
            let txt: Option<String> = tx.query_row("SELECT content FROM world_commitments WHERE owner_id=?1 AND id=?2 AND status='active'", params![owner_id, id], |r| r.get(0)).optional()?;
            let changed = tx.execute("UPDATE world_commitments SET status='invalidated', invalidated_reason=?3, updated_at=?4 WHERE owner_id=?1 AND id=?2 AND status='active'", params![owner_id, id, reason, now])?;
            if changed > 0 { advance_world_revision(tx, owner_id, &now)?; }
            Ok((changed, txt))
        }
        "evidence" | "world_evidence" => {
            let row: Option<(String, Option<String>, Option<String>, Option<String>, Option<String>)> = tx.query_row(
                "SELECT raw_content, origin_id, session_id, message_id, deleted_at FROM world_evidence WHERE owner_id=?1 AND id=?2",
                params![owner_id, id], |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?, r.get(4)?)),
            ).optional()?;
            let Some((raw_text, origin_id, session_id, message_id, prev_deleted)) = row else { return Ok((0, None)); };
            if prev_deleted.is_some() && !delete_snippets { return Ok((0, None)); }
            let changed = tx.execute("UPDATE world_evidence SET deleted_at=COALESCE(deleted_at,?3), allow_local_read=0, allow_cloud_read=0, allow_inference=0 WHERE owner_id=?1 AND id=?2", params![owner_id, id, now])?;
            tx.execute("DELETE FROM world_evidence_fts WHERE owner_id=?1 AND id=?2", params![owner_id, id])?;
            tx.execute("DELETE FROM semantic_vectors WHERE owner_id=?1 AND kind='evidence' AND id=?2", params![owner_id, id])?;
            // Zero-ghost-bias: IMMEDIATELY retract EVERY higher_order_principle linked to this evidence!
            let _ = cascade_retract_principles_for_evidence_tx(tx, owner_id, id, &now)?;
            // Cascade retract any ordinary World items whose ONLY valid evidence was this source!
            let dependents: Vec<(String, String)> = tx
                .prepare("SELECT object_kind, item_id FROM world_item_evidence WHERE owner_id=?1 AND evidence_id=?2")?
                .query_map(params![owner_id, id], |r| Ok((r.get(0)?, r.get(1)?)))?.flatten().collect();
            for (dkind, did) in dependents {
                let remaining: i64 = tx.query_row(
                    "SELECT COUNT(*) FROM world_item_evidence l JOIN world_evidence e ON e.owner_id=l.owner_id AND e.id=l.evidence_id
                     WHERE l.owner_id=?1 AND l.object_kind=?2 AND l.item_id=?3 AND e.deleted_at IS NULL",
                    params![owner_id, dkind, did], |r| r.get(0),
                )?;
                if remaining == 0 {
                    let _ = forget_world_item_tx(tx, owner_id, &dkind, &did, false, "source_retracted");
                }
            }
            let _ = invalidate_dependent_commitments_tx(tx, owner_id, id, "source_retracted", &now);
            if delete_snippets {
                if let Some(ref orig) = origin_id { record_hard_deleted_origin_tx(tx, owner_id, orig, reason)?; }
                if let (Some(sid), Some(mid)) = (session_id.as_deref(), message_id.as_deref()) {
                    record_hard_deleted_origin_tx(tx, owner_id, &format!("turn:{sid}:{mid}"), reason)?;
                }
            }
            if changed > 0 { advance_world_revision(tx, owner_id, &now)?; }
            Ok((changed, Some(raw_text)))
        }
        _ => Ok((0, None)),
    }
}
