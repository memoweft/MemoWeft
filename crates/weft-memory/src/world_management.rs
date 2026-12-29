//! Phase 4 World management operations: forget impact preview, provenance sources,
//! explicit correction transitions, and traceable full-account World JSON export.

use crate::suppression::{redact_text_by_terms, text_matches_terms};
use crate::world_currentness::{evidence_denial_code, linked_evidence_ids};
use crate::world_forget::is_world_kind;
use crate::world_query::load_evidence_row;
use crate::world_types::{CurrentnessSurface, ModelTier, WorldPermissions};
use crate::{MemoryError, MemoryService};
use chrono::Utc;
use rusqlite::{params, Connection, OptionalExtension};
use serde_json::{json, Value};
use uuid::Uuid;
use weft_core::mask_secret_text;
use weft_storage::world_schema::{advance_world_revision, current_world_revision};

impl MemoryService {
    /// Real forget impact preview returning exact `worldRevision`, affected target item,
    /// cascaded World items, linked evidences, and dependent commitments.
    pub fn preview_forget_impact(&self, owner_id: &str, kind: &str, id: &str) -> Result<Value, MemoryError> {
        self.db.with_conn(|conn| {
            let rev = current_world_revision(conn, owner_id)?;
            let mut items: Vec<Value> = Vec::new();
            let mut evidence_count = 0usize;
            let mut related_count = 0usize;

            if kind == "evidence" || kind == "world_evidence" {
                if let Ok(ev) = load_evidence_row(conn, owner_id, id) {
                    if ev.deleted_at.is_none() {
                        evidence_count = 1;
                        items.push(json!({
                            "id": ev.id, "kind": "evidence",
                            "text": mask_secret_text(&ev.raw_content).text,
                            "sessionId": ev.session_id,
                        }));
                        let mut st = conn.prepare(
                            "SELECT object_kind, item_id FROM world_item_evidence WHERE owner_id=?1 AND evidence_id=?2",
                        )?;
                        let deps: Vec<(String, String)> = st
                            .query_map(params![owner_id, id], |r| Ok((r.get(0)?, r.get(1)?)))?
                            .flatten()
                            .collect();
                        for (dk, did) in deps {
                            let rem: i64 = conn.query_row(
                                "SELECT COUNT(*) FROM world_item_evidence l
                                 JOIN world_evidence e ON e.owner_id=l.owner_id AND e.id=l.evidence_id
                                 WHERE l.owner_id=?1 AND l.object_kind=?2 AND l.item_id=?3 AND e.deleted_at IS NULL AND e.id!=?4",
                                params![owner_id, dk, did, id],
                                |r| r.get(0),
                            )?;
                            let is_principle = dk == "cognition"
                                && conn.query_row(
                                    "SELECT content_type FROM world_cognitions WHERE owner_id=?1 AND id=?2 AND invalid_at IS NULL",
                                    params![owner_id, did], |r| r.get::<_, String>(0),
                                ).ok().as_deref() == Some("higher_order_principle");
                            if rem == 0 || is_principle {
                                if let Some(desc) = load_world_item_summary(conn, owner_id, &dk, &did) {
                                    related_count += 1;
                                    items.push(json!({ "id": did, "kind": dk, "text": mask_secret_text(&desc).text, "cascade": true }));
                                }
                            }
                        }
                    }
                }
            } else if is_world_kind(kind) {
                if let Some(desc) = load_world_item_summary(conn, owner_id, kind, id) {
                    let norm_kind = kind.trim_start_matches("world_");
                    let evs = linked_evidence_ids(conn, owner_id, norm_kind, id)?;
                    evidence_count = evs.len();
                    items.push(json!({ "id": id, "kind": norm_kind, "text": mask_secret_text(&desc).text }));
                }
            } else {
                let row: Option<(String, Option<String>)> = if kind == "episode" {
                    conn.query_row(
                        "SELECT CASE WHEN user_quote!='' THEN user_quote ELSE summary END, session_id
                         FROM episodes WHERE owner_id=?1 AND id=?2 AND private=0",
                        params![owner_id, id],
                        |r| Ok((r.get(0)?, r.get(1)?)),
                    ).optional()?
                } else {
                    conn.query_row(
                        "SELECT text, json_extract(source_json,'$.sessionId') FROM memories WHERE owner_id=?1 AND id=?2 AND kind=?3",
                        params![owner_id, id, kind],
                        |r| Ok((r.get(0)?, r.get(1)?)),
                    ).optional()?
                };
                if let Some((text, sid)) = row {
                    items.push(json!({ "id": id, "kind": kind, "text": mask_secret_text(&text).text }));
                    let terms = crate::suppression::extract_forget_terms(&text, &[]);
                    if !terms.is_empty() {
                        let mut st = conn.prepare(
                            "SELECT id, content FROM world_cognitions WHERE owner_id=?1 AND invalid_at IS NULL",
                        )?;
                        for (cid, ctext) in st.query_map(params![owner_id], |r| Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?)))?.flatten() {
                            if text_matches_terms(&ctext, &terms) {
                                related_count += 1;
                                items.push(json!({ "id": cid, "kind": "cognition", "text": mask_secret_text(&ctext).text, "cascade": true }));
                            }
                        }
                    }
                    if let Some(s) = sid.filter(|v| !v.is_empty()) {
                        evidence_count = conn.query_row(
                            "SELECT COUNT(*) FROM world_evidence WHERE owner_id=?1 AND session_id=?2 AND deleted_at IS NULL",
                            params![owner_id, s],
                            |r| r.get::<_, i64>(0),
                        ).unwrap_or(0) as usize;
                    }
                }
            }

            Ok(json!({
                "ownerId": owner_id,
                "worldRevision": rev,
                "safe": !items.is_empty(),
                "relatedCount": related_count,
                "itemCount": items.len(),
                "evidenceCount": evidence_count,
                "items": items,
            }))
        }).map_err(Into::into)
    }

    /// Real provenance source quotes for any memory or World item.
    pub fn list_item_sources(&self, owner_id: &str, kind: &str, id: &str) -> Result<Value, MemoryError> {
        self.db.with_conn(|conn| {
            let rev = current_world_revision(conn, owner_id)?;
            let sup_terms = crate::suppression::load_active_terms_conn(conn, owner_id);
            let mut sources: Vec<Value> = Vec::new();
            let norm_kind = kind.trim_start_matches("world_");

            let ev_ids = linked_evidence_ids(conn, owner_id, norm_kind, id)?;
            for eid in ev_ids {
                if let Ok(ev) = load_evidence_row(conn, owner_id, &eid) {
                    if evidence_denial_code(
                        ev.deleted_at.as_deref(), ev.permissions.allow_local_read,
                        ev.permissions.allow_cloud_read, ev.permissions.allow_inference,
                        CurrentnessSurface::Recall, ModelTier::Local,
                    ).is_none() {
                        let safe_q = redact_text_by_terms(&ev.raw_content, &sup_terms).unwrap_or_default();
                        if !safe_q.is_empty() {
                            sources.push(json!({
                                "evidenceId": ev.id,
                                "sessionId": ev.session_id,
                                "sourceKind": ev.source_kind,
                                "quote": mask_secret_text(&safe_q).text,
                                "occurredAt": ev.occurred_at,
                                "permissions": ev.permissions,
                            }));
                        }
                    }
                }
            }

            if sources.is_empty() && (kind == "manual" || kind == "episode") {
                let sid: Option<String> = if kind == "episode" {
                    conn.query_row("SELECT session_id FROM episodes WHERE owner_id=?1 AND id=?2", params![owner_id, id], |r| r.get(0)).optional()?
                } else {
                    conn.query_row("SELECT json_extract(source_json,'$.sessionId') FROM memories WHERE owner_id=?1 AND id=?2 AND kind=?3", params![owner_id, id, kind], |r| r.get(0)).optional()?
                };
                if let Some(s) = sid.filter(|v| !v.is_empty()) {
                    let mut st = conn.prepare(
                        "SELECT id, source_kind, session_id, occurred_at, raw_content, allow_local_read, allow_cloud_read, allow_inference
                         FROM world_evidence WHERE owner_id=?1 AND session_id=?2 AND deleted_at IS NULL AND allow_local_read=1
                         ORDER BY occurred_at DESC LIMIT 6",
                    )?;
                    for row in st.query_map(params![owner_id, s], |r| {
                        Ok((
                            r.get::<_, String>(0)?, r.get::<_, String>(1)?, r.get::<_, Option<String>>(2)?,
                            r.get::<_, String>(3)?, r.get::<_, String>(4)?,
                            WorldPermissions { allow_local_read: r.get::<_, i64>(5)? != 0, allow_cloud_read: r.get::<_, i64>(6)? != 0, allow_inference: r.get::<_, i64>(7)? != 0 },
                        ))
                    })?.flatten() {
                        let safe_q = redact_text_by_terms(&row.4, &sup_terms).unwrap_or_default();
                        if !safe_q.is_empty() {
                            sources.push(json!({
                                "evidenceId": row.0, "sourceKind": row.1, "sessionId": row.2,
                                "occurredAt": row.3, "quote": mask_secret_text(&safe_q).text, "permissions": row.5,
                            }));
                        }
                    }
                }
            }

            Ok(json!({ "ownerId": owner_id, "worldRevision": rev, "sources": sources }))
        }).map_err(Into::into)
    }

    /// Correct a World cognition with an explicit `correct` transition, or patch a durable memory.
    pub fn correct_world_item(
        &self,
        owner_id: &str,
        kind: &str,
        id: &str,
        new_text: &str,
        topic: Option<String>,
    ) -> Result<Value, MemoryError> {
        let trimmed = new_text.trim();
        if trimmed.is_empty() {
            return Err(MemoryError::InvalidRequest("corrected text cannot be empty".into()));
        }
        if matches!(kind, "cognition" | "world_cognition") {
            let now = Utc::now().to_rfc3339();
            let new_id = format!("cog-{}", Uuid::new_v4().simple());
            let rev = self.db.with_conn(|conn| {
                let tx = conn.transaction()?;
                let old: Option<(String, String, String, String, String, String, String, i64)> = tx
                    .query_row(
                        "SELECT target_kind, target_id, perspective_kind, perspective_entity_ids_json,
                                speaker_kind, content_type, scope, pinned
                         FROM world_cognitions WHERE owner_id=?1 AND id=?2 AND invalid_at IS NULL",
                        params![owner_id, id],
                        |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?, r.get(4)?, r.get(5)?, r.get(6)?, r.get(7)?)),
                    )
                    .optional()?;
                let Some((tk, tid, pk, pe, sk, ct, sc, pinned)) = old else {
                    return Err(weft_storage::StorageError::Io(std::io::Error::new(
                        std::io::ErrorKind::NotFound,
                        "cognition_not_found",
                    )));
                };
                let ev_ids = linked_evidence_ids(&tx, owner_id, "cognition", id)?;
                tx.execute(
                    "INSERT INTO world_cognitions (
                        owner_id, id, target_kind, target_id, perspective_kind, perspective_entity_ids_json,
                        speaker_kind, content, content_type, scope, status, valid_at, invalid_at,
                        superseded_by_id, transition_reason, structured_claim_json, formed_by,
                        confidence, cred_status, pinned, recall_count, last_accessed_at,
                        archived_at, muted_at, created_at, updated_at
                    ) VALUES (?1,?2,?3,?4,?5,?6,?7,?8,?9,?10,'active',?11,NULL,NULL,'user_corrected','{}','user_edit',0.95,'verified',?12,0,NULL,NULL,NULL,?11,?11)",
                    params![owner_id, new_id, tk, tid, pk, pe, sk, trimmed, ct, sc, now, pinned],
                )?;
                tx.execute(
                    "INSERT INTO world_cognitions_fts (owner_id, id, target_id, content)
                     VALUES (?1, ?2, ?3, ?4)",
                    params![owner_id, new_id, tid, trimmed],
                )?;
                for eid in &ev_ids {
                    tx.execute(
                        "INSERT OR IGNORE INTO world_item_evidence (owner_id, object_kind, item_id, evidence_id, relation)
                         VALUES (?1, 'cognition', ?2, ?3, 'support')",
                        params![owner_id, new_id, eid],
                    )?;
                }
                tx.execute(
                    "UPDATE world_cognitions SET status='corrected', invalid_at=?3, superseded_by_id=?4, transition_reason='user_corrected', updated_at=?3
                     WHERE owner_id=?1 AND id=?2",
                    params![owner_id, id, now, new_id],
                )?;
                tx.execute("DELETE FROM world_cognitions_fts WHERE owner_id=?1 AND id=?2", params![owner_id, id])?;
                let _ = crate::semantic_index::ensure_semantic_vectors_table(&tx);
                tx.execute("DELETE FROM semantic_vectors WHERE owner_id=?1 AND kind='world_cognition' AND id=?2", params![owner_id, id])?;
                let rev = advance_world_revision(&tx, owner_id, &now)?;
                let trn_id = format!("trn-{}", Uuid::new_v4().simple());
                tx.execute(
                    "INSERT INTO world_transitions (owner_id, id, object_kind, prior_item_id, replacement_item_id, transition_kind, reason, evidence_id, world_revision, created_at)
                     VALUES (?1, ?2, 'cognition', ?3, ?4, 'correct', 'user_corrected', NULL, ?5, ?6)",
                    params![owner_id, trn_id, id, new_id, rev as i64, now],
                )?;
                tx.commit()?;
                Ok(rev)
            })?;
            return Ok(json!({ "ok": true, "worldRevision": rev, "oldId": id, "id": new_id, "text": trimmed }));
        }
        let item = self.patch_item(
            owner_id,
            kind,
            id,
            crate::PatchMemoryInput {
                text: Some(trimmed.to_string()),
                topic,
                agent_note: Some("纠正记忆".to_string()),
                ..Default::default()
            },
        )?;
        let rev = self.world_revision(owner_id).unwrap_or(1);
        Ok(json!({ "ok": true, "worldRevision": rev, "item": item }))
    }

    /// Traceable full account export including World entities, relationships, events, cognitions,
    /// transitions, commitments, and evidence provenance (respecting owner & local permissions).
    pub fn export_full_world_json(&self, owner_id: &str) -> Result<Value, MemoryError> {
        crate::world_export::export_full_world_json_impl(self, owner_id)
    }
}

fn load_world_item_summary(conn: &Connection, owner_id: &str, kind: &str, id: &str) -> Option<String> {
    let sql = match kind {
        "cognition" | "world_cognition" => "SELECT content FROM world_cognitions WHERE owner_id=?1 AND id=?2 AND invalid_at IS NULL",
        "relationship" | "world_relationship" => "SELECT content FROM world_relationships WHERE owner_id=?1 AND id=?2 AND invalid_at IS NULL",
        "event" | "world_event" => "SELECT content FROM world_events WHERE owner_id=?1 AND id=?2 AND invalid_at IS NULL",
        "entity" | "world_entity" => "SELECT canonical_name FROM world_entities WHERE owner_id=?1 AND id=?2 AND invalid_at IS NULL",
        "commitment" | "world_commitment" => "SELECT content FROM world_commitments WHERE owner_id=?1 AND id=?2 AND status='active'",
        _ => return None,
    };
    conn.query_row(sql, params![owner_id, id], |r| r.get(0)).ok()
}
