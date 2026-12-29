//! Relational World & Evidence mutation operations on `MemoryService`.
//!
//! Enforces No-Self-Evidence, hard-deleted origin tombstones, homonym-safe entities,
//! per-alias provenance, directed relationships, structured events, perspective-held cognitions,
//! and explicit transitions (`supersede` / `correct` / `retract` / `contradict`).

use crate::world_currentness::invalidate_dependent_commitments_tx;
use crate::world_query::load_evidence_row;
use crate::world_types::*;
use crate::{MemoryError, MemoryService};
use chrono::Utc;
use rusqlite::{params, OptionalExtension};
use serde_json::json;
use uuid::Uuid;
use weft_core::crypto::sha256_hex;
use weft_storage::world_schema::{advance_world_revision, current_world_revision};

fn hash_origin(owner_id: &str, origin_id: &str) -> String {
    sha256_hex(format!("{owner_id}:{origin_id}").as_bytes())
}

fn is_trivial_pleasantry_commitment(content: &str) -> bool {
    let clean = content.trim();
    if clean.chars().count() < 4 {
        return true;
    }
    const TRIVIAL: &[&str] = &[
        "好的", "明白", "收到", "没问题", "当然可以", "我会尽力", "我会帮你看",
        "让我查一下", "我来试试", "不客气", "随时告诉我", "ok", "sure", "got it",
    ];
    TRIVIAL.iter().any(|t| clean.eq_ignore_ascii_case(t))
}

impl MemoryService {
    pub fn world_revision(&self, owner_id: &str) -> Result<u64, MemoryError> {
        Ok(self.db.with_conn(|c| Ok(current_world_revision(c, owner_id)?))?)
    }

    /// Record immutable raw Evidence in the truth layer.
    /// Rejects assistant self-evidence and refuses to resurrect hard-deleted origins.
    pub fn record_world_evidence(
        &self,
        owner_id: &str,
        input: RecordEvidenceInput,
    ) -> Result<WorldEvidence, MemoryError> {
        let sk = input.source_kind.trim().to_ascii_lowercase();
        if sk.is_empty() || matches!(sk.as_str(), "assistant" | "assistant_guess" | "model_output") {
            return Err(MemoryError::QualityRejected {
                code: "NO_SELF_EVIDENCE",
                message: "Assistant output cannot be stored as primary World Evidence.".into(),
            });
        }
        let raw = input.raw_content.trim().to_string();
        if raw.is_empty() {
            return Err(MemoryError::InvalidRequest("evidence raw_content cannot be empty".into()));
        }
        let now = Utc::now().to_rfc3339();
        let occurred_at = input.occurred_at.unwrap_or_else(|| now.clone());
        let host_id = input.host_id.unwrap_or_else(|| "desktop".to_string());
        let perms = input.permissions.unwrap_or_else(|| {
            if weft_core::is_secret_memory_text(&raw) || weft_core::contains_secret_material(&raw) {
                WorldPermissions::local_only()
            } else {
                WorldPermissions::standard()
            }
        });
        let summary = input
            .summary
            .filter(|s| !s.trim().is_empty())
            .unwrap_or_else(|| weft_core::truncate_chars(&raw, 180));
        let raw_hash = sha256_hex(raw.as_bytes());
        let id = input
            .id
            .filter(|s| !s.trim().is_empty())
            .unwrap_or_else(|| format!("ev-{}", Uuid::new_v4().simple()));

        self.db.with_conn(|conn| {
            let tx = conn.transaction()?;
            if let Some(ref origin) = input.origin_id {
                let oh = hash_origin(owner_id, origin);
                let tombstoned: bool = tx.query_row(
                    "SELECT EXISTS(SELECT 1 FROM world_hard_deleted_origins WHERE owner_id=?1 AND origin_hash=?2)",
                    params![owner_id, oh],
                    |r| r.get(0),
                )?;
                if tombstoned {
                    return Err(weft_storage::StorageError::Io(std::io::Error::new(
                        std::io::ErrorKind::PermissionDenied,
                        "origin_hard_deleted",
                    )));
                }
                if let Some(existing_id) = tx
                    .query_row(
                        "SELECT id FROM world_evidence WHERE owner_id=?1 AND origin_id=?2",
                        params![owner_id, origin],
                        |r| r.get::<_, String>(0),
                    )
                    .optional()?
                {
                    tx.commit()?;
                    return Ok(load_evidence_row(conn, owner_id, &existing_id)?);
                }
            }
            tx.execute(
                "INSERT INTO world_evidence (
                    owner_id, id, source_kind, host_id, origin_id, session_id, message_id,
                    occurred_at, recorded_at, raw_content, summary, raw_content_hash,
                    allow_local_read, allow_cloud_read, allow_inference,
                    corrects_evidence_id, preceding_ai_context, deleted_at
                ) VALUES (?1,?2,?3,?4,?5,?6,?7,?8,?9,?10,?11,?12,?13,?14,?15,?16,?17,NULL)",
                params![
                    owner_id, id, sk, host_id, input.origin_id, input.session_id, input.message_id,
                    occurred_at, now, raw, summary, raw_hash,
                    i32::from(perms.allow_local_read), i32::from(perms.allow_cloud_read),
                    i32::from(perms.allow_inference), input.corrects_evidence_id,
                    input.preceding_ai_context,
                ],
            )?;
            tx.execute(
                "INSERT INTO world_evidence_fts (owner_id, id, summary, raw_content) VALUES (?1,?2,?3,?4)",
                params![owner_id, id, summary, raw],
            )?;
            advance_world_revision(&tx, owner_id, &now)?;
            tx.commit()?;
            Ok(load_evidence_row(conn, owner_id, &id)?)
        }).map_err(|e| match e {
            weft_storage::StorageError::Io(ref io) if io.to_string().contains("origin_hard_deleted") => {
                MemoryError::QualityRejected {
                    code: "ORIGIN_HARD_DELETED",
                    message: "This evidence origin was hard-deleted and cannot be resurrected.".into(),
                }
            }
            other => MemoryError::Storage(other),
        })
    }

    pub fn update_evidence_permissions(
        &self,
        owner_id: &str,
        evidence_id: &str,
        perms: WorldPermissions,
    ) -> Result<u64, MemoryError> {
        let now = Utc::now().to_rfc3339();
        let rev = self.db.with_conn(|conn| {
            let tx = conn.transaction()?;
            let updated = tx.execute(
                "UPDATE world_evidence SET allow_local_read=?3, allow_cloud_read=?4, allow_inference=?5
                 WHERE owner_id=?1 AND id=?2 AND deleted_at IS NULL",
                params![
                    owner_id, evidence_id, i32::from(perms.allow_local_read),
                    i32::from(perms.allow_cloud_read), i32::from(perms.allow_inference),
                ],
            )?;
            if updated == 0 {
                return Err(weft_storage::StorageError::Sqlite(rusqlite::Error::QueryReturnedNoRows));
            }
            let rev = advance_world_revision(&tx, owner_id, &now)?;
            tx.commit()?;
            Ok(rev)
        }).map_err(|e| match e {
            weft_storage::StorageError::Sqlite(rusqlite::Error::QueryReturnedNoRows) => MemoryError::NotFound,
            other => MemoryError::Storage(other),
        })?;
        Ok(rev)
    }

    pub fn retract_world_evidence(
        &self,
        owner_id: &str,
        evidence_id: &str,
        hard_delete: bool,
        reason: &str,
    ) -> Result<(u64, usize), MemoryError> {
        let now = Utc::now().to_rfc3339();
        let out = self.db.with_conn(|conn| {
            let tx = conn.transaction()?;
            let origin: Option<String> = tx
                .query_row(
                    "SELECT origin_id FROM world_evidence WHERE owner_id=?1 AND id=?2",
                    params![owner_id, evidence_id],
                    |r| r.get(0),
                )
                .optional()?
                .flatten();
            if hard_delete {
                tx.execute(
                    "UPDATE world_evidence SET deleted_at=?3, raw_content='', summary='', preceding_ai_context=NULL
                     WHERE owner_id=?1 AND id=?2",
                    params![owner_id, evidence_id, now],
                )?;
                if let Some(orig) = origin {
                    let oh = hash_origin(owner_id, &orig);
                    tx.execute(
                        "INSERT OR REPLACE INTO world_hard_deleted_origins (owner_id, origin_hash, evidence_id, deleted_at)
                         VALUES (?1,?2,?3,?4)",
                        params![owner_id, oh, evidence_id, now],
                    )?;
                }
            } else {
                tx.execute(
                    "UPDATE world_evidence SET deleted_at=?3 WHERE owner_id=?1 AND id=?2",
                    params![owner_id, evidence_id, now],
                )?;
            }
            tx.execute("DELETE FROM world_evidence_fts WHERE owner_id=?1 AND id=?2", params![owner_id, evidence_id])?;
            let _ = crate::semantic_index::ensure_semantic_vectors_table(&tx);
            tx.execute("DELETE FROM semantic_vectors WHERE owner_id=?1 AND kind='evidence' AND id=?2", params![owner_id, evidence_id])?;
            let _ = crate::world_forget::cascade_retract_principles_for_evidence_tx(&tx, owner_id, evidence_id, &now)?;
            let invalidated = invalidate_dependent_commitments_tx(&tx, owner_id, evidence_id, reason, &now)?;
            let rev = advance_world_revision(&tx, owner_id, &now)?;
            tx.commit()?;
            Ok((rev, invalidated))
        })?;
        Ok(out)
    }

    pub fn upsert_world_entity(
        &self,
        owner_id: &str,
        input: UpsertEntityInput,
    ) -> Result<WorldEntity, MemoryError> {
        let cname = input.canonical_name.trim().to_string();
        if cname.is_empty() {
            return Err(MemoryError::InvalidRequest("entity canonical_name cannot be empty".into()));
        }
        let kind = if input.kind.trim().is_empty() { "other".into() } else { input.kind.trim().to_ascii_lowercase() };
        let disambig = input.disambiguator.unwrap_or_default().trim().to_string();
        let now = Utc::now().to_rfc3339();
        let id = self.db.with_conn(|conn| {
            let tx = conn.transaction()?;
            let existing: Option<String> = if let Some(ref explicit_id) = input.id {
                tx.query_row(
                    "SELECT id FROM world_entities WHERE owner_id=?1 AND id=?2",
                    params![owner_id, explicit_id],
                    |r| r.get(0),
                ).optional()?
            } else {
                tx.query_row(
                    "SELECT id FROM world_entities WHERE owner_id=?1 AND canonical_name=?2 AND disambiguator=?3 AND invalid_at IS NULL",
                    params![owner_id, cname, disambig],
                    |r| r.get(0),
                ).optional()?
            };
            let eid = existing.unwrap_or_else(|| input.id.clone().unwrap_or_else(|| format!("ent-{}", Uuid::new_v4().simple())));
            tx.execute(
                "INSERT INTO world_entities (owner_id, id, kind, canonical_name, disambiguator, aliases_json, created_at, updated_at)
                 VALUES (?1,?2,?3,?4,?5,'[]',?6,?6)
                 ON CONFLICT(owner_id, id) DO UPDATE SET kind=excluded.kind, canonical_name=excluded.canonical_name, updated_at=excluded.updated_at",
                params![owner_id, eid, kind, cname, disambig, now],
            )?;
            for ev in &input.evidence_ids {
                tx.execute(
                    "INSERT OR IGNORE INTO world_item_evidence (owner_id, object_kind, item_id, evidence_id, relation)
                     VALUES (?1,'entity',?2,?3,'support')",
                    params![owner_id, eid, ev],
                )?;
            }
            for alias in &input.aliases {
                let al = alias.trim();
                if al.is_empty() || al == cname { continue; }
                for ev in &input.evidence_ids {
                    tx.execute(
                        "INSERT OR IGNORE INTO world_entity_aliases (owner_id, entity_id, alias, evidence_id, created_at)
                         VALUES (?1,?2,?3,?4,?5)",
                        params![owner_id, eid, al, ev, now],
                    )?;
                }
            }
            let all_aliases: Vec<String> = {
                let mut stmt = tx.prepare("SELECT DISTINCT alias FROM world_entity_aliases WHERE owner_id=?1 AND entity_id=?2 ORDER BY alias")?;
                let res: Vec<String> = stmt.query_map(params![owner_id, eid], |r| r.get(0))?.filter_map(Result::ok).collect();
                res
            };
            tx.execute(
                "UPDATE world_entities SET aliases_json=?3 WHERE owner_id=?1 AND id=?2",
                params![owner_id, eid, serde_json::to_string(&all_aliases)?],
            )?;
            advance_world_revision(&tx, owner_id, &now)?;
            tx.commit()?;
            Ok(eid)
        })?;
        self.get_world_entity(owner_id, &id, ModelTier::Local)?.ok_or(MemoryError::NotFound)
    }

    pub fn upsert_world_relationship(
        &self,
        owner_id: &str,
        input: UpsertRelationshipInput,
    ) -> Result<String, MemoryError> {
        let now = Utc::now().to_rfc3339();
        let id = input.id.unwrap_or_else(|| format!("rel-{}", Uuid::new_v4().simple()));
        let formed_by = input.formed_by.unwrap_or_else(|| "compiler".into());
        let conf = input.confidence.unwrap_or(0.85).clamp(0.1, 1.0);
        let cred = input.cred_status.unwrap_or_else(|| "verified".into());
        self.db.with_conn(|conn| {
            let tx = conn.transaction()?;
            tx.execute(
                "INSERT INTO world_relationships (
                    owner_id, id, source_entity_id, target_entity_id, relation_type, content,
                    bidirectional, status, valid_from, valid_to, formed_by, confidence, cred_status,
                    created_at, updated_at
                ) VALUES (?1,?2,?3,?4,?5,?6,?7,'active',?8,?9,?10,?11,?12,?13,?13)
                ON CONFLICT(owner_id, id) DO UPDATE SET
                    relation_type=excluded.relation_type, content=excluded.content,
                    valid_from=excluded.valid_from, valid_to=excluded.valid_to,
                    confidence=excluded.confidence, updated_at=excluded.updated_at",
                params![
                    owner_id, id, input.source_entity_id, input.target_entity_id,
                    input.relation_type, input.content, i32::from(input.bidirectional),
                    input.valid_from, input.valid_to, formed_by, conf, cred, now,
                ],
            )?;
            for ev in &input.evidence_ids {
                tx.execute(
                    "INSERT OR IGNORE INTO world_item_evidence (owner_id, object_kind, item_id, evidence_id, relation)
                     VALUES (?1,'relationship',?2,?3,'support')",
                    params![owner_id, id, ev],
                )?;
            }
            advance_world_revision(&tx, owner_id, &now)?;
            tx.commit()?;
            Ok(())
        })?;
        Ok(id)
    }

    pub fn record_world_event(&self, owner_id: &str, input: RecordEventInput) -> Result<String, MemoryError> {
        let now = Utc::now().to_rfc3339();
        let id = input.id.unwrap_or_else(|| format!("wev-{}", Uuid::new_v4().simple()));
        let event_type = input.event_type.unwrap_or_else(|| "occurred".into());
        let formed_by = input.formed_by.unwrap_or_else(|| "compiler".into());
        let conf = input.confidence.unwrap_or(0.85).clamp(0.1, 1.0);
        let p_json = serde_json::to_string(&input.participants)?;
        let o_json = serde_json::to_string(&input.objects)?;
        let f_json = serde_json::to_string(&input.facets.unwrap_or_else(|| json!({})))?;
        self.db.with_conn(|conn| {
            let tx = conn.transaction()?;
            tx.execute(
                "INSERT INTO world_events (
                    owner_id, id, event_type, content, occurred_at, time_expression,
                    participants_json, objects_json, facets_json, formed_by, confidence,
                    cred_status, created_at, updated_at
                ) VALUES (?1,?2,?3,?4,?5,?6,?7,?8,?9,?10,?11,'verified',?12,?12)
                ON CONFLICT(owner_id, id) DO UPDATE SET
                    event_type=excluded.event_type, content=excluded.content,
                    occurred_at=excluded.occurred_at, time_expression=excluded.time_expression,
                    participants_json=excluded.participants_json, objects_json=excluded.objects_json,
                    updated_at=excluded.updated_at",
                params![owner_id, id, event_type, input.content, input.occurred_at, input.time_expression, p_json, o_json, f_json, formed_by, conf, now],
            )?;
            for ev in &input.evidence_ids {
                tx.execute(
                    "INSERT OR IGNORE INTO world_item_evidence (owner_id, object_kind, item_id, evidence_id, relation)
                     VALUES (?1,'event',?2,?3,'support')",
                    params![owner_id, id, ev],
                )?;
            }
            advance_world_revision(&tx, owner_id, &now)?;
            tx.commit()?;
            Ok(())
        })?;
        Ok(id)
    }

    pub fn upsert_world_cognition(&self, owner_id: &str, input: UpsertCognitionInput) -> Result<String, MemoryError> {
        let content = input.content.trim().to_string();
        if content.is_empty() {
            return Err(MemoryError::InvalidRequest("cognition content cannot be empty".into()));
        }
        let now = Utc::now().to_rfc3339();
        let id = input.id.unwrap_or_else(|| format!("cog-{}", Uuid::new_v4().simple()));
        let target_kind = input.target_kind.unwrap_or_else(|| "self".into());
        let target_id = input.target_id.unwrap_or_else(|| "self".into());
        let persp_kind = input.perspective_kind.unwrap_or_else(|| "self".into());
        let persp_json = serde_json::to_string(&input.perspective_entity_ids)?;
        let speaker = input.speaker_kind.unwrap_or_else(|| "user".into());
        let ctype = input.content_type.unwrap_or_else(|| "fact".into());
        let scope = input.scope.unwrap_or_else(|| "durable".into());
        let valid_at = input.valid_at.unwrap_or_else(|| now.clone());
        let claim_json = serde_json::to_string(&input.structured_claim.unwrap_or_else(|| json!({})))?;
        let formed_by = input.formed_by.unwrap_or_else(|| "compiler".into());
        let conf = input.confidence.unwrap_or(0.85).clamp(0.1, 1.0);
        let cred = input.cred_status.unwrap_or_else(|| "verified".into());
        let ep_owner = EpistemicOwner::from_cognition_fields(&target_kind, &persp_kind, &speaker, &ctype);
        self.db.with_conn(|conn| {
            let tx = conn.transaction()?;
            tx.execute(
                "INSERT INTO world_cognitions (
                    owner_id, id, target_kind, target_id, perspective_kind, perspective_entity_ids_json,
                    speaker_kind, content, content_type, scope, status, valid_at, structured_claim_json,
                    formed_by, confidence, cred_status, pinned, epistemic_owner, created_at, updated_at
                ) VALUES (?1,?2,?3,?4,?5,?6,?7,?8,?9,?10,'active',?11,?12,?13,?14,?15,?16,?17,?18,?18)
                ON CONFLICT(owner_id, id) DO UPDATE SET
                    content=excluded.content, content_type=excluded.content_type, scope=excluded.scope,
                    confidence=excluded.confidence, pinned=excluded.pinned,
                    epistemic_owner=excluded.epistemic_owner, updated_at=excluded.updated_at",
                params![
                    owner_id, id, target_kind, target_id, persp_kind, persp_json, speaker,
                    content, ctype, scope, valid_at, claim_json, formed_by, conf, cred,
                    i32::from(input.pinned), ep_owner.as_str(), now,
                ],
            )?;
            tx.execute("DELETE FROM world_cognitions_fts WHERE owner_id=?1 AND id=?2", params![owner_id, id])?;
            tx.execute(
                "INSERT INTO world_cognitions_fts (owner_id, id, target_id, content) VALUES (?1,?2,?3,?4)",
                params![owner_id, id, target_id, content],
            )?;
            for ev in &input.evidence_ids {
                tx.execute(
                    "INSERT OR IGNORE INTO world_item_evidence (owner_id, object_kind, item_id, evidence_id, relation)
                     VALUES (?1,'cognition',?2,?3,'support')",
                    params![owner_id, id, ev],
                )?;
            }
            advance_world_revision(&tx, owner_id, &now)?;
            tx.commit()?;
            Ok(())
        })?;
        Ok(id)
    }

    pub fn transition_world_cognition(
        &self,
        owner_id: &str,
        prior_id: &str,
        transition_kind: &str,
        replacement: Option<UpsertCognitionInput>,
        reason: &str,
        evidence_id: Option<&str>,
    ) -> Result<Option<String>, MemoryError> {
        let now = Utc::now().to_rfc3339();
        let replacement_id = match replacement {
            Some(inp) => Some(self.upsert_world_cognition(owner_id, inp)?),
            None => None,
        };
        let (new_status, set_invalid) = match transition_kind {
            "supersede" => ("superseded", true),
            "correct" => ("corrected", true),
            "retract" => ("retracted", true),
            "contradict" => ("contradicted", false),
            other => return Err(MemoryError::InvalidRequest(format!("unsupported transition_kind: {other}"))),
        };
        self.db.with_conn(|conn| {
            let tx = conn.transaction()?;
            let rev = advance_world_revision(&tx, owner_id, &now)?;
            let invalid_val = set_invalid.then_some(now.as_str());
            tx.execute(
                "UPDATE world_cognitions SET status=?3, invalid_at=COALESCE(?4, invalid_at),
                 superseded_by_id=?5, transition_reason=?6, updated_at=?7 WHERE owner_id=?1 AND id=?2",
                params![owner_id, prior_id, new_status, invalid_val, replacement_id, reason, now],
            )?;
            if transition_kind == "retract" {
                let _ = crate::semantic_index::ensure_semantic_vectors_table(&tx);
                let _ = crate::vectors::ensure_vectors_table(&tx);
                tx.execute("DELETE FROM world_cognitions_fts WHERE owner_id=?1 AND id=?2", params![owner_id, prior_id])?;
                tx.execute("DELETE FROM semantic_vectors WHERE owner_id=?1 AND kind='world_cognition' AND id=?2", params![owner_id, prior_id])?;
                tx.execute("DELETE FROM memory_vectors WHERE owner_id=?1 AND kind='world_cognition' AND id=?2", params![owner_id, prior_id])?;
                let _ = crate::world_forget::cascade_retract_principles_for_cognition_tx(&tx, owner_id, prior_id, &now)?;
            }
            let tid = format!("trn-{}", Uuid::new_v4().simple());
            tx.execute("INSERT INTO world_transitions (owner_id, id, object_kind, prior_item_id, replacement_item_id, transition_kind, reason, evidence_id, world_revision, created_at) VALUES (?1,?2,'cognition',?3,?4,?5,?6,?7,?8,?9)", params![owner_id, tid, prior_id, replacement_id, transition_kind, reason, evidence_id, rev as i64, now])?;
            tx.commit()?;
            Ok(())
        })?;
        Ok(replacement_id)
    }

    pub fn record_world_commitment(
        &self,
        owner_id: &str,
        conversation_id: &str,
        episode_id: &str,
        assistant_message_id: Option<&str>,
        kind: &str,
        content: &str,
        raw_quote: &str,
        dependency_evidence_ids: &[String],
    ) -> Result<Option<String>, MemoryError> {
        if is_trivial_pleasantry_commitment(content) {
            return Ok(None);
        }
        let now = Utc::now().to_rfc3339();
        let id = format!("cmt-{}", Uuid::new_v4().simple());
        let deps_json = serde_json::to_string(dependency_evidence_ids)?;
        self.db.with_conn(|conn| {
            let tx = conn.transaction()?;
            tx.execute(
                "INSERT INTO world_commitments (
                    owner_id, id, conversation_id, episode_id, assistant_message_id, kind,
                    content, raw_quote, dependency_evidence_ids_json, status, created_at, updated_at
                ) VALUES (?1,?2,?3,?4,?5,?6,?7,?8,?9,'active',?10,?10)",
                params![owner_id, id, conversation_id, episode_id, assistant_message_id, kind, content.trim(), raw_quote.trim(), deps_json, now],
            )?;
            advance_world_revision(&tx, owner_id, &now)?;
            tx.commit()?;
            Ok(())
        })?;
        Ok(Some(id))
    }
}
