//! Model-free typed observed Evidence revisions, permissions, and true withdrawal.
//!
//! 1:1 Rust parity with MemoWeft `integrations/dsh_bridge/observed.py`.

use crate::world_currentness::{all_evidence_current, invalidate_dependent_commitments_tx};
use crate::world_types::{
    CurrentnessSurface, ModelTier, ObservedEvidenceInput, ObservedReceipt, WorldPermissions,
};
use crate::{MemoryError, MemoryService};
use chrono::{DateTime, Utc};
use rusqlite::{params, OptionalExtension, Transaction};
use serde_json::{json, Value};
use weft_core::crypto::sha256_hex;
use weft_storage::world_schema::{advance_world_revision, current_world_revision};

fn validate_iso_instant(raw: &str) -> Result<String, MemoryError> {
    let dt = DateTime::parse_from_rfc3339(raw.trim())
        .map_err(|_| MemoryError::InvalidRequest("invalid_observed_time".into()))?;
    Ok(dt.with_timezone(&Utc).to_rfc3339_opts(chrono::SecondsFormat::Millis, true))
}

pub fn observed_source_hash(owner_id: &str, host_id: &str, source_key: &str) -> Result<String, MemoryError> {
    let trimmed = source_key.trim();
    if trimmed.is_empty() || trimmed != source_key || trimmed.len() > 512 {
        return Err(MemoryError::InvalidRequest("invalid_observed_source_key".into()));
    }
    Ok(sha256_hex(serde_json::to_string(&json!([owner_id, host_id, source_key]))?.as_bytes()))
}

fn delete_observed_evidence_tx(tx: &Transaction<'_>, owner_id: &str, evidence_id: &str, now_iso: &str) -> rusqlite::Result<()> {
    let state_cog_id = format!("state:{evidence_id}");
    tx.execute("DELETE FROM world_item_evidence WHERE owner_id=?1 AND evidence_id=?2", params![owner_id, evidence_id])?;
    tx.execute("DELETE FROM world_cognitions WHERE owner_id=?1 AND id=?2", params![owner_id, state_cog_id])?;
    tx.execute("DELETE FROM world_cognitions_fts WHERE owner_id=?1 AND id=?2", params![owner_id, state_cog_id])?;
    tx.execute(
        "UPDATE world_evidence SET deleted_at=?3, raw_content='', summary='', preceding_ai_context=NULL WHERE owner_id=?1 AND id=?2",
        params![owner_id, evidence_id, now_iso],
    )?;
    tx.execute("DELETE FROM world_evidence_fts WHERE owner_id=?1 AND id=?2", params![owner_id, evidence_id])?;
    let oh = sha256_hex(format!("{owner_id}:{evidence_id}").as_bytes());
    tx.execute(
        "INSERT OR REPLACE INTO world_hard_deleted_origins (owner_id, origin_hash, evidence_id, deleted_at) VALUES (?1,?2,?3,?4)",
        params![owner_id, oh, evidence_id, now_iso],
    )?;
    let _ = invalidate_dependent_commitments_tx(tx, owner_id, evidence_id, "observed_source_withdrawn", now_iso)?;
    Ok(())
}

struct ObservedRow {
    evidence_id: Option<String>,
    version: String,
    payload_hash: String,
    permission_version: String,
    withdrawn_through: Option<String>,
}

fn load_observed_row(tx: &Transaction<'_>, owner_id: &str, host_id: &str, src_hash: &str) -> rusqlite::Result<Option<ObservedRow>> {
    tx.query_row(
        "SELECT evidence_id, version, payload_hash, permission_version, withdrawn_through
         FROM world_observed_sources WHERE owner_id=?1 AND host_id=?2 AND source_hash=?3",
        params![owner_id, host_id, src_hash],
        |r| Ok(ObservedRow { evidence_id: r.get(0)?, version: r.get(1)?, payload_hash: r.get(2)?, permission_version: r.get(3)?, withdrawn_through: r.get(4)? }),
    ).optional()
}

fn apply_observed_permissions_tx(
    tx: &Transaction<'_>, owner_id: &str, host_id: &str, src_hash: &str,
    evidence_id: &str, perm_version: &str, perms: WorldPermissions,
) -> Result<bool, MemoryError> {
    let Some((old_l, old_c, old_i, deleted_at)) = tx.query_row(
        "SELECT allow_local_read, allow_cloud_read, allow_inference, deleted_at FROM world_evidence WHERE owner_id=?1 AND id=?2",
        params![owner_id, evidence_id],
        |r| Ok((r.get::<_, i64>(0)?, r.get::<_, i64>(1)?, r.get::<_, i64>(2)?, r.get::<_, Option<String>>(3)?)),
    ).optional()? else {
        return Err(MemoryError::InvalidRequest("observed_source_withdrawn".into()));
    };
    if deleted_at.is_some() {
        return Err(MemoryError::InvalidRequest("observed_source_withdrawn".into()));
    }
    let prior_pv: Option<String> = tx.query_row(
        "SELECT permission_version FROM world_observed_sources WHERE owner_id=?1 AND host_id=?2 AND source_hash=?3",
        params![owner_id, host_id, src_hash],
        |r| r.get(0),
    ).optional()?;
    let nv = (i64::from(perms.allow_local_read), i64::from(perms.allow_cloud_read), i64::from(perms.allow_inference));
    if prior_pv.as_deref() == Some(perm_version) && ((old_l == 0 && nv.0 == 1) || (old_c == 0 && nv.1 == 1) || (old_i == 0 && nv.2 == 1)) {
        return Err(MemoryError::InvalidRequest("observed_permission_conflict".into()));
    }
    tx.execute(
        "UPDATE world_evidence SET allow_local_read=?3, allow_cloud_read=?4, allow_inference=?5 WHERE owner_id=?1 AND id=?2",
        params![owner_id, evidence_id, nv.0, nv.1, nv.2],
    )?;
    tx.execute(
        "UPDATE world_observed_sources SET permission_version=?4 WHERE owner_id=?1 AND host_id=?2 AND source_hash=?3",
        params![owner_id, host_id, src_hash, perm_version],
    )?;
    Ok((old_l, old_c, old_i) != nv || prior_pv.as_deref() != Some(perm_version))
}

impl MemoryService {
    pub fn upsert_observed(&self, owner_id: &str, host_id: &str, input: ObservedEvidenceInput) -> Result<ObservedReceipt, MemoryError> {
        if input.content.len() > 65_536 {
            return Err(MemoryError::InvalidRequest("invalid_observed_content".into()));
        }
        let version = validate_iso_instant(&input.version)?;
        let occurred_at = validate_iso_instant(&input.occurred_at)?;
        let valid_at = validate_iso_instant(&input.valid_at)?;
        let valid_until = match input.valid_until.as_deref() {
            Some(v) => {
                let norm = validate_iso_instant(v)?;
                if norm <= valid_at { return Err(MemoryError::InvalidRequest("invalid_observed_time_range".into())); }
                Some(norm)
            }
            None => None,
        };
        let src_hash = observed_source_hash(owner_id, host_id, &input.source_key)?;
        let payload_hash = sha256_hex(serde_json::to_string(&json!([input.content, occurred_at, valid_at, valid_until]))?.as_bytes());
        let now = Utc::now().to_rfc3339();
        let mut perms = input.permissions;

        let mut guard = self.db.lock()?;
        let tx = guard.transaction()?;
        let before = current_world_revision(&tx, owner_id)?;
        let row = load_observed_row(&tx, owner_id, host_id, &src_hash)?;
        let mut evidence_id = row.as_ref().and_then(|r| r.evidence_id.clone());
        let mut changed = false;

        if let Some(ref existing) = row {
            if existing.withdrawn_through.as_deref().is_some_and(|wt| version.as_str() <= wt) {
                return Err(MemoryError::InvalidRequest("observed_source_withdrawn".into()));
            }
            if version < existing.version {
                return Err(MemoryError::InvalidRequest("stale_observed_version".into()));
            }
            if version == existing.version && payload_hash != existing.payload_hash {
                return Err(MemoryError::InvalidRequest("observed_version_conflict".into()));
            }
            if version < existing.permission_version {
                if let Some(ref eid) = evidence_id {
                    if let Some((l, c, i)) = tx.query_row(
                        "SELECT allow_local_read, allow_cloud_read, allow_inference FROM world_evidence WHERE owner_id=?1 AND id=?2",
                        params![owner_id, eid],
                        |r| Ok((r.get::<_, i64>(0)?, r.get::<_, i64>(1)?, r.get::<_, i64>(2)?)),
                    ).optional()? {
                        perms = WorldPermissions { allow_local_read: l != 0, allow_cloud_read: c != 0, allow_inference: i != 0 };
                    }
                }
            }
            if let Some(ref old_eid) = evidence_id {
                if payload_hash != existing.payload_hash {
                    delete_observed_evidence_tx(&tx, owner_id, old_eid, &now)?;
                    evidence_id = None;
                }
            }
        }

        if evidence_id.is_none() {
            let new_eid = format!("observed:{}", sha256_hex(format!("{src_hash}:{version}:{payload_hash}").as_bytes()));
            let exists: bool = tx.query_row(
                "SELECT EXISTS(SELECT 1 FROM world_evidence WHERE owner_id=?1 AND id=?2)",
                params![owner_id, new_eid], |r| r.get(0),
            )?;
            if exists {
                return Err(MemoryError::InvalidRequest("observed_source_withdrawn".into()));
            }
            let raw_hash = sha256_hex(input.content.as_bytes());
            tx.execute(
                "INSERT INTO world_evidence (owner_id, id, source_kind, host_id, origin_id, occurred_at, recorded_at,
                 raw_content, summary, raw_content_hash, allow_local_read, allow_cloud_read, allow_inference)
                 VALUES (?1,?2,'observed',?3,?2,?4,?5,?6,?6,?7,?8,?9,?10)",
                params![owner_id, new_eid, host_id, occurred_at, now, input.content, raw_hash,
                    i32::from(perms.allow_local_read), i32::from(perms.allow_cloud_read), i32::from(perms.allow_inference)],
            )?;
            tx.execute("INSERT INTO world_evidence_fts (owner_id, id, summary, raw_content) VALUES (?1,?2,?3,?3)", params![owner_id, new_eid, input.content])?;
            if !input.content.trim().is_empty() {
                let cog_id = format!("state:{new_eid}");
                tx.execute(
                    "INSERT INTO world_cognitions (owner_id, id, target_kind, target_id, perspective_kind, speaker_kind,
                     content, content_type, scope, status, valid_at, formed_by, confidence, cred_status, created_at, updated_at)
                     VALUES (?1,?2,'self','self','self','observed',?3,'state','transient_state','active',?4,'observed',0.5,'limited',?5,?5)",
                    params![owner_id, cog_id, input.content, valid_at, now],
                )?;
                tx.execute("INSERT INTO world_cognitions_fts (owner_id, id, target_id, content) VALUES (?1,?2,'self',?3)", params![owner_id, cog_id, input.content])?;
                tx.execute(
                    "INSERT OR IGNORE INTO world_item_evidence (owner_id, object_kind, item_id, evidence_id, relation) VALUES (?1,'cognition',?2,?3,'support')",
                    params![owner_id, cog_id, new_eid],
                )?;
            }
            evidence_id = Some(new_eid);
            changed = true;
        }

        let eid_str = evidence_id.as_deref().unwrap_or_default();
        if row.is_none() {
            tx.execute(
                "INSERT INTO world_observed_sources (owner_id, host_id, source_hash, source_key_hint, evidence_id, version,
                 payload_hash, permission_version, withdrawn_through, valid_at, valid_until, updated_at)
                 VALUES (?1,?2,?3,?4,?5,?6,?7,?6,NULL,?8,?9,?10)",
                params![owner_id, host_id, src_hash, input.source_key, eid_str, version, payload_hash, valid_at, valid_until, now],
            )?;
        } else {
            changed = changed || row.as_ref().is_some_and(|r| r.version != version);
            tx.execute(
                "UPDATE world_observed_sources SET evidence_id=?4, version=?5, payload_hash=?6, valid_at=?7, valid_until=?8, updated_at=?9
                 WHERE owner_id=?1 AND host_id=?2 AND source_hash=?3",
                params![owner_id, host_id, src_hash, eid_str, version, payload_hash, valid_at, valid_until, now],
            )?;
        }
        if row.as_ref().is_none_or(|r| version.as_str() >= r.permission_version.as_str()) {
            changed = apply_observed_permissions_tx(&tx, owner_id, host_id, &src_hash, eid_str, &version, perms)? || changed;
        }
        let after = if changed { advance_world_revision(&tx, owner_id, &now)? } else { before };
        tx.commit()?;
        Ok(ObservedReceipt {
            source_hash: src_hash, evidence_id,
            result_state: if changed { "applied" } else { "no_change" }.into(),
            before_revision: before, after_revision: after, world_revision: after, model_call_count: 0,
        })
    }

    pub fn update_observed_permissions(
        &self, owner_id: &str, host_id: &str, source_key: &str, permission_version: &str, perms: WorldPermissions,
    ) -> Result<ObservedReceipt, MemoryError> {
        let pv = validate_iso_instant(permission_version)?;
        let src_hash = observed_source_hash(owner_id, host_id, source_key)?;
        let now = Utc::now().to_rfc3339();
        let mut guard = self.db.lock()?;
        let tx = guard.transaction()?;
        let before = current_world_revision(&tx, owner_id)?;
        let Some(row) = load_observed_row(&tx, owner_id, host_id, &src_hash)? else { return Err(MemoryError::NotFound); };
        let Some(eid) = row.evidence_id else { return Err(MemoryError::NotFound); };
        if pv < row.permission_version {
            return Err(MemoryError::InvalidRequest("stale_observed_permissions".into()));
        }
        let changed = apply_observed_permissions_tx(&tx, owner_id, host_id, &src_hash, &eid, &pv, perms)?;
        let after = if changed { advance_world_revision(&tx, owner_id, &now)? } else { before };
        tx.commit()?;
        Ok(ObservedReceipt {
            source_hash: src_hash, evidence_id: Some(eid),
            result_state: if changed { "applied" } else { "no_change" }.into(),
            before_revision: before, after_revision: after, world_revision: after, model_call_count: 0,
        })
    }

    pub fn retract_observed(&self, owner_id: &str, host_id: &str, source_key: &str, withdrawn_through: &str) -> Result<ObservedReceipt, MemoryError> {
        let wt = validate_iso_instant(withdrawn_through)?;
        let src_hash = observed_source_hash(owner_id, host_id, source_key)?;
        let now = Utc::now().to_rfc3339();
        let mut guard = self.db.lock()?;
        let tx = guard.transaction()?;
        let before = current_world_revision(&tx, owner_id)?;
        let row = load_observed_row(&tx, owner_id, host_id, &src_hash)?;
        let mut changed = false;
        match row {
            None => {
                tx.execute(
                    "INSERT INTO world_observed_sources (owner_id, host_id, source_hash, source_key_hint, evidence_id, version,
                     payload_hash, permission_version, withdrawn_through, valid_at, valid_until, updated_at)
                     VALUES (?1,?2,?3,'',NULL,?4,'',?4,?4,?4,NULL,?5)",
                    params![owner_id, host_id, src_hash, wt, now],
                )?;
                changed = true;
            }
            Some(existing) => {
                if wt < existing.version { return Err(MemoryError::InvalidRequest("stale_observed_withdrawal".into())); }
                if let Some(eid) = existing.evidence_id {
                    delete_observed_evidence_tx(&tx, owner_id, &eid, &now)?;
                    changed = true;
                }
                if existing.withdrawn_through.as_deref().is_none_or(|prev| wt.as_str() > prev) {
                    changed = true;
                }
                tx.execute(
                    "UPDATE world_observed_sources SET source_key_hint='', evidence_id=NULL, payload_hash='', withdrawn_through=?4, updated_at=?5
                     WHERE owner_id=?1 AND host_id=?2 AND source_hash=?3",
                    params![owner_id, host_id, src_hash, wt, now],
                )?;
            }
        }
        let after = if changed { advance_world_revision(&tx, owner_id, &now)? } else { before };
        tx.commit()?;
        Ok(ObservedReceipt {
            source_hash: src_hash, evidence_id: None,
            result_state: if changed { "applied" } else { "no_change" }.into(),
            before_revision: before, after_revision: after, world_revision: after, model_call_count: 0,
        })
    }

    pub fn list_visible_observed_health(&self, owner_id: &str, tier: ModelTier) -> Result<Vec<Value>, MemoryError> {
        let now = Utc::now().to_rfc3339();
        Ok(self.db.with_conn(|conn| {
            let mut stmt = conn.prepare(
                "SELECT o.source_hash, o.source_key_hint, o.evidence_id, o.version, o.permission_version,
                        o.valid_at, o.valid_until, e.raw_content, e.occurred_at,
                        e.allow_local_read, e.allow_cloud_read, e.allow_inference
                 FROM world_observed_sources o
                 JOIN world_evidence e ON e.owner_id = o.owner_id AND e.id = o.evidence_id
                 WHERE o.owner_id = ?1 AND o.evidence_id IS NOT NULL AND e.deleted_at IS NULL
                 ORDER BY e.occurred_at DESC",
            )?;
            let mut out = Vec::new();
            for row in stmt.query_map(params![owner_id], |r| {
                Ok((
                    r.get::<_, String>(0)?, r.get::<_, String>(1)?, r.get::<_, String>(2)?,
                    r.get::<_, String>(3)?, r.get::<_, String>(4)?, r.get::<_, String>(5)?,
                    r.get::<_, Option<String>>(6)?, r.get::<_, String>(7)?, r.get::<_, String>(8)?,
                    r.get::<_, i64>(9)? != 0, r.get::<_, i64>(10)? != 0, r.get::<_, i64>(11)? != 0,
                ))
            })?.flatten() {
                if !all_evidence_current(conn, owner_id, std::slice::from_ref(&row.2), CurrentnessSurface::Recall, tier, &now)? {
                    continue;
                }
                out.push(json!({
                    "sourceHash": row.0, "sourceKey": row.1, "evidenceId": row.2, "version": row.3,
                    "permissionVersion": row.4, "validAt": row.5, "validUntil": row.6,
                    "content": row.7, "occurredAt": row.8,
                    "permissions": { "allowLocalRead": row.9, "allowCloudRead": row.10, "allowInference": row.11 }
                }));
            }
            Ok(out)
        })?)
    }
}
