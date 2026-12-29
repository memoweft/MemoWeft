//! Fail-closed 3-permission currentness contract mirroring MemoWeft `integrations/trust/currentness.py`.
//!
//! Enforces `allow_local_read`, `allow_cloud_read`, `allow_inference`, temporal validity windows
//! on observed sources, per-alias provenance isolation, and dependency propagation to commitments.

use crate::world_types::{CurrentnessSurface, ModelTier};
use rusqlite::{params, Connection, OptionalExtension, Transaction};
use std::collections::{BTreeSet, HashMap};

pub fn evidence_denial_code(
    deleted_at: Option<&str>,
    allow_local_read: bool,
    allow_cloud_read: bool,
    allow_inference: bool,
    surface: CurrentnessSurface,
    tier: ModelTier,
) -> Option<&'static str> {
    if deleted_at.is_some() {
        return Some("evidence_deleted");
    }
    match surface {
        CurrentnessSurface::Formation => {
            if !allow_inference {
                return Some("evidence_inference_denied");
            }
            match tier {
                ModelTier::Cloud if !allow_cloud_read => Some("evidence_cloud_read_denied"),
                ModelTier::Local if !allow_local_read => Some("evidence_local_read_denied"),
                _ => None,
            }
        }
        CurrentnessSurface::ModelCloud => {
            if allow_cloud_read {
                None
            } else {
                Some("evidence_cloud_read_denied")
            }
        }
        CurrentnessSurface::TrustCloud => {
            if !allow_local_read {
                Some("evidence_local_read_denied")
            } else if !allow_cloud_read {
                Some("evidence_cloud_read_denied")
            } else {
                None
            }
        }
        CurrentnessSurface::Recall | CurrentnessSurface::Export | CurrentnessSurface::TrustLocal => {
            if !allow_local_read {
                return Some("evidence_local_read_denied");
            }
            if tier == ModelTier::Cloud && !allow_cloud_read {
                return Some("evidence_cloud_read_denied");
            }
            None
        }
    }
}

pub fn linked_evidence_ids(
    conn: &Connection,
    owner_id: &str,
    object_kind: &str,
    item_id: &str,
) -> rusqlite::Result<Vec<String>> {
    let mut stmt = conn.prepare(
        "SELECT DISTINCT evidence_id FROM world_item_evidence
         WHERE owner_id = ?1 AND object_kind = ?2 AND item_id = ?3
         ORDER BY evidence_id ASC",
    )?;
    let rows = stmt.query_map(params![owner_id, object_kind, item_id], |r| r.get(0))?;
    let mut out = Vec::new();
    for r in rows {
        out.push(r?);
    }
    Ok(out)
}

pub fn all_evidence_current(
    conn: &Connection,
    owner_id: &str,
    evidence_ids: &[String],
    surface: CurrentnessSurface,
    tier: ModelTier,
    now_iso: &str,
) -> rusqlite::Result<bool> {
    if evidence_ids.is_empty() {
        return Ok(false);
    }
    let mut temporal_denied: BTreeSet<String> = BTreeSet::new();
    {
        let mut stmt = conn.prepare(
            "SELECT evidence_id FROM world_observed_sources
             WHERE owner_id = ?1 AND evidence_id IS NOT NULL
               AND (valid_at > ?2 OR (valid_until IS NOT NULL AND valid_until <= ?2))",
        )?;
        let rows = stmt.query_map(params![owner_id, now_iso], |r| r.get::<_, String>(0))?;
        for r in rows.flatten() {
            temporal_denied.insert(r);
        }
    }

    let mut stmt = conn.prepare(
        "SELECT deleted_at, allow_local_read, allow_cloud_read, allow_inference
         FROM world_evidence WHERE owner_id = ?1 AND id = ?2",
    )?;
    for eid in evidence_ids {
        if temporal_denied.contains(eid) {
            return Ok(false);
        }
        let row: Option<(Option<String>, i64, i64, i64)> = stmt
            .query_row(params![owner_id, eid], |r| {
                Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?))
            })
            .optional()?;
        let Some((del, loc, cld, inf)) = row else {
            return Ok(false);
        };
        if evidence_denial_code(del.as_deref(), loc != 0, cld != 0, inf != 0, surface, tier)
            .is_some()
        {
            return Ok(false);
        }
    }
    Ok(true)
}

pub fn any_evidence_current(
    conn: &Connection,
    owner_id: &str,
    evidence_ids: &[String],
    surface: CurrentnessSurface,
    tier: ModelTier,
    now_iso: &str,
) -> rusqlite::Result<bool> {
    if evidence_ids.is_empty() {
        return Ok(false);
    }
    for eid in evidence_ids {
        if all_evidence_current(conn, owner_id, std::slice::from_ref(eid), surface, tier, now_iso)?
        {
            return Ok(true);
        }
    }
    Ok(false)
}

/// Fail-closed visibility check for a World object (`cognition`, `entity`, `relationship`, `event`).
pub fn world_item_visible(
    conn: &Connection,
    owner_id: &str,
    object_kind: &str,
    item_id: &str,
    surface: CurrentnessSurface,
    tier: ModelTier,
    now_iso: &str,
    allow_historical: bool,
) -> rusqlite::Result<bool> {
    let table = match object_kind {
        "cognition" => "world_cognitions",
        "entity" => "world_entities",
        "relationship" => "world_relationships",
        "event" => "world_events",
        _ => return Ok(false),
    };
    let (invalid_at, archived_at, muted_at, status, content_type): (
        Option<String>,
        Option<String>,
        Option<String>,
        Option<String>,
        Option<String>,
    ) = if object_kind == "cognition" {
        let row = conn
            .query_row(
                "SELECT invalid_at, archived_at, muted_at, status, content_type FROM world_cognitions WHERE owner_id = ?1 AND id = ?2",
                params![owner_id, item_id],
                |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?, Some(r.get(3)?), Some(r.get(4)?))),
            )
            .optional()?;
        match row {
            Some(v) => v,
            None => return Ok(false),
        }
    } else {
        let sql = format!(
            "SELECT invalid_at, archived_at, muted_at FROM {table} WHERE owner_id = ?1 AND id = ?2"
        );
        let row = conn
            .query_row(&sql, params![owner_id, item_id], |r| {
                Ok((r.get(0)?, r.get(1)?, r.get(2)?, None, None))
            })
            .optional()?;
        match row {
            Some(v) => v,
            None => return Ok(false),
        }
    };
    if archived_at.is_some() || muted_at.is_some() || status.as_deref() == Some("retracted") {
        return Ok(false);
    }
    if !allow_historical && invalid_at.is_some() {
        return Ok(false);
    }
    let ev_ids = linked_evidence_ids(conn, owner_id, object_kind, item_id)?;
    if ev_ids.is_empty() {
        // An entity without direct evidence may still appear on non-formation surfaces only if explicitly seeded (e.g. `self`).
        return Ok(object_kind == "entity" && surface != CurrentnessSurface::Formation);
    }
    if !all_evidence_current(conn, owner_id, &ev_ids, surface, tier, now_iso)? {
        return Ok(false);
    }
    // Fail-closed invariant for synthesized principles: ALL linked evidences must also allow inference!
    if content_type.as_deref() == Some("higher_order_principle")
        && !all_evidence_current(conn, owner_id, &ev_ids, CurrentnessSurface::Formation, tier, now_iso)?
    {
        return Ok(false);
    }
    Ok(true)
}

/// Returns only aliases whose OWN alias-merge evidence remains current on `(surface, tier)`.
pub fn current_entity_aliases(
    conn: &Connection,
    owner_id: &str,
    entity_id: &str,
    surface: CurrentnessSurface,
    tier: ModelTier,
    now_iso: &str,
) -> rusqlite::Result<Vec<String>> {
    let mut by_alias: HashMap<String, Vec<String>> = HashMap::new();
    {
        let mut stmt = conn.prepare(
            "SELECT alias, evidence_id FROM world_entity_aliases
             WHERE owner_id = ?1 AND entity_id = ?2 ORDER BY alias ASC, evidence_id ASC",
        )?;
        let rows = stmt.query_map(params![owner_id, entity_id], |r| {
            Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?))
        })?;
        for r in rows.flatten() {
            by_alias.entry(r.0).or_default().push(r.1);
        }
    }
    let mut out = Vec::new();
    for (alias, ev_ids) in by_alias {
        if any_evidence_current(conn, owner_id, &ev_ids, surface, tier, now_iso)? {
            out.push(alias);
        }
    }
    out.sort();
    Ok(out)
}

/// Propagates an evidence retraction/deletion to every active `world_commitments` row whose
/// `dependency_evidence_ids_json` references `evidence_id`.
pub fn invalidate_dependent_commitments_tx(
    tx: &Transaction<'_>,
    owner_id: &str,
    evidence_id: &str,
    reason: &str,
    now_iso: &str,
) -> rusqlite::Result<usize> {
    let mut to_invalidate = Vec::new();
    {
        let mut stmt = tx.prepare(
            "SELECT id, dependency_evidence_ids_json FROM world_commitments
             WHERE owner_id = ?1 AND status = 'active'",
        )?;
        let rows = stmt.query_map(params![owner_id], |r| {
            Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?))
        })?;
        for (cid, deps_json) in rows.flatten() {
            let deps: Vec<String> = serde_json::from_str(&deps_json).unwrap_or_default();
            if deps.iter().any(|d| d == evidence_id) {
                to_invalidate.push(cid);
            }
        }
    }
    let mut count = 0usize;
    for cid in to_invalidate {
        count += tx.execute(
            "UPDATE world_commitments SET status = 'invalidated', invalidated_reason = ?3, updated_at = ?4
             WHERE owner_id = ?1 AND id = ?2",
            params![owner_id, cid, reason, now_iso],
        )?;
    }
    Ok(count)
}

pub fn commitment_visible(
    conn: &Connection,
    owner_id: &str,
    dep_evidence_ids: &[String],
    surface: CurrentnessSurface,
    tier: ModelTier,
    now_iso: &str,
) -> rusqlite::Result<bool> {
    if dep_evidence_ids.is_empty() {
        return Ok(true);
    }
    all_evidence_current(conn, owner_id, dep_evidence_ids, surface, tier, now_iso)
}
