//! Lossless importer for legacy MemoWeft `cognition`, `cognition_target`, `cognition_evidence`,
//! `cognition_transitions`, `retraction`, `world_item_lifecycle`, `observed_source`, and `memory_state`.

use crate::legacy_import::LegacyImportReport;
use crate::legacy_world_import::{
    check_provenance, col_exists, normalize_legacy_conf, table_exists, WorldImportContext,
};
use crate::world_schema::ensure_world_revision_at_least;
use crate::StorageError;
use rusqlite::{params, Connection, OptionalExtension, Transaction};
use serde_json::json;
use std::collections::{HashMap, HashSet};

pub(crate) fn import_cognitions_transitions_observed(
    src: &Connection,
    tx: &Transaction<'_>,
    owner_id: &str,
    now: &str,
    ctx: &mut WorldImportContext,
    report: &mut LegacyImportReport,
) -> Result<(), StorageError> {
    if table_exists(src, "cognition_evidence") {
        let mut stmt = src.prepare("SELECT cognition_id, evidence_id, relation FROM cognition_evidence")?;
        for r in stmt.query_map([], |r| Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?, r.get::<_, String>(2)?)))? {
            let (cid, eid, rel) = r?;
            ctx.item_evidence.entry(("cognition".into(), cid.clone())).or_default().push(eid.clone());
            tx.execute(
                "INSERT OR IGNORE INTO world_item_evidence (owner_id, object_kind, item_id, evidence_id, relation) VALUES (?1,'cognition',?2,?3,?4)",
                params![owner_id, cid, eid, rel],
            )?;
        }
    }

    let mut targets: HashMap<String, (String, Option<String>)> = HashMap::new();
    if table_exists(src, "cognition_target") {
        let sql = if col_exists(src, "cognition_target", "perspective_entity_id") {
            "SELECT cognition_id, target_entity_id, perspective_entity_id FROM cognition_target"
        } else {
            "SELECT cognition_id, target_entity_id, NULL FROM cognition_target"
        };
        let mut stmt = src.prepare(sql)?;
        for r in stmt.query_map([], |r| Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?, r.get::<_, Option<String>>(2)?)))? {
            let (cid, tid, pid) = r?;
            targets.insert(cid, (tid, pid));
        }
    }

    let mut transitions_by_prior: HashMap<String, (String, String)> = HashMap::new();
    if table_exists(src, "cognition_transitions") {
        let mut stmt = src.prepare(
            "SELECT id, prior_cognition_id, replacement_cognition_id, reason, revision FROM cognition_transitions",
        )?;
        for r in stmt.query_map([], |r| {
            Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?, r.get::<_, String>(2)?, r.get::<_, String>(3)?, r.get::<_, i64>(4).unwrap_or(1)))
        })? {
            let (tid, prior, repl, reason, rev) = r?;
            let kind = if reason.to_ascii_lowercase().contains("correct") { "correct" } else { "supersede" };
            transitions_by_prior.insert(prior.clone(), (repl.clone(), reason.clone()));
            tx.execute(
                "INSERT OR IGNORE INTO world_transitions (
                    owner_id, id, object_kind, prior_item_id, replacement_item_id, transition_kind, reason, world_revision, created_at
                ) VALUES (?1,?2,'cognition',?3,?4,?5,?6,?7,?8)",
                params![owner_id, tid, prior, repl, kind, reason, rev, now],
            )?;
            report.world_transitions_imported += 1;
        }
    }

    let mut retracted_cogs: HashSet<String> = HashSet::new();
    if table_exists(src, "retraction") {
        let sql = if col_exists(src, "retraction", "prior_event_id") {
            "SELECT id, prior_cognition_id, prior_relationship_id, prior_event_id, reason, revision, created_at FROM retraction"
        } else {
            "SELECT id, prior_cognition_id, prior_relationship_id, NULL, reason, revision, created_at FROM retraction"
        };
        let mut stmt = src.prepare(sql)?;
        for r in stmt.query_map([], |r| {
            Ok((
                r.get::<_, String>(0)?, r.get::<_, Option<String>>(1)?, r.get::<_, Option<String>>(2)?,
                r.get::<_, Option<String>>(3)?, r.get::<_, String>(4)?, r.get::<_, i64>(5).unwrap_or(1),
                r.get::<_, String>(6)?,
            ))
        })? {
            let (id, pcog, prel, pev, reason, rev, cat) = r?;
            let (okind, pid) = if let Some(c) = pcog {
                retracted_cogs.insert(c.clone());
                ("cognition", c)
            } else if let Some(rel) = prel {
                ("relationship", rel)
            } else if let Some(ev) = pev {
                ("event", ev)
            } else {
                continue;
            };
            tx.execute(
                "INSERT OR IGNORE INTO world_transitions (
                    owner_id, id, object_kind, prior_item_id, replacement_item_id, transition_kind, reason, world_revision, created_at
                ) VALUES (?1,?2,?3,?4,NULL,'retract',?5,?6,?7)",
                params![owner_id, id, okind, pid, reason, rev, cat],
            )?;
            report.world_transitions_imported += 1;
        }
    }

    let mut lifecycle_map: HashMap<(String, String), (Option<String>, Option<String>)> = HashMap::new();
    if table_exists(src, "world_item_lifecycle") {
        let mut stmt = src.prepare("SELECT object_kind, item_id, archived_at, muted_at FROM world_item_lifecycle")?;
        for r in stmt.query_map([], |r| {
            Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?, r.get::<_, Option<String>>(2)?, r.get::<_, Option<String>>(3)?))
        })? {
            let (k, id, a, m) = r?;
            lifecycle_map.insert((k, id), (a, m));
        }
    }

    if table_exists(src, "cognition") {
        let mut stmt = src.prepare(
            "SELECT id, content, content_type, formed_by, confidence, cred_status, scope,
                    valid_at, invalid_at, archived_at, muted_at, created_at, updated_at
             FROM cognition",
        )?;
        for r in stmt.query_map([], |r| {
            Ok((
                r.get::<_, String>(0)?, r.get::<_, String>(1)?, r.get::<_, String>(2)?,
                r.get::<_, String>(3)?, r.get::<_, i64>(4).unwrap_or(80), r.get::<_, String>(5)?,
                r.get::<_, Option<String>>(6)?, r.get::<_, Option<String>>(7)?, r.get::<_, Option<String>>(8)?,
                r.get::<_, Option<String>>(9)?, r.get::<_, Option<String>>(10)?,
                r.get::<_, String>(11)?, r.get::<_, String>(12)?,
            ))
        })? {
            let (id, content, ctype, formed_by, conf, cred, scope, vat, inv, arch, muted, cat, uat) = r?;
            if ctx.deleted_keys.contains(&format!("cognition:{id}")) || content.trim().is_empty() {
                continue;
            }
            check_provenance(ctx, "cognition", &id, &content, inv.is_none(), report);
            let (target_kind, target_id, persp_kind, persp_json) = match targets.get(&id) {
                Some((tid, Some(pid))) => ("entity", tid.as_str(), "entity", json!([pid]).to_string()),
                Some((tid, None)) => ("entity", tid.as_str(), "self", "[]".to_string()),
                None => ("self", "self", "self", "[]".to_string()),
            };
            let (lc_arch, lc_muted) = lifecycle_map.get(&("cognition".into(), id.clone())).cloned().unwrap_or((None, None));
            let eff_arch = arch.or(lc_arch);
            let eff_muted = muted.or(lc_muted);
            let (sup_by, trn_reason) = transitions_by_prior
                .get(&id)
                .map(|(r, rsn)| (Some(r.as_str()), Some(rsn.as_str())))
                .unwrap_or((None, None));
            let status = if retracted_cogs.contains(&id) {
                "retracted"
            } else if trn_reason.is_some_and(|r| r.to_ascii_lowercase().contains("correct")) {
                "corrected"
            } else if sup_by.is_some() || inv.is_some() {
                "superseded"
            } else {
                "active"
            };
            let speaker = if formed_by == "observed" { "observed" } else { "user" };
            let eff_scope = scope.unwrap_or_else(|| "durable".to_string());
            let inserted = tx.execute(
                "INSERT OR IGNORE INTO world_cognitions (
                    owner_id, id, target_kind, target_id, perspective_kind, perspective_entity_ids_json,
                    speaker_kind, content, content_type, scope, status, valid_at, invalid_at,
                    superseded_by_id, transition_reason, formed_by, confidence, cred_status,
                    archived_at, muted_at, created_at, updated_at
                ) VALUES (?1,?2,?3,?4,?5,?6,?7,?8,?9,?10,?11,?12,?13,?14,?15,?16,?17,?18,?19,?20,?21,?22)",
                params![
                    owner_id, id, target_kind, target_id, persp_kind, persp_json, speaker,
                    content, ctype, eff_scope, status, vat, inv, sup_by, trn_reason,
                    formed_by, normalize_legacy_conf(conf), cred, eff_arch, eff_muted, cat, uat,
                ],
            )?;
            if inserted > 0 {
                tx.execute(
                    "INSERT INTO world_cognitions_fts (owner_id, id, target_id, content) VALUES (?1,?2,?3,?4)",
                    params![owner_id, id, target_id, content],
                )?;
                report.world_cognitions_imported += 1;
            }
        }
    }

    if table_exists(src, "observed_source") {
        let mut stmt = src.prepare(
            "SELECT host_id, source_hash, evidence_id, version, payload_hash, permission_version,
                    withdrawn_through, valid_at, valid_until FROM observed_source",
        )?;
        for r in stmt.query_map([], |r| {
            Ok((
                r.get::<_, String>(0)?, r.get::<_, String>(1)?, r.get::<_, Option<String>>(2)?,
                r.get::<_, String>(3)?, r.get::<_, String>(4)?, r.get::<_, String>(5)?,
                r.get::<_, Option<String>>(6)?, r.get::<_, String>(7)?, r.get::<_, Option<String>>(8)?,
            ))
        })? {
            let (host_id, sh, eid, ver, ph, pv, wt, vat, vuntil) = r?;
            let inserted = tx.execute(
                "INSERT OR IGNORE INTO world_observed_sources (
                    owner_id, host_id, source_hash, source_key_hint, evidence_id, version,
                    payload_hash, permission_version, withdrawn_through, valid_at, valid_until, updated_at
                ) VALUES (?1,?2,?3,'',?4,?5,?6,?7,?8,?9,?10,?11)",
                params![owner_id, host_id, sh, eid, ver, ph, pv, wt, vat, vuntil, now],
            )?;
            if inserted > 0 {
                report.observed_sources_imported += 1;
            }
        }
    }

    if table_exists(src, "memory_state") {
        if let Some(rev) = src
            .query_row("SELECT revision FROM memory_state WHERE singleton=1", [], |r| r.get::<_, i64>(0))
            .optional()?
        {
            if rev > 0 {
                ensure_world_revision_at_least(tx, owner_id, rev as u64, now)?;
            }
        }
    }
    Ok(())
}
