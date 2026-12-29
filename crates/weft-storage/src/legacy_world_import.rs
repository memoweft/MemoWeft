//! Lossless relational importer for legacy MemoWeft 2.0.0 SQLite World tables:
//! evidence (ALL rows, zero 300 cap), entities & per-alias provenance, relationships, and events.

use crate::legacy_import::{LegacyImportReport, UnrecoverableMigrationItem};
use crate::legacy_world_cognitions::import_cognitions_transitions_observed;
use crate::StorageError;
use rusqlite::{params, Connection, Transaction};
use serde_json::Value;
use std::collections::{HashMap, HashSet};
use weft_core::crypto::sha256_hex;

pub(crate) fn table_exists(conn: &Connection, name: &str) -> bool {
    conn.query_row(
        "SELECT EXISTS(SELECT 1 FROM sqlite_master WHERE type='table' AND name=?1)",
        params![name],
        |r| r.get::<_, bool>(0),
    )
    .unwrap_or(false)
}

pub(crate) fn col_exists(conn: &Connection, table: &str, col: &str) -> bool {
    conn.query_row(
        &format!("SELECT EXISTS(SELECT 1 FROM pragma_table_info('{table}') WHERE name=?1)"),
        params![col],
        |r| r.get::<_, bool>(0),
    )
    .unwrap_or(false)
}

pub(crate) fn normalize_legacy_conf(conf: i64) -> f64 {
    if conf > 100 {
        ((conf.clamp(10, 1000)) as f64) / 1000.0
    } else {
        ((conf.clamp(10, 100)) as f64) / 100.0
    }
}

pub(crate) struct LegacyEvidencePerms {
    pub deleted: bool,
    pub allow_local: bool,
    pub allow_cloud: bool,
    pub allow_infer: bool,
}

pub(crate) struct WorldImportContext {
    pub deleted_keys: HashSet<String>,
    pub evidence_perms: HashMap<String, LegacyEvidencePerms>,
    pub item_evidence: HashMap<(String, String), Vec<String>>,
}

pub(crate) fn check_provenance(
    ctx: &WorldImportContext,
    object_kind: &str,
    item_id: &str,
    content: &str,
    is_active: bool,
    report: &mut LegacyImportReport,
) {
    if !is_active {
        return;
    }
    let evs = ctx.item_evidence.get(&(object_kind.into(), item_id.into()));
    let reason = match evs {
        None => Some("missing_evidence_link"),
        Some(list) if list.is_empty() => Some("missing_evidence_link"),
        Some(list) => {
            if list.iter().any(|eid| !ctx.evidence_perms.contains_key(eid)) {
                Some("referenced_evidence_missing")
            } else if list.iter().all(|eid| ctx.evidence_perms.get(eid).is_some_and(|p| p.deleted)) {
                Some("referenced_evidence_deleted")
            } else {
                None
            }
        }
    };
    if let Some(code) = reason {
        report.unrecoverable_items.push(UnrecoverableMigrationItem {
            object_kind: object_kind.to_string(),
            item_id: item_id.to_string(),
            reason: code.to_string(),
            content_preview: weft_core::truncate_chars(content, 80),
        });
    }
}

pub(crate) fn import_legacy_world_tables(
    src: &Connection,
    tx: &Transaction<'_>,
    owner_id: &str,
    now: &str,
    report: &mut LegacyImportReport,
) -> Result<WorldImportContext, StorageError> {
    let mut ctx = WorldImportContext {
        deleted_keys: HashSet::new(),
        evidence_perms: HashMap::new(),
        item_evidence: HashMap::new(),
    };

    if table_exists(src, "world_delete_marker") {
        let mut stmt = src.prepare("SELECT object_kind, item_id FROM world_delete_marker")?;
        for r in stmt.query_map([], |r| Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?)))? {
            let (k, id) = r?;
            ctx.deleted_keys.insert(format!("{k}:{id}"));
        }
    }
    if table_exists(src, "hard_deleted_origin") {
        let mut stmt = src.prepare("SELECT origin_hash, evidence_id FROM hard_deleted_origin")?;
        for r in stmt.query_map([], |r| Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?)))? {
            let (oh, eid) = r?;
            tx.execute(
                "INSERT OR IGNORE INTO world_hard_deleted_origins (owner_id, origin_hash, evidence_id, deleted_at) VALUES (?1,?2,?3,?4)",
                params![owner_id, oh, eid, now],
            )?;
        }
    }

    let existing_tombstones: HashSet<String> = {
        let mut stmt = tx.prepare("SELECT origin_hash FROM world_hard_deleted_origins WHERE owner_id=?1")?;
        let res: HashSet<String> = stmt.query_map(params![owner_id], |r| r.get::<_, String>(0))?.filter_map(Result::ok).collect();
        res
    };

    // Evidence (ALL rows, zero LIMIT 300 cap)
    let mut hash_map: HashMap<String, String> = HashMap::new();
    if table_exists(src, "boundary_evidence_content") {
        let mut stmt = src.prepare("SELECT evidence_id, raw_content_hash FROM boundary_evidence_content")?;
        for r in stmt.query_map([], |r| Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?)))? {
            let (id, h) = r?;
            hash_map.insert(id, h);
        }
    }
    if table_exists(src, "evidence") {
        let sql = if col_exists(src, "evidence", "preceding_ai_context") {
            "SELECT id, source_kind, host_id, origin_id, occurred_at, recorded_at, raw_content, summary,
                    allow_local_read, allow_cloud_read, allow_inference, corrects_evidence_id, deleted_at, preceding_ai_context
             FROM evidence ORDER BY occurred_at ASC"
        } else {
            "SELECT id, source_kind, host_id, origin_id, occurred_at, recorded_at, raw_content, summary,
                    allow_local_read, allow_cloud_read, allow_inference, corrects_evidence_id, deleted_at, NULL
             FROM evidence ORDER BY occurred_at ASC"
        };
        let mut stmt = src.prepare(sql)?;
        for r in stmt.query_map([], |r| {
            Ok((
                r.get::<_, String>(0)?, r.get::<_, String>(1)?, r.get::<_, String>(2)?,
                r.get::<_, Option<String>>(3)?, r.get::<_, String>(4)?, r.get::<_, String>(5)?,
                r.get::<_, String>(6)?, r.get::<_, String>(7)?,
                r.get::<_, i64>(8).unwrap_or(1) != 0, r.get::<_, i64>(9).unwrap_or(1) != 0,
                r.get::<_, i64>(10).unwrap_or(1) != 0, r.get::<_, Option<String>>(11)?,
                r.get::<_, Option<String>>(12)?, r.get::<_, Option<String>>(13)?,
            ))
        })? {
            let (id, sk, host_id, orig, occ, rec, raw, sum, al, ac, ai, corr, del, prec) = r?;
            let orig_tombstoned = orig.as_deref().is_some_and(|o| {
                existing_tombstones.contains(&sha256_hex(format!("{owner_id}:{o}").as_bytes()))
                    || existing_tombstones.contains(&sha256_hex(o.as_bytes()))
            });
            let effective_del = if orig_tombstoned { Some(del.clone().unwrap_or_else(|| now.to_string())) } else { del.clone() };
            ctx.evidence_perms.insert(id.clone(), LegacyEvidencePerms { deleted: effective_del.is_some(), allow_local: al, allow_cloud: ac, allow_infer: ai });
            let raw_hash = hash_map.get(&id).cloned().unwrap_or_else(|| sha256_hex(raw.as_bytes()));
            let eff_raw = if effective_del.is_some() { "" } else { raw.as_str() };
            let eff_sum = if effective_del.is_some() { "" } else { sum.as_str() };
            let inserted = tx.execute(
                "INSERT OR IGNORE INTO world_evidence (
                    owner_id, id, source_kind, host_id, origin_id, occurred_at, recorded_at,
                    raw_content, summary, raw_content_hash, allow_local_read, allow_cloud_read,
                    allow_inference, corrects_evidence_id, preceding_ai_context, deleted_at
                ) VALUES (?1,?2,?3,?4,?5,?6,?7,?8,?9,?10,?11,?12,?13,?14,?15,?16)",
                params![owner_id, id, sk, host_id, orig, occ, rec, eff_raw, eff_sum, raw_hash,
                    i32::from(al), i32::from(ac), i32::from(ai), corr, prec, effective_del],
            )?;
            if inserted > 0 {
                if effective_del.is_none() && (!eff_raw.is_empty() || !eff_sum.is_empty()) {
                    tx.execute("INSERT INTO world_evidence_fts (owner_id, id, summary, raw_content) VALUES (?1,?2,?3,?4)", params![owner_id, id, eff_sum, eff_raw])?;
                }
                report.world_evidences_imported += 1;
            }
        }
    }

    // Entities (homonym-safe disambiguator) + evidence_ledger (entity support + per-alias provenance)
    let mut active_names_seen: HashSet<String> = HashSet::new();
    if table_exists(src, "entity") {
        let sql = if col_exists(src, "entity", "aliases_json") {
            "SELECT id, kind, canonical_name, invalid_at, created_at, updated_at, aliases_json FROM entity ORDER BY created_at ASC, id ASC"
        } else {
            "SELECT id, kind, canonical_name, invalid_at, created_at, updated_at, '[]' FROM entity ORDER BY created_at ASC, id ASC"
        };
        let mut stmt = src.prepare(sql)?;
        for r in stmt.query_map([], |r| {
            Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?, r.get::<_, String>(2)?,
                r.get::<_, Option<String>>(3)?, r.get::<_, String>(4)?, r.get::<_, String>(5)?, r.get::<_, String>(6)?))
        })? {
            let (id, kind, cname, inv, cat, uat, aliases_json) = r?;
            if ctx.deleted_keys.contains(&format!("entity:{id}")) { continue; }
            let disambig = if inv.is_none() && !active_names_seen.insert(cname.clone()) { id.clone() } else { String::new() };
            let inserted = tx.execute(
                "INSERT OR IGNORE INTO world_entities (owner_id, id, kind, canonical_name, disambiguator, aliases_json, invalid_at, created_at, updated_at)
                 VALUES (?1,?2,?3,?4,?5,?6,?7,?8,?9)",
                params![owner_id, id, kind, cname, disambig, aliases_json, inv, cat, uat],
            )?;
            if inserted > 0 { report.world_entities_imported += 1; }
        }
    }
    import_entity_evidence_ledger(src, tx, owner_id, now, &mut ctx)?;

    // Relationships + relationship_evidence
    if table_exists(src, "relationship_evidence") {
        let mut stmt = src.prepare("SELECT relationship_id, evidence_id, relation FROM relationship_evidence")?;
        for r in stmt.query_map([], |r| Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?, r.get::<_, String>(2)?)))? {
            let (rid, eid, rel) = r?;
            ctx.item_evidence.entry(("relationship".into(), rid.clone())).or_default().push(eid.clone());
            tx.execute(
                "INSERT OR IGNORE INTO world_item_evidence (owner_id, object_kind, item_id, evidence_id, relation) VALUES (?1,'relationship',?2,?3,?4)",
                params![owner_id, rid, eid, rel],
            )?;
        }
    }
    if table_exists(src, "relationship") {
        let mut stmt = src.prepare(
            "SELECT id, source_entity_id, target_entity_id, relation_type, content, formed_by,
                    confidence, cred_status, invalid_at, created_at, updated_at FROM relationship",
        )?;
        for r in stmt.query_map([], |r| {
            Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?, r.get::<_, String>(2)?, r.get::<_, String>(3)?,
                r.get::<_, String>(4)?, r.get::<_, String>(5)?, r.get::<_, i64>(6).unwrap_or(80),
                r.get::<_, String>(7)?, r.get::<_, Option<String>>(8)?, r.get::<_, String>(9)?, r.get::<_, String>(10)?))
        })? {
            let (id, sid, tid, rtype, content, formed_by, conf, cred, inv, cat, uat) = r?;
            if ctx.deleted_keys.contains(&format!("relationship:{id}")) { continue; }
            check_provenance(&ctx, "relationship", &id, &content, inv.is_none(), report);
            let status = if inv.is_some() { "historical" } else { "active" };
            let inserted = tx.execute(
                "INSERT OR IGNORE INTO world_relationships (
                    owner_id, id, source_entity_id, target_entity_id, relation_type, content,
                    bidirectional, status, formed_by, confidence, cred_status, invalid_at, created_at, updated_at
                ) VALUES (?1,?2,?3,?4,?5,?6,0,?7,?8,?9,?10,?11,?12,?13)",
                params![owner_id, id, sid, tid, rtype, content, status, formed_by, normalize_legacy_conf(conf), cred, inv, cat, uat],
            )?;
            if inserted > 0 { report.world_relationships_imported += 1; }
        }
    }

    // World events + world_event_evidence
    if table_exists(src, "world_event_evidence") {
        let mut stmt = src.prepare("SELECT world_event_id, evidence_id, relation FROM world_event_evidence")?;
        for r in stmt.query_map([], |r| Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?, r.get::<_, String>(2)?)))? {
            let (wid, eid, rel) = r?;
            ctx.item_evidence.entry(("event".into(), wid.clone())).or_default().push(eid.clone());
            tx.execute(
                "INSERT OR IGNORE INTO world_item_evidence (owner_id, object_kind, item_id, evidence_id, relation) VALUES (?1,'event',?2,?3,?4)",
                params![owner_id, wid, eid, rel],
            )?;
        }
    }
    if table_exists(src, "world_event") {
        let mut stmt = src.prepare(
            "SELECT id, content, occurred_at, time_expression, participants_json, objects_json,
                    formed_by, confidence, cred_status, invalid_at, created_at, updated_at FROM world_event",
        )?;
        for r in stmt.query_map([], |r| {
            Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?, r.get::<_, Option<String>>(2)?,
                r.get::<_, Option<String>>(3)?, r.get::<_, String>(4)?, r.get::<_, String>(5)?,
                r.get::<_, String>(6)?, r.get::<_, i64>(7).unwrap_or(80), r.get::<_, String>(8)?,
                r.get::<_, Option<String>>(9)?, r.get::<_, String>(10)?, r.get::<_, String>(11)?))
        })? {
            let (id, content, occ, texpr, parts, objs, formed_by, conf, cred, inv, cat, uat) = r?;
            if ctx.deleted_keys.contains(&format!("world_event:{id}")) || ctx.deleted_keys.contains(&format!("event:{id}")) { continue; }
            check_provenance(&ctx, "event", &id, &content, inv.is_none(), report);
            let inserted = tx.execute(
                "INSERT OR IGNORE INTO world_events (
                    owner_id, id, event_type, content, occurred_at, time_expression, participants_json,
                    objects_json, facets_json, formed_by, confidence, cred_status, invalid_at, created_at, updated_at
                ) VALUES (?1,?2,'occurred',?3,?4,?5,?6,?7,'{}',?8,?9,?10,?11,?12,?13)",
                params![owner_id, id, content, occ, texpr, parts, objs, formed_by, normalize_legacy_conf(conf), cred, inv, cat, uat],
            )?;
            if inserted > 0 { report.world_events_imported += 1; }
        }
    }

    import_cognitions_transitions_observed(src, tx, owner_id, now, &mut ctx, report)?;
    Ok(ctx)
}

fn import_entity_evidence_ledger(
    src: &Connection, tx: &Transaction<'_>, owner_id: &str, now: &str, ctx: &mut WorldImportContext,
) -> Result<(), StorageError> {
    if !table_exists(src, "evidence_ledger") { return Ok(()); }
    let mut stmt = src.prepare("SELECT content, payload_json FROM evidence_ledger")?;
    for r in stmt.query_map([], |r| Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?)))? {
        let (content_s, payload_s) = r?;
        let Ok(cval) = serde_json::from_str::<Value>(&content_s) else { continue };
        let Ok(pval) = serde_json::from_str::<Value>(&payload_s) else { continue };
        match cval.get("relation").and_then(Value::as_str).unwrap_or("") {
            "support" => {
                if let (Some(ent_id), Some(ev_id)) = (cval.get("entity_id").and_then(Value::as_str), cval.get("evidence_id").and_then(Value::as_str)) {
                    ctx.item_evidence.entry(("entity".into(), ent_id.into())).or_default().push(ev_id.into());
                    tx.execute(
                        "INSERT OR IGNORE INTO world_item_evidence (owner_id, object_kind, item_id, evidence_id, relation) VALUES (?1,'entity',?2,?3,'support')",
                        params![owner_id, ent_id, ev_id],
                    )?;
                }
            }
            "alias" => {
                if let (Some(ent_id), Some(alias), Some(ev_arr)) = (
                    cval.get("canonical_entity_id").and_then(Value::as_str),
                    cval.get("alias_name").and_then(Value::as_str),
                    pval.get("evidence_ids").and_then(Value::as_array),
                ) {
                    for ev in ev_arr.iter().filter_map(Value::as_str) {
                        tx.execute(
                            "INSERT OR IGNORE INTO world_entity_aliases (owner_id, entity_id, alias, evidence_id, created_at) VALUES (?1,?2,?3,?4,?5)",
                            params![owner_id, ent_id, alias, ev, now],
                        )?;
                    }
                }
            }
            _ => {}
        }
    }
    Ok(())
}
