//! Importer for legacy `memoweft/memoweft.sqlite3` into both the unified World relational tables
//! (`world_evidence`, `world_entities`, `world_relationships`, `world_events`, `world_cognitions`,
//! `world_transitions`, `world_observed_sources`) AND the flat `memories` / `episodes` projections
//! with full permission fidelity, `editedText` overlays, and suppression-safe idempotency.

use crate::legacy_import::{insert_memory_row, LegacyImportReport};
use crate::legacy_world_import::{import_legacy_world_tables, table_exists, WorldImportContext};
use crate::{StorageError, WeftDb};
use rusqlite::{params, Connection, OpenFlags};
use serde_json::{json, Map, Value};
use std::collections::HashSet;
use std::path::Path;
use weft_core::MemoryLayer;

fn derive_permissions_for_item(
    ctx: &WorldImportContext,
    object_kind: &str,
    item_id: &str,
) -> (bool, bool, bool, bool) {
    let Some(ev_ids) = ctx.item_evidence.get(&(object_kind.to_string(), item_id.to_string())) else {
        return (true, true, true, false);
    };
    if ev_ids.is_empty() {
        return (true, true, true, false);
    }
    let mut allow_local = true;
    let mut allow_cloud = true;
    let mut allow_infer = true;
    let mut any_deleted = false;
    for eid in ev_ids {
        if let Some(p) = ctx.evidence_perms.get(eid) {
            if p.deleted {
                any_deleted = true;
            }
            allow_local &= p.allow_local;
            allow_cloud &= p.allow_cloud;
            allow_infer &= p.allow_infer;
        }
    }
    (allow_local, allow_cloud, allow_infer, any_deleted)
}

fn load_active_suppression_terms_raw(conn: &Connection, owner_id: &str) -> HashSet<String> {
    if !table_exists(conn, "memory_suppressions") {
        return HashSet::new();
    }
    let Ok(mut stmt) = conn.prepare(
        "SELECT terms_json FROM memory_suppressions WHERE owner_id=?1 AND active=1",
    ) else {
        return HashSet::new();
    };
    let mut out = HashSet::new();
    if let Ok(rows) = stmt.query_map(params![owner_id], |r| r.get::<_, String>(0)) {
        for raw in rows.flatten() {
            if let Ok(arr) = serde_json::from_str::<Vec<String>>(&raw) {
                for t in arr {
                    let low = t.trim().to_lowercase();
                    if low.chars().count() >= 2 {
                        out.insert(low);
                    }
                }
            }
        }
    }
    out
}

fn suppressed_by_terms(text: &str, terms: &HashSet<String>) -> bool {
    if terms.is_empty() {
        return false;
    }
    let low = text.to_lowercase();
    terms.iter().any(|t| low.contains(t))
}

pub(crate) fn import_memoweft_sqlite(
    db: &WeftDb,
    owner_id: &str,
    sqlite_path: &Path,
    annotations: &Map<String, Value>,
    now: &str,
    report: &mut LegacyImportReport,
) -> Result<(), StorageError> {
    let flags = OpenFlags::SQLITE_OPEN_READ_ONLY | OpenFlags::SQLITE_OPEN_NO_MUTEX;
    let src = Connection::open_with_flags(sqlite_path, flags)?;

    let mut mem_rows: Vec<(String, String, String, String, f64, bool, String, String, String)> = Vec::new();
    if table_exists(&src, "cognition") {
        let mut stmt = src.prepare(
            "SELECT id, content, content_type, confidence, muted_at, created_at, updated_at
             FROM cognition WHERE invalid_at IS NULL AND archived_at IS NULL",
        )?;
        let rows = stmt.query_map([], |r| {
            Ok((
                r.get::<_, String>(0)?, r.get::<_, String>(1)?, r.get::<_, String>(2)?,
                r.get::<_, i64>(3).unwrap_or(80), r.get::<_, Option<String>>(4)?,
                r.get::<_, String>(5)?, r.get::<_, String>(6)?,
            ))
        })?;
        for r in rows {
            let (id, content, ctype, conf, muted_at, created_at, updated_at) = r?;
            if content.trim().is_empty() {
                continue;
            }
            let kind = if ctype == "preference" { "preference" } else { "cognition" };
            let conf_f = if conf > 100 { ((conf.clamp(10, 1000)) as f64) / 1000.0 } else { ((conf.clamp(10, 100)) as f64) / 100.0 };
            mem_rows.push((
                "cognition".to_string(), kind.to_string(), id, content, conf_f,
                muted_at.is_some(), created_at.clone(), updated_at, created_at,
            ));
        }
    }
    if table_exists(&src, "relationship") {
        let mut stmt = src.prepare(
            "SELECT id, content, confidence, created_at, updated_at FROM relationship WHERE invalid_at IS NULL",
        )?;
        for r in stmt.query_map([], |r| {
            Ok((
                r.get::<_, String>(0)?, r.get::<_, String>(1)?,
                r.get::<_, i64>(2).unwrap_or(80), r.get::<_, String>(3)?, r.get::<_, String>(4)?,
            ))
        })? {
            let (id, content, conf, created_at, updated_at) = r?;
            if content.trim().is_empty() {
                continue;
            }
            let conf_f = if conf > 100 { ((conf.clamp(10, 1000)) as f64) / 1000.0 } else { ((conf.clamp(10, 100)) as f64) / 100.0 };
            mem_rows.push((
                "relationship".to_string(), "relationship".to_string(), id, content, conf_f,
                false, created_at.clone(), updated_at, created_at,
            ));
        }
    }
    if table_exists(&src, "world_event") {
        let mut stmt = src.prepare(
            "SELECT id, content, confidence, occurred_at, created_at, updated_at FROM world_event WHERE invalid_at IS NULL",
        )?;
        for r in stmt.query_map([], |r| {
            Ok((
                r.get::<_, String>(0)?, r.get::<_, String>(1)?, r.get::<_, i64>(2).unwrap_or(80),
                r.get::<_, Option<String>>(3)?, r.get::<_, String>(4)?, r.get::<_, String>(5)?,
            ))
        })? {
            let (id, content, conf, occurred_at, created_at, updated_at) = r?;
            if content.trim().is_empty() {
                continue;
            }
            let conf_f = if conf > 100 { ((conf.clamp(10, 1000)) as f64) / 1000.0 } else { ((conf.clamp(10, 100)) as f64) / 100.0 };
            let occ = occurred_at.unwrap_or_else(|| created_at.clone());
            mem_rows.push((
                "event".to_string(), "world_event".to_string(), id, content, conf_f,
                false, created_at, updated_at, occ,
            ));
        }
    }

    // Read ALL non-deleted evidence rows (NO LIMIT 300!) for episode timeline projection
    let mut ev_rows: Vec<(String, String, String, String, String, bool)> = Vec::new();
    if table_exists(&src, "evidence") {
        let mut stmt = src.prepare(
            "SELECT id, summary, raw_content, occurred_at, recorded_at, source_kind
             FROM evidence WHERE deleted_at IS NULL ORDER BY occurred_at DESC",
        )?;
        for r in stmt.query_map([], |r| {
            let sk: String = r.get(5)?;
            Ok((
                r.get::<_, String>(0)?, r.get::<_, String>(1)?, r.get::<_, String>(2)?,
                r.get::<_, String>(3)?, r.get::<_, String>(4)?, sk == "observed",
            ))
        })? {
            let row = r?;
            if !row.1.trim().is_empty() || !row.2.trim().is_empty() {
                ev_rows.push(row);
            }
        }
    }

    db.with_conn(|conn| {
        let sup_terms = load_active_suppression_terms_raw(conn, owner_id);
        let tx = conn.transaction()?;

        // First: lossless import of all World relational tables!
        let ctx = import_legacy_world_tables(&src, &tx, owner_id, now, report)?;

        // Second: project active core items into `memories` with editedText overlay, revisions & 3-permissions
        for (obj_kind, kind, id, raw_content, conf, muted_row, created_at, updated_at, occurred_at) in &mem_rows {
            if ctx.deleted_keys.contains(&format!("{obj_kind}:{id}"))
                || ctx.deleted_keys.contains(&format!("{kind}:{id}"))
            {
                continue;
            }
            let (allow_local, allow_cloud, allow_infer, any_ev_deleted) =
                derive_permissions_for_item(&ctx, obj_kind, id);
            if any_ev_deleted {
                continue;
            }
            let ann = annotations
                .get(&format!("cognition:{id}"))
                .or_else(|| annotations.get(&format!("{kind}:{id}")))
                .or_else(|| annotations.get(&format!("{obj_kind}:{id}")))
                .and_then(Value::as_object);
            let edited_text = ann
                .and_then(|a| a.get("editedText"))
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty());
            let effective_text = edited_text.unwrap_or(raw_content.as_str());
            if suppressed_by_terms(effective_text, &sup_terms) {
                continue;
            }
            let mut revs: Vec<Value> = ann
                .and_then(|a| a.get("revisions"))
                .and_then(Value::as_array)
                .cloned()
                .unwrap_or_default();
            if edited_text.is_some() && effective_text != raw_content.as_str() {
                revs.push(json!({
                    "version": 1,
                    "text": raw_content,
                    "updatedAt": created_at,
                    "reason": "legacy_original"
                }));
            }
            let version = ann
                .and_then(|a| a.get("version"))
                .and_then(Value::as_i64)
                .unwrap_or_else(|| if edited_text.is_some() { 2 } else { 1 });
            let pinned = ann.and_then(|a| a.get("pinned")).and_then(Value::as_bool).unwrap_or(false);
            let muted = *muted_row || ann.and_then(|a| a.get("muted")).and_then(Value::as_bool).unwrap_or(false);
            let explicit_layer = ann
                .and_then(|a| a.get("layer"))
                .and_then(Value::as_str)
                .and_then(MemoryLayer::from_str_opt);
            let explicit_topic = ann.and_then(|a| a.get("topic")).and_then(Value::as_str);
            let tags_json = ann.and_then(|a| a.get("tags")).map(|v| v.to_string()).unwrap_or_else(|| "[]".to_string());
            let recall = ann.and_then(|a| a.get("recallCount")).and_then(Value::as_i64).unwrap_or(0);
            let stability = ann
                .and_then(|a| a.get("stabilityDays"))
                .and_then(Value::as_f64)
                .unwrap_or(if pinned { 3650.0 } else { 45.0 });
            let expires_at = ann.and_then(|a| a.get("expiresAt")).and_then(Value::as_str);
            let last_accessed = ann.and_then(|a| a.get("lastAccessedAt")).and_then(Value::as_str);
            let agent_note = ann.and_then(|a| a.get("agentNote")).and_then(Value::as_str);
            let revs_json = serde_json::to_string(&revs)?;

            if insert_memory_row(
                &tx, owner_id, kind, id, "core", effective_text, explicit_layer, explicit_topic,
                pinned, muted, &tags_json, &revs_json, version, recall, stability, *conf,
                created_at, updated_at, occurred_at, expires_at, last_accessed, agent_note,
                allow_local, allow_cloud, allow_infer, edited_text,
            )? {
                report.core_memories_imported += 1;
            }
        }

        // Third: project non-observed, non-suppressed evidences into `episodes` (NO 300 cap!)
        for (id, summary, raw_content, occurred_at, recorded_at, is_observed) in &ev_rows {
            if *is_observed {
                continue;
            }
            if suppressed_by_terms(raw_content, &sup_terms) || suppressed_by_terms(summary, &sup_terms) {
                continue;
            }
            let sum_text = if summary.trim().is_empty() {
                raw_content.chars().take(160).collect::<String>()
            } else {
                summary.clone()
            };
            let quote = raw_content.chars().take(400).collect::<String>();
            let occ = if occurred_at.trim().is_empty() { now } else { occurred_at.as_str() };
            let rec = if recorded_at.trim().is_empty() { occ } else { recorded_at.as_str() };
            let ep_id = format!("ev-legacy-{id}");
            let inserted = tx.execute(
                "INSERT OR IGNORE INTO episodes (
                    owner_id, id, topic, topic_key, summary, user_quote, assistant_outcome,
                    session_id, session_title, turn, message_id, channel, event_id, tags_json,
                    occurred_at, created_at, updated_at, expires_at
                ) VALUES (?1,?2,'对话记忆','episode:legacy',?3,?4,'','','',NULL,NULL,'desktop',?5,'[]',?6,?7,?7,NULL)",
                params![owner_id, ep_id, sum_text, quote, id, occ, rec],
            )?;
            if inserted > 0 {
                tx.execute(
                    "INSERT INTO episodes_fts (owner_id, id, topic, summary, user_quote, assistant_outcome)
                     VALUES (?1,?2,'对话记忆',?3,?4,'')",
                    params![owner_id, ep_id, sum_text, quote],
                )?;
                report.episodes_imported += 1;
            }
        }
        tx.commit()?;
        Ok(())
    })?;
    Ok(())
}
