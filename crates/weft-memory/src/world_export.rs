//! Full-account World JSON export querying SQLite directly without prompt-injection caps.
//!
//! Exports all local-readable (`allow_local_read = 1`), non-deleted records for `owner_id`
//! across `world_entities`, `world_relationships`, `world_events`, `world_cognitions`,
//! `world_commitments`, `world_evidence`, `world_transitions`, and `world_item_evidence`.

use crate::suppression::{
    is_forget_request_text, load_active_terms_conn, redact_text_by_terms, text_matches_terms,
};
use crate::world_maturity::CognitionMaturity;
use crate::world_types::{WorldCognition, WorldCommitment, WorldEvent, WorldRelationship};
use crate::{MemoryError, MemoryService};
use chrono::Utc;
use rusqlite::{params, Connection};
use serde_json::{json, Value};
use std::collections::{BTreeSet, HashMap, HashSet};

const EXPORT_MAX_ROWS: usize = 50_000;

pub(crate) fn export_full_world_json_impl(
    svc: &MemoryService,
    owner_id: &str,
) -> Result<Value, MemoryError> {
    let sphere = svc.build_sphere(owner_id, EXPORT_MAX_ROWS, false)?;
    let items: Vec<_> = sphere.items.into_iter().filter(|it| it.allow_local_read).collect();
    let episodes = svc.list_episodes(owner_id, EXPORT_MAX_ROWS)?;
    let now = Utc::now().to_rfc3339();
    let world_json = svc
        .db
        .with_conn(|conn| query_full_world_export(conn, owner_id, &now))?;

    Ok(json!({
        "schemaVersion": 2,
        "ownerId": owner_id,
        "exportedAt": now,
        "worldRevision": sphere.world_revision,
        "portrait": sphere.portrait,
        "items": items,
        "episodes": episodes,
        "world": world_json,
    }))
}

fn query_full_world_export(
    conn: &Connection,
    owner_id: &str,
    now_iso: &str,
) -> Result<Value, weft_storage::StorageError> {
    let cap = EXPORT_MAX_ROWS as i64;
    let sup_terms = load_active_terms_conn(conn, owner_id);

    // 1. Temporally invalid observed sources (excluded from Export surface)
    let mut temporal_denied: HashSet<String> = HashSet::new();
    {
        let mut st = conn.prepare(
            "SELECT evidence_id FROM world_observed_sources
             WHERE owner_id = ?1 AND evidence_id IS NOT NULL
               AND (valid_at > ?2 OR (valid_until IS NOT NULL AND valid_until <= ?2))",
        )?;
        for eid in st.query_map(params![owner_id, now_iso], |r| r.get::<_, String>(0))?.flatten() {
            temporal_denied.insert(eid);
        }
    }

    // 2. All local-readable, non-deleted world_evidence (no 6-item prompt cap!)
    let mut evidences = Vec::new();
    let mut visible_ev_ids: HashSet<String> = HashSet::new();
    let mut ev_quote_map: HashMap<String, String> = HashMap::new();
    {
        let mut st = conn.prepare(
            "SELECT id, source_kind, host_id, origin_id, session_id, message_id, occurred_at,
                    recorded_at, raw_content, summary, raw_content_hash, allow_local_read,
                    allow_cloud_read, allow_inference, corrects_evidence_id, preceding_ai_context
             FROM world_evidence
             WHERE owner_id = ?1 AND allow_local_read = 1 AND deleted_at IS NULL
             ORDER BY occurred_at DESC, recorded_at DESC LIMIT ?2",
        )?;
        let rows = st.query_map(params![owner_id, cap], |r| {
            Ok((
                r.get::<_, String>(0)?, r.get::<_, String>(1)?, r.get::<_, String>(2)?,
                r.get::<_, Option<String>>(3)?, r.get::<_, Option<String>>(4)?, r.get::<_, Option<String>>(5)?,
                r.get::<_, String>(6)?, r.get::<_, String>(7)?, r.get::<_, String>(8)?,
                r.get::<_, String>(9)?, r.get::<_, String>(10)?, r.get::<_, i64>(11)? != 0,
                r.get::<_, i64>(12)? != 0, r.get::<_, i64>(13)? != 0,
                r.get::<_, Option<String>>(14)?, r.get::<_, Option<String>>(15)?,
            ))
        })?;
        for row in rows.flatten() {
            if temporal_denied.contains(&row.0) || is_forget_request_text(&row.8) {
                continue;
            }
            let mut quote = row.8;
            let mut summary = row.9;
            if !sup_terms.is_empty() && text_matches_terms(&quote, &sup_terms) {
                let Some(redacted) = redact_text_by_terms(&quote, &sup_terms) else { continue; };
                quote = redacted.clone();
                summary = weft_core::truncate_chars(&redacted, 180);
            }
            let speaker = if row.1 == "observed" { "observed" } else { "user" };
            visible_ev_ids.insert(row.0.clone());
            ev_quote_map.insert(row.0.clone(), weft_core::truncate_chars(&quote, 160));
            evidences.push(json!({
                "id": row.0, "originKind": row.1, "sourceKind": row.1, "originId": row.3,
                "hostId": row.2, "sessionId": row.4, "messageId": row.5, "speaker": speaker,
                "quote": quote, "rawContent": quote, "summary": summary, "rawContentHash": row.10,
                "occurredAt": row.6, "recordedAt": row.7,
                "allowLocalRead": row.11, "allowCloudRead": row.12, "allowInference": row.13,
                "permissions": {
                    "allowLocalRead": row.11, "allowCloudRead": row.12, "allowInference": row.13,
                },
                "correctsEvidenceId": row.14, "precedingAiContext": row.15,
            }));
        }
    }

    // 3. All world_item_evidence links (full reverse map for fail-closed provenance)
    let mut item_ev_map: HashMap<(String, String), Vec<String>> = HashMap::new();
    let mut links = Vec::new();
    {
        let mut st = conn.prepare(
            "SELECT object_kind, item_id, evidence_id, relation FROM world_item_evidence
             WHERE owner_id = ?1 ORDER BY object_kind ASC, item_id ASC, evidence_id ASC LIMIT ?2",
        )?;
        for (kind, item_id, ev_id, relation) in st
            .query_map(params![owner_id, cap], |r| {
                Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?, r.get::<_, String>(2)?, r.get::<_, String>(3)?))
            })?
            .flatten()
        {
            item_ev_map.entry((kind.clone(), item_id.clone())).or_default().push(ev_id.clone());
            if visible_ev_ids.contains(&ev_id) {
                links.push(json!({
                    "itemKind": kind, "itemId": item_id, "evidenceId": ev_id, "relation": relation,
                }));
            }
        }
    }

    let provenance_ok = |kind: &str, id: &str, allow_unlinked: bool| -> bool {
        match item_ev_map.get(&(kind.to_string(), id.to_string())) {
            None => allow_unlinked,
            Some(ids) if ids.is_empty() => allow_unlinked,
            Some(ids) => ids.iter().all(|eid| visible_ev_ids.contains(eid)),
        }
    };

    let mut alias_map: HashMap<String, BTreeSet<String>> = HashMap::new();
    {
        let mut st = conn.prepare(
            "SELECT entity_id, alias, evidence_id FROM world_entity_aliases WHERE owner_id = ?1",
        )?;
        for (ent_id, alias, ev_id) in st
            .query_map(params![owner_id], |r| {
                Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?, r.get::<_, String>(2)?))
            })?
            .flatten()
        {
            if visible_ev_ids.contains(&ev_id) {
                alias_map.entry(ent_id).or_default().insert(alias);
            }
        }
    }

    // 4. All local-readable world_entities + entity name lookup map
    let mut entity_names = HashMap::from([("self".to_string(), "我".to_string())]);
    let mut entities = Vec::new();
    {
        let mut st = conn.prepare(
            "SELECT id, kind, canonical_name, disambiguator, archived_at, muted_at, invalid_at, created_at, updated_at
             FROM world_entities WHERE owner_id = ?1 ORDER BY updated_at DESC LIMIT ?2",
        )?;
        for r in st
            .query_map(params![owner_id, cap], |r| {
                Ok((
                    r.get::<_, String>(0)?, r.get::<_, String>(1)?, r.get::<_, String>(2)?,
                    r.get::<_, String>(3)?, r.get::<_, Option<String>>(4)?, r.get::<_, Option<String>>(5)?,
                    r.get::<_, Option<String>>(6)?, r.get::<_, String>(7)?, r.get::<_, String>(8)?,
                ))
            })?
            .flatten()
        {
            let display = if r.3.is_empty() { r.2.clone() } else { format!("{}({})", r.2, r.3) };
            entity_names.insert(r.0.clone(), display);
            if r.4.is_some() || r.5.is_some() || !provenance_ok("entity", &r.0, true) {
                continue;
            }
            let aliases: Vec<String> = alias_map.get(&r.0).map(|s| s.iter().cloned().collect()).unwrap_or_default();
            let ev_ids = item_ev_map.get(&("entity".to_string(), r.0.clone())).cloned().unwrap_or_default();
            entities.push(json!({
                "id": r.0, "kind": r.1, "canonicalName": r.2, "disambiguator": r.3,
                "aliases": aliases, "evidenceIds": ev_ids, "invalidAt": r.6,
                "createdAt": r.7, "updatedAt": r.8,
            }));
        }
    }

    // 5. All local-readable world_relationships
    let mut relationships = Vec::new();
    {
        let mut st = conn.prepare(
            "SELECT id, source_entity_id, target_entity_id, relation_type, content, bidirectional,
                    status, valid_from, valid_to, formed_by, confidence, cred_status,
                    archived_at, muted_at, invalid_at, created_at, updated_at
             FROM world_relationships WHERE owner_id = ?1 ORDER BY updated_at DESC LIMIT ?2",
        )?;
        for r in st
            .query_map(params![owner_id, cap], |r| {
                Ok((
                    r.get::<_, String>(0)?, r.get::<_, String>(1)?, r.get::<_, String>(2)?,
                    r.get::<_, String>(3)?, r.get::<_, String>(4)?, r.get::<_, i64>(5)? != 0,
                    r.get::<_, String>(6)?, r.get::<_, Option<String>>(7)?, r.get::<_, Option<String>>(8)?,
                    r.get::<_, String>(9)?, r.get::<_, f64>(10)?, r.get::<_, String>(11)?,
                    r.get::<_, Option<String>>(12)?, r.get::<_, Option<String>>(13)?,
                    r.get::<_, Option<String>>(14)?, r.get::<_, String>(15)?, r.get::<_, String>(16)?,
                ))
            })?
            .flatten()
        {
            if r.6 == "retracted" || r.12.is_some() || r.13.is_some() || r.14.is_some()
                || !provenance_ok("relationship", &r.0, false)
                || (!sup_terms.is_empty() && text_matches_terms(&r.4, &sup_terms))
            {
                continue;
            }
            let sname = entity_names.get(&r.1).cloned().unwrap_or_else(|| r.1.clone());
            let tname = entity_names.get(&r.2).cloned().unwrap_or_else(|| r.2.clone());
            let ev_ids = item_ev_map.get(&("relationship".to_string(), r.0.clone())).cloned().unwrap_or_default();
            relationships.push(WorldRelationship {
                id: r.0, source_entity_id: r.1, source_name: sname, target_entity_id: r.2,
                target_name: tname, relation_type: r.3, content: r.4, bidirectional: r.5,
                status: r.6, valid_from: r.7, valid_to: r.8, formed_by: r.9, confidence: r.10,
                cred_status: r.11, evidence_ids: ev_ids, invalid_at: r.14, created_at: r.15,
                updated_at: r.16,
            });
        }
    }

    // 6. All local-readable world_events
    let mut events = Vec::new();
    {
        let mut st = conn.prepare(
            "SELECT id, event_type, content, occurred_at, time_expression, participants_json,
                    objects_json, facets_json, formed_by, confidence, cred_status,
                    archived_at, muted_at, invalid_at, created_at, updated_at
             FROM world_events WHERE owner_id = ?1 ORDER BY occurred_at DESC, updated_at DESC LIMIT ?2",
        )?;
        for r in st
            .query_map(params![owner_id, cap], |r| {
                Ok((
                    r.get::<_, String>(0)?, r.get::<_, String>(1)?, r.get::<_, String>(2)?,
                    r.get::<_, Option<String>>(3)?, r.get::<_, Option<String>>(4)?,
                    r.get::<_, String>(5)?, r.get::<_, String>(6)?, r.get::<_, String>(7)?,
                    r.get::<_, String>(8)?, r.get::<_, f64>(9)?, r.get::<_, String>(10)?,
                    r.get::<_, Option<String>>(11)?, r.get::<_, Option<String>>(12)?,
                    r.get::<_, Option<String>>(13)?, r.get::<_, String>(14)?, r.get::<_, String>(15)?,
                ))
            })?
            .flatten()
        {
            if r.11.is_some() || r.12.is_some() || r.13.is_some()
                || !provenance_ok("event", &r.0, false)
                || (!sup_terms.is_empty() && text_matches_terms(&r.2, &sup_terms))
            {
                continue;
            }
            let ev_ids = item_ev_map.get(&("event".to_string(), r.0.clone())).cloned().unwrap_or_default();
            events.push(WorldEvent {
                id: r.0, event_type: r.1, content: r.2, occurred_at: r.3, time_expression: r.4,
                participants: serde_json::from_str(&r.5).unwrap_or_default(),
                objects: serde_json::from_str(&r.6).unwrap_or_default(),
                facets: serde_json::from_str(&r.7).unwrap_or_else(|_| json!({})),
                formed_by: r.8, confidence: r.9, cred_status: r.10, evidence_ids: ev_ids,
                invalid_at: r.13, created_at: r.14, updated_at: r.15,
            });
        }
    }

    // 7. All local-readable world_cognitions split into current vs historical
    let mut current_cognitions = Vec::new();
    let mut historical_cognitions = Vec::new();
    {
        let mut st = conn.prepare(
            "SELECT id, target_kind, target_id, perspective_kind, perspective_entity_ids_json,
                    speaker_kind, content, content_type, scope, status, valid_at, invalid_at,
                    superseded_by_id, transition_reason, structured_claim_json, formed_by,
                    confidence, cred_status, pinned, recall_count, feedback_score,
                    archived_at, muted_at, created_at, updated_at
             FROM world_cognitions WHERE owner_id = ?1 ORDER BY pinned DESC, updated_at DESC LIMIT ?2",
        )?;
        for r in st
            .query_map(params![owner_id, cap], |r| {
                Ok((
                    r.get::<_, String>(0)?, r.get::<_, String>(1)?, r.get::<_, String>(2)?,
                    r.get::<_, String>(3)?, r.get::<_, String>(4)?, r.get::<_, String>(5)?,
                    r.get::<_, String>(6)?, r.get::<_, String>(7)?, r.get::<_, String>(8)?,
                    r.get::<_, String>(9)?, r.get::<_, Option<String>>(10)?, r.get::<_, Option<String>>(11)?,
                    r.get::<_, Option<String>>(12)?, r.get::<_, Option<String>>(13)?,
                    r.get::<_, String>(14)?, r.get::<_, String>(15)?, r.get::<_, f64>(16)?,
                    r.get::<_, String>(17)?, r.get::<_, i64>(18)? != 0,
                    r.get::<_, i64>(19)?, r.get::<_, f64>(20)?,
                    r.get::<_, Option<String>>(21)?, r.get::<_, Option<String>>(22)?,
                    r.get::<_, String>(23)?, r.get::<_, String>(24)?,
                ))
            })?
            .flatten()
        {
            if r.9 == "retracted" || r.21.is_some() || r.22.is_some()
                || !provenance_ok("cognition", &r.0, false)
                || (!sup_terms.is_empty() && text_matches_terms(&r.6, &sup_terms))
            {
                continue;
            }
            let ev_ids = item_ev_map.get(&("cognition".to_string(), r.0.clone())).cloned().unwrap_or_default();
            let quotes: Vec<String> = ev_ids.iter().filter_map(|eid| ev_quote_map.get(eid).cloned()).collect();
            let tname = entity_names.get(&r.2).cloned().unwrap_or_else(|| r.2.clone());
            let is_current = r.11.is_none() && matches!(r.9.as_str(), "active" | "current" | "contradicted");
            let recall_u32 = r.19.max(0) as u32;
            let maturity = CognitionMaturity::classify(&r.9, r.11.as_deref(), ev_ids.len(), recall_u32, r.16, r.20);
            let cog = WorldCognition {
                id: r.0, target_kind: r.1, target_id: r.2, target_name: tname,
                perspective_kind: r.3,
                perspective_entity_ids: serde_json::from_str(&r.4).unwrap_or_default(),
                speaker_kind: r.5, content: r.6, content_type: r.7, scope: r.8,
                status: r.9, valid_at: r.10, invalid_at: r.11,
                superseded_by_id: r.12, transition_reason: r.13,
                structured_claim: serde_json::from_str(&r.14).unwrap_or_else(|_| json!({})),
                formed_by: r.15, confidence: r.16, cred_status: r.17, pinned: r.18,
                recall_count: recall_u32, feedback_score: r.20, maturity,
                evidence_ids: ev_ids, evidence_quotes: quotes, created_at: r.23, updated_at: r.24,
            };
            if is_current { current_cognitions.push(cog); } else { historical_cognitions.push(cog); }
        }
    }

    // 8. All active local-readable world_commitments
    let mut commitments = Vec::new();
    {
        let mut st = conn.prepare(
            "SELECT id, conversation_id, episode_id, assistant_message_id, kind, content,
                    raw_quote, dependency_evidence_ids_json, status, invalidated_reason,
                    created_at, updated_at
             FROM world_commitments WHERE owner_id = ?1 AND status = 'active'
             ORDER BY updated_at DESC LIMIT ?2",
        )?;
        for c in st
            .query_map(params![owner_id, cap], |r| {
                let deps_s: String = r.get(7)?;
                Ok(WorldCommitment {
                    id: r.get(0)?, conversation_id: r.get(1)?, episode_id: r.get(2)?,
                    assistant_message_id: r.get(3)?, kind: r.get(4)?, content: r.get(5)?,
                    raw_quote: r.get(6)?,
                    dependency_evidence_ids: serde_json::from_str(&deps_s).unwrap_or_default(),
                    status: r.get(8)?, invalidated_reason: r.get(9)?,
                    created_at: r.get(10)?, updated_at: r.get(11)?,
                })
            })?
            .flatten()
        {
            if !c.dependency_evidence_ids.is_empty()
                && !c.dependency_evidence_ids.iter().all(|eid| visible_ev_ids.contains(eid))
            {
                continue;
            }
            if !sup_terms.is_empty() && text_matches_terms(&format!("{} {}", c.content, c.raw_quote), &sup_terms) {
                continue;
            }
            commitments.push(c);
        }
    }

    // 9. All local-readable world_transitions
    let mut transitions = Vec::new();
    {
        let mut st = conn.prepare(
            "SELECT id, object_kind, prior_item_id, replacement_item_id, transition_kind, reason,
                    evidence_id, world_revision, created_at
             FROM world_transitions WHERE owner_id = ?1 ORDER BY created_at DESC LIMIT ?2",
        )?;
        for r in st
            .query_map(params![owner_id, cap], |r| {
                Ok((
                    r.get::<_, String>(0)?, r.get::<_, String>(1)?, r.get::<_, String>(2)?,
                    r.get::<_, Option<String>>(3)?, r.get::<_, String>(4)?, r.get::<_, String>(5)?,
                    r.get::<_, Option<String>>(6)?, r.get::<_, i64>(7)?, r.get::<_, String>(8)?,
                ))
            })?
            .flatten()
        {
            if r.6.as_deref().is_some_and(|eid| !visible_ev_ids.contains(eid)) {
                continue;
            }
            transitions.push(json!({
                "id": r.0, "itemKind": r.1, "fromItemId": r.2, "toItemId": r.3,
                "transitionType": r.4, "reason": r.5, "evidenceId": r.6,
                "worldRevision": r.7, "createdAt": r.8,
            }));
        }
    }

    Ok(json!({
        "entities": entities,
        "relationships": relationships,
        "events": events,
        "currentCognitions": current_cognitions,
        "historicalCognitions": historical_cognitions,
        "commitments": commitments,
        "evidences": evidences,
        "transitions": transitions,
        "itemEvidenceLinks": links,
    }))
}
