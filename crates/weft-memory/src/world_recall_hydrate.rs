//! SQLite row hydration helpers for ONNX & 1-hop graph-expanded World cognitions and events,
//! enforcing `CurrentnessSurface::Recall`, `ModelTier::Cloud` privacy, and suppression tombstones.

use crate::search_options::CompiledSearchFilter;
use crate::world_currentness::{evidence_denial_code, linked_evidence_ids, world_item_visible};
use crate::world_maturity::CognitionMaturity;
use crate::world_query::load_evidence_row;
use crate::world_types::{
    CurrentnessSurface, EpistemicOwner, ModelTier, WorldCognition, WorldEvent,
};
use chrono::Utc;
use rusqlite::{params, Connection, OptionalExtension};
use serde_json::json;
use std::collections::HashMap;

pub(crate) fn load_entity_names_fast(
    conn: &Connection,
    owner_id: &str,
) -> rusqlite::Result<HashMap<String, String>> {
    let mut map = HashMap::from([("self".to_string(), "我".to_string())]);
    let mut st = conn.prepare(
        "SELECT id, canonical_name, disambiguator FROM world_entities WHERE owner_id=?1",
    )?;
    for (id, name, dis) in st
        .query_map(params![owner_id], |r| {
            Ok((
                r.get::<_, String>(0)?,
                r.get::<_, String>(1)?,
                r.get::<_, String>(2)?,
            ))
        })?
        .flatten()
    {
        map.insert(id, if dis.is_empty() { name } else { format!("{name}({dis})") });
    }
    Ok(map)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn load_visible_cognition_by_id(
    conn: &Connection,
    owner_id: &str,
    id: &str,
    names: &HashMap<String, String>,
    sup_terms: &[String],
    cloud_deny: Option<&crate::cloud_privacy::CloudDenySet>,
    tier: ModelTier,
    now_iso: &str,
    filter: &CompiledSearchFilter,
) -> rusqlite::Result<Option<(bool, WorldCognition)>> {
    let row = conn
        .query_row(
            "SELECT id, target_kind, target_id, perspective_kind, perspective_entity_ids_json,
                    speaker_kind, content, content_type, scope, status, valid_at, invalid_at,
                    superseded_by_id, transition_reason, structured_claim_json, formed_by,
                    confidence, cred_status, pinned, recall_count, feedback_score, created_at, updated_at
             FROM world_cognitions WHERE owner_id=?1 AND id=?2",
            params![owner_id, id],
            |r| {
                Ok((
                    r.get::<_, String>(0)?,
                    r.get::<_, String>(1)?,
                    r.get::<_, String>(2)?,
                    r.get::<_, String>(3)?,
                    r.get::<_, String>(4)?,
                    r.get::<_, String>(5)?,
                    r.get::<_, String>(6)?,
                    r.get::<_, String>(7)?,
                    r.get::<_, String>(8)?,
                    r.get::<_, String>(9)?,
                    r.get::<_, Option<String>>(10)?,
                    r.get::<_, Option<String>>(11)?,
                    r.get::<_, Option<String>>(12)?,
                    r.get::<_, Option<String>>(13)?,
                    r.get::<_, String>(14)?,
                    r.get::<_, String>(15)?,
                    r.get::<_, f64>(16)?,
                    r.get::<_, String>(17)?,
                    r.get::<_, i64>(18)? != 0,
                    r.get::<_, i64>(19)?,
                    r.get::<_, f64>(20)?,
                    r.get::<_, String>(21)?,
                    r.get::<_, String>(22)?,
                ))
            },
        )
        .optional()?;
    let Some(r) = row else { return Ok(None) };
    if r.9 == "retracted" {
        return Ok(None);
    }
    if !sup_terms.is_empty() && crate::suppression::text_matches_terms(&r.6, sup_terms) {
        return Ok(None);
    }
    if cloud_deny.is_some_and(|d| d.text_is_denied(&r.6)) {
        return Ok(None);
    }
    let is_hist = r.11.is_some();
    if !world_item_visible(
        conn,
        owner_id,
        "cognition",
        &r.0,
        CurrentnessSurface::Recall,
        tier,
        now_iso,
        is_hist,
    )? {
        return Ok(None);
    }
    let ev_ids = linked_evidence_ids(conn, owner_id, "cognition", &r.0)?;
    let (quotes, first_ev_occ, ev_ok) =
        load_evidence_quotes_filtered(conn, owner_id, &ev_ids, tier, sup_terms, cloud_deny, filter)?;
    if !ev_ids.is_empty() && !ev_ok {
        return Ok(None);
    }
    if ev_ids.is_empty() && !filter.matches_timestamp_pair(r.10.as_deref(), Some(&r.21)) {
        return Ok(None);
    }
    let tname = names.get(&r.2).cloned().unwrap_or_else(|| r.2.clone());
    let is_agent = matches!(
        EpistemicOwner::from_cognition_fields(&r.1, &r.3, &r.5, &r.7),
        EpistemicOwner::Agent
    );
    let eff_valid = r.10.or(first_ev_occ);
    let maturity = CognitionMaturity::classify_with_context(
        &r.9,
        r.11.as_deref(),
        &r.8,
        eff_valid.as_deref().or(Some(r.21.as_str())),
        is_agent,
        ev_ids.len(),
        r.19.max(0) as u32,
        r.16,
        r.20,
        Utc::now().timestamp_millis(),
    );
    Ok(Some((
        is_hist,
        WorldCognition {
            id: r.0,
            target_kind: r.1,
            target_id: r.2,
            target_name: tname,
            perspective_kind: r.3,
            perspective_entity_ids: serde_json::from_str(&r.4).unwrap_or_default(),
            speaker_kind: r.5,
            content: r.6,
            content_type: r.7,
            scope: r.8,
            status: r.9,
            valid_at: eff_valid,
            invalid_at: r.11,
            superseded_by_id: r.12,
            transition_reason: r.13,
            structured_claim: serde_json::from_str(&r.14).unwrap_or_else(|_| json!({})),
            formed_by: r.15,
            confidence: r.16,
            cred_status: r.17,
            pinned: r.18,
            recall_count: r.19.max(0) as u32,
            feedback_score: r.20,
            maturity,
            evidence_ids: ev_ids,
            evidence_quotes: quotes,
            created_at: r.21,
            updated_at: r.22,
        },
    )))
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn load_visible_event_by_id(
    conn: &Connection,
    owner_id: &str,
    id: &str,
    sup_terms: &[String],
    cloud_deny: Option<&crate::cloud_privacy::CloudDenySet>,
    tier: ModelTier,
    now_iso: &str,
    filter: &CompiledSearchFilter,
) -> rusqlite::Result<Option<WorldEvent>> {
    let row = conn
        .query_row(
            "SELECT id, event_type, content, occurred_at, time_expression, participants_json,
                    objects_json, facets_json, formed_by, confidence, cred_status, invalid_at, created_at, updated_at
             FROM world_events WHERE owner_id=?1 AND id=?2",
            params![owner_id, id],
            |r| {
                Ok((
                    r.get::<_, String>(0)?,
                    r.get::<_, String>(1)?,
                    r.get::<_, String>(2)?,
                    r.get::<_, Option<String>>(3)?,
                    r.get::<_, Option<String>>(4)?,
                    r.get::<_, String>(5)?,
                    r.get::<_, String>(6)?,
                    r.get::<_, String>(7)?,
                    r.get::<_, String>(8)?,
                    r.get::<_, f64>(9)?,
                    r.get::<_, String>(10)?,
                    r.get::<_, Option<String>>(11)?,
                    r.get::<_, String>(12)?,
                    r.get::<_, String>(13)?,
                ))
            },
        )
        .optional()?;
    let Some(r) = row else { return Ok(None) };
    if !sup_terms.is_empty() && crate::suppression::text_matches_terms(&r.2, sup_terms) {
        return Ok(None);
    }
    if cloud_deny.is_some_and(|d| d.text_is_denied(&r.2)) {
        return Ok(None);
    }
    if !world_item_visible(
        conn,
        owner_id,
        "event",
        &r.0,
        CurrentnessSurface::Recall,
        tier,
        now_iso,
        false,
    )? {
        return Ok(None);
    }
    let ev_ids = linked_evidence_ids(conn, owner_id, "event", &r.0)?;
    if !ev_ids.is_empty() && !linked_evidence_matches_filter(conn, owner_id, &ev_ids, filter) {
        return Ok(None);
    }
    if ev_ids.is_empty() && !filter.matches_timestamp_pair(r.3.as_deref(), Some(&r.12)) {
        return Ok(None);
    }
    Ok(Some(WorldEvent {
        id: r.0,
        event_type: r.1,
        content: r.2,
        occurred_at: r.3,
        time_expression: r.4,
        participants: serde_json::from_str(&r.5).unwrap_or_default(),
        objects: serde_json::from_str(&r.6).unwrap_or_default(),
        facets: serde_json::from_str(&r.7).unwrap_or_else(|_| json!({})),
        formed_by: r.8,
        confidence: r.9,
        cred_status: r.10,
        evidence_ids: ev_ids,
        invalid_at: r.11,
        created_at: r.12,
        updated_at: r.13,
    }))
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn load_evidence_quotes_filtered(
    conn: &Connection,
    owner_id: &str,
    ev_ids: &[String],
    tier: ModelTier,
    sup_terms: &[String],
    cloud_deny: Option<&crate::cloud_privacy::CloudDenySet>,
    filter: &CompiledSearchFilter,
) -> rusqlite::Result<(Vec<String>, Option<String>, bool)> {
    let mut out = Vec::new();
    let mut first_occ: Option<String> = None;
    let mut any_allowed = ev_ids.is_empty() || filter.is_unfiltered();
    for eid in ev_ids {
        if let Ok(ev) = load_evidence_row(conn, owner_id, eid) {
            if !filter.allows_record(
                ev.session_id.as_deref(),
                Some(&ev.occurred_at),
                Some(&ev.recorded_at),
            ) {
                continue;
            }
            any_allowed = true;
            if first_occ.is_none() && !ev.occurred_at.is_empty() {
                first_occ = Some(ev.occurred_at.clone());
            }
            if evidence_denial_code(
                ev.deleted_at.as_deref(),
                ev.permissions.allow_local_read,
                ev.permissions.allow_cloud_read,
                ev.permissions.allow_inference,
                CurrentnessSurface::Recall,
                tier,
            )
            .is_none()
                && !ev.raw_content.is_empty()
                && !cloud_deny.is_some_and(|d| d.blocks_evidence(owner_id, &ev))
            {
                let text = if sup_terms.is_empty() {
                    ev.raw_content
                } else {
                    match crate::suppression::redact_text_by_terms(&ev.raw_content, sup_terms) {
                        Some(r) => r,
                        None => continue,
                    }
                };
                out.push(weft_core::truncate_chars(&text, 160));
            }
        }
    }
    Ok((out, first_occ, any_allowed))
}

pub(crate) fn linked_evidence_matches_filter(
    conn: &Connection,
    owner_id: &str,
    ev_ids: &[String],
    filter: &CompiledSearchFilter,
) -> bool {
    if filter.is_unfiltered() || ev_ids.is_empty() {
        return true;
    }
    ev_ids.iter().any(|eid| {
        load_evidence_row(conn, owner_id, eid).is_ok_and(|ev| {
            filter.allows_record(
                ev.session_id.as_deref(),
                Some(&ev.occurred_at),
                Some(&ev.recorded_at),
            )
        })
    })
}
