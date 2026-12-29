//! Fail-closed World read & recall queries gated by `ModelTier` and `CurrentnessSurface`.

use crate::search_options::CompiledSearchFilter;
use crate::world_currentness::{
    all_evidence_current, commitment_visible, current_entity_aliases, evidence_denial_code,
    linked_evidence_ids, world_item_visible,
};
use crate::world_maturity::CognitionMaturity;
use crate::world_recall_hydrate::{linked_evidence_matches_filter, load_evidence_quotes_filtered};
use crate::world_types::*;
use crate::{MemoryError, MemoryService};
use chrono::Utc;
use rusqlite::{params, Connection, OptionalExtension};
use serde_json::json;
use std::collections::HashMap;
use weft_core::MemoryRelationLink;

impl MemoryService {
    pub fn get_world_entity(
        &self,
        owner_id: &str,
        entity_id: &str,
        tier: ModelTier,
    ) -> Result<Option<WorldEntity>, MemoryError> {
        let now = Utc::now().to_rfc3339();
        Ok(self.db.with_conn(|conn| {
            if !world_item_visible(conn, owner_id, "entity", entity_id, CurrentnessSurface::Recall, tier, &now, false)? {
                return Ok(None);
            }
            let row = conn
                .query_row(
                    "SELECT id, kind, canonical_name, disambiguator, invalid_at, created_at, updated_at
                     FROM world_entities WHERE owner_id=?1 AND id=?2 AND invalid_at IS NULL",
                    params![owner_id, entity_id],
                    |r| {
                        Ok((
                            r.get::<_, String>(0)?, r.get::<_, String>(1)?, r.get::<_, String>(2)?,
                            r.get::<_, String>(3)?, r.get::<_, Option<String>>(4)?,
                            r.get::<_, String>(5)?, r.get::<_, String>(6)?,
                        ))
                    },
                )
                .optional()?;
            let Some((id, kind, canonical_name, disambiguator, invalid_at, created_at, updated_at)) = row else {
                return Ok(None);
            };
            let aliases = current_entity_aliases(conn, owner_id, &id, CurrentnessSurface::Recall, tier, &now)?;
            let evidence_ids = linked_evidence_ids(conn, owner_id, "entity", &id)?;
            Ok(Some(WorldEntity {
                id, kind, canonical_name, disambiguator, aliases, evidence_ids, invalid_at, created_at, updated_at,
            }))
        })?)
    }

    pub fn query_visible_world_bundle(
        &self,
        owner_id: &str,
        query: &str,
        tier: ModelTier,
        limit: usize,
    ) -> Result<WorldRecallBundle, MemoryError> {
        self.query_visible_world_bundle_with_filter(
            owner_id,
            query,
            tier,
            limit,
            &CompiledSearchFilter::default(),
        )
    }

    pub(crate) fn query_visible_world_bundle_with_filter(
        &self,
        owner_id: &str,
        query: &str,
        tier: ModelTier,
        limit: usize,
        filter: &CompiledSearchFilter,
    ) -> Result<WorldRecallBundle, MemoryError> {
        let now = Utc::now().to_rfc3339();
        let q_low = query.trim().to_lowercase();
        let cap = limit.max(1);
        let ev_scan_limit: i64 = if filter.is_unfiltered() { 600 } else { 5_000 };

        let bundle = self.db.with_conn(|conn| {
            let entity_names = load_entity_name_map(conn, owner_id)?;
            let sup_terms = crate::suppression::load_active_terms_conn(conn, owner_id);
            let cloud_deny = if tier == ModelTier::Cloud {
                Some(crate::cloud_privacy::CloudDenySet::load(conn, owner_id)?)
            } else {
                None
            };
            let mut out = WorldRecallBundle::default();

            let mut stmt = conn.prepare(
                "SELECT id, target_kind, target_id, perspective_kind, perspective_entity_ids_json,
                        speaker_kind, content, content_type, scope, status, valid_at, invalid_at,
                        superseded_by_id, transition_reason, structured_claim_json, formed_by,
                        confidence, cred_status, pinned, recall_count, feedback_score, created_at, updated_at
                 FROM world_cognitions WHERE owner_id=?1 ORDER BY pinned DESC, updated_at DESC LIMIT 1500",
            )?;
            let rows = stmt.query_map(params![owner_id], |r| {
                Ok((
                    r.get::<_, String>(0)?, r.get::<_, String>(1)?, r.get::<_, String>(2)?,
                    r.get::<_, String>(3)?, r.get::<_, String>(4)?, r.get::<_, String>(5)?,
                    r.get::<_, String>(6)?, r.get::<_, String>(7)?, r.get::<_, String>(8)?,
                    r.get::<_, String>(9)?, r.get::<_, Option<String>>(10)?, r.get::<_, Option<String>>(11)?,
                    r.get::<_, Option<String>>(12)?, r.get::<_, Option<String>>(13)?,
                    r.get::<_, String>(14)?, r.get::<_, String>(15)?, r.get::<_, f64>(16)?,
                    r.get::<_, String>(17)?, r.get::<_, i64>(18)? != 0,
                    r.get::<_, i64>(19)?, r.get::<_, f64>(20)?,
                    r.get::<_, String>(21)?, r.get::<_, String>(22)?,
                ))
            })?;
            for row in rows.flatten() {
                if row.9 == "retracted" {
                    continue;
                }
                if !sup_terms.is_empty() && crate::suppression::text_matches_terms(&row.6, &sup_terms) {
                    continue;
                }
                if cloud_deny.as_ref().is_some_and(|d| d.text_is_denied(&row.6)) {
                    continue;
                }
                let is_hist = row.11.is_some();
                if !world_item_visible(conn, owner_id, "cognition", &row.0, CurrentnessSurface::Recall, tier, &now, is_hist)? {
                    continue;
                }
                let ev_ids = linked_evidence_ids(conn, owner_id, "cognition", &row.0)?;
                let (quotes, first_ev_occ, ev_filter_ok) = load_evidence_quotes_filtered(
                    conn, owner_id, &ev_ids, tier, &sup_terms, cloud_deny.as_ref(), filter,
                )?;
                if !ev_ids.is_empty() && !ev_filter_ok {
                    continue;
                }
                if ev_ids.is_empty()
                    && !filter.matches_timestamp_pair(row.10.as_deref(), Some(&row.21))
                {
                    continue;
                }
                let tname = entity_names.get(&row.2).cloned().unwrap_or_else(|| row.2.clone());
                let hay = format!("{} {} {} {}", tname, row.6, row.7, quotes.join(" ")).to_lowercase();
                if !q_low.is_empty() && !matches_query(&hay, &q_low) && !row.18 {
                    continue;
                }
                let recall_u32 = row.19.max(0) as u32;
                let is_agent = matches!(
                    EpistemicOwner::from_cognition_fields(&row.1, &row.3, &row.5, &row.7),
                    EpistemicOwner::Agent
                );
                let now_ms = Utc::now().timestamp_millis();
                let eff_valid = row.10.or(first_ev_occ);
                let maturity = CognitionMaturity::classify_with_context(
                    &row.9, row.11.as_deref(), &row.8, eff_valid.as_deref().or(Some(row.21.as_str())),
                    is_agent, ev_ids.len(), recall_u32, row.16, row.20, now_ms,
                );
                let cog = WorldCognition {
                    id: row.0, target_kind: row.1, target_id: row.2, target_name: tname,
                    perspective_kind: row.3,
                    perspective_entity_ids: serde_json::from_str(&row.4).unwrap_or_default(),
                    speaker_kind: row.5, content: row.6, content_type: row.7, scope: row.8,
                    status: row.9, valid_at: eff_valid, invalid_at: row.11,
                    superseded_by_id: row.12, transition_reason: row.13,
                    structured_claim: serde_json::from_str(&row.14).unwrap_or_else(|_| json!({})),
                    formed_by: row.15, confidence: row.16, cred_status: row.17, pinned: row.18,
                    recall_count: recall_u32, feedback_score: row.20, maturity,
                    evidence_ids: ev_ids, evidence_quotes: quotes, created_at: row.21, updated_at: row.22,
                };
                let pre_cap = if q_low.is_empty() { cap } else { cap.max(64) };
                if is_hist {
                    if out.historical_cognitions.len() < pre_cap { out.historical_cognitions.push(cog); }
                } else if out.current_cognitions.len() < pre_cap {
                    out.current_cognitions.push(cog);
                }
            }

            out.relationships = load_visible_relationships(conn, owner_id, &entity_names, &q_low, tier, &now, cap, filter)?
                .into_iter()
                .filter(|r| sup_terms.is_empty() || !crate::suppression::text_matches_terms(&r.content, &sup_terms))
                .filter(|r| !cloud_deny.as_ref().is_some_and(|d| d.text_is_denied(&r.content) || d.text_is_denied(&r.source_name) || d.text_is_denied(&r.target_name)))
                .collect();
            out.events = load_visible_events(conn, owner_id, &q_low, tier, &now, cap, filter)?
                .into_iter()
                .filter(|e| sup_terms.is_empty() || !crate::suppression::text_matches_terms(&e.content, &sup_terms))
                .filter(|e| !cloud_deny.as_ref().is_some_and(|d| d.text_is_denied(&e.content) || e.participants.iter().any(|p| d.text_is_denied(p)) || e.objects.iter().any(|o| d.text_is_denied(o))))
                .collect();

            let mut cstmt = conn.prepare(
                "SELECT id, conversation_id, episode_id, assistant_message_id, kind, content,
                        raw_quote, dependency_evidence_ids_json, status, invalidated_reason,
                        created_at, updated_at
                 FROM world_commitments WHERE owner_id=?1 AND status='active' ORDER BY updated_at DESC LIMIT 80",
            )?;
            for c in cstmt.query_map(params![owner_id], |r| {
                let deps_s: String = r.get(7)?;
                Ok(WorldCommitment {
                    id: r.get(0)?, conversation_id: r.get(1)?, episode_id: r.get(2)?,
                    assistant_message_id: r.get(3)?, kind: r.get(4)?, content: r.get(5)?,
                    raw_quote: r.get(6)?,
                    dependency_evidence_ids: serde_json::from_str(&deps_s).unwrap_or_default(),
                    status: r.get(8)?, invalidated_reason: r.get(9)?,
                    created_at: r.get(10)?, updated_at: r.get(11)?,
                })
            })?.flatten() {
                if !filter.allows_record(Some(&c.conversation_id), Some(&c.created_at), None) {
                    continue;
                }
                if !commitment_visible(conn, owner_id, &c.dependency_evidence_ids, CurrentnessSurface::Recall, tier, &now)? {
                    continue;
                }
                if cloud_deny.as_ref().is_some_and(|d| d.text_is_denied(&c.content) || d.text_is_denied(&c.raw_quote)) {
                    continue;
                }
                let hay = format!("{} {}", c.content, c.raw_quote).to_lowercase();
                if q_low.is_empty() || matches_query(&hay, &q_low) {
                    out.commitments.push(c);
                    if out.commitments.len() >= cap { break; }
                }
            }

            let mut estmt = conn.prepare(
                "SELECT id, source_kind, host_id, origin_id, session_id, message_id, occurred_at,
                        recorded_at, raw_content, summary, raw_content_hash, allow_local_read,
                        allow_cloud_read, allow_inference, corrects_evidence_id, preceding_ai_context, deleted_at
                 FROM world_evidence WHERE owner_id=?1 AND deleted_at IS NULL ORDER BY occurred_at DESC LIMIT ?2",
            )?;
            for ev in estmt.query_map(params![owner_id, ev_scan_limit], map_evidence_row)?.flatten() {
                if !filter.allows_record(
                    ev.session_id.as_deref(),
                    Some(&ev.occurred_at),
                    Some(&ev.recorded_at),
                ) {
                    continue;
                }
                if evidence_denial_code(
                    ev.deleted_at.as_deref(), ev.permissions.allow_local_read,
                    ev.permissions.allow_cloud_read, ev.permissions.allow_inference,
                    CurrentnessSurface::Recall, tier,
                ).is_some() { continue; }
                if !all_evidence_current(conn, owner_id, std::slice::from_ref(&ev.id), CurrentnessSurface::Recall, tier, &now)? {
                    continue;
                }
                if cloud_deny.as_ref().is_some_and(|d| d.blocks_evidence(owner_id, &ev)) {
                    continue;
                }
                let mut ev = ev;
                if crate::suppression::is_forget_request_text(&ev.raw_content) {
                    continue;
                }
                if let Some(d) = cloud_deny.as_ref() {
                    d.sanitize_evidence_for_cloud(&mut ev);
                }
                if !sup_terms.is_empty() {
                    if crate::suppression::text_matches_terms(&ev.raw_content, &sup_terms) {
                        let Some(redacted) = crate::suppression::redact_text_by_terms(&ev.raw_content, &sup_terms) else {
                            continue;
                        };
                        ev.raw_content = redacted.clone();
                        ev.summary = weft_core::truncate_chars(&redacted, 180);
                    }
                    if ev.preceding_ai_context.as_deref().is_some_and(|c| crate::suppression::text_matches_terms(c, &sup_terms)) {
                        ev.preceding_ai_context = None;
                    }
                }
                let hay = format!("{} {}", ev.summary, ev.raw_content).to_lowercase();
                if q_low.is_empty() || matches_query(&hay, &q_low) {
                    out.evidence_quotes.push(ev);
                    let ev_cap = if q_low.is_empty() {
                        if filter.has_date_bounds() { cap.max(16) } else { cap.min(6) }
                    } else if !filter.is_unfiltered() {
                        cap.max(48)
                    } else {
                        cap.max(24)
                    };
                    if out.evidence_quotes.len() >= ev_cap { break; }
                }
            }
            Ok(out)
        })?;
        Ok(bundle)
    }

    pub fn build_sphere_relation_links(
        &self,
        owner_id: &str,
        tier: ModelTier,
    ) -> Result<Vec<MemoryRelationLink>, MemoryError> {
        let now = Utc::now().to_rfc3339();
        Ok(self.db.with_conn(|conn| {
            let names = load_entity_name_map(conn, owner_id)?;
            let rels = load_visible_relationships(
                conn, owner_id, &names, "", tier, &now, 200, &CompiledSearchFilter::default(),
            )?;
            Ok(rels
                .into_iter()
                .map(|r| MemoryRelationLink {
                    id: r.id, source_id: r.source_entity_id, source_name: r.source_name,
                    target_id: r.target_entity_id, target_name: r.target_name,
                    relation_type: r.relation_type, label: r.content, bidirectional: r.bidirectional,
                    status: r.status, evidence_count: r.evidence_ids.len(),
                })
                .collect())
        })?)
    }
}

fn matches_query(hay: &str, q_low: &str) -> bool {
    crate::world_recall_rank::lexical_relevance(hay, q_low) >= 3.5
}

pub(crate) fn map_evidence_row(r: &rusqlite::Row<'_>) -> rusqlite::Result<WorldEvidence> {
    Ok(WorldEvidence {
        id: r.get(0)?, source_kind: r.get(1)?, host_id: r.get(2)?, origin_id: r.get(3)?,
        session_id: r.get(4)?, message_id: r.get(5)?, occurred_at: r.get(6)?,
        recorded_at: r.get(7)?, raw_content: r.get(8)?, summary: r.get(9)?,
        raw_content_hash: r.get(10)?,
        permissions: WorldPermissions {
            allow_local_read: r.get::<_, i64>(11)? != 0,
            allow_cloud_read: r.get::<_, i64>(12)? != 0,
            allow_inference: r.get::<_, i64>(13)? != 0,
        },
        corrects_evidence_id: r.get(14)?, preceding_ai_context: r.get(15)?, deleted_at: r.get(16)?,
    })
}

pub(crate) fn load_evidence_row(conn: &Connection, owner_id: &str, id: &str) -> rusqlite::Result<WorldEvidence> {
    conn.query_row(
        "SELECT id, source_kind, host_id, origin_id, session_id, message_id, occurred_at,
                recorded_at, raw_content, summary, raw_content_hash, allow_local_read,
                allow_cloud_read, allow_inference, corrects_evidence_id, preceding_ai_context, deleted_at
         FROM world_evidence WHERE owner_id=?1 AND id=?2",
        params![owner_id, id],
        map_evidence_row,
    )
}

pub(crate) fn load_entity_name_map(conn: &Connection, owner_id: &str) -> rusqlite::Result<HashMap<String, String>> {
    let mut map = HashMap::from([("self".to_string(), "我".to_string())]);
    let mut stmt = conn.prepare("SELECT id, canonical_name, disambiguator FROM world_entities WHERE owner_id=?1")?;
    for (id, name, dis) in stmt.query_map(params![owner_id], |r| Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?, r.get::<_, String>(2)?)))?.flatten() {
        map.insert(id, if dis.is_empty() { name } else { format!("{name}({dis})") });
    }
    Ok(map)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn load_visible_relationships(
    conn: &Connection, owner_id: &str, names: &HashMap<String, String>,
    q_low: &str, tier: ModelTier, now_iso: &str, cap: usize,
    filter: &CompiledSearchFilter,
) -> rusqlite::Result<Vec<WorldRelationship>> {
    let mut stmt = conn.prepare(
        "SELECT id, source_entity_id, target_entity_id, relation_type, content, bidirectional,
                status, valid_from, valid_to, formed_by, confidence, cred_status, invalid_at,
                created_at, updated_at
         FROM world_relationships WHERE owner_id=?1 ORDER BY updated_at DESC LIMIT 600",
    )?;
    let mut out = Vec::new();
    let pre_cap = if q_low.is_empty() { cap } else { cap.max(40) };
    for r in stmt.query_map(params![owner_id], |r| {
        Ok((
            r.get::<_, String>(0)?, r.get::<_, String>(1)?, r.get::<_, String>(2)?,
            r.get::<_, String>(3)?, r.get::<_, String>(4)?, r.get::<_, i64>(5)? != 0,
            r.get::<_, String>(6)?, r.get::<_, Option<String>>(7)?, r.get::<_, Option<String>>(8)?,
            r.get::<_, String>(9)?, r.get::<_, f64>(10)?, r.get::<_, String>(11)?,
            r.get::<_, Option<String>>(12)?, r.get::<_, String>(13)?, r.get::<_, String>(14)?,
        ))
    })?.flatten() {
        if !world_item_visible(conn, owner_id, "relationship", &r.0, CurrentnessSurface::Recall, tier, now_iso, false)? {
            continue;
        }
        let sname = names.get(&r.1).cloned().unwrap_or_else(|| r.1.clone());
        let tname = names.get(&r.2).cloned().unwrap_or_else(|| r.2.clone());
        let hay = format!("{sname} {tname} {} {}", r.3, r.4).to_lowercase();
        if !q_low.is_empty() && !matches_query(&hay, q_low) { continue; }
        let ev_ids = linked_evidence_ids(conn, owner_id, "relationship", &r.0)?;
        if !ev_ids.is_empty() && !linked_evidence_matches_filter(conn, owner_id, &ev_ids, filter) {
            continue;
        }
        if ev_ids.is_empty() && !filter.matches_timestamp_pair(Some(&r.13), None) {
            continue;
        }
        out.push(WorldRelationship {
            id: r.0, source_entity_id: r.1, source_name: sname, target_entity_id: r.2,
            target_name: tname, relation_type: r.3, content: r.4, bidirectional: r.5,
            status: r.6, valid_from: r.7, valid_to: r.8, formed_by: r.9, confidence: r.10,
            cred_status: r.11, evidence_ids: ev_ids, invalid_at: r.12, created_at: r.13, updated_at: r.14,
        });
        if out.len() >= pre_cap { break; }
    }
    Ok(out)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn load_visible_events(
    conn: &Connection, owner_id: &str, q_low: &str, tier: ModelTier, now_iso: &str, cap: usize,
    filter: &CompiledSearchFilter,
) -> rusqlite::Result<Vec<WorldEvent>> {
    let mut stmt = conn.prepare(
        "SELECT id, event_type, content, occurred_at, time_expression, participants_json,
                objects_json, facets_json, formed_by, confidence, cred_status, invalid_at,
                created_at, updated_at
         FROM world_events WHERE owner_id=?1 ORDER BY occurred_at DESC, updated_at DESC LIMIT 600",
    )?;
    let mut out = Vec::new();
    let pre_cap = if q_low.is_empty() { cap } else { cap.max(40) };
    for r in stmt.query_map(params![owner_id], |r| {
        Ok((
            r.get::<_, String>(0)?, r.get::<_, String>(1)?, r.get::<_, String>(2)?,
            r.get::<_, Option<String>>(3)?, r.get::<_, Option<String>>(4)?,
            r.get::<_, String>(5)?, r.get::<_, String>(6)?, r.get::<_, String>(7)?,
            r.get::<_, String>(8)?, r.get::<_, f64>(9)?, r.get::<_, String>(10)?,
            r.get::<_, Option<String>>(11)?, r.get::<_, String>(12)?, r.get::<_, String>(13)?,
        ))
    })?.flatten() {
        if !world_item_visible(conn, owner_id, "event", &r.0, CurrentnessSurface::Recall, tier, now_iso, false)? {
            continue;
        }
        let parts: Vec<String> = serde_json::from_str(&r.5).unwrap_or_default();
        let objs: Vec<String> = serde_json::from_str(&r.6).unwrap_or_default();
        let hay = format!("{} {} {} {}", r.1, r.2, parts.join(" "), objs.join(" ")).to_lowercase();
        if !q_low.is_empty() && !matches_query(&hay, q_low) { continue; }
        let ev_ids = linked_evidence_ids(conn, owner_id, "event", &r.0)?;
        if !ev_ids.is_empty() && !linked_evidence_matches_filter(conn, owner_id, &ev_ids, filter) {
            continue;
        }
        let eff_occ = r.3.or_else(|| {
            ev_ids.first().and_then(|eid| load_evidence_row(conn, owner_id, eid).ok().map(|e| e.occurred_at))
        });
        if ev_ids.is_empty() && !filter.matches_timestamp_pair(eff_occ.as_deref(), Some(&r.12)) {
            continue;
        }
        out.push(WorldEvent {
            id: r.0, event_type: r.1, content: r.2, occurred_at: eff_occ, time_expression: r.4,
            participants: parts, objects: objs,
            facets: serde_json::from_str(&r.7).unwrap_or_else(|_| json!({})),
            formed_by: r.8, confidence: r.9, cred_status: r.10, evidence_ids: ev_ids,
            invalid_at: r.11, created_at: r.12, updated_at: r.13,
        });
        if out.len() >= pre_cap { break; }
    }
    Ok(out)
}
