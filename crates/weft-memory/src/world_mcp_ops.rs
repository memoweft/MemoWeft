//! Read-only World listings, memory-graph summary, and non-destructive cognition muting
//! for MCP and external engine callers, strictly enforcing `CurrentnessSurface::Recall`
//! and `ModelTier` cloud-privacy isolation.

use crate::cloud_privacy::CloudDenySet;
use crate::world_currentness::{
    all_evidence_current, current_entity_aliases, evidence_denial_code, linked_evidence_ids,
    world_item_visible,
};
use crate::search_options::CompiledSearchFilter;
use crate::world_maturity::CognitionMaturity;
use crate::world_query::{
    load_entity_name_map, load_visible_events, load_visible_relationships, map_evidence_row,
};
use crate::world_recall_hydrate::load_evidence_quotes_filtered;
use crate::world_types::{
    CurrentnessSurface, EpistemicOwner, ModelTier, WorldCognition, WorldEntity, WorldEvent,
    WorldEvidence, WorldRelationship,
};
use crate::{MemoryError, MemoryService};
use chrono::Utc;
use rusqlite::{params, OptionalExtension};
use serde::{Deserialize, Serialize};
use serde_json::json;
use std::collections::HashSet;
use weft_storage::world_schema::advance_world_revision;

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct MutedCognitionSnapshot {
    pub id: String,
    pub content: String,
    pub content_type: String,
    pub confidence: f64,
    pub cred_status: String,
    pub status: String,
    pub muted_at: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct MuteCognitionResult {
    pub muted: bool,
    pub cognition: Option<MutedCognitionSnapshot>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct WorldGraphAssociation {
    pub src_kind: String,
    pub src_id: String,
    pub dst_kind: String,
    pub dst_id: String,
    pub weight: f64,
    pub reason_kind: String,
    pub co_recall_count: u32,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct WorldGraphStats {
    pub entity_count: usize,
    pub relationship_count: usize,
    pub association_count: usize,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct WorldGraphSummary {
    pub entities: Vec<WorldEntity>,
    pub relationships: Vec<WorldRelationship>,
    pub associations: Vec<WorldGraphAssociation>,
    pub stats: WorldGraphStats,
}

impl MemoryService {
    /// List visible World cognitions respecting `tier`, `CurrentnessSurface::Recall`,
    /// cloud privacy deny-sets, active suppressions, and optional historical inclusion.
    pub fn list_visible_world_cognitions(
        &self,
        owner_id: &str,
        tier: ModelTier,
        include_historical: bool,
        limit: usize,
    ) -> Result<Vec<WorldCognition>, MemoryError> {
        let cap = limit.clamp(1, 200);
        let now = Utc::now().to_rfc3339();
        let now_ms = Utc::now().timestamp_millis();
        self.db.with_conn(|conn| {
            let names = load_entity_name_map(conn, owner_id)?;
            let sup_terms = crate::suppression::load_active_terms_conn(conn, owner_id);
            let cloud_deny = (tier == ModelTier::Cloud).then(|| CloudDenySet::load(conn, owner_id)).transpose()?;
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
                    r.get::<_, i64>(19)?, r.get::<_, f64>(20)?, r.get::<_, String>(21)?, r.get::<_, String>(22)?,
                ))
            })?;
            let mut out = Vec::new();
            for row in rows.flatten() {
                let is_hist = row.11.is_some();
                if row.9 == "retracted"
                    || (is_hist && !include_historical)
                    || (!sup_terms.is_empty() && crate::suppression::text_matches_terms(&row.6, &sup_terms))
                    || cloud_deny.as_ref().is_some_and(|d| d.text_is_denied(&row.6))
                    || !world_item_visible(conn, owner_id, "cognition", &row.0, CurrentnessSurface::Recall, tier, &now, is_hist)?
                {
                    continue;
                }
                let ev_ids = linked_evidence_ids(conn, owner_id, "cognition", &row.0)?;
                let (quotes, first_ev_occ, _) = load_evidence_quotes_filtered(
                    conn, owner_id, &ev_ids, tier, &sup_terms, cloud_deny.as_ref(),
                    &CompiledSearchFilter::default(),
                )?;
                let tname = names.get(&row.2).cloned().unwrap_or_else(|| row.2.clone());
                let recall_u32 = row.19.max(0) as u32;
                let is_agent = matches!(EpistemicOwner::from_cognition_fields(&row.1, &row.3, &row.5, &row.7), EpistemicOwner::Agent);
                let eff_valid = row.10.or(first_ev_occ);
                let maturity = CognitionMaturity::classify_with_context(
                    &row.9, row.11.as_deref(), &row.8, eff_valid.as_deref().or(Some(row.21.as_str())),
                    is_agent, ev_ids.len(), recall_u32, row.16, row.20, now_ms,
                );
                out.push(WorldCognition {
                    id: row.0, target_kind: row.1, target_id: row.2, target_name: tname,
                    perspective_kind: row.3, perspective_entity_ids: serde_json::from_str(&row.4).unwrap_or_default(),
                    speaker_kind: row.5, content: row.6, content_type: row.7, scope: row.8,
                    status: row.9, valid_at: eff_valid, invalid_at: row.11,
                    superseded_by_id: row.12, transition_reason: row.13,
                    structured_claim: serde_json::from_str(&row.14).unwrap_or_else(|_| json!({})),
                    formed_by: row.15, confidence: row.16, cred_status: row.17, pinned: row.18,
                    recall_count: recall_u32, feedback_score: row.20, maturity,
                    evidence_ids: ev_ids, evidence_quotes: quotes, created_at: row.21, updated_at: row.22,
                });
                if out.len() >= cap { break; }
            }
            Ok(out)
        }).map_err(Into::into)
    }

    /// List visible raw World evidence rows (no 6-item prompt cap), strictly enforcing
    /// `ModelTier` cloud-read isolation, temporal currentness, and suppression redaction.
    pub fn list_visible_world_evidence(
        &self,
        owner_id: &str,
        tier: ModelTier,
        limit: usize,
    ) -> Result<Vec<WorldEvidence>, MemoryError> {
        let cap = limit.clamp(1, 200);
        let now = Utc::now().to_rfc3339();
        self.db.with_conn(|conn| {
            let sup_terms = crate::suppression::load_active_terms_conn(conn, owner_id);
            let cloud_deny = (tier == ModelTier::Cloud).then(|| CloudDenySet::load(conn, owner_id)).transpose()?;
            let mut stmt = conn.prepare(
                "SELECT id, source_kind, host_id, origin_id, session_id, message_id, occurred_at,
                        recorded_at, raw_content, summary, raw_content_hash, allow_local_read,
                        allow_cloud_read, allow_inference, corrects_evidence_id, preceding_ai_context, deleted_at
                 FROM world_evidence WHERE owner_id=?1 AND deleted_at IS NULL
                 ORDER BY occurred_at DESC, recorded_at DESC LIMIT 1000",
            )?;
            let mut out = Vec::new();
            for mut ev in stmt.query_map(params![owner_id], map_evidence_row)?.flatten() {
                if evidence_denial_code(
                    ev.deleted_at.as_deref(), ev.permissions.allow_local_read,
                    ev.permissions.allow_cloud_read, ev.permissions.allow_inference,
                    CurrentnessSurface::Recall, tier,
                ).is_some()
                    || !all_evidence_current(conn, owner_id, std::slice::from_ref(&ev.id), CurrentnessSurface::Recall, tier, &now)?
                    || crate::suppression::is_forget_request_text(&ev.raw_content)
                    || cloud_deny.as_ref().is_some_and(|d| d.blocks_evidence(owner_id, &ev))
                {
                    continue;
                }
                if let Some(d) = cloud_deny.as_ref() {
                    d.sanitize_evidence_for_cloud(&mut ev);
                }
                if !sup_terms.is_empty() {
                    if crate::suppression::text_matches_terms(&ev.raw_content, &sup_terms) {
                        let Some(red) = crate::suppression::redact_text_by_terms(&ev.raw_content, &sup_terms) else { continue; };
                        ev.raw_content = red.clone();
                        ev.summary = weft_core::truncate_chars(&red, 180);
                    }
                    if ev.preceding_ai_context.as_deref().is_some_and(|c| crate::suppression::text_matches_terms(c, &sup_terms)) {
                        ev.preceding_ai_context = None;
                    }
                }
                out.push(ev);
                if out.len() >= cap { break; }
            }
            Ok(out)
        }).map_err(Into::into)
    }

    /// List visible World events respecting `tier`, suppressions, and cloud deny-sets.
    pub fn list_visible_world_events(
        &self,
        owner_id: &str,
        tier: ModelTier,
        limit: usize,
    ) -> Result<Vec<WorldEvent>, MemoryError> {
        let cap = limit.clamp(1, 200);
        let now = Utc::now().to_rfc3339();
        self.db.with_conn(|conn| {
            let sup_terms = crate::suppression::load_active_terms_conn(conn, owner_id);
            let cloud_deny = (tier == ModelTier::Cloud).then(|| CloudDenySet::load(conn, owner_id)).transpose()?;
            Ok(load_visible_events(conn, owner_id, "", tier, &now, cap, &CompiledSearchFilter::default())?
                .into_iter()
                .filter(|e| sup_terms.is_empty() || !crate::suppression::text_matches_terms(&e.content, &sup_terms))
                .filter(|e| !cloud_deny.as_ref().is_some_and(|d| {
                    d.text_is_denied(&e.content)
                        || e.participants.iter().any(|p| d.text_is_denied(p))
                        || e.objects.iter().any(|o| d.text_is_denied(o))
                }))
                .take(cap)
                .collect())
        }).map_err(Into::into)
    }

    /// Build a tier-isolated World graph summary (visible entities, relationships, and
    /// association edges) safe for MCP exposure.
    pub fn build_visible_world_graph(
        &self,
        owner_id: &str,
        tier: ModelTier,
        limit: usize,
    ) -> Result<WorldGraphSummary, MemoryError> {
        let cap = limit.clamp(1, 200);
        let _ = self.ensure_associations_current(owner_id);
        let now = Utc::now().to_rfc3339();
        self.db.with_conn(|conn| {
            let names = load_entity_name_map(conn, owner_id)?;
            let sup_terms = crate::suppression::load_active_terms_conn(conn, owner_id);
            let cloud_deny = (tier == ModelTier::Cloud).then(|| CloudDenySet::load(conn, owner_id)).transpose()?;

            let mut entities = Vec::new();
            let mut estmt = conn.prepare(
                "SELECT id, kind, canonical_name, disambiguator, invalid_at, created_at, updated_at
                 FROM world_entities WHERE owner_id=?1 AND invalid_at IS NULL ORDER BY updated_at DESC LIMIT 600",
            )?;
            for r in estmt.query_map(params![owner_id], |r| {
                Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?, r.get::<_, String>(2)?,
                    r.get::<_, String>(3)?, r.get::<_, Option<String>>(4)?, r.get::<_, String>(5)?, r.get::<_, String>(6)?))
            })?.flatten() {
                if !world_item_visible(conn, owner_id, "entity", &r.0, CurrentnessSurface::Recall, tier, &now, false)?
                    || (!sup_terms.is_empty() && crate::suppression::text_matches_terms(&r.2, &sup_terms))
                    || cloud_deny.as_ref().is_some_and(|d| d.text_is_denied(&r.2) || d.text_is_denied(&r.3))
                {
                    continue;
                }
                let aliases = current_entity_aliases(conn, owner_id, &r.0, CurrentnessSurface::Recall, tier, &now)?;
                let evidence_ids = linked_evidence_ids(conn, owner_id, "entity", &r.0)?;
                entities.push(WorldEntity {
                    id: r.0, kind: r.1, canonical_name: r.2, disambiguator: r.3,
                    aliases, evidence_ids, invalid_at: r.4, created_at: r.5, updated_at: r.6,
                });
                if entities.len() >= cap { break; }
            }

            let relationships: Vec<WorldRelationship> = load_visible_relationships(
                conn, owner_id, &names, "", tier, &now, cap, &CompiledSearchFilter::default(),
            )?
                .into_iter()
                .filter(|r| sup_terms.is_empty() || !crate::suppression::text_matches_terms(&r.content, &sup_terms))
                .filter(|r| !cloud_deny.as_ref().is_some_and(|d| {
                    d.text_is_denied(&r.content) || d.text_is_denied(&r.source_name) || d.text_is_denied(&r.target_name)
                }))
                .take(cap)
                .collect();

            let mut associations = Vec::new();
            let mut seen_pairs: HashSet<(String, String)> = HashSet::new();
            let mut astmt = conn.prepare(
                "SELECT src_kind, src_id, dst_kind, dst_id, weight, reason_kind, co_recall_count
                 FROM memory_associations WHERE owner_id=?1 ORDER BY weight DESC LIMIT ?2",
            )?;
            for r in astmt.query_map(params![owner_id, (cap * 3) as i64], |r| {
                Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?, r.get::<_, String>(2)?,
                    r.get::<_, String>(3)?, r.get::<_, f64>(4)?, r.get::<_, String>(5)?, r.get::<_, i64>(6)?.max(0) as u32))
            })?.flatten() {
                if let Some(ref deny) = cloud_deny {
                    if !assoc_endpoint_visible_cloud(conn, owner_id, &r.0, &r.1, deny, &now)?
                        || !assoc_endpoint_visible_cloud(conn, owner_id, &r.2, &r.3, deny, &now)?
                    {
                        continue;
                    }
                }
                let pair = if r.1 <= r.3 { (r.1.clone(), r.3.clone()) } else { (r.3.clone(), r.1.clone()) };
                if !seen_pairs.insert(pair) { continue; }
                associations.push(WorldGraphAssociation {
                    src_kind: r.0, src_id: r.1, dst_kind: r.2, dst_id: r.3,
                    weight: r.4, reason_kind: r.5, co_recall_count: r.6,
                });
                if associations.len() >= cap { break; }
            }

            let stats = WorldGraphStats {
                entity_count: entities.len(),
                relationship_count: relationships.len(),
                association_count: associations.len(),
            };
            Ok(WorldGraphSummary { entities, relationships, associations, stats })
        }).map_err(Into::into)
    }

    /// Toggle recall mute visibility (`muted_at`) on a single World cognition without deleting,
    /// modifying confidence, or changing any cloud-read permissions.
    pub fn mute_world_cognition(
        &self,
        owner_id: &str,
        cognition_id: &str,
        muted: bool,
        _reason: Option<&str>,
    ) -> Result<MuteCognitionResult, MemoryError> {
        let cid = cognition_id.trim();
        if cid.is_empty() {
            return Err(MemoryError::InvalidRequest("cognitionId cannot be empty".into()));
        }
        let now = Utc::now().to_rfc3339();
        let next_muted_at = muted.then(|| now.clone());
        self.db.with_conn(|conn| {
            let tx = conn.transaction()?;
            let existing = tx.query_row(
                "SELECT id, content, content_type, confidence, cred_status, status
                 FROM world_cognitions WHERE owner_id=?1 AND id=?2 AND status != 'retracted' AND archived_at IS NULL",
                params![owner_id, cid],
                |r| Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?, r.get::<_, String>(2)?,
                        r.get::<_, f64>(3)?, r.get::<_, String>(4)?, r.get::<_, String>(5)?)),
            ).optional()?;
            let Some((id, content, content_type, confidence, cred_status, status)) = existing else {
                tx.commit()?;
                return Ok(MuteCognitionResult { muted: false, cognition: None });
            };
            tx.execute(
                "UPDATE world_cognitions SET muted_at=?3, updated_at=?4 WHERE owner_id=?1 AND id=?2",
                params![owner_id, cid, next_muted_at, now],
            )?;
            advance_world_revision(&tx, owner_id, &now)?;
            tx.commit()?;
            Ok(MuteCognitionResult {
                muted,
                cognition: Some(MutedCognitionSnapshot {
                    id, content, content_type, confidence, cred_status, status, muted_at: next_muted_at,
                }),
            })
        }).map_err(Into::into)
    }
}

fn assoc_endpoint_visible_cloud(
    conn: &rusqlite::Connection,
    owner_id: &str,
    kind: &str,
    id: &str,
    deny: &CloudDenySet,
    now_iso: &str,
) -> rusqlite::Result<bool> {
    if kind == "center" || id == "me" || id == "self" {
        return Ok(true);
    }
    if deny.id_is_denied(owner_id, id) {
        return Ok(false);
    }
    match kind {
        "cognition" => world_item_visible(conn, owner_id, "cognition", id, CurrentnessSurface::Recall, ModelTier::Cloud, now_iso, true),
        "event" => world_item_visible(conn, owner_id, "event", id, CurrentnessSurface::Recall, ModelTier::Cloud, now_iso, false),
        "entity" => world_item_visible(conn, owner_id, "entity", id, CurrentnessSurface::Recall, ModelTier::Cloud, now_iso, false),
        _ => {
            let allowed: Option<(i64, i64, i64)> = conn.query_row(
                "SELECT allow_local_read, allow_cloud_read, secret FROM memories WHERE owner_id=?1 AND id=?2 LIMIT 1",
                params![owner_id, id],
                |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)),
            ).optional()?;
            Ok(matches!(allowed, Some((1, 1, 0))))
        }
    }
}
