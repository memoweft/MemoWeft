//! Cognition evolution lineage query for Layer 3 maturity & transition visualization.

use crate::world_currentness::{all_evidence_current, evidence_denial_code, linked_evidence_ids};
use crate::world_maturity::CognitionMaturity;
use crate::world_query::load_evidence_row;
use crate::world_types::{CurrentnessSurface, ModelTier, WorldCognition, WorldPermissions};
use crate::{MemoryError, MemoryService};
use chrono::Utc;
use rusqlite::{params, OptionalExtension};
use serde::{Deserialize, Serialize};
use serde_json::json;
use std::collections::{HashMap, HashSet, VecDeque};
use weft_core::mask_secret_text;
use weft_storage::world_schema::current_world_revision;

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct EvolutionTransition {
    pub id: String,
    pub prior_item_id: String,
    pub replacement_item_id: Option<String>,
    pub transition_kind: String,
    pub reason: String,
    pub evidence_id: Option<String>,
    pub world_revision: u64,
    pub created_at: String,
    pub prior_content: Option<String>,
    pub replacement_content: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct EvolutionEvidenceQuote {
    pub evidence_id: String,
    pub source_kind: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub session_id: Option<String>,
    pub occurred_at: String,
    pub quote: String,
    pub permissions: WorldPermissions,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct CognitionEvolutionView {
    pub cognition: WorldCognition,
    pub maturity: CognitionMaturity,
    pub maturity_label: String,
    pub transitions: Vec<EvolutionTransition>,
    pub supporting_evidences: Vec<EvolutionEvidenceQuote>,
    pub world_revision: u64,
}

impl MemoryService {
    /// Return a cognition's maturity stage, full `world_transitions` evolution chain,
    /// and supporting `world_evidence` quotes gated by `ModelTier`.
    pub fn get_cognition_evolution(
        &self,
        owner_id: &str,
        cognition_id: &str,
        tier: ModelTier,
    ) -> Result<CognitionEvolutionView, MemoryError> {
        let now = Utc::now().to_rfc3339();
        self.db.with_conn(|conn| {
            let row = conn.query_row(
                "SELECT id, target_kind, target_id, perspective_kind, perspective_entity_ids_json,
                        speaker_kind, content, content_type, scope, status, valid_at, invalid_at,
                        superseded_by_id, transition_reason, structured_claim_json, formed_by,
                        confidence, cred_status, pinned, recall_count, feedback_score, created_at, updated_at
                 FROM world_cognitions WHERE owner_id=?1 AND id=?2",
                params![owner_id, cognition_id],
                |r| Ok((
                    r.get::<_, String>(0)?, r.get::<_, String>(1)?, r.get::<_, String>(2)?,
                    r.get::<_, String>(3)?, r.get::<_, String>(4)?, r.get::<_, String>(5)?,
                    r.get::<_, String>(6)?, r.get::<_, String>(7)?, r.get::<_, String>(8)?,
                    r.get::<_, String>(9)?, r.get::<_, Option<String>>(10)?, r.get::<_, Option<String>>(11)?,
                    r.get::<_, Option<String>>(12)?, r.get::<_, Option<String>>(13)?,
                    r.get::<_, String>(14)?, r.get::<_, String>(15)?, r.get::<_, f64>(16)?,
                    r.get::<_, String>(17)?, r.get::<_, i64>(18)? != 0,
                    r.get::<_, i64>(19)?, r.get::<_, f64>(20)?, r.get::<_, String>(21)?, r.get::<_, String>(22)?,
                )),
            ).optional()?;
            let Some(r) = row else {
                return Err(weft_storage::StorageError::Sqlite(rusqlite::Error::QueryReturnedNoRows));
            };
            let ev_ids = linked_evidence_ids(conn, owner_id, "cognition", &r.0)?;
            if tier == ModelTier::Cloud
                && !ev_ids.is_empty()
                && !all_evidence_current(conn, owner_id, &ev_ids, CurrentnessSurface::Recall, tier, &now)?
            {
                return Err(weft_storage::StorageError::Sqlite(rusqlite::Error::QueryReturnedNoRows));
            }
            let target_name: String = if r.2 == "self" {
                "我".into()
            } else {
                conn.query_row(
                    "SELECT canonical_name FROM world_entities WHERE owner_id=?1 AND id=?2",
                    params![owner_id, r.2], |row| row.get(0),
                ).unwrap_or_else(|_| r.2.clone())
            };
            let mut supporting_evidences = Vec::new();
            let mut quotes = Vec::new();
            for eid in &ev_ids {
                if let Ok(ev) = load_evidence_row(conn, owner_id, eid) {
                    if evidence_denial_code(
                        ev.deleted_at.as_deref(), ev.permissions.allow_local_read,
                        ev.permissions.allow_cloud_read, ev.permissions.allow_inference,
                        CurrentnessSurface::Recall, tier,
                    ).is_none() {
                        let safe = mask_secret_text(&ev.raw_content).text;
                        quotes.push(weft_core::truncate_chars(&safe, 160));
                        supporting_evidences.push(EvolutionEvidenceQuote {
                            evidence_id: ev.id, source_kind: ev.source_kind,
                            session_id: ev.session_id,
                            occurred_at: ev.occurred_at, quote: safe, permissions: ev.permissions,
                        });
                    }
                }
            }
            let recall_u32 = r.19.max(0) as u32;
            let is_agent = matches!(
                crate::world_types::EpistemicOwner::from_cognition_fields(&r.1, &r.3, &r.5, &r.7),
                crate::world_types::EpistemicOwner::Agent
            );
            let now_ms = Utc::now().timestamp_millis();
            let maturity = CognitionMaturity::classify_with_context(
                &r.9, r.11.as_deref(), &r.8, r.10.as_deref().or(Some(r.21.as_str())),
                is_agent, supporting_evidences.len(), recall_u32, r.16, r.20, now_ms,
            );
            let maturity_label = maturity.prompt_tag(&r.7).to_string();
            let cognition = WorldCognition {
                id: r.0, target_kind: r.1, target_id: r.2, target_name, perspective_kind: r.3,
                perspective_entity_ids: serde_json::from_str(&r.4).unwrap_or_default(),
                speaker_kind: r.5, content: r.6, content_type: r.7, scope: r.8, status: r.9,
                valid_at: r.10, invalid_at: r.11, superseded_by_id: r.12, transition_reason: r.13,
                structured_claim: serde_json::from_str(&r.14).unwrap_or_else(|_| json!({})),
                formed_by: r.15, confidence: r.16, cred_status: r.17, pinned: r.18,
                recall_count: recall_u32, feedback_score: r.20, maturity,
                evidence_ids: ev_ids, evidence_quotes: quotes, created_at: r.21, updated_at: r.22,
            };

            let mut visited: HashSet<String> = HashSet::from([cognition_id.to_string()]);
            let mut queue: VecDeque<String> = VecDeque::from([cognition_id.to_string()]);
            let mut seen_trn: HashSet<String> = HashSet::new();
            let mut raw_trns = Vec::new();
            while let Some(cur) = queue.pop_front() {
                if visited.len() > 48 { break; }
                let mut st = conn.prepare(
                    "SELECT id, prior_item_id, replacement_item_id, transition_kind, reason,
                            evidence_id, world_revision, created_at
                     FROM world_transitions
                     WHERE owner_id=?1 AND object_kind='cognition'
                       AND (prior_item_id=?2 OR replacement_item_id=?2)",
                )?;
                let rows: Vec<_> = st.query_map(params![owner_id, cur], |tr| Ok((
                    tr.get::<_, String>(0)?, tr.get::<_, String>(1)?, tr.get::<_, Option<String>>(2)?,
                    tr.get::<_, String>(3)?, tr.get::<_, String>(4)?, tr.get::<_, Option<String>>(5)?,
                    tr.get::<_, i64>(6)?, tr.get::<_, String>(7)?,
                )))?.flatten().collect();
                for tr in rows {
                    if !seen_trn.insert(tr.0.clone()) { continue; }
                    if visited.insert(tr.1.clone()) { queue.push_back(tr.1.clone()); }
                    if let Some(ref rep) = tr.2 {
                        if visited.insert(rep.clone()) { queue.push_back(rep.clone()); }
                    }
                    raw_trns.push(tr);
                }
            }
            raw_trns.sort_by(|a, b| a.7.cmp(&b.7).then_with(|| a.6.cmp(&b.6)));
            let mut content_map: HashMap<String, String> = HashMap::new();
            for cid in &visited {
                if let Ok(Some(txt)) = conn.query_row(
                    "SELECT content FROM world_cognitions WHERE owner_id=?1 AND id=?2",
                    params![owner_id, cid], |row| row.get::<_, String>(0),
                ).optional() {
                    if tier == ModelTier::Local
                        || linked_evidence_ids(conn, owner_id, "cognition", cid)
                            .ok()
                            .is_some_and(|eids| !eids.is_empty() && all_evidence_current(conn, owner_id, &eids, CurrentnessSurface::Recall, tier, &now).unwrap_or(false))
                    {
                        content_map.insert(cid.clone(), txt);
                    }
                }
            }
            let transitions = raw_trns.into_iter().map(|t| EvolutionTransition {
                id: t.0,
                prior_content: content_map.get(&t.1).cloned(),
                replacement_content: t.2.as_ref().and_then(|id| content_map.get(id).cloned()),
                prior_item_id: t.1, replacement_item_id: t.2, transition_kind: t.3,
                reason: t.4, evidence_id: t.5, world_revision: t.6.max(0) as u64, created_at: t.7,
            }).collect();
            let rev = current_world_revision(conn, owner_id)?;
            Ok(CognitionEvolutionView { cognition, maturity, maturity_label, transitions, supporting_evidences, world_revision: rev })
        }).map_err(|e| match e {
            weft_storage::StorageError::Sqlite(rusqlite::Error::QueryReturnedNoRows) => MemoryError::NotFound,
            other => MemoryError::Storage(other),
        })
    }
}
