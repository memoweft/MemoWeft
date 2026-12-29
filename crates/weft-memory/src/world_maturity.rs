//! Layer 3: Cognitive Maturity Ladder & Implicit Behavioral Feedback Calibration.
//!
//! Deterministically classifies cognitions (`Tentative -> Observed -> Established / Historical`)
//! and calibrates confidence, recall counts, boundary refinements, and repeated-rejection
//! retractions silently in the background.

use crate::world_forget::cascade_retract_principles_for_cognition_tx;
use crate::{MemoryError, MemoryService};
use chrono::Utc;
use rusqlite::{params, OptionalExtension};
use serde::{Deserialize, Serialize};
use uuid::Uuid;
use weft_storage::world_schema::advance_world_revision;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CognitionMaturity {
    Tentative,
    #[default]
    Observed,
    Established,
    Historical,
}

impl CognitionMaturity {
    /// Deterministic, explainable maturity classification from lifecycle, provenance,
    /// reinforcement, confidence, and implicit behavioral feedback score.
    pub fn classify(
        status: &str,
        invalid_at: Option<&str>,
        evidence_count: usize,
        recall_count: u32,
        confidence: f64,
        feedback_score: f64,
    ) -> Self {
        if invalid_at.is_some() || !matches!(status, "active" | "current") {
            return Self::Historical;
        }
        if confidence >= 0.85
            && feedback_score >= -0.5
            && (evidence_count >= 2 || recall_count >= 3 || feedback_score >= 2.0)
        {
            return Self::Established;
        }
        if confidence >= 0.65 {
            return Self::Observed;
        }
        Self::Tentative
    }

    /// Context-aware maturity classification enforcing:
    /// 1. Transient-state expiration -> `Historical` once older than `TRANSIENT_TTL_DAYS` (7d).
    /// 2. Anti-Echo-Chamber gating for Agent cognitions: cannot graduate `Tentative -> Observed`
    ///    or `Observed -> Established` without independent external evidence or user feedback.
    pub fn classify_with_context(
        status: &str,
        invalid_at: Option<&str>,
        scope: &str,
        valid_at: Option<&str>,
        is_agent_owned: bool,
        evidence_count: usize,
        recall_count: u32,
        confidence: f64,
        feedback_score: f64,
        now_ms: i64,
    ) -> Self {
        if invalid_at.is_some() || !matches!(status, "active" | "current") {
            return Self::Historical;
        }
        if scope == "transient_state" {
            if let Some(ts) = valid_at.and_then(weft_core::parse_iso_ms) {
                let age_days = (now_ms - ts).max(0) / 86_400_000;
                if age_days >= 7 {
                    return Self::Historical;
                }
            }
        }
        if is_agent_owned {
            if confidence >= 0.85
                && feedback_score >= 0.0
                && ((evidence_count >= 3 && recall_count >= 2) || feedback_score >= 2.0)
            {
                return Self::Established;
            }
            if confidence >= 0.65
                && feedback_score >= -0.5
                && (evidence_count >= 2 || feedback_score >= 1.0 || (recall_count >= 2 && confidence >= 0.70))
            {
                return Self::Observed;
            }
            return Self::Tentative;
        }
        Self::classify(status, invalid_at, evidence_count, recall_count, confidence, feedback_score)
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Tentative => "tentative",
            Self::Observed => "observed",
            Self::Established => "established",
            Self::Historical => "historical",
        }
    }

    pub fn prompt_tag(self, content_type: &str) -> &'static str {
        match (self, content_type) {
            (Self::Historical, "plan") => "Historical Plan",
            (Self::Historical, "preference") => "Historical Preference",
            (Self::Historical, "opinion") => "Historical Opinion",
            (Self::Historical, "state") => "Historical State",
            (Self::Historical, _) => "Historical Fact",
            (_, "agent_taste") => match self {
                Self::Established => "M-Weft Established Taste",
                Self::Observed => "M-Weft Taste",
                _ => "M-Weft Tentative Taste",
            },
            (_, "agent_craft") => match self {
                Self::Established => "M-Weft Established Craft",
                Self::Observed => "M-Weft Craft",
                _ => "M-Weft Tentative Craft",
            },
            (_, "agent_worldview" | "worldview") => match self {
                Self::Established => "M-Weft Worldview",
                Self::Observed => "M-Weft Evolving Worldview",
                _ => "M-Weft Tentative Worldview",
            },
            (_, "relational_bond" | "shared_moment") => "Shared Resonance",
            (_, "assistant_commitment") => "M-Weft Commitment",
            (_, "world_knowledge") => "World Knowledge",
            (Self::Established, "higher_order_principle") => "Established Principle",
            (Self::Established, "preference") => "Established Preference",
            (Self::Established, "plan") => "Plan",
            (Self::Established, _) => "Established Fact",
            (Self::Observed, "higher_order_principle") => "Observed Principle",
            (Self::Observed, "preference") => "Observed Preference",
            (Self::Observed, "plan") => "Plan",
            (Self::Observed, _) => "Observed Fact",
            (Self::Tentative, "higher_order_principle") => "Tentative Principle",
            (Self::Tentative, "plan") => "Tentative Plan",
            (Self::Tentative, _) => "Tentative Observation",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FeedbackKind {
    Adopted,
    Refined,
    Rejected,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct CognitionFeedbackInput {
    pub kind: FeedbackKind,
    #[serde(default)]
    pub refined_content: Option<String>,
    #[serde(default)]
    pub note: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct CognitionFeedbackResult {
    pub cognition_id: String,
    pub replacement_cognition_id: Option<String>,
    pub kind: FeedbackKind,
    pub status: String,
    pub confidence: f64,
    pub recall_count: u32,
    pub feedback_score: f64,
    pub maturity: CognitionMaturity,
    pub retracted: bool,
    pub world_revision: u64,
}

impl MemoryService {
    /// Silently expire stale `transient_state` cognitions older than `max_age_days` (default 7d)
    /// into `Historical` (`status = 'expired'`), logging an `'expire'` transition and purging
    /// active recall indexes so short-lived states never pollute live chat.
    pub fn expire_stale_transient_cognitions(
        &self,
        owner_id: &str,
        max_age_days: i64,
    ) -> Result<usize, MemoryError> {
        let cutoff = (Utc::now() - chrono::Duration::days(max_age_days.max(1))).to_rfc3339();
        let now = Utc::now().to_rfc3339();
        let expired = self.db.with_conn(|conn| {
            let _ = crate::semantic_index::ensure_semantic_vectors_table(conn);
            let _ = crate::vectors::ensure_vectors_table(conn);
            let tx = conn.transaction()?;
            let ids: Vec<String> = {
                let mut st = tx.prepare(
                    "SELECT id FROM world_cognitions
                     WHERE owner_id=?1 AND scope='transient_state'
                       AND status IN ('active','current') AND invalid_at IS NULL
                       AND pinned = 0
                       AND COALESCE(valid_at, updated_at, created_at) < ?2",
                )?;
                let rows: Vec<String> = st
                    .query_map(params![owner_id, cutoff], |r| r.get::<_, String>(0))?
                    .flatten()
                    .collect();
                rows
            };
            if ids.is_empty() {
                tx.commit()?;
                return Ok(0usize);
            }
            let rev = advance_world_revision(&tx, owner_id, &now)? as i64;
            for cid in &ids {
                tx.execute(
                    "UPDATE world_cognitions SET status='expired', invalid_at=?3,
                     transition_reason='transient_ttl_expired', updated_at=?3
                     WHERE owner_id=?1 AND id=?2",
                    params![owner_id, cid, now],
                )?;
                let trn_id = format!("trn-{}", Uuid::new_v4().simple());
                tx.execute(
                    "INSERT INTO world_transitions (owner_id, id, object_kind, prior_item_id, replacement_item_id,
                        transition_kind, reason, evidence_id, world_revision, created_at)
                     VALUES (?1,?2,'cognition',?3,NULL,'expire','transient_ttl_expired',NULL,?4,?5)",
                    params![owner_id, trn_id, cid, rev, now],
                )?;
            }
            tx.commit()?;
            Ok(ids.len())
        })?;
        Ok(expired)
    }

    /// Apply silent implicit behavioral feedback (`Adopted`, `Refined`, `Rejected`) to calibrate
    /// cognition confidence, maturity, boundary refinement transitions, or repeated-rejection retraction.
    pub fn record_cognition_feedback(
        &self,
        owner_id: &str,
        cognition_id: &str,
        input: CognitionFeedbackInput,
    ) -> Result<CognitionFeedbackResult, MemoryError> {
        let now = Utc::now().to_rfc3339();
        let note = input.note.as_deref().map(str::trim).filter(|s| !s.is_empty());
        if input.kind == FeedbackKind::Refined
            && input.refined_content.as_deref().map(str::trim).unwrap_or("").is_empty()
        {
            return Err(MemoryError::InvalidRequest("refinedContent is required for refined feedback".into()));
        }
        self.db.with_conn(|conn| {
            let _ = crate::semantic_index::ensure_semantic_vectors_table(conn);
            let _ = crate::vectors::ensure_vectors_table(conn);
            let tx = conn.transaction()?;
            let row = tx.query_row(
                "SELECT target_kind, target_id, perspective_kind, perspective_entity_ids_json,
                        speaker_kind, content_type, scope, status, confidence, pinned, recall_count, feedback_score
                 FROM world_cognitions
                 WHERE owner_id=?1 AND id=?2 AND invalid_at IS NULL AND status IN ('active','current')",
                params![owner_id, cognition_id],
                |r| Ok((
                    r.get::<_, String>(0)?, r.get::<_, String>(1)?, r.get::<_, String>(2)?,
                    r.get::<_, String>(3)?, r.get::<_, String>(4)?, r.get::<_, String>(5)?,
                    r.get::<_, String>(6)?, r.get::<_, String>(7)?, r.get::<_, f64>(8)?,
                    r.get::<_, i64>(9)?, r.get::<_, i64>(10)?, r.get::<_, f64>(11)?,
                )),
            ).optional()?;
            let Some((tk, tid, pk, pe, sk, ct, sc, status, conf, pinned, recall_i, fb)) = row else {
                return Err(weft_storage::StorageError::Sqlite(rusqlite::Error::QueryReturnedNoRows));
            };
            let recall_count = recall_i.max(0) as u32;
            let ev_count = tx.query_row(
                "SELECT COUNT(DISTINCT l.evidence_id) FROM world_item_evidence l
                 JOIN world_evidence e ON e.owner_id=l.owner_id AND e.id=l.evidence_id
                 WHERE l.owner_id=?1 AND l.object_kind='cognition' AND l.item_id=?2 AND e.deleted_at IS NULL",
                params![owner_id, cognition_id],
                |r| r.get::<_, i64>(0),
            ).unwrap_or(0).max(0) as usize;

            let is_agent = matches!(
                crate::world_types::EpistemicOwner::from_cognition_fields(&tk, &pk, &sk, &ct),
                crate::world_types::EpistemicOwner::Agent
            );
            let now_ms = Utc::now().timestamp_millis();
            let out = match input.kind {
                FeedbackKind::Adopted => {
                    let next_conf = (conf + 0.12).min(0.98);
                    let next_recall = recall_count.saturating_add(1);
                    let next_fb = (fb + 1.0).min(20.0);
                    tx.execute(
                        "UPDATE world_cognitions SET confidence=?3, recall_count=?4, feedback_score=?5,
                         last_accessed_at=?6, updated_at=?6 WHERE owner_id=?1 AND id=?2",
                        params![owner_id, cognition_id, next_conf, next_recall as i64, next_fb, now],
                    )?;
                    let rev = advance_world_revision(&tx, owner_id, &now)?;
                    let maturity = CognitionMaturity::classify_with_context(
                        &status, None, &sc, Some(&now), is_agent, ev_count, next_recall, next_conf, next_fb, now_ms,
                    );
                    CognitionFeedbackResult {
                        cognition_id: cognition_id.into(), replacement_cognition_id: None,
                        kind: input.kind, status, confidence: next_conf, recall_count: next_recall,
                        feedback_score: next_fb, maturity, retracted: false, world_revision: rev,
                    }
                }
                FeedbackKind::Refined => {
                    let refined = input.refined_content.as_deref().unwrap_or("").trim();
                    let reason = note.unwrap_or("feedback_refined");
                    let new_id = format!("cog-{}", Uuid::new_v4().simple());
                    let next_conf = (conf + 0.05).clamp(0.70, 0.95);
                    let next_fb = (fb + 0.5).clamp(0.0, 20.0);
                    let ep_owner = crate::world_types::EpistemicOwner::from_cognition_fields(&tk, &pk, &sk, &ct);
                    let ev_links: Vec<(String, String)> = {
                        let mut st = tx.prepare(
                            "SELECT evidence_id, relation FROM world_item_evidence
                             WHERE owner_id=?1 AND object_kind='cognition' AND item_id=?2",
                        )?;
                        let rows = st.query_map(params![owner_id, cognition_id], |r| Ok((r.get(0)?, r.get(1)?)))?.flatten().collect();
                        rows
                    };
                    tx.execute(
                        "INSERT INTO world_cognitions (
                            owner_id, id, target_kind, target_id, perspective_kind, perspective_entity_ids_json,
                            speaker_kind, content, content_type, scope, status, valid_at, transition_reason,
                            structured_claim_json, formed_by, confidence, cred_status, pinned, recall_count,
                            feedback_score, epistemic_owner, created_at, updated_at
                        ) VALUES (?1,?2,?3,?4,?5,?6,?7,?8,?9,?10,'active',?11,?12,'{}','feedback_refine',?13,'verified',?14,?15,?16,?17,?11,?11)",
                        params![owner_id, new_id, tk, tid, pk, pe, sk, refined, ct, sc, now, reason, next_conf, pinned, recall_count as i64, next_fb, ep_owner.as_str()],
                    )?;
                    tx.execute("INSERT INTO world_cognitions_fts (owner_id, id, target_id, content) VALUES (?1,?2,?3,?4)", params![owner_id, new_id, tid, refined])?;
                    crate::vectors::upsert_memory_vector(&tx, owner_id, "world_cognition", &new_id, refined, &now);
                    for (eid, rel) in &ev_links {
                        tx.execute(
                            "INSERT OR IGNORE INTO world_item_evidence (owner_id, object_kind, item_id, evidence_id, relation)
                             VALUES (?1,'cognition',?2,?3,?4)",
                            params![owner_id, new_id, eid, rel],
                        )?;
                    }
                    tx.execute(
                        "UPDATE world_cognitions SET status='refined', invalid_at=?3, superseded_by_id=?4,
                         transition_reason=?5, updated_at=?3 WHERE owner_id=?1 AND id=?2",
                        params![owner_id, cognition_id, now, new_id, reason],
                    )?;
                    purge_cognition_indexes_tx(&tx, owner_id, cognition_id)?;
                    let rev = advance_world_revision(&tx, owner_id, &now)?;
                    let trn_id = format!("trn-{}", Uuid::new_v4().simple());
                    tx.execute(
                        "INSERT INTO world_transitions (owner_id, id, object_kind, prior_item_id, replacement_item_id,
                            transition_kind, reason, evidence_id, world_revision, created_at)
                         VALUES (?1,?2,'cognition',?3,?4,'refine',?5,NULL,?6,?7)",
                        params![owner_id, trn_id, cognition_id, new_id, reason, rev as i64, now],
                    )?;
                    let maturity = CognitionMaturity::classify_with_context(
                        "active", None, &sc, Some(&now), is_agent, ev_count, recall_count, next_conf, next_fb, now_ms,
                    );
                    CognitionFeedbackResult {
                        cognition_id: cognition_id.into(), replacement_cognition_id: Some(new_id),
                        kind: input.kind, status: "active".into(), confidence: next_conf,
                        recall_count, feedback_score: next_fb, maturity, retracted: false, world_revision: rev,
                    }
                }
                FeedbackKind::Rejected => {
                    let next_conf = (conf - 0.22).max(0.15);
                    let next_fb = (fb - 1.0).max(-20.0);
                    let retract = next_conf < 0.25;
                    let reason = note.unwrap_or("repeated_user_rejection");
                    let rev = advance_world_revision(&tx, owner_id, &now)?;
                    if retract {
                        tx.execute(
                            "UPDATE world_cognitions SET status='retracted', invalid_at=?3, transition_reason=?4,
                             confidence=?5, feedback_score=?6, updated_at=?3 WHERE owner_id=?1 AND id=?2",
                            params![owner_id, cognition_id, now, reason, next_conf, next_fb],
                        )?;
                        purge_cognition_indexes_tx(&tx, owner_id, cognition_id)?;
                        let trn_id = format!("trn-{}", Uuid::new_v4().simple());
                        tx.execute(
                            "INSERT INTO world_transitions (owner_id, id, object_kind, prior_item_id, replacement_item_id,
                                transition_kind, reason, evidence_id, world_revision, created_at)
                             VALUES (?1,?2,'cognition',?3,NULL,'retract',?4,NULL,?5,?6)",
                            params![owner_id, trn_id, cognition_id, reason, rev as i64, now],
                        )?;
                        let _ = cascade_retract_principles_for_cognition_tx(&tx, owner_id, cognition_id, &now)?;
                        CognitionFeedbackResult {
                            cognition_id: cognition_id.into(), replacement_cognition_id: None,
                            kind: input.kind, status: "retracted".into(), confidence: next_conf,
                            recall_count, feedback_score: next_fb, maturity: CognitionMaturity::Historical,
                            retracted: true, world_revision: rev,
                        }
                    } else {
                        tx.execute(
                            "UPDATE world_cognitions SET confidence=?3, feedback_score=?4, updated_at=?5
                             WHERE owner_id=?1 AND id=?2",
                            params![owner_id, cognition_id, next_conf, next_fb, now],
                        )?;
                        let maturity = CognitionMaturity::classify_with_context(
                            &status, None, &sc, Some(&now), is_agent, ev_count, recall_count, next_conf, next_fb, now_ms,
                        );
                        CognitionFeedbackResult {
                            cognition_id: cognition_id.into(), replacement_cognition_id: None,
                            kind: input.kind, status, confidence: next_conf, recall_count,
                            feedback_score: next_fb, maturity, retracted: false, world_revision: rev,
                        }
                    }
                }
            };
            tx.commit()?;
            Ok(out)
        }).map_err(|e| match e {
            weft_storage::StorageError::Sqlite(rusqlite::Error::QueryReturnedNoRows) => MemoryError::NotFound,
            other => MemoryError::Storage(other),
        })
    }
}

fn purge_cognition_indexes_tx(tx: &rusqlite::Transaction<'_>, owner_id: &str, id: &str) -> rusqlite::Result<()> {
    tx.execute("DELETE FROM world_cognitions_fts WHERE owner_id=?1 AND id=?2", params![owner_id, id])?;
    tx.execute("DELETE FROM semantic_vectors WHERE owner_id=?1 AND kind='world_cognition' AND id=?2", params![owner_id, id])?;
    tx.execute("DELETE FROM memory_vectors WHERE owner_id=?1 AND kind='world_cognition' AND id=?2", params![owner_id, id])?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{RecordEvidenceInput, UpsertCognitionInput};
    use weft_storage::WeftDb;

    #[test]
    fn anti_echo_chamber_blocks_unreinforced_agent_graduation_and_expires_transient() {
        let now_ms = Utc::now().timestamp_millis();
        // Agent cognition with 1 evidence and 0 feedback stays Tentative even at high confidence
        let m1 = CognitionMaturity::classify_with_context("active", None, "durable", None, true, 1, 0, 0.90, 0.0, now_ms);
        assert_eq!(m1, CognitionMaturity::Tentative);
        // With 2 independent evidences it reaches Observed
        let m2 = CognitionMaturity::classify_with_context("active", None, "durable", None, true, 2, 1, 0.80, 0.0, now_ms);
        assert_eq!(m2, CognitionMaturity::Observed);
        // With >= 3 evidences + >= 2 recalls or user feedback >= 2.0 it reaches Established
        let m3 = CognitionMaturity::classify_with_context("active", None, "durable", None, true, 3, 2, 0.88, 0.0, now_ms);
        assert_eq!(m3, CognitionMaturity::Established);

        // Stale transient_state automatically expires into Historical
        let db = WeftDb::open_in_memory().unwrap();
        let svc = MemoryService::new(db);
        let owner = "owner-transient-test";
        let old_ts = (Utc::now() - chrono::Duration::days(10)).to_rfc3339();
        let ev = svc.record_world_evidence(owner, RecordEvidenceInput { source_kind: "chat".into(), raw_content: "今天有点感冒".into(), occurred_at: Some(old_ts.clone()), ..Default::default() }).unwrap();
        let cid = svc.upsert_world_cognition(owner, UpsertCognitionInput {
            content: "今天有点感冒需要多喝热水".into(), scope: Some("transient_state".into()),
            valid_at: Some(old_ts), evidence_ids: vec![ev.id], ..Default::default()
        }).unwrap();
        assert_eq!(svc.expire_stale_transient_cognitions(owner, 7).unwrap(), 1);
        let evo = svc.get_cognition_evolution(owner, &cid, crate::ModelTier::Local).unwrap();
        assert_eq!(evo.maturity, CognitionMaturity::Historical);
        assert!(evo.transitions.iter().any(|t| t.transition_kind == "expire"));
    }
}
