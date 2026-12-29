//! Session-Batch World Compiler for Memoweft: compiles an entire conversation session
//! (all substantive user turns + AI context) in ONE LLM call (~6–8x lower compute/API cost
//! than per-turn compilation) while preserving exact per-turn `evidence_id` provenance,
//! `CurrentnessSurface::Formation` privacy gates, and topic-aware cross-session `supersede`.

use crate::lexical::lexical_relevance;
use crate::world_admission::{evaluate_cognition_admission, is_self_reference_name};
use crate::world_compiler_schema::{
    is_likely_no_change_utterance, segment_evidence_text, CompilerApplyResult, CompilerOutput,
    EvidenceSegment,
};
use crate::world_currentness::{all_evidence_current, world_item_visible};
use crate::world_query::load_evidence_row;
use crate::world_types::*;
use crate::{MemoryError, MemoryService};
use chrono::Utc;
use rusqlite::params;
use serde_json::json;
use std::collections::{HashMap, HashSet};

const MAX_SESSION_TURNS_PER_BATCH: usize = 24;
const MAX_SESSION_CHARS_PER_BATCH: usize = 6_400;
const MAX_COGNITIONS_PER_SESSION_BATCH: usize = 10;

#[derive(Debug, Clone)]
pub struct PreparedSessionCompilerPrompt {
    pub session_id: String,
    pub turn_count: usize,
    pub occurred_at: String,
    pub segments: Vec<EvidenceSegment>,
    pub seg_to_evidence_id: HashMap<String, String>,
    pub evidence_occurred_at: HashMap<String, String>,
    pub user_prompt_json: String,
}

impl MemoryService {
    /// Prepare ONE compact World Compiler prompt covering all substantive turns of `session_id`.
    /// Returns `Ok(None)` if the session has no eligible substantive utterances (zero LLM call).
    pub fn prepare_session_compiler_prompt(
        &self,
        owner_id: &str,
        session_id: &str,
        tier: ModelTier,
    ) -> Result<Option<PreparedSessionCompilerPrompt>, MemoryError> {
        let sid = session_id.trim();
        if sid.is_empty() || self.db.private_session(owner_id, sid).unwrap_or(false) {
            return Ok(None);
        }
        let now = Utc::now().to_rfc3339();
        Ok(self.db.with_conn(|conn| {
            let sup_terms = crate::suppression::load_active_terms_conn(conn, owner_id);
            let cloud_deny = if tier == ModelTier::Cloud {
                Some(crate::cloud_privacy::CloudDenySet::load(conn, owner_id)?)
            } else {
                None
            };

            let mut stmt = conn.prepare(
                "SELECT id FROM world_evidence
                 WHERE owner_id=?1 AND session_id=?2 AND deleted_at IS NULL
                 ORDER BY rowid ASC LIMIT 60",
            )?;
            let ev_ids: Vec<String> = stmt
                .query_map(params![owner_id, sid], |r| r.get::<_, String>(0))?
                .flatten()
                .collect();

            let mut turns: Vec<WorldEvidence> = Vec::new();
            let mut total_chars = 0usize;
            for eid in ev_ids {
                if turns.len() >= MAX_SESSION_TURNS_PER_BATCH {
                    break;
                }
                if !all_evidence_current(
                    conn, owner_id, std::slice::from_ref(&eid),
                    CurrentnessSurface::Formation, tier, &now,
                )? {
                    continue;
                }
                let Ok(ev) = load_evidence_row(conn, owner_id, &eid) else { continue };
                if ev.deleted_at.is_some()
                    || is_likely_no_change_utterance(&ev.raw_content)
                    || cloud_deny.as_ref().is_some_and(|d| d.blocks_evidence(owner_id, &ev))
                    || (!sup_terms.is_empty()
                        && crate::suppression::text_matches_terms(&ev.raw_content, &sup_terms))
                {
                    continue;
                }
                let len = ev.raw_content.chars().count();
                if total_chars + len > MAX_SESSION_CHARS_PER_BATCH && !turns.is_empty() {
                    break;
                }
                total_chars += len;
                turns.push(ev);
            }
            if turns.is_empty() {
                return Ok(None);
            }

            let mut segments: Vec<EvidenceSegment> = Vec::new();
            let mut seg_to_ev: HashMap<String, String> = HashMap::new();
            let mut ev_occ: HashMap<String, String> = HashMap::new();
            let mut session_text_low = String::new();
            let mut prev_ai_snippets: Vec<String> = Vec::new();

            for (t_idx, ev) in turns.iter().enumerate() {
                ev_occ.insert(ev.id.clone(), ev.occurred_at.clone());
                session_text_low.push(' ');
                session_text_low.push_str(&ev.raw_content.to_lowercase());
                if let Some(ai) = ev
                    .preceding_ai_context
                    .as_deref()
                    .filter(|c| !c.trim().is_empty())
                    .filter(|c| !cloud_deny.as_ref().is_some_and(|d| d.text_is_denied(c)))
                {
                    if prev_ai_snippets.len() < 3 {
                        prev_ai_snippets.push(weft_core::truncate_chars(ai, 240));
                    }
                }
                // Keep sentence-level (`t`) + clause-level (`s`) segments prefixed by turn index
                // so every citation resolves back to the exact underlying `evidence_id`.
                for seg in segment_evidence_text(&ev.raw_content) {
                    if seg.id.starts_with('t') || turns.len() <= 4 {
                        let prefixed = format!("e{t_idx}_{}", seg.id);
                        seg_to_ev.insert(prefixed.clone(), ev.id.clone());
                        segments.push(EvidenceSegment { id: prefixed, text: seg.text });
                    }
                }
            }
            if segments.is_empty() {
                return Ok(None);
            }

            // Load active entities (recent 60)
            let mut entities = Vec::new();
            let mut estmt = conn.prepare(
                "SELECT id, kind, canonical_name, disambiguator FROM world_entities
                 WHERE owner_id=?1 AND invalid_at IS NULL ORDER BY updated_at DESC LIMIT 60",
            )?;
            for r in estmt
                .query_map(params![owner_id], |r| {
                    Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?, r.get::<_, String>(2)?, r.get::<_, String>(3)?))
                })?
                .flatten()
            {
                if !world_item_visible(conn, owner_id, "entity", &r.0, CurrentnessSurface::Formation, tier, &now, false)? {
                    continue;
                }
                let aliases = crate::world_currentness::current_entity_aliases(
                    conn, owner_id, &r.0, CurrentnessSurface::Formation, tier, &now,
                )
                .unwrap_or_default();
                entities.push(json!({ "id": r.0, "kind": r.1, "canonical_name": r.2, "disambiguator": r.3, "aliases": aliases }));
            }

            // Load active cognitions: top 30 topic-matched to THIS session + 30 most recent
            // so cross-session `supersede` never misses older facts!
            let mut all_cogs = Vec::new();
            let mut cstmt = conn.prepare(
                "SELECT id, target_id, content, content_type, scope, valid_at FROM world_cognitions
                 WHERE owner_id=?1 AND invalid_at IS NULL AND archived_at IS NULL AND muted_at IS NULL
                 ORDER BY updated_at DESC LIMIT 250",
            )?;
            for r in cstmt
                .query_map(params![owner_id], |r| {
                    Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?, r.get::<_, String>(2)?,
                        r.get::<_, String>(3)?, r.get::<_, String>(4)?, r.get::<_, Option<String>>(5)?))
                })?
                .flatten()
            {
                if !world_item_visible(conn, owner_id, "cognition", &r.0, CurrentnessSurface::Formation, tier, &now, false)?
                    || cloud_deny.as_ref().is_some_and(|d| d.text_is_denied(&r.2))
                {
                    continue;
                }
                all_cogs.push(r);
            }
            let mut scored_cogs: Vec<(f64, usize)> = all_cogs
                .iter()
                .enumerate()
                .map(|(i, c)| (lexical_relevance(&c.2.to_lowercase(), &session_text_low), i))
                .filter(|(sc, _)| *sc > 0.0)
                .collect();
            scored_cogs.sort_by(|a, b| b.0.total_cmp(&a.0));

            let mut picked_cog_idx: Vec<usize> = Vec::new();
            let mut seen_idx: HashSet<usize> = HashSet::new();
            for (_, i) in scored_cogs.into_iter().take(30) {
                if seen_idx.insert(i) {
                    picked_cog_idx.push(i);
                }
            }
            for i in 0..all_cogs.len() {
                if picked_cog_idx.len() >= 60 {
                    break;
                }
                if seen_idx.insert(i) {
                    picked_cog_idx.push(i);
                }
            }
            let cogs: Vec<serde_json::Value> = picked_cog_idx
                .into_iter()
                .map(|i| {
                    let r = &all_cogs[i];
                    json!({ "id": r.0, "target_id": r.1, "content": r.2, "content_type": r.3, "scope": r.4, "valid_at": r.5 })
                })
                .collect();

            let occurred_at = turns.last().map(|t| t.occurred_at.clone()).unwrap_or_else(|| now.clone());
            let payload = json!({
                "session_id": sid,
                "occurred_at": occurred_at,
                "turn_count": turns.len(),
                "previous_assistant_turn": if prev_ai_snippets.is_empty() { serde_json::Value::Null } else { json!(prev_ai_snippets.join("\n")) },
                "user_evidence_segments": segments,
                "existing_entities": entities,
                "existing_cognitions": cogs,
            });
            Ok(Some(PreparedSessionCompilerPrompt {
                session_id: sid.to_string(),
                turn_count: turns.len(),
                occurred_at,
                segments,
                seg_to_evidence_id: seg_to_ev,
                evidence_occurred_at: ev_occ,
                user_prompt_json: serde_json::to_string(&payload)?,
            }))
        })?)
    }

    /// Deterministically validate and apply one session-batch compiler output, preserving
    /// exact per-turn `evidence_ids` and `occurred_at` from each item's cited `segment_ids`.
    pub fn validate_and_apply_session_compiler_output(
        &self,
        owner_id: &str,
        session_id: &str,
        job_id: Option<&str>,
        prepared: &PreparedSessionCompilerPrompt,
        parsed: &CompilerOutput,
    ) -> Result<CompilerApplyResult, String> {
        let status = parsed.status.trim().to_ascii_lowercase();
        if status == "no_change" {
            return Ok(CompilerApplyResult { state: "no_change".into(), terminal_state: "no_change".into(), ..Default::default() });
        }
        if status == "clarification_required" {
            let clr = parsed.clarification.as_ref().ok_or_else(|| "status='clarification_required' requires non-empty `clarification.question`.".to_string())?;
            if clr.question.trim().is_empty() { return Err("`clarification.question` cannot be empty.".into()); }
            let _ = self.open_clarification(owner_id, session_id, job_id, &clr.question, clr.target_hint.as_deref(), &clr.candidate_ids);
            return Ok(CompilerApplyResult { state: "no_change".into(), terminal_state: "clarification_required".into(), detail: Some(clr.question.clone()), ..Default::default() });
        }
        if status != "extract" {
            return Err(format!("Unsupported status '{status}'. Must be 'extract', 'no_change', or 'clarification_required'."));
        }

        let resolve_ev_ids = |seg_ids: &[String]| -> Option<(Vec<String>, String)> {
            let mut evs: Vec<String> = Vec::new();
            let mut seen: HashSet<&str> = HashSet::new();
            for sid in seg_ids {
                let eid = prepared.seg_to_evidence_id.get(sid.as_str())?;
                if seen.insert(eid.as_str()) {
                    evs.push(eid.clone());
                }
            }
            if evs.is_empty() {
                return None;
            }
            let occ = evs
                .last()
                .and_then(|eid| prepared.evidence_occurred_at.get(eid))
                .cloned()
                .unwrap_or_else(|| prepared.occurred_at.clone());
            Some((evs, occ))
        };

        let total_proposed = parsed.entities.len()
            + parsed.relationships.len()
            + parsed.events.len()
            + parsed.cognitions.len();

        let sup_terms = self.active_suppression_terms(owner_id).unwrap_or_default();
        let existing_by_name: HashMap<String, Vec<(String, String)>> = self.db.with_conn(|conn| {
            let mut map: HashMap<String, Vec<(String, String)>> = HashMap::new();
            let mut stmt = conn.prepare(
                "SELECT id, canonical_name, disambiguator FROM world_entities WHERE owner_id=?1 AND invalid_at IS NULL",
            )?;
            for (id, cname, dis) in stmt.query_map(params![owner_id], |r| Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?, r.get::<_, String>(2)?)))?.flatten() {
                map.entry(cname).or_default().push((id, dis));
            }
            Ok(map)
        }).map_err(|e| e.to_string())?;

        let mut res = CompilerApplyResult { state: "applied".into(), terminal_state: "applied".into(), ..Default::default() };
        let mut resolved_ids: HashMap<String, String> = HashMap::from([("self".into(), "self".into())]);
        for (name, list) in &existing_by_name {
            if list.len() == 1 { resolved_ids.insert(name.clone(), list[0].0.clone()); }
        }
        // Track entities rejected due to invalid segment citations so dependent relationships
        // and cognitions referencing those rejected entities are re-checked and dropped too.
        let mut rejected_entities: HashSet<String> = HashSet::new();

        for e in &parsed.entities {
            let cname = e.canonical_name.trim();
            if is_self_reference_name(cname) { resolved_ids.insert(cname.to_string(), "self".into()); continue; }
            if !sup_terms.is_empty() && crate::suppression::text_matches_terms(cname, &sup_terms) { continue; }
            let Some((ev_ids, _)) = resolve_ev_ids(&e.segment_ids) else {
                res.items_dropped_invalid_ref += 1;
                if !cname.is_empty() && !resolved_ids.contains_key(cname) {
                    rejected_entities.insert(cname.to_lowercase());
                }
                continue;
            };
            if let Ok(ent) = self.upsert_world_entity(owner_id, UpsertEntityInput {
                kind: e.kind.clone(),
                canonical_name: cname.to_string(),
                disambiguator: (!e.disambiguator.trim().is_empty()).then(|| e.disambiguator.trim().to_string()),
                aliases: e.aliases.clone(),
                evidence_ids: ev_ids,
                ..Default::default()
            }) {
                resolved_ids.insert(cname.to_string(), ent.id);
                res.entities_written += 1;
            }
        }

        let is_rejected_ref = |raw: &str| -> bool {
            let s = raw.trim();
            if s.is_empty() || is_self_reference_name(s) || resolved_ids.contains_key(s) {
                return false;
            }
            rejected_entities.contains(&s.to_lowercase())
        };

        for r in &parsed.relationships {
            if !sup_terms.is_empty() && crate::suppression::text_matches_terms(&r.content, &sup_terms) { continue; }
            if is_rejected_ref(&r.source) || is_rejected_ref(&r.target) {
                res.items_dropped_invalid_ref += 1;
                continue;
            }
            let Some((ev_ids, _)) = resolve_ev_ids(&r.segment_ids) else {
                res.items_dropped_invalid_ref += 1;
                continue;
            };
            let resolve_ref = |raw: &str| {
                let s = raw.trim();
                if is_self_reference_name(s) { "self".into() } else { resolved_ids.get(s).cloned().unwrap_or_else(|| s.to_string()) }
            };
            if self.upsert_world_relationship(owner_id, UpsertRelationshipInput {
                source_entity_id: resolve_ref(&r.source), target_entity_id: resolve_ref(&r.target),
                relation_type: r.relation_type.trim().to_string(), content: r.content.trim().to_string(),
                evidence_ids: ev_ids, ..Default::default()
            }).is_ok() {
                res.relationships_written += 1;
            }
        }

        for ev in &parsed.events {
            let text = ev.content.trim();
            if text.is_empty()
                || weft_core::is_secret_memory_text(text)
                || (!sup_terms.is_empty() && crate::suppression::text_matches_terms(text, &sup_terms))
            {
                continue;
            }
            let Some((ev_ids, occ)) = resolve_ev_ids(&ev.segment_ids) else {
                res.items_dropped_invalid_ref += 1;
                continue;
            };
            let parts: Vec<String> = ev
                .participants
                .iter()
                .filter(|p| !is_rejected_ref(p))
                .map(|p| resolved_ids.get(p.trim()).cloned().unwrap_or_else(|| p.clone()))
                .collect();
            if self.record_world_event(owner_id, RecordEventInput {
                event_type: Some(ev.event_type.clone()), content: text.to_string(),
                occurred_at: ev.occurred_at.clone().or(Some(occ)),
                time_expression: ev.time_expression.clone(),
                participants: parts, objects: ev.objects.clone(),
                evidence_ids: ev_ids, ..Default::default()
            }).is_ok() {
                res.events_written += 1;
            }
        }

        for c in parsed.cognitions.iter().take(MAX_COGNITIONS_PER_SESSION_BATCH) {
            let content = c.content.trim();
            if content.is_empty()
                || (!sup_terms.is_empty() && crate::suppression::text_matches_terms(content, &sup_terms))
            {
                continue;
            }
            if is_rejected_ref(&c.target) || is_rejected_ref(&c.perspective) {
                res.items_dropped_invalid_ref += 1;
                continue;
            }
            let Some((ev_ids, occ)) = resolve_ev_ids(&c.segment_ids) else {
                res.items_dropped_invalid_ref += 1;
                continue;
            };
            let raw_target = c.target.trim();
            let (raw_tk, raw_tid) = if is_self_reference_name(raw_target) {
                ("self", "self".to_string())
            } else if raw_target.eq_ignore_ascii_case("world") {
                ("world", "world".to_string())
            } else if raw_target.eq_ignore_ascii_case("assistant") || raw_target.eq_ignore_ascii_case("m-weft") {
                ("assistant", "assistant".to_string())
            } else {
                ("entity", resolved_ids.get(raw_target).cloned().unwrap_or_else(|| raw_target.to_string()))
            };
            let (raw_pk, persp_ids) = match c.perspective.trim() {
                "" | "self" => ("self".to_string(), Vec::new()),
                "external_source" | "world" => ("external_source".to_string(), Vec::new()),
                "assistant_reflection" | "assistant" => ("assistant_reflection".to_string(), Vec::new()),
                other if is_self_reference_name(other) => ("self".to_string(), Vec::new()),
                other => ("entity".to_string(), vec![resolved_ids.get(other).cloned().unwrap_or_else(|| other.to_string())]),
            };
            let speaker = if c.speaker.trim().eq_ignore_ascii_case("assistant") { "assistant" } else { "user" };
            let dec = evaluate_cognition_admission(raw_tk, &raw_tid, &raw_pk, speaker, &c.content_type, content, true);
            if !dec.admitted { continue; }
            let scope = match c.scope.trim() { "episodic_exception" => "episodic_exception", "transient_state" => "transient_state", _ => "durable" };
            let primary_ev = ev_ids.last().cloned();
            let inp = UpsertCognitionInput {
                target_kind: Some(dec.normalized_target_kind), target_id: Some(dec.normalized_target_id),
                perspective_kind: Some(dec.normalized_perspective_kind), perspective_entity_ids: persp_ids,
                speaker_kind: Some(speaker.into()), content: content.to_string(),
                content_type: Some(dec.normalized_content_type), scope: Some(scope.into()),
                valid_at: Some(occ),
                confidence: Some(0.85_f64.min(dec.max_initial_confidence)),
                evidence_ids: ev_ids, ..Default::default()
            };
            let act = c.action.trim().to_ascii_lowercase();
            let effective_act = if scope == "episodic_exception" && matches!(act.as_str(), "supersede" | "correct") { "upsert" } else { act.as_str() };
            if matches!(effective_act, "supersede" | "correct" | "retract" | "contradict") {
                if let Some(prior_id) = c.prior_cognition_id.as_deref().filter(|s| !s.trim().is_empty()) {
                    let repl = if effective_act == "retract" { None } else { Some(inp.clone()) };
                    if self.transition_world_cognition(owner_id, prior_id, effective_act, repl, &c.reason, primary_ev.as_deref()).is_ok() {
                        res.transitions_written += 1;
                        if effective_act != "retract" { res.cognitions_written += 1; }
                        continue;
                    }
                }
            }
            if self.upsert_world_cognition(owner_id, inp).is_ok() {
                res.cognitions_written += 1;
            }
        }
        let total_written = res.entities_written
            + res.relationships_written
            + res.events_written
            + res.cognitions_written
            + res.transitions_written;
        if total_written == 0 {
            if total_proposed > 0 && res.items_dropped_invalid_ref > 0 {
                return Err(format!(
                    "All {} extracted items cited invalid segment_ids; valid ids include {:?}",
                    res.items_dropped_invalid_ref,
                    prepared.segments.iter().take(8).map(|s| s.id.as_str()).collect::<Vec<_>>()
                ));
            }
            res.state = "no_change".into();
            res.terminal_state = "no_change".into();
        }
        Ok(res)
    }
}

#[cfg(test)]
#[path = "world_compiler_session_tests.rs"]
mod tests;
