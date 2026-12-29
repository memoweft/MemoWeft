//! English-prompt LLM World Compiler + deterministic Rust validator & atomic applier.
//!
//! Mirrors MemoWeft `integrations/hermes/batch_adapter.py`:
//! - Verbatim segmenter (`s0..sN` clauses, `t0..tM` sentences) so models cite exact IDs.
//! - Concise English system prompt & strict JSON schema preserving user's verbatim spelling.
//! - Deterministic validation: No-Self-Evidence, zero unstated inference, episodic_exception
//!   non-overwrite of durable preferences, homonym safety -> quiet `world_clarifications`,
//!   and suppression tombstones preventing forgotten fact resurrection.

use crate::world_admission::{evaluate_cognition_admission, is_self_reference_name};
use crate::world_currentness::{all_evidence_current, world_item_visible};
use crate::world_query::load_evidence_row;
use crate::world_types::*;
use crate::{MemoryError, MemoryService};
use chrono::Utc;
use rusqlite::params;
use serde_json::json;
use std::collections::{HashMap, HashSet};

pub use crate::world_compiler_schema::*;

impl MemoryService {
    /// Prepare an English-framed formation prompt for one `evidence_id`, strictly gated by
    /// `CurrentnessSurface::Formation` and `tier`. Returns `Ok(None)` if ineligible/denied.
    pub fn prepare_compiler_prompt(
        &self,
        owner_id: &str,
        evidence_id: &str,
        tier: ModelTier,
    ) -> Result<Option<PreparedCompilerPrompt>, MemoryError> {
        let now = Utc::now().to_rfc3339();
        let res = self.db.with_conn(|conn| {
            if !all_evidence_current(
                conn, owner_id, std::slice::from_ref(&evidence_id.to_string()),
                CurrentnessSurface::Formation, tier, &now,
            )? {
                return Ok(None);
            }
            let ev = load_evidence_row(conn, owner_id, evidence_id)?;
            let cloud_deny = if tier == ModelTier::Cloud {
                Some(crate::cloud_privacy::CloudDenySet::load(conn, owner_id)?)
            } else {
                None
            };
            if cloud_deny.as_ref().is_some_and(|d| d.blocks_evidence(owner_id, &ev)) {
                return Ok(None);
            }
            let segments = segment_evidence_text(&ev.raw_content);
            if segments.is_empty() { return Ok(None); }
            let mut entities = Vec::new();
            let mut estmt = conn.prepare(
                "SELECT id, kind, canonical_name, disambiguator FROM world_entities
                 WHERE owner_id=?1 AND invalid_at IS NULL ORDER BY updated_at DESC LIMIT 60",
            )?;
            for r in estmt.query_map(params![owner_id], |r| {
                Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?, r.get::<_, String>(2)?, r.get::<_, String>(3)?))
            })?.flatten() {
                if !world_item_visible(conn, owner_id, "entity", &r.0, CurrentnessSurface::Formation, tier, &now, false)? {
                    continue;
                }
                let aliases = crate::world_currentness::current_entity_aliases(
                    conn, owner_id, &r.0, CurrentnessSurface::Formation, tier, &now,
                ).unwrap_or_default();
                entities.push(json!({ "id": r.0, "kind": r.1, "canonical_name": r.2, "disambiguator": r.3, "aliases": aliases }));
            }
            let mut cogs = Vec::new();
            let mut cstmt = conn.prepare(
                "SELECT id, target_id, content, content_type, scope, valid_at FROM world_cognitions
                 WHERE owner_id=?1 AND invalid_at IS NULL AND archived_at IS NULL AND muted_at IS NULL
                 ORDER BY updated_at DESC LIMIT 60",
            )?;
            for r in cstmt.query_map(params![owner_id], |r| {
                Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?, r.get::<_, String>(2)?, r.get::<_, String>(3)?, r.get::<_, String>(4)?, r.get::<_, Option<String>>(5)?))
            })?.flatten() {
                if !world_item_visible(conn, owner_id, "cognition", &r.0, CurrentnessSurface::Formation, tier, &now, false)?
                    || cloud_deny.as_ref().is_some_and(|d| d.text_is_denied(&r.2))
                {
                    continue;
                }
                cogs.push(json!({ "id": r.0, "target_id": r.1, "content": r.2, "content_type": r.3, "scope": r.4, "valid_at": r.5 }));
            }
            let safe_prev_ai = ev.preceding_ai_context.as_deref()
                .filter(|ctx| !cloud_deny.as_ref().is_some_and(|d| d.text_is_denied(ctx)));
            // Pull up to 2 immediately preceding user turns in the same session so fragmented
            // Chinese/elliptical messages resolve subjects cleanly without hardcoded rules.
            let mut recent_same_session_user_turns: Vec<String> = Vec::new();
            if let Some(sid) = ev.session_id.as_deref().filter(|s| !s.trim().is_empty()) {
                let sup_terms = crate::suppression::load_active_terms_conn(conn, owner_id);
                let mut pstmt = conn.prepare(
                    "SELECT id FROM world_evidence
                     WHERE owner_id=?1 AND session_id=?2 AND deleted_at IS NULL
                       AND rowid < (SELECT rowid FROM world_evidence WHERE owner_id=?1 AND id=?3)
                     ORDER BY rowid DESC LIMIT 2",
                )?;
                let prev_ids: Vec<String> = pstmt
                    .query_map(params![owner_id, sid, evidence_id], |r| r.get::<_, String>(0))?
                    .flatten()
                    .collect();
                for pid in prev_ids.into_iter().rev() {
                    if !all_evidence_current(
                        conn, owner_id, std::slice::from_ref(&pid),
                        CurrentnessSurface::Formation, tier, &now,
                    ).unwrap_or(false) {
                        continue;
                    }
                    if let Ok(pev) = load_evidence_row(conn, owner_id, &pid) {
                        if pev.deleted_at.is_some()
                            || crate::suppression::is_forget_request_text(&pev.raw_content)
                            || cloud_deny.as_ref().is_some_and(|d| d.blocks_evidence(owner_id, &pev))
                            || (!sup_terms.is_empty() && crate::suppression::text_matches_terms(&pev.raw_content, &sup_terms))
                        {
                            continue;
                        }
                        recent_same_session_user_turns.push(weft_core::truncate_chars(&pev.raw_content, 320));
                    }
                }
            }
            let payload = json!({
                "occurred_at": ev.occurred_at,
                "recent_same_session_user_turns": recent_same_session_user_turns,
                "previous_assistant_turn": safe_prev_ai,
                "user_evidence_segments": segments,
                "existing_entities": entities,
                "existing_cognitions": cogs,
            });
            Ok(Some(PreparedCompilerPrompt {
                evidence: ev,
                segments,
                user_prompt_json: serde_json::to_string(&payload)?,
            }))
        })?;
        Ok(res)
    }

    /// Deterministically validate and apply a compiler JSON output for `prepared`.
    /// Returns `Err(feedback_msg)` in English when validation rejects the output (for 1 feedback rewrite).
    pub fn validate_and_apply_compiler_output(
        &self,
        owner_id: &str,
        session_id: &str,
        job_id: Option<&str>,
        prepared: &PreparedCompilerPrompt,
        parsed: &CompilerOutput,
    ) -> Result<CompilerApplyResult, String> {
        let valid_seg_ids: HashSet<&str> = prepared.segments.iter().map(|s| s.id.as_str()).collect();
        let status = parsed.status.trim().to_ascii_lowercase();
        if status == "no_change" {
            return Ok(CompilerApplyResult { state: "no_change".into(), terminal_state: "no_change".into(), ..Default::default() });
        }
        if status == "clarification_required" {
            let clr = parsed.clarification.as_ref().ok_or_else(|| "status='clarification_required' requires a non-empty `clarification.question`.".to_string())?;
            if clr.question.trim().is_empty() { return Err("`clarification.question` cannot be empty.".into()); }
            let _ = self.open_clarification(owner_id, session_id, job_id, &clr.question, clr.target_hint.as_deref(), &clr.candidate_ids);
            return Ok(CompilerApplyResult { state: "no_change".into(), terminal_state: "clarification_required".into(), detail: Some(clr.question.clone()), ..Default::default() });
        }
        if status != "extract" {
            return Err(format!("Unsupported status '{status}'. Must be 'extract', 'no_change', or 'clarification_required'."));
        }

        // Validate segment ID citations (anti-hallucination grounding check)
        let check_segs = |ids: &[String], label: &str| -> Result<(), String> {
            if ids.is_empty() || !ids.iter().all(|id| valid_seg_ids.contains(id.as_str())) {
                return Err(format!("{label} must cite at least one valid segment_id from {:?}", valid_seg_ids));
            }
            Ok(())
        };
        for e in &parsed.entities { check_segs(&e.segment_ids, "entity")?; }
        for r in &parsed.relationships { check_segs(&r.segment_ids, "relationship")?; }
        for ev in &parsed.events { check_segs(&ev.segment_ids, "event")?; }
        for c in &parsed.cognitions { check_segs(&c.segment_ids, "cognition")?; }

        let sup_terms = self.active_suppression_terms(owner_id).unwrap_or_default();
        let ev_id = prepared.evidence.id.clone();

        // Load active entity name -> list of (id, disambiguator) for homonym protection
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

        let mut res = CompilerApplyResult {
            state: "applied".into(),
            terminal_state: "applied".into(),
            ..Default::default()
        };
        let mut resolved_ids: HashMap<String, String> = HashMap::from([("self".into(), "self".into())]);
        for (name, list) in &existing_by_name {
            if list.len() == 1 {
                resolved_ids.insert(name.clone(), list[0].0.clone());
            }
        }

        // 1. Entities (with canonical self-reference & conservative homonym protection!)
        for e in &parsed.entities {
            let cname = e.canonical_name.trim();
            if is_self_reference_name(cname) {
                resolved_ids.insert(cname.to_string(), "self".to_string());
                continue;
            }
            if !sup_terms.is_empty() && crate::suppression::text_matches_terms(cname, &sup_terms) {
                continue;
            }
            if let Some(matches) = existing_by_name.get(cname) {
                if matches.len() >= 2 && e.disambiguator.trim().is_empty() {
                    let cands: Vec<String> = matches.iter().map(|(id, _)| id.clone()).collect();
                    let q = format!("你刚提到的「{cname}」是指哪一位？当前有 {} 条同名记录。", matches.len());
                    let _ = self.open_clarification(owner_id, session_id, job_id, &q, Some(cname), &cands);
                    return Ok(CompilerApplyResult {
                        state: "no_change".into(),
                        terminal_state: "clarification_required".into(),
                        detail: Some(q),
                        ..Default::default()
                    });
                }
            }
            if let Ok(ent) = self.upsert_world_entity(owner_id, UpsertEntityInput {
                kind: e.kind.clone(),
                canonical_name: cname.to_string(),
                disambiguator: (!e.disambiguator.trim().is_empty()).then(|| e.disambiguator.trim().to_string()),
                aliases: e.aliases.clone(),
                evidence_ids: vec![ev_id.clone()],
                ..Default::default()
            }) {
                resolved_ids.insert(cname.to_string(), ent.id);
                res.entities_written += 1;
            }
        }

        // 2. Relationships (normalize self aliases like "本人" -> "self")
        for r in &parsed.relationships {
            if !sup_terms.is_empty() && crate::suppression::text_matches_terms(&r.content, &sup_terms) { continue; }
            let resolve_ref = |raw: &str| {
                let s = raw.trim();
                if is_self_reference_name(s) { "self".to_string() } else { resolved_ids.get(s).cloned().unwrap_or_else(|| s.to_string()) }
            };
            if self.upsert_world_relationship(owner_id, UpsertRelationshipInput {
                source_entity_id: resolve_ref(&r.source), target_entity_id: resolve_ref(&r.target),
                relation_type: r.relation_type.trim().to_string(), content: r.content.trim().to_string(),
                evidence_ids: vec![ev_id.clone()], ..Default::default()
            }).is_ok() {
                res.relationships_written += 1;
            }
        }

        // 3. Events (hard-reject secrets)
        for ev in &parsed.events {
            let text = ev.content.trim();
            if text.is_empty()
                || weft_core::is_secret_memory_text(text)
                || (!sup_terms.is_empty() && crate::suppression::text_matches_terms(text, &sup_terms))
            {
                continue;
            }
            let parts: Vec<String> = ev.participants.iter().map(|p| resolved_ids.get(p.trim()).cloned().unwrap_or_else(|| p.clone())).collect();
            if self.record_world_event(owner_id, RecordEventInput {
                event_type: Some(ev.event_type.clone()), content: text.to_string(),
                occurred_at: ev.occurred_at.clone(), time_expression: ev.time_expression.clone(),
                participants: parts, objects: ev.objects.clone(),
                evidence_ids: vec![ev_id.clone()], ..Default::default()
            }).is_ok() {
                res.events_written += 1;
            }
        }

        // 4. Cognitions & transitions (max 6 per batch; Four-Quadrant Dual-Subject Admission Gate!)
        for c in parsed.cognitions.iter().take(6) {
            let content = c.content.trim();
            if content.is_empty()
                || (!sup_terms.is_empty() && crate::suppression::text_matches_terms(content, &sup_terms))
            {
                continue;
            }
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
            let inp = UpsertCognitionInput {
                target_kind: Some(dec.normalized_target_kind), target_id: Some(dec.normalized_target_id),
                perspective_kind: Some(dec.normalized_perspective_kind), perspective_entity_ids: persp_ids,
                speaker_kind: Some(speaker.into()), content: content.to_string(),
                content_type: Some(dec.normalized_content_type), scope: Some(scope.into()),
                valid_at: Some(prepared.evidence.occurred_at.clone()),
                confidence: Some(0.85_f64.min(dec.max_initial_confidence)),
                evidence_ids: vec![ev_id.clone()], ..Default::default()
            };
            let act = c.action.trim().to_ascii_lowercase();
            let effective_act = if scope == "episodic_exception" && matches!(act.as_str(), "supersede" | "correct") { "upsert" } else { act.as_str() };
            if matches!(effective_act, "supersede" | "correct" | "retract" | "contradict") {
                if let Some(prior_id) = c.prior_cognition_id.as_deref().filter(|s| !s.trim().is_empty()) {
                    let repl = if effective_act == "retract" { None } else { Some(inp.clone()) };
                    if self.transition_world_cognition(owner_id, prior_id, effective_act, repl, &c.reason, Some(&ev_id)).is_ok() {
                        res.transitions_written += 1;
                        if effective_act != "retract" { res.cognitions_written += 1; }
                        continue;
                    }
                }
            }
            if self.upsert_world_cognition(owner_id, inp).is_ok() { res.cognitions_written += 1; }
        }
        if res.entities_written + res.relationships_written + res.events_written + res.cognitions_written + res.transitions_written == 0 {
            res.state = "no_change".into(); res.terminal_state = "no_change".into();
        }
        Ok(res)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use weft_storage::WeftDb;

    #[test]
    fn prepare_compiler_prompt_includes_recent_same_session_user_turns_and_honors_cloud_privacy() {
        let db = WeftDb::open_in_memory().unwrap();
        let svc = MemoryService::new(db);
        let owner = "owner-frag-ctx";
        svc.record_world_evidence(owner, RecordEvidenceInput {
            source_kind: "chat".into(),
            session_id: Some("s-ramen".into()),
            raw_content: "刚试了楼下那家新开的拉面馆".into(),
            occurred_at: Some("2026-06-01T12:00:00Z".into()),
            permissions: Some(WorldPermissions { allow_cloud_read: true, ..Default::default() }),
            ..Default::default()
        }).unwrap();
        svc.record_world_evidence(owner, RecordEvidenceInput {
            source_kind: "chat".into(),
            session_id: Some("s-ramen".into()),
            raw_content: "我私人健康体检密码箱号是本地专属记录".into(),
            occurred_at: Some("2026-06-01T12:01:00Z".into()),
            permissions: Some(WorldPermissions { allow_cloud_read: false, ..Default::default() }),
            ..Default::default()
        }).unwrap();
        let ev3 = svc.record_world_evidence(owner, RecordEvidenceInput {
            source_kind: "chat".into(),
            session_id: Some("s-ramen".into()),
            raw_content: "汤太咸了，以后别推荐我去了".into(),
            occurred_at: Some("2026-06-01T12:02:00Z".into()),
            permissions: Some(WorldPermissions { allow_cloud_read: true, ..Default::default() }),
            ..Default::default()
        }).unwrap();

        let local_p = svc.prepare_compiler_prompt(owner, &ev3.id, ModelTier::Local).unwrap().unwrap();
        assert!(local_p.user_prompt_json.contains("楼下那家新开的拉面馆"));
        assert!(local_p.user_prompt_json.contains("本地专属记录"));

        let cloud_p = svc.prepare_compiler_prompt(owner, &ev3.id, ModelTier::Cloud).unwrap().unwrap();
        assert!(cloud_p.user_prompt_json.contains("楼下那家新开的拉面馆"));
        assert!(!cloud_p.user_prompt_json.contains("本地专属记录"), "cloud tier MUST strip local-only prior turn");
    }
}
