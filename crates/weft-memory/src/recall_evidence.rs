//! MMR-diversified evidence selection, two-pass session-breadth ordering, and
//! immediate-neighbor adjacent session context builder for `RecallPacket`.

use chrono::Utc;
use rusqlite::params;
use std::collections::{HashMap, HashSet};
use weft_core::MemoryItem;

use crate::lexical::content_overlap_ratio;
use crate::recall_packet::{RecalledAdjacentTurn, RecalledEvidenceTurn};
use crate::search_options::CompiledSearchFilter;
use crate::world_currentness::all_evidence_current;
use crate::world_recall_rank::{extract_query_excerpt, lexical_relevance};
use crate::world_types::{CurrentnessSurface, WorldEvidence};
use crate::{MemoryService, ModelTier};

const USER_EVIDENCE_EXCERPT_CHARS: usize = 300;
const ASST_EVIDENCE_EXCERPT_CHARS: usize = 480;
const ASST_EPISODE_EXCERPT_CHARS: usize = 460;
const ADJACENT_CONTEXT_EXCERPT_CHARS: usize = 240;

pub(crate) struct DatedEvidenceCandidate {
    pub(crate) dedupe_key: String,
    pub(crate) sort_ts: String,
    pub(crate) session_id: String,
    pub(crate) rank_idx: usize,
    pub(crate) raw_user: String,
    pub(crate) line_chars: usize,
    pub(crate) turn: RecalledEvidenceTurn,
}

pub(crate) fn quote_sig(s: &str) -> String {
    s.to_lowercase()
        .chars()
        .filter(|c| !c.is_whitespace())
        .take(64)
        .collect()
}

fn should_attach_assistant_reply(asst_text: &str, q_low: &str, min_rel: f64, force_top: bool) -> bool {
    let a_trim = asst_text.trim();
    if a_trim.is_empty() {
        return false;
    }
    force_top || (!q_low.is_empty() && lexical_relevance(&a_trim.to_lowercase(), q_low) >= min_rel)
}

fn is_redundant(raw_u: &str, sid: &str, picked: &[DatedEvidenceCandidate]) -> bool {
    picked.iter().any(|p| {
        let ov = content_overlap_ratio(raw_u, &p.raw_user);
        if !sid.is_empty() && sid == p.session_id { ov >= 0.78 } else { ov >= 0.95 }
    })
}

/// Select MMR-diversified verbatim evidence across `world_evidence` and `episodes`,
/// then order in two-pass session-breadth-first order (1 top quote per distinct session
/// up to 7 sessions first, followed by deeper secondary turns).
pub(crate) fn select_breadth_first_evidence(
    query: &str,
    q_low: &str,
    evidence_quotes: &[WorldEvidence],
    items: &[MemoryItem],
    ep_by_sig: &HashMap<String, &MemoryItem>,
    seen_sigs: &mut HashSet<String>,
) -> Vec<DatedEvidenceCandidate> {
    let mut selected: Vec<DatedEvidenceCandidate> = Vec::new();
    let mut sess_counts: HashMap<String, usize> = HashMap::new();
    let mut emitted_ep_ids: HashSet<String> = HashSet::new();

    for (rank_idx, ev) in evidence_quotes.iter().take(10).enumerate() {
        let sig = quote_sig(&ev.raw_content);
        if !sig.is_empty() && !seen_sigs.insert(sig.clone()) {
            continue;
        }
        let sid = ev.session_id.clone().unwrap_or_default();
        if is_redundant(&ev.raw_content, &sid, &selected) {
            continue;
        }
        if !sid.is_empty() && sess_counts.get(&sid).copied().unwrap_or(0) >= 3 {
            continue;
        }
        let snippet = extract_query_excerpt(&ev.raw_content, query, USER_EVIDENCE_EXCERPT_CHARS);
        let sid_opt = (!sid.is_empty()).then(|| sid.clone());

        if let Some(ep) = ep_by_sig.get(&sig) {
            emitted_ep_ids.insert(ep.id.clone());
            if should_attach_assistant_reply(&ep.assistant_outcome, q_low, 4.5, false) {
                let a_part = extract_query_excerpt(&ep.assistant_outcome, query, ASST_EVIDENCE_EXCERPT_CHARS);
                let turn = RecalledEvidenceTurn {
                    id: ep.id.clone(),
                    source_kind: "episode".into(),
                    session_id: sid_opt,
                    occurred_at: ev.occurred_at.clone(),
                    topic: Some(ep.topic.clone()),
                    user_excerpt: snippet,
                    prior_ai_excerpt: Some(a_part),
                    is_tier1_chronological: false,
                    turn_range: None,
                    context_turns: Vec::new(),
                };
                let line_chars = turn.render_line().chars().count();
                if !sid.is_empty() { *sess_counts.entry(sid.clone()).or_insert(0) += 1; }
                selected.push(DatedEvidenceCandidate {
                    dedupe_key: format!("ep:{}", ep.id),
                    sort_ts: ev.occurred_at.clone(),
                    session_id: sid,
                    rank_idx,
                    raw_user: ev.raw_content.clone(),
                    line_chars,
                    turn,
                });
                continue;
            }
        }

        if !sid.is_empty() { *sess_counts.entry(sid.clone()).or_insert(0) += 1; }
        let turn = RecalledEvidenceTurn {
            id: ev.id.clone(),
            source_kind: ev.source_kind.clone(),
            session_id: sid_opt,
            occurred_at: ev.occurred_at.clone(),
            topic: None,
            user_excerpt: snippet,
            prior_ai_excerpt: None,
            is_tier1_chronological: false,
            turn_range: None,
            context_turns: Vec::new(),
        };
        let line_chars = turn.render_line().chars().count();
        selected.push(DatedEvidenceCandidate {
            dedupe_key: format!("ev:{}", ev.id),
            sort_ts: ev.occurred_at.clone(),
            session_id: sid,
            rank_idx,
            raw_user: ev.raw_content.clone(),
            line_chars,
            turn,
        });
    }

    let mut ep_added = 0usize;
    for (idx, item) in items.iter().enumerate() {
        if item.kind != "episode" || ep_added >= 8 || emitted_ep_ids.contains(&item.id) {
            continue;
        }
        let sig = quote_sig(&item.user_quote);
        if !sig.is_empty() && !seen_sigs.insert(sig) {
            continue;
        }
        let sid = item.source.session_id.clone().unwrap_or_default();
        if is_redundant(&item.user_quote, &sid, &selected) {
            continue;
        }
        let attach_asst = should_attach_assistant_reply(&item.assistant_outcome, q_low, 4.0, ep_added < 2);
        let sid_cnt = if sid.is_empty() { 0 } else { sess_counts.get(&sid).copied().unwrap_or(0) };
        if sid_cnt >= 3 || (sid_cnt >= 2 && !attach_asst) {
            continue;
        }
        let u_part = extract_query_excerpt(&item.user_quote, query, USER_EVIDENCE_EXCERPT_CHARS);
        let prior_ai_excerpt = attach_asst
            .then(|| extract_query_excerpt(&item.assistant_outcome, query, ASST_EPISODE_EXCERPT_CHARS));
        let turn = RecalledEvidenceTurn {
            id: item.id.clone(),
            source_kind: "episode".into(),
            session_id: (!sid.is_empty()).then(|| sid.clone()),
            occurred_at: item.occurred_at.clone(),
            topic: Some(item.topic.clone()),
            user_excerpt: u_part,
            prior_ai_excerpt,
            is_tier1_chronological: false,
            turn_range: None,
            context_turns: Vec::new(),
        };
        let line_chars = turn.render_line().chars().count();
        if !sid.is_empty() { *sess_counts.entry(sid.clone()).or_insert(0) += 1; }
        ep_added += 1;
        selected.push(DatedEvidenceCandidate {
            dedupe_key: format!("ep:{}", item.id),
            sort_ts: item.occurred_at.clone(),
            session_id: sid,
            rank_idx: 100 + idx,
            raw_user: item.user_quote.clone(),
            line_chars,
            turn,
        });
    }

    let mut primary = Vec::new();
    let mut secondary = Vec::new();
    let mut breadth_sessions = HashSet::new();
    for cand in selected {
        let is_new = !cand.session_id.is_empty()
            && breadth_sessions.len() < 7
            && !breadth_sessions.contains(&cand.session_id);
        if is_new {
            breadth_sessions.insert(cand.session_id.clone());
            primary.push(cand);
        } else {
            secondary.push(cand);
        }
    }
    primary.extend(secondary);
    primary
}

/// Build deduplicated immediate-neighbor continuity turns (`[prev_1, next_1, next_2]`)
/// around the #1 evidence hit without duplicating already-kept verbatim evidence.
#[allow(clippy::too_many_arguments)]
pub(crate) fn collect_adjacent_turns(
    svc: &MemoryService,
    owner_id: &str,
    query: &str,
    tier: ModelTier,
    evidence_quotes: &[WorldEvidence],
    raw_kept_users: &[String],
    filter: &CompiledSearchFilter,
    seen_sigs: &mut HashSet<String>,
) -> Vec<(String, usize, RecalledAdjacentTurn)> {
    let Some(top_ev) = evidence_quotes.first() else {
        return Vec::new();
    };
    let excl: HashSet<String> = evidence_quotes.iter().map(|e| e.id.clone()).collect();
    let mut out = Vec::new();
    for adj in load_adjacent_session_evidence(svc, owner_id, tier, top_ev, &excl, filter)
        .into_iter()
        .take(3)
    {
        let sig = quote_sig(&adj.raw_content);
        if !sig.is_empty() && !seen_sigs.insert(sig) {
            continue;
        }
        if raw_kept_users.iter().any(|u| content_overlap_ratio(&adj.raw_content, u) >= 0.68) {
            continue;
        }
        let snip = extract_query_excerpt(&adj.raw_content, query, ADJACENT_CONTEXT_EXCERPT_CHARS);
        let dedupe_key = format!("adj:{}", adj.id);
        let turn = RecalledAdjacentTurn {
            id: adj.id,
            session_id: adj.session_id.filter(|s| !s.trim().is_empty()),
            occurred_at: adj.occurred_at,
            excerpt: snip,
        };
        let line_chars = turn.render_line().chars().count();
        out.push((dedupe_key, line_chars, turn));
    }
    out
}

/// Zero-seesaw same-session continuity sidecar: fetches up to 2 preceding + 1 following turns
/// in the same session as `top` WITHOUT displacing distinct sessions from primary recall slots.
fn load_adjacent_session_evidence(
    svc: &MemoryService,
    owner_id: &str,
    tier: ModelTier,
    top: &WorldEvidence,
    exclude_ids: &HashSet<String>,
    filter: &CompiledSearchFilter,
) -> Vec<WorldEvidence> {
    let Some(ref sid) = top.session_id else { return Vec::new(); };
    if sid.is_empty() || filter.excludes_session(Some(sid)) {
        return Vec::new();
    }
    if svc.db().private_session(owner_id, sid).unwrap_or(false) {
        return Vec::new();
    }
    let now_iso = Utc::now().to_rfc3339();
    svc.db()
        .with_conn(|conn| {
            let sup_terms = crate::suppression::load_active_terms_conn(conn, owner_id);
            let cloud_deny = if tier == ModelTier::Cloud {
                Some(crate::cloud_privacy::CloudDenySet::load(conn, owner_id)?)
            } else {
                None
            };
            let mut st_prev = conn.prepare(
                "SELECT id FROM world_evidence
                 WHERE owner_id=?1 AND session_id=?2 AND deleted_at IS NULL
                   AND rowid < (SELECT rowid FROM world_evidence WHERE owner_id=?1 AND id=?3)
                 ORDER BY rowid DESC LIMIT 2",
            )?;
            let prev_ids: Vec<String> = st_prev
                .query_map(params![owner_id, sid, top.id], |r| r.get::<_, String>(0))?
                .flatten()
                .collect();
            let mut st_next = conn.prepare(
                "SELECT id FROM world_evidence
                 WHERE owner_id=?1 AND session_id=?2 AND deleted_at IS NULL
                   AND rowid > (SELECT rowid FROM world_evidence WHERE owner_id=?1 AND id=?3)
                 ORDER BY rowid ASC LIMIT 3",
            )?;
            let next_ids: Vec<String> = st_next
                .query_map(params![owner_id, sid, top.id], |r| r.get::<_, String>(0))?
                .flatten()
                .collect();
            let mut cand_ids: Vec<String> = Vec::with_capacity(5);
            if let Some(p0) = prev_ids.first() { cand_ids.push(p0.clone()); }
            if let Some(n0) = next_ids.first() { cand_ids.push(n0.clone()); }
            if let Some(n1) = next_ids.get(1) { cand_ids.push(n1.clone()); }
            if let Some(p1) = prev_ids.get(1) { cand_ids.push(p1.clone()); }
            if let Some(n2) = next_ids.get(2) { cand_ids.push(n2.clone()); }
            let mut out = Vec::new();
            for pid in cand_ids {
                if exclude_ids.contains(&pid) {
                    continue;
                }
                if !all_evidence_current(
                    conn, owner_id, std::slice::from_ref(&pid),
                    CurrentnessSurface::Recall, tier, &now_iso,
                ).unwrap_or(false) {
                    continue;
                }
                if let Ok(mut ev) = crate::world_query::load_evidence_row(conn, owner_id, &pid) {
                    if !filter.allows_record(ev.session_id.as_deref(), Some(&ev.occurred_at), Some(&ev.recorded_at)) {
                        continue;
                    }
                    if ev.deleted_at.is_none()
                        && !crate::suppression::is_forget_request_text(&ev.raw_content)
                        && !cloud_deny.as_ref().is_some_and(|d| d.blocks_evidence(owner_id, &ev))
                        && (sup_terms.is_empty()
                            || !crate::suppression::text_matches_terms(&ev.raw_content, &sup_terms))
                    {
                        if let Some(d) = cloud_deny.as_ref() {
                            d.sanitize_evidence_for_cloud(&mut ev);
                        }
                        out.push(ev);
                    }
                }
            }
            Ok(out)
        })
        .unwrap_or_default()
}
