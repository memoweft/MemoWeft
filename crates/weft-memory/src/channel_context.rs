//! Context-turn expansion (`±context_turns`, clamped `0..=2`), same-session overlapping
//! range merging, and `search_ranked_memory_channel_with_options` for Memoweft 3.2.

use crate::lexical::content_overlap_ratio;
use crate::recall_evidence::quote_sig;
use crate::recall_packet::{ExpandedContextTurn, RecallPacket, RecalledEvidenceTurn};
use crate::search_options::{CompiledSearchFilter, MemorySearchOptions};
use crate::session_channel::RankedMemoryChannel;
use crate::world_currentness::all_evidence_current;
use crate::world_recall_rank::{extract_query_excerpt, lexical_relevance};
use crate::world_types::{CurrentnessSurface, ModelTier};
use crate::{MemoryError, MemoryService};
use chrono::Utc;
use rusqlite::params;
use std::collections::HashMap;

pub(crate) const CONTEXT_EXPANDED_CHAR_BUDGET: usize = 9_500;
const HIT_USER_CHARS: usize = 300;
const HIT_ASST_REL_CHARS: usize = 380;
const HIT_ASST_BASE_CHARS: usize = 180;
const NEIGHBOR_USER_CHARS: usize = 240;
const NEIGHBOR_ASST_CHARS: usize = 160;

#[derive(Debug, Clone)]
struct SessionTurnSlot {
    source_id: String,
    turn_index: usize,
    occurred_at: String,
    topic: String,
    user_quote: String,
    assistant_outcome: String,
}

impl MemoryService {
    /// Ranked memory exploration channel with optional pre-Top-K session exclusion,
    /// inclusive recorded-date filtering, and chronological `±context_turns` expansion.
    pub fn search_ranked_memory_channel_with_options(
        &self,
        owner_id: &str,
        query: &str,
        limit: usize,
        tier: ModelTier,
        options: &MemorySearchOptions,
    ) -> Result<RankedMemoryChannel, MemoryError> {
        let cap = limit.clamp(4, 32);
        let packet =
            self.build_recall_packet_with_options(owner_id, query, cap, tier, options)?;
        Ok(RankedMemoryChannel {
            query: query.trim().to_string(),
            recalled_lines: packet.render_prompt_lines(),
            matched_sessions: packet.matched_sessions,
        })
    }

    /// Expand matched `evidence_turns` inside `packet` by `±radius` chronological neighbor turns
    /// within each turn's own session, merging overlapping/adjacent ranges, preserving speaker
    /// roles (`User:` / `Assistant:`), recorded dates, session boundaries, privacy/cloud-deny/
    /// suppression rules, and enforcing a clean `~9,500`-char total character budget cap.
    pub(crate) fn expand_packet_context_turns(
        &self,
        owner_id: &str,
        query: &str,
        tier: ModelTier,
        filter: &CompiledSearchFilter,
        raw_users_by_id: &HashMap<String, String>,
        packet: &mut RecallPacket,
    ) {
        let radius = filter.context_turns;
        if radius == 0 || packet.evidence_turns.is_empty() {
            return;
        }
        let q_low = query.trim().to_lowercase();

        // Group matched turns by session while preserving first-seen relevance order.
        let mut session_order: Vec<String> = Vec::new();
        let mut by_session: HashMap<String, Vec<RecalledEvidenceTurn>> = HashMap::new();
        let mut unlinked: Vec<RecalledEvidenceTurn> = Vec::new();
        for turn in packet.evidence_turns.drain(..) {
            if let Some(sid) = turn.session_id.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
                let key = sid.to_string();
                by_session
                    .entry(key.clone())
                    .or_insert_with(|| {
                        session_order.push(key);
                        Vec::new()
                    })
                    .push(turn);
            } else {
                unlinked.push(turn);
            }
        }

        // Build per-session merged context windows.
        let mut per_session_windows: Vec<Vec<RecalledEvidenceTurn>> = Vec::new();
        for sid in session_order {
            let Some(hits) = by_session.remove(&sid) else { continue };
            let windows = self.build_merged_session_windows(
                owner_id, &sid, query, &q_low, tier, filter, radius, &hits, raw_users_by_id,
            );
            if !windows.is_empty() {
                per_session_windows.push(windows);
            }
        }

        // Breadth-first budget allocation under `resolved_budget` (default 9,500 chars;
        // expandable up to 28,000 chars for Deep Recall):
        let resolved_budget = filter.char_budget.unwrap_or(CONTEXT_EXPANDED_CHAR_BUDGET);
        let budget_for_ev = resolved_budget.saturating_sub(packet.budget.structured_chars);
        let mut kept: Vec<RecalledEvidenceTurn> = Vec::new();
        let mut used_chars = 0usize;
        let mut secondary: Vec<RecalledEvidenceTurn> = Vec::new();

        for mut sess_wins in per_session_windows {
            let mut it = sess_wins.drain(..);
            if let Some(first) = it.next() {
                let c = first.render_line().chars().count();
                if used_chars + c <= budget_for_ev || kept.is_empty() {
                    used_chars += c;
                    kept.push(first);
                } else if budget_for_ev.saturating_sub(used_chars) >= 260 {
                    let compact = compact_window_to_fit(first, budget_for_ev - used_chars);
                    let cc = compact.render_line().chars().count();
                    if used_chars + cc <= budget_for_ev {
                        used_chars += cc;
                        kept.push(compact);
                    }
                }
            }
            secondary.extend(it);
        }
        secondary.extend(unlinked);

        for cand in secondary {
            let c = cand.render_line().chars().count();
            if used_chars + c <= budget_for_ev {
                used_chars += c;
                kept.push(cand);
            }
        }

        packet.evidence_turns = kept;
        // Expanded windows already cover ±context_turns per matched session; clear legacy
        // single-session adjacent sidecar to avoid duplicating neighbor turns.
        packet.adjacent_context.clear();
        packet.budget.char_budget = resolved_budget;
        packet.budget.evidence_items = packet.evidence_turns.len();
        packet.budget.evidence_chars = used_chars;
        packet.budget.adjacent_items = 0;
    }

    #[allow(clippy::too_many_arguments)]
    fn build_merged_session_windows(
        &self,
        owner_id: &str,
        sid: &str,
        query: &str,
        q_low: &str,
        tier: ModelTier,
        filter: &CompiledSearchFilter,
        radius: usize,
        hits: &[RecalledEvidenceTurn],
        raw_users_by_id: &HashMap<String, String>,
    ) -> Vec<RecalledEvidenceTurn> {
        let mut slots = self.load_session_turn_slots(owner_id, sid, tier, filter, false);
        let mut matched = map_hits_to_slots(&slots, hits, raw_users_by_id);
        if matched.is_empty() {
            let ev_slots = self.load_session_turn_slots(owner_id, sid, tier, filter, true);
            let ev_matched = map_hits_to_slots(&ev_slots, hits, raw_users_by_id);
            if !ev_matched.is_empty() {
                slots = ev_slots;
                matched = ev_matched;
            }
        }
        if matched.is_empty() || slots.is_empty() {
            return hits.to_vec();
        }

        let mut ranges: Vec<(usize, usize)> = Vec::new();
        let mut hit_by_slot: HashMap<usize, &RecalledEvidenceTurn> = HashMap::new();
        for (slot_idx, hit_turn) in &matched {
            let s = slot_idx.saturating_sub(radius);
            let e = (*slot_idx + radius).min(slots.len() - 1);
            ranges.push((s, e));
            hit_by_slot.entry(*slot_idx).or_insert(*hit_turn);
        }
        ranges.sort_unstable();

        // Merge overlapping or contiguous turn ranges within the same session.
        let mut merged: Vec<(usize, usize)> = Vec::new();
        for (s, e) in ranges {
            if let Some(last) = merged.last_mut() {
                if s <= last.1 + 1 {
                    last.1 = last.1.max(e);
                    continue;
                }
            }
            merged.push((s, e));
        }

        let mut out = Vec::with_capacity(merged.len());
        for (start, end) in merged {
            let mut ctx_turns = Vec::new();
            let mut primary_hit: Option<&RecalledEvidenceTurn> = None;
            let mut primary_hit_user = String::new();
            let mut first_slot: Option<&SessionTurnSlot> = None;
            let mut any_tier1 = false;

            for (idx, maybe_slot) in slots.iter().enumerate().take(end + 1).skip(start) {
                let Some(slot) = maybe_slot else { continue };
                if first_slot.is_none() {
                    first_slot = Some(slot);
                }
                let hit_opt = hit_by_slot.get(&idx).copied();
                let is_hit = hit_opt.is_some();
                if let Some(ht) = hit_opt {
                    if ht.is_tier1_chronological {
                        any_tier1 = true;
                    }
                    if primary_hit.is_none() {
                        primary_hit = Some(ht);
                    }
                }
                let user_text = extract_query_excerpt(
                    &slot.user_quote,
                    query,
                    if is_hit { HIT_USER_CHARS } else { NEIGHBOR_USER_CHARS },
                );
                let assistant_text = if slot.assistant_outcome.trim().is_empty() {
                    String::new()
                } else {
                    let a_cap = if is_hit {
                        if !q_low.is_empty()
                            && lexical_relevance(&slot.assistant_outcome.to_lowercase(), q_low) >= 3.5
                        {
                            HIT_ASST_REL_CHARS
                        } else {
                            HIT_ASST_BASE_CHARS
                        }
                    } else {
                        NEIGHBOR_ASST_CHARS
                    };
                    extract_query_excerpt(&slot.assistant_outcome, query, a_cap)
                };
                if is_hit && primary_hit_user.is_empty() {
                    primary_hit_user = user_text.clone();
                }
                ctx_turns.push(ExpandedContextTurn {
                    turn_index: slot.turn_index,
                    occurred_at: slot.occurred_at.clone(),
                    is_hit,
                    user_text,
                    assistant_text,
                });
            }

            let Some(first) = first_slot else { continue };
            let t_start = ctx_turns.first().map(|t| t.turn_index).unwrap_or(first.turn_index);
            let t_end = ctx_turns.last().map(|t| t.turn_index).unwrap_or(t_start);
            let id = primary_hit.map(|h| h.id.clone()).unwrap_or_else(|| first.source_id.clone());
            let source_kind = primary_hit.map(|h| h.source_kind.clone()).unwrap_or_else(|| "episode".into());
            let occurred_at = primary_hit
                .map(|h| h.occurred_at.clone())
                .filter(|s| !s.is_empty())
                .unwrap_or_else(|| first.occurred_at.clone());
            let topic = primary_hit
                .and_then(|h| h.topic.clone())
                .or_else(|| (!first.topic.is_empty()).then(|| first.topic.clone()));
            let user_excerpt = if !primary_hit_user.is_empty() {
                primary_hit_user
            } else {
                ctx_turns.first().map(|t| t.user_text.clone()).unwrap_or_default()
            };
            out.push(RecalledEvidenceTurn {
                id, source_kind, session_id: Some(sid.to_string()), occurred_at, topic,
                user_excerpt, prior_ai_excerpt: None, is_tier1_chronological: any_tier1,
                turn_range: Some((t_start, t_end)), context_turns: ctx_turns,
            });
        }
        out
    }

    fn load_session_turn_slots(
        &self,
        owner_id: &str,
        sid: &str,
        tier: ModelTier,
        filter: &CompiledSearchFilter,
        force_world_evidence: bool,
    ) -> Vec<Option<SessionTurnSlot>> {
        if sid.is_empty()
            || filter.excludes_session(Some(sid))
            || self.db.private_session(owner_id, sid).unwrap_or(false)
        {
            return Vec::new();
        }
        let now_iso = Utc::now().to_rfc3339();
        let sup_terms = self.active_suppression_terms(owner_id).unwrap_or_default();
        self.db
            .with_conn(|conn| {
                let deny = crate::cloud_privacy::CloudDenySet::load_for_tier(conn, owner_id, tier)?;
                if deny.session_is_denied(sid) {
                    return Ok(Vec::new());
                }
                if !force_world_evidence {
                    let mut stmt = conn.prepare(
                        "SELECT id, topic, user_quote, assistant_outcome, occurred_at, created_at,
                                event_id, message_id, private
                         FROM episodes WHERE owner_id=?1 AND session_id=?2
                         ORDER BY rowid ASC LIMIT 200",
                    )?;
                    let rows = stmt.query_map(params![owner_id, sid], |r| {
                        Ok((
                            r.get::<_, String>(0)?, r.get::<_, String>(1)?, r.get::<_, String>(2)?,
                            r.get::<_, String>(3)?, r.get::<_, String>(4)?, r.get::<_, String>(5)?,
                            r.get::<_, Option<String>>(6)?, r.get::<_, Option<String>>(7)?,
                            r.get::<_, i64>(8)?,
                        ))
                    })?;
                    let mut slots = Vec::new();
                    for (idx, (id, topic, mut uq, mut ao, occ, created, ev_id, msg_id, priv_flag)) in
                        rows.flatten().enumerate()
                    {
                        if priv_flag != 0
                            || crate::suppression::is_forget_request_text(&uq)
                            || !filter.matches_timestamp_pair(Some(&occ), Some(&created))
                            || deny.id_is_denied(owner_id, &id)
                            || deny.text_is_denied(&uq)
                            || ev_id.as_deref().is_some_and(|e| deny.id_is_denied(owner_id, e) || deny.text_is_denied(e))
                            || msg_id.as_deref().is_some_and(|m| deny.id_is_denied(owner_id, m) || deny.text_is_denied(m))
                            || (tier == ModelTier::Cloud && weft_core::is_secret_memory_text(&uq))
                        {
                            slots.push(None);
                            continue;
                        }
                        if !ao.is_empty()
                            && (deny.text_is_denied(&ao)
                                || (tier == ModelTier::Cloud && weft_core::is_secret_memory_text(&ao)))
                        {
                            ao.clear();
                        }
                        if !sup_terms.is_empty() {
                            let Some(red_u) = crate::suppression::redact_text_by_terms(&uq, &sup_terms) else {
                                slots.push(None);
                                continue;
                            };
                            uq = red_u;
                            ao = crate::suppression::redact_text_by_terms(&ao, &sup_terms).unwrap_or_default();
                        }
                        slots.push(Some(SessionTurnSlot {
                            source_id: id, turn_index: idx + 1, occurred_at: occ, topic,
                            user_quote: weft_core::truncate_chars(&uq, 4_000),
                            assistant_outcome: weft_core::truncate_chars(&ao, 4_000),
                        }));
                    }
                    if !slots.is_empty() {
                        return Ok(slots);
                    }
                }

                let mut estmt = conn.prepare(
                    "SELECT id FROM world_evidence WHERE owner_id=?1 AND session_id=?2 ORDER BY rowid ASC LIMIT 200",
                )?;
                let ev_ids: Vec<String> = estmt
                    .query_map(params![owner_id, sid], |r| r.get::<_, String>(0))?
                    .flatten()
                    .collect();
                let mut slots = Vec::with_capacity(ev_ids.len());
                for (idx, eid) in ev_ids.into_iter().enumerate() {
                    let cur_ok = all_evidence_current(
                        conn, owner_id, std::slice::from_ref(&eid), CurrentnessSurface::Recall, tier, &now_iso,
                    ).unwrap_or(false);
                    if !cur_ok { slots.push(None); continue; }
                    let Ok(mut ev) = crate::world_query::load_evidence_row(conn, owner_id, &eid) else {
                        slots.push(None); continue;
                    };
                    if ev.deleted_at.is_some()
                        || crate::suppression::is_forget_request_text(&ev.raw_content)
                        || deny.blocks_evidence(owner_id, &ev)
                        || !filter.matches_timestamp_pair(Some(&ev.occurred_at), Some(&ev.recorded_at))
                    {
                        slots.push(None); continue;
                    }
                    if tier == ModelTier::Cloud { deny.sanitize_evidence_for_cloud(&mut ev); }
                    let raw = if !sup_terms.is_empty() {
                        match crate::suppression::redact_text_by_terms(&ev.raw_content, &sup_terms) {
                            Some(r) => r,
                            None => { slots.push(None); continue; }
                        }
                    } else { ev.raw_content };
                    slots.push(Some(SessionTurnSlot {
                        source_id: ev.id, turn_index: idx + 1, occurred_at: ev.occurred_at,
                        topic: "对话记录".into(),
                        user_quote: weft_core::truncate_chars(&raw, 4_000),
                        assistant_outcome: String::new(),
                    }));
                }
                Ok(slots)
            })
            .unwrap_or_default()
    }
}

fn map_hits_to_slots<'a>(
    slots: &[Option<SessionTurnSlot>],
    hits: &'a [RecalledEvidenceTurn],
    raw_users_by_id: &HashMap<String, String>,
) -> Vec<(usize, &'a RecalledEvidenceTurn)> {
    let mut out = Vec::new();
    for hit in hits {
        if let Some(pos) = slots
            .iter()
            .position(|s| s.as_ref().is_some_and(|sl| sl.source_id == hit.id))
        {
            out.push((pos, hit));
            continue;
        }
        let needle = raw_users_by_id
            .get(&hit.id)
            .map(String::as_str)
            .unwrap_or(hit.user_excerpt.as_str());
        let needle_sig = quote_sig(needle);
        if !needle_sig.is_empty() {
            if let Some(pos) = slots.iter().position(|s| {
                s.as_ref()
                    .is_some_and(|sl| quote_sig(&sl.user_quote) == needle_sig)
            }) {
                out.push((pos, hit));
                continue;
            }
        }
        let mut best: Option<(f64, usize)> = None;
        for (i, s) in slots.iter().enumerate() {
            let Some(sl) = s else { continue };
            let ov = content_overlap_ratio(&sl.user_quote, needle);
            if ov >= 0.62 && best.is_none_or(|(b, _)| ov > b) {
                best = Some((ov, i));
            }
        }
        if let Some((_, pos)) = best {
            out.push((pos, hit));
        }
    }
    out
}

fn compact_window_to_fit(mut turn: RecalledEvidenceTurn, max_chars: usize) -> RecalledEvidenceTurn {
    // Prefer retaining hit turns first if budget is tight.
    if turn.render_line().chars().count() <= max_chars {
        return turn;
    }
    let hit_only: Vec<ExpandedContextTurn> = turn
        .context_turns
        .iter()
        .filter(|t| t.is_hit)
        .cloned()
        .collect();
    if !hit_only.is_empty() {
        let t_start = hit_only.first().map(|t| t.turn_index).unwrap_or(1);
        let t_end = hit_only.last().map(|t| t.turn_index).unwrap_or(t_start);
        turn.turn_range = Some((t_start, t_end));
        turn.context_turns = hit_only;
    }
    if turn.render_line().chars().count() > max_chars {
        for ct in &mut turn.context_turns {
            ct.user_text = weft_core::truncate_chars(&ct.user_text, 160);
            ct.assistant_text = weft_core::truncate_chars(&ct.assistant_text, 100);
        }
    }
    turn
}
