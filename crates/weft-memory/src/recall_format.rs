//! Memoweft 3.x structured `RecallPacket` assembly and prompt recall delegation:
//! 1. Synthesized World cognitions/events/history/relationships/commitments/durable memories.
//! 2. MMR-diversified multi-evidence pool across `world_evidence` + `episodes` with 2-pass
//!    session-breadth reservation (`recall_evidence.rs`).
//! 3. Dynamic 60% Evidence / 30% Structured / 10% Flex budget with mutual borrowing on both
//!    item count and character count.
//! 4. Tier-1 chronological ordering (`occurred_at ASC`), immediate-neighbor continuity sidecar,
//!    matched-session summaries, and Ebbinghaus/Hebbian recall reinforcement.

use std::collections::{HashMap, HashSet};
use std::time::Instant;
use weft_core::MemoryItem;

use crate::recall_evidence::{
    collect_adjacent_turns, quote_sig, select_breadth_first_evidence, DatedEvidenceCandidate,
};
use crate::recall_packet::{
    historical_tag_for, RecallBudgetStats, RecallPacket, RecalledCognitionEntry,
    RecalledCommitmentEntry, RecalledEventEntry, RecalledHistoricalEntry, RecalledMemoryEntry,
    RecalledRelationshipEntry, RECALL_PACKET_SCHEMA_VERSION,
};
use crate::search::is_broad_self_recall_query;
use crate::search_options::{CompiledSearchFilter, MemorySearchOptions};
use crate::session_channel::summarize_matched_sessions;
use crate::world_recall_rank::{date_prefix, extract_query_excerpt};
use crate::world_types::{WorldCognition, WorldEvent, WorldRecallBundle};
use crate::{MemoryError, MemoryService, ModelTier};

pub(crate) const PROMPT_RECALL_CHAR_BUDGET: usize = 7_600;

enum StructuredItem {
    Cognition(RecalledCognitionEntry),
    Event(RecalledEventEntry),
    Historical(RecalledHistoricalEntry),
    Relationship(RecalledRelationshipEntry),
    Commitment(RecalledCommitmentEntry),
    Memory(RecalledMemoryEntry),
}

impl StructuredItem {
    fn render_line(&self) -> String {
        match self {
            Self::Cognition(c) => c.render_line(),
            Self::Event(e) => e.render_line(),
            Self::Historical(h) => h.render_line(),
            Self::Relationship(r) => r.render_line(),
            Self::Commitment(c) => c.render_line(),
            Self::Memory(m) => m.render_line(),
        }
    }
}

struct StructuredCandidate {
    dedupe_key: String,
    line_chars: usize,
    item: StructuredItem,
    cog_id: Option<String>,
    mem_key: Option<(String, String)>,
}

fn try_reserve_slot(
    seen: &mut HashSet<String>,
    emitted_items: &mut usize,
    chars_used: &mut usize,
    max_items: usize,
    char_budget: usize,
    dedupe_key: String,
    line_chars: usize,
) -> bool {
    if *emitted_items >= max_items
        || (*chars_used + line_chars > char_budget && *emitted_items > 0)
    {
        return false;
    }
    if seen.insert(dedupe_key) {
        *chars_used += line_chars;
        *emitted_items += 1;
        return true;
    }
    false
}

fn build_cognition_entry(cog: &WorldCognition, query: &str) -> RecalledCognitionEntry {
    RecalledCognitionEntry {
        id: cog.id.clone(),
        target_kind: cog.target_kind.clone(),
        target_id: cog.target_id.clone(),
        target_name: cog.target_name.clone(),
        content_type: cog.content_type.clone(),
        maturity: cog.maturity,
        scope: cog.scope.clone(),
        valid_at: cog.valid_at.clone().or_else(|| (!cog.created_at.is_empty()).then(|| cog.created_at.clone())),
        content: cog.content.clone(),
        evidence_quote: cog.evidence_quotes.first().map(|q| extract_query_excerpt(q, query, 110)),
        prompt_tag: cog.maturity.prompt_tag(&cog.content_type).to_string(),
        confidence: cog.confidence,
        cred_status: cog.cred_status.clone(),
    }
}

fn build_event_entry(ev: &WorldEvent) -> RecalledEventEntry {
    let occurred_at = if !date_prefix(ev.occurred_at.as_deref()).is_empty() {
        ev.occurred_at.clone()
    } else if !ev.time_expression.as_deref().unwrap_or("").trim().is_empty() {
        None
    } else {
        (!ev.created_at.is_empty()).then(|| ev.created_at.clone())
    };
    RecalledEventEntry {
        id: ev.id.clone(),
        event_type: ev.event_type.clone(),
        occurred_at,
        time_expression: ev.time_expression.clone(),
        content: ev.content.clone(),
    }
}

fn build_historical_entry(hist: &WorldCognition) -> RecalledHistoricalEntry {
    RecalledHistoricalEntry {
        id: hist.id.clone(),
        status: hist.status.clone(),
        content_type: hist.content_type.clone(),
        target_name: hist.target_name.clone(),
        valid_at: hist.valid_at.clone().or_else(|| (!hist.created_at.is_empty()).then(|| hist.created_at.clone())),
        content: hist.content.clone(),
        tag: historical_tag_for(&hist.status, &hist.content_type),
    }
}

fn collect_structured_candidates(
    world: &WorldRecallBundle,
    items: &[MemoryItem],
    query: &str,
) -> Vec<StructuredCandidate> {
    let mut out = Vec::new();
    let mut st_seen = HashSet::new();
    let mut push = |key: String, item: StructuredItem, cog_id: Option<String>, mem_key: Option<(String, String)>| {
        if st_seen.insert(key.clone()) {
            let line_chars = item.render_line().chars().count();
            out.push(StructuredCandidate { dedupe_key: key, line_chars, item, cog_id, mem_key });
        }
    };
    for cog in world.current_cognitions.iter().take(4) {
        push(cog.content.to_lowercase(), StructuredItem::Cognition(build_cognition_entry(cog, query)), Some(cog.id.clone()), None);
    }
    for ev in world.events.iter().take(2) {
        push(ev.content.to_lowercase(), StructuredItem::Event(build_event_entry(ev)), None, None);
    }
    for hist in world.historical_cognitions.iter().take(2) {
        let entry = build_historical_entry(hist);
        let key = entry.render_line().to_lowercase();
        push(key, StructuredItem::Historical(entry), None, None);
    }
    for cog in world.current_cognitions.iter().skip(4).take(4) {
        push(cog.content.to_lowercase(), StructuredItem::Cognition(build_cognition_entry(cog, query)), Some(cog.id.clone()), None);
    }
    for ev in world.events.iter().skip(2).take(2) {
        push(ev.content.to_lowercase(), StructuredItem::Event(build_event_entry(ev)), None, None);
    }
    for rel in world.relationships.iter().take(4) {
        push(
            rel.content.to_lowercase(),
            StructuredItem::Relationship(RecalledRelationshipEntry {
                source_name: rel.source_name.clone(),
                relation_type: rel.relation_type.clone(),
                target_name: rel.target_name.clone(),
                content: rel.content.clone(),
            }),
            None,
            None,
        );
    }
    for cmt in world.commitments.iter().take(2) {
        push(
            cmt.content.to_lowercase(),
            StructuredItem::Commitment(RecalledCommitmentEntry { kind: cmt.kind.clone(), content: cmt.content.clone() }),
            None,
            None,
        );
    }
    for item in items.iter().filter(|it| it.kind != "episode") {
        push(
            format!("{}:{}", item.kind, item.id),
            StructuredItem::Memory(RecalledMemoryEntry {
                id: item.id.clone(),
                kind: item.kind.clone(),
                topic: item.topic.clone(),
                pinned: item.pinned,
                occurred_at: item.occurred_at.clone(),
                text: item.text.clone(),
            }),
            None,
            Some((item.kind.clone(), item.id.clone())),
        );
    }
    out
}

fn allocate_60_30_10_budget(
    st_cands: Vec<StructuredCandidate>,
    ev_primary: Vec<DatedEvidenceCandidate>,
    max_items: usize,
    char_budget: usize,
) -> (Vec<StructuredCandidate>, Vec<DatedEvidenceCandidate>) {
    let ev_floor_items = ((max_items as f64) * 0.60).round() as usize;
    let ev_floor_chars = (char_budget * 60) / 100;
    let st_floor_items = ((max_items as f64) * 0.30).round() as usize;
    let st_floor_chars = (char_budget * 30) / 100;

    let mut kept_st = Vec::new();
    let mut rest_st = Vec::new();
    let mut st_chars = 0usize;
    for cand in st_cands {
        if kept_st.len() < st_floor_items && (st_chars + cand.line_chars <= st_floor_chars || kept_st.is_empty()) {
            st_chars += cand.line_chars;
            kept_st.push(cand);
        } else {
            rest_st.push(cand);
        }
    }

    let mut kept_ev = Vec::new();
    let mut rest_ev = Vec::new();
    let mut ev_chars = 0usize;
    for cand in ev_primary {
        if kept_ev.len() < ev_floor_items && (ev_chars + cand.line_chars <= ev_floor_chars || kept_ev.is_empty()) {
            ev_chars += cand.line_chars;
            kept_ev.push(cand);
        } else {
            rest_ev.push(cand);
        }
    }

    let mut total_items = kept_st.len() + kept_ev.len();
    let mut total_chars = st_chars + ev_chars;
    let mut st_iter = rest_st.into_iter().peekable();
    let mut ev_iter = rest_ev.into_iter().peekable();
    let mut prefer_ev = true;
    while total_items < max_items && (ev_iter.peek().is_some() || st_iter.peek().is_some()) {
        let take_ev = match (ev_iter.peek().is_some(), st_iter.peek().is_some()) {
            (true, false) => true,
            (false, true) => false,
            (true, true) => prefer_ev,
            (false, false) => break,
        };
        if take_ev {
            if let Some(c) = ev_iter.next() {
                if total_chars + c.line_chars <= char_budget || total_items == 0 {
                    total_chars += c.line_chars;
                    total_items += 1;
                    kept_ev.push(c);
                }
            }
        } else if let Some(c) = st_iter.next() {
            if total_chars + c.line_chars <= char_budget || total_items == 0 {
                total_chars += c.line_chars;
                total_items += 1;
                kept_st.push(c);
            }
        }
        prefer_ev = !prefer_ev;
    }
    (kept_st, kept_ev)
}

impl MemoryService {
    /// Build a versioned, structured `RecallPacket` (`schema_version = 3`) executing full
    /// hybrid ranking, 60/30/10 dynamic budget allocation with mutual borrowing, 2-pass
    /// session-breadth reservation, Tier-1 chronological ordering, adjacent context sidecar,
    /// matched-session summaries, and Ebbinghaus/Hebbian recall reinforcement.
    pub fn build_recall_packet_with_tier(
        &self,
        owner_id: &str,
        query: &str,
        limit: usize,
        tier: ModelTier,
    ) -> Result<RecallPacket, MemoryError> {
        self.build_recall_packet_with_options(
            owner_id,
            query,
            limit,
            tier,
            &MemorySearchOptions::for_initial_recall(),
        )
    }

    /// Build a versioned `RecallPacket` (`schema_version = 3`) honoring pre-Top-K
    /// `exclude_session_ids`, inclusive `after`/`before` recorded-date bounds, and
    /// optional `±context_turns` chronological expansion (default `0` keeps initial auto-recall
    /// breadth-safe within 7,600 chars).
    pub fn build_recall_packet_with_options(
        &self,
        owner_id: &str,
        query: &str,
        limit: usize,
        tier: ModelTier,
        options: &MemorySearchOptions,
    ) -> Result<RecallPacket, MemoryError> {
        let started = Instant::now();
        let max_items = limit.max(14);
        let filter = CompiledSearchFilter::compile(options);
        let broad = is_broad_self_recall_query(query.trim());
        let mut world = self
            .query_visible_world_bundle_with_filter(
                owner_id,
                if broad { "" } else { query },
                tier,
                max_items,
                &filter,
            )
            .unwrap_or_default();
        self.rank_and_expand_world_bundle(
            owner_id,
            query,
            tier,
            broad,
            max_items,
            &filter,
            &mut world,
        );

        let q_low = query.trim().to_lowercase();
        let items =
            self.recall_for_turn_with_filter(owner_id, query, max_items.max(18), tier, &filter)?;
        let mut ep_by_sig: HashMap<String, &MemoryItem> = HashMap::new();
        let mut episode_items = Vec::new();
        let mut seen_ep_ids = HashSet::new();
        for item in &items {
            if item.kind == "episode" {
                seen_ep_ids.insert(item.id.clone());
                episode_items.push(item.clone());
                let s = quote_sig(&item.user_quote);
                if !s.is_empty() {
                    ep_by_sig.entry(s).or_insert(item);
                }
            }
        }
        // Guarantee matched sessions include episode hits even when durable memories fill `items`.
        if episode_items.len() < max_items.max(16) && (!q_low.is_empty() || filter.has_date_bounds())
        {
            for ep in self
                .search_history_with_filter(owner_id, query, max_items.max(16), tier, &filter)
                .unwrap_or_default()
            {
                if seen_ep_ids.insert(ep.id.clone()) {
                    episode_items.push(ep);
                }
            }
        }

        let base_char_budget = filter.char_budget.unwrap_or(PROMPT_RECALL_CHAR_BUDGET);
        let st_cands = collect_structured_candidates(&world, &items, query);
        let mut seen_sigs = HashSet::new();
        let ev_primary = select_breadth_first_evidence(
            query, &q_low, &world.evidence_quotes, &items, &ep_by_sig, &mut seen_sigs,
        );
        let (kept_st, mut kept_ev) =
            allocate_60_30_10_budget(st_cands, ev_primary, max_items, base_char_budget);

        let mut seen = HashSet::new();
        let mut emitted_items = 0usize;
        let mut chars_used = 0usize;
        let (mut structured_items, mut structured_chars) = (0usize, 0usize);
        let (mut evidence_items, mut evidence_chars) = (0usize, 0usize);
        let mut adjacent_items = 0usize;
        let (mut recalled_cog_ids, mut recalled_mem_keys) = (Vec::new(), Vec::new());

        let (mut cognitions, mut events, mut historical) = (Vec::new(), Vec::new(), Vec::new());
        let (mut relationships, mut commitments, mut durable_memories) = (Vec::new(), Vec::new(), Vec::new());
        let (mut evidence_turns, mut adjacent_context) = (Vec::new(), Vec::new());

        for cand in kept_st {
            if try_reserve_slot(&mut seen, &mut emitted_items, &mut chars_used, max_items, base_char_budget, cand.dedupe_key, cand.line_chars) {
                structured_items += 1;
                structured_chars += cand.line_chars;
                if let Some(cid) = cand.cog_id { recalled_cog_ids.push(cid); }
                if let Some(mk) = cand.mem_key { recalled_mem_keys.push(mk); }
                match cand.item {
                    StructuredItem::Cognition(c) => cognitions.push(c),
                    StructuredItem::Event(e) => events.push(e),
                    StructuredItem::Historical(h) => historical.push(h),
                    StructuredItem::Relationship(r) => relationships.push(r),
                    StructuredItem::Commitment(c) => commitments.push(c),
                    StructuredItem::Memory(m) => durable_memories.push(m),
                }
            }
        }

        kept_ev.sort_by_key(|k| k.rank_idx);
        let tier1_len = kept_ev.len().min(4);
        kept_ev[..tier1_len].sort_by(|a, b| {
            a.sort_ts
                .cmp(&b.sort_ts)
                .then_with(|| a.session_id.cmp(&b.session_id))
                .then_with(|| a.rank_idx.cmp(&b.rank_idx))
        });
        let raw_kept_users: Vec<String> = kept_ev.iter().map(|k| k.raw_user.clone()).collect();
        let mut raw_users_by_id: HashMap<String, String> = HashMap::new();
        for (idx, mut cand) in kept_ev.into_iter().enumerate() {
            cand.turn.is_tier1_chronological = idx < tier1_len;
            if try_reserve_slot(&mut seen, &mut emitted_items, &mut chars_used, max_items, base_char_budget, cand.dedupe_key, cand.line_chars) {
                evidence_items += 1;
                evidence_chars += cand.line_chars;
                raw_users_by_id.insert(cand.turn.id.clone(), cand.raw_user);
                evidence_turns.push(cand.turn);
            }
        }

        if filter.context_turns == 0 {
            for (dedupe_key, line_chars, turn) in collect_adjacent_turns(
                self, owner_id, query, tier, &world.evidence_quotes, &raw_kept_users, &filter, &mut seen_sigs,
            ) {
                if try_reserve_slot(&mut seen, &mut emitted_items, &mut chars_used, max_items, base_char_budget, dedupe_key, line_chars) {
                    adjacent_items += 1;
                    adjacent_context.push(turn);
                }
            }
        }

        let matched_sessions = summarize_matched_sessions(query, &episode_items, &world.evidence_quotes);
        let _ = self.reinforce_recalled_items(owner_id, &recalled_mem_keys, &recalled_cog_ids);

        let mut packet = RecallPacket {
            schema_version: RECALL_PACKET_SCHEMA_VERSION,
            query: query.trim().to_string(),
            elapsed_ms: 0.0,
            budget: RecallBudgetStats {
                max_items,
                char_budget: base_char_budget,
                structured_items,
                structured_chars,
                evidence_items,
                evidence_chars,
                adjacent_items,
            },
            cognitions,
            events,
            historical,
            relationships,
            commitments,
            durable_memories,
            evidence_turns,
            adjacent_context,
            matched_sessions,
        };
        if filter.context_turns > 0 {
            self.expand_packet_context_turns(
                owner_id,
                query,
                tier,
                &filter,
                &raw_users_by_id,
                &mut packet,
            );
        }
        packet.elapsed_ms = (started.elapsed().as_secs_f64() * 1000.0 * 100.0).round() / 100.0;
        Ok(packet)
    }

    /// Build dynamic-budget, fail-closed English-framed prompt recall lines by delegating
    /// cleanly to `build_recall_packet_with_tier(...).render_prompt_lines()`.
    pub fn recall_prompt_lines_with_tier(
        &self,
        owner_id: &str,
        query: &str,
        limit: usize,
        tier: ModelTier,
    ) -> Result<Vec<String>, MemoryError> {
        Ok(self
            .build_recall_packet_with_tier(owner_id, query, limit, tier)?
            .render_prompt_lines())
    }
}

#[cfg(test)]
#[path = "recall_format_tests.rs"]
mod tests;
