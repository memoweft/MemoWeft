//! Unified hybrid recall (FTS5 + local CPU ONNX neural cosine + 256-dim concept vectors
//! + World graph traversal + verbatim evidence quotes + agreements + recall reinforcement).

use chrono::Utc;
use rusqlite::params;
use std::collections::{HashMap, HashSet};
use weft_core::{is_secret_memory_text, MemoryItem};

use crate::search_options::CompiledSearchFilter;
use crate::world_recall_rank::lexical_relevance;
use crate::{vectors, MemoryError, MemoryService, ModelTier};

const FAST_CANDIDATE_THRESHOLD: i64 = 2_500;

impl MemoryService {
    pub fn search_memories(&self, owner_id: &str, query: &str, limit: usize) -> Result<Vec<MemoryItem>, MemoryError> {
        self.search_visible_with_tier(owner_id, query, limit, false, ModelTier::Local)
    }

    pub fn recall_memories(&self, owner_id: &str, query: &str, limit: usize) -> Result<Vec<MemoryItem>, MemoryError> {
        self.search_visible_with_tier(owner_id, query, limit, true, ModelTier::Local)
    }

    pub fn recall_memories_with_tier(
        &self, owner_id: &str, query: &str, limit: usize, tier: ModelTier,
    ) -> Result<Vec<MemoryItem>, MemoryError> {
        self.search_visible_with_tier(owner_id, query, limit, true, tier)
    }

    pub fn recall_for_turn(&self, owner_id: &str, query: &str, limit: usize) -> Result<Vec<MemoryItem>, MemoryError> {
        self.recall_for_turn_with_tier(owner_id, query, limit, ModelTier::Local)
    }

    pub fn recall_for_turn_with_tier(
        &self, owner_id: &str, query: &str, limit: usize, tier: ModelTier,
    ) -> Result<Vec<MemoryItem>, MemoryError> {
        self.recall_for_turn_with_filter(owner_id, query, limit, tier, &CompiledSearchFilter::default())
    }

    pub(crate) fn recall_for_turn_with_filter(
        &self, owner_id: &str, query: &str, limit: usize, tier: ModelTier,
        filter: &CompiledSearchFilter,
    ) -> Result<Vec<MemoryItem>, MemoryError> {
        let cap = limit.max(1);
        let trimmed = query.trim();
        let broad_self_recall = is_broad_self_recall_query(trimmed);
        let mut results = if broad_self_recall {
            self.search_visible_with_filter(owner_id, "", cap, true, tier, filter)?
        } else {
            self.search_visible_with_filter(owner_id, trimmed, cap, true, tier, filter)?
        };
        if results.len() < cap && (!trimmed.is_empty() || filter.has_date_bounds()) {
            let need = (cap - results.len()).min(12);
            let existing_texts: Vec<String> = results.iter().map(|m| m.text.to_lowercase()).collect();
            let ep_hits = self
                .search_history_with_filter(owner_id, trimmed, need + 6, tier, filter)
                .unwrap_or_default();
            for ep in ep_hits {
                let quote_low = ep.user_quote.to_lowercase();
                if existing_texts.iter().any(|t| t.contains(&quote_low) || quote_low.contains(t)) {
                    continue;
                }
                results.push(ep);
                if results.len() >= cap { break; }
            }
        }
        Ok(results)
    }

    fn search_visible_with_tier(
        &self, owner_id: &str, query: &str, limit: usize, recall: bool, tier: ModelTier,
    ) -> Result<Vec<MemoryItem>, MemoryError> {
        self.search_visible_with_filter(owner_id, query, limit, recall, tier, &CompiledSearchFilter::default())
    }

    fn search_visible_with_filter(
        &self, owner_id: &str, query: &str, limit: usize, recall: bool, tier: ModelTier,
        filter: &CompiledSearchFilter,
    ) -> Result<Vec<MemoryItem>, MemoryError> {
        let now_ms = Utc::now().timestamp_millis();
        let sup_terms = self.active_suppression_terms(owner_id).unwrap_or_default();
        let cloud_deny = if tier == ModelTier::Cloud {
            self.db
                .with_conn(|conn| Ok(crate::cloud_privacy::CloudDenySet::load(conn, owner_id)?))
                .ok()
        } else {
            None
        };
        let visible = |item: &MemoryItem| {
            if !item.allow_local_read { return false; }
            if filter.excludes_session(item.source.session_id.as_deref()) { return false; }
            if filter.has_session_exclusions()
                && item.source.session_id.is_none()
                && !item.source_conversation_ids.is_empty()
                && item.source_conversation_ids.iter().all(|s| filter.excludes_session(Some(s)))
            {
                return false;
            }
            if !filter.matches_timestamp_pair(Some(&item.occurred_at), Some(&item.created_at)) {
                return false;
            }
            if tier == ModelTier::Cloud
                && (!item.allow_cloud_read
                    || item.secret
                    || is_secret_memory_text(&item.text)
                    || cloud_deny.as_ref().is_some_and(|d| d.blocks_memory(owner_id, item)))
            {
                return false;
            }
            let suppressed = !sup_terms.is_empty()
                && crate::suppression::text_matches_terms(&format!("{} {}", item.topic, item.text), &sup_terms);
            !suppressed && (!recall || (!item.muted && !item.expired && !item.secret && !item.expires_at.as_deref()
                .and_then(|s| chrono::DateTime::parse_from_rfc3339(s).ok())
                .is_some_and(|date| date.timestamp_millis() <= now_ms)))
        };
        let trimmed = query.trim();
        if trimmed.is_empty() {
            let items = self.list_durable_items(owner_id, if recall { i64::MAX as usize } else { limit }, now_ms)?;
            return Ok(items
                .into_iter()
                .filter(visible)
                .take(limit)
                .map(|mut it| {
                    if let Some(d) = cloud_deny.as_ref() {
                        d.sanitize_memory_for_cloud(&mut it);
                    }
                    it
                })
                .collect());
        }

        let safe_fts = trimmed
            .replace('"', "")
            .split_whitespace()
            .filter(|w| !w.is_empty())
            .map(|w| format!("\"{w}\""))
            .collect::<Vec<_>>()
            .join(" OR ");
        let encoder = self.semantic_encoder();
        let search_min = encoder.as_ref().map(|e| e.spec().search_min_score).unwrap_or(1.0);

        let (total_durable, fts_ids, vec_scores, onnx_scores): (
            i64,
            Vec<(String, String)>,
            HashMap<(String, String), f32>,
            HashMap<(String, String), f32>,
        ) = self.db.with_conn(|conn| {
            let total_n: i64 = conn
                .query_row(
                    "SELECT COUNT(*) FROM memories WHERE owner_id=?1 AND kind != 'episode' AND status != 'deleted' AND expired=0",
                    params![owner_id],
                    |r| r.get(0),
                )
                .unwrap_or(0);
            let vec_map = if total_n <= FAST_CANDIDATE_THRESHOLD {
                let _ = vectors::backfill_missing_vectors(conn, owner_id);
                vectors::semantic_scores_for_owner(conn, owner_id, trimmed)
            } else {
                HashMap::new()
            };
            let onnx_map = if let Some(ref enc) = encoder {
                crate::semantic_index::score_semantic_vectors(conn, owner_id, trimmed, enc, None, search_min)
                    .unwrap_or_default()
            } else {
                HashMap::new()
            };
            let mut fts_out = Vec::new();
            if !safe_fts.is_empty() {
                let fts_cap = if !filter.is_unfiltered() {
                    (limit * 12).max(160)
                } else if total_n > FAST_CANDIDATE_THRESHOLD {
                    (limit * 6).max(80)
                } else {
                    (limit * 2).max(20)
                };
                if let Ok(mut stmt) = conn.prepare(
                    "SELECT kind, id FROM memories_fts WHERE owner_id = ?1 AND memories_fts MATCH ?2 ORDER BY bm25(memories_fts) LIMIT ?3",
                ) {
                    if let Ok(rows) = stmt.query_map(
                        params![owner_id, safe_fts, fts_cap as i64],
                        |r| Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?)),
                    ) {
                        for row in rows.flatten() { fts_out.push(row); }
                    }
                }
            }
            Ok((total_n, fts_out, vec_map, onnx_map))
        })?;

        let mut fts_rank: HashMap<(String, String), f64> = HashMap::new();
        for (idx, pair) in fts_ids.iter().enumerate() {
            fts_rank.entry(pair.clone()).or_insert(28.0 - (idx as f64 * 0.35).min(14.0));
        }

        // Candidate-first O(log N) hydration for large (10K / 100K+) vaults instead of loading all rows!
        let all: Vec<MemoryItem> = if total_durable <= FAST_CANDIDATE_THRESHOLD {
            self.list_durable_items(owner_id, i64::MAX as usize, now_ms)?
        } else {
            let mut cand_keys: Vec<(String, String)> = Vec::with_capacity(220);
            let mut seen_k: HashSet<(String, String)> = HashSet::new();
            for pair in &fts_ids {
                if seen_k.insert(pair.clone()) { cand_keys.push(pair.clone()); }
            }
            let mut onnx_top: Vec<(f32, String, String)> = onnx_scores
                .iter()
                .filter_map(|((k, id), &s)| (k != "episode" && !k.starts_with("world_") && k != "evidence").then_some((s, k.clone(), id.clone())))
                .collect();
            onnx_top.sort_by(|a, b| b.0.total_cmp(&a.0));
            for (_, k, id) in onnx_top.into_iter().take(40) {
                let pair = (k, id);
                if seen_k.insert(pair.clone()) { cand_keys.push(pair); }
            }
            self.db.with_conn(|conn| {
                let mut out = Vec::with_capacity(cand_keys.len() + 64);
                let mut st_pk = conn.prepare(
                    "SELECT * FROM memories WHERE owner_id=?1 AND kind=?2 AND id=?3 AND status != 'deleted' AND expired=0",
                )?;
                for (k, id) in &cand_keys {
                    if let Ok(item) = st_pk.query_row(params![owner_id, k, id], |r| Self::row_to_memory(r, now_ms)) {
                        out.push(item);
                    }
                }
                if recall {
                    let mut st_pin = conn.prepare(
                        "SELECT * FROM memories WHERE owner_id=?1 AND pinned=1 AND kind != 'episode' AND status != 'deleted' AND expired=0 ORDER BY updated_at DESC LIMIT 16",
                    )?;
                    for item in st_pin.query_map(params![owner_id], |r| Self::row_to_memory(r, now_ms))?.flatten() {
                        if seen_k.insert((item.kind.clone(), item.id.clone())) { out.push(item); }
                    }
                }
                if out.len() < limit * 2 {
                    let mut st_rec = conn.prepare(
                        "SELECT * FROM memories WHERE owner_id=?1 AND kind != 'episode' AND status != 'deleted' AND expired=0 ORDER BY updated_at DESC LIMIT 80",
                    )?;
                    for item in st_rec.query_map(params![owner_id], |r| Self::row_to_memory(r, now_ms))?.flatten() {
                        if seen_k.insert((item.kind.clone(), item.id.clone())) { out.push(item); }
                    }
                }
                Ok(out)
            })?
        };
        let q_lower = trimmed.to_lowercase();
        let q_concepts = vectors::matched_concept_tags(&q_lower);
        let mut scored: Vec<(f64, MemoryItem)> = all
            .into_iter()
            .filter(visible)
            .filter_map(|item| {
                let key = (item.kind.clone(), item.id.clone());
                let fts_bonus = fts_rank.get(&key).copied().unwrap_or(0.0);
                let hay = format!("{} {} {}", item.topic, item.text, item.tags.join(" ")).to_lowercase();
                let lex = score_text_match(&hay, &q_lower) as f64;
                let sem = vec_scores.get(&key).copied().unwrap_or(0.0) as f64;
                let onnx = onnx_scores.get(&key).copied().unwrap_or(0.0);
                let onnx_hit = onnx >= search_min;
                let concept_hits = if q_concepts.is_empty() {
                    0
                } else {
                    let h_concepts = vectors::matched_concept_tags(&hay);
                    q_concepts.intersection(&h_concepts).count()
                };
                if fts_bonus <= 0.0 && lex <= 0.0 && concept_hits == 0 && sem < 0.24 && !onnx_hit && !(recall && item.pinned) {
                    return None;
                }
                let onnx_bonus = encoder
                    .as_ref()
                    .map(|e| e.spec().ranking_bonus(onnx, search_min))
                    .unwrap_or(0.0);
                let hash_bonus = if onnx_hit { 0.0 } else { sem * 18.0 };
                let total = fts_bonus
                    + lex
                    + (concept_hits as f64) * 7.5
                    + hash_bonus
                    + onnx_bonus
                    + item.strength * 2.0
                    + if item.pinned { 2.5 } else { 0.0 };
                Some((total, item))
            })
            .collect();

        scored.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| b.1.strength.total_cmp(&a.1.strength)));
        Ok(scored
            .into_iter()
            .take(limit)
            .map(|(_, mut it)| {
                if let Some(d) = cloud_deny.as_ref() {
                    d.sanitize_memory_for_cloud(&mut it);
                }
                it
            })
            .collect())
    }
}

pub(crate) fn is_broad_self_recall_query(q: &str) -> bool {
    let low = q.to_lowercase();
    [
        "关于我", "你记得我什么", "你还记得我什么", "你对我了解", "我的记忆", "记住我哪些",
        "记得哪些关于我", "我的个人偏好", "我的偏好有哪些", "总结一下我",
        "what do you remember about me", "what do you know about me",
    ]
    .iter()
    .any(|p| low.contains(p))
}

pub(crate) fn score_text_match(hay: &str, q_lower: &str) -> u32 {
    lexical_relevance(hay, q_lower).round().max(0.0) as u32
}
