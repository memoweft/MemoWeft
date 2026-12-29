//! Episode history listing and hybrid (ONNX + FTS5 + lexical + concept) search with
//! pre-Top-K session exclusion and inclusive recorded-date filtering (`CompiledSearchFilter`).

use chrono::Utc;
use rusqlite::params;
use std::collections::{HashMap, HashSet};
use weft_core::MemoryItem;

use crate::search::score_text_match;
use crate::search_options::CompiledSearchFilter;
use crate::{vectors, MemoryError, MemoryService, ModelTier};

impl MemoryService {
    pub fn list_episodes(
        &self,
        owner_id: &str,
        limit: usize,
    ) -> Result<Vec<MemoryItem>, MemoryError> {
        self.list_episodes_with_tier(owner_id, limit, ModelTier::Local)
    }

    pub fn list_episodes_with_tier(
        &self,
        owner_id: &str,
        limit: usize,
        tier: ModelTier,
    ) -> Result<Vec<MemoryItem>, MemoryError> {
        self.list_episodes_with_filter(owner_id, limit, tier, &CompiledSearchFilter::default())
    }

    pub(crate) fn list_episodes_with_filter(
        &self,
        owner_id: &str,
        limit: usize,
        tier: ModelTier,
        filter: &CompiledSearchFilter,
    ) -> Result<Vec<MemoryItem>, MemoryError> {
        if limit == 0 {
            return Ok(Vec::new());
        }
        let now_ms = Utc::now().timestamp_millis();
        let sup_terms = self.active_suppression_terms(owner_id).unwrap_or_default();
        self.db
            .with_conn(|conn| {
                let deny_set =
                    crate::cloud_privacy::CloudDenySet::load_for_tier(conn, owner_id, tier)?;
                let mut stmt = conn.prepare(
                    "SELECT * FROM episodes WHERE owner_id = ?1 AND private=0 ORDER BY occurred_at DESC",
                )?;
                let rows = stmt.query_map(params![owner_id], |r| {
                    Self::filter_episode_row(r, owner_id, now_ms, &sup_terms, Some(&deny_set))
                })?;
                let mut out = Vec::new();
                for r in rows {
                    if let Some(ep) = r? {
                        if !filter.allows_record(
                            ep.source.session_id.as_deref(),
                            Some(&ep.occurred_at),
                            Some(&ep.created_at),
                        ) {
                            continue;
                        }
                        out.push(ep);
                        if out.len() >= limit {
                            break;
                        }
                    }
                }
                Ok(out)
            })
            .map_err(Into::into)
    }

    pub fn search_history(
        &self,
        owner_id: &str,
        query: &str,
        limit: usize,
    ) -> Result<Vec<MemoryItem>, MemoryError> {
        self.search_history_with_tier(owner_id, query, limit, ModelTier::Local)
    }

    pub fn search_history_with_tier(
        &self,
        owner_id: &str,
        query: &str,
        limit: usize,
        tier: ModelTier,
    ) -> Result<Vec<MemoryItem>, MemoryError> {
        self.search_history_with_filter(
            owner_id,
            query,
            limit,
            tier,
            &CompiledSearchFilter::default(),
        )
    }

    pub(crate) fn search_history_with_filter(
        &self,
        owner_id: &str,
        query: &str,
        limit: usize,
        tier: ModelTier,
        filter: &CompiledSearchFilter,
    ) -> Result<Vec<MemoryItem>, MemoryError> {
        let q = query.trim().to_lowercase();
        if q.is_empty()
            || matches!(
                q.as_str(),
                "我之前说过什么" | "之前说过什么" | "最近聊了什么" | "对话历史"
            )
        {
            return self.list_episodes_with_filter(owner_id, limit, tier, filter);
        }

        let now_ms = Utc::now().timestamp_millis();
        let sup_terms = self.active_suppression_terms(owner_id).unwrap_or_default();
        let encoder = self.semantic_encoder();
        let ep_min = encoder
            .as_ref()
            .map(|e| e.spec().episode_min_score)
            .unwrap_or(1.0);
        let fts_limit: i64 = if filter.is_unfiltered() { 60 } else { 320 };

        // Collect candidate IDs across ALL episodes (zero 200-row ceiling!):
        // 1. Neural ONNX cosine over ALL indexed `semantic_vectors(kind='episode')`
        // 2. FTS5 `episodes_fts`
        // 3. Recent 200 eligible episodes + hash/concept vectors fallback
        let (onnx_scores, hash_scores, fts_ids) = self.db.with_conn(|conn| {
            let onnx_map = if let Some(ref enc) = encoder {
                let mut kinds = HashSet::new();
                kinds.insert("episode");
                crate::semantic_index::score_semantic_vectors(
                    conn,
                    owner_id,
                    &q,
                    enc,
                    Some(&kinds),
                    ep_min,
                )
                .unwrap_or_default()
            } else {
                HashMap::new()
            };
            let hash_map = if encoder.is_none() {
                let _ = vectors::backfill_missing_vectors(conn, owner_id);
                vectors::semantic_scores_for_owner(conn, owner_id, &q)
            } else {
                HashMap::new()
            };
            let safe_fts = q
                .replace('"', "")
                .split_whitespace()
                .filter(|w| !w.is_empty())
                .map(|w| format!("\"{w}\""))
                .collect::<Vec<_>>()
                .join(" OR ");
            let mut fts = Vec::new();
            if !safe_fts.is_empty() {
                if let Ok(mut stmt) = conn.prepare(
                    "SELECT id FROM episodes_fts WHERE owner_id=?1 AND episodes_fts MATCH ?2 ORDER BY bm25(episodes_fts) LIMIT ?3",
                ) {
                    if let Ok(rows) = stmt.query_map(
                        params![owner_id, safe_fts, fts_limit],
                        |r| r.get::<_, String>(0),
                    ) {
                        for id in rows.flatten() {
                            fts.push(id);
                        }
                    }
                }
            }
            Ok((onnx_map, hash_map, fts))
        })?;

        let mut candidate_map: HashMap<String, MemoryItem> = HashMap::new();
        for ep in self.list_episodes_with_filter(owner_id, 200, tier, filter)? {
            candidate_map.insert(ep.id.clone(), ep);
        }

        // Hydrate older eligible episodes surfaced by FTS5 or ONNX semantic search.
        // Filter BEFORE capping hydrated counts so excluded sessions / out-of-range dates
        // NEVER consume Top-K slots!
        let mut onnx_top: Vec<(f32, String)> = onnx_scores
            .iter()
            .filter_map(|((k, id), &sc)| (k == "episode").then_some((sc, id.clone())))
            .collect();
        onnx_top.sort_by(|a, b| b.0.total_cmp(&a.0));

        if !fts_ids.is_empty() || !onnx_top.is_empty() {
            let hydrated: Vec<MemoryItem> = self.db.with_conn(|conn| {
                let deny_set =
                    crate::cloud_privacy::CloudDenySet::load_for_tier(conn, owner_id, tier)?;
                let mut stmt = conn
                    .prepare("SELECT * FROM episodes WHERE owner_id=?1 AND id=?2 AND private=0")?;
                let mut out = Vec::new();
                let mut seen_extra = HashSet::new();

                let mut fts_added = 0usize;
                for id in &fts_ids {
                    if candidate_map.contains_key(id) || !seen_extra.insert(id.clone()) {
                        continue;
                    }
                    if let Ok(Some(ep)) = stmt.query_row(params![owner_id, id], |r| {
                        Self::filter_episode_row(r, owner_id, now_ms, &sup_terms, Some(&deny_set))
                    }) {
                        if filter.allows_record(
                            ep.source.session_id.as_deref(),
                            Some(&ep.occurred_at),
                            Some(&ep.created_at),
                        ) {
                            out.push(ep);
                            fts_added += 1;
                            if fts_added >= 60 {
                                break;
                            }
                        }
                    }
                }

                let mut onnx_added = 0usize;
                for (_, id) in &onnx_top {
                    if candidate_map.contains_key(id) || !seen_extra.insert(id.clone()) {
                        continue;
                    }
                    if let Ok(Some(ep)) = stmt.query_row(params![owner_id, id], |r| {
                        Self::filter_episode_row(r, owner_id, now_ms, &sup_terms, Some(&deny_set))
                    }) {
                        if filter.allows_record(
                            ep.source.session_id.as_deref(),
                            Some(&ep.occurred_at),
                            Some(&ep.created_at),
                        ) {
                            out.push(ep);
                            onnx_added += 1;
                            if onnx_added >= 40 {
                                break;
                            }
                        }
                    }
                }
                Ok(out)
            })?;
            for ep in hydrated {
                candidate_map.insert(ep.id.clone(), ep);
            }
        }

        let q_concepts = vectors::matched_concept_tags(&q);
        let mut ranked: Vec<(f64, MemoryItem)> = candidate_map
            .into_values()
            .filter(|ep| {
                filter.allows_record(
                    ep.source.session_id.as_deref(),
                    Some(&ep.occurred_at),
                    Some(&ep.created_at),
                )
            })
            .filter_map(|ep| {
                let hay = format!(
                    "{} {} {} {}",
                    ep.topic, ep.text, ep.user_quote, ep.assistant_outcome
                )
                .to_lowercase();
                let lex = score_text_match(&hay, &q) as f64;
                let onnx = onnx_scores
                    .get(&("episode".to_string(), ep.id.clone()))
                    .copied()
                    .unwrap_or(0.0);
                let onnx_hit = onnx >= ep_min;
                let sem = hash_scores
                    .get(&("episode".to_string(), ep.id.clone()))
                    .copied()
                    .unwrap_or(0.0) as f64;
                let concept_hits = if q_concepts.is_empty() {
                    0
                } else {
                    q_concepts
                        .intersection(&vectors::matched_concept_tags(&hay))
                        .count()
                };
                if lex <= 0.0 && concept_hits == 0 && sem < 0.24 && !onnx_hit {
                    None
                } else {
                    let onnx_bonus = encoder
                        .as_ref()
                        .map(|e| e.spec().ranking_bonus(onnx, ep_min))
                        .unwrap_or(0.0);
                    let hash_bonus = if onnx_hit { 0.0 } else { sem * 16.0 };
                    Some((
                        lex + (concept_hits as f64) * 6.5 + hash_bonus + onnx_bonus,
                        ep,
                    ))
                }
            })
            .collect();
        ranked.sort_by(|a, b| {
            b.0.total_cmp(&a.0)
                .then_with(|| b.1.occurred_at.cmp(&a.1.occurred_at))
        });
        Ok(ranked.into_iter().take(limit).map(|(_, ep)| ep).collect())
    }
}
