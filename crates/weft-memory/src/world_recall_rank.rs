//! Multilingual Hybrid Relevance Ranker, Query-Centered Excerptor, and 1-Hop Graph-Augmented
//! Recall (`memory_associations`) for M-Weft Living Memory 3.0.
//!
//! Strictly general-purpose (CJK + Latin/English): combines local CPU ONNX semantic cosine,
//! stopword-filtered lexical matching, and 5D association graph expansion while honoring
//! fail-closed `CurrentnessSurface`, `ModelTier` cloud privacy, and suppression tombstones.

use crate::search_options::CompiledSearchFilter;
use crate::world_currentness::all_evidence_current;
use crate::world_recall_hydrate::{
    load_entity_names_fast, load_visible_cognition_by_id, load_visible_event_by_id,
};
use crate::world_types::*;
use crate::MemoryService;
use chrono::Utc;
use rusqlite::params;
use std::collections::{HashMap, HashSet};

pub(crate) use crate::lexical::{
    content_overlap_ratio, date_prefix, extract_query_excerpt, lexical_relevance, QueryIdfProfile,
};

impl MemoryService {
    /// Hybrid ONNX + Lexical World Reranker & 1-Hop 5D Association Graph Expansion.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn rank_and_expand_world_bundle(
        &self,
        owner_id: &str,
        query: &str,
        tier: ModelTier,
        broad_recall: bool,
        cap: usize,
        filter: &CompiledSearchFilter,
        bundle: &mut WorldRecallBundle,
    ) {
        let q_low = query.trim().to_lowercase();
        let encoder = self.semantic_encoder();
        let world_min = encoder.as_ref().map(|e| e.spec().world_min_score).unwrap_or(1.0);
        let now = Utc::now().to_rfc3339();

        // 1. Single batched ONNX cosine scan across cognitions, events, relationships, and evidence
        let onnx_scores: HashMap<(String, String), f32> = if !q_low.is_empty() && !broad_recall {
            if let Some(ref enc) = encoder {
                let mut kinds = HashSet::new();
                kinds.insert("world_cognition");
                kinds.insert("world_event");
                kinds.insert("world_relationship");
                kinds.insert("evidence");
                self.db
                    .with_conn(|conn| {
                        Ok(crate::semantic_index::score_semantic_vectors(
                            conn, owner_id, &q_low, enc, Some(&kinds), (world_min - 0.02).max(0.30),
                        )
                        .unwrap_or_default())
                    })
                    .unwrap_or_default()
            } else {
                HashMap::new()
            }
        } else {
            HashMap::new()
        };

        // 2. Hydrate any high-scoring ONNX cognitions / events / evidence missed by recency slice
        if !onnx_scores.is_empty() {
            let _ = self.hydrate_onnx_world_hits(
                owner_id, tier, &now, &onnx_scores, world_min, filter, bundle,
            );
        }

        if q_low.is_empty() || broad_recall {
            return;
        }

        let onnx_bonus = |kind: &str, id: &str| -> f64 {
            let raw = onnx_scores.get(&(kind.to_string(), id.to_string())).copied().unwrap_or(0.0);
            if raw <= 0.0 {
                return 0.0;
            }
            encoder
                .as_ref()
                .map(|e| e.spec().ranking_bonus(raw, world_min) * 1.25)
                .unwrap_or(0.0)
        };

        // 3. Score, filter, and rank every section by Corpus-IDF + ONNX Relevance DESC
        let corpus_docs: Vec<String> = bundle
            .current_cognitions
            .iter()
            .map(|c| c.content.to_lowercase())
            .chain(bundle.evidence_quotes.iter().map(|e| e.raw_content.to_lowercase()))
            .collect();
        let idf = QueryIdfProfile::from_corpus(&q_low, corpus_docs.iter().map(String::as_str));

        let mut pinned_kept = 0usize;
        let mut ranked_cur: Vec<(f64, bool, WorldCognition)> = bundle
            .current_cognitions
            .drain(..)
            .filter_map(|c| {
                let hay = format!("{} {} {} {}", c.target_name, c.content, c.content_type, c.evidence_quotes.join(" ")).to_lowercase();
                let lex = idf.score(&hay);
                let sem = onnx_bonus("world_cognition", &c.id);
                let mut total = lex + sem;
                let passes = (lex >= 3.0 && total >= 3.5) || sem >= 4.8;
                if !passes {
                    if c.pinned && pinned_kept < 2 {
                        pinned_kept += 1;
                        total = 3.5;
                    } else {
                        return None;
                    }
                }
                let score = total + c.confidence * 0.6 + if c.pinned { 1.5 } else { 0.0 };
                Some((score, c.pinned, c))
            })
            .collect();
        ranked_cur.sort_by(|a, b| b.0.total_cmp(&a.0));
        bundle.current_cognitions = ranked_cur
            .into_iter()
            .take(cap)
            .map(|(_, _, c)| c)
            .collect();

        let mut ranked_hist: Vec<(f64, WorldCognition)> = bundle
            .historical_cognitions
            .drain(..)
            .filter_map(|c| {
                let hay = format!("{} {} {}", c.target_name, c.content, c.evidence_quotes.join(" ")).to_lowercase();
                let lex = idf.score(&hay);
                let sem = onnx_bonus("world_cognition", &c.id);
                let total = lex + sem;
                ((lex >= 3.0 && total >= 3.5) || sem >= 4.8).then_some((total, c))
            })
            .collect();
        ranked_hist.sort_by(|a, b| b.0.total_cmp(&a.0));
        bundle.historical_cognitions = ranked_hist.into_iter().take(cap.min(6)).map(|(_, c)| c).collect();

        let mut ranked_ev: Vec<(f64, WorldEvent)> = bundle
            .events
            .drain(..)
            .filter_map(|e| {
                let hay = format!("{} {} {} {}", e.event_type, e.content, e.participants.join(" "), e.objects.join(" ")).to_lowercase();
                let lex = idf.score(&hay);
                let sem = onnx_bonus("world_event", &e.id);
                let total = lex + sem;
                ((lex >= 3.0 && total >= 3.5) || sem >= 4.8).then_some((total, e))
            })
            .collect();
        ranked_ev.sort_by(|a, b| b.0.total_cmp(&a.0));
        bundle.events = ranked_ev.into_iter().take(cap.min(8)).map(|(_, e)| e).collect();

        let mut ranked_rel: Vec<(f64, WorldRelationship)> = bundle
            .relationships
            .drain(..)
            .filter_map(|r| {
                let hay = format!("{} {} {} {}", r.source_name, r.target_name, r.relation_type, r.content).to_lowercase();
                let lex = idf.score(&hay);
                let sem = onnx_bonus("world_relationship", &r.id);
                let total = lex + sem;
                ((lex >= 3.0 && total >= 3.5) || sem >= 4.8).then_some((total, r))
            })
            .collect();
        ranked_rel.sort_by(|a, b| b.0.total_cmp(&a.0));
        bundle.relationships = ranked_rel.into_iter().take(cap.min(8)).map(|(_, r)| r).collect();

        let mut ranked_quotes: Vec<(f64, WorldEvidence)> = bundle
            .evidence_quotes
            .drain(..)
            .filter_map(|ev| {
                let hay = format!("{} {}", ev.summary, ev.raw_content).to_lowercase();
                let lex = idf.score(&hay);
                let sem = onnx_bonus("evidence", &ev.id);
                let total = lex + sem;
                ((lex >= 3.5 && total >= 3.5) || sem >= 4.8).then_some((total, ev))
            })
            .collect();
        ranked_quotes.sort_by(|a, b| b.0.total_cmp(&a.0));
        // Two-pass MMR deduplication + session-breadth-first selection:
        //  Pass 1 guarantees the top quote of each distinct session (up to 8 sessions) survives
        //  into `bundle.evidence_quotes`; Pass 2 fills remaining slots (up to 3 distinct facts
        //  per session, total cap.min(12)) in relevance order.
        let max_q = cap.min(12);
        let mut deduped: Vec<(usize, WorldEvidence)> = Vec::new();
        for (orig_idx, (_, ev)) in ranked_quotes.into_iter().enumerate() {
            let sk = ev.session_id.clone().unwrap_or_default();
            if deduped.iter().any(|(_, d)| {
                let ov = content_overlap_ratio(&ev.raw_content, &d.raw_content);
                if !sk.is_empty() && d.session_id.as_deref() == Some(sk.as_str()) {
                    ov >= 0.78
                } else {
                    // Never drop distinct recurring events from different sessions unless verbatim copy-paste
                    ov >= 0.95
                }
            }) {
                continue;
            }
            deduped.push((orig_idx, ev));
            if deduped.len() >= max_q * 3 {
                break;
            }
        }
        let mut sess_cnt: HashMap<String, usize> = HashMap::new();
        let mut picked: Vec<(usize, WorldEvidence)> = Vec::new();
        let mut secondary: Vec<(usize, WorldEvidence)> = Vec::new();
        for (orig_idx, ev) in deduped {
            let sk = ev.session_id.clone().unwrap_or_default();
            let is_new_sess = !sk.is_empty() && !sess_cnt.contains_key(&sk) && sess_cnt.len() < 8;
            if is_new_sess && picked.len() < max_q {
                sess_cnt.insert(sk, 1);
                picked.push((orig_idx, ev));
            } else {
                secondary.push((orig_idx, ev));
            }
        }
        let mut overflow_q: Vec<(usize, WorldEvidence)> = Vec::new();
        for (orig_idx, ev) in secondary {
            if picked.len() >= max_q {
                break;
            }
            let sk = ev.session_id.clone().unwrap_or_default();
            if !sk.is_empty() && sess_cnt.get(&sk).copied().unwrap_or(0) >= 3 {
                overflow_q.push((orig_idx, ev));
                continue;
            }
            if !sk.is_empty() {
                *sess_cnt.entry(sk).or_insert(0) += 1;
            }
            picked.push((orig_idx, ev));
        }
        if picked.len() < 4 {
            for item in overflow_q {
                picked.push(item);
                if picked.len() >= 4 {
                    break;
                }
            }
        }
        picked.sort_by_key(|(orig_idx, _)| *orig_idx);
        bundle.evidence_quotes = picked.into_iter().map(|(_, ev)| ev).collect();

        // 4. 1-Hop Graph-Augmented Recall over `memory_associations` WITH query relevance filtering
        //    (evolution chains always qualify; non-evolution hops MUST pass lexical or semantic relevance)
        let _ = self.expand_bundle_via_associations(
            owner_id, tier, &now, &idf, &onnx_bonus, filter, bundle,
        );
    }

    #[allow(clippy::too_many_arguments)]
    fn hydrate_onnx_world_hits(
        &self,
        owner_id: &str,
        tier: ModelTier,
        now_iso: &str,
        scores: &HashMap<(String, String), f32>,
        world_min: f32,
        filter: &CompiledSearchFilter,
        bundle: &mut WorldRecallBundle,
    ) -> Result<(), crate::MemoryError> {
        let mut top_cogs: Vec<(f32, String)> = scores
            .iter()
            .filter_map(|((k, id), &s)| (k == "world_cognition" && s >= (world_min - 0.05).max(0.25)).then_some((s, id.clone())))
            .collect();
        top_cogs.sort_by(|a, b| b.0.total_cmp(&a.0));

        let mut top_evts: Vec<(f32, String)> = scores
            .iter()
            .filter_map(|((k, id), &s)| (k == "world_event" && s >= (world_min - 0.05).max(0.25)).then_some((s, id.clone())))
            .collect();
        top_evts.sort_by(|a, b| b.0.total_cmp(&a.0));

        let mut top_evid: Vec<(f32, String)> = scores
            .iter()
            .filter_map(|((k, id), &s)| (k == "evidence" && s >= world_min).then_some((s, id.clone())))
            .collect();
        top_evid.sort_by(|a, b| b.0.total_cmp(&a.0));

        let mut seen_cog: HashSet<String> = bundle
            .current_cognitions
            .iter()
            .chain(bundle.historical_cognitions.iter())
            .map(|c| c.id.clone())
            .collect();
        let mut seen_evt: HashSet<String> = bundle.events.iter().map(|e| e.id.clone()).collect();
        let mut seen_evid: HashSet<String> = bundle.evidence_quotes.iter().map(|e| e.id.clone()).collect();

        self.db.with_conn(|conn| {
            let names = load_entity_names_fast(conn, owner_id)?;
            let sup_terms = crate::suppression::load_active_terms_conn(conn, owner_id);
            let cloud_deny = if tier == ModelTier::Cloud {
                Some(crate::cloud_privacy::CloudDenySet::load(conn, owner_id)?)
            } else {
                None
            };
            let mut added_cogs = 0usize;
            for (_, cid) in top_cogs {
                if added_cogs >= 16 { break; }
                if !seen_cog.insert(cid.clone()) { continue; }
                if let Some((is_hist, cog)) = load_visible_cognition_by_id(conn, owner_id, &cid, &names, &sup_terms, cloud_deny.as_ref(), tier, now_iso, filter)? {
                    if is_hist { bundle.historical_cognitions.push(cog); } else { bundle.current_cognitions.push(cog); }
                    added_cogs += 1;
                }
            }
            let mut added_evts = 0usize;
            for (_, eid) in top_evts {
                if added_evts >= 10 { break; }
                if !seen_evt.insert(eid.clone()) { continue; }
                if let Some(ev) = load_visible_event_by_id(conn, owner_id, &eid, &sup_terms, cloud_deny.as_ref(), tier, now_iso, filter)? {
                    bundle.events.push(ev);
                    added_evts += 1;
                }
            }
            let mut added_evid = 0usize;
            for (_, evid) in top_evid {
                if added_evid >= 18 { break; }
                if !seen_evid.insert(evid.clone()) { continue; }
                if all_evidence_current(conn, owner_id, std::slice::from_ref(&evid), CurrentnessSurface::Recall, tier, now_iso).unwrap_or(false) {
                    if let Ok(mut ev) = crate::world_query::load_evidence_row(conn, owner_id, &evid) {
                        if !filter.allows_record(ev.session_id.as_deref(), Some(&ev.occurred_at), Some(&ev.recorded_at)) {
                            continue;
                        }
                        if ev.deleted_at.is_some() || crate::suppression::is_forget_request_text(&ev.raw_content) { continue; }
                        if cloud_deny.as_ref().is_some_and(|d| d.blocks_evidence(owner_id, &ev)) { continue; }
                        if let Some(d) = cloud_deny.as_ref() { d.sanitize_evidence_for_cloud(&mut ev); }
                        if !sup_terms.is_empty() && crate::suppression::text_matches_terms(&ev.raw_content, &sup_terms) {
                            let Some(red) = crate::suppression::redact_text_by_terms(&ev.raw_content, &sup_terms) else { continue; };
                            ev.raw_content = red.clone();
                            ev.summary = weft_core::truncate_chars(&red, 180);
                        }
                        bundle.evidence_quotes.push(ev);
                        added_evid += 1;
                    }
                }
            }
            Ok(())
        })?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn expand_bundle_via_associations(
        &self,
        owner_id: &str,
        tier: ModelTier,
        now_iso: &str,
        idf: &QueryIdfProfile,
        onnx_bonus: &dyn Fn(&str, &str) -> f64,
        filter: &CompiledSearchFilter,
        bundle: &mut WorldRecallBundle,
    ) -> Result<(), crate::MemoryError> {
        let mut seeds: Vec<(String, String)> = Vec::new();
        for c in bundle.current_cognitions.iter().take(3) {
            seeds.push(("cognition".into(), c.id.clone()));
        }
        for e in bundle.events.iter().take(2) {
            seeds.push(("event".into(), e.id.clone()));
        }
        if seeds.is_empty() {
            return Ok(());
        }
        let mut seen_cog: HashSet<String> = bundle
            .current_cognitions
            .iter()
            .chain(bundle.historical_cognitions.iter())
            .map(|c| c.id.clone())
            .collect();
        let mut seen_evt: HashSet<String> = bundle.events.iter().map(|e| e.id.clone()).collect();

        self.db.with_conn(|conn| {
            let names = load_entity_names_fast(conn, owner_id)?;
            let sup_terms = crate::suppression::load_active_terms_conn(conn, owner_id);
            let cloud_deny = if tier == ModelTier::Cloud {
                Some(crate::cloud_privacy::CloudDenySet::load(conn, owner_id)?)
            } else {
                None
            };
            let mut st = conn.prepare(
                "SELECT dst_kind, dst_id, reason_kind FROM memory_associations
                 WHERE owner_id=?1 AND src_kind=?2 AND src_id=?3
                   AND dst_kind IN ('cognition','event') AND weight >= 0.45
                 ORDER BY CASE WHEN reason_kind IN ('evolution','evidence','relationship') THEN 0 ELSE 1 END, weight DESC
                 LIMIT 6",
            )?;
            let mut added = 0usize;
            for (sk, sid) in &seeds {
                if added >= 4 { break; }
                let rows: Vec<(String, String, String)> = st
                    .query_map(params![owner_id, sk, sid], |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)))?
                    .flatten()
                    .collect();
                for (dk, did, reason_kind) in rows {
                    if added >= 4 { break; }
                    let is_evo = reason_kind == "evolution";
                    if dk == "cognition" && seen_cog.insert(did.clone()) {
                        if let Some((is_hist, cog)) = load_visible_cognition_by_id(conn, owner_id, &did, &names, &sup_terms, cloud_deny.as_ref(), tier, now_iso, filter)? {
                            let hay = format!("{} {} {} {}", cog.target_name, cog.content, cog.content_type, cog.evidence_quotes.join(" ")).to_lowercase();
                            let lex = idf.score(&hay);
                            let sem = onnx_bonus("world_cognition", &cog.id);
                            if !is_evo && lex < 2.5 && sem < 4.8 {
                                continue;
                            }
                            if is_hist { bundle.historical_cognitions.push(cog); } else { bundle.current_cognitions.push(cog); }
                            added += 1;
                        }
                    } else if dk == "event" && seen_evt.insert(did.clone()) {
                        if let Some(ev) = load_visible_event_by_id(conn, owner_id, &did, &sup_terms, cloud_deny.as_ref(), tier, now_iso, filter)? {
                            let hay = format!("{} {} {} {}", ev.event_type, ev.content, ev.participants.join(" "), ev.objects.join(" ")).to_lowercase();
                            let lex = idf.score(&hay);
                            let sem = onnx_bonus("world_event", &ev.id);
                            if !is_evo && lex < 2.5 && sem < 4.8 {
                                continue;
                            }
                            bundle.events.push(ev);
                            added += 1;
                        }
                    }
                }
            }
            Ok(())
        })?;
        Ok(())
    }
}
