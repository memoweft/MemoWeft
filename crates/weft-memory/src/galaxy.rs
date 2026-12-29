//! Ultra-fast columnar/tuple Galaxy API for rendering 100,000+ living memories in 3D WebGL2
//! with `< 250ms` SQLite projection and `< 3ms` on-demand single-star detail hydration.

use crate::associations::SkeletonEdge;
use crate::spatial_layout::{compute_or_load_spatial_layout, StarLayoutInput};
use crate::world_admission::is_self_anchored_text;
use crate::world_maturity::CognitionMaturity;
use crate::world_types::{EpistemicOwner, ModelTier};
use crate::{MemoryError, MemoryService};
use chrono::Utc;
use rusqlite::params;
use serde::Serialize;
use serde_json::{json, Value};
use std::collections::{HashMap, HashSet};
use weft_core::{
    classify_memory_domain, derive_star_title, derive_topic_from_text, parse_iso_ms,
    MemoryLayer,
};

const DAY_MS: f64 = 86_400_000.0;

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct GalaxyStats {
    pub total_count: usize,
    pub active_count: usize,
    pub fading_count: usize,
    pub dormant_count: usize,
    pub pinned_count: usize,
    pub companion_days: u64,
    pub earliest_sec: i64,
    pub latest_sec: i64,
}

#[derive(Debug, Clone, Serialize)]
pub struct GalaxyStarTuple(
    pub String, pub u8, pub u16, pub u16, pub String, pub i64, pub i64,
    pub u8, pub u8, pub u8, pub u8, pub u8, pub u16,
    pub u8, pub i16, pub i16, pub i16,
);

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct MemoryGalaxyResponse {
    pub domains: Vec<String>,
    pub topics: Vec<(String, String)>,
    /// Compact star tuples:
    /// `[id, kindCode, domainIdx, topicIdx, title, createdSec, updatedSec, strengthU8, recencyU8, confU8, flagsU8, maturityU8, recallU16, epistemicOwnerU8, xQ, yQ, zQ]`
    pub stars: Vec<GalaxyStarTuple>,
    pub skeleton_edges: Vec<SkeletonEdge>,
    pub stats: GalaxyStats,
    pub world_revision: u64,
    pub portrait: Option<weft_core::MemoryPortrait>,
    pub episodes: Vec<weft_core::MemoryItem>,
    pub consolidation: weft_core::ConsolidationState,
    pub cleanup_queue: weft_core::CleanupQueueSnapshot,
    pub relation_links: Vec<weft_core::MemoryRelationLink>,
    pub world_summary: Option<Value>,
}

fn kind_to_code(kind: &str) -> u8 {
    match kind {
        "fact" => 0,
        "preference" => 1,
        "manual" => 2,
        "cognition" => 3,
        "event" => 4,
        _ => 5,
    }
}

fn compute_fast_strength_recency(
    now_ms: i64,
    occ_ms: i64,
    last_acc_ms: i64,
    stability_days: f64,
    recall_count: i64,
    pinned: bool,
    muted: bool,
) -> (f64, f64) {
    let age_days = ((now_ms - occ_ms).max(0) as f64) / DAY_MS;
    let recency = (-age_days / 110.0).exp().clamp(0.02, 1.0);
    if pinned {
        return (1.0, recency.max(0.75));
    }
    if muted {
        return (0.10, recency * 0.4);
    }
    let idle_days = ((now_ms - last_acc_ms).max(0) as f64) / DAY_MS;
    let eff_stab = (stability_days.max(8.0) + (recall_count.max(0) as f64) * 6.5).min(365.0);
    let strength = (-idle_days / eff_stab).exp().clamp(0.08, 0.98);
    (strength, recency)
}

fn maturity_to_code(m: CognitionMaturity) -> u8 {
    match m {
        CognitionMaturity::Tentative => 1,
        CognitionMaturity::Observed => 2,
        CognitionMaturity::Established => 3,
        CognitionMaturity::Historical => 0,
    }
}

impl MemoryService {
    /// Build a compact 3D Galaxy snapshot scaling cleanly to 100,000+ stars in `< 250ms`.
    pub fn build_galaxy(
        &self,
        owner_id: &str,
        limit: usize,
        include_episodes: bool,
    ) -> Result<MemoryGalaxyResponse, MemoryError> {
        let cap = limit.clamp(1, 150_000);
        let now_dt = Utc::now();
        let now_iso = now_dt.to_rfc3339();
        let now_ms = now_dt.timestamp_millis();
        let now_sec = now_ms / 1000;
        let _ = self.expire_stale_transient_cognitions(owner_id, 7);
        let _ = self.ensure_associations_current(owner_id);
        let world_revision = self.world_revision(owner_id).unwrap_or(1);

        let mut domains: Vec<String> = Vec::new();
        let mut domain_map: HashMap<String, u16> = HashMap::new();
        let mut topics: Vec<(String, String)> = Vec::new();
        let mut topic_map: HashMap<String, u16> = HashMap::new();
        let mut seen_ids: HashSet<String> = HashSet::with_capacity(cap.min(16_384));
        let mut stars = Vec::with_capacity(cap.min(16_384));
        // Parallel metadata for real 3D semantic-gravity layout computation
        struct LayoutMeta {
            kind: String,
            text: String,
            self_anchored: bool,
            is_historical: bool,
        }
        let mut layout_metas: Vec<LayoutMeta> = Vec::with_capacity(cap.min(16_384));

        let mut active_count = 0usize;
        let mut fading_count = 0usize;
        let mut dormant_count = 0usize;
        let mut pinned_count = 0usize;
        let mut earliest_sec = now_sec;
        let mut latest_sec = 0i64;

        let intern_domain = |d: &str, domains: &mut Vec<String>, map: &mut HashMap<String, u16>| -> u16 {
            let clean = if d.trim().is_empty() { "个人与生活" } else { d.trim() };
            if let Some(&idx) = map.get(clean) {
                return idx;
            }
            let idx = domains.len().min(u16::MAX as usize) as u16;
            domains.push(clean.to_string());
            map.insert(clean.to_string(), idx);
            idx
        };
        let intern_topic = |key: &str, label: &str, topics: &mut Vec<(String, String)>, map: &mut HashMap<String, u16>| -> u16 {
            let ck = if key.trim().is_empty() { "general" } else { key.trim() };
            if let Some(&idx) = map.get(ck) {
                return idx;
            }
            let idx = topics.len().min(u16::MAX as usize) as u16;
            let cl = if label.trim().is_empty() { ck } else { label.trim() };
            topics.push((ck.to_string(), cl.to_string()));
            map.insert(ck.to_string(), idx);
            idx
        };

        let world_summary = self.db.with_conn(|conn| {
            // 1. Lean projection of active + non-retracted historical `world_cognitions` (4-tier evolution!)
            let mut cog_stmt = conn.prepare(
                "SELECT c.id, c.target_kind, c.target_id, c.perspective_kind, c.speaker_kind,
                        c.content, c.content_type, c.scope, c.status, c.valid_at, c.invalid_at,
                        c.created_at, c.updated_at, c.confidence, c.pinned, c.recall_count, c.feedback_score,
                        (SELECT COUNT(*) FROM world_item_evidence e WHERE e.owner_id=c.owner_id AND e.item_id=c.id) AS ev_cnt
                 FROM world_cognitions c
                 WHERE c.owner_id=?1 AND c.status IN ('active','current','superseded','refined','expired')
                   AND c.archived_at IS NULL AND c.muted_at IS NULL
                 ORDER BY CASE WHEN c.invalid_at IS NULL THEN 0 ELSE 1 END, c.pinned DESC, c.updated_at DESC LIMIT ?2",
            )?;
            let cog_rows = cog_stmt.query_map(params![owner_id, cap.min(10_000) as i64], |r| {
                Ok((
                    r.get::<_, String>(0)?, r.get::<_, String>(1)?, r.get::<_, String>(2)?,
                    r.get::<_, String>(3)?, r.get::<_, String>(4)?, r.get::<_, String>(5)?,
                    r.get::<_, String>(6)?, r.get::<_, String>(7)?, r.get::<_, String>(8)?,
                    r.get::<_, Option<String>>(9)?, r.get::<_, Option<String>>(10)?,
                    r.get::<_, String>(11)?, r.get::<_, String>(12)?, r.get::<_, f64>(13)?,
                    r.get::<_, i64>(14)? != 0, r.get::<_, i64>(15)?, r.get::<_, f64>(16)?,
                    r.get::<_, i64>(17)?,
                ))
            })?;
            let mut hist_cog_count = 0usize;
            for row in cog_rows.flatten() {
                if stars.len() >= cap { break; }
                let (id, tk, tid, pk, sk, content, ct, scope, status, valid_at, inv_at, created_at, updated_at, conf, pinned, recall, fb, ev_cnt) = row;
                let is_hist = inv_at.is_some() || !matches!(status.as_str(), "active" | "current");
                if is_hist {
                    if hist_cog_count >= 160 { continue; }
                    hist_cog_count += 1;
                }
                if !seen_ids.insert(id.clone()) { continue; }
                let ep_owner = EpistemicOwner::from_cognition_fields(&tk, &pk, &sk, &ct);
                let topic_info = derive_topic_from_text(&content, MemoryLayer::Profile, None);
                let domain = match ep_owner {
                    EpistemicOwner::World => "认知的世界".to_string(),
                    EpistemicOwner::Agent => "世界观与洞察".to_string(),
                    EpistemicOwner::Shared => "共同经历".to_string(),
                    EpistemicOwner::User => {
                        if matches!(ct.as_str(), "higher_order_principle") {
                            "世界观与洞察".to_string()
                        } else {
                            classify_memory_domain(&content, &topic_info.topic, MemoryLayer::Profile)
                        }
                    }
                };
                let occ_str = valid_at.as_deref().unwrap_or(&created_at);
                let occ_ms = parse_iso_ms(occ_str).unwrap_or(now_ms);
                let upd_ms = parse_iso_ms(&updated_at).unwrap_or(occ_ms);
                let (mut strength, recency) = compute_fast_strength_recency(now_ms, occ_ms, upd_ms, 90.0, recall, pinned, is_hist);
                if is_hist { strength = strength.min(0.22); }
                let is_agent = ep_owner == EpistemicOwner::Agent;
                let mat = CognitionMaturity::classify_with_context(
                    &status, inv_at.as_deref(), &scope, Some(occ_str), is_agent,
                    ev_cnt.max(0) as usize, recall.max(0) as u32, conf, fb, now_ms,
                );
                let d_idx = intern_domain(&domain, &mut domains, &mut domain_map);
                let t_idx = intern_topic(&topic_info.topic_key, &topic_info.topic, &mut topics, &mut topic_map);
                let title = derive_star_title(&content, &topic_info.topic, false);
                let occ_sec = occ_ms / 1000;
                let upd_sec = upd_ms / 1000;
                earliest_sec = earliest_sec.min(occ_sec);
                latest_sec = latest_sec.max(occ_sec);
                if pinned && !is_hist { pinned_count += 1; }
                if is_hist { dormant_count += 1; } else { active_count += 1; }
                let self_anchored = !is_hist && ep_owner == EpistemicOwner::User && (tid == "self" && (pinned || is_self_anchored_text(&content)));
                let flags = u8::from(pinned && !is_hist)
                    | 0b1000
                    | (u8::from(self_anchored) << 4)
                    | (u8::from(is_hist) << 5);
                stars.push(GalaxyStarTuple(
                    id, 3, d_idx, t_idx, title, occ_sec, upd_sec,
                    (strength * 100.0).round().clamp(1.0, 100.0) as u8,
                    (recency * 100.0).round().clamp(1.0, 100.0) as u8,
                    (conf.clamp(0.1, 1.0) * 100.0).round() as u8,
                    flags, maturity_to_code(mat), recall.clamp(0, u16::MAX as i64) as u16,
                    ep_owner.as_code(), 0, 0, 0,
                ));
                layout_metas.push(LayoutMeta { kind: "cognition".into(), text: content, self_anchored, is_historical: is_hist });
            }

            // 2. Active `world_events` (共同经历 — golden amber shared moments!)
            let ev_budget = cap.saturating_sub(stars.len()).min(25_000);
            if ev_budget > 0 {
                let mut ev_stmt = conn.prepare(
                    "SELECT id, event_type, content, occurred_at, created_at, updated_at, confidence
                     FROM world_events
                     WHERE owner_id=?1 AND invalid_at IS NULL AND archived_at IS NULL AND muted_at IS NULL
                     ORDER BY occurred_at DESC LIMIT ?2",
                )?;
                let ev_rows = ev_stmt.query_map(params![owner_id, ev_budget as i64], |r| {
                    Ok((
                        r.get::<_, String>(0)?, r.get::<_, String>(1)?, r.get::<_, String>(2)?,
                        r.get::<_, Option<String>>(3)?, r.get::<_, String>(4)?, r.get::<_, String>(5)?,
                        r.get::<_, f64>(6)?,
                    ))
                })?;
                let d_idx = intern_domain("共同经历", &mut domains, &mut domain_map);
                for row in ev_rows.flatten() {
                    if stars.len() >= cap { break; }
                    let (id, ev_type, content, occurred_at, created_at, updated_at, conf) = row;
                    if !seen_ids.insert(id.clone()) { continue; }
                    let occ_str = occurred_at.as_deref().unwrap_or(&created_at);
                    let occ_ms = parse_iso_ms(occ_str).unwrap_or(now_ms);
                    let upd_ms = parse_iso_ms(&updated_at).unwrap_or(occ_ms);
                    let (strength, recency) = compute_fast_strength_recency(now_ms, occ_ms, upd_ms, 120.0, 2, false, false);
                    let t_label = if ev_type == "milestone" { "里程碑时刻" } else { "共同经历" };
                    let t_idx = intern_topic(&format!("event-{ev_type}"), t_label, &mut topics, &mut topic_map);
                    let title = derive_star_title(&content, t_label, false);
                    let occ_sec = occ_ms / 1000;
                    earliest_sec = earliest_sec.min(occ_sec);
                    latest_sec = latest_sec.max(occ_sec);
                    if strength >= 0.50 { active_count += 1; } else if strength >= 0.30 { fading_count += 1; } else { dormant_count += 1; }
                    stars.push(GalaxyStarTuple(
                        id, 4, d_idx, t_idx, title, occ_sec, upd_ms / 1000,
                        (strength * 100.0).round().clamp(1.0, 100.0) as u8,
                        (recency * 100.0).round().clamp(1.0, 100.0) as u8,
                        (conf.clamp(0.1, 1.0) * 100.0).round() as u8,
                        0, 2, 1,
                        EpistemicOwner::Shared.as_code(), 0, 0, 0,
                    ));
                    layout_metas.push(LayoutMeta { kind: "event".into(), text: content, self_anchored: false, is_historical: false });
                }
            }

            // 3. Lean bulk scan of active `memories` (scales effortlessly to 100,000+ rows!)
            let mem_budget = cap.saturating_sub(stars.len());
            if mem_budget > 0 {
                let mut m_stmt = conn.prepare(
                    "SELECT id, kind, domain, topic, topic_key, text, created_at, updated_at, occurred_at,
                            last_accessed_at, recall_count, stability_days, confidence, pinned, muted, secret
                     FROM memories
                     WHERE owner_id=?1 AND kind != 'episode' AND status != 'deleted'
                       AND current_state NOT IN ('retracted','superseded') AND expired = 0 AND allow_local_read = 1
                     ORDER BY pinned DESC, updated_at DESC LIMIT ?2",
                )?;
                let m_rows = m_stmt.query_map(params![owner_id, mem_budget as i64], |r| {
                    Ok((
                        r.get::<_, String>(0)?, r.get::<_, String>(1)?, r.get::<_, String>(2)?,
                        r.get::<_, String>(3)?, r.get::<_, String>(4)?, r.get::<_, String>(5)?,
                        r.get::<_, String>(6)?, r.get::<_, String>(7)?, r.get::<_, String>(8)?,
                        r.get::<_, Option<String>>(9)?, r.get::<_, i64>(10)?, r.get::<_, f64>(11)?,
                        r.get::<_, f64>(12)?, r.get::<_, i64>(13)? != 0, r.get::<_, i64>(14)? != 0,
                        r.get::<_, i64>(15)? != 0,
                    ))
                })?;
                for row in m_rows.flatten() {
                    if stars.len() >= cap { break; }
                    let (id, kind, domain, topic, topic_key, text, created_at, updated_at, occurred_at, last_acc, recall, stab, conf, pinned, muted, secret) = row;
                    if !seen_ids.insert(id.clone()) { continue; }
                    let occ_str = if !occurred_at.is_empty() { &occurred_at } else { &created_at };
                    let occ_ms = parse_iso_ms(occ_str).unwrap_or(now_ms);
                    let upd_ms = parse_iso_ms(&updated_at).unwrap_or(occ_ms);
                    let acc_ms = last_acc.as_deref().and_then(parse_iso_ms).unwrap_or(upd_ms);
                    let (strength, recency) = compute_fast_strength_recency(now_ms, occ_ms, acc_ms, stab, recall, pinned, muted);
                    let d_idx = intern_domain(&domain, &mut domains, &mut domain_map);
                    let t_idx = intern_topic(&topic_key, &topic, &mut topics, &mut topic_map);
                    let title = derive_star_title(&text, &topic, secret);
                    let occ_sec = occ_ms / 1000;
                    earliest_sec = earliest_sec.min(occ_sec);
                    latest_sec = latest_sec.max(occ_sec);
                    if pinned { pinned_count += 1; }
                    if muted || strength < 0.30 { dormant_count += 1; }
                    else if strength < 0.50 { fading_count += 1; }
                    else { active_count += 1; }
                    let self_anchored = !muted && (pinned || is_self_anchored_text(&text));
                    let ep_code = match domain.as_str() {
                        "共同经历" => EpistemicOwner::Shared.as_code(),
                        "世界观与洞察" => EpistemicOwner::Agent.as_code(),
                        "认知的世界" => EpistemicOwner::World.as_code(),
                        _ => EpistemicOwner::User.as_code(),
                    };
                    let mat_code = if muted { 0 } else if pinned || recall >= 3 { 3 } else if conf >= 0.72 { 2 } else { 1 };
                    let flags = u8::from(pinned)
                        | (u8::from(muted) << 1)
                        | (u8::from(secret) << 2)
                        | (u8::from(self_anchored) << 4);
                    stars.push(GalaxyStarTuple(
                        id, kind_to_code(&kind), d_idx, t_idx, title, occ_sec, upd_ms / 1000,
                        (strength * 100.0).round().clamp(1.0, 100.0) as u8,
                        (recency * 100.0).round().clamp(1.0, 100.0) as u8,
                        (conf.clamp(0.1, 1.0) * 100.0).round() as u8,
                        flags, mat_code, recall.clamp(0, u16::MAX as i64) as u16,
                        ep_code, 0, 0, 0,
                    ));
                    layout_metas.push(LayoutMeta { kind, text: if stars.len() <= 5_000 { text } else { String::new() }, self_anchored, is_historical: muted });
                }
            }

            // 4. Compute or load cached Semantic-Gravity 3D coordinates for every star
            let layout_inputs: Vec<StarLayoutInput<'_>> = stars
                .iter()
                .zip(layout_metas.iter())
                .map(|(st, meta)| StarLayoutInput {
                    kind: &meta.kind,
                    id: &st.0,
                    domain: domains.get(st.2 as usize).map(String::as_str).unwrap_or("个人与生活"),
                    topic_key: topics.get(st.3 as usize).map(|t| t.0.as_str()).unwrap_or("general"),
                    text: &meta.text,
                    epistemic_owner: st.13,
                    maturity: st.11,
                    strength: (st.7 as f32) / 100.0,
                    recall_count: st.12,
                    pinned: (st.10 & 1) != 0,
                    self_anchored: meta.self_anchored,
                    is_historical: meta.is_historical,
                })
                .collect();
            if let Ok(coords) = compute_or_load_spatial_layout(conn, owner_id, &layout_inputs, world_revision, &now_iso) {
                for (st, c) in stars.iter_mut().zip(coords.into_iter()) {
                    let (qx, qy, qz) = c.quantized();
                    st.14 = qx;
                    st.15 = qy;
                    st.16 = qz;
                }
            }

            let count_tbl = |table: &str, extra: &str| -> i64 {
                conn.query_row(&format!("SELECT COUNT(*) FROM {table} WHERE owner_id=?1 {extra}"), params![owner_id], |r| r.get(0)).unwrap_or(0)
            };
            Ok(Some(json!({
                "entities": count_tbl("world_entities", "AND invalid_at IS NULL"),
                "relationships": count_tbl("world_relationships", "AND invalid_at IS NULL"),
                "events": count_tbl("world_events", "AND invalid_at IS NULL"),
                "cognitions": count_tbl("world_cognitions", "AND invalid_at IS NULL"),
                "evidences": count_tbl("world_evidence", "AND deleted_at IS NULL AND allow_local_read=1"),
                "commitments": count_tbl("world_commitments", "AND status='active'"),
            })))
        })?;

        let total_count = stars.len();
        let companion_days = if total_count == 0 {
            1
        } else {
            (((now_sec - earliest_sec).max(0) / 86_400) as u64).max(1)
        };
        let episodes = if include_episodes { self.list_episodes(owner_id, 120)? } else { Vec::new() };
        let portrait = self.get_portrait(owner_id)?.or_else(|| self.generate_portrait(owner_id, false).ok());
        let consolidation = self.get_consolidation_state(owner_id)?;
        let cleanup_queue = self.list_cleanup_queue(owner_id)?;
        let relation_links = self.build_sphere_relation_links(owner_id, ModelTier::Local).unwrap_or_default();
        let skeleton_edges = self.load_galaxy_skeleton_edges(owner_id, 600).unwrap_or_default();

        Ok(MemoryGalaxyResponse {
            domains,
            topics,
            stars,
            skeleton_edges,
            stats: GalaxyStats {
                total_count,
                active_count,
                fading_count,
                dormant_count,
                pinned_count,
                companion_days,
                earliest_sec,
                latest_sec: latest_sec.max(earliest_sec),
            },
            world_revision,
            portrait,
            episodes,
            consolidation,
            cleanup_queue,
            relation_links,
            world_summary,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{AddManualInput, RecordEventInput, RecordEvidenceInput, UpsertCognitionInput};
    use weft_storage::WeftDb;

    #[test]
    fn galaxy_builds_compact_tuples_and_hydrates_every_realm() {
        let db = WeftDb::open_in_memory().unwrap();
        let svc = MemoryService::new(db);
        let owner = "owner-galaxy-test";
        let m = svc.add_manual(owner, AddManualInput { text: "常居江苏无锡，喜欢手冲咖啡".into(), explicit: Some(true), ..Default::default() }).unwrap();
        let ev = svc.record_world_evidence(owner, RecordEvidenceInput { source_kind: "chat".into(), raw_content: "坚持纯 Rust 单进程架构".into(), ..Default::default() }).unwrap();
        let cid = svc.upsert_world_cognition(owner, UpsertCognitionInput {
            target_kind: Some("assistant".into()), target_id: Some("assistant".into()),
            perspective_kind: Some("assistant_reflection".into()), content: "核心架构坚持纯 Rust 单进程".into(),
            content_type: Some("higher_order_principle".into()), evidence_ids: vec![ev.id.clone()], ..Default::default()
        }).unwrap();
        let evt = svc.record_world_event(owner, RecordEventInput {
            id: None, event_type: Some("shared_moment".into()), content: "和 M-Weft 一起攻克万星 WebGL2 渲染".into(),
            occurred_at: None, time_expression: None, participants: vec!["self".into()], objects: Vec::new(),
            facets: None, formed_by: Some("compiler".into()), confidence: Some(0.92), evidence_ids: vec![ev.id],
        }).unwrap();

        let gal = svc.build_galaxy(owner, 120_000, false).unwrap();
        assert_eq!(gal.stars.len(), 3);
        assert!(gal.domains.iter().any(|d| d == "共同经历"));
        assert!(gal.domains.iter().any(|d| d == "世界观与洞察"));

        let d_cog = svc.get_galaxy_item_detail(owner, "cognition", &cid).unwrap().unwrap();
        assert_eq!(d_cog["worldCognitionId"], cid);
        assert!(!d_cog["evidenceQuotes"].as_array().unwrap().is_empty());
        let d_evt = svc.get_galaxy_item_detail(owner, "event", &evt).unwrap().unwrap();
        assert_eq!(d_evt["domain"], "共同经历");
        let d_mem = svc.get_galaxy_item_detail(owner, &m.kind, &m.id).unwrap().unwrap();
        assert!(d_mem["text"].as_str().unwrap().contains("无锡"));
    }
}
