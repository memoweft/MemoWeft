//! Five-Dimensional Memory Association Query & Hebbian Co-Recall Engine (`M-Weft 3.0`).
//!
//! Exposes `< 3ms` real 1st/2nd-hop star neighbor lookups, Hebbian co-recall reinforcement,
//! and `/galaxy` high-weight skeleton edges backed by `memory_associations`.

use crate::associations_build::{dot_f32, rebuild_associations_conn, EXACT_GRAPH_MAX_NODES};
use crate::vectors::embed_text_256;
use crate::world_admission::is_self_anchored_text;
use crate::{MemoryError, MemoryService};
use chrono::Utc;
use rusqlite::{params, Connection};
use serde::Serialize;
use std::collections::HashSet;

pub const REASON_SEMANTIC: u8 = 0;
pub const REASON_EVOLUTION: u8 = 1;
pub const REASON_SELF_ANCHOR: u8 = 2;
pub const REASON_RELATIONSHIP: u8 = 3;
pub const REASON_EVIDENCE: u8 = 4;
pub const REASON_CO_RECALL: u8 = 5;
pub const REASON_TOPIC: u8 = 6;

pub fn reason_to_code(reason: &str) -> u8 {
    match reason {
        "evolution" => REASON_EVOLUTION,
        "self_anchor" => REASON_SELF_ANCHOR,
        "relationship" => REASON_RELATIONSHIP,
        "evidence" => REASON_EVIDENCE,
        "co_recall" => REASON_CO_RECALL,
        "topic" => REASON_TOPIC,
        _ => REASON_SEMANTIC,
    }
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct StarAssociationEdge {
    pub id: String,
    pub kind: String,
    pub title: String,
    pub domain: String,
    pub weight: f32,
    pub reason_kind: String,
    pub co_recall_count: u32,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub via_id: Option<String>,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct StarAssociationsResponse {
    pub id: String,
    pub kind: String,
    pub self_anchored: bool,
    pub hop1: Vec<StarAssociationEdge>,
    pub hop2: Vec<StarAssociationEdge>,
}

/// Compact skeleton edge tuple `[srcId, dstId, weightU8, reasonCode]` sent in `/galaxy`.
#[derive(Debug, Clone, Serialize)]
pub struct SkeletonEdge(pub String, pub String, pub u8, pub u8);

impl MemoryService {
    /// Incrementally populate `memory_associations` when empty or sparse, preserving Hebbian counts.
    pub fn ensure_associations_current(&self, owner_id: &str) -> Result<usize, MemoryError> {
        let now = Utc::now().to_rfc3339();
        let written = self.db.with_conn(|conn| {
            let total_stars: i64 = conn.query_row(
                "SELECT (SELECT COUNT(*) FROM world_cognitions WHERE owner_id=?1 AND invalid_at IS NULL AND status != 'retracted')
                      + (SELECT COUNT(*) FROM world_events WHERE owner_id=?1 AND invalid_at IS NULL)
                      + (SELECT COUNT(*) FROM memories WHERE owner_id=?1 AND kind != 'episode' AND status != 'deleted' AND expired=0)",
                params![owner_id],
                |r| r.get(0),
            ).unwrap_or(0);
            if total_stars == 0 {
                return Ok(0usize);
            }
            let existing_edges: i64 = conn
                .query_row("SELECT COUNT(*) FROM memory_associations WHERE owner_id=?1", params![owner_id], |r| r.get(0))
                .unwrap_or(0);
            let expected_min = (total_stars.min(EXACT_GRAPH_MAX_NODES as i64) / 2).max(1);
            if existing_edges >= expected_min {
                return Ok(0usize);
            }
            Ok(rebuild_associations_conn(conn, owner_id, &now)?)
        })?;
        Ok(written)
    }

    /// Force a full 5D association rebuild (preserving Hebbian `co_recall_count` values).
    pub fn rebuild_associations(&self, owner_id: &str) -> Result<usize, MemoryError> {
        let now = Utc::now().to_rfc3339();
        Ok(self.db.with_conn(|conn| Ok(rebuild_associations_conn(conn, owner_id, &now)?))?)
    }

    /// Hebbian Co-Recall Reinforcement: stars recalled together strengthen their mutual link.
    pub fn record_co_recall(&self, owner_id: &str, keys: &[(String, String)]) -> Result<usize, MemoryError> {
        if keys.len() < 2 {
            return Ok(0);
        }
        let now = Utc::now().to_rfc3339();
        let capped = &keys[..keys.len().min(10)];
        let updated = self.db.with_conn(|conn| {
            let tx = conn.transaction()?;
            let mut n = 0usize;
            for i in 0..capped.len() {
                for j in (i + 1)..capped.len() {
                    let (ak, aid) = &capped[i];
                    let (bk, bid) = &capped[j];
                    if aid == bid { continue; }
                    for ((sk, sid), (dk, did)) in [((ak, aid), (bk, bid)), ((bk, bid), (ak, aid))] {
                        tx.execute(
                            "INSERT INTO memory_associations
                                (owner_id, src_kind, src_id, dst_kind, dst_id, weight, reason_kind, co_recall_count, updated_at)
                             VALUES (?1,?2,?3,?4,?5,0.46,'co_recall',1,?6)
                             ON CONFLICT(owner_id, src_kind, src_id, dst_kind, dst_id) DO UPDATE SET
                                co_recall_count = memory_associations.co_recall_count + 1,
                                weight = MIN(0.99, memory_associations.weight + 0.10),
                                reason_kind = CASE WHEN memory_associations.reason_kind IN ('evolution','self_anchor') THEN memory_associations.reason_kind ELSE 'co_recall' END,
                                updated_at = excluded.updated_at",
                            params![owner_id, sk, sid, dk, did, now],
                        )?;
                        n += 1;
                    }
                }
            }
            tx.commit()?;
            Ok(n)
        })?;
        Ok(updated)
    }

    /// Instant `< 3ms` real 1st-hop + 2nd-hop neighbor lookup (with diverse cold-star fallback for 100K+).
    pub fn get_star_associations(
        &self,
        owner_id: &str,
        kind: &str,
        id: &str,
        hop1_limit: usize,
        hop2_limit: usize,
    ) -> Result<StarAssociationsResponse, MemoryError> {
        let has_any = self.db.with_conn(|conn| {
            let exists: i64 = conn
                .query_row(
                    "SELECT EXISTS(SELECT 1 FROM memory_associations WHERE owner_id=?1 LIMIT 1)",
                    params![owner_id],
                    |r| r.get(0),
                )
                .unwrap_or(0);
            Ok(exists != 0)
        })?;
        if !has_any {
            let _ = self.ensure_associations_current(owner_id);
        }
        let h1_cap = hop1_limit.clamp(1, 16);
        let h2_cap = hop2_limit.clamp(0, 24);
        Ok(self.db.with_conn(|conn| {
            let mut self_anchored = false;
            let (src_title, _) = resolve_star_title_domain(conn, owner_id, kind, id);
            let src_title_low = src_title.trim().to_lowercase();

            let mut raw_h1: Vec<(String, String, f32, String, u32)> = Vec::new();
            let collect_rows = |conn: &Connection, by_kind: bool, out: &mut Vec<(String, String, f32, String, u32)>, sa: &mut bool| -> rusqlite::Result<()> {
                let sql = if by_kind {
                    "SELECT dst_kind, dst_id, weight, reason_kind, co_recall_count
                     FROM memory_associations WHERE owner_id=?1 AND src_kind=?2 AND src_id=?3
                     ORDER BY weight DESC LIMIT 64"
                } else {
                    "SELECT dst_kind, dst_id, weight, reason_kind, co_recall_count
                     FROM memory_associations WHERE owner_id=?1 AND src_id=?2
                     ORDER BY weight DESC LIMIT 64"
                };
                let mut st = conn.prepare(sql)?;
                let mut mapper = |r: &rusqlite::Row<'_>| {
                    Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?, r.get::<_, f64>(2)? as f32, r.get::<_, String>(3)?, r.get::<_, i64>(4)?.max(0) as u32))
                };
                let rows: Vec<_> = if by_kind {
                    st.query_map(params![owner_id, kind, id], &mut mapper)?.flatten().collect()
                } else {
                    st.query_map(params![owner_id, id], &mut mapper)?.flatten().collect()
                };
                for row in rows {
                    if row.0 == "center" || row.1 == "me" {
                        *sa = true;
                        continue;
                    }
                    out.push(row);
                }
                Ok(())
            };
            collect_rows(conn, true, &mut raw_h1, &mut self_anchored)?;
            if raw_h1.is_empty() && !self_anchored {
                collect_rows(conn, false, &mut raw_h1, &mut self_anchored)?;
            }

            let mut hop1 = Vec::with_capacity(h1_cap);
            let mut h1_ids: HashSet<String> = HashSet::from([id.to_string()]);
            let mut seen_titles: HashSet<String> = HashSet::new();
            if !src_title_low.is_empty() {
                seen_titles.insert(src_title_low.clone());
            }
            let mut deferred = Vec::new();
            for (dk, did, w, rk, co) in raw_h1 {
                if !h1_ids.insert(did.clone()) { continue; }
                let (title, domain) = resolve_star_title_domain(conn, owner_id, &dk, &did);
                let t_low = title.trim().to_lowercase();
                if rk != "evolution" && !t_low.is_empty() && seen_titles.contains(&t_low) {
                    deferred.push((dk, did, title, domain, w, rk, co));
                    continue;
                }
                if !t_low.is_empty() { seen_titles.insert(t_low); }
                hop1.push(StarAssociationEdge { id: did, kind: dk, title, domain, weight: w, reason_kind: rk, co_recall_count: co, via_id: None });
                if hop1.len() >= h1_cap { break; }
            }

            if hop1.len() < h1_cap {
                if let Some((topic_key, domain, text)) = lookup_star_meta_for_fallback(conn, owner_id, kind, id) {
                    if is_self_anchored_text(&text) { self_anchored = true; }
                    let src_vec = embed_text_256(&text);
                    let mut scored = Vec::new();
                    for (ck, cid, ctext) in query_diverse_domain_peers(conn, owner_id, &domain, &topic_key, id, 28) {
                        if h1_ids.contains(&cid) { continue; }
                        let (title, dom) = resolve_star_title_domain(conn, owner_id, &ck, &cid);
                        let t_low = title.trim().to_lowercase();
                        if !t_low.is_empty() && seen_titles.contains(&t_low) { continue; }
                        let w = (dot_f32(&src_vec, &embed_text_256(&ctext)) * 0.68 + 0.26).clamp(0.28, 0.84);
                        scored.push((w, ck, cid, title, t_low, dom));
                    }
                    scored.sort_by(|a, b| b.0.total_cmp(&a.0));
                    for (w, ck, cid, title, t_low, dom) in scored {
                        if !t_low.is_empty() && !seen_titles.insert(t_low) { continue; }
                        if !h1_ids.insert(cid.clone()) { continue; }
                        hop1.push(StarAssociationEdge { id: cid, kind: ck, title, domain: dom, weight: w, reason_kind: "semantic".into(), co_recall_count: 0, via_id: None });
                        if hop1.len() >= h1_cap { break; }
                    }
                }
            }
            // Only fall back to same-title deferred peers on tiny DBs where distinct topics are scarce.
            if hop1.len() < 3 {
                for (dk, did, title, domain, w, rk, co) in deferred {
                    if hop1.len() >= 3.min(h1_cap) { break; }
                    hop1.push(StarAssociationEdge { id: did, kind: dk, title, domain, weight: w, reason_kind: rk, co_recall_count: co, via_id: None });
                }
            }

            let mut hop2 = Vec::new();
            let mut seen_h2 = h1_ids;
            if h2_cap > 0 {
                let mut st2 = conn.prepare(
                    "SELECT dst_kind, dst_id, weight, reason_kind, co_recall_count
                     FROM memory_associations WHERE owner_id=?1 AND src_kind=?2 AND src_id=?3 AND dst_kind != 'center'
                     ORDER BY weight DESC LIMIT 8",
                )?;
                for h1 in hop1.iter().take(6) {
                    if hop2.len() >= h2_cap { break; }
                    let mut per_h1 = 0usize;
                    for (dk, did, w, rk, co) in st2
                        .query_map(params![owner_id, h1.kind, h1.id], |r| {
                            Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?, r.get::<_, f64>(2)? as f32, r.get::<_, String>(3)?, r.get::<_, i64>(4)?.max(0) as u32))
                        })?
                        .flatten()
                    {
                        if !seen_h2.insert(did.clone()) { continue; }
                        let (title, domain) = resolve_star_title_domain(conn, owner_id, &dk, &did);
                        let t_low = title.trim().to_lowercase();
                        if rk != "evolution" && !t_low.is_empty() && !seen_titles.insert(t_low) { continue; }
                        hop2.push(StarAssociationEdge { id: did, kind: dk, title, domain, weight: w * 0.72, reason_kind: rk, co_recall_count: co, via_id: Some(h1.id.clone()) });
                        per_h1 += 1;
                        if per_h1 >= 3 || hop2.len() >= h2_cap { break; }
                    }
                }
            }
            Ok(StarAssociationsResponse { id: id.to_string(), kind: kind.to_string(), self_anchored, hop1, hop2 })
        })?)
    }

    /// Top high-weight skeleton edges (prioritizing `evolution` & `self_anchor`) for `/galaxy`.
    pub fn load_galaxy_skeleton_edges(&self, owner_id: &str, limit: usize) -> Result<Vec<SkeletonEdge>, MemoryError> {
        let _ = self.ensure_associations_current(owner_id);
        let cap = limit.clamp(1, 2_000);
        Ok(self.db.with_conn(|conn| {
            let mut out = Vec::new();
            let mut seen: HashSet<(String, String)> = HashSet::new();
            let mut st = conn.prepare(
                "SELECT src_id, dst_id, weight, reason_kind FROM memory_associations WHERE owner_id=?1
                 ORDER BY CASE WHEN reason_kind='evolution' THEN 0 WHEN reason_kind='self_anchor' THEN 1 ELSE 2 END, weight DESC LIMIT ?2",
            )?;
            for (s, d, w, rk) in st
                .query_map(params![owner_id, (cap * 2) as i64], |r| Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?, r.get::<_, f64>(2)?, r.get::<_, String>(3)?)))?
                .flatten()
            {
                let key = if s <= d { (s.clone(), d.clone()) } else { (d.clone(), s.clone()) };
                if !seen.insert(key) { continue; }
                out.push(SkeletonEdge(s, d, (w.clamp(0.05, 1.0) * 100.0).round() as u8, reason_to_code(&rk)));
                if out.len() >= cap { break; }
            }
            Ok(out)
        })?)
    }
}

fn lookup_star_meta_for_fallback(conn: &Connection, owner_id: &str, kind: &str, id: &str) -> Option<(String, String, String)> {
    if !kind.is_empty() && kind != "cognition" && kind != "event" {
        if let Ok(row) = conn.query_row(
            "SELECT topic_key, domain, text FROM memories WHERE owner_id=?1 AND kind=?2 AND id=?3",
            params![owner_id, kind, id],
            |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)),
        ) {
            return Some(row);
        }
    }
    conn.query_row("SELECT topic_key, domain, text FROM memories WHERE owner_id=?1 AND id=?2 LIMIT 1", params![owner_id, id], |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?))).ok()
        .or_else(|| conn.query_row("SELECT '', '世界观与洞察', content FROM world_cognitions WHERE owner_id=?1 AND id=?2 LIMIT 1", params![owner_id, id], |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?))).ok())
        .or_else(|| conn.query_row("SELECT 'event', '共同经历', content FROM world_events WHERE owner_id=?1 AND id=?2 LIMIT 1", params![owner_id, id], |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?))).ok())
}

fn query_diverse_domain_peers(
    conn: &Connection,
    owner_id: &str,
    domain: &str,
    exclude_topic: &str,
    exclude_id: &str,
    limit: usize,
) -> Vec<(String, String, String)> {
    if domain.is_empty() || limit == 0 {
        return Vec::new();
    }
    let mut topics = Vec::new();
    if let Ok(mut st) = conn.prepare(
        "SELECT DISTINCT topic_key FROM memories
         WHERE owner_id=?1 AND domain=?2 AND topic_key != ?3
         LIMIT ?4",
    ) {
        for tk in st
            .query_map(params![owner_id, domain, exclude_topic, (limit as i64).min(24)], |r| r.get::<_, String>(0))
            .ok()
            .into_iter()
            .flatten()
            .flatten()
        {
            topics.push(tk);
        }
    }
    let mut out = Vec::with_capacity(topics.len());
    if let Ok(mut st_row) = conn.prepare(
        "SELECT kind, id, text FROM memories
         WHERE owner_id=?1 AND topic_key=?2 AND id != ?3 AND status != 'deleted' AND expired=0
         LIMIT 1",
    ) {
        for tk in topics {
            if let Ok(row) = st_row.query_row(params![owner_id, tk, exclude_id], |r| {
                Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?, r.get::<_, String>(2)?))
            }) {
                out.push(row);
            }
        }
    }
    out
}

fn resolve_star_title_domain(conn: &Connection, owner_id: &str, kind: &str, id: &str) -> (String, String) {
    if kind == "cognition" || id.starts_with("cog-") {
        if let Ok((content, tk, ct)) = conn.query_row(
            "SELECT content, target_kind, content_type FROM world_cognitions WHERE owner_id=?1 AND id=?2",
            params![owner_id, id], |r| Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?, r.get::<_, String>(2)?)),
        ) {
            let ti = weft_core::derive_topic_from_text(&content, weft_core::MemoryLayer::Profile, None);
            let dom = if tk == "world" || ct == "world_knowledge" { "认知的世界".into() }
                else if tk == "assistant" { "世界观与洞察".into() }
                else { weft_core::classify_memory_domain(&content, &ti.topic, weft_core::MemoryLayer::Profile) };
            return (weft_core::derive_star_title(&content, &ti.topic, false), dom);
        }
    }
    if kind == "event" || id.starts_with("wev-") || id.starts_with("evt-") {
        if let Ok(content) = conn.query_row("SELECT content FROM world_events WHERE owner_id=?1 AND id=?2", params![owner_id, id], |r| r.get::<_, String>(0)) {
            return (weft_core::derive_star_title(&content, "共同经历", false), "共同经历".into());
        }
    }
    if !kind.is_empty() {
        if let Ok((text, topic, domain, secret)) = conn.query_row(
            "SELECT text, topic, domain, secret FROM memories WHERE owner_id=?1 AND kind=?2 AND id=?3",
            params![owner_id, kind, id], |r| Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?, r.get::<_, String>(2)?, r.get::<_, i64>(3)? != 0)),
        ) {
            return (weft_core::derive_star_title(&text, &topic, secret), domain);
        }
    }
    if let Ok((text, topic, domain, secret)) = conn.query_row(
        "SELECT text, topic, domain, secret FROM memories WHERE owner_id=?1 AND id=?2 LIMIT 1",
        params![owner_id, id], |r| Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?, r.get::<_, String>(2)?, r.get::<_, i64>(3)? != 0)),
    ) {
        return (weft_core::derive_star_title(&text, &topic, secret), domain);
    }
    ("相关记忆".into(), "个人与生活".into())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{AddManualInput, RecordEvidenceInput, UpsertCognitionInput};
    use weft_storage::WeftDb;

    #[test]
    fn wuxi_self_memory_is_anchored_to_center_and_linked_to_workplace() {
        let db = WeftDb::open_in_memory().unwrap();
        let svc = MemoryService::new(db);
        let owner = "owner-assoc-wuxi";
        let m_home = svc.add_manual(owner, AddManualInput { text: "本人在江苏无锡".into(), explicit: Some(true), ..Default::default() }).unwrap();
        let m_work = svc.add_manual(owner, AddManualInput { text: "目前在无锡大普公司工作".into(), explicit: Some(true), ..Default::default() }).unwrap();
        let m_other = svc.add_manual(owner, AddManualInput { text: "喜欢用深空黑看星图".into(), explicit: Some(true), ..Default::default() }).unwrap();

        assert!(svc.rebuild_associations(owner).unwrap() > 0);
        let assoc = svc.get_star_associations(owner, &m_home.kind, &m_home.id, 9, 10).unwrap();
        assert!(assoc.self_anchored, "本人在江苏无锡 MUST be explicitly anchored to center 我!");
        assert!(assoc.hop1.iter().any(|e| e.id == m_work.id), "本人在江苏无锡 MUST link directly to 无锡大普工作!");

        svc.record_co_recall(owner, &[(m_home.kind.clone(), m_home.id.clone()), (m_other.kind.clone(), m_other.id.clone())]).unwrap();
        let after = svc.get_star_associations(owner, &m_home.kind, &m_home.id, 9, 10).unwrap();
        assert!(after.hop1.iter().find(|e| e.id == m_other.id).unwrap().co_recall_count >= 1);
    }

    #[test]
    fn evolution_transition_produces_evolution_association_edge() {
        let db = WeftDb::open_in_memory().unwrap();
        let svc = MemoryService::new(db);
        let owner = "owner-assoc-evo";
        let ev1 = svc.record_world_evidence(owner, RecordEvidenceInput { source_kind: "chat".into(), raw_content: "喜欢浅色界面".into(), ..Default::default() }).unwrap();
        let ev2 = svc.record_world_evidence(owner, RecordEvidenceInput { source_kind: "chat".into(), raw_content: "星图改成纯深空不要白色".into(), ..Default::default() }).unwrap();
        let c1 = svc.upsert_world_cognition(owner, UpsertCognitionInput { content: "星图偏好浅色界面".into(), evidence_ids: vec![ev1.id], ..Default::default() }).unwrap();
        let c2 = svc.transition_world_cognition(
            owner, &c1, "supersede",
            Some(UpsertCognitionInput { content: "星图全屏锁定纯深空模式".into(), evidence_ids: vec![ev2.id.clone()], ..Default::default() }),
            "user_updated_preference", Some(&ev2.id),
        ).unwrap().unwrap();
        let _ = svc.rebuild_associations(owner).unwrap();
        let assoc = svc.get_star_associations(owner, "cognition", &c2, 9, 10).unwrap();
        assert!(assoc.hop1.iter().any(|e| e.id == c1 && e.reason_kind == "evolution"));
    }

    #[test]
    fn hop1_enforces_title_diversity_and_excludes_self_title() {
        let db = WeftDb::open_in_memory().unwrap();
        let svc = MemoryService::new(db);
        let owner = "owner-assoc-div";
        let anchor = svc.add_manual(owner, AddManualInput { text: "纯 Rust 单进程引擎项目架构".into(), topic: Some("纯 Rust 单进程引擎".into()), explicit: Some(true), ..Default::default() }).unwrap();
        for i in 0..5 {
            svc.add_manual(owner, AddManualInput { text: format!("Rust 纯单进程内核项目第 {i} 次调优记录"), topic: Some("Rust 纯单进程内核".into()), explicit: Some(true), ..Default::default() }).unwrap();
        }
        for t in ["自主 Agent 执行内核", "SQLite WAL 与 FTS5", "MCP 与 SKILL 协议", "Tauri 2 桌面体验"] {
            svc.add_manual(owner, AddManualInput { text: format!("{t} 的项目架构与工程实践"), topic: Some(t.into()), explicit: Some(true), ..Default::default() }).unwrap();
        }
        let _ = svc.rebuild_associations(owner).unwrap();
        let assoc = svc.get_star_associations(owner, &anchor.kind, &anchor.id, 6, 6).unwrap();
        let titles: Vec<String> = assoc.hop1.iter().map(|e| e.title.to_lowercase()).collect();
        let unique: HashSet<&String> = titles.iter().collect();
        assert_eq!(titles.len(), unique.len(), "hop1 MUST NOT contain duplicate-title spam: {:?}", titles);
        assert!(unique.len() >= 4, "hop1 should surface diverse domain peers: {:?}", titles);
    }
}
