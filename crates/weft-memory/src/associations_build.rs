//! 5D Association Graph Builder (`memory_associations` population & incremental refresh).

use crate::vectors::{embed_text_256, matched_concept_tags};
use crate::world_admission::is_self_anchored_text;
use rusqlite::{params, Connection};
use std::collections::{HashMap, HashSet};

pub(crate) const MAX_EDGES_PER_STAR: usize = 16;
pub(crate) const EXACT_GRAPH_MAX_NODES: usize = 2_400;

struct StarNode {
    kind: String,
    id: String,
    domain: String,
    topic_key: String,
    session_id: String,
    self_anchored: bool,
    ev_ids: HashSet<String>,
    tokens: HashSet<String>,
    concepts: HashSet<&'static str>,
    vec256: [f32; 256],
    onnx_vec: Option<Vec<f32>>,
}

pub(crate) fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    if a.len() != b.len() || a.is_empty() {
        return 0.0;
    }
    a.iter().zip(b.iter()).map(|(x, y)| x * y).sum::<f32>().clamp(0.0, 1.0)
}

fn decode_f32_le(blob: &[u8]) -> Option<Vec<f32>> {
    if blob.len() < 16 || blob.len() % 4 != 0 {
        return None;
    }
    Some(
        blob.chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect(),
    )
}

fn extract_sig_tokens(text: &str) -> HashSet<String> {
    const STOP: &[&str] = &[
        "用户", "自己", "已经", "需要", "可以", "这个", "那个", "进行", "支持", "使用",
        "平时", "一般", "希望", "喜欢", "偏好", "相关", "通过", "以及", "因为", "所以",
        "默认", "主要", "记录", "助手", "对话", "内容", "信息", "方式", "模式", "时候",
    ];
    let low = text.to_lowercase();
    let mut out = HashSet::new();
    for tok in low.split(|c: char| !c.is_ascii_alphanumeric()) {
        if tok.len() >= 3 {
            out.insert(tok.to_string());
        }
    }
    let cjk: Vec<char> = low.chars().filter(|c| ('\u{4e00}'..='\u{9fff}').contains(c)).collect();
    for win in cjk.windows(2) {
        let bi: String = win.iter().collect();
        if !STOP.contains(&bi.as_str()) {
            out.insert(bi);
        }
    }
    out
}

fn score_pair(a: &StarNode, b: &StarNode) -> (f32, &'static str) {
    let mut best_w = 0.0f32;
    let mut best_reason = "semantic";
    if !a.ev_ids.is_empty() && a.ev_ids.intersection(&b.ev_ids).next().is_some() {
        best_w = best_w.max(0.78);
        best_reason = "evidence";
    } else if !a.session_id.is_empty() && a.session_id == b.session_id {
        best_w = best_w.max(0.56);
        best_reason = "evidence";
    }
    let mut sem_score = if let (Some(va), Some(vb)) = (&a.onnx_vec, &b.onnx_vec) {
        let cos = dot_f32(va, vb);
        if cos >= 0.54 { ((cos - 0.45) / 0.55).clamp(0.28, 0.90) } else { 0.0 }
    } else {
        let cos256 = dot_f32(&a.vec256, &b.vec256);
        if cos256 >= 0.30 { ((cos256 - 0.18) / 0.82).clamp(0.22, 0.80) } else { 0.0 }
    };
    let tok_hits = a.tokens.intersection(&b.tokens).count();
    let concept_hits = a.concepts.intersection(&b.concepts).count();
    if tok_hits >= 1 {
        sem_score = sem_score.max((0.34 + (tok_hits.min(5) as f32) * 0.11).min(0.84));
    }
    if concept_hits >= 1 {
        sem_score = (sem_score + (concept_hits.min(3) as f32) * 0.08).min(0.88);
    }
    if sem_score > best_w {
        best_w = sem_score;
        best_reason = "semantic";
    }
    if !a.topic_key.is_empty() && a.topic_key == b.topic_key && a.topic_key != "general" {
        let tw = (best_w + 0.22).max(0.46).min(0.86);
        if tw > best_w {
            best_w = tw;
            if best_w < 0.52 { best_reason = "topic"; }
        }
    } else if a.domain == b.domain && best_w >= 0.24 {
        best_w = (best_w + 0.06).min(0.90);
    }
    (best_w, best_reason)
}

fn load_star_nodes(conn: &Connection, owner_id: &str, max_nodes: usize) -> rusqlite::Result<Vec<StarNode>> {
    let mut onnx_map: HashMap<(String, String), Vec<f32>> = HashMap::new();
    let _ = crate::semantic_index::ensure_semantic_vectors_table(conn);
    if let Ok(mut st) = conn.prepare("SELECT kind, id, vec_blob FROM semantic_vectors WHERE owner_id=?1") {
        for (k, id, blob) in st
            .query_map(params![owner_id], |r| Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?, r.get::<_, Vec<u8>>(2)?)))?
            .flatten()
        {
            if let Some(v) = decode_f32_le(&blob) {
                let nk = if k == "world_cognition" { "cognition".into() } else if k == "world_event" { "event".into() } else { k };
                onnx_map.insert((nk, id), v);
            }
        }
    }
    let mut ev_map: HashMap<String, HashSet<String>> = HashMap::new();
    if let Ok(mut st) = conn.prepare("SELECT item_id, evidence_id FROM world_item_evidence WHERE owner_id=?1") {
        for (iid, eid) in st
            .query_map(params![owner_id], |r| Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?)))?
            .flatten()
        {
            ev_map.entry(iid).or_default().insert(eid);
        }
    }

    let mut nodes = Vec::new();
    let mut seen = HashSet::new();
    {
        let mut st = conn.prepare(
            "SELECT id, target_kind, target_id, content, content_type, pinned
             FROM world_cognitions
             WHERE owner_id=?1 AND status IN ('active','current','superseded','refined','expired')
               AND archived_at IS NULL AND muted_at IS NULL
             ORDER BY CASE WHEN invalid_at IS NULL THEN 0 ELSE 1 END, pinned DESC, updated_at DESC LIMIT ?2",
        )?;
        for (id, tk, tid, content, ct, pinned) in st
            .query_map(params![owner_id, max_nodes as i64], |r| {
                Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?, r.get::<_, String>(2)?, r.get::<_, String>(3)?, r.get::<_, String>(4)?, r.get::<_, i64>(5)? != 0))
            })?
            .flatten()
        {
            if !seen.insert(id.clone()) { continue; }
            let ti = weft_core::derive_topic_from_text(&content, weft_core::MemoryLayer::Profile, None);
            let domain = if tk == "world" || ct == "world_knowledge" { "认知的世界".into() }
                else if tk == "assistant" { "世界观与洞察".into() }
                else { weft_core::classify_memory_domain(&content, &ti.topic, weft_core::MemoryLayer::Profile) };
            let self_anchored = (tid == "self" && (pinned || is_self_anchored_text(&content))) || is_self_anchored_text(&content);
            let onnx_vec = onnx_map.remove(&("cognition".into(), id.clone()));
            let ev_ids = ev_map.remove(&id).unwrap_or_default();
            nodes.push(StarNode {
                kind: "cognition".into(), id, domain, topic_key: ti.topic_key, session_id: String::new(),
                self_anchored, ev_ids, tokens: extract_sig_tokens(&content), concepts: matched_concept_tags(&content),
                vec256: embed_text_256(&content), onnx_vec,
            });
        }
    }
    let ev_cap = max_nodes.saturating_sub(nodes.len()).min(800);
    if ev_cap > 0 {
        let mut st = conn.prepare(
            "SELECT id, event_type, content FROM world_events
             WHERE owner_id=?1 AND invalid_at IS NULL AND archived_at IS NULL AND muted_at IS NULL
             ORDER BY occurred_at DESC LIMIT ?2",
        )?;
        for (id, etype, content) in st
            .query_map(params![owner_id, ev_cap as i64], |r| Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?, r.get::<_, String>(2)?)))?
            .flatten()
        {
            if !seen.insert(id.clone()) { continue; }
            let onnx_vec = onnx_map.remove(&("event".into(), id.clone()));
            let ev_ids = ev_map.remove(&id).unwrap_or_default();
            nodes.push(StarNode {
                kind: "event".into(), id, domain: "共同经历".into(), topic_key: format!("event-{etype}"),
                session_id: String::new(), self_anchored: false, ev_ids,
                tokens: extract_sig_tokens(&content), concepts: matched_concept_tags(&content),
                vec256: embed_text_256(&content), onnx_vec,
            });
        }
    }
    let mem_cap = max_nodes.saturating_sub(nodes.len());
    if mem_cap > 0 {
        let mut st = conn.prepare(
            "SELECT kind, id, domain, topic_key, text, COALESCE(json_extract(source_json, '$.sessionId'), ''), pinned
             FROM memories
             WHERE owner_id=?1 AND kind != 'episode' AND status != 'deleted'
               AND current_state NOT IN ('retracted','superseded') AND expired=0 AND allow_local_read=1
             ORDER BY pinned DESC, updated_at DESC LIMIT ?2",
        )?;
        for (kind, id, domain, topic_key, text, session_id, pinned) in st
            .query_map(params![owner_id, mem_cap as i64], |r| {
                Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?, r.get::<_, String>(2)?, r.get::<_, String>(3)?, r.get::<_, String>(4)?, r.get::<_, String>(5)?, r.get::<_, i64>(6)? != 0))
            })?
            .flatten()
        {
            if !seen.insert(id.clone()) { continue; }
            let self_anchored = pinned || is_self_anchored_text(&text);
            let onnx_vec = onnx_map.remove(&(kind.clone(), id.clone()));
            nodes.push(StarNode {
                kind, id, domain, topic_key, session_id, self_anchored, ev_ids: HashSet::new(),
                tokens: extract_sig_tokens(&text), concepts: matched_concept_tags(&text),
                vec256: embed_text_256(&text), onnx_vec,
            });
        }
    }
    Ok(nodes)
}

pub(crate) fn rebuild_associations_conn(conn: &mut Connection, owner_id: &str, now: &str) -> rusqlite::Result<usize> {
    let nodes = load_star_nodes(conn, owner_id, EXACT_GRAPH_MAX_NODES)?;
    if nodes.is_empty() {
        return Ok(0);
    }

    let mut prior_co: HashMap<(String, String), i64> = HashMap::new();
    {
        let mut st = conn.prepare(
            "SELECT src_id, dst_id, co_recall_count FROM memory_associations
             WHERE owner_id=?1 AND co_recall_count > 0",
        )?;
        for (s, d, c) in st
            .query_map(params![owner_id], |r| Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?, r.get::<_, i64>(2)?)))?
            .flatten()
        {
            prior_co.insert((s, d), c);
        }
    }

    let mut edges_by_idx: Vec<Vec<(String, String, f32, &'static str)>> = vec![Vec::new(); nodes.len()];
    let mut id_to_idx: HashMap<&str, usize> = HashMap::with_capacity(nodes.len());
    for (i, n) in nodes.iter().enumerate() {
        id_to_idx.insert(n.id.as_str(), i);
        if n.self_anchored {
            edges_by_idx[i].push(("center".into(), "me".into(), 0.90, "self_anchor"));
        }
    }

    // Signal 1: explicit `world_transitions` evolution lineage (`prior <-> replacement`)
    if let Ok(mut st) = conn.prepare(
        "SELECT prior_item_id, replacement_item_id FROM world_transitions
         WHERE owner_id=?1 AND object_kind='cognition' AND replacement_item_id IS NOT NULL",
    ) {
        for (p, r) in st
            .query_map(params![owner_id], |r| Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?)))?
            .flatten()
        {
            if let (Some(&pi), Some(&ri)) = (id_to_idx.get(p.as_str()), id_to_idx.get(r.as_str())) {
                if pi != ri {
                    edges_by_idx[pi].push((nodes[ri].kind.clone(), nodes[ri].id.clone(), 0.96, "evolution"));
                    edges_by_idx[ri].push((nodes[pi].kind.clone(), nodes[pi].id.clone(), 0.96, "evolution"));
                }
            }
        }
    }

    let n_len = nodes.len();
    if n_len <= 900 {
        for i in 0..n_len {
            for j in (i + 1)..n_len {
                let (mut w, mut reason) = score_pair(&nodes[i], &nodes[j]);
                if let Some(&co) = prior_co.get(&(nodes[i].id.clone(), nodes[j].id.clone())) {
                    w = (w + 0.18 * (1.0 + co as f32).ln()).min(0.99);
                    if reason != "evolution" && w >= 0.45 { reason = "co_recall"; }
                }
                if w >= 0.30 {
                    edges_by_idx[i].push((nodes[j].kind.clone(), nodes[j].id.clone(), w, reason));
                    edges_by_idx[j].push((nodes[i].kind.clone(), nodes[i].id.clone(), w, reason));
                }
            }
        }
    } else {
        let mut buckets: HashMap<String, Vec<usize>> = HashMap::new();
        for (i, n) in nodes.iter().enumerate() {
            buckets.entry(format!("t:{}", n.topic_key)).or_default().push(i);
            buckets.entry(format!("d:{}", n.domain)).or_default().push(i);
            for tok in n.tokens.iter().take(4) {
                buckets.entry(format!("k:{tok}")).or_default().push(i);
            }
        }
        let mut visited_pairs: HashSet<(usize, usize)> = HashSet::new();
        for group in buckets.values() {
            let cap = group.len().min(36);
            for a in 0..cap {
                for b in (a + 1)..cap {
                    let (i, j) = if group[a] < group[b] { (group[a], group[b]) } else { (group[b], group[a]) };
                    if !visited_pairs.insert((i, j)) { continue; }
                    let (mut w, reason) = score_pair(&nodes[i], &nodes[j]);
                    if let Some(&co) = prior_co.get(&(nodes[i].id.clone(), nodes[j].id.clone())) {
                        w = (w + 0.18 * (1.0 + co as f32).ln()).min(0.99);
                    }
                    if w >= 0.32 {
                        edges_by_idx[i].push((nodes[j].kind.clone(), nodes[j].id.clone(), w, reason));
                        edges_by_idx[j].push((nodes[i].kind.clone(), nodes[i].id.clone(), w, reason));
                    }
                }
            }
        }
    }

    let tx = conn.transaction()?;
    tx.execute("DELETE FROM memory_associations WHERE owner_id=?1", params![owner_id])?;
    let mut written = 0usize;
    for (i, mut list) in edges_by_idx.into_iter().enumerate() {
        list.sort_by(|a, b| b.2.total_cmp(&a.2));
        let mut dedup: HashSet<String> = HashSet::new();
        for (dk, did, w, rk) in list {
            if !dedup.insert(did.clone()) { continue; }
            let co = prior_co.get(&(nodes[i].id.clone(), did.clone())).copied().unwrap_or(0);
            tx.execute(
                "INSERT OR REPLACE INTO memory_associations
                    (owner_id, src_kind, src_id, dst_kind, dst_id, weight, reason_kind, co_recall_count, updated_at)
                 VALUES (?1,?2,?3,?4,?5,?6,?7,?8,?9)",
                params![owner_id, nodes[i].kind, nodes[i].id, dk, did, w as f64, rk, co, now],
            )?;
            written += 1;
            if dedup.len() >= MAX_EDGES_PER_STAR { break; }
        }
    }
    tx.commit()?;
    Ok(written)
}
