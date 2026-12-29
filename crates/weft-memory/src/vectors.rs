//! Lightweight zero-dependency semantic vector index inside SQLite.
//! Computes deterministic 256-dim normalized character-ngram + token-hash projections
//! for CJK & Latin text and stores compact f32 BLOBs in `memory_vectors` for hybrid recall.

use rusqlite::{params, Connection};
use std::collections::{HashMap, HashSet};

const DIM: usize = 256;

/// General bilingual concept clusters bridging natural Chinese/English paraphrases that share
/// zero characters (e.g. "饮品/饮料" <-> "冷萃拿铁/美式/乌龙茶", "IP/地址" <-> "服务器/树莓派",
/// "排版/格式忌讳" <-> "不要用 emoji/克制风格").
const CONCEPT_CLUSTERS: &[(&str, &[&str])] = &[
    ("concept:beverage", &["饮品", "饮料", "喝", "咖啡", "拿铁", "美式", "冷萃", "摩卡", "卡布奇诺", "乌龙", "绿茶", "红茶", "普洱", "奶茶", "果汁", "气泡水", "可乐", "苏打", "茶饮", "coffee", "tea", "latte", "drink", "beverage"]),
    ("concept:food_diet", &["饮食", "爱吃", "不吃", "忌口", "过敏", "口味", "辣", "甜", "咸", "海鲜", "花生", "牛奶", "乳糖", "素食", "早餐", "午饭", "晚饭", "外卖", "零食", "food", "allergy", "diet"]),
    ("concept:writing_style", &["排版", "格式", "文风", "写作", "风格", "语气", "措辞", "忌讳", "禁忌", "规范", "emoji", "表情符号", "表情", "颜文字", "markdown", "简洁", "克制", "正式", "口语", "纯白", "审美", "模板", "文档"]),
    ("concept:network_server", &["地址", "ip", "内网", "局域网", "服务器", "主机", "树莓派", "raspberry", "nas", "vps", "端口", "ssh", "域名", "代理", "节点", "路由器", "网关", "192.168.", "10.", "172.", "server", "host"]),
    ("concept:devices_os", &["设备", "电脑", "主机", "笔记本", "台式机", "显卡", "gpu", "cpu", "内存", "手机", "平板", "手表", "windows", "linux", "ubuntu", "arch", "macos", "android", "iphone", "ipad", "coloros", "oppo"]),
    ("concept:project_code", &["项目", "代号", "课题", "仓库", "代码", "架构", "语言", "框架", "技术栈", "rust", "python", "typescript", "tauri", "react", "swift", "kotlin", "版本", "分支", "里程碑", "project", "codename"]),
    ("concept:identity_name", &["称呼", "叫我", "喊我", "昵称", "名字", "外号", "小名", "生日", "年生", "年龄", "星座", "职业", "身份", "call me", "name", "nickname"]),
    ("concept:preference", &["偏好", "喜好", "习惯", "喜欢", "最爱", "常用", "讨厌", "不喜欢", "反感", "忌讳", "禁止", "不要", "别用", "prefer", "favorite", "dislike", "avoid"]),
    ("concept:people_relation", &["家人", "父母", "爸爸", "妈妈", "伴侣", "老婆", "老公", "对象", "女友", "男友", "朋友", "同事", "老板", "导师", "同学", "医生", "联系人", "关系"]),
    ("concept:health_sleep", &["健康", "睡眠", "作息", "熬夜", "早睡", "起床", "运动", "健身", "跑步", "步数", "心率", "体重", "体检", "吃药", "生病", "health", "sleep", "workout"]),
    ("concept:location_travel", &["城市", "住址", "住在", "老家", "地址", "公司", "办公", "出差", "航班", "高铁", "时区", "北京", "上海", "深圳", "广州", "杭州", "成都", "武汉", "南京", "香港"]),
    ("concept:ai_tools", &["模型", "大模型", "llm", "qwen", "gemini", "claude", "gpt", "deepseek", "codex", "strata", "ollama", "vllm", "mcp", "skill", "配额", "额度", "上下文", "缓存"]),
];

pub fn matched_concept_tags(text: &str) -> HashSet<&'static str> {
    let lower = text.trim().to_lowercase();
    let mut tags = HashSet::new();
    if lower.is_empty() {
        return tags;
    }
    for (tag, keywords) in CONCEPT_CLUSTERS {
        if keywords.iter().any(|kw| lower.contains(kw)) {
            tags.insert(*tag);
        }
    }
    tags
}

pub fn ensure_vectors_table(conn: &Connection) -> Result<(), rusqlite::Error> {
    conn.execute_batch(
        r#"
        CREATE TABLE IF NOT EXISTS memory_vectors (
            owner_id TEXT NOT NULL,
            kind TEXT NOT NULL,
            id TEXT NOT NULL,
            dim INTEGER NOT NULL,
            vec_blob BLOB NOT NULL,
            updated_at TEXT NOT NULL,
            PRIMARY KEY (owner_id, kind, id)
        );
        "#,
    )
}

fn fnv1a_hash(bytes: &[u8], seed: u64) -> u64 {
    let mut h = 0xcbf29ce484222325u64 ^ seed;
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    h
}

/// Embed Chinese/English text into a unit-normalized 256-dim feature vector
/// capturing character unigrams (CJK), character bigrams/trigrams, and word stems.
pub fn embed_text_256(text: &str) -> [f32; DIM] {
    let mut vec = [0.0f32; DIM];
    let lower = text.trim().to_lowercase();
    if lower.is_empty() {
        return vec;
    }

    let chars: Vec<char> = lower
        .chars()
        .filter(|c| c.is_alphanumeric() || ('\u{4e00}'..='\u{9fff}').contains(c))
        .collect();

    // 1. CJK unigrams + bigrams + trigrams
    for (i, &ch) in chars.iter().enumerate() {
        if ('\u{4e00}'..='\u{9fff}').contains(&ch) {
            let mut b = [0u8; 4];
            let s = ch.encode_utf8(&mut b);
            let h = fnv1a_hash(s.as_bytes(), 0x11);
            let idx = (h as usize) % DIM;
            let sign = if (h >> 8) & 1 == 0 { 1.0 } else { -1.0 };
            vec[idx] += sign * 0.9;
        }
        if i + 1 < chars.len() {
            let pair: String = chars[i..=i + 1].iter().collect();
            let h = fnv1a_hash(pair.as_bytes(), 0x22);
            let idx = (h as usize) % DIM;
            let sign = if (h >> 8) & 1 == 0 { 1.0 } else { -1.0 };
            vec[idx] += sign * 1.4;
        }
        if i + 2 < chars.len() {
            let tri: String = chars[i..=i + 2].iter().collect();
            let h = fnv1a_hash(tri.as_bytes(), 0x33);
            let idx = (h as usize) % DIM;
            let sign = if (h >> 8) & 1 == 0 { 1.0 } else { -1.0 };
            vec[idx] += sign * 1.7;
        }
    }

    // 2. Latin/alphanumeric whole tokens
    for tok in lower.split(|c: char| !c.is_ascii_alphanumeric()) {
        if tok.len() >= 2 {
            let h = fnv1a_hash(tok.as_bytes(), 0x44);
            let idx = (h as usize) % DIM;
            let sign = if (h >> 8) & 1 == 0 { 1.0 } else { -1.0 };
            vec[idx] += sign * 2.0;
        }
    }

    // 3. Semantic concept-cluster projections (bridges Chinese synonyms/paraphrases)
    for tag in matched_concept_tags(&lower) {
        let h1 = fnv1a_hash(tag.as_bytes(), 0x55);
        let idx1 = (h1 as usize) % DIM;
        let sign1 = if (h1 >> 8) & 1 == 0 { 1.0 } else { -1.0 };
        vec[idx1] += sign1 * 2.8;
        let h2 = fnv1a_hash(tag.as_bytes(), 0x66);
        let idx2 = (h2 as usize) % DIM;
        let sign2 = if (h2 >> 8) & 1 == 0 { 1.0 } else { -1.0 };
        vec[idx2] += sign2 * 2.2;
    }

    // L2 normalize
    let norm: f32 = vec.iter().map(|x| x * x).sum::<f32>().sqrt();
    if norm > 1e-6 {
        for x in &mut vec {
            *x /= norm;
        }
    }
    vec
}

pub fn encode_f32_le(v: &[f32; DIM]) -> Vec<u8> {
    let mut out = Vec::with_capacity(DIM * 4);
    for &x in v {
        out.extend_from_slice(&x.to_le_bytes());
    }
    out
}

pub fn cosine_blob(query_vec: &[f32; DIM], blob: &[u8]) -> f32 {
    if blob.len() != DIM * 4 {
        return 0.0;
    }
    let mut dot = 0.0f32;
    for (i, chunk) in blob.chunks_exact(4).enumerate() {
        let val = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
        dot += query_vec[i] * val;
    }
    dot.clamp(0.0, 1.0)
}

pub fn upsert_memory_vector(
    conn: &Connection,
    owner_id: &str,
    kind: &str,
    id: &str,
    text: &str,
    updated_at: &str,
) {
    let _ = ensure_vectors_table(conn);
    let vec = embed_text_256(text);
    let blob = encode_f32_le(&vec);
    let _ = conn.execute(
        "INSERT OR REPLACE INTO memory_vectors (owner_id, kind, id, dim, vec_blob, updated_at)
         VALUES (?1, ?2, ?3, ?4, ?5, ?6)",
        params![owner_id, kind, id, DIM as i64, blob, updated_at],
    );
}

pub fn delete_memory_vector(conn: &Connection, owner_id: &str, kind: &str, id: &str) {
    let _ = ensure_vectors_table(conn);
    let _ = conn.execute(
        "DELETE FROM memory_vectors WHERE owner_id = ?1 AND kind = ?2 AND id = ?3",
        params![owner_id, kind, id],
    );
}

pub fn semantic_scores_for_owner(
    conn: &Connection,
    owner_id: &str,
    query: &str,
) -> HashMap<(String, String), f32> {
    let mut out = HashMap::new();
    let q = query.trim();
    if q.is_empty() {
        return out;
    }
    let _ = ensure_vectors_table(conn);
    let q_vec = embed_text_256(q);
    if let Ok(mut stmt) = conn.prepare(
        "SELECT kind, id, vec_blob FROM memory_vectors WHERE owner_id = ?1",
    ) {
        if let Ok(rows) = stmt.query_map(params![owner_id], |r| {
            Ok((
                r.get::<_, String>(0)?,
                r.get::<_, String>(1)?,
                r.get::<_, Vec<u8>>(2)?,
            ))
        }) {
            for row in rows.flatten() {
                let score = cosine_blob(&q_vec, &row.2);
                if score > 0.14 {
                    out.insert((row.0, row.1), score);
                }
            }
        }
    }
    out
}

pub fn backfill_missing_vectors(conn: &Connection, owner_id: &str) -> usize {
    let _ = ensure_vectors_table(conn);
    let mut inserted = 0usize;

    let durable_missing: Vec<(String, String, String, String)> = conn
        .prepare(
            "SELECT m.kind, m.id, m.topic || ' ' || m.text || ' ' || COALESCE(m.tags_json, ''), m.updated_at
             FROM memories m
             WHERE m.owner_id = ?1
               AND m.kind != 'episode'
               AND NOT EXISTS (
                   SELECT 1 FROM memory_vectors v
                   WHERE v.owner_id = m.owner_id AND v.kind = m.kind AND v.id = m.id
               )
             LIMIT 500",
        )
        .and_then(|mut st| {
            let rows = st.query_map(params![owner_id], |r| {
                Ok((
                    r.get::<_, String>(0)?,
                    r.get::<_, String>(1)?,
                    r.get::<_, String>(2)?,
                    r.get::<_, String>(3)?,
                ))
            })?;
            Ok(rows.filter_map(Result::ok).collect())
        })
        .unwrap_or_default();

    for (kind, id, text, updated_at) in durable_missing {
        upsert_memory_vector(conn, owner_id, &kind, &id, &text, &updated_at);
        inserted += 1;
    }

    let ep_missing: Vec<(String, String, String)> = conn
        .prepare(
            "SELECT e.id, e.topic || ' ' || e.user_quote || ' ' || e.summary, e.updated_at
             FROM episodes e
             WHERE e.owner_id = ?1
               AND NOT EXISTS (
                   SELECT 1 FROM memory_vectors v
                   WHERE v.owner_id = e.owner_id AND v.kind = 'episode' AND v.id = e.id
               )
             LIMIT 500",
        )
        .and_then(|mut st| {
            let rows = st.query_map(params![owner_id], |r| {
                Ok((
                    r.get::<_, String>(0)?,
                    r.get::<_, String>(1)?,
                    r.get::<_, String>(2)?,
                ))
            })?;
            Ok(rows.filter_map(Result::ok).collect())
        })
        .unwrap_or_default();

    for (id, text, updated_at) in ep_missing {
        upsert_memory_vector(conn, owner_id, "episode", &id, &text, &updated_at);
        inserted += 1;
    }
    inserted
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn semantic_vectors_score_related_cjk_and_latin_higher() {
        let a = embed_text_256("平时喜欢用纯白极简界面看记忆星图");
        let b = encode_f32_le(&embed_text_256("纯白界面记忆星图偏好"));
        let c = encode_f32_le(&embed_text_256("明天上午十点机场航班登机口"));
        let sim_related = cosine_blob(&a, &b);
        let sim_unrelated = cosine_blob(&a, &c);
        assert!(sim_related > sim_unrelated + 0.15);
    }
}
