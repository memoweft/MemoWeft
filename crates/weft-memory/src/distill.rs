//! Pure-Rust natural-conversation implicit memory distillation (Phase 6D).
//!
//! Absorbs MemoWeft's principle-based background memory formation without requiring
//! Python or extra LLM calls that would evict local Strata KV cache:
//! - Extracts durable personal facts, preferences, dislikes/taboos, devices/servers/IPs,
//!   projects/codenames, communication rules, and key relationships from natural turns.
//! - Respects Phase 6A `memory_suppressions` tombstones so forgotten facts are NEVER
//!   re-extracted or resurrected.
//! - Detects updates/corrections on the same subject and versions existing durable items
//!   cleanly (MemoWeft revision-chain discipline) instead of creating contradicting duplicates.

use chrono::Utc;
use regex::Regex;
use std::collections::HashSet;
use std::sync::LazyLock;
use weft_core::{
    contains_secret_material, is_ephemeral_status_chatter, is_isolated_url,
    strip_internal_prompt_prefixes, strip_reference_file_excerpts, MemoryItem, MemoryLayer,
};

use crate::{AddManualInput, MemoryError, MemoryService, PatchMemoryInput, SIM_CLEAN_RE};

static QUESTION_ONLY_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)^(?:请问|你觉得|你认为|你猜|你记得|你还记得|记得我|我之前说过|我喜欢什么|我爱喝什么|我的.*是什么|帮我查|帮我回忆|关于我|what do you remember|do you remember|what is my)").unwrap()
});

static INTERROGATIVE_MARKER_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)(?:[?？]\s*$|你觉得|请问|什么|哪个|哪儿|哪里|怎么|为什么|是否|能不能|是不是|还记得|你记得|几点|多久|多少|(?:吗|呢)(?:[?？\s]*$)|(?:^|[\s,;:，；：])(?:where|what|when|why|how|which|who|do i|did i|can you|could you|would you|is my|are my)\b)").unwrap()
});

static COMMAND_ONLY_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)^(?:请你?|帮我|麻烦你?|去|打开|运行|执行|创建|新建|写入|修改|编辑|删除|搜索|查一下|列出|统计|编译|打包|整理|总结|解释|翻译|写一个|写一段|计算|画一个)").unwrap()
});

static DURABLE_PROFILE_SIGNAL_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)(?:我(?:平时|一般|通常|习惯|偏好|喜欢|爱吃|爱喝|常喝|最爱|最喜欢|不喜欢|不爱|讨厌|不吃|不喝|忌口|过敏|住在|在.+工作|从事|是做|出生于|年生|用(?:的是)?|常用|主力)|(?:平时|一般|通常)(?:爱喝|常喝|爱吃|喜欢|习惯|偏好|用|喝|吃|写)|(?:^|[，,、\s])(?:爱喝|常喝|最爱喝|爱吃|不喜欢|讨厌|忌口|过敏).{1,24}|以后(?:请|回复|写|文档|报告|输出)?.*(?:不要|别用|保持|统一|用|称呼|叫我)|(?:叫我|称呼我|喊我|昵称是?|名字叫)|(?:不要用\s*emoji|别用\s*emoji|禁用\s*emoji|不用表情|排版.*(?:克制|简洁|纯白))|(?:我的|本机|测试|内网|家里|公司)?(?:服务器|主机|树莓派|nas|vps|开发机|电脑|手机|平板|手表|路由器|显卡|工作站|硬盘|磁盘|移动硬盘|固态|冷备份|备份|盘符|目录|路径|工作区|存储|邮箱|地址|ip|端口|代号|项目|仓库|分支|环境|系统).{0,16}(?:是|为|在|用|配了|挂载|位于|放在|存在|装在|连在|盘符|地址|ip|192\.168\.|10\.|172\.|[0-9]{1,3}(?:\.[0-9]{1,3}){3}|:\d{2,5})|(?:现在改|改成了|改用|改喝|换成了|不再喝|不再用|换成|更正一下|纠正一下))").unwrap()
});

static UPDATE_SIGNAL_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)(?:现在改|改成了?|改用|改喝|改叫|换成了?|不再喝|不再用|不喝.*了|不用.*了|其实.*是|更正|纠正|更新一下|以后改为|switched to|changed to|no longer)").unwrap()
});

static SENTENCE_SPLIT_RE: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"[。！？!?\n；;]+").unwrap());

const CONJ_STARTERS: &[&str] = &[
    "另外", "而且", "同时", "还有", "顺便", "不过", "但是", "以后", "平时", "我的", "我平时",
    "我习惯", "我喜欢", "我不喜欢", "我讨厌", "我爱", "我对", "我现在", "我改", "以及", "并且",
];

fn split_sentences_preserving_punct(text: &str) -> Vec<&str> {
    let mut out = Vec::new();
    let mut start = 0usize;
    for m in SENTENCE_SPLIT_RE.find_iter(text) {
        let seg = text[start..m.end()].trim();
        if !seg.is_empty() {
            out.push(seg);
        }
        start = m.end();
    }
    if start < text.len() {
        let tail = text[start..].trim();
        if !tail.is_empty() {
            out.push(tail);
        }
    }
    out
}

fn split_natural_clauses(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    for raw_sent in split_sentences_preserving_punct(text) {
        // Check interrogative BEFORE stripping terminal `?` / `？` so questions NEVER become profile facts!
        if is_interrogative_clause(raw_sent) {
            continue;
        }
        let sent = raw_sent.trim_end_matches(|c: char| matches!(c, '。' | '！' | '？' | '!' | '?' | '\n' | '；' | ';'));
        let mut cur = String::new();
        let parts: Vec<&str> = sent.split(|c| matches!(c, '，' | ',')).collect();
        for part in parts {
            let p = part.trim();
            if p.is_empty() {
                continue;
            }
            let starts_new = CONJ_STARTERS.iter().any(|k| p.starts_with(k))
                || (!cur.is_empty()
                    && DURABLE_PROFILE_SIGNAL_RE.is_match(&cur)
                    && DURABLE_PROFILE_SIGNAL_RE.is_match(p)
                    && !UPDATE_SIGNAL_RE.is_match(p));
            if starts_new && !cur.is_empty() {
                out.push(std::mem::take(&mut cur));
            }
            if !cur.is_empty() {
                cur.push('，');
            }
            cur.push_str(p);
        }
        if !cur.is_empty() {
            out.push(cur);
        }
    }
    out
}

static LEADING_CONJ_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"^(?:顺便(?:说一下|聊一句|提一句|补充一下)?|另外|而且|同时|还有|不过|对了|其实|还有就是|顺带一提|对了顺便|补充一下|跟你聊一句|告诉你一声|跟你说一声|还有个事)[，,：:\s]*").unwrap()
});

static IP_OR_CODE_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?:[0-9]{1,3}(?:\.[0-9]{1,3}){3}(?::\d{1,5})?|[A-Za-z0-9_-]{3,24}\.(?:local|lan|internal))").unwrap()
});

fn is_interrogative_clause(c: &str) -> bool {
    let t = c.trim().trim_end_matches(|ch: char| matches!(ch, '"' | '\'' | '”' | '」' | '）' | ')')).trim();
    t.ends_with('？')
        || t.ends_with('?')
        || t.ends_with("吗")
        || t.ends_with("呢")
        || QUESTION_ONLY_RE.is_match(t)
        || INTERROGATIVE_MARKER_RE.is_match(t)
        || t.contains("是什么")
        || t.contains("是多少")
        || t.contains("有哪些")
        || t.contains("还记得")
}

fn normalize_candidate_clause(raw: &str) -> Option<String> {
    let stripped = LEADING_CONJ_RE.replace(raw.trim(), "").trim().to_string();
    let trimmed = stripped.trim_matches(|c: char| matches!(c, '，' | ',' | '、' | '：' | ':' | ' '));
    let char_count = trimmed.chars().count();
    if char_count < 6 || char_count > 220 {
        return None;
    }
    if is_interrogative_clause(trimmed)
        || is_ephemeral_status_chatter(trimmed)
        || is_isolated_url(trimmed)
        || contains_secret_material(trimmed)
    {
        return None;
    }
    // Reject pure imperative task commands unless they state an explicit persistent rule ("以后请不要...")
    if COMMAND_ONLY_RE.is_match(trimmed)
        && !trimmed.contains("以后")
        && !trimmed.contains("平时")
        && !trimmed.contains("习惯")
        && !trimmed.contains("偏好")
        && !trimmed.contains("改用")
        && !trimmed.contains("改成")
    {
        return None;
    }
    if !DURABLE_PROFILE_SIGNAL_RE.is_match(trimmed) && !IP_OR_CODE_RE.is_match(trimmed) {
        return None;
    }
    Some(trimmed.to_string())
}

fn clean_norm(s: &str) -> String {
    SIM_CLEAN_RE.replace_all(&s.to_lowercase(), "").into_owned()
}

fn extract_ip_or_code_tokens(s: &str) -> HashSet<String> {
    IP_OR_CODE_RE
        .find_iter(s)
        .map(|m| m.as_str().to_ascii_lowercase())
        .collect()
}

/// Distinct subject anchors that MUST NOT overwrite each other even when sharing a concept cluster
/// (e.g., home NAS vs company server, test machine vs prod server, sister vs self).
const DISTINCT_SUBJECT_ANCHORS: &[(&str, &[&str])] = &[
    ("home_nas", &["家用", "家里", "家中", "nas", "家庭"]),
    ("work_server", &["公司", "办公", "生产", "线上", "prod"]),
    ("test_server", &["测试机", "测试服务器", "staging", "dev"]),
    ("rpi", &["树莓派", "raspberry"]),
    ("local_pc", &["本机", "电脑", "工作站", "台式机", "笔记本"]),
    ("sister", &["姐姐", "我姐", "妹妹", "我妹"]),
    ("brother", &["哥哥", "我哥", "弟弟", "我弟"]),
    ("parents", &["爸爸", "妈妈", "父母", "老爸", "老妈"]),
    ("partner", &["老婆", "老公", "女友", "男友", "伴侣", "对象"]),
];

fn subject_anchors(s: &str) -> HashSet<&'static str> {
    let low = s.to_lowercase();
    let mut out = HashSet::new();
    for (tag, kws) in DISTINCT_SUBJECT_ANCHORS {
        if kws.iter().any(|k| low.contains(k)) {
            out.insert(*tag);
        }
    }
    out
}

fn subjects_conflict(a: &str, b: &str) -> bool {
    let sa = subject_anchors(a);
    let sb = subject_anchors(b);
    let third_party = |s: &HashSet<&'static str>| {
        s.iter().any(|k| matches!(*k, "sister" | "brother" | "parents" | "partner"))
    };
    if third_party(&sa) != third_party(&sb) {
        return true;
    }
    !sa.is_empty() && !sb.is_empty() && sa.is_disjoint(&sb)
}

fn has_ip_value_delta(old_text: &str, new_text: &str) -> bool {
    let old_ips = extract_ip_or_code_tokens(old_text);
    let new_ips = extract_ip_or_code_tokens(new_text);
    !old_ips.is_empty() && !new_ips.is_empty() && old_ips != new_ips && !subjects_conflict(old_text, new_text)
}

fn bigram_jaccard(a: &str, b: &str) -> f64 {
    let ac = clean_norm(a);
    let bc = clean_norm(b);
    if ac.is_empty() || bc.is_empty() {
        return 0.0;
    }
    if ac == bc || (ac.chars().count() >= 8 && bc.chars().count() >= 8 && (ac.contains(&bc) || bc.contains(&ac))) {
        return 1.0;
    }
    let ag: HashSet<String> = ac.chars().collect::<Vec<_>>().windows(2).map(|w| w.iter().collect()).collect();
    let bg: HashSet<String> = bc.chars().collect::<Vec<_>>().windows(2).map(|w| w.iter().collect()).collect();
    let inter = ag.intersection(&bg).count();
    let union = ag.len() + bg.len() - inter;
    if union == 0 { 0.0 } else { inter as f64 / union as f64 }
}

/// Extract clean atomic durable-fact candidates from a natural user utterance.
pub fn extract_implicit_candidates(user_text: &str) -> Vec<(String, bool)> {
    let cleaned = strip_internal_prompt_prefixes(&strip_reference_file_excerpts(user_text));
    if cleaned.trim().is_empty()
        || crate::suppression::is_forget_request_text(&cleaned)
        || QUESTION_ONLY_RE.is_match(cleaned.trim())
    {
        return Vec::new();
    }
    let mut out = Vec::new();
    let mut seen = HashSet::new();
    for raw_clause in split_natural_clauses(&cleaned) {
        let Some(cand) = normalize_candidate_clause(&raw_clause) else {
            continue;
        };
        let key = clean_norm(&cand);
        if key.chars().count() >= 5 && seen.insert(key) {
            let is_update = UPDATE_SIGNAL_RE.is_match(&cand);
            out.push((cand, is_update));
            if out.len() >= 5 {
                break;
            }
        }
    }
    out
}

impl MemoryService {
    /// Implicitly distill durable facts/preferences/updates from a completed natural user turn.
    /// Runs in pure Rust (zero LLM calls -> zero Strata KV cache eviction) and strictly obeys
    /// Phase 6A forget tombstones so forgotten items can NEVER be resurrected.
    pub fn distill_from_turn(
        &self,
        owner_id: &str,
        session_id: &str,
        user_text: &str,
    ) -> Result<Vec<MemoryItem>, MemoryError> {
        if self.db.private_session(owner_id, session_id)? {
            return Ok(Vec::new());
        }
        let raw_clean = strip_internal_prompt_prefixes(&strip_reference_file_excerpts(user_text));
        if raw_clean.is_empty() || crate::suppression::is_forget_request_text(&raw_clean) {
            return Ok(Vec::new());
        }
        let sup_terms = self.active_suppression_terms(owner_id).unwrap_or_default();
        let Some(safe_text) = crate::suppression::redact_text_by_terms(&raw_clean, &sup_terms) else {
            return Ok(Vec::new());
        };
        let candidates = extract_implicit_candidates(&safe_text);
        if candidates.is_empty() {
            return Ok(Vec::new());
        }

        let now_ms = Utc::now().timestamp_millis();
        let existing = self.list_durable_items(owner_id, 300, now_ms)?;
        let mut stored = Vec::new();

        for (cand_text, is_update) in candidates {
            if !sup_terms.is_empty() && crate::suppression::text_matches_terms(&cand_text, &sup_terms) {
                continue;
            }
            let cand_concepts = crate::vectors::matched_concept_tags(&cand_text);
            let cand_topic = weft_core::derive_topic_from_text(&cand_text, MemoryLayer::Profile, None);

            // 1. Exact duplicate check (identical normalized text -> always skip).
            let cand_norm = clean_norm(&cand_text);
            if existing
                .iter()
                .filter(|m| !m.muted && !m.expired)
                .any(|m| clean_norm(&m.text) == cand_norm)
            {
                continue;
            }

            // 2. Check same-subject updates FIRST (BEFORE near-duplicate skip!) so a 1-digit IP change
            //    (e.g. 192.168.1.47 -> 192.168.1.48) updates in-place instead of being dropped as "duplicate",
            //    while conflicting subjects (e.g. 家用 NAS vs 公司服务器) NEVER overwrite each other!
            let update_target = existing
                .iter()
                .filter(|m| !m.muted && !m.expired && !m.secret && !subjects_conflict(&m.text, &cand_text))
                .filter(|m| {
                    // Protect manually corrected / pinned items unless user gives an explicit update signal on same subject
                    let manual_protected = m.origin == "manual" && (m.version >= 2 || m.pinned);
                    if manual_protected && !is_update {
                        return false;
                    }
                    let ip_delta = has_ip_value_delta(&m.text, &cand_text);
                    let jac = bigram_jaccard(&m.text, &cand_text);
                    if ip_delta && jac >= 0.30 {
                        return true;
                    }
                    if !is_update {
                        return false;
                    }
                    let mc = crate::vectors::matched_concept_tags(&m.text);
                    let shared_c = cand_concepts.iter().filter(|c| mc.contains(*c)).count();
                    let same_anchors = !subject_anchors(&m.text).is_empty()
                        && subject_anchors(&m.text) == subject_anchors(&cand_text);
                    jac >= 0.30
                        || same_anchors
                        || shared_c > 0
                        || (m.topic_key == cand_topic.topic_key && !m.topic_key.ends_with(":general") && jac >= 0.15)
                })
                .max_by(|a, b| {
                    let score = |m: &MemoryItem| -> f64 {
                        let mut s = bigram_jaccard(&m.text, &cand_text) * 4.5;
                        if has_ip_value_delta(&m.text, &cand_text) {
                            s += 3.5;
                        }
                        if m.topic_key == cand_topic.topic_key && !m.topic_key.ends_with(":general") {
                            s += 2.0;
                        }
                        let mc = crate::vectors::matched_concept_tags(&m.text);
                        s += cand_concepts.iter().filter(|c| mc.contains(*c)).count() as f64 * 1.5;
                        s
                    };
                    score(a).total_cmp(&score(b))
                });

            if let Some(old_item) = update_target {
                if let Ok(updated) = self.patch_item(
                    owner_id,
                    &old_item.kind,
                    &old_item.id,
                    PatchMemoryInput {
                        text: Some(cand_text.clone()),
                        agent_note: Some("自然对话隐式更新".to_string()),
                        ..Default::default()
                    },
                ) {
                    stored.push(updated);
                    continue;
                }
            }

            // 3. Skip non-update near-duplicates (only when no IP/value delta occurred).
            if existing
                .iter()
                .filter(|m| !m.muted && !m.expired)
                .any(|m| !has_ip_value_delta(&m.text, &cand_text) && bigram_jaccard(&m.text, &cand_text) >= 0.72)
            {
                continue;
            }

            // 3. Persist new durable implicit memory via write-gate + suppression guard (`explicit: false`).
            if let Ok(item) = self.add_manual(
                owner_id,
                AddManualInput {
                    text: cand_text,
                    layer: None,
                    topic: None,
                    pinned: Some(false),
                    tags: Some(vec!["自动提炼".to_string()]),
                    explicit: Some(false),
                    source_session_id: Some(session_id.to_string()),
                    source_channel: Some("implicit_distill".to_string()),
                    ..Default::default()
                },
            ) {
                stored.push(item);
            }
        }
        Ok(stored)
    }
}
