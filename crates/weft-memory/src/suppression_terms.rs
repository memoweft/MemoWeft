//! Precision forget-term extraction and clause-level text redaction helpers.

use regex::Regex;
use std::collections::HashSet;
use std::sync::LazyLock;

static FORGET_INTENT_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)(?:忘掉|忘记|别再?记|不要再?记|不再记|(?:删掉?|清除|抹除|移除).{0,8}(?:记忆|记录)|forget\s+(?:about\s+|that\s+)?|delete\s+.*memor)").unwrap()
});

static PRESERVE_CLAUSE_SPLIT_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)(?:[，,;；]\s*(?:保留|不要删|别删|别动|但是保留|但保留|同时保留|并保留|其他|其余|别的|另外|除了)|(?:其他|其余)(?:信息|记忆|内容|偏好)?[（(]?[^）)]*[）)]?保留|(?:保留|不要删|别删|别动)(?:其他|其余|别的)|(?:keep|preserve|except|do not delete)\b)").unwrap()
});

static BOILERPLATE_STRIP_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)(?:请|帮我|麻烦|请你|彻底|完全|永远|全部|所有|一切|只|仅仅|单独|忘掉|忘记|删除|删掉|清除|抹除|移除|关于|有关|以后|再也|不要再提它?|别再提它?|不要|别记|不再|的记忆|的记录|的信息|记忆条目|记忆|记录|用户|我姐|我妹|我哥|我弟|她的|他的|我的|我在|我平时|平时|我最常|最常|我习惯|习惯|我喜欢|喜欢|偏爱|常用|最爱|我喝|我吃|我用|改喝|改用|爱喝|爱吃|不喝|不吃|喝的|吃的|用的|饮品是|饮料是|饮品|饮料|喜欢喝|习惯喝|最常喝|常喝|这件事|那件事|这事|那事|的事|事情|位于|挂载在|和|与|以及|跟|事|是|的|了|吗|呢|吧|啊|我|在|please|completely|permanently|only|just|forget|delete|remove|erase|clear|about|all|any|memories|memory|that|my|i|like|love|drink|prefer|usually|and)").unwrap()
});

static COMPACT_ASCII_CJK_UNIT_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)\b([a-z0-9])\s*([\u{4e00}-\u{9fff}])").unwrap()
});

static GENERIC_STOP_TERMS: &[&str] = &[
    "用户", "记忆", "记录", "信息", "内容", "偏好", "习惯", "饮品", "饮料", "食物",
    "喜欢", "最常", "平时", "项目", "报告", "测试", "测试机", "设备", "地址", "设置",
    "问题", "事情", "东西", "全部", "所有", "其他", "其余", "保留", "删除", "忘掉",
    "user", "memory", "memories", "history", "record", "preference", "habit", "drink",
    "item", "fact", "info", "data", "thing", "stuff", "keep", "other",
];

pub fn is_forget_request_text(text: &str) -> bool {
    FORGET_INTENT_RE.is_match(text.trim())
}

fn is_generic_stop(term: &str) -> bool {
    let low = term.trim().to_lowercase();
    low.is_empty() || GENERIC_STOP_TERMS.contains(&low.as_str())
}

fn is_cjk(c: char) -> bool {
    ('\u{4e00}'..='\u{9fff}').contains(&c)
}

fn is_token_char(c: char) -> bool {
    is_cjk(c) || c.is_ascii_alphanumeric() || matches!(c, '.' | '-' | '_' | ':')
}

/// Extract high-specificity entity/fact terms from a forget query or deleted memory text.
/// Strips preservation clauses ("其他信息保留不要删") and boilerplate verbs so unrelated
/// memories are never collaterally suppressed.
pub fn extract_forget_terms(raw_query: &str, deleted_texts: &[String]) -> Vec<String> {
    let mut terms: Vec<String> = Vec::new();
    let mut seen: HashSet<String> = HashSet::new();

    let mut push_term = |cand: &str| {
        let trimmed = cand.trim().trim_matches(|c: char| !is_token_char(c)).trim();
        if trimmed.is_empty() {
            return;
        }
        let low = trimmed.to_lowercase();
        let char_len = trimmed.chars().count();
        let has_cjk = trimmed.chars().any(is_cjk);
        let min_len = if has_cjk { 2 } else { 3 };
        if char_len < min_len || is_generic_stop(&low) {
            return;
        }
        if seen.insert(low) {
            terms.push(trimmed.to_string());
        }
    };

    let process_source = |src: &str, push: &mut dyn FnMut(&str)| {
        let head = match PRESERVE_CLAUSE_SPLIT_RE.find(src) {
            Some(m) => &src[..m.start()],
            None => src,
        };
        let stripped = BOILERPLATE_STRIP_RE.replace_all(head, " ");
        for caps in COMPACT_ASCII_CJK_UNIT_RE.captures_iter(&stripped) {
            if let Some(m) = caps.get(0) {
                push(m.as_str());
            }
        }
        for seg in stripped.split(|c: char| !is_token_char(c)) {
            let s = seg.trim().trim_matches(|c: char| matches!(c, '.' | '-' | '_' | ':'));
            if s.is_empty() {
                continue;
            }
            push(s);
            let chars: Vec<char> = s.chars().collect();
            if chars.iter().all(|&c| is_cjk(c)) && chars.len() >= 4 && chars.len() <= 8 {
                let head3: String = chars[..3].iter().collect();
                push(&head3);
                let tail3: String = chars[chars.len() - 3..].iter().collect();
                push(&tail3);
                if let Some(pos) = chars.iter().position(|c| matches!(c, '喝' | '吃' | '用' | '爱')) {
                    if pos + 2 < chars.len() {
                        let obj: String = chars[pos + 1..].iter().collect();
                        push(&obj);
                    }
                }
            }
        }
    };

    if !raw_query.trim().is_empty() {
        process_source(raw_query, &mut push_term);
    }
    for dt in deleted_texts {
        let body = dt
            .split_once('：')
            .or_else(|| dt.split_once(':'))
            .map(|(_, rhs)| rhs)
            .unwrap_or(dt.as_str());
        process_source(body, &mut push_term);
    }

    if terms.is_empty() {
        let fallback = raw_query.trim().trim_matches(|c: char| !is_token_char(c));
        if fallback.chars().count() >= 2 && !is_generic_stop(fallback) {
            terms.push(fallback.to_string());
        }
    }
    terms.truncate(12);
    terms
}

pub fn text_matches_terms(text: &str, terms: &[String]) -> bool {
    if terms.is_empty() || text.trim().is_empty() {
        return false;
    }
    let low = text.to_lowercase();
    terms.iter().any(|t| {
        let tl = t.trim().to_lowercase();
        !tl.is_empty() && low.contains(&tl)
    })
}

/// Surgically remove only lines/clauses containing any suppressed term, preserving all
/// unrelated clauses in multi-topic episodes (e.g., keeping "织星计划-V9" when forgetting "大麦茶").
pub fn redact_text_by_terms(text: &str, terms: &[String]) -> Option<String> {
    if text.trim().is_empty() {
        return None;
    }
    if terms.is_empty() || !text_matches_terms(text, terms) {
        return Some(text.to_string());
    }

    let mut kept_lines: Vec<String> = Vec::new();
    for raw_line in text.lines() {
        let line = raw_line.trim();
        if line.is_empty() {
            continue;
        }
        if !text_matches_terms(line, terms) {
            kept_lines.push(line.to_string());
            continue;
        }
        let mut kept_clauses: Vec<String> = Vec::new();
        let mut cur = String::new();
        for ch in line.chars() {
            cur.push(ch);
            if matches!(ch, '。' | '；' | ';' | '，' | ',' | '！' | '!' | '？' | '?') {
                let piece = cur.trim();
                if !piece.is_empty() && !text_matches_terms(piece, terms) {
                    kept_clauses.push(piece.to_string());
                }
                cur.clear();
            }
        }
        let rem = cur.trim();
        if !rem.is_empty() && !text_matches_terms(rem, terms) {
            kept_clauses.push(rem.to_string());
        }
        if !kept_clauses.is_empty() {
            let joined = kept_clauses.join("");
            let substantive: usize = joined.chars().filter(|c| is_cjk(*c) || c.is_ascii_alphanumeric()).count();
            if substantive >= 4 {
                kept_lines.push(joined);
            }
        }
    }

    let out = kept_lines.join("\n").trim().to_string();
    let substantive: usize = out.chars().filter(|c| is_cjk(*c) || c.is_ascii_alphanumeric()).count();
    if substantive < 4 {
        None
    } else {
        Some(out)
    }
}
