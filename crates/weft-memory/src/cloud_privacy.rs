//! Centralized fail-closed `ModelTier::Cloud` privacy filter across `world_evidence`,
//! `world_hard_deleted_origins`, `memories`, `episodes`, and World graph objects.

use crate::world_forget::hash_origin;
use crate::world_types::WorldEvidence;
use regex::Regex;
use rusqlite::{params, Connection};
use std::collections::HashSet;
use std::sync::LazyLock;
use weft_core::crypto::sha256_hex;
use weft_core::{is_secret_memory_text, MemoryItem};

static CLAUSE_SPLIT_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"[\n。！？!?;；，,]+").unwrap());
static DISTINCT_ASCII_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"[A-Za-z0-9][A-Za-z0-9_.:/\-]{5,63}").unwrap());
static QUOTED_SPAN_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r#"[「《"']([^「」《》"'\n]{3,40})[」》"']"#).unwrap());
static ISO_DATE_ONLY_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"^\d{4}-\d{2}-\d{2}(?:[tT ]\d{2}:\d{2}(?::\d{2})?(?:\.\d+)?[zZ]?)?$").unwrap());

const SUBJECT_PREFIXES: &[&str] = &[
    "请记住我的", "请记住我", "记住我的", "记住我", "用户的", "用户平时", "用户", "我的", "我平时", "我目前", "我现在", "我",
];

#[derive(Debug, Default)]
pub(crate) struct CloudDenySet {
    block_secrets: bool,
    denied_ids: HashSet<String>,
    hard_deleted_origin_hashes: HashSet<String>,
    exclusively_denied_sessions: HashSet<String>,
    denied_hashes: HashSet<String>,
    denied_full_norms: Vec<String>,
    denied_clauses: Vec<String>,
    denied_tokens: Vec<String>,
}

fn norm_text(raw: &str) -> String {
    crate::SIM_CLEAN_RE
        .replace_all(&raw.trim().to_lowercase(), "")
        .into_owned()
}

fn strip_leading_subject(norm: &str) -> Option<&str> {
    for p in SUBJECT_PREFIXES {
        if let Some(rest) = norm.strip_prefix(p) {
            if rest.chars().count() >= 6 {
                return Some(rest);
            }
        }
    }
    None
}

fn extract_distinctive_tokens(raw: &str) -> Vec<String> {
    let mut out = Vec::new();
    for m in DISTINCT_ASCII_RE.find_iter(raw) {
        let tok = m.as_str().trim_matches(|c: char| matches!(c, '.' | ':' | '/' | '-'));
        if tok.len() < 6 || ISO_DATE_ONLY_RE.is_match(tok) {
            continue;
        }
        let has_digit = tok.chars().any(|c| c.is_ascii_digit());
        let has_alpha = tok.chars().any(|c| c.is_ascii_alphabetic());
        if (has_digit && (has_alpha || tok.contains('.'))) || (has_alpha && tok.contains('_')) {
            let low = tok.to_ascii_lowercase();
            if !low.starts_with("http://") && !low.starts_with("https://") {
                out.push(low);
            }
        }
    }
    for cap in QUOTED_SPAN_RE.captures_iter(raw) {
        let inner = cap[1].trim().to_lowercase();
        let cjk = inner.chars().any(|c| ('\u{4e00}'..='\u{9fff}').contains(&c));
        if (cjk && inner.chars().count() >= 3) || (!cjk && inner.chars().count() >= 5) {
            out.push(inner);
        }
    }
    out
}

impl CloudDenySet {
    pub(crate) fn load(conn: &Connection, owner_id: &str) -> rusqlite::Result<Self> {
        Self::load_for_tier(conn, owner_id, crate::ModelTier::Cloud)
    }

    pub(crate) fn load_for_tier(
        conn: &Connection,
        owner_id: &str,
        tier: crate::ModelTier,
    ) -> rusqlite::Result<Self> {
        let is_cloud = tier == crate::ModelTier::Cloud;
        let mut set = Self { block_secrets: is_cloud, ..Default::default() };
        let mut denied_sessions: HashSet<String> = HashSet::new();
        let mut allowed_sessions: HashSet<String> = HashSet::new();
        let mut raw_denied_texts: Vec<String> = Vec::new();
        let mut allowed_ev_texts_low: Vec<String> = Vec::new();

        // 1. world_evidence rows denied for this tier (plus deleted rows on Cloud)
        {
            let sql = if is_cloud {
                "SELECT id, origin_id, message_id, session_id, raw_content, summary, raw_content_hash,
                        allow_local_read, allow_cloud_read, deleted_at
                 FROM world_evidence
                 WHERE owner_id = ?1 AND (allow_local_read = 0 OR allow_cloud_read = 0 OR deleted_at IS NOT NULL)"
            } else {
                "SELECT id, origin_id, message_id, session_id, raw_content, summary, raw_content_hash,
                        allow_local_read, allow_cloud_read, deleted_at
                 FROM world_evidence
                 WHERE owner_id = ?1 AND allow_local_read = 0"
            };
            let mut stmt = conn.prepare(sql)?;
            let rows = stmt.query_map(params![owner_id], |r| {
                Ok((
                    r.get::<_, String>(0)?,
                    r.get::<_, Option<String>>(1)?,
                    r.get::<_, Option<String>>(2)?,
                    r.get::<_, Option<String>>(3)?,
                    r.get::<_, String>(4)?,
                    r.get::<_, String>(5)?,
                    r.get::<_, String>(6)?,
                    r.get::<_, i64>(7)?,
                    r.get::<_, i64>(8)?,
                    r.get::<_, Option<String>>(9)?,
                ))
            })?;
            for (id, origin_id, msg_id, sess_id, raw, summary, raw_hash, allow_local, allow_cloud, _del) in
                rows.flatten()
            {
                if !id.is_empty() {
                    set.denied_ids.insert(id);
                }
                if let Some(oid) = origin_id.filter(|s| !s.trim().is_empty()) {
                    set.denied_ids.insert(oid);
                }
                if let Some(mid) = msg_id.filter(|s| !s.trim().is_empty()) {
                    set.denied_ids.insert(mid);
                }
                let perm_denied = allow_local == 0 || (is_cloud && allow_cloud == 0);
                if perm_denied {
                    if let Some(sid) = sess_id.filter(|s| !s.trim().is_empty()) {
                        denied_sessions.insert(sid);
                    }
                    if !raw_hash.trim().is_empty() {
                        set.denied_hashes.insert(raw_hash);
                    }
                    let raw_trimmed = raw.trim();
                    if !raw_trimmed.is_empty() {
                        set.denied_hashes.insert(sha256_hex(raw_trimmed.as_bytes()));
                        raw_denied_texts.push(raw_trimmed.to_string());
                    }
                    let sum_trimmed = summary.trim();
                    if !sum_trimmed.is_empty() && sum_trimmed != raw_trimmed {
                        raw_denied_texts.push(sum_trimmed.to_string());
                    }
                }
            }
        }

        // 2. Hard-deleted origin tombstones
        if is_cloud {
            let mut stmt = conn.prepare(
                "SELECT origin_hash FROM world_hard_deleted_origins WHERE owner_id = ?1",
            )?;
            for h in stmt.query_map(params![owner_id], |r| r.get::<_, String>(0))?.flatten() {
                set.hard_deleted_origin_hashes.insert(h);
            }
        }

        // 3. Durable memories explicitly denied for this tier
        {
            let sql = if is_cloud {
                "SELECT id, text, user_quote,
                        json_extract(source_json, '$.sessionId'),
                        json_extract(source_json, '$.messageId')
                 FROM memories
                 WHERE owner_id = ?1 AND (allow_local_read = 0 OR allow_cloud_read = 0 OR secret = 1)"
            } else {
                "SELECT id, text, user_quote,
                        json_extract(source_json, '$.sessionId'),
                        json_extract(source_json, '$.messageId')
                 FROM memories
                 WHERE owner_id = ?1 AND allow_local_read = 0"
            };
            let mut stmt = conn.prepare(sql)?;
            let rows = stmt.query_map(params![owner_id], |r| {
                Ok((
                    r.get::<_, String>(0)?,
                    r.get::<_, String>(1)?,
                    r.get::<_, String>(2)?,
                    r.get::<_, Option<String>>(3)?,
                    r.get::<_, Option<String>>(4)?,
                ))
            })?;
            for (id, text, quote, sess_id, msg_id) in rows.flatten() {
                if !id.is_empty() {
                    set.denied_ids.insert(id);
                }
                if let Some(mid) = msg_id.filter(|s| !s.trim().is_empty()) {
                    set.denied_ids.insert(mid);
                }
                if let Some(sid) = sess_id.filter(|s| !s.trim().is_empty()) {
                    denied_sessions.insert(sid);
                }
                for cand in [text.trim(), quote.trim()] {
                    if !cand.is_empty() {
                        set.denied_hashes.insert(sha256_hex(cand.as_bytes()));
                        raw_denied_texts.push(cand.to_string());
                    }
                }
            }
        }

        // Short-circuit when nothing is denied for Local tier (fast path)
        if !is_cloud && set.denied_ids.is_empty() && raw_denied_texts.is_empty() {
            return Ok(set);
        }

        // 4. Explicitly allowed rows (for safe session & shared-token disambiguation)
        {
            let sql = if is_cloud {
                "SELECT session_id, raw_content FROM world_evidence
                 WHERE owner_id = ?1 AND allow_cloud_read = 1 AND allow_local_read = 1 AND deleted_at IS NULL"
            } else {
                "SELECT session_id, raw_content FROM world_evidence
                 WHERE owner_id = ?1 AND allow_local_read = 1 AND deleted_at IS NULL"
            };
            let mut stmt = conn.prepare(sql)?;
            for (sid, raw) in stmt
                .query_map(params![owner_id], |r| {
                    Ok((r.get::<_, Option<String>>(0)?, r.get::<_, String>(1)?))
                })?
                .flatten()
            {
                if let Some(s) = sid.filter(|v| !v.trim().is_empty()) {
                    allowed_sessions.insert(s);
                }
                let low = raw.trim().to_lowercase();
                if !low.is_empty() {
                    allowed_ev_texts_low.push(low);
                }
            }
        }
        {
            let sql = if is_cloud {
                "SELECT json_extract(source_json, '$.sessionId') FROM memories
                 WHERE owner_id = ?1 AND allow_cloud_read = 1 AND allow_local_read = 1
                   AND secret = 0 AND muted = 0 AND expired = 0"
            } else {
                "SELECT json_extract(source_json, '$.sessionId') FROM memories
                 WHERE owner_id = ?1 AND allow_local_read = 1 AND muted = 0 AND expired = 0"
            };
            let mut stmt = conn.prepare(sql)?;
            for sid in stmt
                .query_map(params![owner_id], |r| r.get::<_, Option<String>>(0))?
                .flatten()
                .flatten()
            {
                if !sid.trim().is_empty() {
                    allowed_sessions.insert(sid);
                }
            }
        }

        set.exclusively_denied_sessions = denied_sessions
            .into_iter()
            .filter(|s| !allowed_sessions.contains(s))
            .collect();

        // 5. Build normalized text, clause, and non-colliding distinctive-token matchers
        let mut seen_full = HashSet::new();
        let mut seen_clauses = HashSet::new();
        let mut seen_tokens = HashSet::new();
        for raw in &raw_denied_texts {
            let nf = norm_text(raw);
            if !nf.is_empty() && seen_full.insert(nf.clone()) {
                if let Some(stripped) = strip_leading_subject(&nf) {
                    if seen_clauses.insert(stripped.to_string()) {
                        set.denied_clauses.push(stripped.to_string());
                    }
                }
                set.denied_full_norms.push(nf);
            }
            for clause in CLAUSE_SPLIT_RE.split(raw) {
                let nc = norm_text(clause);
                if nc.chars().count() >= 6 && seen_clauses.insert(nc.clone()) {
                    if let Some(stripped) = strip_leading_subject(&nc) {
                        if seen_clauses.insert(stripped.to_string()) {
                            set.denied_clauses.push(stripped.to_string());
                        }
                    }
                    set.denied_clauses.push(nc);
                }
            }
            for tok in extract_distinctive_tokens(raw) {
                if seen_tokens.insert(tok.clone())
                    && !allowed_ev_texts_low.iter().any(|a| a.contains(&tok))
                {
                    set.denied_tokens.push(tok);
                }
            }
        }
        Ok(set)
    }

    pub(crate) fn session_is_denied(&self, sid: &str) -> bool {
        let trimmed = sid.trim();
        !trimmed.is_empty() && self.exclusively_denied_sessions.contains(trimmed)
    }

    pub(crate) fn id_is_denied(&self, owner_id: &str, candidate: &str) -> bool {
        let trimmed = candidate.trim();
        if trimmed.is_empty() {
            return false;
        }
        if self.denied_ids.contains(trimmed) {
            return true;
        }
        if let Some(legacy_id) = trimmed.strip_prefix("ev-legacy-") {
            if self.denied_ids.contains(legacy_id) {
                return true;
            }
        }
        if !self.hard_deleted_origin_hashes.is_empty()
            && self
                .hard_deleted_origin_hashes
                .contains(&hash_origin(owner_id, trimmed))
        {
            return true;
        }
        false
    }

    pub(crate) fn text_is_denied(&self, raw: &str) -> bool {
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            return false;
        }
        if self.block_secrets && is_secret_memory_text(trimmed) {
            return true;
        }
        if !self.denied_hashes.is_empty()
            && self.denied_hashes.contains(&sha256_hex(trimmed.as_bytes()))
        {
            return true;
        }
        let low = trimmed.to_lowercase();
        if self.denied_tokens.iter().any(|t| low.contains(t)) {
            return true;
        }
        let norm_hay = norm_text(trimmed);
        if norm_hay.is_empty() {
            return false;
        }
        let hay_len = norm_hay.chars().count();
        for nf in &self.denied_full_norms {
            let nf_len = nf.chars().count();
            if nf_len < 4 {
                if norm_hay == *nf {
                    return true;
                }
            } else if norm_hay.contains(nf) || (hay_len >= 10 && nf.contains(&norm_hay)) {
                return true;
            }
        }
        self.denied_clauses.iter().any(|c| norm_hay.contains(c))
    }

    pub(crate) fn blocks_episode(
        &self,
        owner_id: &str,
        ep: &MemoryItem,
        event_id: Option<&str>,
        row_message_id: Option<&str>,
    ) -> bool {
        if self.block_secrets
            && (is_secret_memory_text(&ep.user_quote) || is_secret_memory_text(&ep.text))
        {
            return true;
        }
        if self.id_is_denied(owner_id, &ep.id) {
            return true;
        }
        if event_id.is_some_and(|eid| self.id_is_denied(owner_id, eid)) {
            return true;
        }
        if row_message_id
            .or(ep.source.message_id.as_deref())
            .is_some_and(|mid| self.id_is_denied(owner_id, mid))
        {
            return true;
        }
        if ep
            .source
            .session_id
            .as_deref()
            .is_some_and(|sid| self.exclusively_denied_sessions.contains(sid))
        {
            return true;
        }
        self.text_is_denied(&ep.user_quote) || self.text_is_denied(&ep.text)
    }

    pub(crate) fn blocks_memory(&self, owner_id: &str, item: &MemoryItem) -> bool {
        if !item.allow_cloud_read || item.secret || is_secret_memory_text(&item.text) {
            return true;
        }
        if self.id_is_denied(owner_id, &item.id) {
            return true;
        }
        if item
            .source
            .message_id
            .as_deref()
            .is_some_and(|mid| self.id_is_denied(owner_id, mid))
        {
            return true;
        }
        if item
            .source
            .session_id
            .as_deref()
            .is_some_and(|sid| self.exclusively_denied_sessions.contains(sid))
        {
            return true;
        }
        self.text_is_denied(&item.text)
            || (!item.user_quote.is_empty() && self.text_is_denied(&item.user_quote))
    }

    pub(crate) fn blocks_evidence(&self, owner_id: &str, ev: &WorldEvidence) -> bool {
        if !ev.permissions.allow_cloud_read
            || ev.deleted_at.is_some()
            || is_secret_memory_text(&ev.raw_content)
        {
            return true;
        }
        if self.id_is_denied(owner_id, &ev.id) {
            return true;
        }
        if ev
            .origin_id
            .as_deref()
            .is_some_and(|oid| self.id_is_denied(owner_id, oid))
        {
            return true;
        }
        if ev
            .message_id
            .as_deref()
            .is_some_and(|mid| self.id_is_denied(owner_id, mid))
        {
            return true;
        }
        self.text_is_denied(&ev.raw_content)
    }

    pub(crate) fn sanitize_evidence_for_cloud(&self, ev: &mut WorldEvidence) {
        if ev
            .preceding_ai_context
            .as_deref()
            .is_some_and(|c| self.text_is_denied(c))
        {
            ev.preceding_ai_context = None;
        }
        if !ev.summary.is_empty() && self.text_is_denied(&ev.summary) {
            ev.summary = weft_core::truncate_chars(&ev.raw_content, 180);
        }
    }

    pub(crate) fn sanitize_memory_for_cloud(&self, item: &mut MemoryItem) {
        if !item.assistant_outcome.is_empty() && self.text_is_denied(&item.assistant_outcome) {
            item.assistant_outcome.clear();
        }
        if item
            .agent_note
            .as_deref()
            .is_some_and(|n| self.text_is_denied(n))
        {
            item.agent_note = None;
        }
        item.revisions.retain(|r| !self.text_is_denied(&r.text));
    }
}
