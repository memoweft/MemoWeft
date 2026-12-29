//! Retrieval filter and context-expansion options (`MemorySearchOptions`) for Memoweft 3.2:
//! 1. `exclude_session_ids`: excludes sessions BEFORE Top-K scoring/truncation so pagination
//!    genuinely surfaces deeper sessions (#3, #4, #5...).
//! 2. `after` / `before`: inclusive recorded-timestamp bounds (`occurred_at` / `created_at`),
//!    normalizing day-only `YYYY-MM-DD` (and `YYYY/MM/DD`) bounds cleanly to `00:00:00.000Z`
//!    and `23:59:59.999Z` BEFORE Top-K scoring/truncation.
//! 3. `context_turns`: clamped `0..=2` chronological same-session neighbor expansion.

use chrono::{DateTime, NaiveDate, NaiveDateTime, Utc};
use serde::{Deserialize, Serialize};
use std::collections::HashSet;

pub const MAX_CONTEXT_TURNS: usize = 2;
pub const INITIAL_RECALL_DEFAULT_CONTEXT_TURNS: usize = 1;
pub const ACTIVE_SEARCH_DEFAULT_CONTEXT_TURNS: usize = 1;
pub const MIN_RECALL_CHAR_BUDGET: usize = 4_000;
pub const DEFAULT_EXPANDED_CHAR_BUDGET: usize = 9_500;
pub const DEEP_RECALL_CHAR_BUDGET: usize = 20_000;
pub const MAX_RECALL_CHAR_BUDGET: usize = 28_000;

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct MemorySearchOptions {
    #[serde(default)]
    pub exclude_session_ids: Vec<String>,
    #[serde(default)]
    pub after: Option<String>,
    #[serde(default)]
    pub before: Option<String>,
    #[serde(default)]
    pub context_turns: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub char_budget: Option<usize>,
}

impl MemorySearchOptions {
    /// Initial auto-recall defaults (`context_turns = 1`, standard 9,500-char budget).
    pub fn for_initial_recall() -> Self {
        Self {
            context_turns: INITIAL_RECALL_DEFAULT_CONTEXT_TURNS,
            ..Default::default()
        }
    }

    /// Active `memory_search` channel defaults (`context_turns = 1`, standard 9,500-char budget).
    pub fn for_active_search() -> Self {
        Self {
            context_turns: ACTIVE_SEARCH_DEFAULT_CONTEXT_TURNS,
            ..Default::default()
        }
    }

    /// Zero-LLM-write Deep Recall preset (`context_turns = 2`, 20,000-char read-time budget).
    pub fn for_deep_recall() -> Self {
        Self {
            context_turns: MAX_CONTEXT_TURNS,
            char_budget: Some(DEEP_RECALL_CHAR_BUDGET),
            ..Default::default()
        }
    }

    pub fn clamped_context_turns(&self) -> usize {
        self.context_turns.min(MAX_CONTEXT_TURNS)
    }

    pub fn clamped_char_budget(&self) -> Option<usize> {
        self.char_budget
            .map(|b| b.clamp(MIN_RECALL_CHAR_BUDGET, MAX_RECALL_CHAR_BUDGET))
    }
}

/// Normalize a user/tool date bound (`YYYY-MM-DD`, `YYYY/MM/DD`, or RFC3339) into UTC epoch
/// milliseconds. Day-only strings expand inclusively:
/// - `is_end = false` (`after`): `YYYY-MM-DDT00:00:00.000Z`
/// - `is_end = true` (`before`): `YYYY-MM-DDT23:59:59.999Z`
pub fn parse_date_bound_ms(raw: &str, is_end: bool) -> Option<i64> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return None;
    }
    if let Ok(dt) = DateTime::parse_from_rfc3339(trimmed) {
        return Some(dt.with_timezone(&Utc).timestamp_millis());
    }
    // Accept day-only `YYYY-MM-DD` or `YYYY/MM/DD` (and leading date prefix before space)
    let date_token = trimmed.split_whitespace().next().unwrap_or(trimmed);
    let normalized = date_token.replace('/', "-");
    if normalized.len() == 10 {
        if let Ok(day) = NaiveDate::parse_from_str(&normalized, "%Y-%m-%d") {
            let dt = if is_end {
                day.and_hms_milli_opt(23, 59, 59, 999)?
            } else {
                day.and_hms_milli_opt(0, 0, 0, 0)?
            };
            return Some(dt.and_utc().timestamp_millis());
        }
    }
    let norm_full = trimmed.replace('/', "-");
    for fmt in ["%Y-%m-%d %H:%M:%S", "%Y-%m-%dT%H:%M:%S", "%Y-%m-%d %H:%M", "%Y-%m-%dT%H:%M"] {
        if let Ok(ndt) = NaiveDateTime::parse_from_str(&norm_full, fmt) {
            return Some(ndt.and_utc().timestamp_millis());
        }
    }
    None
}

/// Parse and normalize an optional date bound to canonical RFC3339 UTC string (used by MCP/CLI
/// validators so invalid date strings can be rejected cleanly with `-32602`).
pub fn normalize_date_bound_iso(raw: &str, is_end: bool) -> Option<String> {
    let ms = parse_date_bound_ms(raw, is_end)?;
    let dt = DateTime::<Utc>::from_timestamp_millis(ms)?;
    Some(dt.to_rfc3339())
}

/// Parse a stored record timestamp (`occurred_at`, `created_at`, `recorded_at`, `valid_at`) to UTC
/// epoch milliseconds.
pub(crate) fn parse_record_timestamp_ms(raw: &str) -> Option<i64> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return None;
    }
    if let Ok(dt) = DateTime::parse_from_rfc3339(trimmed) {
        return Some(dt.with_timezone(&Utc).timestamp_millis());
    }
    let norm = trimmed.replace('/', "-");
    for fmt in [
        "%Y-%m-%d %H:%M:%S%.f",
        "%Y-%m-%dT%H:%M:%S%.f",
        "%Y-%m-%d %H:%M:%S",
        "%Y-%m-%dT%H:%M:%S",
        "%Y-%m-%d %H:%M",
        "%Y-%m-%dT%H:%M",
    ] {
        if let Ok(ndt) = NaiveDateTime::parse_from_str(&norm, fmt) {
            return Some(ndt.and_utc().timestamp_millis());
        }
    }
    let prefix: String = norm.chars().take(10).collect();
    if prefix.len() == 10 {
        if let Ok(day) = NaiveDate::parse_from_str(&prefix, "%Y-%m-%d") {
            return day
                .and_hms_milli_opt(0, 0, 0, 0)
                .map(|d| d.and_utc().timestamp_millis());
        }
    }
    None
}

#[derive(Debug, Clone, Default)]
pub(crate) struct CompiledSearchFilter {
    pub(crate) exclude_sessions: HashSet<String>,
    pub(crate) after_ms: Option<i64>,
    pub(crate) before_ms: Option<i64>,
    pub(crate) context_turns: usize,
    pub(crate) char_budget: Option<usize>,
}

impl CompiledSearchFilter {
    pub(crate) fn compile(opts: &MemorySearchOptions) -> Self {
        let exclude_sessions: HashSet<String> = opts
            .exclude_session_ids
            .iter()
            .map(|s| s.trim())
            .filter(|s| !s.is_empty())
            .map(str::to_string)
            .collect();
        let after_ms = opts
            .after
            .as_deref()
            .and_then(|s| parse_date_bound_ms(s, false));
        let before_ms = opts
            .before
            .as_deref()
            .and_then(|s| parse_date_bound_ms(s, true));
        Self {
            exclude_sessions,
            after_ms,
            before_ms,
            context_turns: opts.clamped_context_turns(),
            char_budget: opts.clamped_char_budget(),
        }
    }

    pub(crate) fn has_session_exclusions(&self) -> bool {
        !self.exclude_sessions.is_empty()
    }

    pub(crate) fn has_date_bounds(&self) -> bool {
        self.after_ms.is_some() || self.before_ms.is_some()
    }

    pub(crate) fn is_unfiltered(&self) -> bool {
        !self.has_session_exclusions() && !self.has_date_bounds()
    }

    pub(crate) fn excludes_session(&self, sid: Option<&str>) -> bool {
        if self.exclude_sessions.is_empty() {
            return false;
        }
        sid.map(str::trim)
            .filter(|s| !s.is_empty())
            .is_some_and(|s| self.exclude_sessions.contains(s))
    }

    pub(crate) fn matches_timestamp_pair(
        &self,
        primary: Option<&str>,
        fallback: Option<&str>,
    ) -> bool {
        if !self.has_date_bounds() {
            return true;
        }
        let ms = primary
            .and_then(parse_record_timestamp_ms)
            .or_else(|| fallback.and_then(parse_record_timestamp_ms));
        let Some(ts) = ms else {
            return false;
        };
        if let Some(after) = self.after_ms {
            if ts < after {
                return false;
            }
        }
        if let Some(before) = self.before_ms {
            if ts > before {
                return false;
            }
        }
        true
    }

    /// True if a record associated with a single optional session and primary/fallback recorded
    /// timestamps satisfies both session exclusion and inclusive date range bounds.
    pub(crate) fn allows_record(
        &self,
        session_id: Option<&str>,
        occurred_at: Option<&str>,
        created_at: Option<&str>,
    ) -> bool {
        !self.excludes_session(session_id) && self.matches_timestamp_pair(occurred_at, created_at)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn day_only_bounds_are_inclusive_of_full_boundary_days() {
        let f = CompiledSearchFilter::compile(&MemorySearchOptions {
            after: Some("2023-05-01".into()),
            before: Some("2023-05-31".into()),
            ..Default::default()
        });
        assert!(!f.matches_timestamp_pair(Some("2023-04-30T23:59:59Z"), None));
        assert!(f.matches_timestamp_pair(Some("2023-05-01T00:00:00Z"), None));
        assert!(f.matches_timestamp_pair(Some("2023-05-31T23:59:59Z"), None));
        assert!(f.matches_timestamp_pair(Some("2023-05-31T23:59:59.999Z"), None));
        assert!(!f.matches_timestamp_pair(Some("2023-06-01T00:00:00Z"), None));

        // Same-day exact filter includes morning and late evening on that day
        let single = CompiledSearchFilter::compile(&MemorySearchOptions {
            after: Some("2023-05-15".into()),
            before: Some("2023-05-15".into()),
            ..Default::default()
        });
        assert!(single.matches_timestamp_pair(Some("2023-05-15T00:01:00Z"), None));
        assert!(single.matches_timestamp_pair(Some("2023-05-15T23:58:00Z"), None));
        assert!(!single.matches_timestamp_pair(Some("2023-05-14T23:59:59Z"), None));
        assert!(!single.matches_timestamp_pair(Some("2023-05-16T00:00:00Z"), None));
    }

    #[test]
    fn deep_recall_preset_and_char_budget_clamping_work_safely() {
        let deep = MemorySearchOptions::for_deep_recall();
        assert_eq!(deep.clamped_context_turns(), 2);
        assert_eq!(deep.clamped_char_budget(), Some(DEEP_RECALL_CHAR_BUDGET));

        let too_low = MemorySearchOptions { char_budget: Some(100), ..Default::default() };
        assert_eq!(too_low.clamped_char_budget(), Some(MIN_RECALL_CHAR_BUDGET));

        let too_high = MemorySearchOptions { char_budget: Some(999_999), ..Default::default() };
        assert_eq!(too_high.clamped_char_budget(), Some(MAX_RECALL_CHAR_BUDGET));
    }
}
