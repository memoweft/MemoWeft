//! Versioned, structured `RecallPacket` (`schema_version = 3`) contract for Memoweft 3.x.
//!
//! Serves both prompt-line rendering (`RecallPacket::render_prompt_lines`) for LLM system
//! context injection and structured JSON serialization for MCP / FFI / eval clients.

use crate::session_channel::MatchedSessionSummary;
use crate::world_maturity::CognitionMaturity;
use crate::world_recall_rank::date_prefix;
use serde::{Deserialize, Serialize};

pub const RECALL_PACKET_SCHEMA_VERSION: u32 = 3;

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct RecallBudgetStats {
    pub max_items: usize,
    pub char_budget: usize,
    pub structured_items: usize,
    pub structured_chars: usize,
    pub evidence_items: usize,
    pub evidence_chars: usize,
    pub adjacent_items: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct RecalledCognitionEntry {
    pub id: String,
    pub target_kind: String,
    pub target_id: String,
    pub target_name: String,
    pub content_type: String,
    pub maturity: CognitionMaturity,
    pub scope: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub valid_at: Option<String>,
    pub content: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub evidence_quote: Option<String>,
    pub prompt_tag: String,
    pub confidence: f64,
    pub cred_status: String,
}

impl RecalledCognitionEntry {
    pub fn render_line(&self) -> String {
        let scope_tag = if self.scope == "episodic_exception" {
            " · One-off"
        } else {
            ""
        };
        let dt = date_prefix(self.valid_at.as_deref());
        let dt_prefix = if dt.is_empty() {
            String::new()
        } else {
            format!("({dt}) ")
        };
        let header = if self.target_id == "self" {
            format!("[{}{scope_tag}]", self.prompt_tag)
        } else {
            format!("[{} · {}{scope_tag}]", self.prompt_tag, self.target_name)
        };
        let quote_suffix = self
            .evidence_quote
            .as_deref()
            .filter(|q| !q.is_empty())
            .map(|q| format!(" (evidence: \"{q}\")"))
            .unwrap_or_default();
        format!("{header} {dt_prefix}{}{quote_suffix}", self.content)
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct RecalledEventEntry {
    pub id: String,
    pub event_type: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub occurred_at: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub time_expression: Option<String>,
    pub content: String,
}

impl RecalledEventEntry {
    pub fn render_line(&self) -> String {
        let dt = date_prefix(self.occurred_at.as_deref());
        let expr = self.time_expression.as_deref().unwrap_or("").trim();
        let when = match (!dt.is_empty(), !expr.is_empty()) {
            (true, true) if expr != dt => format!("{dt} · {expr}"),
            (true, _) => dt,
            (false, true) => expr.to_string(),
            (false, false) => String::new(),
        };
        let ev_label = if self.event_type == "planned" {
            "Planned Event"
        } else {
            "Event"
        };
        let prefix = if when.is_empty() {
            format!("[{ev_label}]")
        } else {
            format!("[{ev_label} · {when}]")
        };
        format!("{prefix} {}", self.content)
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct RecalledHistoricalEntry {
    pub id: String,
    pub status: String,
    pub content_type: String,
    pub target_name: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub valid_at: Option<String>,
    pub content: String,
    pub tag: String,
}

impl RecalledHistoricalEntry {
    pub fn render_line(&self) -> String {
        let dt = date_prefix(self.valid_at.as_deref());
        let dt_tag = if dt.is_empty() {
            String::new()
        } else {
            format!(" · {dt}")
        };
        format!("[{} · {}{dt_tag}] {}", self.tag, self.target_name, self.content)
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct RecalledRelationshipEntry {
    pub source_name: String,
    pub relation_type: String,
    pub target_name: String,
    pub content: String,
}

impl RecalledRelationshipEntry {
    pub fn render_line(&self) -> String {
        format!(
            "[Relationship] {} -({})-> {}: {}",
            self.source_name, self.relation_type, self.target_name, self.content
        )
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct RecalledCommitmentEntry {
    pub kind: String,
    pub content: String,
}

impl RecalledCommitmentEntry {
    pub fn render_line(&self) -> String {
        format!("[Agreement/{}] {}", self.kind, self.content)
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct RecalledMemoryEntry {
    pub id: String,
    pub kind: String,
    pub topic: String,
    pub pinned: bool,
    pub occurred_at: String,
    pub text: String,
}

impl RecalledMemoryEntry {
    pub fn render_line(&self) -> String {
        let dt = date_prefix(Some(&self.occurred_at));
        let dt_tag = if dt.is_empty() {
            String::new()
        } else {
            format!(" · {dt}")
        };
        if self.pinned {
            format!("[Pinned{dt_tag} · {}] {}", self.topic, self.text)
        } else {
            format!("[Memory{dt_tag} · {}] {}", self.topic, self.text)
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ExpandedContextTurn {
    pub turn_index: usize,
    pub occurred_at: String,
    pub is_hit: bool,
    pub user_text: String,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub assistant_text: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct RecalledEvidenceTurn {
    pub id: String,
    pub source_kind: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub session_id: Option<String>,
    pub occurred_at: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub topic: Option<String>,
    pub user_excerpt: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub prior_ai_excerpt: Option<String>,
    pub is_tier1_chronological: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub turn_range: Option<(usize, usize)>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub context_turns: Vec<ExpandedContextTurn>,
}

impl RecalledEvidenceTurn {
    pub fn render_line(&self) -> String {
        let dt = date_prefix(Some(&self.occurred_at));
        let dt_tag = if dt.is_empty() {
            String::new()
        } else {
            format!(" · {dt}")
        };
        let sid_tag = format_sid_tag(self.session_id.as_deref().unwrap_or(""));
        if !self.context_turns.is_empty() {
            let range_tag = match self.turn_range {
                Some((s, e)) if s == e => format!(" · turn {s}"),
                Some((s, e)) => format!(" · turns {s}-{e}"),
                None => String::new(),
            };
            let topic_tag = self
                .topic
                .as_deref()
                .map(str::trim)
                .filter(|t| !t.is_empty() && *t != "对话记录")
                .map(|t| format!(" · {t}"))
                .unwrap_or_default();
            let mut out = format!("[Past Conversation{dt_tag}{sid_tag}{range_tag}{topic_tag}]");
            for ct in &self.context_turns {
                let cdt = date_prefix(Some(&ct.occurred_at));
                let cdt_part = if !cdt.is_empty() && cdt != dt {
                    format!(" ({cdt})")
                } else {
                    String::new()
                };
                if ct.assistant_text.trim().is_empty() {
                    out.push_str(&format!("\n  T{}{cdt_part} User: {}", ct.turn_index, ct.user_text));
                } else {
                    out.push_str(&format!(
                        "\n  T{}{cdt_part} User: {} | Prior AI: {}",
                        ct.turn_index, ct.user_text, ct.assistant_text
                    ));
                }
            }
            return out;
        }
        if let Some(topic) = self.topic.as_deref() {
            if let Some(ai) = self.prior_ai_excerpt.as_deref().filter(|s| !s.is_empty()) {
                format!(
                    "[Past Conversation{dt_tag}{sid_tag} · {topic}] User: {} | Prior AI: {ai}",
                    self.user_excerpt
                )
            } else {
                format!(
                    "[Past Conversation{dt_tag}{sid_tag} · {topic}] User: {}",
                    self.user_excerpt
                )
            }
        } else {
            format!("[Source Quote{dt_tag}{sid_tag}] {}", self.user_excerpt)
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct RecalledAdjacentTurn {
    pub id: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub session_id: Option<String>,
    pub occurred_at: String,
    pub excerpt: String,
}

impl RecalledAdjacentTurn {
    pub fn render_line(&self) -> String {
        let dt = date_prefix(Some(&self.occurred_at));
        let dt_tag = if dt.is_empty() {
            String::new()
        } else {
            format!(" · {dt}")
        };
        let sid_tag = format_sid_tag(self.session_id.as_deref().unwrap_or(""));
        format!("[Session Context{dt_tag}{sid_tag}] {}", self.excerpt)
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct RecallPacket {
    pub schema_version: u32,
    pub query: String,
    pub elapsed_ms: f64,
    pub budget: RecallBudgetStats,
    pub cognitions: Vec<RecalledCognitionEntry>,
    pub events: Vec<RecalledEventEntry>,
    pub historical: Vec<RecalledHistoricalEntry>,
    pub relationships: Vec<RecalledRelationshipEntry>,
    pub commitments: Vec<RecalledCommitmentEntry>,
    pub durable_memories: Vec<RecalledMemoryEntry>,
    pub evidence_turns: Vec<RecalledEvidenceTurn>,
    pub adjacent_context: Vec<RecalledAdjacentTurn>,
    pub matched_sessions: Vec<MatchedSessionSummary>,
}

impl RecallPacket {
    pub fn empty(query: impl Into<String>, max_items: usize, char_budget: usize) -> Self {
        Self {
            schema_version: RECALL_PACKET_SCHEMA_VERSION,
            query: query.into(),
            elapsed_ms: 0.0,
            budget: RecallBudgetStats {
                max_items,
                char_budget,
                ..Default::default()
            },
            cognitions: Vec::new(),
            events: Vec::new(),
            historical: Vec::new(),
            relationships: Vec::new(),
            commitments: Vec::new(),
            durable_memories: Vec::new(),
            evidence_turns: Vec::new(),
            adjacent_context: Vec::new(),
            matched_sessions: Vec::new(),
        }
    }

    /// Filter cognitions and historical transitions to an allow-list of `content_type` values
    /// (case-insensitive) and refresh structured budget counts accordingly.
    pub fn filter_content_types(&mut self, allowed: &[String]) {
        if allowed.is_empty() {
            return;
        }
        let lower: Vec<String> = allowed
            .iter()
            .map(|s| s.trim().to_ascii_lowercase())
            .filter(|s| !s.is_empty())
            .collect();
        if lower.is_empty() {
            return;
        }
        self.cognitions
            .retain(|c| lower.iter().any(|t| t == &c.content_type.to_ascii_lowercase()));
        self.historical
            .retain(|h| lower.iter().any(|t| t == &h.content_type.to_ascii_lowercase()));

        let mut st_items = 0usize;
        let mut st_chars = 0usize;
        for c in &self.cognitions {
            st_items += 1;
            st_chars += c.render_line().chars().count();
        }
        for e in &self.events {
            st_items += 1;
            st_chars += e.render_line().chars().count();
        }
        for h in &self.historical {
            st_items += 1;
            st_chars += h.render_line().chars().count();
        }
        for r in &self.relationships {
            st_items += 1;
            st_chars += r.render_line().chars().count();
        }
        for m in &self.commitments {
            st_items += 1;
            st_chars += m.render_line().chars().count();
        }
        for d in &self.durable_memories {
            st_items += 1;
            st_chars += d.render_line().chars().count();
        }
        self.budget.structured_items = st_items;
        self.budget.structured_chars = st_chars;
    }

    /// Render the canonical balanced prompt lines (`[Observed Fact]`, `[Plan]`, `[Planned Event]`,
    /// `[Historical Plan]`, `[Source Quote]`, `[Past Conversation] ... | Prior AI: ...`,
    /// `[Session Context]`) preserving exact Memoweft 3.2.1 ordering and formatting.
    pub fn render_prompt_lines(&self) -> Vec<String> {
        let mut lines = Vec::with_capacity(
            self.cognitions.len()
                + self.events.len()
                + self.historical.len()
                + self.relationships.len()
                + self.commitments.len()
                + self.durable_memories.len()
                + self.evidence_turns.len()
                + self.adjacent_context.len(),
        );
        for cog in self.cognitions.iter().take(4) {
            lines.push(cog.render_line());
        }
        for ev in self.events.iter().take(2) {
            lines.push(ev.render_line());
        }
        for hist in self.historical.iter().take(2) {
            lines.push(hist.render_line());
        }
        for cog in self.cognitions.iter().skip(4) {
            lines.push(cog.render_line());
        }
        for ev in self.events.iter().skip(2) {
            lines.push(ev.render_line());
        }
        for hist in self.historical.iter().skip(2) {
            lines.push(hist.render_line());
        }
        for rel in &self.relationships {
            lines.push(rel.render_line());
        }
        for cmt in &self.commitments {
            lines.push(cmt.render_line());
        }
        for mem in &self.durable_memories {
            lines.push(mem.render_line());
        }
        for ev in &self.evidence_turns {
            lines.push(ev.render_line());
        }
        for adj in &self.adjacent_context {
            lines.push(adj.render_line());
        }
        lines
    }
}

pub(crate) fn historical_tag_for(status: &str, content_type: &str) -> String {
    let noun = match content_type {
        "plan" => "Plan",
        "preference" => "Preference",
        "opinion" => "Opinion",
        "state" => "State",
        _ => "Fact",
    };
    match status {
        "corrected" => format!("Corrected Prior {noun}"),
        "refined" => format!("Refined Prior {noun}"),
        "retracted" => format!("Retracted Prior {noun}"),
        _ => format!("Historical {noun}"),
    }
}

pub(crate) fn format_sid_tag(sid: &str) -> String {
    let trimmed = sid.trim();
    if trimmed.is_empty() {
        String::new()
    } else {
        format!(" · {trimmed}")
    }
}
