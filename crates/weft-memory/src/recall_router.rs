//! Turn-level scene & context-aware recall router for M-Weft Living Memory 3.1.
//!
//! Design principle: Empower the model with conversational context continuity and quiet restraint
//! on pure acknowledgments — NEVER suffocate a capable model with rigid keyword blocks.

use crate::world_types::ModelTier;
use crate::{MemoryError, MemoryService};
use chrono::Utc;
use rusqlite::params;
use serde::Serialize;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum TurnRecallMode {
    /// Pure 1-4 char acknowledgment/continuation ("好的"/"继续"/"ok") -> standing pinned rules only, no recall_count inflation.
    QuietAck,
    /// Large pasted code/log/translation payload -> lighter prompt budget while keeping `memory_search` fully open.
    FocusedTool,
    /// Short/elliptical follow-up ("老规矩，别太累就行") -> enrich query with recent session context.
    ContextEnriched,
    /// Normal full hybrid recall.
    Standard,
}

#[derive(Debug, Clone, Default)]
pub struct TurnRecallInput {
    pub user_text: String,
    pub recent_user_turns: Vec<String>,
    pub recent_assistant_turn: Option<String>,
    pub tier: ModelTier,
    pub limit: usize,
}

#[derive(Debug, Clone)]
pub struct TurnRecallPlan {
    pub mode: TurnRecallMode,
    pub effective_query: String,
    pub lines: Vec<String>,
}

fn is_pure_ack_utterance(raw: &str) -> bool {
    let clean: String = raw
        .trim()
        .to_lowercase()
        .chars()
        .filter(|c| !matches!(c, ' ' | '，' | '。' | '！' | '？' | ',' | '.' | '!' | '?' | '~' | '～' | '…'))
        .collect();
    if clean.is_empty() {
        return true;
    }
    matches!(
        clean.as_str(),
        "好" | "好的" | "好呀" | "好嘞" | "行" | "行吧" | "可以" | "嗯" | "嗯嗯" | "哦" | "哦哦"
            | "收到" | "明白" | "了解了" | "知道了" | "谢谢" | "感谢" | "多谢" | "继续" | "下一步"
            | "哈哈" | "哈哈哈" | "ok" | "okay" | "yes" | "yep" | "sure" | "thanks" | "thx"
            | "gotit" | "continue" | "goahead" | "next"
    )
}

fn looks_like_pasted_tool_payload(raw: &str) -> bool {
    let trimmed = raw.trim();
    if trimmed.chars().count() < 420 {
        return false;
    }
    let low = trimmed.to_lowercase();
    let has_personal_cue = [
        "我喜欢", "我习惯", "我之前", "还记得", "上次", "帮我记", "我的", "我们", "记住",
        "remember", "last time", "my preference", "about me", "i usually", "i told you",
    ]
    .iter()
    .any(|k| low.contains(k));
    if has_personal_cue {
        return false;
    }
    let has_code_fence = trimmed.contains("```");
    let code_lines = trimmed
        .lines()
        .filter(|l| {
            let s = l.trim();
            s.starts_with("at ")
                || s.starts_with("Traceback")
                || s.starts_with("Error:")
                || s.starts_with("error[E")
                || s.contains("fn ")
                || s.contains("pub fn ")
                || s.contains("const ")
                || s.contains("function ")
                || s.contains("import ")
                || s.starts_with('{')
                || s.starts_with('"')
                || s.ends_with(';')
                || s.ends_with('{')
        })
        .count();
    has_code_fence || code_lines >= 6
}

fn needs_context_enrichment(raw: &str) -> bool {
    let trimmed = raw.trim();
    let chars = trimmed.chars().count();
    if chars >= 72 {
        return false;
    }
    let low = trimmed.to_lowercase();
    let anaphora = [
        "那家", "那个", "那些", "那种", "这个", "这家", "老规矩", "老样子", "照旧", "一样",
        "刚才", "上面", "前面", "它", "他们", "她们", "这家店", "那次", "上次那个", "换一个",
        "别太", "还是", "那就", "那行", "顺便", "另外", "还有呢",
        "that one", "same as before", "as usual", "what about it", "that place", "him", "her", "them",
    ]
    .iter()
    .any(|k| low.contains(k));
    anaphora || chars <= 22
}

impl MemoryService {
    /// Scene- and context-aware turn recall router (never blocks `memory_search` tool usage).
    pub fn recall_for_conversation_turn(
        &self,
        owner_id: &str,
        input: &TurnRecallInput,
    ) -> Result<TurnRecallPlan, MemoryError> {
        let raw = input.user_text.trim();
        let cap = input.limit.max(12);
        if raw.is_empty() || is_pure_ack_utterance(raw) {
            let pinned = self.standing_pinned_lines_readonly(owner_id, input.tier, 3)?;
            return Ok(TurnRecallPlan {
                mode: TurnRecallMode::QuietAck,
                effective_query: String::new(),
                lines: pinned,
            });
        }
        if looks_like_pasted_tool_payload(raw) {
            let head: String = raw.chars().take(240).collect();
            let lines = self.recall_prompt_lines_with_tier(owner_id, &head, 6, input.tier)?;
            return Ok(TurnRecallPlan {
                mode: TurnRecallMode::FocusedTool,
                effective_query: head,
                lines,
            });
        }
        if needs_context_enrichment(raw)
            && (!input.recent_user_turns.is_empty()
                || input.recent_assistant_turn.as_deref().is_some_and(|s| !s.trim().is_empty()))
        {
            let mut parts: Vec<String> = vec![raw.to_string()];
            if let Some(prev_u) = input.recent_user_turns.last().map(|s| s.trim()).filter(|s| !s.is_empty()) {
                parts.push(weft_core::truncate_chars(prev_u, 120));
            }
            if let Some(prev_a) = input.recent_assistant_turn.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
                parts.push(weft_core::truncate_chars(prev_a, 90));
            }
            let enriched = parts.join(" ");
            let lines = self.recall_prompt_lines_with_tier(owner_id, &enriched, cap, input.tier)?;
            return Ok(TurnRecallPlan {
                mode: TurnRecallMode::ContextEnriched,
                effective_query: enriched,
                lines,
            });
        }
        let lines = self.recall_prompt_lines_with_tier(owner_id, raw, cap, input.tier)?;
        Ok(TurnRecallPlan {
            mode: TurnRecallMode::Standard,
            effective_query: raw.to_string(),
            lines,
        })
    }

    /// Read compact standing `[Pinned]` rules without inflating recall_count on quiet acks.
    fn standing_pinned_lines_readonly(
        &self,
        owner_id: &str,
        tier: ModelTier,
        limit: usize,
    ) -> Result<Vec<String>, MemoryError> {
        let now_ms = Utc::now().timestamp_millis();
        let sup_terms = self.active_suppression_terms(owner_id).unwrap_or_default();
        self.db
            .with_conn(|conn| {
                let cloud_deny = if tier == ModelTier::Cloud {
                    Some(crate::cloud_privacy::CloudDenySet::load(conn, owner_id)?)
                } else {
                    None
                };
                let mut stmt = conn.prepare(
                    "SELECT * FROM memories WHERE owner_id=?1 AND pinned=1 AND kind != 'episode'
                     AND status != 'deleted' AND expired=0 AND muted=0 AND secret=0
                     ORDER BY updated_at DESC LIMIT 12",
                )?;
                let mut out = Vec::new();
                for item in stmt
                    .query_map(params![owner_id], |r| Self::row_to_memory(r, now_ms))?
                    .flatten()
                {
                    if !item.allow_local_read {
                        continue;
                    }
                    if tier == ModelTier::Cloud
                        && (!item.allow_cloud_read
                            || weft_core::is_secret_memory_text(&item.text)
                            || cloud_deny.as_ref().is_some_and(|d| d.blocks_memory(owner_id, &item)))
                    {
                        continue;
                    }
                    if !sup_terms.is_empty()
                        && crate::suppression::text_matches_terms(&format!("{} {}", item.topic, item.text), &sup_terms)
                    {
                        continue;
                    }
                    out.push(format!("[Pinned · {}] {}", item.topic, item.text));
                    if out.len() >= limit {
                        break;
                    }
                }
                Ok(out)
            })
            .map_err(Into::into)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{AddManualInput, RecordEpisodeInput};
    use weft_storage::WeftDb;

    #[test]
    fn quiet_ack_returns_only_pinned_without_inflating_recall_count() {
        let db = WeftDb::open_in_memory().unwrap();
        let svc = MemoryService::new(db);
        let owner = "owner-quiet-ack";
        let pin = svc.add_manual(owner, AddManualInput {
            text: "回复尽量先给结论，避免长篇大论说教".into(),
            topic: Some("沟通偏好".into()),
            pinned: Some(true),
            explicit: Some(true),
            ..Default::default()
        }).unwrap();
        svc.record_episode(owner, RecordEpisodeInput {
            session_id: "s1".into(),
            user_text: "昨天晚上吃了一碗牛肉面".into(),
            ..Default::default()
        }).unwrap();
        let plan = svc.recall_for_conversation_turn(owner, &TurnRecallInput {
            user_text: "好的".into(),
            tier: ModelTier::Local,
            limit: 16,
            ..Default::default()
        }).unwrap();
        assert_eq!(plan.mode, TurnRecallMode::QuietAck);
        assert_eq!(plan.lines.len(), 1);
        assert!(plan.lines[0].contains("先给结论"));
        let after = svc.search_memories(owner, "", 10).unwrap().into_iter().find(|m| m.id == pin.id).unwrap();
        assert_eq!(after.recall_count, 0, "quiet ack MUST NOT inflate recall_count");
    }

    #[test]
    fn context_enriched_resolves_chinese_elliptical_followup() {
        let db = WeftDb::open_in_memory().unwrap();
        let svc = MemoryService::new(db);
        let owner = "owner-elliptical";
        svc.add_manual(owner, AddManualInput {
            text: "带父母周末周边出游偏好温泉民宿，不喜欢爬陡山太累".into(),
            topic: Some("家庭出游".into()),
            explicit: Some(true),
            ..Default::default()
        }).unwrap();
        let plan = svc.recall_for_conversation_turn(owner, &TurnRecallInput {
            user_text: "老规矩，别太累就行".into(),
            recent_user_turns: vec!["周末想带爸妈去周边放松两天".into()],
            recent_assistant_turn: Some("更倾向温泉还是爬山？".into()),
            tier: ModelTier::Local,
            limit: 12,
        }).unwrap();
        assert_eq!(plan.mode, TurnRecallMode::ContextEnriched);
        assert!(plan.lines.iter().any(|l| l.contains("温泉民宿")), "got: {:?}", plan.lines);
    }
}
