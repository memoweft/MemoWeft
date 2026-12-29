//! Session memory window reader (hit-centered + multi-session batch), query-centered
//! ranked agent memory-search channel, and recall reinforcement for Memoweft 3.2.

use crate::lexical::content_overlap_ratio;
use crate::world_currentness::all_evidence_current;
use crate::world_recall_rank::{date_prefix, extract_query_excerpt, lexical_relevance};
use crate::world_types::{CurrentnessSurface, ModelTier};
use crate::{MemoryError, MemoryService};
use chrono::Utc;
use rusqlite::params;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeSet, HashMap};
use weft_core::MemoryItem;

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SessionMemoryTurn {
    pub turn_index: usize,
    pub occurred_at: String,
    pub topic: String,
    pub user_quote: String,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub assistant_outcome: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SessionWindowBundle {
    pub session_id: String,
    pub total_turns: usize,
    pub turns: Vec<SessionMemoryTurn>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct MatchedSessionSummary {
    pub session_id: String,
    pub date: String,
    pub topic: String,
    pub hit_turns: usize,
    pub preview: String,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct RankedMemoryChannel {
    pub query: String,
    pub recalled_lines: Vec<String>,
    pub matched_sessions: Vec<MatchedSessionSummary>,
}

struct SessionHitAccumulator {
    date: String,
    topic: String,
    raw_turns: Vec<String>,
    excerpts: Vec<String>,
}

impl MemoryService {
    /// Backward-compatible full/capped session window reader.
    pub fn read_session_memory_window(
        &self,
        owner_id: &str,
        session_id: &str,
        limit: usize,
        tier: ModelTier,
    ) -> Result<Vec<SessionMemoryTurn>, MemoryError> {
        Ok(self
            .read_session_memory_window_for_query(owner_id, session_id, None, limit, tier)?
            .turns)
    }

    /// Read ordered memory turns (`episodes` + `world_evidence` fallback) for a single non-private
    /// session. Never truncates the bottom half of >12-turn sessions before scoring: loads all
    /// turns of the session (up to 200) and centers `limit` around query-matching turns + `±1`
    /// neighbors in chronological order.
    pub fn read_session_memory_window_for_query(
        &self,
        owner_id: &str,
        session_id: &str,
        query: Option<&str>,
        limit: usize,
        tier: ModelTier,
    ) -> Result<SessionWindowBundle, MemoryError> {
        let sid = session_id.trim();
        if sid.is_empty() || self.db.private_session(owner_id, sid).unwrap_or(false) {
            return Ok(SessionWindowBundle { session_id: sid.to_string(), total_turns: 0, turns: Vec::new() });
        }
        let cap = limit.clamp(1, 36);
        let now_iso = Utc::now().to_rfc3339();
        let sup_terms = self.active_suppression_terms(owner_id).unwrap_or_default();
        let mut all_turns: Vec<SessionMemoryTurn> = self.db.with_conn(|conn| {
            let cloud_deny = (tier == ModelTier::Cloud)
                .then(|| crate::cloud_privacy::CloudDenySet::load(conn, owner_id))
                .transpose()?;
            let mut turns = Vec::new();
            let mut stmt = conn.prepare(
                "SELECT id, topic, user_quote, assistant_outcome, occurred_at, event_id, message_id
                 FROM episodes WHERE owner_id=?1 AND session_id=?2 AND private=0
                 ORDER BY rowid ASC LIMIT 200",
            )?;
            let rows = stmt.query_map(params![owner_id, sid], |r| {
                Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?, r.get::<_, String>(2)?,
                    r.get::<_, String>(3)?, r.get::<_, String>(4)?, r.get::<_, Option<String>>(5)?,
                    r.get::<_, Option<String>>(6)?))
            })?;
            for (_id, topic, mut uq, mut ao, occ, ev_id, msg_id) in rows.flatten() {
                if crate::suppression::is_forget_request_text(&uq) { continue; }
                if let Some(d) = cloud_deny.as_ref() {
                    if d.text_is_denied(&uq)
                        || ev_id.as_deref().is_some_and(|e| d.text_is_denied(e))
                        || msg_id.as_deref().is_some_and(|m| d.text_is_denied(m))
                    {
                        continue;
                    }
                    if !ao.is_empty() && d.text_is_denied(&ao) { ao.clear(); }
                }
                if !sup_terms.is_empty() {
                    let Some(red_u) = crate::suppression::redact_text_by_terms(&uq, &sup_terms) else { continue };
                    uq = red_u;
                    ao = crate::suppression::redact_text_by_terms(&ao, &sup_terms).unwrap_or_default();
                }
                turns.push(SessionMemoryTurn {
                    turn_index: turns.len() + 1,
                    occurred_at: date_prefix(Some(&occ)),
                    topic,
                    user_quote: weft_core::truncate_chars(&uq, 600),
                    assistant_outcome: weft_core::truncate_chars(&ao, 620),
                });
            }
            if !turns.is_empty() { return Ok(turns); }
            let mut estmt = conn.prepare(
                "SELECT id FROM world_evidence WHERE owner_id=?1 AND session_id=?2 AND deleted_at IS NULL
                 ORDER BY rowid ASC LIMIT 200",
            )?;
            let ev_ids: Vec<String> = estmt
                .query_map(params![owner_id, sid], |r| r.get::<_, String>(0))?
                .flatten()
                .collect();
            for eid in ev_ids {
                if !all_evidence_current(conn, owner_id, std::slice::from_ref(&eid), CurrentnessSurface::Recall, tier, &now_iso).unwrap_or(false) {
                    continue;
                }
                if let Ok(mut ev) = crate::world_query::load_evidence_row(conn, owner_id, &eid) {
                    if ev.deleted_at.is_some()
                        || crate::suppression::is_forget_request_text(&ev.raw_content)
                        || cloud_deny.as_ref().is_some_and(|d| d.blocks_evidence(owner_id, &ev))
                    {
                        continue;
                    }
                    if let Some(d) = cloud_deny.as_ref() { d.sanitize_evidence_for_cloud(&mut ev); }
                    let raw = if !sup_terms.is_empty() {
                        let Some(r) = crate::suppression::redact_text_by_terms(&ev.raw_content, &sup_terms) else { continue };
                        r
                    } else {
                        ev.raw_content
                    };
                    turns.push(SessionMemoryTurn {
                        turn_index: turns.len() + 1,
                        occurred_at: date_prefix(Some(&ev.occurred_at)),
                        topic: "对话记录".into(),
                        user_quote: weft_core::truncate_chars(&raw, 600),
                        assistant_outcome: String::new(),
                    });
                }
            }
            Ok(turns)
        })?;

        let total_turns = all_turns.len();
        if total_turns <= cap {
            return Ok(SessionWindowBundle { session_id: sid.to_string(), total_turns, turns: all_turns });
        }
        let q_low = query.unwrap_or("").trim().to_lowercase();
        if q_low.is_empty() {
            all_turns.truncate(cap);
            return Ok(SessionWindowBundle { session_id: sid.to_string(), total_turns, turns: all_turns });
        }

        // Score every turn in the session and keep top matching turns + `±1` adjacent context
        let mut scored: Vec<(f64, usize)> = all_turns
            .iter()
            .enumerate()
            .map(|(i, t)| {
                let hay = format!("{} {} {}", t.topic, t.user_quote, t.assistant_outcome).to_lowercase();
                (lexical_relevance(&hay, &q_low), i)
            })
            .collect();
        scored.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));

        let mut picked: BTreeSet<usize> = BTreeSet::new();
        for &(sc, idx) in &scored {
            if sc <= 0.0 && !picked.is_empty() {
                break;
            }
            picked.insert(idx);
            if picked.len() < cap && idx > 0 {
                picked.insert(idx - 1);
            }
            if picked.len() < cap && idx + 1 < total_turns {
                picked.insert(idx + 1);
            }
            if picked.len() >= cap {
                break;
            }
        }
        for i in 0..total_turns {
            if picked.len() >= cap {
                break;
            }
            picked.insert(i);
        }
        let turns: Vec<SessionMemoryTurn> = picked
            .into_iter()
            .take(cap)
            .map(|i| all_turns[i].clone())
            .collect();
        Ok(SessionWindowBundle {
            session_id: sid.to_string(),
            total_turns,
            turns,
        })
    }

    /// Batch multi-session window reader (up to 5 sessions in one tool call) for `3+`-session
    /// aggregations and cross-session timeline verification.
    pub fn read_multi_session_memory_windows(
        &self,
        owner_id: &str,
        session_ids: &[String],
        query: Option<&str>,
        per_session_limit: usize,
        tier: ModelTier,
    ) -> Result<Vec<SessionWindowBundle>, MemoryError> {
        let mut seen = BTreeSet::new();
        let mut out = Vec::new();
        let per_cap = per_session_limit.clamp(4, 18);
        for raw_sid in session_ids {
            let sid = raw_sid.trim();
            if sid.is_empty() || !seen.insert(sid.to_string()) {
                continue;
            }
            let bundle =
                self.read_session_memory_window_for_query(owner_id, sid, query, per_cap, tier)?;
            out.push(bundle);
            if out.len() >= 5 {
                break;
            }
        }
        Ok(out)
    }

    /// High-signal ranked memory exploration channel for `memory_search` (backward-compatible
    /// wrapper delegating to `search_ranked_memory_channel_with_options` with default options).
    pub fn search_ranked_memory_channel(
        &self,
        owner_id: &str,
        query: &str,
        limit: usize,
        tier: ModelTier,
    ) -> Result<RankedMemoryChannel, MemoryError> {
        self.search_ranked_memory_channel_with_options(
            owner_id,
            query,
            limit,
            tier,
            &crate::MemorySearchOptions::default(),
        )
    }
}

pub(crate) fn summarize_matched_sessions(
    query: &str,
    episodes: &[MemoryItem],
    evidences: &[crate::world_types::WorldEvidence],
) -> Vec<MatchedSessionSummary> {
    let q_low = query.trim().to_lowercase();
    let mut order: Vec<String> = Vec::new();
    let mut acc: HashMap<String, SessionHitAccumulator> = HashMap::new();

    let mut record_hit =
        |sid: String, date: String, topic: String, user_text: &str, asst_text: &str| {
            if sid.is_empty() {
                return;
            }
            let entry = acc.entry(sid.clone()).or_insert_with(|| {
                order.push(sid);
                SessionHitAccumulator {
                    date: date.clone(),
                    topic: topic.clone(),
                    raw_turns: Vec::new(),
                    excerpts: Vec::new(),
                }
            });
            if entry.date.is_empty() && !date.is_empty() {
                entry.date = date;
            }
            if (entry.topic.is_empty() || entry.topic == "对话记录") && !topic.is_empty() {
                entry.topic = topic;
            }
            if entry
                .raw_turns
                .iter()
                .any(|t| content_overlap_ratio(user_text, t) >= 0.62)
            {
                return;
            }
            let u_rel = lexical_relevance(&user_text.to_lowercase(), &q_low);
            let a_rel = if asst_text.trim().is_empty() {
                0.0
            } else {
                lexical_relevance(&asst_text.to_lowercase(), &q_low)
            };
            let max_ex = if entry.excerpts.is_empty() { 165 } else { 115 };
            let ex = if a_rel >= 5.0 && a_rel > u_rel + 2.0 {
                format!(
                    "{} [Prior AI: {}]",
                    extract_query_excerpt(user_text, query, 95),
                    extract_query_excerpt(asst_text, query, 100)
                )
            } else {
                extract_query_excerpt(user_text, query, max_ex)
            };
            entry.raw_turns.push(user_text.to_string());
            if entry.excerpts.len() < 2 {
                entry.excerpts.push(ex);
            }
        };

    for ep in episodes {
        if let Some(sid) = ep.source.session_id.as_deref().filter(|s| !s.is_empty()) {
            record_hit(
                sid.to_string(),
                date_prefix(Some(&ep.occurred_at)),
                ep.topic.clone(),
                &ep.user_quote,
                &ep.assistant_outcome,
            );
        }
    }
    for ev in evidences {
        if let Some(sid) = ev.session_id.as_deref().filter(|s| !s.is_empty()) {
            record_hit(
                sid.to_string(),
                date_prefix(Some(&ev.occurred_at)),
                "对话记录".into(),
                &ev.raw_content,
                "",
            );
        }
    }

    let mut sessions = Vec::new();
    for sid in order.into_iter().take(10) {
        if let Some(entry) = acc.remove(&sid) {
            let hit_turns = entry.raw_turns.len().max(1);
            let preview = weft_core::truncate_chars(&entry.excerpts.join(" // "), 280);
            sessions.push(MatchedSessionSummary {
                session_id: sid,
                date: entry.date,
                topic: if entry.topic.is_empty() {
                    "对话记录".into()
                } else {
                    entry.topic
                },
                hit_turns,
                preview,
            });
        }
    }
    sessions
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{RecordEpisodeInput, RecordEvidenceInput};
    use weft_storage::WeftDb;

    #[test]
    fn session_window_reads_ordered_turns_centers_deep_hits_and_supports_batch_sessions() {
        let db = WeftDb::open_in_memory().unwrap();
        let svc = MemoryService::new(db);
        let owner = "owner-sess-win";
        svc.record_episode(owner, RecordEpisodeInput {
            session_id: "s-shop".into(),
            user_text: "我平时最爱逛 Target 超市买日用品".into(),
            assistant_text: Some("Target 的优惠券活动挺多的。".into()),
            occurred_at: Some("2026-05-01T10:00:00Z".into()),
            ..Default::default()
        }).unwrap();
        svc.record_episode(owner, RecordEpisodeInput {
            session_id: "s-shop".into(),
            user_text: "上周日顺手用掉了一张 5 美元咖啡奶精优惠券".into(),
            occurred_at: Some("2026-05-01T10:02:00Z".into()),
            ..Default::default()
        }).unwrap();
        svc.record_world_evidence(owner, RecordEvidenceInput {
            source_kind: "chat".into(),
            session_id: Some("s-shop".into()),
            raw_content: "上周日顺手用掉了一张 5 美元咖啡奶精优惠券".into(),
            occurred_at: Some("2026-05-01T10:02:00Z".into()),
            ..Default::default()
        }).unwrap();
        let ch = svc.search_ranked_memory_channel(owner, "咖啡奶精优惠券", 12, ModelTier::Local).unwrap();
        assert!(ch.matched_sessions.iter().any(|s| s.session_id == "s-shop"), "got: {:?}", ch.matched_sessions);
        let win = svc.read_session_memory_window(owner, "s-shop", 10, ModelTier::Local).unwrap();
        assert_eq!(win.len(), 2);
        assert!(win[0].user_quote.contains("Target"));
        assert!(win[1].user_quote.contains("咖啡奶精"));

        // >20-turn session MUST NOT drop turn 19 when `limit=6` and query matches turn 19!
        for i in 1..=22 {
            let txt = if i == 19 {
                "By the way, I bought my Bell Zephyr cycling helmet for $120 downtown.".to_string()
            } else {
                format!("General morning commuting weather chat turn number {i} in springtime.")
            };
            svc.record_episode(owner, RecordEpisodeInput {
                session_id: "s-long".into(),
                user_text: txt,
                occurred_at: Some("2026-05-03T09:00:00Z".into()),
                ..Default::default()
            }).unwrap();
        }
        let focused = svc
            .read_session_memory_window_for_query(owner, "s-long", Some("Bell Zephyr helmet cost"), 6, ModelTier::Local)
            .unwrap();
        assert_eq!(focused.total_turns, 22);
        assert_eq!(focused.turns.len(), 6);
        assert!(
            focused.turns.iter().any(|t| t.turn_index == 19 && t.user_quote.contains("$120")),
            "turn 19 must be retained in query-centered window: {:?}",
            focused.turns
        );

        let batch = svc
            .read_multi_session_memory_windows(
                owner,
                &["s-shop".to_string(), "s-long".to_string()],
                Some("Bell Zephyr helmet"),
                6,
                ModelTier::Local,
            )
            .unwrap();
        assert_eq!(batch.len(), 2);
        assert!(batch[1].turns.iter().any(|t| t.user_quote.contains("Bell Zephyr")));
    }
}
