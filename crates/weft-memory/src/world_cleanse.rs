//! Living Memory Audit & New-Rule Cleansing Engine (`M-Weft 2.1.5`).
//!
//! 1. Deterministically purges leaked secrets / `IP:port:user:pass` proxy credentials from all
//!    memory tables, FTS indexes, and semantic vectors.
//! 2. Collects active memories & cognitions with their original `world_evidence` + `preceding_ai_context`
//!    so an LLM can horizontally review them against M-Weft's self-contained multi-realm rules:
//!    - `keep`: clean, self-contained, durable
//!    - `rewrite`: fuse context into a clean self-contained cognition
//!    - `to_event`: weave warm shared moments/stories into complete 1-sentence `world_events`
//!    - `drop`: remove throwaway UI gripes, expired transient states, one-off commands, or duplicates.

use crate::world_types::{RecordEventInput, WorldPermissions};
use crate::{MemoryError, MemoryService};
use chrono::Utc;
use regex::Regex;
use rusqlite::params;
use serde::{Deserialize, Serialize};
use serde_json::json;
use std::collections::{HashMap, HashSet};
use std::sync::LazyLock;
use uuid::Uuid;
use weft_core::{derive_topic_from_text, is_secret_memory_text, MemoryLayer};
use weft_storage::world_schema::advance_world_revision;

static THINK_BLOCK_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?s)<think>.*?</think>").unwrap());
static CODE_FENCE_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?s)```(?:json)?\s*(.*?)\s*```").unwrap());

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SecretPurgeReport {
    pub purged_memories: usize,
    pub purged_cognitions: usize,
    pub purged_evidences: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct CleanseCandidate {
    pub id: String,
    pub source: String, // "cognition" | "memory"
    pub kind: String,
    pub content: String,
    pub formed_by: String,
    pub occurred_at: String,
    pub preceding_ai: Option<String>,
    pub raw_quote: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct CleanseAction {
    pub id: String,
    #[serde(default)]
    pub source: String,
    pub decision: String, // "keep" | "rewrite" | "to_event" | "drop"
    #[serde(default)]
    pub rewritten_content: Option<String>,
    #[serde(default)]
    pub target_kind: Option<String>,
    #[serde(default)]
    pub content_type: Option<String>,
    #[serde(default)]
    pub event_type: Option<String>,
    #[serde(default)]
    pub reason: String,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct CleansePlan {
    #[serde(default)]
    pub actions: Vec<CleanseAction>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct CleanseDetail {
    pub id: String,
    pub decision: String,
    pub before: String,
    pub after: Option<String>,
    pub reason: String,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct CleanseApplyReport {
    pub kept: usize,
    pub rewritten: usize,
    pub converted_to_events: usize,
    pub dropped: usize,
    pub secrets_purged: usize,
    pub world_revision: u64,
    pub details: Vec<CleanseDetail>,
}

pub const MEMORY_CLEANSE_SYSTEM_PROMPT: &str = r#"You are M-Weft's Memory Cleansing & Star-Weaving Editor. Output ONLY one valid JSON object matching the schema below (no markdown, no explanation).

Review the batch of existing memory items HORIZONTALLY alongside their original quotes and `preceding_ai` context. Decide one action per `id`:

1. `keep`: Already clean, self-contained, accurate, and non-redundant.
2. `rewrite`: Carries a genuine lasting fact, preference, habit, relationship, project rule, or world knowledge, BUT is currently a raw legacy utterance (e.g. clunky "用户..." copy-paste, dangling context, or slightly messy phrasing). Rewrite `rewrittenContent` into one crisp, natural, self-contained sentence in the user's original language (preserve exact names/years/tools/facts; NEVER invent unstated facts).
3. `to_event`: Represents a warm, memorable shared moment, fun conversation, or milestone worth preserving on the living Star-Sphere (e.g., playing an age-guessing game together and chatting about childhood phones, or finishing a major milestone). Synthesize `rewrittenContent` into ONE warm, complete, self-contained story sentence (set `eventType` to `"shared_moment"` or `"milestone"`). When multiple fragments belong to the SAME shared moment (e.g., "哈哈猜错了" + "哈哈猜对了"), convert ONE representative item to `to_event` with the complete story and mark the other duplicate fragments as `drop`!
4. `drop`: MUST drop if ANY of these apply:
   - Throwaway UI gripes or transient reactions with no lasting value ("怎么感觉很难看= =", "图标有点丑= =").
   - Expired transient states ("现在手机正常了", "刚才换了个节点").
   - One-off task/tool commands ("再逆向反重力和Claude", "搜一首歌加入歌单", "把消息发给反重力").
   - Dangling unrecoverable fragments ("哈哈猜对了") whose real fact is ALREADY captured by another item or by a `to_event` item in this batch.
   - Duplicates/near-duplicates superseded by a clearer item in this batch.
   - ANY secret, password, API key, token, or `IP:port:user:pass` credential.

OUTPUT JSON SCHEMA:
{
  "actions": [
    {
      "id": "exact item id",
      "decision": "keep" | "rewrite" | "to_event" | "drop",
      "rewrittenContent": "required for rewrite/to_event, null otherwise",
      "targetKind": "self" | "world" | "entity" | "assistant",
      "contentType": "fact" | "preference" | "attribute" | "rule" | "world_knowledge" | "worldview",
      "eventType": "shared_moment" | "milestone" | "occurred",
      "reason": "short English reason"
    }
  ]
}"#;

pub fn prepare_cleanse_prompt(candidates: &[CleanseCandidate]) -> (String, String) {
    prepare_cleanse_prompt_with_context(candidates, &[])
}

pub fn prepare_cleanse_prompt_with_context(
    candidates: &[CleanseCandidate],
    all_active_context: &[String],
) -> (String, String) {
    let payload = json!({
        "count": candidates.len(),
        "otherActiveMemoriesAndEvents": all_active_context,
        "items": candidates.iter().map(|c| json!({
            "id": c.id, "source": c.source, "formedBy": c.formed_by,
            "occurredAt": c.occurred_at, "content": c.content,
            "rawQuote": c.raw_quote, "precedingAi": c.preceding_ai,
        })).collect::<Vec<_>>(),
    });
    (MEMORY_CLEANSE_SYSTEM_PROMPT.to_string(), serde_json::to_string(&payload).unwrap_or_else(|_| "{}".into()))
}

pub fn parse_cleanse_plan(raw: &str) -> Result<CleansePlan, String> {
    let no_think = THINK_BLOCK_RE.replace_all(raw, "");
    let candidate = if let Some(cap) = CODE_FENCE_RE.captures(&no_think) {
        cap[1].trim().to_string()
    } else if let (Some(s), Some(e)) = (no_think.find('{'), no_think.rfind('}')) {
        no_think[s..=e].trim().to_string()
    } else {
        no_think.trim().to_string()
    };
    serde_json::from_str::<CleansePlan>(&candidate)
        .map_err(|e| format!("Invalid cleanse plan JSON: {e}"))
}

impl MemoryService {
    /// Deterministically purge leaked secrets / `IP:port:user:pass` credentials across all memory tables.
    pub fn purge_secret_memories(&self, owner_id: &str) -> Result<SecretPurgeReport, MemoryError> {
        let mut report = SecretPurgeReport::default();
        self.db.with_conn(|conn| {
            let tx = conn.unchecked_transaction()?;
            // 1. Legacy `memories` table
            let mem_rows: Vec<(String, String, String, String)> = {
                let mut stmt = tx.prepare("SELECT kind, id, text, user_quote FROM memories WHERE owner_id=?1")?;
                let rows = stmt.query_map(params![owner_id], |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?)))?.flatten().collect();
                rows
            };
            for (kind, id, text, quote) in mem_rows {
                if is_secret_memory_text(&text) || is_secret_memory_text(&quote) {
                    tx.execute("DELETE FROM memories WHERE owner_id=?1 AND kind=?2 AND id=?3", params![owner_id, kind, id])?;
                    let _ = tx.execute("DELETE FROM memories_fts WHERE owner_id=?1 AND kind=?2 AND id=?3", params![owner_id, kind, id]);
                    let _ = tx.execute("DELETE FROM memory_vectors WHERE owner_id=?1 AND item_id=?2", params![owner_id, id]);
                    let _ = tx.execute("DELETE FROM semantic_vectors WHERE owner_id=?1 AND item_id=?2", params![owner_id, id]);
                    report.purged_memories += 1;
                }
            }
            // 2. `world_cognitions` table
            let cog_rows: Vec<(String, String)> = {
                let mut stmt = tx.prepare("SELECT id, content FROM world_cognitions WHERE owner_id=?1")?;
                let rows = stmt.query_map(params![owner_id], |r| Ok((r.get(0)?, r.get(1)?)))?.flatten().collect();
                rows
            };
            for (id, content) in cog_rows {
                if is_secret_memory_text(&content) {
                    tx.execute("DELETE FROM world_cognitions WHERE owner_id=?1 AND id=?2", params![owner_id, id])?;
                    let _ = tx.execute("DELETE FROM world_cognitions_fts WHERE owner_id=?1 AND id=?2", params![owner_id, id]);
                    let _ = tx.execute("DELETE FROM world_item_evidence WHERE owner_id=?1 AND item_id=?2", params![owner_id, id]);
                    let _ = tx.execute("DELETE FROM semantic_vectors WHERE owner_id=?1 AND item_id=?2", params![owner_id, id]);
                    report.purged_cognitions += 1;
                }
            }
            // 3. `world_evidence` table
            let ev_rows: Vec<(String, String)> = {
                let mut stmt = tx.prepare("SELECT id, raw_content FROM world_evidence WHERE owner_id=?1 AND deleted_at IS NULL")?;
                let rows = stmt.query_map(params![owner_id], |r| Ok((r.get(0)?, r.get(1)?)))?.flatten().collect();
                rows
            };
            let now = Utc::now().to_rfc3339();
            for (id, raw) in ev_rows {
                if is_secret_memory_text(&raw) {
                    tx.execute(
                        "UPDATE world_evidence SET deleted_at=?3, raw_content='[redacted]', summary='[redacted]' WHERE owner_id=?1 AND id=?2",
                        params![owner_id, id, now],
                    )?;
                    let _ = tx.execute("DELETE FROM world_evidence_fts WHERE owner_id=?1 AND id=?2", params![owner_id, id]);
                    let _ = tx.execute("DELETE FROM semantic_vectors WHERE owner_id=?1 AND item_id=?2", params![owner_id, id]);
                    report.purged_evidences += 1;
                }
            }
            if report.purged_memories + report.purged_cognitions + report.purged_evidences > 0 {
                let _ = advance_world_revision(&tx, owner_id, &now);
            }
            tx.commit()?;
            Ok(())
        })?;
        Ok(report)
    }

    /// Collect active `world_cognitions` + `memories` (deduplicated by `id`) enriched with original
    /// `world_evidence` quotes and `preceding_ai_context` for horizontal cleansing.
    pub fn list_cleanse_candidates(
        &self,
        owner_id: &str,
        limit: usize,
    ) -> Result<Vec<CleanseCandidate>, MemoryError> {
        self.db.with_conn(|conn| {
            let mut out = Vec::new();
            let mut seen = HashSet::new();

            // Helper to fetch linked evidence quote & preceding AI context
            let fetch_ev = |conn: &rusqlite::Connection, item_id: &str| -> (Option<String>, Option<String>, Option<String>) {
                conn.query_row(
                    "SELECT e.raw_content, e.preceding_ai_context, e.occurred_at
                     FROM world_item_evidence l
                     JOIN world_evidence e ON e.owner_id = l.owner_id AND e.id = l.evidence_id
                     WHERE l.owner_id=?1 AND l.item_id=?2 AND e.deleted_at IS NULL
                     ORDER BY e.occurred_at DESC LIMIT 1",
                    params![owner_id, item_id],
                    |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)),
                )
                .ok()
                .unwrap_or((None, None, None))
            };

            let mut cog_stmt = conn.prepare(
                "SELECT id, content, formed_by, COALESCE(valid_at, created_at)
                 FROM world_cognitions
                 WHERE owner_id=?1 AND status IN ('active','current') AND invalid_at IS NULL AND archived_at IS NULL
                 ORDER BY created_at ASC LIMIT ?2",
            )?;
            let cogs: Vec<(String, String, String, String)> = cog_stmt
                .query_map(params![owner_id, limit as i64], |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?)))?
                .flatten()
                .collect();
            for (id, content, formed_by, occ) in cogs {
                if !seen.insert(id.clone()) { continue; }
                let (raw_quote, preceding_ai, ev_occ) = fetch_ev(conn, &id);
                out.push(CleanseCandidate {
                    id, source: "cognition".into(), kind: "cognition".into(), content, formed_by,
                    occurred_at: ev_occ.unwrap_or(occ),
                    preceding_ai: preceding_ai.map(|s| weft_core::truncate_chars(&s, 220)),
                    raw_quote: raw_quote.map(|s| weft_core::truncate_chars(&s, 220)),
                });
            }
            let mut mem_stmt = conn.prepare(
                "SELECT kind, id, text, user_quote, origin, COALESCE(occurred_at, created_at) FROM memories WHERE owner_id=?1 AND status='active' AND current_state='current' AND expired=0 AND muted=0 ORDER BY created_at ASC LIMIT ?2",
            )?;
            let mems: Vec<(String, String, String, String, String, String)> = mem_stmt
                .query_map(params![owner_id, limit as i64], |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?, r.get(4)?, r.get(5)?)))?
                .flatten().collect();
            for (kind, id, text, quote, origin, occ) in mems {
                if !seen.insert(id.clone()) { continue; }
                let (ev_quote, preceding_ai, ev_occ) = fetch_ev(conn, &id);
                let raw_q = ev_quote.or_else(|| (!quote.trim().is_empty()).then_some(quote));
                out.push(CleanseCandidate {
                    id, source: "memory".into(), kind, content: text, formed_by: origin,
                    occurred_at: ev_occ.unwrap_or(occ),
                    preceding_ai: preceding_ai.map(|s| weft_core::truncate_chars(&s, 220)),
                    raw_quote: raw_q.map(|s| weft_core::truncate_chars(&s, 220)),
                });
            }
            Ok(out)
        }).map_err(Into::into)
    }

    /// Transactionally apply a cleansing plan across `world_cognitions`, `memories`, and `world_events`.
    pub fn apply_cleanse_plan(
        &self,
        owner_id: &str,
        candidates: &[CleanseCandidate],
        plan: &CleansePlan,
    ) -> Result<CleanseApplyReport, MemoryError> {
        let by_id: HashMap<&str, &CleanseCandidate> = candidates.iter().map(|c| (c.id.as_str(), c)).collect();
        let mut report = CleanseApplyReport::default();
        let now = Utc::now().to_rfc3339();
        let mut events_to_create: Vec<(RecordEventInput, Vec<String>)> = Vec::new();

        self.db.with_conn(|conn| {
            let tx = conn.unchecked_transaction()?;
            let mut rev = advance_world_revision(&tx, owner_id, &now)?;

            for act in &plan.actions {
                let Some(cand) = by_id.get(act.id.as_str()) else { continue; };
                let dec = act.decision.trim().to_ascii_lowercase();
                match dec.as_str() {
                    "keep" => {
                        report.kept += 1;
                    }
                    "drop" => {
                        tx.execute(
                            "UPDATE world_cognitions SET status='retracted', invalid_at=?3, archived_at=?3, transition_reason=?4, updated_at=?3 WHERE owner_id=?1 AND id=?2",
                            params![owner_id, cand.id, now, format!("cleanse: {}", act.reason)],
                        )?;
                        let _ = tx.execute("DELETE FROM world_cognitions_fts WHERE owner_id=?1 AND id=?2", params![owner_id, cand.id]);
                        tx.execute("DELETE FROM memories WHERE owner_id=?1 AND id=?2", params![owner_id, cand.id])?;
                        let _ = tx.execute("DELETE FROM memories_fts WHERE owner_id=?1 AND id=?2", params![owner_id, cand.id]);
                        let _ = tx.execute("DELETE FROM memory_vectors WHERE owner_id=?1 AND item_id=?2", params![owner_id, cand.id]);
                        let _ = tx.execute("DELETE FROM semantic_vectors WHERE owner_id=?1 AND item_id=?2", params![owner_id, cand.id]);
                        tx.execute(
                            "INSERT INTO world_transitions (owner_id, id, object_kind, prior_item_id, replacement_item_id, transition_kind, reason, evidence_id, world_revision, created_at)
                             VALUES (?1, ?2, 'cognition', ?3, NULL, 'cleanse_drop', ?4, NULL, ?5, ?6)",
                            params![owner_id, format!("tr-{}", Uuid::new_v4().simple()), cand.id, act.reason, rev as i64, now],
                        )?;
                        report.dropped += 1;
                        report.details.push(CleanseDetail {
                            id: cand.id.clone(), decision: "drop".into(), before: cand.content.clone(),
                            after: None, reason: act.reason.clone(),
                        });
                    }
                    "rewrite" => {
                        let Some(new_text) = act.rewritten_content.as_deref().map(str::trim).filter(|s| !s.is_empty() && !is_secret_memory_text(s)) else {
                            continue;
                        };
                        let tk = act.target_kind.as_deref().filter(|s| matches!(*s, "self" | "world" | "entity" | "assistant")).unwrap_or("self");
                        let ct = act.content_type.as_deref().filter(|s| !s.trim().is_empty()).unwrap_or("fact");
                        let n_cog = tx.execute(
                            "UPDATE world_cognitions SET content=?3, target_kind=?4, content_type=?5, formed_by='compiler', updated_at=?6 WHERE owner_id=?1 AND id=?2",
                            params![owner_id, cand.id, new_text, tk, ct, now],
                        )?;
                        if n_cog > 0 {
                            let _ = tx.execute("DELETE FROM world_cognitions_fts WHERE owner_id=?1 AND id=?2", params![owner_id, cand.id]);
                            tx.execute("INSERT INTO world_cognitions_fts (owner_id, id, target_id, content) VALUES (?1, ?2, ?3, ?4)", params![owner_id, cand.id, tk, new_text])?;
                        }
                        let topic = derive_topic_from_text(new_text, MemoryLayer::Profile, None);
                        let domain = weft_core::classify_memory_domain(new_text, &topic.topic, MemoryLayer::Profile);
                        let n_mem = tx.execute(
                            "UPDATE memories SET text=?3, topic=?4, topic_key=?5, domain=?6, origin='compiler', updated_at=?7 WHERE owner_id=?1 AND id=?2",
                            params![owner_id, cand.id, new_text, topic.topic, topic.topic_key, domain, now],
                        )?;
                        if n_mem > 0 {
                            let _ = tx.execute("DELETE FROM memories_fts WHERE owner_id=?1 AND id=?2", params![owner_id, cand.id]);
                            tx.execute("INSERT INTO memories_fts (owner_id, kind, id, topic, text, tags) VALUES (?1, ?2, ?3, ?4, ?5, '')", params![owner_id, cand.kind, cand.id, topic.topic, new_text])?;
                        }
                        let _ = tx.execute("DELETE FROM semantic_vectors WHERE owner_id=?1 AND item_id=?2", params![owner_id, cand.id]);
                        report.rewritten += 1;
                        report.details.push(CleanseDetail {
                            id: cand.id.clone(), decision: "rewrite".into(), before: cand.content.clone(),
                            after: Some(new_text.to_string()), reason: act.reason.clone(),
                        });
                    }
                    "to_event" => {
                        let Some(story) = act.rewritten_content.as_deref().map(str::trim).filter(|s| !s.is_empty() && !is_secret_memory_text(s)) else {
                            continue;
                        };
                        let ev_ids: Vec<String> = {
                            let mut s = tx.prepare("SELECT evidence_id FROM world_item_evidence WHERE owner_id=?1 AND item_id=?2")?;
                            let rows = s.query_map(params![owner_id, cand.id], |r| r.get::<_, String>(0))?.flatten().collect();
                            rows
                        };
                        tx.execute(
                            "UPDATE world_cognitions SET status='superseded', invalid_at=?3, archived_at=?3, transition_reason=?4, updated_at=?3 WHERE owner_id=?1 AND id=?2",
                            params![owner_id, cand.id, now, format!("converted_to_event: {}", act.reason)],
                        )?;
                        let _ = tx.execute("DELETE FROM world_cognitions_fts WHERE owner_id=?1 AND id=?2", params![owner_id, cand.id]);
                        tx.execute("DELETE FROM memories WHERE owner_id=?1 AND id=?2", params![owner_id, cand.id])?;
                        let _ = tx.execute("DELETE FROM memories_fts WHERE owner_id=?1 AND id=?2", params![owner_id, cand.id]);
                        let _ = tx.execute("DELETE FROM memory_vectors WHERE owner_id=?1 AND item_id=?2", params![owner_id, cand.id]);
                        let _ = tx.execute("DELETE FROM semantic_vectors WHERE owner_id=?1 AND item_id=?2", params![owner_id, cand.id]);
                        events_to_create.push((
                            RecordEventInput {
                                id: None,
                                event_type: Some(act.event_type.clone().unwrap_or_else(|| "shared_moment".into())),
                                content: story.to_string(),
                                occurred_at: Some(cand.occurred_at.clone()),
                                time_expression: None,
                                participants: vec!["self".into(), "M-Weft".into()],
                                objects: Vec::new(),
                                facets: Some(json!({ "sourceCognitionId": cand.id, "cleanseConverted": true })),
                                formed_by: Some("cleanse".into()),
                                confidence: Some(0.9),
                                evidence_ids: ev_ids.clone(),
                            },
                            ev_ids,
                        ));
                        report.converted_to_events += 1;
                        report.details.push(CleanseDetail { id: cand.id.clone(), decision: "to_event".into(), before: cand.content.clone(), after: Some(story.to_string()), reason: act.reason.clone() });
                    }
                    _ => {}
                }
            }
            rev = advance_world_revision(&tx, owner_id, &now)?;
            report.world_revision = rev;
            tx.commit()?;
            Ok(())
        })?;

        for (mut ev_inp, ev_ids) in events_to_create {
            if ev_ids.is_empty() {
                if let Ok(ev) = self.record_world_evidence(owner_id, crate::RecordEvidenceInput {
                    source_kind: "chat".into(), raw_content: ev_inp.content.clone(),
                    occurred_at: ev_inp.occurred_at.clone(), permissions: Some(WorldPermissions::standard()), ..Default::default()
                }) { ev_inp.evidence_ids = vec![ev.id]; }
            }
            let _ = self.record_world_event(owner_id, ev_inp);
        }
        let _ = self.generate_portrait(owner_id, true);
        Ok(report)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{AddManualInput, RecordEvidenceInput, UpsertCognitionInput};
    use weft_storage::WeftDb;

    #[test]
    fn cleanse_engine_purges_secrets_drops_noise_rewrites_and_weaves_events() {
        let db = WeftDb::open_in_memory().unwrap();
        let svc = MemoryService::new(db);
        let owner = "owner-cleanse-test";

        let _ = svc.add_manual(owner, AddManualInput {
            text: "198.51.100.14:6350:proxyu:SecretPwd8899".into(),
            explicit: Some(true), ..Default::default()
        });
        let ev = svc.record_world_evidence(owner, RecordEvidenceInput {
            source_kind: "chat".into(),
            raw_content: "哈哈哈哈哈猜对了！你赢了".into(),
            preceding_ai_context: Some("我猜你是 00 后吧？".into()),
            ..Default::default()
        }).unwrap();
        let c_game = svc.upsert_world_cognition(owner, UpsertCognitionInput {
            content: "用户哈哈哈哈猜对了！".into(),
            formed_by: Some("stated".into()),
            evidence_ids: vec![ev.id.clone()],
            ..Default::default()
        }).unwrap();
        let c_gripe = svc.upsert_world_cognition(owner, UpsertCognitionInput {
            content: "用户怎么感觉很难看= =".into(),
            formed_by: Some("stated".into()),
            evidence_ids: vec![ev.id.clone()],
            ..Default::default()
        }).unwrap();

        let sp = svc.purge_secret_memories(owner).unwrap();
        assert_eq!(sp.purged_memories, 1);

        let cands = svc.list_cleanse_candidates(owner, 50).unwrap();
        assert!(cands.iter().any(|c| c.id == c_game && c.preceding_ai.is_some()));

        let plan = CleansePlan {
            actions: vec![
                CleanseAction {
                    id: c_game.clone(), source: "cognition".into(), decision: "to_event".into(),
                    rewritten_content: Some("和 M-Weft 玩猜年龄小游戏，M-Weft 成功猜出是 00 后".into()),
                    target_kind: None, content_type: None, event_type: Some("shared_moment".into()),
                    reason: "shared fun moment".into(),
                },
                CleanseAction {
                    id: c_gripe.clone(), source: "cognition".into(), decision: "drop".into(),
                    rewritten_content: None, target_kind: None, content_type: None, event_type: None,
                    reason: "throwaway UI gripe".into(),
                },
            ],
        };
        let applied = svc.apply_cleanse_plan(owner, &cands, &plan).unwrap();
        assert_eq!(applied.converted_to_events, 1);
        assert_eq!(applied.dropped, 1);

        let world = svc.query_visible_world_bundle(owner, "", crate::ModelTier::Local, 20).unwrap();
        assert!(world.current_cognitions.is_empty());
        assert_eq!(world.events.len(), 1);
        assert!(world.events[0].content.contains("猜年龄小游戏"));
        assert!(svc.build_sphere(owner, 50, false).unwrap().items.is_empty(), "dropped/converted memories must never ghost on the Star-Sphere");
    }
}
