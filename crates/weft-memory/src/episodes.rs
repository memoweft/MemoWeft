use chrono::{Duration, Utc};
use rusqlite::{params, Row};
use weft_core::crypto::sha256_hex;
use weft_core::{
    contains_secret_material, derive_topic_from_text, is_ephemeral_status_chatter, is_isolated_url,
    mask_secret_text, refresh_retention_metrics, strip_internal_prompt_prefixes,
    strip_markdown_for_summary, strip_reference_file_excerpts, truncate_chars, MemoryItem,
    MemoryLayer, MemoryLifecycle, MemorySource, RetentionStage, EPISODE_DEFAULT_TTL_DAYS,
    EPISODE_MAX_CHARS,
};

use crate::{
    vectors, MemoryError, MemoryService, RecordEpisodeInput, EPISODE_PREFIX_STRIP_RE,
    SAID_PREFIX_STRIP_RE,
};

impl MemoryService {
    pub fn record_episode(
        &self,
        owner_id: &str,
        input: RecordEpisodeInput,
    ) -> Result<Option<MemoryItem>, MemoryError> {
        if self.db.private_session(owner_id, &input.session_id)? {
            return Ok(None);
        }
        let raw_clean_user =
            strip_internal_prompt_prefixes(&strip_reference_file_excerpts(&input.user_text));
        // Never persist a forget-request turn itself into episodes (otherwise it re-introduces the forgotten fact!).
        if crate::suppression::is_forget_request_text(&raw_clean_user) {
            return Ok(None);
        }
        let sup_terms = self.active_suppression_terms(owner_id).unwrap_or_default();
        let Some(clean_user) = crate::suppression::redact_text_by_terms(&raw_clean_user, &sup_terms) else {
            return Ok(None);
        };
        let compact: String = clean_user
            .chars()
            .filter(|c| {
                !c.is_whitespace()
                    && !matches!(c, '，' | '。' | '！' | '？' | ',' | '.' | '!' | '?')
            })
            .collect();
        if compact.chars().count() < 4
            || is_ephemeral_status_chatter(&clean_user)
            || is_isolated_url(&clean_user)
            || contains_secret_material(&clean_user)
        {
            return Ok(None);
        }

        let now = Utc::now();
        let occurred_at = input
            .occurred_at
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| now.to_rfc3339());
        let created_at = now.to_rfc3339();
        let expires_at = (now + Duration::days(EPISODE_DEFAULT_TTL_DAYS)).to_rfc3339();
        let topic_info = derive_topic_from_text(&clean_user, MemoryLayer::Episode, None);
        let summary = if clean_user.chars().count() > 130 {
            format!("{}…", truncate_chars(&clean_user, 128))
        } else {
            truncate_chars(&clean_user, EPISODE_MAX_CHARS)
        };
        let user_quote = truncate_chars(&clean_user, 1_200);
        let outcome = input
            .assistant_text
            .as_deref()
            .and_then(|a| {
                let cleaned = strip_markdown_for_summary(&mask_secret_text(a).text, 3_600);
                crate::suppression::redact_text_by_terms(&cleaned, &sup_terms)
            })
            .unwrap_or_default();
        let stable_seed = format!(
            "{}|{}|{}",
            input.session_id,
            input.event_id.as_deref().unwrap_or(&occurred_at),
            truncate_chars(&clean_user, 80)
        );
        let id = format!("ep-{}", &sha256_hex(stable_seed.as_bytes())[..20]);
        let channel = input.channel.unwrap_or_else(|| "desktop".to_string());
        let tags_json = serde_json::to_string(&topic_info.tags)?;
        let embed_input = format!("{} {} {}", topic_info.topic, user_quote, outcome);

        self.db.with_conn(|conn| {
            vectors::ensure_vectors_table(conn)?;
            let tx = conn.transaction()?;
            tx.execute(
                "INSERT OR REPLACE INTO episodes (
                    owner_id, id, topic, topic_key, summary, user_quote, assistant_outcome,
                    session_id, session_title, turn, message_id, channel, event_id, tags_json,
                    occurred_at, created_at, updated_at, expires_at
                ) VALUES (?1,?2,?3,?4,?5,?6,?7,?8,?9,NULL,NULL,?10,?11,?12,?13,?14,?14,?15)",
                params![
                    owner_id,
                    id,
                    topic_info.topic,
                    topic_info.topic_key,
                    summary,
                    user_quote,
                    outcome,
                    input.session_id,
                    input.session_title.unwrap_or_default(),
                    channel,
                    input.event_id,
                    tags_json,
                    occurred_at,
                    created_at,
                    expires_at,
                ],
            )?;
            tx.execute(
                "DELETE FROM episodes_fts WHERE owner_id = ?1 AND id = ?2",
                params![owner_id, id],
            )?;
            tx.execute(
                "INSERT INTO episodes_fts (owner_id, id, topic, summary, user_quote, assistant_outcome) VALUES (?1,?2,?3,?4,?5,?6)",
                params![owner_id, id, topic_info.topic, summary, user_quote, outcome],
            )?;
            vectors::upsert_memory_vector(&tx, owner_id, "episode", &id, &embed_input, &created_at);
            tx.commit()?;
            Ok(())
        })?;

        let list = self.list_episodes(owner_id, 10)?;
        Ok(list.into_iter().find(|e| e.id == id))
    }

    pub(crate) fn row_to_episode(
        row: &Row<'_>,
        now_ms: i64,
    ) -> rusqlite::Result<Option<MemoryItem>> {
        let raw_summary: String = row.get("summary")?;
        let raw_quote: String = row.get("user_quote")?;
        let raw_outcome: String = row.get("assistant_outcome")?;

        let cleaned_quote = SAID_PREFIX_STRIP_RE
            .replace(
                &EPISODE_PREFIX_STRIP_RE.replace(
                    if raw_quote.is_empty() {
                        &raw_summary
                    } else {
                        &raw_quote
                    },
                    "",
                ),
                "",
            )
            .trim()
            .to_string();
        if cleaned_quote.is_empty()
            || is_isolated_url(&cleaned_quote)
            || is_ephemeral_status_chatter(&cleaned_quote)
        {
            return Ok(None);
        }

        let clean_summary = SAID_PREFIX_STRIP_RE
            .replace(&EPISODE_PREFIX_STRIP_RE.replace(&raw_summary, ""), "")
            .trim()
            .to_string();
        let masked_summary = mask_secret_text(if clean_summary.is_empty() {
            &raw_summary
        } else {
            &clean_summary
        })
        .text;
        let masked_quote = mask_secret_text(&cleaned_quote).text;
        let clean_outcome =
            strip_markdown_for_summary(&mask_secret_text(&raw_outcome).text, 3_600);
        let session_id: String = row.get("session_id")?;
        let session_title: String = row.get("session_title")?;
        let occurred_at: String = row.get("occurred_at")?;
        let tags_json: String = row.get("tags_json")?;
        let expires_at: Option<String> = row.get("expires_at")?;

        let mut item = MemoryItem {
            id: row.get("id")?, kind: "episode".to_string(), layer: MemoryLayer::Episode,
            origin: "timeline".to_string(), topic: row.get("topic")?, topic_key: row.get("topic_key")?,
            domain: "日常记录".to_string(), title: String::new(), text: masked_summary,
            user_quote: masked_quote, assistant_outcome: clean_outcome, version: 1,
            revisions: Vec::new(), tags: serde_json::from_str(&tags_json).unwrap_or_default(),
            pinned: false, muted: false, expired: false, secret: false,
            status: "active".to_string(), current_state: "current".to_string(),
            created_at: row.get("created_at")?, updated_at: row.get("updated_at")?,
            occurred_at: occurred_at.clone(), expires_at: expires_at.clone(),
            last_accessed_at: None, recall_count: 0, stability_days: 16.0, confidence: 0.75,
            recency: 0.5, strength: 0.75, retention_stage: RetentionStage::Active, agent_note: None,
            source: MemorySource {
                session_id: (!session_id.is_empty()).then(|| session_id.clone()),
                session_title: (!session_title.is_empty()).then_some(session_title),
                message_id: row.get("message_id")?, channel: row.get("channel")?,
                captured_at: Some(occurred_at),
            },
            lifecycle: MemoryLifecycle { expires_at, ..Default::default() },
            source_count: u32::from(!session_id.is_empty()),
            source_conversation_ids: if session_id.is_empty() { Vec::new() } else { vec![session_id] },
            links: Vec::new(), allow_local_read: true, allow_cloud_read: true,
            allow_inference: true, edited_text: None,
        };
        refresh_retention_metrics(&mut item, now_ms);
        if item.secret {
            return Ok(None);
        }
        Ok(Some(item))
    }

    pub(crate) fn filter_episode_row(
        row: &Row<'_>,
        owner_id: &str,
        now_ms: i64,
        sup_terms: &[String],
        cloud_deny: Option<&crate::cloud_privacy::CloudDenySet>,
    ) -> rusqlite::Result<Option<MemoryItem>> {
        let Some(mut ep) = Self::row_to_episode(row, now_ms)? else {
            return Ok(None);
        };
        if ep.expired {
            return Ok(None);
        }
        if let Some(deny) = cloud_deny {
            let event_id: Option<String> = row.get("event_id").ok().flatten();
            let message_id: Option<String> = row.get("message_id").ok().flatten();
            if deny.blocks_episode(owner_id, &ep, event_id.as_deref(), message_id.as_deref()) {
                return Ok(None);
            }
            if !ep.assistant_outcome.is_empty() && deny.text_is_denied(&ep.assistant_outcome) {
                ep.assistant_outcome.clear();
            }
        }
        if !sup_terms.is_empty() {
            if crate::suppression::is_forget_request_text(&ep.user_quote)
                || crate::suppression::is_forget_request_text(&ep.text)
            {
                return Ok(None);
            }
            let q_red = crate::suppression::redact_text_by_terms(&ep.user_quote, sup_terms);
            let t_red = crate::suppression::redact_text_by_terms(&ep.text, sup_terms);
            if q_red.is_none() && t_red.is_none() {
                return Ok(None);
            }
            ep.user_quote = q_red.or_else(|| t_red.clone()).unwrap_or_default();
            ep.text = t_red.unwrap_or_else(|| ep.user_quote.clone());
            ep.assistant_outcome =
                crate::suppression::redact_text_by_terms(&ep.assistant_outcome, sup_terms)
                    .unwrap_or_default();
        }
        Ok(Some(ep))
    }

    pub fn delete_episode(&self, owner_id: &str, id: &str) -> Result<bool, MemoryError> {
        let removed = self.db.with_conn(|conn| {
            vectors::ensure_vectors_table(conn)?;
            let tx = conn.transaction()?;
            let n = tx.execute(
                "DELETE FROM episodes WHERE owner_id = ?1 AND id = ?2",
                params![owner_id, id],
            )?;
            tx.execute(
                "DELETE FROM episodes_fts WHERE owner_id = ?1 AND id = ?2",
                params![owner_id, id],
            )?;
            vectors::delete_memory_vector(&tx, owner_id, "episode", id);
            tx.commit()?;
            Ok(n > 0)
        })?;
        Ok(removed)
    }

    pub fn prune_timeline_noise(&self, owner_id: &str) -> Result<usize, MemoryError> {
        let bad_ids: Vec<String> = self.db.with_conn(|conn| {
            let mut stmt =
                conn.prepare("SELECT id, summary, user_quote FROM episodes WHERE owner_id = ?1")?;
            let rows = stmt.query_map(params![owner_id], |r| {
                Ok((
                    r.get::<_, String>(0)?,
                    r.get::<_, String>(1)?,
                    r.get::<_, String>(2)?,
                ))
            })?;
            let mut ids = Vec::new();
            for row in rows {
                let (id, summary, quote) = row?;
                let raw = if quote.is_empty() { summary } else { quote };
                let cleaned = SAID_PREFIX_STRIP_RE
                    .replace(&EPISODE_PREFIX_STRIP_RE.replace(&raw, ""), "")
                    .trim()
                    .to_string();
                if cleaned.is_empty()
                    || is_isolated_url(&cleaned)
                    || is_ephemeral_status_chatter(&cleaned)
                    || contains_secret_material(&cleaned)
                {
                    ids.push(id);
                }
            }
            Ok(ids)
        })?;
        for id in &bad_ids {
            let _ = self.delete_episode(owner_id, id);
        }
        Ok(bad_ids.len())
    }
}
