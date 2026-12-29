//! Precision memory forgetting, clause-level episode redaction, and durable forget tombstones.
//! Ensures forgotten facts are scrubbed across `memories`, `memories_fts`, `episodes`, `episodes_fts`,
//! `memory_vectors`, `portraits`, `cleanup_queue`, and tool readbacks, and can never be resurrected
//! by restarts, idle consolidation, or background memory extraction — without harming unrelated facts.

use chrono::Utc;
use rusqlite::{params, Connection, OptionalExtension, Transaction};
use serde::Serialize;
use std::collections::HashSet;
use uuid::Uuid;

#[path = "suppression_terms.rs"]
mod suppression_terms;
pub use suppression_terms::{
    extract_forget_terms, is_forget_request_text, redact_text_by_terms, text_matches_terms,
};

use crate::{vectors, MemoryError, MemoryService};

#[derive(Debug, Clone, Default, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct ForgetReport {
    pub deleted: bool,
    pub deleted_memories: usize,
    pub deleted_episodes: usize,
    pub redacted_episodes: usize,
    pub retracted_world_items: usize,
    pub scrubbed_portrait: bool,
    pub suppression_terms: Vec<String>,
}

pub fn ensure_suppressions_table(conn: &Connection) -> Result<(), rusqlite::Error> {
    conn.execute_batch(
        r#"
        CREATE TABLE IF NOT EXISTS memory_suppressions (
            owner_id TEXT NOT NULL,
            id TEXT NOT NULL,
            query_raw TEXT NOT NULL,
            terms_json TEXT NOT NULL,
            created_at TEXT NOT NULL,
            active INTEGER NOT NULL DEFAULT 1,
            PRIMARY KEY (owner_id, id)
        );
        "#,
    )
}

pub(crate) fn load_active_terms_conn(conn: &Connection, owner_id: &str) -> Vec<String> {
    if ensure_suppressions_table(conn).is_err() {
        return Vec::new();
    }
    let mut out = Vec::new();
    let mut seen = HashSet::new();
    if let Ok(mut stmt) = conn.prepare(
        "SELECT terms_json FROM memory_suppressions WHERE owner_id = ?1 AND active = 1 ORDER BY created_at DESC",
    ) {
        if let Ok(rows) = stmt.query_map(params![owner_id], |r| r.get::<_, String>(0)) {
            for raw in rows.flatten() {
                if let Ok(list) = serde_json::from_str::<Vec<String>>(&raw) {
                    for t in list {
                        let low = t.to_lowercase();
                        if !low.is_empty() && seen.insert(low) {
                            out.push(t);
                        }
                    }
                }
            }
        }
    }
    out
}

pub(crate) fn record_suppression_tx(
    tx: &Transaction<'_>,
    owner_id: &str,
    raw_query: &str,
    terms: &[String],
) -> Result<(), rusqlite::Error> {
    if terms.is_empty() {
        return Ok(());
    }
    ensure_suppressions_table(tx)?;
    let id = format!("sup-{}", Uuid::new_v4().simple());
    let terms_json = serde_json::to_string(terms).unwrap_or_else(|_| "[]".to_string());
    let now = Utc::now().to_rfc3339();
    tx.execute(
        "INSERT INTO memory_suppressions (owner_id, id, query_raw, terms_json, created_at, active)
         VALUES (?1, ?2, ?3, ?4, ?5, 1)",
        params![owner_id, id, raw_query, terms_json, now],
    )?;
    Ok(())
}

/// When the user *explicitly* remembers a fact again later, lift conflicting tombstones
/// for those newly confirmed terms so intentional re-learning works naturally.
pub(crate) fn deactivate_matching_suppressions_tx(
    tx: &Transaction<'_>,
    owner_id: &str,
    explicit_text: &str,
) -> Result<usize, rusqlite::Error> {
    ensure_suppressions_table(tx)?;
    let rows: Vec<(String, String)> = {
        let mut stmt = tx.prepare(
            "SELECT id, terms_json FROM memory_suppressions WHERE owner_id = ?1 AND active = 1",
        )?;
        let out = stmt
            .query_map(params![owner_id], |r| Ok((r.get(0)?, r.get(1)?)))?
            .flatten()
            .collect();
        out
    };
    let mut cleared = 0usize;
    for (id, raw) in rows {
        if let Ok(terms) = serde_json::from_str::<Vec<String>>(&raw) {
            if text_matches_terms(explicit_text, &terms) {
                tx.execute(
                    "UPDATE memory_suppressions SET active = 0 WHERE owner_id = ?1 AND id = ?2",
                    params![owner_id, id],
                )?;
                cleared += 1;
            }
        }
    }
    Ok(cleared)
}

pub(crate) fn scrub_episodes_tx(
    tx: &Transaction<'_>,
    owner_id: &str,
    terms: &[String],
) -> Result<(usize, usize), rusqlite::Error> {
    let mut ev_cands = HashSet::new();
    let (d, r, _) = scrub_episodes_tracking_tx(tx, owner_id, terms, &mut ev_cands)?;
    Ok((d, r))
}

pub(crate) fn scrub_episodes_tracking_tx(
    tx: &Transaction<'_>,
    owner_id: &str,
    terms: &[String],
    candidate_evidences: &mut HashSet<String>,
) -> Result<(usize, usize, HashSet<String>), rusqlite::Error> {
    if terms.is_empty() {
        return Ok((0, 0, HashSet::new()));
    }
    vectors::ensure_vectors_table(tx)?;
    let rows: Vec<(String, String, String, String, String, String, Option<String>)> = {
        let mut stmt = tx.prepare(
            "SELECT id, topic, summary, user_quote, assistant_outcome, session_id, event_id FROM episodes WHERE owner_id = ?1",
        )?;
        let out = stmt
            .query_map(params![owner_id], |r| {
                Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?, r.get(4)?, r.get(5)?, r.get(6)?))
            })?
            .flatten()
            .collect();
        out
    };

    let mut deleted = 0usize;
    let mut redacted = 0usize;
    let mut redacted_ids = HashSet::new();
    let now_iso = Utc::now().to_rfc3339();
    for (id, topic, summary, quote, outcome, session_id, event_id) in rows {
        let combined = format!("{topic} {summary} {quote} {outcome}");
        if !text_matches_terms(&combined, terms) {
            continue;
        }
        let is_forget_turn = is_forget_request_text(&quote) || is_forget_request_text(&summary);
        let new_quote = if is_forget_turn { None } else { redact_text_by_terms(&quote, terms) };
        let new_summary = if is_forget_turn { None } else { redact_text_by_terms(&summary, terms) };
        let new_outcome = if is_forget_turn {
            String::new()
        } else {
            redact_text_by_terms(&outcome, terms).unwrap_or_default()
        };

        if new_quote.is_none() && new_summary.is_none() {
            let _ = crate::semantic_forget::collect_same_turn_evidences_tx(
                tx, owner_id, &session_id, event_id.as_deref(), &quote, &summary, candidate_evidences,
            );
            tx.execute("DELETE FROM episodes WHERE owner_id = ?1 AND id = ?2", params![owner_id, id])?;
            tx.execute("DELETE FROM episodes_fts WHERE owner_id = ?1 AND id = ?2", params![owner_id, id])?;
            vectors::delete_memory_vector(tx, owner_id, "episode", &id);
            let _ = tx.execute("DELETE FROM semantic_vectors WHERE owner_id = ?1 AND kind = 'episode' AND id = ?2", params![owner_id, id]);
            deleted += 1;
        } else {
            let final_quote = new_quote.clone().or_else(|| new_summary.clone()).unwrap_or_default();
            let final_summary = new_summary.or(new_quote).unwrap_or_default();
            tx.execute(
                "UPDATE episodes SET summary = ?3, user_quote = ?4, assistant_outcome = ?5, updated_at = ?6
                 WHERE owner_id = ?1 AND id = ?2",
                params![owner_id, id, final_summary, final_quote, new_outcome, now_iso],
            )?;
            tx.execute("DELETE FROM episodes_fts WHERE owner_id = ?1 AND id = ?2", params![owner_id, id])?;
            tx.execute(
                "INSERT INTO episodes_fts (owner_id, id, topic, summary, user_quote, assistant_outcome)
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6)",
                params![owner_id, id, topic, final_summary, final_quote, new_outcome],
            )?;
            let embed_input = format!("{topic} {final_quote} {new_outcome}");
            vectors::upsert_memory_vector(tx, owner_id, "episode", &id, &embed_input, &now_iso);
            let _ = tx.execute("DELETE FROM semantic_vectors WHERE owner_id = ?1 AND kind = 'episode' AND id = ?2", params![owner_id, id]);
            redacted_ids.insert(id);
            redacted += 1;
        }
    }
    Ok((deleted, redacted, redacted_ids))
}

impl MemoryService {
    pub fn active_suppression_terms(&self, owner_id: &str) -> Result<Vec<String>, MemoryError> {
        self.db
            .with_conn(|conn| Ok(load_active_terms_conn(conn, owner_id)))
            .map_err(Into::into)
    }

    pub fn is_suppressed_text(&self, owner_id: &str, text: &str) -> Result<bool, MemoryError> {
        let terms = self.active_suppression_terms(owner_id)?;
        Ok(text_matches_terms(text, &terms))
    }

    pub fn redact_suppressed_text(&self, owner_id: &str, text: &str) -> String {
        let Ok(terms) = self.active_suppression_terms(owner_id) else {
            return text.to_string();
        };
        if terms.is_empty() || !text_matches_terms(text, &terms) {
            return text.to_string();
        }
        redact_text_by_terms(text, &terms).unwrap_or_else(|| "[已遗忘的相关记录]".to_string())
    }

    pub fn purge_suppressed_data(&self, owner_id: &str) -> Result<(usize, usize), MemoryError> {
        let terms = self.active_suppression_terms(owner_id)?;
        if terms.is_empty() {
            return Ok((0, 0));
        }
        let res = self.db.with_conn(|conn| {
            let tx = conn.transaction()?;
            let counts = scrub_episodes_tx(&tx, owner_id, &terms)?;
            tx.commit()?;
            Ok(counts)
        })?;
        let _ = self.scrub_portrait_for_terms(owner_id, &terms);
        Ok(res)
    }

    pub(crate) fn scrub_portrait_for_terms(
        &self,
        owner_id: &str,
        terms: &[String],
    ) -> Result<bool, MemoryError> {
        if terms.is_empty() {
            return Ok(false);
        }
        let Some(existing) = self.get_portrait(owner_id)? else {
            return Ok(false);
        };
        let had_match = existing.bullets.iter().any(|b| text_matches_terms(b, terms));
        if !had_match {
            return Ok(false);
        }
        if existing.manual {
            let cleaned: Vec<String> = existing
                .bullets
                .into_iter()
                .filter_map(|b| redact_text_by_terms(&b, terms))
                .collect();
            let _ = self.save_portrait(owner_id, &cleaned, true, None)?;
        } else {
            let _ = self.generate_portrait(owner_id, true)?;
        }
        Ok(true)
    }

    /// Deep, precision forget by natural query: deletes matching durable memories, records
    /// durable tombstones, surgically redacts/deletes matching episodes + FTS + vectors, and
    /// scrubs portraits — preserving all unrelated facts.
    pub fn forget_by_query(&self, owner_id: &str, query: &str) -> Result<ForgetReport, MemoryError> {
        let now_ms = Utc::now().timestamp_millis();
        let initial_terms = extract_forget_terms(query, &[]);
        let all_durable = self.list_durable_items(owner_id, 5000, now_ms)?;

        // High-precision selection: match durable memories explicitly matching extracted terms
        // (or if terms empty, top lexical search hit).
        let mut matched: Vec<(String, String, String)> = all_durable
            .iter()
            .filter(|m| {
                let hay = format!("{} {} {}", m.topic, m.text, m.tags.join(" "));
                text_matches_terms(&hay, &initial_terms)
            })
            .map(|m| (m.kind.clone(), m.id.clone(), m.text.clone()))
            .collect();

        if matched.is_empty() && !query.trim().is_empty() {
            if let Ok(hits) = self.recall_memories(owner_id, query, 2) {
                for h in hits {
                    let hay = format!("{} {}", h.topic, h.text);
                    if initial_terms.is_empty() || text_matches_terms(&hay, &initial_terms) {
                        matched.push((h.kind, h.id, h.text));
                    }
                }
            }
        }

        // NEVER harvest unrelated facts from deleted memory bodies when the query itself already
        // yielded explicit forget terms (prevents forgetting old IP "192.168.88.77" from adding
        // new IP "192.168.88.99" or unrelated project codenames into tombstones!).
        let deleted_texts: Vec<String> = matched.iter().map(|(_, _, t)| t.clone()).collect();
        let raw_terms = if !initial_terms.is_empty() {
            initial_terms
        } else {
            extract_forget_terms(query, &deleted_texts)
        };
        let skip_mem_ids: HashSet<String> = matched.iter().map(|(_, id, _)| id.clone()).collect();

        let encoder = self.semantic_encoder();
        let (deleted_memories, deleted_episodes, redacted_episodes, retracted_world, final_terms) = self.db.with_conn(|conn| {
            vectors::ensure_vectors_table(conn)?;
            let _ = crate::semantic_index::ensure_semantic_vectors_table(conn);
            ensure_suppressions_table(conn)?;
            let sem_hits = encoder
                .as_ref()
                .map(|enc| crate::semantic_forget::collect_semantic_forget_hits(conn, owner_id, query, enc))
                .unwrap_or_default();
            let tx = conn.transaction()?;

            let skip_cog_ids: HashSet<String> = tx
                .prepare("SELECT id, content FROM world_cognitions WHERE owner_id=?1 AND invalid_at IS NULL")
                .and_then(|mut st| {
                    let set = st
                        .query_map(params![owner_id], |r| Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?)))?
                        .flatten()
                        .filter(|(_, c)| text_matches_terms(c, &raw_terms))
                        .map(|(id, _)| id)
                        .collect();
                    Ok(set)
                })
                .unwrap_or_default();
            let terms = crate::world_forget::filter_non_colliding_terms_tx(
                &tx, owner_id, query, &raw_terms, &skip_mem_ids, &skip_cog_ids,
            );
            let active_terms = if terms.is_empty() { raw_terms.clone() } else { terms };

            let now_iso = Utc::now().to_rfc3339();
            let paren_re = regex::Regex::new(r"[（(][^）)]+[）)]").ok();
            let mut del_mem = 0usize;
            for (kind, id, orig_text) in &matched {
                // Surgically strip parentheticals/clauses mentioning a forgotten term when a
                // distinct surviving fact remains (e.g. "测试机 IP 为 192.168.88.99（替代旧地址 192.168.88.77）").
                let stripped_parens = paren_re
                    .as_ref()
                    .map(|re| {
                        re.replace_all(orig_text, |caps: &regex::Captures<'_>| {
                            let seg = caps.get(0).map(|m| m.as_str()).unwrap_or("");
                            if text_matches_terms(seg, &active_terms) { String::new() } else { seg.to_string() }
                        })
                        .trim()
                        .to_string()
                    })
                    .unwrap_or_else(|| orig_text.clone());
                let surviving = if stripped_parens != *orig_text && !text_matches_terms(&stripped_parens, &active_terms) {
                    Some(stripped_parens)
                } else {
                    redact_text_by_terms(&stripped_parens, &active_terms)
                }
                .filter(|s| s.chars().count() >= 10 && !text_matches_terms(s, &active_terms));

                if let Some(clean_text) = surviving {
                    tx.execute(
                        "UPDATE memories SET text = ?4, updated_at = ?5 WHERE owner_id = ?1 AND kind = ?2 AND id = ?3",
                        params![owner_id, kind, id, clean_text, now_iso],
                    )?;
                    tx.execute(
                        "DELETE FROM memories_fts WHERE owner_id = ?1 AND kind = ?2 AND id = ?3",
                        params![owner_id, kind, id],
                    )?;
                    if let Some((topic, tags_json)) = tx
                        .query_row(
                            "SELECT topic, tags_json FROM memories WHERE owner_id = ?1 AND kind = ?2 AND id = ?3",
                            params![owner_id, kind, id],
                            |r| Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?)),
                        )
                        .optional()?
                    {
                        let tags_vec: Vec<String> = serde_json::from_str(&tags_json).unwrap_or_default();
                        let tags_fts = tags_vec.join(" ");
                        tx.execute(
                            "INSERT INTO memories_fts (owner_id, kind, id, topic, text, tags) VALUES (?1, ?2, ?3, ?4, ?5, ?6)",
                            params![owner_id, kind, id, topic, clean_text, tags_fts],
                        )?;
                        let embed_input = format!("{topic} {clean_text} {tags_fts}");
                        vectors::upsert_memory_vector(&tx, owner_id, kind, id, &embed_input, &now_iso);
                        let _ = tx.execute("DELETE FROM semantic_vectors WHERE owner_id=?1 AND kind=?2 AND id=?3", params![owner_id, kind, id]);
                    }
                    del_mem += 1;
                } else {
                    let n = tx.execute(
                        "DELETE FROM memories WHERE owner_id = ?1 AND kind = ?2 AND id = ?3",
                        params![owner_id, kind, id],
                    )?;
                    tx.execute(
                        "DELETE FROM memories_fts WHERE owner_id = ?1 AND kind = ?2 AND id = ?3",
                        params![owner_id, kind, id],
                    )?;
                    vectors::delete_memory_vector(&tx, owner_id, kind, id);
                    let _ = tx.execute("DELETE FROM semantic_vectors WHERE owner_id=?1 AND kind=?2 AND id=?3", params![owner_id, kind, id]);
                    del_mem += n;
                }
            }

            let wf = crate::world_forget::retract_world_items_for_terms_tx(&tx, owner_id, &active_terms, "user_forget_query")?;
            record_suppression_tx(&tx, owner_id, query, &active_terms)?;
            let mut sem_ev_cands = HashSet::new();
            let mut sem_ent_cands = HashSet::new();
            let (mut del_ep, red_ep, redacted_ep_ids) = scrub_episodes_tracking_tx(&tx, owner_id, &active_terms, &mut sem_ev_cands)?;
            let sem_counts = crate::semantic_forget::apply_semantic_forget_hits_tx(
                &tx, owner_id, query, &sem_hits, &skip_mem_ids, &HashSet::new(),
                &redacted_ep_ids, &mut sem_ev_cands, &mut sem_ent_cands, "user_forget_semantic",
            )?;
            let (sem_ev_del, sem_princ_del) = crate::semantic_forget::scrub_candidate_evidences_tx(
                &tx, owner_id, &sem_ev_cands, &mut sem_ent_cands, "user_forget_semantic",
            )?;
            let sem_ent_inv = crate::semantic_forget::scrub_orphaned_entities_tx(&tx, owner_id, &sem_ent_cands)?;
            del_mem += sem_counts.deleted_memories;
            del_ep += sem_counts.deleted_episodes;
            let total_world = wf.total() + sem_counts.total_world() + sem_ev_del + sem_princ_del + sem_ent_inv;

            // Scrub matching cleanup_queue previews too.
            if !active_terms.is_empty() {
                let q_rows: Vec<(String, String)> = {
                    let mut st = tx.prepare(
                        "SELECT id, text_preview FROM cleanup_queue WHERE owner_id = ?1",
                    )?;
                    let out = st
                        .query_map(params![owner_id], |r| Ok((r.get(0)?, r.get(1)?)))?
                        .flatten()
                        .collect();
                    out
                };
                for (qid, prev) in q_rows {
                    if text_matches_terms(&prev, &active_terms) {
                        tx.execute(
                            "UPDATE cleanup_queue SET text_preview = '[已遗忘]' WHERE owner_id = ?1 AND id = ?2",
                            params![owner_id, qid],
                        )?;
                    }
                }
            }

            if del_mem > 0 || del_ep > 0 || red_ep > 0 || total_world > 0 {
                let _ = weft_storage::world_schema::advance_world_revision(&tx, owner_id, &now_iso);
            }

            tx.commit()?;
            Ok((del_mem, del_ep, red_ep, total_world, active_terms))
        })?;

        let scrubbed_portrait = self.scrub_portrait_for_terms(owner_id, &final_terms)?;
        Ok(ForgetReport {
            deleted: deleted_memories > 0 || deleted_episodes > 0 || redacted_episodes > 0 || retracted_world > 0 || !final_terms.is_empty(),
            deleted_memories,
            deleted_episodes,
            redacted_episodes,
            retracted_world_items: retracted_world,
            scrubbed_portrait,
            suppression_terms: final_terms,
        })
    }
}
