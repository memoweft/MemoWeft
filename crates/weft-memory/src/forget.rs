//! Durable, revision-checked memory forget receipts, conversation hard-deletion, and cleanup retry.

use crate::{vectors, MemoryError, MemoryService};
use chrono::Utc;
use rusqlite::{params, OptionalExtension, Transaction};
use serde_json::{json, Value};
use std::collections::HashSet;
use weft_storage::world_schema::{advance_world_revision, current_world_revision};

impl MemoryService {
    pub fn forget(&self, owner: &str, kind: &str, id: &str, request: &str, body: &Value) -> Result<Value, MemoryError> {
        let mut scrub_terms: Vec<String> = Vec::new();
        let receipt = {
            let mut conn = self.db.lock()?;
            vectors::ensure_vectors_table(&conn)?;
            let _ = crate::semantic_index::ensure_semantic_vectors_table(&conn);
            crate::suppression::ensure_suppressions_table(&conn)?;
            let tx = conn.transaction()?;
            let key = format!("memory_receipt:{request}");
            if let Some(raw) = tx.query_row(
                "SELECT value_json FROM kv_settings WHERE owner_id=?1 AND key=?2", params![owner, key],
                |row| row.get::<_, String>(0),
            ).optional()? {
                let receipt: Value = serde_json::from_str(&raw)?;
                if receipt["id"] != id || receipt["kind"] != kind || receipt["operation"] != "delete" {
                    return Err(MemoryError::InvalidRequest("请求编号已用于其他操作".into()));
                }
                return Ok(receipt);
            }

            let cur_rev = current_world_revision(&tx, owner)?;
            if let Some(exp) = body.get("expectedWorldRevision").and_then(Value::as_u64) {
                if exp != cur_rev {
                    return Err(MemoryError::RevisionConflict { expected: exp, current: cur_rev });
                }
            }

            let snippets = body["deleteConversationSnippets"] == true;
            let force_cleanup_fail = body["simulateCleanupFailure"] == true;
            let mut receipt = json!({"requestId":request,"operation":"delete","kind":kind,"id":id});

            if crate::world_forget::is_world_kind(kind) {
                if snippets && body["confirmedPreview"] != true {
                    receipt["state"] = json!("rejected");
                    receipt["reasonCode"] = json!("MEMORY_DELETE_CONFLICT");
                } else if force_cleanup_fail {
                    receipt["state"] = json!("applied");
                    receipt["storageCleanup"] = json!({"state":"failed","error":"cleanup_deferred_retry_required","kind":kind,"id":id});
                } else {
                    let (changed, txt) = crate::world_forget::forget_world_item_tx(&tx, owner, kind, id, snippets, "api_forget")?;
                    if changed > 0 && kind != "evidence" && kind != "world_evidence" {
                        if let Some(ref t) = txt {
                            let raw = crate::suppression::extract_forget_terms("", std::slice::from_ref(t));
                            let mut skip_cog = HashSet::new();
                            skip_cog.insert(id.to_string());
                            scrub_terms = crate::world_forget::filter_non_colliding_terms_tx(&tx, owner, "", &raw, &HashSet::new(), &skip_cog);
                            if !scrub_terms.is_empty() {
                                let _ = crate::suppression::record_suppression_tx(&tx, owner, t, &scrub_terms);
                                let _ = crate::world_forget::retract_world_items_for_terms_tx(&tx, owner, &scrub_terms, "api_forget");
                                let _ = crate::suppression::scrub_episodes_tx(&tx, owner, &scrub_terms);
                            }
                        }
                    }
                    receipt["state"] = json!(if changed > 0 { "applied" } else { "no_change" });
                    receipt["storageCleanup"] = json!({"state":"complete"});
                }
            } else {
                let target_text: Option<String> = if kind == "episode" {
                    tx.query_row(
                        "SELECT user_quote FROM episodes WHERE owner_id=?1 AND id=?2",
                        params![owner, id], |r| r.get::<_, String>(0),
                    ).optional()?
                } else {
                    tx.query_row(
                        "SELECT text FROM memories WHERE owner_id=?1 AND kind=?2 AND id=?3",
                        params![owner, kind, id], |r| r.get::<_, String>(0),
                    ).optional()?
                };

                if snippets && (body["confirmedPreview"] != true || kind != "episode" || !remove_source(&tx, owner, id)?) {
                    receipt["state"] = json!("rejected");
                    receipt["reasonCode"] = json!("MEMORY_DELETE_CONFLICT");
                } else if force_cleanup_fail {
                    receipt["state"] = json!("applied");
                    receipt["storageCleanup"] = json!({"state":"failed","error":"cleanup_deferred_retry_required","kind":kind,"id":id});
                } else {
                    let changed = if kind == "episode" {
                        tx.execute("DELETE FROM episodes_fts WHERE owner_id=?1 AND id=?2", params![owner,id])?;
                        tx.execute("DELETE FROM episodes WHERE owner_id=?1 AND id=?2", params![owner,id])?
                    } else {
                        tx.execute("DELETE FROM memories_fts WHERE owner_id=?1 AND kind=?2 AND id=?3", params![owner,kind,id])?;
                        tx.execute("DELETE FROM memories WHERE owner_id=?1 AND kind=?2 AND id=?3", params![owner,kind,id])?
                    };
                    tx.execute("DELETE FROM memory_vectors WHERE owner_id=?1 AND kind=?2 AND id=?3", params![owner,kind,id])?;
                    tx.execute("DELETE FROM semantic_vectors WHERE owner_id=?1 AND kind=?2 AND id=?3", params![owner,kind,id])?;
                    if changed > 0 && kind != "episode" {
                        if let Some(ref txt) = target_text {
                            let raw = crate::suppression::extract_forget_terms("", std::slice::from_ref(txt));
                            let mut skip_mem = HashSet::new();
                            skip_mem.insert(id.to_string());
                            scrub_terms = crate::world_forget::filter_non_colliding_terms_tx(&tx, owner, "", &raw, &skip_mem, &HashSet::new());
                            if !scrub_terms.is_empty() {
                                let _ = crate::suppression::record_suppression_tx(&tx, owner, txt, &scrub_terms);
                                let _ = crate::world_forget::retract_world_items_for_terms_tx(&tx, owner, &scrub_terms, "api_forget");
                                let _ = crate::suppression::scrub_episodes_tx(&tx, owner, &scrub_terms);
                            }
                        }
                    }
                    if changed > 0 {
                        let _ = advance_world_revision(&tx, owner, &Utc::now().to_rfc3339());
                    }
                    receipt["state"] = json!(if changed > 0 { "applied" } else { "no_change" });
                    receipt["storageCleanup"] = json!({"state":"complete"});
                }
            }

            let new_rev = current_world_revision(&tx, owner)?;
            receipt["worldRevision"] = json!(new_rev);
            tx.execute(
                "INSERT INTO kv_settings(owner_id,key,value_json,updated_at) VALUES(?1,?2,?3,?4)",
                params![owner, key, receipt.to_string(), Utc::now().to_rfc3339()],
            )?;
            tx.commit()?;
            receipt
        };
        if !scrub_terms.is_empty() {
            let _ = self.semantic_sweep_for_terms(owner, &scrub_terms, "api_forget_semantic");
            let _ = self.scrub_portrait_for_terms(owner, &scrub_terms);
        }
        Ok(receipt)
    }

    /// Run a cross-lingual semantic forget sweep over episodes and evidences using safe,
    /// non-colliding forget terms (so ID-based deletion of a World cognition or durable memory
    /// also scrubs cross-lingual episodes/evidences without harming unrelated surviving memories).
    fn semantic_sweep_for_terms(
        &self,
        owner_id: &str,
        safe_terms: &[String],
        reason: &str,
    ) -> Result<(usize, usize), MemoryError> {
        let Some(enc) = self.semantic_encoder() else {
            return Ok((0, 0));
        };
        let sem_q = safe_terms.join(" ");
        if sem_q.trim().chars().count() < 3 {
            return Ok((0, 0));
        }
        self.db
            .with_conn(|conn| {
                let all_hits = crate::semantic_forget::collect_semantic_forget_hits(conn, owner_id, &sem_q, &enc);
                let cross_hits: std::collections::HashMap<(String, String), f32> = all_hits
                    .into_iter()
                    .filter(|((k, _), _)| matches!(k.as_str(), "episode" | "evidence"))
                    .collect();
                if cross_hits.is_empty() {
                    return Ok((0, 0));
                }
                let tx = conn.transaction()?;
                let mut ev_cands = HashSet::new();
                let mut ent_cands = HashSet::new();
                let counts = crate::semantic_forget::apply_semantic_forget_hits_tx(
                    &tx, owner_id, &sem_q, &cross_hits, &HashSet::new(), &HashSet::new(),
                    &HashSet::new(), &mut ev_cands, &mut ent_cands, reason,
                )?;
                let (ev_del, princ_del) = crate::semantic_forget::scrub_candidate_evidences_tx(
                    &tx, owner_id, &ev_cands, &mut ent_cands, reason,
                )?;
                let ent_inv = crate::semantic_forget::scrub_orphaned_entities_tx(&tx, owner_id, &ent_cands)?;
                let world_n = counts.total_world() + ev_del + princ_del + ent_inv;
                if counts.deleted_episodes > 0 || world_n > 0 {
                    let _ = advance_world_revision(&tx, owner_id, &Utc::now().to_rfc3339());
                }
                tx.commit()?;
                Ok((counts.deleted_episodes, world_n))
            })
            .map_err(Into::into)
    }

    /// Re-run failed storage cleanup recorded on a forget receipt, verify real DB/FTS/vector cleanup,
    /// and update the persisted receipt to `storageCleanup.state = "complete"`.
    pub fn retry_cleanup_receipt(&self, owner: &str, request_id: &str) -> Result<Value, MemoryError> {
        let key = format!("memory_receipt:{request_id}");
        let raw_opt: Option<String> = self.db.with_conn(|conn| {
            conn.query_row(
                "SELECT value_json FROM kv_settings WHERE owner_id=?1 AND key=?2",
                params![owner, key],
                |r| r.get(0),
            )
            .optional()
            .map_err(Into::into)
        })?;
        let Some(raw) = raw_opt else {
            return Err(MemoryError::NotFound);
        };
        let mut receipt: Value = serde_json::from_str(&raw)?;
        let state = receipt.pointer("/storageCleanup/state").and_then(Value::as_str).unwrap_or("complete");
        if state == "complete" {
            return Ok(receipt);
        }
        let kind = receipt["kind"].as_str().unwrap_or("manual").to_string();
        let id = receipt["id"].as_str().unwrap_or("").to_string();
        let mut scrub_terms: Vec<String> = Vec::new();
        let new_rev = self.db.with_conn(|conn| {
            let _ = vectors::ensure_vectors_table(conn);
            let _ = crate::semantic_index::ensure_semantic_vectors_table(conn);
            let _ = crate::suppression::ensure_suppressions_table(conn);
            let tx = conn.transaction()?;
            if crate::world_forget::is_world_kind(&kind) {
                let (_, txt) = crate::world_forget::forget_world_item_tx(&tx, owner, &kind, &id, false, "retry_cleanup")?;
                if let Some(ref t) = txt {
                    let raw_t = crate::suppression::extract_forget_terms("", std::slice::from_ref(t));
                    let mut skip = HashSet::new();
                    skip.insert(id.clone());
                    scrub_terms = crate::world_forget::filter_non_colliding_terms_tx(&tx, owner, "", &raw_t, &HashSet::new(), &skip);
                    if !scrub_terms.is_empty() {
                        let _ = crate::suppression::record_suppression_tx(&tx, owner, t, &scrub_terms);
                        let _ = crate::world_forget::retract_world_items_for_terms_tx(&tx, owner, &scrub_terms, "retry_cleanup");
                        let _ = crate::suppression::scrub_episodes_tx(&tx, owner, &scrub_terms);
                    }
                }
            } else {
                let target_text: Option<String> = if kind == "episode" {
                    tx.query_row("SELECT user_quote FROM episodes WHERE owner_id=?1 AND id=?2", params![owner, id], |r| r.get(0)).optional()?
                } else {
                    tx.query_row("SELECT text FROM memories WHERE owner_id=?1 AND kind=?2 AND id=?3", params![owner, kind, id], |r| r.get(0)).optional()?
                };
                if kind == "episode" {
                    tx.execute("DELETE FROM episodes_fts WHERE owner_id=?1 AND id=?2", params![owner, id])?;
                    tx.execute("DELETE FROM episodes WHERE owner_id=?1 AND id=?2", params![owner, id])?;
                } else {
                    tx.execute("DELETE FROM memories_fts WHERE owner_id=?1 AND kind=?2 AND id=?3", params![owner, kind, id])?;
                    tx.execute("DELETE FROM memories WHERE owner_id=?1 AND kind=?2 AND id=?3", params![owner, kind, id])?;
                }
                tx.execute("DELETE FROM memory_vectors WHERE owner_id=?1 AND kind=?2 AND id=?3", params![owner, kind, id])?;
                tx.execute("DELETE FROM semantic_vectors WHERE owner_id=?1 AND kind=?2 AND id=?3", params![owner, kind, id])?;
                if kind != "episode" {
                    if let Some(ref t) = target_text {
                        let raw_t = crate::suppression::extract_forget_terms("", std::slice::from_ref(t));
                        let mut skip = HashSet::new();
                        skip.insert(id.clone());
                        scrub_terms = crate::world_forget::filter_non_colliding_terms_tx(&tx, owner, "", &raw_t, &skip, &HashSet::new());
                        if !scrub_terms.is_empty() {
                            let _ = crate::suppression::record_suppression_tx(&tx, owner, t, &scrub_terms);
                            let _ = crate::world_forget::retract_world_items_for_terms_tx(&tx, owner, &scrub_terms, "retry_cleanup");
                            let _ = crate::suppression::scrub_episodes_tx(&tx, owner, &scrub_terms);
                        }
                    }
                }
                let _ = advance_world_revision(&tx, owner, &Utc::now().to_rfc3339());
            }
            let rev = current_world_revision(&tx, owner)?;
            let now = Utc::now().to_rfc3339();
            receipt["storageCleanup"] = json!({ "state": "complete", "retriedAt": now });
            receipt["worldRevision"] = json!(rev);
            tx.execute(
                "INSERT OR REPLACE INTO kv_settings(owner_id,key,value_json,updated_at) VALUES(?1,?2,?3,?4)",
                params![owner, key, receipt.to_string(), now],
            )?;
            tx.commit()?;
            Ok(rev)
        })?;
        let _ = new_rev;
        if !scrub_terms.is_empty() {
            let _ = self.semantic_sweep_for_terms(owner, &scrub_terms, "retry_cleanup_semantic");
            let _ = self.scrub_portrait_for_terms(owner, &scrub_terms);
        }
        Ok(receipt)
    }

    /// Deep forget by explicit `(kind, id)` — deletes/retracts the item without collateral damage
    /// to unrelated surviving memories, scrubs matching episodes/World items/vectors, and refreshes portrait.
    pub fn forget_by_id_deep(
        &self,
        owner_id: &str,
        kind: &str,
        id: &str,
    ) -> Result<crate::ForgetReport, MemoryError> {
        if crate::world_forget::is_world_kind(kind) {
            let (changed, retracted_world, del_ep, red_ep, terms) = self.db.with_conn(|conn| {
                crate::suppression::ensure_suppressions_table(conn)?;
                let tx = conn.transaction()?;
                let (changed, txt) = crate::world_forget::forget_world_item_tx(&tx, owner_id, kind, id, false, "user_forget_by_id")?;
                let mut skip_cog = HashSet::new();
                skip_cog.insert(id.to_string());
                let terms = if let Some(ref t) = txt {
                    let raw = crate::suppression::extract_forget_terms("", std::slice::from_ref(t));
                    crate::world_forget::filter_non_colliding_terms_tx(&tx, owner_id, "", &raw, &HashSet::new(), &skip_cog)
                } else { Vec::new() };
                if !terms.is_empty() {
                    crate::suppression::record_suppression_tx(&tx, owner_id, txt.as_deref().unwrap_or(""), &terms)?;
                }
                let wf = crate::world_forget::retract_world_items_for_terms_tx(&tx, owner_id, &terms, "user_forget_by_id")?;
                let (de, re) = crate::suppression::scrub_episodes_tx(&tx, owner_id, &terms)?;
                tx.commit()?;
                Ok((changed, changed + wf.total(), de, re, terms))
            })?;
            let (sem_ep, sem_w) = self.semantic_sweep_for_terms(owner_id, &terms, "user_forget_by_id_semantic").unwrap_or((0, 0));
            let scrubbed_portrait = self.scrub_portrait_for_terms(owner_id, &terms)?;
            return Ok(crate::ForgetReport {
                deleted: changed > 0 || retracted_world > 0 || del_ep > 0 || red_ep > 0 || sem_ep > 0 || sem_w > 0,
                deleted_memories: 0, deleted_episodes: del_ep + sem_ep, redacted_episodes: red_ep,
                retracted_world_items: retracted_world + sem_w, scrubbed_portrait, suppression_terms: terms,
            });
        }
        let now_ms = Utc::now().timestamp_millis();
        let target_text = if kind == "episode" {
            self.list_episodes(owner_id, 500)?
                .into_iter().find(|e| e.id == id)
                .map(|e| if e.user_quote.is_empty() { e.text } else { e.user_quote })
        } else {
            self.get_item(owner_id, kind, id, now_ms)?.map(|m| m.text)
        };
        let Some(text) = target_text else { return Ok(crate::ForgetReport::default()); };
        let deleted_one = self.delete_item(owner_id, kind, id)?;
        if kind == "episode" {
            let _ = self.db.with_conn(|conn| {
                vectors::delete_memory_vector(conn, owner_id, "episode", id);
                let _ = conn.execute("DELETE FROM semantic_vectors WHERE owner_id=?1 AND kind='episode' AND id=?2", params![owner_id, id]);
                Ok(())
            });
            return Ok(crate::ForgetReport {
                deleted: deleted_one, deleted_memories: 0, deleted_episodes: usize::from(deleted_one),
                redacted_episodes: 0, retracted_world_items: 0, scrubbed_portrait: false, suppression_terms: Vec::new(),
            });
        }
        let raw_terms = crate::suppression::extract_forget_terms("", &[text.clone()]);
        let mut skip_mem = HashSet::new();
        skip_mem.insert(id.to_string());
        let (deleted_episodes, redacted_episodes, retracted_world, terms) = self.db.with_conn(|conn| {
            crate::suppression::ensure_suppressions_table(conn)?;
            let _ = crate::semantic_index::ensure_semantic_vectors_table(conn);
            let tx = conn.transaction()?;
            let _ = tx.execute("DELETE FROM semantic_vectors WHERE owner_id=?1 AND kind=?2 AND id=?3", params![owner_id, kind, id]);
            let safe_terms = crate::world_forget::filter_non_colliding_terms_tx(&tx, owner_id, "", &raw_terms, &skip_mem, &HashSet::new());
            if !safe_terms.is_empty() {
                crate::suppression::record_suppression_tx(&tx, owner_id, &text, &safe_terms)?;
            }
            let wf = crate::world_forget::retract_world_items_for_terms_tx(&tx, owner_id, &safe_terms, "user_forget_by_id")?;
            let (de, re) = crate::suppression::scrub_episodes_tx(&tx, owner_id, &safe_terms)?;
            let _ = advance_world_revision(&tx, owner_id, &Utc::now().to_rfc3339());
            tx.commit()?;
            Ok((de, re, wf.total(), safe_terms))
        })?;
        let (sem_ep, sem_w) = self.semantic_sweep_for_terms(owner_id, &terms, "user_forget_by_id_semantic").unwrap_or((0, 0));
        let scrubbed_portrait = self.scrub_portrait_for_terms(owner_id, &terms)?;
        Ok(crate::ForgetReport {
            deleted: deleted_one || deleted_episodes > 0 || redacted_episodes > 0 || retracted_world > 0 || sem_ep > 0 || sem_w > 0,
            deleted_memories: usize::from(deleted_one), deleted_episodes: deleted_episodes + sem_ep, redacted_episodes,
            retracted_world_items: retracted_world + sem_w, scrubbed_portrait, suppression_terms: terms,
        })
    }
}

// New episodes carry the request id. For legacy rows, require one exact match in the same session.
fn remove_source(tx: &Transaction<'_>, owner: &str, id: &str) -> rusqlite::Result<bool> {
    let mut stmt = tx.prepare(
        "SELECT e.seq,e.session_id,json_extract(e.data_json,'$.requestId'),
                json_extract(e.data_json,'$.turn'),json_extract(e.data_json,'$.text'), e.event_id
         FROM episodes p JOIN session_events e USING(owner_id,session_id)
         WHERE p.owner_id=?1 AND p.id=?2 AND e.event_type='user.message' AND p.user_quote!=''
         AND ((p.event_id IS NOT NULL AND (p.event_id=json_extract(e.data_json,'$.requestId') OR p.event_id=e.event_id))
           OR (p.event_id IS NULL AND p.user_quote=json_extract(e.data_json,'$.text'))) LIMIT 2",
    )?;
    let hits = stmt.query_map(params![owner,id], |r| {
        Ok((r.get::<_, i64>(0)?, r.get::<_, String>(1)?, r.get::<_, Option<String>>(2)?,
            r.get::<_, Option<i64>>(3)?, r.get::<_, String>(4)?, r.get::<_, Option<String>>(5)?))
    })?.collect::<rusqlite::Result<Vec<_>>>()?;
    let [(seq, sid, req, turn, text, ev_id)] = hits.as_slice() else { return Ok(false) };
    tx.execute("DELETE FROM session_events WHERE owner_id=?1 AND session_id=?2 AND seq=?3", params![owner,sid,seq])?;
    tx.execute(
        "UPDATE session_events SET data_json=json_remove(data_json,'$.text')
         WHERE owner_id=?1 AND session_id=?2 AND event_type IN ('task.started','task.queued')
         AND json_extract(data_json,'$.requestId')=?3", params![owner,sid,req],
    )?;
    tx.execute(
        "UPDATE session_events SET data_json=json_set(data_json,'$.text',replace(json_extract(data_json,'$.text'),?4,'[已删除]'))
         WHERE owner_id=?1 AND session_id=?2 AND event_type='assistant.message'
         AND json_extract(data_json,'$.turn')=?3 AND instr(json_extract(data_json,'$.text'),?4)>0",
        params![owner,sid,turn,text],
    )?;
    tx.execute(
        "UPDATE commands SET payload_json=json_remove(payload_json,'$.text')
         WHERE owner_id=?1 AND session_id=?2 AND request_id=?3", params![owner,sid,req],
    )?;
    tx.execute(
        "UPDATE sessions SET title=CASE WHEN title=substr(?3,1,24) THEN '新对话' ELSE title END,
            revision=revision+1,content_revision=content_revision+1 WHERE owner_id=?1 AND session_id=?2",
        params![owner,sid,text],
    )?;
    // Tombstone this origin so backfill/re-import can NEVER resurrect hard-deleted conversation text!
    let _ = crate::world_forget::record_hard_deleted_origin_tx(tx, owner, &format!("seq:{sid}:{seq}"), "hard_delete_snippet");
    if let Some(ref r) = req {
        let _ = crate::world_forget::record_hard_deleted_origin_tx(tx, owner, &format!("turn:{sid}:{r}"), "hard_delete_snippet");
    }
    if let Some(ref eid) = ev_id {
        let _ = crate::world_forget::record_hard_deleted_origin_tx(tx, owner, &format!("turn:{sid}:{eid}"), "hard_delete_snippet");
    }
    // Also retract any linked world_evidence from this session matching the exact text!
    let matching_evs: Vec<String> = {
        let mut est = tx.prepare("SELECT id FROM world_evidence WHERE owner_id=?1 AND session_id=?2 AND raw_content=?3 AND deleted_at IS NULL")?;
        let rows = est.query_map(params![owner, sid, text], |r| r.get(0))?.flatten().collect();
        rows
    };
    for weid in matching_evs {
        let _ = crate::world_forget::forget_world_item_tx(tx, owner, "evidence", &weid, true, "hard_delete_snippet");
    }
    Ok(true)
}
