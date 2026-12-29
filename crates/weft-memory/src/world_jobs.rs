//! Durable World formation job queue and conservative clarification lifecycle.
//!
//! Survives process crashes, offline models, and HTTP 503 retries; tracks real pending,
//! processing, retry, failed/dead, applied, and open clarification counts.

use crate::world_types::RecordEvidenceInput;
use crate::{MemoryError, MemoryService};
use chrono::{Duration, Utc};
use rusqlite::{params, OptionalExtension};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use uuid::Uuid;

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct FormationJob {
    pub owner_id: String,
    pub job_id: String,
    pub session_id: String,
    pub evidence_ids: Vec<String>,
    pub state: String,
    pub attempts: u32,
    pub next_attempt_at: Option<String>,
    pub last_error: Option<String>,
    pub terminal_state: Option<String>,
    pub terminal_detail: Option<String>,
    pub created_at: String,
    pub updated_at: String,
    pub completed_at: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct WorldClarification {
    pub clarification_id: String,
    pub session_id: String,
    pub source_job_id: Option<String>,
    pub question: String,
    pub target_hint: Option<String>,
    pub candidate_ids: Vec<String>,
    pub state: String,
    pub answer_evidence_id: Option<String>,
    pub opened_at: String,
    pub answered_at: Option<String>,
    pub resolved_at: Option<String>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct FormationQueueSnapshot {
    pub pending: usize,
    pub processing: usize,
    pub retry: usize,
    pub failed: usize,
    pub applied: usize,
    pub no_change: usize,
    pub open_clarifications: usize,
    pub jobs: Vec<FormationJob>,
}

impl MemoryService {
    pub fn enqueue_formation_job(
        &self,
        owner_id: &str,
        session_id: &str,
        evidence_ids: &[String],
    ) -> Result<Option<String>, MemoryError> {
        if evidence_ids.is_empty() {
            return Ok(None);
        }
        let now = Utc::now().to_rfc3339();
        let ev_json = serde_json::to_string(evidence_ids)?;
        let job_id = format!("wfj-{}", Uuid::new_v4().simple());
        let id = self.db.with_conn(|conn| {
            let existing: Option<String> = conn
                .query_row(
                    "SELECT job_id FROM world_formation_jobs
                     WHERE owner_id=?1 AND evidence_ids_json=?2 AND state IN ('pending','processing','retry','applied')
                     LIMIT 1",
                    params![owner_id, ev_json],
                    |r| r.get(0),
                )
                .optional()?;
            if let Some(eid) = existing {
                return Ok(Some(eid));
            }
            conn.execute(
                "INSERT INTO world_formation_jobs
                    (owner_id, job_id, session_id, evidence_ids_json, state, attempts, created_at, updated_at)
                 VALUES (?1,?2,?3,?4,'pending',0,?5,?5)",
                params![owner_id, job_id, session_id, ev_json, now],
            )?;
            Ok(Some(job_id))
        })?;
        Ok(id)
    }

    /// Reset any in-flight `processing` jobs left behind by a crash/restart back to `pending`.
    pub fn recover_interrupted_formation_jobs(&self) -> Result<usize, MemoryError> {
        let now = Utc::now().to_rfc3339();
        let n = self.db.with_conn(|conn| {
            let changed = conn.execute(
                "UPDATE world_formation_jobs
                 SET state='pending', next_attempt_at=NULL, updated_at=?1
                 WHERE state='processing'",
                params![now],
            )?;
            Ok(changed)
        })?;
        Ok(n)
    }

    pub fn claim_next_formation_job(
        &self,
        owner_filter: Option<&str>,
    ) -> Result<Option<FormationJob>, MemoryError> {
        let now = Utc::now().to_rfc3339();
        let out = self.db.with_conn(|conn| {
            let tx = conn.transaction()?;
            let row: Option<(String, String, String, String, i64, String)> = if let Some(owner) = owner_filter {
                tx.query_row(
                    "SELECT owner_id, job_id, session_id, evidence_ids_json, attempts, created_at
                     FROM world_formation_jobs
                     WHERE owner_id=?1 AND state IN ('pending','retry')
                       AND (next_attempt_at IS NULL OR next_attempt_at <= ?2)
                     ORDER BY created_at ASC, job_id ASC LIMIT 1",
                    params![owner, now],
                    |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?, r.get(4)?, r.get(5)?)),
                )
                .optional()?
            } else {
                tx.query_row(
                    "SELECT owner_id, job_id, session_id, evidence_ids_json, attempts, created_at
                     FROM world_formation_jobs
                     WHERE state IN ('pending','retry')
                       AND (next_attempt_at IS NULL OR next_attempt_at <= ?1)
                     ORDER BY created_at ASC, job_id ASC LIMIT 1",
                    params![now],
                    |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?, r.get(4)?, r.get(5)?)),
                )
                .optional()?
            };
            let Some((owner_id, job_id, session_id, ev_json, attempts, created_at)) = row else {
                tx.commit()?;
                return Ok(None);
            };
            let next_attempts = attempts + 1;
            tx.execute(
                "UPDATE world_formation_jobs
                 SET state='processing', attempts=?3, updated_at=?4
                 WHERE owner_id=?1 AND job_id=?2",
                params![owner_id, job_id, next_attempts, now],
            )?;
            tx.commit()?;
            Ok(Some(FormationJob {
                owner_id,
                job_id,
                session_id,
                evidence_ids: serde_json::from_str(&ev_json).unwrap_or_default(),
                state: "processing".to_string(),
                attempts: next_attempts.max(0) as u32,
                next_attempt_at: None,
                last_error: None,
                terminal_state: None,
                terminal_detail: None,
                created_at,
                updated_at: now,
                completed_at: None,
            }))
        })?;
        Ok(out)
    }

    pub fn mark_formation_job_done(
        &self,
        owner_id: &str,
        job_id: &str,
        state: &str,
        terminal_state: &str,
        detail: Option<&str>,
    ) -> Result<(), MemoryError> {
        let now = Utc::now().to_rfc3339();
        self.db.with_conn(|conn| {
            conn.execute(
                "UPDATE world_formation_jobs
                 SET state=?3, terminal_state=?4, terminal_detail=?5, last_error=NULL,
                     next_attempt_at=NULL, updated_at=?6, completed_at=?6
                 WHERE owner_id=?1 AND job_id=?2",
                params![owner_id, job_id, state, terminal_state, detail, now],
            )?;
            Ok(())
        })?;
        Ok(())
    }

    pub fn mark_formation_job_retry(
        &self,
        owner_id: &str,
        job_id: &str,
        error: &str,
        backoff_secs: i64,
        max_attempts: u32,
    ) -> Result<String, MemoryError> {
        let now_dt = Utc::now();
        let now = now_dt.to_rfc3339();
        let next_at = (now_dt + Duration::seconds(backoff_secs.max(1))).to_rfc3339();
        let final_state = self.db.with_conn(|conn| {
            let attempts: i64 = conn
                .query_row(
                    "SELECT attempts FROM world_formation_jobs WHERE owner_id=?1 AND job_id=?2",
                    params![owner_id, job_id],
                    |r| r.get(0),
                )
                .unwrap_or(1);
            let is_dead = (attempts as u32) >= max_attempts.max(1);
            if is_dead {
                conn.execute(
                    "UPDATE world_formation_jobs
                     SET state='dead', terminal_state='failed', last_error=?3,
                         next_attempt_at=NULL, updated_at=?4, completed_at=?4
                     WHERE owner_id=?1 AND job_id=?2",
                    params![owner_id, job_id, error, now],
                )?;
                Ok("dead".to_string())
            } else {
                conn.execute(
                    "UPDATE world_formation_jobs
                     SET state='retry', last_error=?3, next_attempt_at=?4, updated_at=?5
                     WHERE owner_id=?1 AND job_id=?2",
                    params![owner_id, job_id, error, next_at, now],
                )?;
                Ok("retry".to_string())
            }
        })?;
        Ok(final_state)
    }

    pub fn retry_failed_formation_jobs(
        &self,
        owner_id: &str,
        job_id: Option<&str>,
    ) -> Result<usize, MemoryError> {
        let now = Utc::now().to_rfc3339();
        let n = self.db.with_conn(|conn| {
            let changed = if let Some(jid) = job_id.filter(|s| !s.trim().is_empty()) {
                conn.execute(
                    "UPDATE world_formation_jobs
                     SET state='pending', attempts=0, next_attempt_at=NULL, last_error=NULL, completed_at=NULL, updated_at=?3
                     WHERE owner_id=?1 AND job_id=?2 AND state IN ('retry','dead')",
                    params![owner_id, jid, now],
                )?
            } else {
                conn.execute(
                    "UPDATE world_formation_jobs
                     SET state='pending', attempts=0, next_attempt_at=NULL, last_error=NULL, completed_at=NULL, updated_at=?2
                     WHERE owner_id=?1 AND state IN ('retry','dead')",
                    params![owner_id, now],
                )?
            };
            Ok(changed)
        })?;
        Ok(n)
    }

    pub fn formation_queue_status(&self, owner_id: &str) -> Result<FormationQueueSnapshot, MemoryError> {
        let snap = self.db.with_conn(|conn| {
            let mut s = FormationQueueSnapshot::default();
            let mut stmt = conn.prepare(
                "SELECT state, COUNT(*) FROM world_formation_jobs WHERE owner_id=?1 GROUP BY state",
            )?;
            for r in stmt.query_map(params![owner_id], |r| Ok((r.get::<_, String>(0)?, r.get::<_, i64>(1)?)))?.flatten() {
                let c = r.1.max(0) as usize;
                match r.0.as_str() {
                    "pending" => s.pending = c,
                    "processing" => s.processing = c,
                    "retry" => s.retry = c,
                    "dead" => s.failed = c,
                    "applied" => s.applied = c,
                    "no_change" => s.no_change = c,
                    _ => {}
                }
            }
            s.open_clarifications = conn
                .query_row(
                    "SELECT COUNT(*) FROM world_clarifications WHERE owner_id=?1 AND state='open'",
                    params![owner_id],
                    |r| r.get::<_, i64>(0),
                )
                .unwrap_or(0)
                .max(0) as usize;

            let mut jstmt = conn.prepare(
                "SELECT owner_id, job_id, session_id, evidence_ids_json, state, attempts,
                        next_attempt_at, last_error, terminal_state, terminal_detail,
                        created_at, updated_at, completed_at
                 FROM world_formation_jobs WHERE owner_id=?1
                 ORDER BY updated_at DESC LIMIT 30",
            )?;
            for r in jstmt.query_map(params![owner_id], |r| {
                let ev_s: String = r.get(3)?;
                Ok(FormationJob {
                    owner_id: r.get(0)?, job_id: r.get(1)?, session_id: r.get(2)?,
                    evidence_ids: serde_json::from_str(&ev_s).unwrap_or_default(),
                    state: r.get(4)?, attempts: r.get::<_, i64>(5)?.max(0) as u32,
                    next_attempt_at: r.get(6)?, last_error: r.get(7)?,
                    terminal_state: r.get(8)?, terminal_detail: r.get(9)?,
                    created_at: r.get(10)?, updated_at: r.get(11)?, completed_at: r.get(12)?,
                })
            })?.flatten() {
                s.jobs.push(r);
            }
            Ok(s)
        })?;
        Ok(snap)
    }

    pub fn open_clarification(
        &self,
        owner_id: &str,
        session_id: &str,
        source_job_id: Option<&str>,
        question: &str,
        target_hint: Option<&str>,
        candidate_ids: &[String],
    ) -> Result<String, MemoryError> {
        let now = Utc::now().to_rfc3339();
        let cid = format!("clr-{}", Uuid::new_v4().simple());
        let cands_json = serde_json::to_string(candidate_ids)?;
        self.db.with_conn(|conn| {
            conn.execute(
                "INSERT INTO world_clarifications
                    (owner_id, clarification_id, session_id, source_job_id, question, target_hint, candidate_ids_json, state, opened_at)
                 VALUES (?1,?2,?3,?4,?5,?6,?7,'open',?8)",
                params![owner_id, cid, session_id, source_job_id, question.trim(), target_hint, cands_json, now],
            )?;
            Ok(())
        })?;
        Ok(cid)
    }

    pub fn list_open_clarifications(&self, owner_id: &str) -> Result<Vec<WorldClarification>, MemoryError> {
        Ok(self.db.with_conn(|conn| {
            let mut stmt = conn.prepare(
                "SELECT clarification_id, session_id, source_job_id, question, target_hint,
                        candidate_ids_json, state, answer_evidence_id, opened_at, answered_at, resolved_at
                 FROM world_clarifications WHERE owner_id=?1 AND state='open' ORDER BY opened_at DESC LIMIT 30",
            )?;
            let mut out = Vec::new();
            for r in stmt.query_map(params![owner_id], |r| {
                let c_s: String = r.get(5)?;
                Ok(WorldClarification {
                    clarification_id: r.get(0)?, session_id: r.get(1)?, source_job_id: r.get(2)?,
                    question: r.get(3)?, target_hint: r.get(4)?,
                    candidate_ids: serde_json::from_str(&c_s).unwrap_or_default(),
                    state: r.get(6)?, answer_evidence_id: r.get(7)?,
                    opened_at: r.get(8)?, answered_at: r.get(9)?, resolved_at: r.get(10)?,
                })
            })?.flatten() {
                out.push(r);
            }
            Ok(out)
        })?)
    }

    pub fn answer_clarification(
        &self,
        owner_id: &str,
        clarification_id: &str,
        answer_text: &str,
    ) -> Result<Value, MemoryError> {
        let now = Utc::now().to_rfc3339();
        let (session_id, question) = self.db.with_conn(|conn| {
            conn.query_row(
                "SELECT session_id, question FROM world_clarifications WHERE owner_id=?1 AND clarification_id=?2 AND state='open'",
                params![owner_id, clarification_id],
                |r| Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?)),
            )
            .optional()
            .map_err(Into::into)
        })?.ok_or(MemoryError::NotFound)?;

        let ev = self.record_world_evidence(
            owner_id,
            RecordEvidenceInput {
                source_kind: "clarification".into(),
                origin_id: Some(format!("clarification-answer:{clarification_id}")),
                session_id: Some(session_id.clone()),
                raw_content: answer_text.trim().to_string(),
                preceding_ai_context: Some(question),
                ..Default::default()
            },
        )?;
        let follow_up_job = self.enqueue_formation_job(owner_id, &session_id, &[ev.id.clone()])?;
        self.db.with_conn(|conn| {
            conn.execute(
                "UPDATE world_clarifications
                 SET state='answered', answer_evidence_id=?3, answered_at=?4
                 WHERE owner_id=?1 AND clarification_id=?2",
                params![owner_id, clarification_id, ev.id, now],
            )?;
            Ok(())
        })?;
        Ok(json!({
            "clarificationId": clarification_id,
            "evidenceId": ev.id,
            "followUpJobId": follow_up_job,
            "state": "answered"
        }))
    }
}
