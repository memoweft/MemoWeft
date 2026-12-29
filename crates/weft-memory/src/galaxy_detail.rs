//! Instant `< 3ms` single-star detail hydration for 3D Galaxy (`world_cognitions`, `world_events`,
//! `memories`), enriched with real 5D associations and `epistemicOwner`.

use crate::world_maturity::CognitionMaturity;
use crate::world_types::EpistemicOwner;
use crate::{MemoryError, MemoryService};
use chrono::Utc;
use rusqlite::{params, OptionalExtension};
use serde_json::{json, Value};

impl MemoryService {
    /// Instant `< 3ms` single-star detail hydration for any clicked star in a 100K+ galaxy,
    /// enriched with real 5D associations (`hop1`/`hop2`) and `epistemicOwner`.
    pub fn get_galaxy_item_detail(
        &self,
        owner_id: &str,
        kind: &str,
        id: &str,
    ) -> Result<Option<Value>, MemoryError> {
        let now_ms = Utc::now().timestamp_millis();
        let assoc = self.get_star_associations(owner_id, kind, id, 9, 14).ok();
        let attach_assoc = |mut v: Value, default_owner: &str| -> Value {
            if let Some(obj) = v.as_object_mut() {
                if !obj.contains_key("epistemicOwner") {
                    obj.insert("epistemicOwner".into(), json!(default_owner));
                }
                if let Some(ref a) = assoc {
                    obj.insert("associations".into(), serde_json::to_value(a).unwrap_or_else(|_| json!(null)));
                    obj.insert("selfAnchored".into(), json!(a.self_anchored));
                }
            }
            v
        };

        // 1. World Cognition (with full evidence quotes & 4-tier maturity!)
        if kind == "cognition" || id.starts_with("cog-") {
            let found = self.db.with_conn(|conn| {
                let row = conn.query_row(
                    "SELECT id, target_kind, target_id, perspective_kind, speaker_kind, content, content_type, scope,
                            status, valid_at, invalid_at, formed_by, confidence, pinned, recall_count,
                            feedback_score, created_at, updated_at
                     FROM world_cognitions WHERE owner_id=?1 AND id=?2",
                    params![owner_id, id],
                    |r| Ok((
                        r.get::<_, String>(0)?, r.get::<_, String>(1)?, r.get::<_, String>(2)?,
                        r.get::<_, String>(3)?, r.get::<_, String>(4)?, r.get::<_, String>(5)?,
                        r.get::<_, String>(6)?, r.get::<_, String>(7)?, r.get::<_, String>(8)?,
                        r.get::<_, Option<String>>(9)?, r.get::<_, Option<String>>(10)?,
                        r.get::<_, String>(11)?, r.get::<_, f64>(12)?, r.get::<_, i64>(13)? != 0,
                        r.get::<_, i64>(14)?, r.get::<_, f64>(15)?, r.get::<_, String>(16)?,
                        r.get::<_, String>(17)?,
                    )),
                ).optional()?;
                let Some((cid, tk, tid, pk, sk, content, ct, scope, status, valid_at, inv_at, formed_by, conf, pinned, recall, fb, created_at, updated_at)) = row else {
                    return Ok(None);
                };
                let mut qstmt = conn.prepare(
                    "SELECT e.id, e.raw_content FROM world_item_evidence l
                     JOIN world_evidence e ON e.owner_id=l.owner_id AND e.id=l.evidence_id
                     WHERE l.owner_id=?1 AND l.item_id=?2 AND e.deleted_at IS NULL LIMIT 8",
                )?;
                let mut ev_ids = Vec::new();
                let mut ev_quotes = Vec::new();
                for (eid, raw) in qstmt.query_map(params![owner_id, cid], |r| Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?)))?.flatten() {
                    ev_ids.push(eid);
                    ev_quotes.push(raw);
                }
                let ep_owner = EpistemicOwner::from_cognition_fields(&tk, &pk, &sk, &ct);
                let occ_str = valid_at.as_deref().unwrap_or(&created_at);
                let mat = CognitionMaturity::classify_with_context(
                    &status, inv_at.as_deref(), &scope, Some(occ_str), ep_owner == EpistemicOwner::Agent,
                    ev_ids.len(), recall.max(0) as u32, conf, fb, now_ms,
                );
                Ok(Some(json!({
                    "id": cid, "worldCognitionId": cid, "kind": "cognition", "layer": "profile",
                    "targetKind": tk, "targetId": tid, "perspectiveKind": pk, "speakerKind": sk,
                    "epistemicOwner": ep_owner.as_str(),
                    "text": content, "contentType": ct, "scope": scope, "status": status,
                    "currentState": if inv_at.is_some() { "historical" } else { "current" },
                    "origin": formed_by, "confidence": conf, "pinned": pinned,
                    "recallCount": recall, "feedbackScore": fb, "maturity": mat,
                    "evidenceIds": ev_ids, "evidenceQuotes": ev_quotes, "evidenceCount": ev_ids.len(),
                    "userQuote": ev_quotes.first().cloned().unwrap_or_default(),
                    "occurredAt": valid_at.unwrap_or_else(|| created_at.clone()),
                    "createdAt": created_at, "updatedAt": updated_at,
                })))
            })?;
            if let Some(v) = found { return Ok(Some(attach_assoc(v, "user"))); }
        }

        // 2. World Event (共同经历)
        if kind == "event" || id.starts_with("evt-") || id.starts_with("wev-") {
            let found = self.db.with_conn(|conn| {
                let row = conn.query_row(
                    "SELECT id, event_type, content, occurred_at, formed_by, confidence, created_at, updated_at
                     FROM world_events WHERE owner_id=?1 AND id=?2",
                    params![owner_id, id],
                    |r| Ok((
                        r.get::<_, String>(0)?, r.get::<_, String>(1)?, r.get::<_, String>(2)?,
                        r.get::<_, Option<String>>(3)?, r.get::<_, String>(4)?, r.get::<_, f64>(5)?,
                        r.get::<_, String>(6)?, r.get::<_, String>(7)?,
                    )),
                ).optional()?;
                Ok(row.map(|(eid, ev_type, content, occ, formed_by, conf, created_at, updated_at)| json!({
                    "id": eid, "kind": "event", "layer": "episode", "domain": "共同经历",
                    "epistemicOwner": "shared",
                    "topic": if ev_type == "milestone" { "里程碑时刻" } else { "共同经历" },
                    "text": content, "userQuote": content, "origin": formed_by, "confidence": conf,
                    "occurredAt": occ.unwrap_or_else(|| created_at.clone()),
                    "createdAt": created_at, "updatedAt": updated_at, "agentNote": "共同经历沉淀",
                })))
            })?;
            if let Some(v) = found { return Ok(Some(attach_assoc(v, "shared"))); }
        }

        // 3. Durable Memory (`memories` table — exact kind or fallback scan by id)
        if let Some(item) = self.get_item(owner_id, kind, id, now_ms)? {
            let def_owner = match item.domain.as_str() {
                "共同经历" => "shared", "世界观与洞察" => "agent", "认知的世界" => "world", _ => "user",
            };
            return Ok(Some(attach_assoc(serde_json::to_value(item)?, def_owner)));
        }
        let fallback = self.db.with_conn(|conn| {
            conn.query_row(
                "SELECT * FROM memories WHERE owner_id=?1 AND id=?2 LIMIT 1",
                params![owner_id, id],
                |r| Self::row_to_memory(r, now_ms),
            ).optional().map_err(Into::into)
        })?;
        Ok(fallback.and_then(|it| {
            let def_owner = match it.domain.as_str() {
                "共同经历" => "shared", "世界观与洞察" => "agent", "认知的世界" => "world", _ => "user",
            };
            serde_json::to_value(it).ok().map(|v| attach_assoc(v, def_owner))
        }))
    }
}
