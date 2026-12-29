//! Ebbinghaus recall-stability reinforcement and Hebbian co-recall graph strengthening.

use crate::{MemoryError, MemoryService};
use chrono::Utc;
use rusqlite::params;

impl MemoryService {
    /// Reinforce genuinely recalled memories & cognitions (Ebbinghaus stability + Hebbian co-recall).
    pub(crate) fn reinforce_recalled_items(
        &self,
        owner_id: &str,
        mem_keys: &[(String, String)],
        cog_ids: &[String],
    ) -> Result<(), MemoryError> {
        if mem_keys.is_empty() && cog_ids.is_empty() {
            return Ok(());
        }
        let now = Utc::now().to_rfc3339();
        let now_ms = Utc::now().timestamp_millis();
        self.db.with_conn(|conn| {
            for (kind, id) in mem_keys {
                if let Ok(Some(item)) = conn
                    .query_row(
                        "SELECT * FROM memories WHERE owner_id=?1 AND kind=?2 AND id=?3",
                        params![owner_id, kind, id],
                        |r| Self::row_to_memory(r, now_ms),
                    )
                    .map(Some)
                    .or_else(|_| Ok::<_, rusqlite::Error>(None))
                {
                    let next_count = item.recall_count.saturating_add(1);
                    let next_stab = weft_core::reinforced_stability_days(
                        item.stability_days,
                        next_count,
                        item.layer,
                        &item.origin,
                    );
                    let _ = conn.execute(
                        "UPDATE memories SET recall_count=?4, stability_days=?5, last_accessed_at=?6 WHERE owner_id=?1 AND kind=?2 AND id=?3",
                        params![owner_id, kind, id, next_count as i64, next_stab, now],
                    );
                }
            }
            for cid in cog_ids {
                let _ = conn.execute(
                    "UPDATE world_cognitions SET recall_count=recall_count+1, last_accessed_at=?3 WHERE owner_id=?1 AND id=?2",
                    params![owner_id, cid, now],
                );
            }
            Ok(())
        })?;
        let mut co_keys: Vec<(String, String)> = Vec::with_capacity(mem_keys.len() + cog_ids.len());
        for (k, id) in mem_keys {
            co_keys.push((k.clone(), id.clone()));
        }
        for cid in cog_ids {
            co_keys.push(("cognition".to_string(), cid.clone()));
        }
        if co_keys.len() >= 2 {
            let _ = self.record_co_recall(owner_id, &co_keys);
        }
        Ok(())
    }
}
