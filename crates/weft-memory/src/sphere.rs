use chrono::Utc;
use rusqlite::{params, OptionalExtension};
use weft_core::crypto::sha256_hex;
use weft_core::{
    assess_memory_quality, build_memory_links, compute_companion_stats, contains_secret_material,
    derive_star_title, is_secret_memory_text, mask_secret_text, normalize_portrait_bullets,
    truncate_chars, MemoryItem, MemoryLayer, MemoryPortrait, MemorySphereResponse, RetentionStage,
};

use crate::{MemoryError, MemoryService, TRUNCATED_YEAR_RE};

impl MemoryService {
    pub fn get_portrait(&self, owner_id: &str) -> Result<Option<MemoryPortrait>, MemoryError> {
        self.db
            .with_conn(|conn| {
                conn.query_row(
                    "SELECT bullets_json, updated_at, manual, fingerprint FROM portraits WHERE owner_id = ?1",
                    params![owner_id],
                    |r| {
                        let bullets_json: String = r.get(0)?;
                        Ok(MemoryPortrait {
                            bullets: serde_json::from_str(&bullets_json).unwrap_or_default(),
                            updated_at: r.get(1)?,
                            manual: r.get::<_, i64>(2)? != 0,
                            fingerprint: r.get(3)?,
                            source_count: 0,
                        })
                    },
                )
                .optional()
                .map_err(Into::into)
            })
            .map_err(Into::into)
    }

    pub fn save_portrait(
        &self,
        owner_id: &str,
        bullets: &[String],
        manual: bool,
        fingerprint: Option<String>,
    ) -> Result<MemoryPortrait, MemoryError> {
        let clean = normalize_portrait_bullets(bullets);
        let now_iso = Utc::now().to_rfc3339();
        let json = serde_json::to_string(&clean)?;
        self.db.with_conn(|conn| {
            conn.execute(
                "INSERT OR REPLACE INTO portraits (owner_id, bullets_json, updated_at, manual, fingerprint) VALUES (?1, ?2, ?3, ?4, ?5)",
                params![owner_id, json, now_iso, i32::from(manual), fingerprint],
            )?;
            Ok(())
        })?;
        Ok(MemoryPortrait {
            bullets: clean,
            updated_at: Some(now_iso),
            manual,
            fingerprint,
            source_count: 0,
        })
    }

    pub fn generate_portrait(
        &self,
        owner_id: &str,
        force: bool,
    ) -> Result<MemoryPortrait, MemoryError> {
        let now_ms = Utc::now().timestamp_millis();
        let all = self.list_durable_items(owner_id, 400, now_ms)?;
        let eligible: Vec<&MemoryItem> = all
            .iter()
            .filter(|it| {
                it.current_state == "current"
                    && it.allow_local_read
                    && !it.expired
                    && !it.muted
                    && it.retention_stage != RetentionStage::Dormant
                    && it.confidence >= 0.55
                    && it.layer == MemoryLayer::Profile
                    && !it.secret
                    && !is_secret_memory_text(&it.text)
                    && !contains_secret_material(&it.text)
                    && (it.pinned || !assess_memory_quality(&it.text, it.layer, it.pinned).suspect)
            })
            .collect();

        let fp_input = eligible
            .iter()
            .map(|i| format!("{}:{}:{}:{}", i.kind, i.id, i.version, i.text))
            .collect::<Vec<_>>()
            .join("\n");
        let fp = sha256_hex(fp_input.as_bytes())[..16].to_string();

        if let Some(existing) = self.get_portrait(owner_id)? {
            let has_truncated_year = !existing.manual
                && existing
                    .bullets
                    .iter()
                    .any(|b| TRUNCATED_YEAR_RE.is_match(b.trim()));
            if !force
                && (existing.manual
                    || (existing.fingerprint.as_deref() == Some(fp.as_str())
                        && !has_truncated_year))
            {
                return Ok(MemoryPortrait {
                    source_count: eligible.len(),
                    ..existing
                });
            }
        }

        if eligible.is_empty() {
            return Ok(MemoryPortrait::default());
        }

        let mut bullets: Vec<String> = Vec::new();
        for it in &eligible {
            let cand = truncate_chars(it.text.trim(), 110);
            if !bullets.iter().any(|b| portrait_near_dup(b, &cand)) {
                bullets.push(cand);
                if bullets.len() >= 6 { break; }
            }
        }
        if bullets.len() < 6 {
            if let Ok(wb) = self.query_visible_world_bundle(owner_id, "", crate::ModelTier::Local, 12) {
                for cog in wb.current_cognitions {
                    if cog.scope == "durable" && cog.confidence >= 0.65 && !is_secret_memory_text(&cog.content) {
                        let cand = truncate_chars(cog.content.trim(), 110);
                        if !bullets.iter().any(|b| portrait_near_dup(b, &cand)) {
                            bullets.push(cand);
                            if bullets.len() >= 6 { break; }
                        }
                    }
                }
            }
        }
        let mut saved = self.save_portrait(owner_id, &bullets, false, Some(fp))?;
        saved.source_count = eligible.len();
        Ok(saved)
    }

    pub fn build_sphere(
        &self,
        owner_id: &str,
        limit: usize,
        include_episodes: bool,
    ) -> Result<MemorySphereResponse, MemoryError> {
        let now_ms = Utc::now().timestamp_millis();
        let mut items: Vec<MemoryItem> = self
            .list_durable_items(owner_id, limit, now_ms)?
            .into_iter()
            .filter(|it| it.allow_local_read)
            .collect();
        let link_map = build_memory_links(&items);
        for item in &mut items {
            if let Some(links) = link_map.get(&item.composite_key()) {
                item.links = links.clone();
            }
        }
        let episodes = if include_episodes {
            self.list_episodes(owner_id, 120)?
        } else {
            Vec::new()
        };
        let stats = compute_companion_stats(&items, now_ms);
        let portrait = Some(self.generate_portrait(owner_id, false)?);
        let consolidation = self.get_consolidation_state(owner_id)?;
        let cleanup_queue = self.list_cleanup_queue(owner_id)?;
        let world_revision = self.world_revision(owner_id).unwrap_or(1);
        let relation_links = self
            .build_sphere_relation_links(owner_id, crate::ModelTier::Local)
            .unwrap_or_default();
        let world_summary = self
            .db
            .with_conn(|conn| {
                let count = |table: &str, extra: &str| -> i64 {
                    conn.query_row(
                        &format!("SELECT COUNT(*) FROM {table} WHERE owner_id=?1 {extra}"),
                        params![owner_id],
                        |r| r.get(0),
                    )
                    .unwrap_or(0)
                };
                Ok(serde_json::json!({
                    "entities": count("world_entities", "AND invalid_at IS NULL"),
                    "relationships": count("world_relationships", "AND invalid_at IS NULL"),
                    "events": count("world_events", "AND invalid_at IS NULL"),
                    "cognitions": count("world_cognitions", "AND invalid_at IS NULL"),
                    "evidences": count("world_evidence", "AND deleted_at IS NULL AND allow_local_read=1"),
                    "commitments": count("world_commitments", "AND status='active'"),
                }))
            })
            .ok();
        Ok(MemorySphereResponse {
            items,
            episodes,
            world_revision,
            stats,
            portrait,
            consolidation,
            cleanup_queue,
            relation_links,
            world_summary,
        })
    }

    pub fn export_markdown(&self, owner_id: &str) -> Result<String, MemoryError> {
        let sphere = self.build_sphere(owner_id, 50_000, false)?;
        let episodes = self.list_episodes(owner_id, 50_000)?;
        let mut md = String::from("# M-Weft 记忆导出\n\n");
        if let Some(p) = &sphere.portrait {
            if !p.bullets.is_empty() {
                md.push_str("## 个人画像\n\n");
                for b in &p.bullets {
                    md.push_str(&format!("- {}\n", mask_secret_text(b).text));
                }
                md.push('\n');
            }
        }
        md.push_str("## 长期记忆\n\n");
        for it in sphere.items.iter().filter(|it| it.allow_local_read) {
            md.push_str(&format!(
                "- **[{} · {}]** {}\n",
                it.domain,
                derive_star_title(&it.text, &it.topic, it.secret),
                mask_secret_text(&it.text).text
            ));
        }
        if !episodes.is_empty() {
            md.push_str("\n## 对话时间线\n\n");
            for ep in &episodes {
                md.push_str(&format!("- `{}` {}\n", ep.occurred_at, ep.user_quote));
            }
        }
        if let Ok(world) = self.query_visible_world_bundle(owner_id, "", crate::ModelTier::Local, 200) {
            if !world.current_cognitions.is_empty() || !world.relationships.is_empty() || !world.events.is_empty() {
                md.push_str("\n## 个人世界（World）\n\n");
                for r in &world.relationships {
                    md.push_str(&format!("- **[关系 · {}]** {} ({} -> {})\n", r.relation_type, mask_secret_text(&r.content).text, r.source_name, r.target_name));
                }
                for c in &world.current_cognitions {
                    let src = c.evidence_quotes.first().map(|q| format!("（依据：{}）", mask_secret_text(q).text)).unwrap_or_default();
                    md.push_str(&format!("- **[认知 · {}]** {}{}\n", c.content_type, mask_secret_text(&c.content).text, src));
                }
                for c in &world.historical_cognitions {
                    md.push_str(&format!("- **[历史 · {}]** {}\n", c.status, mask_secret_text(&c.content).text));
                }
                for e in &world.events {
                    md.push_str(&format!("- **[事件 · {}]** {}\n", e.event_type, mask_secret_text(&e.content).text));
                }
            }
        }
        Ok(md)
    }
}

fn portrait_near_dup(a: &str, b: &str) -> bool {
    let strip = |s: &str| -> String {
        let mut t = crate::SIM_CLEAN_RE.replace_all(&s.trim().to_lowercase(), "").into_owned();
        for w in ["用户", "我", "平时", "通常", "习惯", "统一", "一律", "使用", "时", "用", "偏好", "喜欢"] {
            t = t.replace(w, "");
        }
        t
    };
    let ac = strip(a);
    let bc = strip(b);
    if ac.is_empty() || bc.is_empty() { return false; }
    if ac == bc || ac.contains(&bc) || bc.contains(&ac) { return true; }
    let ag: std::collections::HashSet<String> = ac.chars().collect::<Vec<_>>().windows(2).map(|w| w.iter().collect()).collect();
    let bg: std::collections::HashSet<String> = bc.chars().collect::<Vec<_>>().windows(2).map(|w| w.iter().collect()).collect();
    let inter = ag.intersection(&bg).count();
    let min_len = ag.len().min(bg.len());
    min_len > 0 && (inter as f64 / min_len as f64) >= 0.60
}
