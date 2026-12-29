//! Layer 2 + Layer 3 Cognitive Evolution integration tests:
//! 1. Multi-evidence cluster discovery (>= 3 distinct durable evidences; skips <3 / transient / episodic).
//! 2. Fail-closed permission intersection (1 local-only evidence -> Local OK, Cloud 100% blocked).
//! 3. Zero-ghost-bias evidence & cognition retraction cascade (DB + FTS5 + semantic/memory vectors + recall).
//! 4. Maturity ladder + implicit feedback calibration (`Adopted`, `Refined`, `Rejected`) + evolution lineage.

use rusqlite::params;
use serde_json::json;
use weft_memory::world_reflection::{
    deterministic_fallback_reflection, parse_reflection_json, WORLD_REFLECTION_SYSTEM_PROMPT,
};
use weft_memory::{
    CognitionFeedbackInput, CognitionMaturity, FeedbackKind, MemoryService, ModelTier,
    RecordEvidenceInput, UpsertCognitionInput, WorldPermissions,
};
use weft_storage::WeftDb;

const OWNER: &str = "owner-cog-evo-test";

fn seed_ev_and_cog(
    svc: &MemoryService,
    raw: &str,
    cog_content: &str,
    scope: &str,
    perms: WorldPermissions,
    confidence: f64,
) -> (String, String) {
    let ev = svc
        .record_world_evidence(
            OWNER,
            RecordEvidenceInput {
                source_kind: "conversation".into(),
                raw_content: raw.into(),
                permissions: Some(perms),
                ..Default::default()
            },
        )
        .unwrap();
    let cid = svc
        .upsert_world_cognition(
            OWNER,
            UpsertCognitionInput {
                target_kind: Some("self".into()),
                target_id: Some("self".into()),
                content: cog_content.into(),
                content_type: Some("preference".into()),
                scope: Some(scope.into()),
                confidence: Some(confidence),
                evidence_ids: vec![ev.id.clone()],
                ..Default::default()
            },
        )
        .unwrap();
    (ev.id, cid)
}

#[test]
fn layer2_cluster_discovery_requires_three_durable_evidences_and_is_idempotent() {
    // English-only reflection system prompt contract
    assert!(WORLD_REFLECTION_SYSTEM_PROMPT.contains("STRICT RULES"));
    assert!(WORLD_REFLECTION_SYSTEM_PROMPT.contains("original language"));

    let db = WeftDb::open_in_memory().unwrap();
    let svc = MemoryService::new(db);

    // Only 2 durable evidences -> must NOT trigger
    let (ev1, _) = seed_ev_and_cog(&svc, "我写报告不喜欢加 emoji", "偏好无 emoji 的技术报告", "durable", WorldPermissions::standard(), 0.85);
    let (_ev2, _) = seed_ev_and_cog(&svc, "界面我喜欢纯白极简风", "偏好纯白极简界面排版", "durable", WorldPermissions::standard(), 0.85);
    assert!(svc.find_reflection_candidates(OWNER, ModelTier::Local).unwrap().is_empty());

    // Adding transient_state and episodic_exception must STILL NOT trigger!
    seed_ev_and_cog(&svc, "今天排版临时加个图标", "今天临时在文档加图标", "episodic_exception", WorldPermissions::standard(), 0.85);
    seed_ev_and_cog(&svc, "这周在改文档风格模板", "本周正在调整排版模板", "transient_state", WorldPermissions::standard(), 0.85);
    assert!(svc.find_reflection_candidates(OWNER, ModelTier::Local).unwrap().is_empty());

    // Adding a 3rd cognition backed ONLY by ev1 (still only 2 distinct evidences) -> must NOT trigger!
    svc.upsert_world_cognition(
        OWNER,
        UpsertCognitionInput {
            content: "文档排版要求克制少装饰".into(),
            content_type: Some("preference".into()),
            scope: Some("durable".into()),
            evidence_ids: vec![ev1],
            ..Default::default()
        },
    ).unwrap();
    assert!(svc.find_reflection_candidates(OWNER, ModelTier::Local).unwrap().is_empty());

    // Adding a 3rd DISTINCT durable evidence -> cluster triggers!
    let (_ev3, _) = seed_ev_and_cog(&svc, "所有技术文档排版尽量克制清爽", "技术文档排版偏好克制清爽风格", "durable", WorldPermissions::standard(), 0.85);
    let clusters = svc.find_reflection_candidates(OWNER, ModelTier::Local).unwrap();
    assert_eq!(clusters.len(), 1);
    assert_eq!(clusters[0].evidence_ids.len(), 3);
    assert!(clusters[0].permissions.allow_cloud_read);

    // Coincidental `{"synthesize": false}` writes nothing
    let noop = parse_reflection_json(r#"{"synthesize": false}"#).unwrap();
    assert!(svc.apply_reflection_result(OWNER, &clusters[0], &noop).unwrap().is_none());

    // Prepare English prompt + synthesize valid principle
    let prep = svc.prepare_reflection_prompt(OWNER, &clusters[0], ModelTier::Local).unwrap().unwrap();
    assert!(prep.user_prompt_json.contains("evidence_quotes"));
    let parsed = parse_reflection_json(&json!({
        "synthesize": true,
        "principle": "用户长期坚持克制极简、无多余装饰与 emoji 的界面与文档审美原则",
        "rationale": "Three independent evidences confirm minimalist formatting preference.",
        "confidence": 0.90,
        "supporting_evidence_ids": clusters[0].evidence_ids,
    }).to_string()).unwrap();
    let pid = svc.apply_reflection_result(OWNER, &clusters[0], &parsed).unwrap().unwrap();
    assert!(pid.starts_with("cog-"));

    // Idempotency: active principle already covers exact 3-evidence set -> no duplicate candidate!
    assert!(svc.find_reflection_candidates(OWNER, ModelTier::Local).unwrap().is_empty());

    // Recall prompt surfaces `[Established Principle]`
    let lines = svc.recall_prompt_lines_with_tier(OWNER, "界面 排版 审美", 12, ModelTier::Local).unwrap();
    assert!(lines.iter().any(|l| l.contains("[Established Principle]") && l.contains("克制极简")), "got: {lines:?}");
}

#[test]
fn layer2_fail_closed_permission_intersection_blocks_cloud_when_one_evidence_is_local_only() {
    let db = WeftDb::open_in_memory().unwrap();
    let svc = MemoryService::new(db);

    // 2 cloud-allowed + 1 local-only (`allow_cloud_read = false`)
    seed_ev_and_cog(&svc, "我平时用 Rust 写桌面工具", "偏好用 Rust 构建桌面工具", "durable", WorldPermissions::standard(), 0.85);
    seed_ev_and_cog(&svc, "内网核心工具链坚持用 Rust 单二进制部署", "私有项目工具链优先 Rust 单二进制", "durable", WorldPermissions::local_only(), 0.85);
    seed_ev_and_cog(&svc, "我更信任 Rust 静态类型检查", "偏好 Rust 静态类型安全架构", "durable", WorldPermissions::standard(), 0.85);

    // Cloud tier MUST NOT even see this cluster for compilation!
    assert!(svc.find_reflection_candidates(OWNER, ModelTier::Cloud).unwrap().is_empty());

    // Local tier discovers cluster with intersected `allow_cloud_read == false`
    let clusters = svc.find_reflection_candidates(OWNER, ModelTier::Local).unwrap();
    assert_eq!(clusters.len(), 1);
    assert!(clusters[0].permissions.allow_local_read);
    assert!(clusters[0].permissions.allow_inference);
    assert!(!clusters[0].permissions.allow_cloud_read);

    // `prepare_reflection_prompt` on Cloud MUST fail closed!
    assert!(svc.prepare_reflection_prompt(OWNER, &clusters[0], ModelTier::Cloud).unwrap().is_none());
    assert!(svc.prepare_reflection_prompt(OWNER, &clusters[0], ModelTier::Local).unwrap().is_some());

    let out = deterministic_fallback_reflection(&clusters[0]);
    let pid = svc.apply_reflection_result(OWNER, &clusters[0], &out).unwrap().unwrap();

    // Visible on Local, 100% BLOCKED on Cloud!
    let local_wb = svc.query_visible_world_bundle(OWNER, "", ModelTier::Local, 20).unwrap();
    assert!(local_wb.current_cognitions.iter().any(|c| c.id == pid && c.content_type == "higher_order_principle"));
    let cloud_wb = svc.query_visible_world_bundle(OWNER, "", ModelTier::Cloud, 20).unwrap();
    assert!(!cloud_wb.current_cognitions.iter().any(|c| c.id == pid), "local-only derived principle leaked to Cloud!");
    let cloud_lines = svc.recall_prompt_lines_with_tier(OWNER, "Rust 架构", 20, ModelTier::Cloud).unwrap();
    assert!(!cloud_lines.iter().any(|l| l.contains("Consistent pattern")), "cloud prompt lines leaked principle: {cloud_lines:?}");
    assert!(svc.get_cognition_evolution(OWNER, &pid, ModelTier::Cloud).is_err());

    // Evidence with `allow_inference = false` skips cluster even on Local!
    let db2 = WeftDb::open_in_memory().unwrap();
    let svc2 = MemoryService::new(db2);
    seed_ev_and_cog(&svc2, "偏好冷萃拿铁", "常喝冷萃拿铁", "durable", WorldPermissions::standard(), 0.85);
    seed_ev_and_cog(&svc2, "午后习惯喝手冲美式", "午后喝手冲美式咖啡", "durable", WorldPermissions::observed_health(true), 0.85);
    seed_ev_and_cog(&svc2, "周末也常喝无糖美式", "周末偏爱无糖美式咖啡", "durable", WorldPermissions::standard(), 0.85);
    assert!(svc2.find_reflection_candidates(OWNER, ModelTier::Local).unwrap().is_empty());
}

#[test]
fn zero_ghost_bias_evidence_and_cognition_retraction_immediately_purges_principles() {
    let db = WeftDb::open_in_memory().unwrap();
    let svc = MemoryService::new(db.clone());

    let (ev1, _c1) = seed_ev_and_cog(&svc, "写文档禁止使用 emoji", "文档写作避免使用 emoji", "durable", WorldPermissions::standard(), 0.86);
    let (_ev2, _c2) = seed_ev_and_cog(&svc, "界面偏好纯白克制审美", "界面审美偏好纯白克制", "durable", WorldPermissions::standard(), 0.86);
    let (_ev3, _c3) = seed_ev_and_cog(&svc, "技术排版力求简洁清晰", "技术排版偏好简洁风格", "durable", WorldPermissions::standard(), 0.86);

    let clusters = svc.find_reflection_candidates(OWNER, ModelTier::Local).unwrap();
    let pid = svc.apply_reflection_result(OWNER, &clusters[0], &deterministic_fallback_reflection(&clusters[0])).unwrap().unwrap();

    // Seed a semantic_vectors row for the principle to prove vector cleanup too
    db.with_conn(|c| {
        weft_memory::semantic_index::ensure_semantic_vectors_table(c)?;
        c.execute(
            "INSERT INTO semantic_vectors (owner_id, kind, id, model_id, dim, content_hash, vec_blob, updated_at)
             VALUES (?1,'world_cognition',?2,'test-onnx',4,'h1',X'0000803F000000000000000000000000','2026-12-24T00:00:00Z')",
            params![OWNER, pid],
        )?;
        Ok(())
    }).unwrap();

    // Forget ONLY 1 of the 3 source evidences (2 evidences remain valid, yet principle MUST be retracted!)
    let rcpt = svc.forget(OWNER, "evidence", &ev1, "req-ev1-retract", &json!({})).unwrap();
    assert_eq!(rcpt["state"], "applied");

    // Verify DB row status='retracted', invalid_at IS NOT NULL, transition_reason='source_evidence_retracted'
    let (status, inv, reason, fts_n, sem_n, memv_n): (String, Option<String>, Option<String>, i64, i64, i64) = db.with_conn(|c| {
        let (st, iv, rsn): (String, Option<String>, Option<String>) = c.query_row(
            "SELECT status, invalid_at, transition_reason FROM world_cognitions WHERE owner_id=?1 AND id=?2",
            params![OWNER, pid], |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)),
        )?;
        let fts: i64 = c.query_row("SELECT COUNT(*) FROM world_cognitions_fts WHERE owner_id=?1 AND id=?2", params![OWNER, pid], |r| r.get(0))?;
        let sem: i64 = c.query_row("SELECT COUNT(*) FROM semantic_vectors WHERE owner_id=?1 AND kind='world_cognition' AND id=?2", params![OWNER, pid], |r| r.get(0))?;
        let mv: i64 = c.query_row("SELECT COUNT(*) FROM memory_vectors WHERE owner_id=?1 AND kind='world_cognition' AND id=?2", params![OWNER, pid], |r| r.get(0))?;
        Ok((st, iv, rsn, fts, sem, mv))
    }).unwrap();
    assert_eq!(status, "retracted");
    assert!(inv.is_some());
    assert_eq!(reason.as_deref(), Some("source_evidence_retracted"));
    assert_eq!(fts_n, 0, "FTS5 row must be purged");
    assert_eq!(sem_n, 0, "semantic_vectors row must be purged");
    assert_eq!(memv_n, 0, "memory_vectors row must be purged");

    let wb = svc.query_visible_world_bundle(OWNER, "", ModelTier::Local, 30).unwrap();
    assert!(!wb.current_cognitions.iter().any(|c| c.id == pid));
    assert!(!wb.historical_cognitions.iter().any(|c| c.id == pid));

    // Also verify retracting a supporting COGNITION directly cascades to a new principle!
    let (_e4, c4) = seed_ev_and_cog(&svc, "我常用 Rust 写底层服务", "底层服务偏好 Rust 架构", "durable", WorldPermissions::standard(), 0.85);
    let (_e5, _c5) = seed_ev_and_cog(&svc, "工具脚本逐步迁移到 Rust", "脚本迁移到 Rust 技术栈", "durable", WorldPermissions::standard(), 0.85);
    let (_e6, _c6) = seed_ev_and_cog(&svc, "偏好纯 Rust 单进程代码库", "代码库坚持纯 Rust 架构", "durable", WorldPermissions::standard(), 0.85);
    let cl2 = svc.find_reflection_candidates(OWNER, ModelTier::Local).unwrap();
    assert_eq!(cl2.len(), 1);
    let pid2 = svc.apply_reflection_result(OWNER, &cl2[0], &deterministic_fallback_reflection(&cl2[0])).unwrap().unwrap();
    svc.forget_by_id_deep(OWNER, "cognition", &c4).unwrap();
    let st2: String = db.with_conn(|c| Ok(c.query_row("SELECT status FROM world_cognitions WHERE owner_id=?1 AND id=?2", params![OWNER, pid2], |r| r.get(0))?)).unwrap();
    assert_eq!(st2, "retracted", "forgetting a supporting cognition must also cascade-retract principle");
}

#[test]
fn layer3_maturity_ladder_feedback_calibration_and_evolution_chain() {
    let db = WeftDb::open_in_memory().unwrap();
    let svc = MemoryService::new(db);

    // 1. Start with Tentative cognition (conf=0.55, 1 evidence, 0 recalls)
    let (_ev, cog_id) = seed_ev_and_cog(&svc, "我可能更喜欢早上处理深度任务", "偏好在早晨处理深度专注任务", "durable", WorldPermissions::standard(), 0.55);
    let wb0 = svc.query_visible_world_bundle(OWNER, "早晨 深度", ModelTier::Local, 10).unwrap();
    assert_eq!(wb0.current_cognitions[0].maturity, CognitionMaturity::Tentative);
    let lines0 = svc.recall_prompt_lines_with_tier(OWNER, "早晨 深度", 10, ModelTier::Local).unwrap();
    assert!(lines0.iter().any(|l| l.contains("[Tentative Observation]")), "got: {lines0:?}");

    // 2. Adopted feedback advances Tentative -> Observed -> Established
    let f1 = svc.record_cognition_feedback(OWNER, &cog_id, CognitionFeedbackInput { kind: FeedbackKind::Adopted, refined_content: None, note: None }).unwrap();
    assert_eq!(f1.maturity, CognitionMaturity::Observed);
    let _f2 = svc.record_cognition_feedback(OWNER, &cog_id, CognitionFeedbackInput { kind: FeedbackKind::Adopted, refined_content: None, note: None }).unwrap();
    let f3 = svc.record_cognition_feedback(OWNER, &cog_id, CognitionFeedbackInput { kind: FeedbackKind::Adopted, refined_content: None, note: None }).unwrap();
    assert_eq!(f3.maturity, CognitionMaturity::Established);
    assert!(f3.confidence <= 0.98 && f3.confidence >= 0.85);

    // 3. Refined feedback narrows boundary and logs `transition_kind = 'refine'`
    let f_ref = svc.record_cognition_feedback(OWNER, &cog_id, CognitionFeedbackInput {
        kind: FeedbackKind::Refined,
        refined_content: Some("仅工作日早晨偏好处理深度编码任务，周末保持弹性".into()),
        note: Some("narrowed_to_weekdays".into()),
    }).unwrap();
    let refined_id = f_ref.replacement_cognition_id.clone().unwrap();
    assert_eq!(f_ref.maturity, CognitionMaturity::Established);

    // Evolution lookup returns full transition chain + supporting evidence quote
    let evo = svc.get_cognition_evolution(OWNER, &refined_id, ModelTier::Local).unwrap();
    assert_eq!(evo.maturity, CognitionMaturity::Established);
    assert_eq!(evo.supporting_evidences.len(), 1);
    assert!(evo.transitions.iter().any(|t| t.transition_kind == "refine" && t.prior_item_id == cog_id && t.replacement_item_id.as_deref() == Some(refined_id.as_str())));

    // 4. Rejected feedback gently demotes below Established, and repeated rejections auto-retract (< 0.25)
    let r1 = svc.record_cognition_feedback(OWNER, &refined_id, CognitionFeedbackInput { kind: FeedbackKind::Rejected, refined_content: None, note: Some("wrong_assumption".into()) }).unwrap();
    assert_ne!(r1.maturity, CognitionMaturity::Established);
    assert!(!r1.retracted);
    let _r2 = svc.record_cognition_feedback(OWNER, &refined_id, CognitionFeedbackInput { kind: FeedbackKind::Rejected, refined_content: None, note: None }).unwrap();
    let _r3 = svc.record_cognition_feedback(OWNER, &refined_id, CognitionFeedbackInput { kind: FeedbackKind::Rejected, refined_content: None, note: None }).unwrap();
    let r4 = svc.record_cognition_feedback(OWNER, &refined_id, CognitionFeedbackInput { kind: FeedbackKind::Rejected, refined_content: None, note: None }).unwrap();
    assert!(r4.retracted, "repeated rejections dropping confidence < 0.25 must retract");
    assert_eq!(r4.maturity, CognitionMaturity::Historical);
    assert_eq!(r4.status, "retracted");
}
