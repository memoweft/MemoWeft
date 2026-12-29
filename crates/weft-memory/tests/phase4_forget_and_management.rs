//! Phase 4 regression tests:
//! 1. Exact Phase 6 collateral-damage sample (`大麦茶` + `织星计划-V9`) + Xiao Lan entity safety
//! 2. >200 active suppressions (proves `LIMIT 200` removal)
//! 3. Four distinct forget/edit actions, stale `expectedWorldRevision` conflict, cleanup failure retry,
//!    portrait deduplication, and traceable World export.

use serde_json::json;
use std::path::PathBuf;
use uuid::Uuid;
use weft_memory::{
    AddManualInput, MemoryError, MemoryService, ModelTier, RecordEpisodeInput,
    RecordEvidenceInput, UpsertCognitionInput, UpsertEntityInput, UpsertRelationshipInput,
    WorldPermissions,
};
use weft_storage::WeftDb;

const OWNER: &str = "owner-phase4-test";

fn new_mem() -> (PathBuf, WeftDb, MemoryService) {
    let dir = std::env::temp_dir().join(format!("mweft-phase4-{}", Uuid::new_v4().simple()));
    std::fs::create_dir_all(&dir).unwrap();
    let db = WeftDb::open(dir.join("mweft.db")).unwrap();
    let svc = MemoryService::new(db.clone());
    (dir, db, svc)
}

#[test]
fn phase6_collateral_damage_regression_and_xiao_lan_entity_safety() {
    let (dir, _db, svc) = new_mem();

    // Seed exact Phase 6 scenario: standalone project + mixed drink/project + pure drink
    let proj = svc.add_manual(OWNER, AddManualInput {
        text: "用户手头主力研究项目代号叫「织星计划-V9」".into(),
        topic: Some("项目信息".into()),
        explicit: Some(true), ..Default::default()
    }).unwrap();
    let mixed = svc.add_manual(OWNER, AddManualInput {
        text: "我平时最常喝的饮品是无糖大麦茶，手头主力研究项目代号叫「织星计划-V9」".into(),
        explicit: Some(false), ..Default::default()
    }).unwrap();
    let pure_tea = svc.add_manual(OWNER, AddManualInput {
        text: "用户平时最常喝的饮品是无糖大麦茶".into(),
        explicit: Some(true), ..Default::default()
    }).unwrap();
    let _ep = svc.record_episode(OWNER, RecordEpisodeInput {
        session_id: "sess-mix".into(),
        user_text: "我平时最常喝的饮品是无糖大麦茶，手头主力研究项目代号叫「织星计划-V9」".into(),
        ..Default::default()
    }).unwrap();

    // Seed Xiao Lan World graph (entity + relationships + cognitions + raw evidence)
    let ev1 = svc.record_world_evidence(OWNER, RecordEvidenceInput {
        source_kind: "user_message".into(),
        origin_id: Some("turn:s1:1".into()),
        session_id: Some("s1".into()),
        raw_content: "我姐小岚在成都开花店，她喝拿铁，我只喝茶。".into(),
        permissions: Some(WorldPermissions::standard()), ..Default::default()
    }).unwrap();
    let xl = svc.upsert_world_entity(OWNER, UpsertEntityInput {
        kind: "person".into(), canonical_name: "小岚".into(),
        disambiguator: Some("用户的姐姐".into()), evidence_ids: vec![ev1.id.clone()], ..Default::default()
    }).unwrap();
    let cd = svc.upsert_world_entity(OWNER, UpsertEntityInput {
        kind: "place".into(), canonical_name: "成都".into(),
        evidence_ids: vec![ev1.id.clone()], ..Default::default()
    }).unwrap();
    let _rel = svc.upsert_world_relationship(OWNER, UpsertRelationshipInput {
        source_entity_id: xl.id.clone(), target_entity_id: cd.id.clone(),
        relation_type: "located_in".into(), content: "小岚在成都开花店".into(),
        evidence_ids: vec![ev1.id.clone()], ..Default::default()
    }).unwrap();
    let _cog_sis = svc.upsert_world_cognition(OWNER, UpsertCognitionInput {
        target_kind: Some("entity".into()), target_id: Some(xl.id.clone()),
        content: "小岚是用户的姐姐".into(), content_type: Some("fact".into()),
        evidence_ids: vec![ev1.id.clone()], ..Default::default()
    }).unwrap();
    let _cog_latte = svc.upsert_world_cognition(OWNER, UpsertCognitionInput {
        target_kind: Some("entity".into()), target_id: Some(xl.id.clone()),
        content: "小岚喝拿铁".into(), content_type: Some("preference".into()),
        evidence_ids: vec![ev1.id.clone()], ..Default::default()
    }).unwrap();
    let _cog_tea = svc.upsert_world_cognition(OWNER, UpsertCognitionInput {
        target_kind: Some("entity".into()), target_id: Some("self".into()),
        content: "用户只喝茶".into(), content_type: Some("preference".into()),
        evidence_ids: vec![ev1.id.clone()], ..Default::default()
    }).unwrap();

    // 1. Delete mixed memory + pure barley tea BY ID (exact Phase 6 sequence!)
    svc.forget_by_id_deep(OWNER, "manual", &pure_tea.id).unwrap();
    svc.forget_by_id_deep(OWNER, "manual", &mixed.id).unwrap();

    // ZERO collateral damage: `织星计划-V9` MUST still be searchable immediately BEFORE any re-save!
    let proj_hits = svc.search_memories(OWNER, "织星计划-V9", 20).unwrap();
    assert_eq!(proj_hits.len(), 1, "standalone project must survive without collateral suppression");
    assert_eq!(proj_hits[0].id, proj.id);
    assert!(svc.search_memories(OWNER, "大麦茶", 20).unwrap().is_empty(), "大麦茶 must be gone");
    let sup_terms = svc.active_suppression_terms(OWNER).unwrap();
    assert!(
        !sup_terms.iter().any(|t| t.contains("织星计划")),
        "surviving project codename must NEVER enter suppression terms: {sup_terms:?}"
    );

    // Exact duplicate add_manual returns existing row (no duplicate copies!)
    let dup = svc.add_manual(OWNER, AddManualInput {
        text: "用户手头主力研究项目代号叫「织星计划-V9」".into(),
        explicit: Some(true), ..Default::default()
    }).unwrap();
    assert_eq!(dup.id, proj.id, "duplicate manual save must deduplicate cleanly");

    // 2. Forget ONLY Xiao Lan's drink ("小岚喝拿铁")
    let rep = svc.forget_by_query(OWNER, "只忘掉小岚喝拿铁，其他保留").unwrap();
    assert!(rep.retracted_world_items >= 1, "World cognition 小岚喝拿铁 must be retracted");
    let sup_after = svc.active_suppression_terms(OWNER).unwrap();
    assert!(!sup_after.iter().any(|t| t == "小岚"), "entity name 小岚 must NEVER be globally suppressed: {sup_after:?}");

    let wb = svc.query_visible_world_bundle(OWNER, "", ModelTier::Local, 50).unwrap();
    assert!(!wb.current_cognitions.iter().any(|c| c.content.contains("拿铁")), "拿铁 must be absent from current cognitions");
    assert!(!wb.historical_cognitions.iter().any(|c| c.content.contains("拿铁")), "retracted 拿铁 must NOT leak into historical cognitions");
    assert!(!wb.evidence_quotes.iter().any(|e| e.raw_content.contains("拿铁")), "retained evidence quotes must redact 拿铁 in recall");
    assert!(wb.current_cognitions.iter().any(|c| c.content.contains("用户只喝茶")), "user tea preference must survive");
    assert!(wb.current_cognitions.iter().any(|c| c.content.contains("姐姐")), "sister fact must survive");
    assert!(wb.relationships.iter().any(|r| r.content.contains("成都")), "shop relationship must survive");
    let _ = std::fs::remove_dir_all(dir);
}

#[test]
fn more_than_200_active_suppressions_preserve_earliest_tombstone() {
    let (dir, _db, svc) = new_mem();
    svc.forget_by_query(OWNER, "忘掉我的暗号极光星辰000").unwrap();
    for i in 1..225 {
        svc.forget_by_query(OWNER, &format!("忘掉临时标签批次项{i:04}")).unwrap();
    }
    let terms = svc.active_suppression_terms(OWNER).unwrap();
    assert!(terms.len() >= 225, "must load >200 active suppressions without LIMIT 200, got {}", terms.len());
    assert!(
        svc.is_suppressed_text(OWNER, "我的暗号极光星辰000 还在").unwrap(),
        "earliest suppression #0 MUST still be enforced after 225 active suppressions"
    );
    let distilled = svc.distill_from_turn(OWNER, "sess-225", "我平时习惯用暗号极光星辰000").unwrap();
    assert!(distilled.is_empty(), "implicit distill must not resurrect suppression #0");
    let _ = std::fs::remove_dir_all(dir);
}

#[test]
fn four_actions_stale_revision_conflict_cleanup_retry_portrait_dedup_and_world_export() {
    let (dir, db, svc) = new_mem();

    let ev = svc.record_world_evidence(OWNER, RecordEvidenceInput {
        source_kind: "user_message".into(),
        origin_id: Some("turn:s4:1".into()),
        session_id: Some("s4".into()),
        raw_content: "我习惯写脚本时一律用 2 个空格缩进，以后报告都用纯文本。".into(),
        permissions: Some(WorldPermissions::standard()), ..Default::default()
    }).unwrap();
    let cog_id = svc.upsert_world_cognition(OWNER, UpsertCognitionInput {
        target_kind: Some("entity".into()), target_id: Some("self".into()),
        content: "用户写脚本使用 2 个空格缩进".into(), content_type: Some("preference".into()),
        evidence_ids: vec![ev.id.clone()], ..Default::default()
    }).unwrap();
    let comm_id = svc.record_world_commitment(
        OWNER, "s4", "ep-s4", None, "agreement", "以后报告都用纯文本", "以后报告都用纯文本", &[ev.id.clone()],
    ).unwrap().unwrap();
    assert!(!comm_id.is_empty());

    // Portrait deduplication (QA P2-5 backend guard)
    let _m1 = svc.add_manual(OWNER, AddManualInput {
        text: "我习惯写脚本时一律用 2 个空格缩进".into(),
        explicit: Some(false), ..Default::default()
    }).unwrap();
    let _m2 = svc.add_manual(OWNER, AddManualInput {
        text: "用户写脚本习惯统一使用 2 个空格缩进".into(),
        explicit: Some(true), ..Default::default()
    }).unwrap();
    let portrait = svc.generate_portrait(OWNER, true).unwrap();
    let indent_bullets = portrait.bullets.iter().filter(|b| b.contains("缩进")).count();
    assert_eq!(indent_bullets, 1, "near-identical portrait bullets must deduplicate: {:?}", portrait.bullets);

    // Real impact preview + sources
    let preview = svc.preview_forget_impact(OWNER, "evidence", &ev.id).unwrap();
    let preview_rev = preview["worldRevision"].as_u64().unwrap();
    assert!(preview["relatedCount"].as_u64().unwrap() >= 1, "evidence preview must list cascaded cognition");
    let sources = svc.list_item_sources(OWNER, "cognition", &cog_id).unwrap();
    assert_eq!(sources["sources"].as_array().unwrap().len(), 1);

    // Concurrent edit bumps worldRevision -> stale preview MUST return RevisionConflict!
    let corrected = svc.correct_world_item(OWNER, "cognition", &cog_id, "用户写脚本使用 4 个空格缩进", None).unwrap();
    let new_cog_id = corrected["id"].as_str().unwrap().to_string();
    let err = svc.forget(OWNER, "cognition", &new_cog_id, "req-stale", &json!({
        "expectedWorldRevision": preview_rev,
    })).unwrap_err();
    assert!(matches!(err, MemoryError::RevisionConflict { .. }), "stale revision must conflict, got {err:?}");

    // Simulate cleanup failure -> verify receipt records failed -> retry_cleanup_receipt finishes real deletion!
    let cur_rev = svc.world_revision(OWNER).unwrap();
    let rcpt = svc.forget(OWNER, "cognition", &new_cog_id, "req-fail-1", &json!({
        "expectedWorldRevision": cur_rev,
        "simulateCleanupFailure": true,
    })).unwrap();
    assert_eq!(rcpt["storageCleanup"]["state"], "failed");
    let retried = svc.retry_cleanup_receipt(OWNER, "req-fail-1").unwrap();
    assert_eq!(retried["storageCleanup"]["state"], "complete");
    let still_active: i64 = db.with_conn(|c| {
        Ok(c.query_row("SELECT COUNT(*) FROM world_cognitions WHERE owner_id=?1 AND id=?2 AND invalid_at IS NULL", rusqlite::params![OWNER, new_cog_id], |r| r.get(0))?)
    }).unwrap();
    assert_eq!(still_active, 0, "retried cleanup must actually retract target cognition");

    // Traceable full World JSON export includes transitions & itemEvidenceLinks
    let exported = svc.export_full_world_json(OWNER).unwrap();
    assert!(!exported["world"]["transitions"].as_array().unwrap().is_empty());
    assert!(!exported["world"]["itemEvidenceLinks"].as_array().unwrap().is_empty());

    // Action 3 & 4: Retract evidence with hard-delete snippets -> cascades commitment & blocks re-recording same origin!
    let rev_now = svc.world_revision(OWNER).unwrap();
    let ev_del = svc.forget(OWNER, "evidence", &ev.id, "req-ev-hard", &json!({
        "expectedWorldRevision": rev_now,
        "deleteConversationSnippets": true,
        "confirmedPreview": true,
    })).unwrap();
    assert_eq!(ev_del["state"], "applied");
    let re_add = svc.record_world_evidence(OWNER, RecordEvidenceInput {
        source_kind: "user_message".into(),
        origin_id: Some("turn:s4:1".into()),
        session_id: Some("s4".into()),
        raw_content: "我习惯写脚本时一律用 2 个空格缩进".into(),
        ..Default::default()
    });
    assert!(re_add.is_err(), "hard-deleted origin must never be re-ingested");
    let _ = std::fs::remove_dir_all(dir);
}
