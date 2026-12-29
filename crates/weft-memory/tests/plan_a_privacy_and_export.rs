//! Plan A regression tests:
//! 1. Cloud read permission (`allow_cloud_read = 0`) never leaks via prompt recall, memory search,
//!    World bundle recall, history search, or World Compiler prompt preparation.
//! 2. Full World JSON export returns all local-readable evidences & graph records without
//!    silent 6-item or 500-item truncation, while strictly excluding `allow_local_read = 0` / deleted rows.

use std::path::PathBuf;
use uuid::Uuid;
use weft_memory::{
    AddManualInput, MemoryService, ModelTier, PatchMemoryInput, RecordEpisodeInput,
    RecordEventInput, RecordEvidenceInput, UpsertCognitionInput, UpsertEntityInput,
    UpsertRelationshipInput, WorldPermissions,
};
use weft_storage::WeftDb;

const OWNER: &str = "owner-plan-a-privacy-export";

fn new_mem() -> (PathBuf, WeftDb, MemoryService) {
    let dir = std::env::temp_dir().join(format!("mweft-plan-a-{}", Uuid::new_v4().simple()));
    std::fs::create_dir_all(&dir).unwrap();
    let db = WeftDb::open(dir.join("mweft.db")).unwrap();
    let svc = MemoryService::new(db.clone());
    (dir, db, svc)
}

#[test]
fn cloud_read_denied_normal_fact_never_leaks_via_prompt_search_or_history() {
    let (dir, _db, svc) = new_mem();

    // 1. Seed a normal non-secret local-only fact + a cloud-allowed fact in the SAME session
    //    with realistic world_evidence (`origin_id` matching `episodes.event_id`).
    let ev_local = svc.record_world_evidence(OWNER, RecordEvidenceInput {
        source_kind: "conversation".into(),
        origin_id: Some("req-turn-local-x7".into()),
        session_id: Some("sess-shared".into()),
        raw_content: "我目前负责的核心研发项目代号是 LOCAL_ONLY_PROJECT_X7，请帮我记住。".into(),
        permissions: Some(WorldPermissions::local_only()),
        ..Default::default()
    }).unwrap();
    let ev_cloud = svc.record_world_evidence(OWNER, RecordEvidenceInput {
        source_kind: "conversation".into(),
        origin_id: Some("req-turn-cloud-y9".into()),
        session_id: Some("sess-shared".into()),
        raw_content: "我目前负责的对外协作项目代号是 CLOUD_ALLOWED_PROJECT_Y9，请帮我记住。".into(),
        permissions: Some(WorldPermissions::standard()),
        ..Default::default()
    }).unwrap();

    // Corresponding episodes where `event_id == world_evidence.origin_id` (not `ev-xxx`!)
    svc.record_episode(OWNER, RecordEpisodeInput {
        session_id: "sess-shared".into(),
        user_text: "我目前负责的核心研发项目代号是 LOCAL_ONLY_PROJECT_X7，请帮我记住。".into(),
        assistant_text: Some("好的，已经记下你的核心研发项目。".into()),
        event_id: Some("req-turn-local-x7".into()),
        ..Default::default()
    }).unwrap().unwrap();
    svc.record_episode(OWNER, RecordEpisodeInput {
        session_id: "sess-shared".into(),
        user_text: "我目前负责的对外协作项目代号是 CLOUD_ALLOWED_PROJECT_Y9，请帮我记住。".into(),
        assistant_text: Some("好的，已经记下你的对外协作项目。".into()),
        event_id: Some("req-turn-cloud-y9".into()),
        ..Default::default()
    }).unwrap().unwrap();
    // Paraphrased episode linked ONLY via `event_id == ev_local.origin_id`
    svc.record_episode(OWNER, RecordEpisodeInput {
        session_id: "sess-shared".into(),
        user_text: "关于内部研发排期的补充说明，仅限本地查阅。".into(),
        event_id: Some("req-turn-local-x7".into()),
        ..Default::default()
    }).unwrap().unwrap();

    // World cognitions backed by each evidence
    svc.upsert_world_cognition(OWNER, UpsertCognitionInput {
        target_kind: Some("self".into()), target_id: Some("self".into()),
        content: "用户负责核心研发项目 LOCAL_ONLY_PROJECT_X7".into(),
        content_type: Some("fact".into()), evidence_ids: vec![ev_local.id.clone()],
        ..Default::default()
    }).unwrap();
    svc.upsert_world_cognition(OWNER, UpsertCognitionInput {
        target_kind: Some("self".into()), target_id: Some("self".into()),
        content: "用户负责对外协作项目 CLOUD_ALLOWED_PROJECT_Y9".into(),
        content_type: Some("fact".into()), evidence_ids: vec![ev_cloud.id.clone()],
        ..Default::default()
    }).unwrap();

    // Durable memories: explicit local-only + auto-distilled matching local-only evidence + cloud-allowed
    let mem_local = svc.add_manual(OWNER, AddManualInput {
        text: "内部备忘：LOCAL_ONLY_PROJECT_X7 仅本地可见".into(),
        topic: Some("项目信息".into()), source_session_id: Some("sess-shared".into()),
        allow_cloud_read: Some(false), explicit: Some(true), ..Default::default()
    }).unwrap();
    assert!(!mem_local.secret && !mem_local.allow_cloud_read);
    svc.add_manual(OWNER, AddManualInput {
        text: "用户目前负责的核心研发项目代号是 LOCAL_ONLY_PROJECT_X7".into(),
        topic: Some("项目信息".into()), source_session_id: Some("sess-shared".into()),
        allow_cloud_read: Some(true), explicit: Some(false), ..Default::default()
    }).unwrap();
    let mem_cloud = svc.add_manual(OWNER, AddManualInput {
        text: "对外协作项目代号是 CLOUD_ALLOWED_PROJECT_Y9".into(),
        topic: Some("项目信息".into()), source_session_id: Some("sess-shared".into()),
        allow_cloud_read: Some(true), explicit: Some(true), ..Default::default()
    }).unwrap();
    assert!(mem_cloud.allow_cloud_read);

    // 2. Assert ALL Cloud recall surfaces return CLOUD_ALLOWED_PROJECT_Y9 and ZERO LOCAL_ONLY_PROJECT_X7
    for q in ["项目代号", "PROJECT", "LOCAL_ONLY_PROJECT_X7", ""] {
        let prompt_joined = svc
            .recall_prompt_lines_with_tier(OWNER, q, 20, ModelTier::Cloud).unwrap().join("\n");
        assert!(!prompt_joined.contains("LOCAL_ONLY_PROJECT_X7") && !prompt_joined.contains("内部研发排期"),
            "prompt recall leaked for '{q}': {prompt_joined}");
        if q != "LOCAL_ONLY_PROJECT_X7" {
            assert!(prompt_joined.contains("CLOUD_ALLOWED_PROJECT_Y9"),
                "prompt recall missing cloud-allowed fact for '{q}': {prompt_joined}");
        }

        let turn_items = svc.recall_for_turn_with_tier(OWNER, q, 20, ModelTier::Cloud).unwrap();
        assert!(turn_items.iter().all(|m| !m.text.contains("LOCAL_ONLY_PROJECT_X7")
            && !m.user_quote.contains("LOCAL_ONLY_PROJECT_X7")
            && !m.user_quote.contains("内部研发排期")),
            "recall_for_turn_with_tier leaked for '{q}': {turn_items:?}");

        let mem_hits = svc.recall_memories_with_tier(OWNER, q, 20, ModelTier::Cloud).unwrap();
        assert!(mem_hits.iter().all(|m| !m.text.contains("LOCAL_ONLY_PROJECT_X7")),
            "recall_memories_with_tier leaked for '{q}': {mem_hits:?}");
        if q != "LOCAL_ONLY_PROJECT_X7" {
            assert!(mem_hits.iter().any(|m| m.text.contains("CLOUD_ALLOWED_PROJECT_Y9")),
                "recall_memories_with_tier missing cloud-allowed fact for '{q}'");
        }

        let world_str = serde_json::to_string(
            &svc.query_visible_world_bundle(OWNER, q, ModelTier::Cloud, 20).unwrap(),
        ).unwrap();
        assert!(!world_str.contains("LOCAL_ONLY_PROJECT_X7"),
            "query_visible_world_bundle leaked for '{q}': {world_str}");
        if q != "LOCAL_ONLY_PROJECT_X7" {
            assert!(world_str.contains("CLOUD_ALLOWED_PROJECT_Y9"),
                "query_visible_world_bundle missing cloud-allowed fact for '{q}'");
        }

        let hist_hits = svc.search_history_with_tier(OWNER, q, 20, ModelTier::Cloud).unwrap();
        assert!(hist_hits.iter().all(|ep| !ep.user_quote.contains("LOCAL_ONLY_PROJECT_X7")
            && !ep.text.contains("LOCAL_ONLY_PROJECT_X7")
            && !ep.user_quote.contains("内部研发排期")),
            "search_history_with_tier leaked for '{q}': {hist_hits:?}");
        if q != "LOCAL_ONLY_PROJECT_X7" {
            assert!(hist_hits.iter().any(|ep| ep.user_quote.contains("CLOUD_ALLOWED_PROJECT_Y9")),
                "search_history_with_tier missing cloud-allowed fact for '{q}'");
        }
    }

    // 3. Background World Compiler prompt preparation MUST reject local-only evidence on Cloud tier
    assert!(svc.prepare_compiler_prompt(OWNER, &ev_local.id, ModelTier::Cloud).unwrap().is_none());
    let cloud_prep = svc.prepare_compiler_prompt(OWNER, &ev_cloud.id, ModelTier::Cloud).unwrap().unwrap();
    assert!(!cloud_prep.user_prompt_json.contains("LOCAL_ONLY_PROJECT_X7"));

    // 4. Local tier MUST still read LOCAL_ONLY_PROJECT_X7
    let local_hist = svc.search_history_with_tier(OWNER, "LOCAL_ONLY_PROJECT_X7", 10, ModelTier::Local).unwrap();
    assert!(local_hist.iter().any(|ep| ep.user_quote.contains("LOCAL_ONLY_PROJECT_X7")));
    let local_prompt = svc.recall_prompt_lines_with_tier(OWNER, "LOCAL_ONLY_PROJECT_X7", 10, ModelTier::Local).unwrap().join("\n");
    assert!(local_prompt.contains("LOCAL_ONLY_PROJECT_X7"));

    // 5. Patching a durable memory to allow_cloud_read=false also blocks its episode on Cloud
    let mem_toggled = svc.add_manual(OWNER, AddManualInput {
        text: "季度目标代号 TOGGLED_LOCAL_Z3".into(),
        source_session_id: Some("sess-toggled".into()), explicit: Some(true), ..Default::default()
    }).unwrap();
    svc.record_episode(OWNER, RecordEpisodeInput {
        session_id: "sess-toggled".into(),
        user_text: "记录一下季度目标代号 TOGGLED_LOCAL_Z3 的进度".into(),
        ..Default::default()
    }).unwrap();
    svc.patch_item(OWNER, "manual", &mem_toggled.id, PatchMemoryInput {
        allow_cloud_read: Some(false), ..Default::default()
    }).unwrap();
    let toggled_cloud_hist = svc.search_history_with_tier(OWNER, "TOGGLED_LOCAL_Z3", 10, ModelTier::Cloud).unwrap();
    assert!(
        toggled_cloud_hist.iter().all(|ep| !ep.user_quote.contains("TOGGLED_LOCAL_Z3")
            && !ep.text.contains("TOGGLED_LOCAL_Z3")),
        "toggled local-only memory episode must never leak to Cloud: {toggled_cloud_hist:?}"
    );
    let toggled_local_hist = svc.search_history_with_tier(OWNER, "TOGGLED_LOCAL_Z3", 10, ModelTier::Local).unwrap();
    assert!(toggled_local_hist.iter().any(|ep| ep.user_quote.contains("TOGGLED_LOCAL_Z3")));

    // 6. Cross-reference guard: assistant_outcome on a public turn casually mentioning a local-only
    // token must be scrubbed on Cloud tier while keeping the public user_quote intact.
    svc.record_episode(OWNER, RecordEpisodeInput {
        session_id: "sess-crossref-pub".into(),
        user_text: "Public note for CLOUD_ALLOWED_PROJECT_Y9 launch checklist.".into(),
        assistant_text: Some("Saved CLOUD_ALLOWED_PROJECT_Y9 (distinct from private LOCAL_ONLY_PROJECT_X7).".into()),
        event_id: Some("turn-crossref-pub".into()),
        ..Default::default()
    }).unwrap();
    let crossref_cloud = svc.search_history_with_tier(OWNER, "CLOUD_ALLOWED_PROJECT_Y9", 10, ModelTier::Cloud).unwrap();
    let crossref_ep = crossref_cloud
        .iter()
        .find(|e| e.user_quote.contains("launch checklist"))
        .expect("cloud-allowed episode should still be returned");
    assert!(
        !crossref_ep.assistant_outcome.contains("LOCAL_ONLY_PROJECT_X7"),
        "assistant_outcome leaked local-only token to Cloud tier: {:?}",
        crossref_ep.assistant_outcome
    );

    // 7. WorldEvidence preceding_ai_context on a cloud-allowed turn mentioning a local-only
    // token must also be scrubbed on Cloud tier while keeping the public raw_content intact.
    svc.record_world_evidence(OWNER, RecordEvidenceInput {
        source_kind: "conversation".into(),
        origin_id: Some("turn-crossref-ev".into()),
        session_id: Some("sess-crossref-pub".into()),
        raw_content: "Public showcase doc for CLOUD_ALLOWED_PROJECT_Y9.".into(),
        preceding_ai_context: Some(
            "Noted CLOUD_ALLOWED_PROJECT_Y9 (separate from LOCAL_ONLY_PROJECT_X7).".into(),
        ),
        permissions: Some(WorldPermissions::standard()),
        ..Default::default()
    }).unwrap();
    let crossref_bundle = svc
        .query_visible_world_bundle(OWNER, "CLOUD_ALLOWED_PROJECT_Y9", ModelTier::Cloud, 20)
        .unwrap();
    let crossref_json = serde_json::to_string(&crossref_bundle).unwrap();
    assert!(crossref_json.contains("CLOUD_ALLOWED_PROJECT_Y9"));
    assert!(
        !crossref_json.contains("LOCAL_ONLY_PROJECT_X7"),
        "WorldRecallBundle leaked local-only token via preceding_ai_context: {crossref_json}"
    );

    let _ = std::fs::remove_dir_all(dir);
}

#[test]
fn export_full_world_json_exports_all_evidences_without_6_item_truncation() {
    let (dir, _db, svc) = new_mem();

    // Insert 20 local-readable evidences (including local-only allow_cloud_read=0 ones)
    let mut visible_ids = Vec::new();
    for i in 1..=20 {
        let perms = if i % 5 == 0 { WorldPermissions::local_only() } else { WorldPermissions::standard() };
        let ev = svc.record_world_evidence(OWNER, RecordEvidenceInput {
            source_kind: "conversation".into(),
            origin_id: Some(format!("export-orig-{i:02}")),
            session_id: Some("sess-export".into()),
            occurred_at: Some(format!("2026-12-{:02}T10:00:00Z", i)),
            raw_content: format!("导出验证原始证据条目 EV_ITEM_{i:02}"),
            permissions: Some(perms),
            ..Default::default()
        }).unwrap();
        visible_ids.push(ev.id);
    }

    // Insert 3 allow_local_read=0 evidences (first one created readable, linked to hidden entity/cog, then revoked!)
    // + 2 deleted evidences (5 excluded total)
    let mut hidden_ids = Vec::new();
    for i in 1..=3 {
        let perms = if i == 1 {
            WorldPermissions::standard()
        } else {
            WorldPermissions { allow_local_read: false, allow_cloud_read: false, allow_inference: false }
        };
        let ev = svc.record_world_evidence(OWNER, RecordEvidenceInput {
            source_kind: "conversation".into(),
            origin_id: Some(format!("export-denied-{i:02}")),
            occurred_at: Some(format!("2026-12-21T0{i}:00:00Z")),
            raw_content: format!("不可本地读取的证据 DENIED_LOCAL_{i:02}"),
            permissions: Some(perms),
            ..Default::default()
        }).unwrap();
        hidden_ids.push(ev.id);
    }
    for i in 1..=2 {
        let ev = svc.record_world_evidence(OWNER, RecordEvidenceInput {
            source_kind: "conversation".into(),
            origin_id: Some(format!("export-deleted-{i:02}")),
            occurred_at: Some(format!("2026-12-22T0{i}:00:00Z")),
            raw_content: format!("已删除的证据 DELETED_EV_{i:02}"),
            permissions: Some(WorldPermissions::standard()),
            ..Default::default()
        }).unwrap();
        svc.retract_world_evidence(OWNER, &ev.id, i == 2, "test_delete").unwrap();
        hidden_ids.push(ev.id);
    }

    // Add entities, relationship, event, current + historical cognitions, commitment, transition
    let ent_a = svc.upsert_world_entity(OWNER, UpsertEntityInput {
        kind: "project".into(), canonical_name: "M-Weft".into(),
        aliases: vec!["织忆".into()], evidence_ids: vec![visible_ids[0].clone()], ..Default::default()
    }).unwrap();
    let _ent_hidden = svc.upsert_world_entity(OWNER, UpsertEntityInput {
        kind: "project".into(), canonical_name: "HIDDEN_ENTITY_NEVER_EXPORT".into(),
        evidence_ids: vec![hidden_ids[0].clone()], ..Default::default()
    }).unwrap();
    svc.upsert_world_relationship(OWNER, UpsertRelationshipInput {
        source_entity_id: "self".into(), target_entity_id: ent_a.id.clone(),
        relation_type: "builds".into(), content: "用户正在开发 M-Weft".into(),
        evidence_ids: vec![visible_ids[1].clone()], ..Default::default()
    }).unwrap();
    svc.record_world_event(OWNER, RecordEventInput {
        event_type: Some("occurred".into()), content: "完成了 M-Weft 导出模块修复".into(),
        participants: vec![ent_a.id.clone()], evidence_ids: vec![visible_ids[2].clone()], ..Default::default()
    }).unwrap();
    let cog_old = svc.upsert_world_cognition(OWNER, UpsertCognitionInput {
        target_kind: Some("entity".into()), target_id: Some(ent_a.id.clone()),
        content: "M-Weft 旧版采用 Electron".into(), evidence_ids: vec![visible_ids[3].clone()], ..Default::default()
    }).unwrap();
    svc.transition_world_cognition(OWNER, &cog_old, "supersede", Some(UpsertCognitionInput {
        target_kind: Some("entity".into()), target_id: Some(ent_a.id.clone()),
        content: "M-Weft 新版采用纯 Rust 引擎".into(), evidence_ids: vec![visible_ids[4].clone()], ..Default::default()
    }), "rust_migration", Some(&visible_ids[4])).unwrap();
    svc.upsert_world_cognition(OWNER, UpsertCognitionInput {
        target_kind: Some("self".into()), target_id: Some("self".into()),
        content: "不应导出的受限认知 HIDDEN_COG".into(), evidence_ids: vec![hidden_ids[0].clone()], ..Default::default()
    }).unwrap();
    // Revoke local read on hidden_ids[0] AFTER linking entity & cognition -> fail-closed export must hide all of them!
    svc.update_evidence_permissions(
        OWNER,
        &hidden_ids[0],
        WorldPermissions { allow_local_read: false, allow_cloud_read: false, allow_inference: false },
    ).unwrap();
    svc.record_world_commitment(
        OWNER, "sess-export", "ep-export", None, "agreement",
        "后续导出统一走无截断全量查询", "以后导出不能截断", &[visible_ids[5].clone()],
    ).unwrap();

    // Durable memories: 1 local-readable + 1 allow_local_read=false (must be excluded from JSON, sphere, AND Markdown!)
    svc.add_manual(OWNER, AddManualInput {
        text: "正常可导出记忆 EXPORTABLE_MEM_OK_1".into(),
        allow_local_read: Some(true), explicit: Some(true), ..Default::default()
    }).unwrap();
    svc.add_manual(OWNER, AddManualInput {
        text: "禁止本地读取的受限记忆 LOCAL_DENIED_MEM_Q5".into(),
        allow_local_read: Some(false), allow_cloud_read: Some(false), explicit: Some(true), ..Default::default()
    }).unwrap();

    // Run full export and assert ALL 20 local-readable evidences + ZERO denied/deleted rows
    let exported = svc.export_full_world_json(OWNER).unwrap();
    let world = &exported["world"];
    let exported_evs = world["evidences"].as_array().unwrap();
    assert_eq!(exported_evs.len(), 20, "must export ALL 20 local-readable evidences");

    let quotes: Vec<&str> = exported_evs.iter().map(|e| e["quote"].as_str().unwrap()).collect();
    assert!(quotes.iter().any(|q| q.contains("EV_ITEM_01")), "head evidence missing");
    assert!(quotes.iter().any(|q| q.contains("EV_ITEM_10")), "middle evidence missing");
    assert!(quotes.iter().any(|q| q.contains("EV_ITEM_20")), "tail evidence missing");
    for ev in exported_evs {
        assert!(ev["id"].is_string() && ev["originKind"].is_string() && ev["originId"].is_string());
        assert!(ev["speaker"].is_string() && ev["quote"].is_string());
        assert!(ev["occurredAt"].is_string() && ev["recordedAt"].is_string());
        assert_eq!(ev["allowLocalRead"], true);
        assert!(ev["allowCloudRead"].is_boolean() && ev["allowInference"].is_boolean());
    }

    let full_str = serde_json::to_string(&exported).unwrap();
    for i in 1..=3 { assert!(!full_str.contains(&format!("DENIED_LOCAL_{i:02}"))); }
    for i in 1..=2 { assert!(!full_str.contains(&format!("DELETED_EV_{i:02}"))); }
    assert!(!full_str.contains("HIDDEN_ENTITY_NEVER_EXPORT") && !full_str.contains("HIDDEN_COG"));
    assert!(!full_str.contains("LOCAL_DENIED_MEM_Q5"), "allow_local_read=false memory must be excluded from JSON export");
    assert!(full_str.contains("EXPORTABLE_MEM_OK_1"), "allow_local_read=true memory must be included in JSON export");
    for hid in &hidden_ids {
        assert!(!full_str.contains(hid), "hidden evidence id {hid} leaked in export");
    }

    // Verify build_sphere and export_markdown ALSO exclude allow_local_read=false memories & denied world items
    let sphere = svc.build_sphere(OWNER, 500, true).unwrap();
    assert!(sphere.items.iter().any(|it| it.text.contains("EXPORTABLE_MEM_OK_1")));
    assert!(sphere.items.iter().all(|it| !it.text.contains("LOCAL_DENIED_MEM_Q5")));
    let md = svc.export_markdown(OWNER).unwrap();
    assert!(md.contains("EXPORTABLE_MEM_OK_1"), "export_markdown missing readable memory");
    assert!(!md.contains("LOCAL_DENIED_MEM_Q5"), "export_markdown leaked allow_local_read=false memory");
    assert!(!md.contains("DENIED_LOCAL_01") && !md.contains("HIDDEN_COG"), "export_markdown leaked denied world items");

    assert_eq!(world["entities"].as_array().unwrap().len(), 1);
    assert_eq!(world["relationships"].as_array().unwrap().len(), 1);
    assert_eq!(world["events"].as_array().unwrap().len(), 1);
    assert_eq!(world["currentCognitions"].as_array().unwrap().len(), 1);
    assert_eq!(world["historicalCognitions"].as_array().unwrap().len(), 1);
    assert_eq!(world["commitments"].as_array().unwrap().len(), 1);
    assert_eq!(world["transitions"].as_array().unwrap().len(), 1);
    assert!(!world["itemEvidenceLinks"].as_array().unwrap().is_empty());

    let _ = std::fs::remove_dir_all(dir);
}
