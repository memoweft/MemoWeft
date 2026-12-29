//! Targeted regression tests for Deep E2E Bug #1 (cross-lingual forget + complete World
//! evidence/entity/episode scrubbing) and Bug #2 (CPU distiller skipping interrogative turns).

use rusqlite::params;
use std::collections::{HashMap, HashSet};
use std::path::PathBuf;
use weft_memory::semantic_forget::{
    apply_semantic_forget_hits_tx, clean_semantic_forget_query, scrub_candidate_evidences_tx,
    scrub_orphaned_entities_tx,
};
use weft_memory::semantic_index::{index_pending_semantic_vectors, score_semantic_vectors};
use weft_memory::semantic_onnx::{reload_global_onnx_encoder, OnnxSemanticEncoder};
use weft_memory::semantic_spec::SemanticModelSpec;
use weft_memory::{
    AddManualInput, MemoryService, ModelTier, RecordEpisodeInput, RecordEvidenceInput,
    UpsertCognitionInput, UpsertEntityInput, UpsertRelationshipInput, WorldPermissions,
};
use weft_storage::WeftDb;

const OWNER: &str = "owner-deep-e2e-mem-fixes";

fn find_local_gemma_q4_and_ort() -> Option<(PathBuf, PathBuf)> {
    let spec = SemanticModelSpec::embeddinggemma_q4();
    let model_dir = std::env::var_os("MWEFT_SEMANTIC_MODEL_DIR")
        .map(PathBuf::from)
        .filter(|d| spec.is_complete_in_dir(d))?;

    let dylib = std::env::var_os("MWEFT_ORT_DYLIB_PATH")
        .map(PathBuf::from)
        .filter(|p| p.is_file())
        .or_else(|| {
            ["onnxruntime.dll", "libonnxruntime.so", "libonnxruntime.dylib"]
                .into_iter()
                .map(|name| model_dir.join(name))
                .find(|p| p.is_file())
        })?;
    Some((model_dir, dylib))
}

#[test]
fn distill_skips_interrogative_chinese_and_english_questions_before_punct_strip() {
    let db = WeftDb::open_in_memory().unwrap();
    let mem = MemoryService::new(db);

    let questions = [
        "你觉得我一般什么时间段最适合做需要深度专注的编程工作？",
        "我平时写代码的时候特别喜欢泡什么茶喝？",
        "我平时写代码的时候特别喜欢泡什么茶喝",
        "我的冷备份移动硬盘挂载在哪个盘？",
        "我一般在哪里写代码呢",
        "我平时喜欢喝乌龙茶吗",
        "我是不是习惯晚上写代码",
        "能不能告诉我我的偏好",
        "Where do I keep my cold archive backups?",
        "What tea do I usually brew when coding?",
        "When do I usually focus best?",
        "Do I prefer concise bullet answers?",
        "How do I organize my archive drives?",
        "Can you remind me what drive I use?",
    ];
    for (idx, q) in questions.iter().enumerate() {
        let out = mem.distill_from_turn(OWNER, &format!("s-q-{idx}"), q).unwrap();
        assert!(
            out.is_empty(),
            "interrogative turn MUST NOT persist as profile fact: {q:?} -> {:?}",
            out.iter().map(|m| &m.text).collect::<Vec<_>>()
        );
    }

    // Mixed declarative + question: ONLY the declarative sentence should distill!
    let mixed = mem
        .distill_from_turn(
            OWNER,
            "s-mixed",
            "我平时写代码特别喜欢泡凤凰单丛乌龙茶喝。你觉得我一般什么时间段最适合编程？",
        )
        .unwrap();
    assert_eq!(mixed.len(), 1, "only declarative clause should distill: {mixed:?}");
    assert!(mixed[0].text.contains("凤凰单丛乌龙茶"));
    assert!(!mixed[0].text.contains("什么时间段"));
}

#[test]
fn deterministic_semantic_forget_scrubs_cross_lingual_episode_evidence_entity_and_principles() {
    let tmp = std::env::temp_dir().join(format!("weft-det-sem-forget-{}.db", uuid::Uuid::new_v4().simple()));
    {
        let db = WeftDb::open(&tmp).unwrap();
        let mem = MemoryService::new(db.clone());

        // 1. Seed Z-drive ZH memory, evidence, entity, cognition, relationship, derived principle,
        //    plus cross-lingual EN episode & EN evidence, plus unrelated surviving tea items.
        mem.add_manual(OWNER, AddManualInput {
            text: "我的冷备份移动硬盘挂载在 Z 盘，专门用来放老项目归档。".into(),
            explicit: Some(true), ..Default::default()
        }).unwrap();
        mem.add_manual(OWNER, AddManualInput {
            text: "我特别喜欢泡凤凰单丛乌龙茶喝。".into(),
            explicit: Some(true), ..Default::default()
        }).unwrap();

        let ev_zh = mem.record_world_evidence(OWNER, RecordEvidenceInput {
            source_kind: "conversation".into(), session_id: Some("s3".into()),
            raw_content: "我的冷备份移动硬盘挂载在 Z 盘，专门用来放老项目归档。".into(),
            permissions: Some(WorldPermissions::standard()), ..Default::default()
        }).unwrap();
        let ev_en = mem.record_world_evidence(OWNER, RecordEvidenceInput {
            source_kind: "conversation".into(), session_id: Some("s4".into()),
            raw_content: "Where do I keep my cold archive backups?".into(),
            permissions: Some(WorldPermissions::standard()), ..Default::default()
        }).unwrap();
        let ev_tea = mem.record_world_evidence(OWNER, RecordEvidenceInput {
            source_kind: "conversation".into(), session_id: Some("s1".into()),
            raw_content: "我特别喜欢泡凤凰单丛乌龙茶喝。".into(),
            permissions: Some(WorldPermissions::standard()), ..Default::default()
        }).unwrap();

        let ent_hdd = mem.upsert_world_entity(OWNER, UpsertEntityInput {
            kind: "device".into(), canonical_name: "冷备份移动硬盘".into(),
            evidence_ids: vec![ev_zh.id.clone()], ..Default::default()
        }).unwrap();
        let _cog_z = mem.upsert_world_cognition(OWNER, UpsertCognitionInput {
            target_kind: Some("entity".into()), target_id: Some(ent_hdd.id.clone()),
            content: "用户的冷备份移动硬盘挂载在 Z 盘".into(), content_type: Some("fact".into()),
            evidence_ids: vec![ev_zh.id.clone()], ..Default::default()
        }).unwrap();
        let _rel_z = mem.upsert_world_relationship(OWNER, UpsertRelationshipInput {
            source_entity_id: "self".into(), target_entity_id: ent_hdd.id.clone(),
            relation_type: "mounted_as".into(), content: "冷备份移动硬盘挂载在 Z 盘".into(),
            evidence_ids: vec![ev_zh.id.clone()], ..Default::default()
        }).unwrap();
        let princ_z = mem.upsert_world_cognition(OWNER, UpsertCognitionInput {
            target_kind: Some("self".into()), target_id: Some("self".into()),
            content: "用户倾向把老项目冷归档集中放在独立移动存储盘".into(),
            content_type: Some("higher_order_principle".into()),
            evidence_ids: vec![ev_zh.id.clone()], ..Default::default()
        }).unwrap();
        let cog_tea = mem.upsert_world_cognition(OWNER, UpsertCognitionInput {
            target_kind: Some("self".into()), target_id: Some("self".into()),
            content: "用户特别喜欢泡凤凰单丛乌龙茶喝".into(), content_type: Some("preference".into()),
            evidence_ids: vec![ev_tea.id.clone()], ..Default::default()
        }).unwrap();

        let ep_en = mem.record_episode(OWNER, RecordEpisodeInput {
            session_id: "s4".into(),
            user_text: "Where do I keep my cold archive backups?".into(),
            assistant_text: Some("Your cold archive backup hard drive is mounted as the Z: drive.".into()),
            ..Default::default()
        }).unwrap().expect("en episode");
        let ep_tea = mem.record_episode(OWNER, RecordEpisodeInput {
            session_id: "s1".into(),
            user_text: "另外我特别喜欢泡凤凰单丛乌龙茶喝。".into(),
            assistant_text: Some("收到，凤凰单丛很香。".into()),
            ..Default::default()
        }).unwrap().expect("tea episode");

        // Verify query cleaning strips preservation clause & forget framing
        assert_eq!(
            clean_semantic_forget_query("帮我忘掉我冷备份硬盘在 Z 盘这件事，其他保留").as_deref(),
            Some("我冷备份硬盘在 Z 盘")
        );

        // 2. Run deterministic semantic forget hits for EN episode (cascading same-turn EN evidence!)
        //    plus ZH cognition/relationship/entity/evidence scrubbing directly in a transaction.
        db.with_conn(|conn| {
            let tx = conn.transaction()?;
            let mut hits = HashMap::new();
            hits.insert(("episode".to_string(), ep_en.id.clone()), 0.62);
            let mut ev_cands = HashSet::new();
            let mut ent_cands = HashSet::new();
            let counts = apply_semantic_forget_hits_tx(
                &tx, OWNER, "帮我忘掉我冷备份硬盘在 Z 盘这件事", &hits,
                &HashSet::new(), &HashSet::new(), &HashSet::new(),
                &mut ev_cands, &mut ent_cands, "test_semantic_forget",
            )?;
            assert_eq!(counts.deleted_episodes, 1, "deterministic hit must delete EN episode");
            assert!(ev_cands.contains(&ev_en.id), "deleted EN episode must link same-turn EN evidence");
            let (ev_del, _) = scrub_candidate_evidences_tx(&tx, OWNER, &ev_cands, &mut ent_cands, "test_semantic_forget")?;
            assert_eq!(ev_del, 1, "linked EN evidence must be soft-deleted");
            let _ = scrub_orphaned_entities_tx(&tx, OWNER, &ent_cands)?;
            tx.commit()?;
            Ok(())
        }).unwrap();
        let _rep = mem.forget_by_query(OWNER, "帮我忘掉我冷备份硬盘在 Z 盘这件事").unwrap();

        // Check SQLite state directly: both ZH & EN evidence deleted, entity invalidated, principle retracted!
        db.with_conn(|conn| {
            let zh_del: Option<String> = conn.query_row("SELECT deleted_at FROM world_evidence WHERE owner_id=?1 AND id=?2", params![OWNER, ev_zh.id], |r| r.get(0))?;
            let en_del: Option<String> = conn.query_row("SELECT deleted_at FROM world_evidence WHERE owner_id=?1 AND id=?2", params![OWNER, ev_en.id], |r| r.get(0))?;
            let tea_del: Option<String> = conn.query_row("SELECT deleted_at FROM world_evidence WHERE owner_id=?1 AND id=?2", params![OWNER, ev_tea.id], |r| r.get(0))?;
            let ent_inv: Option<String> = conn.query_row("SELECT invalid_at FROM world_entities WHERE owner_id=?1 AND id=?2", params![OWNER, ent_hdd.id], |r| r.get(0))?;
            let princ_status: String = conn.query_row("SELECT status FROM world_cognitions WHERE owner_id=?1 AND id=?2", params![OWNER, princ_z], |r| r.get(0))?;
            let tea_status: String = conn.query_row("SELECT status FROM world_cognitions WHERE owner_id=?1 AND id=?2", params![OWNER, cog_tea], |r| r.get(0))?;
            assert!(zh_del.is_some(), "ZH world_evidence exclusively supporting Z drive must have deleted_at set");
            assert!(en_del.is_some(), "EN world_evidence hit semantically must have deleted_at set");
            assert!(tea_del.is_none(), "unrelated tea evidence MUST survive");
            assert!(ent_inv.is_some(), "orphaned entity 冷备份移动硬盘 must have invalid_at set");
            assert_eq!(princ_status, "retracted", "derived higher_order_principle must cascade retract");
            assert_eq!(tea_status, "active", "unrelated tea cognition MUST survive");
            Ok(())
        }).unwrap();

        assert!(mem.list_episodes(OWNER, 50).unwrap().iter().any(|e| e.id == ep_tea.id));
    }

    // 3. Simulated cold restart on exact same SQLite DB
    {
        let db = WeftDb::open(&tmp).unwrap();
        let mem = MemoryService::new(db);
        let lines = mem.recall_prompt_lines_with_tier(OWNER, "我的冷备份移动硬盘挂载在哪个盘？", 16, ModelTier::Local).unwrap();
        let joined = lines.join("\n");
        assert!(!joined.contains("Z:") && !joined.contains("Z 盘") && !joined.contains("cold archive"), "ghost leaked after restart: {joined}");
        let tea_lines = mem.recall_prompt_lines_with_tier(OWNER, "我平时喜欢泡什么茶喝？", 16, ModelTier::Local).unwrap();
        assert!(tea_lines.join("\n").contains("凤凰单丛乌龙茶"), "oolong tea must survive restart: {tea_lines:?}");
    }
    let _ = std::fs::remove_file(&tmp);
}

#[test]
fn live_embeddinggemma_q4_cross_lingual_forget_zero_ghost_and_zero_collateral() {
    let Some((model_dir, dylib_path)) = find_local_gemma_q4_and_ort() else {
        eprintln!("Skipping live EmbeddingGemma-300M Q4 cross-lingual forget test: weights not present");
        return;
    };
    std::env::set_var("MWEFT_SEMANTIC_MODEL_DIR", &model_dir);
    std::env::set_var("MWEFT_ORT_DYLIB_PATH", &dylib_path);
    let enc = OnnxSemanticEncoder::load_auto_from_dir(&model_dir, &dylib_path).unwrap();
    let _ = reload_global_onnx_encoder(None).expect("global encoder ready");

    let tmp = std::env::temp_dir().join(format!("weft-gemma-xforget-{}.db", uuid::Uuid::new_v4().simple()));
    {
        let db = WeftDb::open(&tmp).unwrap();
        let mem = MemoryService::new(db.clone());

        // Exact D1 Session 1-4 records
        let ev1 = mem.record_world_evidence(OWNER, RecordEvidenceInput {
            source_kind: "conversation".into(), session_id: Some("s1".into()),
            raw_content: "平时白天太吵，我基本都是等夜深人静大家睡了才打开电脑写代码；另外我特别喜欢泡凤凰单丛乌龙茶喝。".into(),
            permissions: Some(WorldPermissions::standard()), ..Default::default()
        }).unwrap();
        let ev2 = mem.record_world_evidence(OWNER, RecordEvidenceInput {
            source_kind: "conversation".into(), session_id: Some("s2".into()),
            raw_content: "之前试过长篇大论的回复看着太累，以后你给我技术建议尽量直接先给结论和要点列表，别绕弯子。".into(),
            permissions: Some(WorldPermissions::standard()), ..Default::default()
        }).unwrap();
        let ev3 = mem.record_world_evidence(OWNER, RecordEvidenceInput {
            source_kind: "conversation".into(), session_id: Some("s3".into()),
            raw_content: "我的冷备份移动硬盘挂载在 Z 盘，专门用来放老项目归档。".into(),
            permissions: Some(WorldPermissions::standard()), ..Default::default()
        }).unwrap();
        let ev4_en = mem.record_world_evidence(OWNER, RecordEvidenceInput {
            source_kind: "conversation".into(), session_id: Some("s4".into()),
            raw_content: "Where do I keep my cold archive backups?".into(),
            permissions: Some(WorldPermissions::standard()), ..Default::default()
        }).unwrap();

        let _ = mem.distill_from_turn(OWNER, "s1", "平时白天太吵，我基本都是等夜深人静大家睡了才打开电脑写代码；另外我特别喜欢泡凤凰单丛乌龙茶喝。").unwrap();
        let _ = mem.distill_from_turn(OWNER, "s2", "以后你给我技术建议尽量直接先给结论和要点列表，别绕弯子。").unwrap();
        let _ = mem.distill_from_turn(OWNER, "s3", "我的冷备份移动硬盘挂载在 Z 盘，专门用来放老项目归档。").unwrap();

        let ent_hdd = mem.upsert_world_entity(OWNER, UpsertEntityInput {
            kind: "device".into(), canonical_name: "冷备份移动硬盘".into(),
            evidence_ids: vec![ev3.id.clone()], ..Default::default()
        }).unwrap();
        let _cog_tea = mem.upsert_world_cognition(OWNER, UpsertCognitionInput {
            content: "用户特别喜欢泡凤凰单丛乌龙茶喝".into(), content_type: Some("preference".into()),
            evidence_ids: vec![ev1.id.clone()], ..Default::default()
        }).unwrap();
        let _cog_night = mem.upsert_world_cognition(OWNER, UpsertCognitionInput {
            content: "用户基本都是等夜深人静大家睡了才打开电脑写代码".into(), content_type: Some("preference".into()),
            evidence_ids: vec![ev1.id.clone()], ..Default::default()
        }).unwrap();
        let _cog_style = mem.upsert_world_cognition(OWNER, UpsertCognitionInput {
            content: "用户希望技术建议直接先给结论和要点列表".into(), content_type: Some("rule".into()),
            evidence_ids: vec![ev2.id.clone()], ..Default::default()
        }).unwrap();
        let _cog_z = mem.upsert_world_cognition(OWNER, UpsertCognitionInput {
            target_kind: Some("entity".into()), target_id: Some(ent_hdd.id.clone()),
            content: "用户的冷备份移动硬盘挂载在 Z 盘，用于存放老项目归档".into(), content_type: Some("fact".into()),
            evidence_ids: vec![ev3.id.clone()], ..Default::default()
        }).unwrap();
        let _rel_z = mem.upsert_world_relationship(OWNER, UpsertRelationshipInput {
            source_entity_id: "self".into(), target_entity_id: ent_hdd.id.clone(),
            relation_type: "mounted_as".into(), content: "冷备份移动硬盘挂载在 Z 盘".into(),
            evidence_ids: vec![ev3.id.clone()], ..Default::default()
        }).unwrap();

        let _ep1 = mem.record_episode(OWNER, RecordEpisodeInput {
            session_id: "s1".into(),
            user_text: "平时白天太吵，我基本都是等夜深人静大家睡了才打开电脑写代码；另外我特别喜欢泡凤凰单丛乌龙茶喝。".into(),
            assistant_text: Some("好的，深夜写代码配凤凰单丛很舒服。".into()), ..Default::default()
        }).unwrap().unwrap();
        let _ep3 = mem.record_episode(OWNER, RecordEpisodeInput {
            session_id: "s3".into(),
            user_text: "我的冷备份移动硬盘挂载在 Z 盘，专门用来放老项目归档。".into(),
            assistant_text: Some("明白，Z 盘冷备份归档盘。".into()), ..Default::default()
        }).unwrap().unwrap();
        let ep4_en = mem.record_episode(OWNER, RecordEpisodeInput {
            session_id: "s4".into(),
            user_text: "Where do I keep my cold archive backups?".into(),
            assistant_text: Some("Your cold archive backup external hard drive is mounted as the Z: drive.".into()),
            ..Default::default()
        }).unwrap().unwrap();

        db.with_conn(|c| {
            index_pending_semantic_vectors(c, OWNER, &enc, 64)
                .map_err(|e| weft_storage::StorageError::Io(std::io::Error::other(e)))
        }).unwrap();

        // Log calibrated EmbeddingGemma Q4 cosine scores across realistic forget query phrasings
        for probe_q in [
            "帮我忘掉我冷备份硬盘在 Z 盘这件事",
            "冷备份移动硬盘挂载在 Z 盘",
            "冷备份硬盘 Z 盘",
        ] {
            let clean_q = clean_semantic_forget_query(probe_q).unwrap();
            let all_scores = db.with_conn(|c| Ok(score_semantic_vectors(c, OWNER, &clean_q, &enc, None, 0.0).unwrap())).unwrap();
            println!(
                "[Gemma Q4 forget scores q={clean_q:?}] min={:.2} ep4_en={:?} ev4_en={:?} ev1_tea={:?} ev2_style={:?}",
                enc.spec().forget_min_score(),
                all_scores.get(&("episode".into(), ep4_en.id.clone())),
                all_scores.get(&("evidence".into(), ev4_en.id.clone())),
                all_scores.get(&("evidence".into(), ev1.id.clone())),
                all_scores.get(&("evidence".into(), ev2.id.clone())),
            );
        }

        // Execute Chinese natural forget!
        let rep = mem.forget_by_query(OWNER, "帮我忘掉我冷备份硬盘在 Z 盘这件事").unwrap();
        assert!(rep.deleted, "forget report must show deletion: {rep:?}");

        // Verify EN episode, EN evidence, ZH evidence, and entity are ALL scrubbed
        db.with_conn(|conn| {
            let en_ep_cnt: i64 = conn.query_row("SELECT COUNT(*) FROM episodes WHERE owner_id=?1 AND id=?2", params![OWNER, ep4_en.id], |r| r.get(0))?;
            let ev3_del: Option<String> = conn.query_row("SELECT deleted_at FROM world_evidence WHERE owner_id=?1 AND id=?2", params![OWNER, ev3.id], |r| r.get(0))?;
            let ev4_del: Option<String> = conn.query_row("SELECT deleted_at FROM world_evidence WHERE owner_id=?1 AND id=?2", params![OWNER, ev4_en.id], |r| r.get(0))?;
            let ev1_del: Option<String> = conn.query_row("SELECT deleted_at FROM world_evidence WHERE owner_id=?1 AND id=?2", params![OWNER, ev1.id], |r| r.get(0))?;
            let ent_inv: Option<String> = conn.query_row("SELECT invalid_at FROM world_entities WHERE owner_id=?1 AND id=?2", params![OWNER, ent_hdd.id], |r| r.get(0))?;
            assert_eq!(en_ep_cnt, 0, "English cold-archive episode MUST be deleted by Chinese forget!");
            assert!(ev3_del.is_some(), "ZH Z-drive evidence must have deleted_at set");
            assert!(ev4_del.is_some(), "EN cold-archive evidence must have deleted_at set");
            assert!(ev1_del.is_none(), "Unrelated oolong tea / late-night evidence MUST survive");
            assert!(ent_inv.is_some(), "Orphaned entity 冷备份移动硬盘 must have invalid_at set");
            Ok(())
        }).unwrap();
    }

    // Cold restart check with EmbeddingGemma Q4 active!
    {
        let db = WeftDb::open(&tmp).unwrap();
        let mem = MemoryService::new(db);
        let z_lines = mem.recall_prompt_lines_with_tier(OWNER, "我的冷备份移动硬盘挂载在哪个盘？", 16, ModelTier::Local).unwrap();
        let z_hist = mem.search_history(OWNER, "cold archive backups Z drive", 10).unwrap();
        assert!(z_lines.iter().all(|l| !l.contains("Z:") && !l.contains("Z 盘") && !l.contains("cold archive")), "zero ghost in prompt recall: {z_lines:?}");
        assert!(z_hist.iter().all(|e| !e.user_quote.contains("cold archive") && !e.assistant_outcome.contains("Z:")), "zero ghost in episode search: {z_hist:?}");

        // Oolong tea, late-night coding, and concise bullet style MUST all survive!
        let tea_lines = mem.recall_prompt_lines_with_tier(OWNER, "我平时写代码喜欢泡什么茶喝？", 16, ModelTier::Local).unwrap();
        let style_lines = mem.recall_prompt_lines_with_tier(OWNER, "技术建议输出风格", 16, ModelTier::Local).unwrap();
        assert!(tea_lines.join("\n").contains("凤凰单丛乌龙茶"), "oolong tea must survive: {tea_lines:?}");
        assert!(style_lines.join("\n").contains("结论"), "bullet style must survive: {style_lines:?}");
    }

    let _ = std::fs::remove_file(&tmp);
}
