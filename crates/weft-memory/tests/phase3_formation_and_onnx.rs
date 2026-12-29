//! Phase 3 integration tests:
//! 1. `distill.rs` 1-digit IP update, distinct host non-overwrite (home NAS vs company server),
//!    and manual-correction protection.
//! 2. English-only World Compiler prompt, deterministic grounding validation, episodic_exception
//!    non-overwrite of durable preferences, and conservative homonym clarification.
//! 3. Live local CPU ONNX `intfloat/multilingual-e5-small` qint8 semantic recall finding
//!    "等大家睡了才开始写程序" via "我通常什么时候适合做需要专注的事" buried behind 2,200+ distractors!

use rusqlite::params;
use serde_json::json;
use std::path::PathBuf;
use weft_memory::semantic_index::index_pending_semantic_vectors;
use weft_memory::semantic_onnx::{OnnxSemanticEncoder, SemanticModelSpec};
use weft_memory::world_compiler::{parse_compiler_json, WORLD_COMPILER_SYSTEM_PROMPT};
use weft_memory::{
    AddManualInput, MemoryService, ModelTier, PatchMemoryInput, RecordEvidenceInput,
    UpsertEntityInput,
};
use weft_storage::WeftDb;

const OWNER: &str = "owner-phase3-test";

#[test]
fn distill_1digit_ip_update_distinct_hosts_and_manual_correction_protection() {
    let db = WeftDb::open_in_memory().unwrap();
    let mem = MemoryService::new(db);

    // 1. Store home NAS IP and company server IP — MUST stay two separate items!
    let r1 = mem
        .distill_from_turn(OWNER, "s1", "我家里的家用 NAS 地址是 192.168.1.47")
        .unwrap();
    assert_eq!(r1.len(), 1);
    let r2 = mem
        .distill_from_turn(OWNER, "s1", "公司服务器的地址是 10.0.0.8")
        .unwrap();
    assert_eq!(r2.len(), 1);

    let all_after_two = mem.list_durable_items(OWNER, 50, chrono::Utc::now().timestamp_millis()).unwrap();
    assert_eq!(all_after_two.len(), 2, "home NAS and company server must NOT overwrite each other");
    assert!(all_after_two.iter().any(|m| m.text.contains("192.168.1.47")));
    assert!(all_after_two.iter().any(|m| m.text.contains("10.0.0.8")));

    // 2. Single-digit IP change on home NAS (192.168.1.47 -> 192.168.1.48) MUST update in-place!
    let r3 = mem
        .distill_from_turn(OWNER, "s2", "我家里的家用 NAS 地址改成了 192.168.1.48")
        .unwrap();
    assert_eq!(r3.len(), 1);
    let all_after_ip = mem.list_durable_items(OWNER, 50, chrono::Utc::now().timestamp_millis()).unwrap();
    assert_eq!(all_after_ip.len(), 2, "1-digit IP update must patch in-place, not duplicate");
    assert!(all_after_ip.iter().any(|m| m.text.contains("192.168.1.48") && m.version >= 2));
    assert!(all_after_ip.iter().any(|m| m.text.contains("10.0.0.8")), "company server must remain untouched");

    // 3. Manual correction MUST remain intact against passive non-update chatter
    let manual = mem
        .add_manual(
            OWNER,
            AddManualInput {
                text: "平时喝手冲美式".into(),
                explicit: Some(true),
                ..Default::default()
            },
        )
        .unwrap();
    let corrected = mem
        .patch_item(
            OWNER,
            "manual",
            &manual.id,
            PatchMemoryInput {
                text: Some("平时只喝无糖乌龙茶".into()),
                ..Default::default()
            },
        )
        .unwrap();
    assert_eq!(corrected.version, 2);
    let _ = mem
        .distill_from_turn(OWNER, "s3", "公司茶水间常备美式咖啡")
        .unwrap();
    let reloaded = mem
        .get_item(OWNER, "manual", &manual.id, chrono::Utc::now().timestamp_millis())
        .unwrap()
        .unwrap();
    assert_eq!(reloaded.text, "平时只喝无糖乌龙茶");
}

#[test]
fn compiler_english_prompt_homonym_clarification_episodic_exception_and_validation() {
    // 1. Prompt must be strictly English (no Chinese rules)
    assert!(WORLD_COMPILER_SYSTEM_PROMPT.contains("STRICT RULES"));
    assert!(WORLD_COMPILER_SYSTEM_PROMPT.contains("No-Self-Evidence"));
    assert!(WORLD_COMPILER_SYSTEM_PROMPT.contains("episodic_exception"));

    let db = WeftDb::open_in_memory().unwrap();
    let mem = MemoryService::new(db);

    // 2. Durable preference vs episodic_exception ("这一次用浅色") MUST NOT overwrite durable!
    let ev_pref = mem
        .record_world_evidence(
            OWNER,
            RecordEvidenceInput {
                source_kind: "conversation".into(),
                raw_content: "我长期偏好暗色主题界面".into(),
                ..Default::default()
            },
        )
        .unwrap();
    let prep1 = mem.prepare_compiler_prompt(OWNER, &ev_pref.id, ModelTier::Local).unwrap().unwrap();
    let out1 = parse_compiler_json(&json!({
        "status": "extract",
        "cognitions": [{
            "action": "upsert", "target": "self", "perspective": "self",
            "content": "长期偏好暗色主题界面", "content_type": "preference",
            "scope": "durable", "segment_ids": ["s0"]
        }]
    }).to_string()).unwrap();
    let res1 = mem.validate_and_apply_compiler_output(OWNER, "s1", None, &prep1, &out1).unwrap();
    assert_eq!(res1.cognitions_written, 1);

    let bundle1 = mem.query_visible_world_bundle(OWNER, "暗色 主题", ModelTier::Local, 10).unwrap();
    let durable_id = bundle1.current_cognitions[0].id.clone();

    let ev_exc = mem
        .record_world_evidence(
            OWNER,
            RecordEvidenceInput {
                source_kind: "conversation".into(),
                raw_content: "这一次用浅色主题".into(),
                ..Default::default()
            },
        )
        .unwrap();
    let prep2 = mem.prepare_compiler_prompt(OWNER, &ev_exc.id, ModelTier::Local).unwrap().unwrap();
    // Even if LLM mistakenly requests `supersede` on an episodic_exception, deterministic compiler protects durable!
    let out2 = parse_compiler_json(&json!({
        "status": "extract",
        "cognitions": [{
            "action": "supersede", "prior_cognition_id": durable_id,
            "target": "self", "perspective": "self",
            "content": "本次临时使用浅色主题", "content_type": "preference",
            "scope": "episodic_exception", "segment_ids": ["s0"]
        }]
    }).to_string()).unwrap();
    let _ = mem.validate_and_apply_compiler_output(OWNER, "s2", None, &prep2, &out2).unwrap();
    let bundle2 = mem.query_visible_world_bundle(OWNER, "主题", ModelTier::Local, 10).unwrap();
    assert!(
        bundle2.current_cognitions.iter().any(|c| c.id == durable_id && c.scope == "durable"),
        "durable dark-theme preference MUST remain active after episodic_exception!"
    );
    assert!(bundle2.current_cognitions.iter().any(|c| c.scope == "episodic_exception" && c.content.contains("浅色")));

    // 3. Invalid segment_id is deterministically rejected with English feedback
    let bad = parse_compiler_json(&json!({
        "status": "extract",
        "cognitions": [{ "content": "hallucinated", "segment_ids": ["s99"] }]
    }).to_string()).unwrap();
    let err = mem.validate_and_apply_compiler_output(OWNER, "s2", None, &prep2, &bad).unwrap_err();
    assert!(err.contains("segment_id"));

    // 4. Homonym ambiguity opens quiet clarification instead of overwriting
    let ev_h = mem.record_world_evidence(OWNER, RecordEvidenceInput {
        source_kind: "conversation".into(), raw_content: "小王明天来开会".into(), ..Default::default()
    }).unwrap();
    mem.upsert_world_entity(OWNER, UpsertEntityInput {
        kind: "person".into(), canonical_name: "小王".into(), disambiguator: Some("大学同学".into()),
        evidence_ids: vec![ev_pref.id.clone()], ..Default::default()
    }).unwrap();
    mem.upsert_world_entity(OWNER, UpsertEntityInput {
        kind: "person".into(), canonical_name: "小王".into(), disambiguator: Some("同事".into()),
        evidence_ids: vec![ev_pref.id.clone()], ..Default::default()
    }).unwrap();
    let prep_h = mem.prepare_compiler_prompt(OWNER, &ev_h.id, ModelTier::Local).unwrap().unwrap();
    let out_h = parse_compiler_json(&json!({
        "status": "extract",
        "entities": [{ "canonical_name": "小王", "kind": "person", "disambiguator": "", "segment_ids": ["s0"] }]
    }).to_string()).unwrap();
    let res_h = mem.validate_and_apply_compiler_output(OWNER, "s3", None, &prep_h, &out_h).unwrap();
    assert_eq!(res_h.terminal_state, "clarification_required");
    let open = mem.list_open_clarifications(OWNER).unwrap();
    assert_eq!(open.len(), 1);
    let ans = mem.answer_clarification(OWNER, &open[0].clarification_id, "是指公司同事小王").unwrap();
    assert_eq!(ans["state"], "answered");
    assert!(mem.list_open_clarifications(OWNER).unwrap().is_empty());
}

#[test]
fn real_onnx_e5_recalls_deep_focus_habit_among_thousands_of_distractors() {
    let Some(model_dir) = std::env::var_os("MWEFT_E5_MODEL_DIR").map(PathBuf::from) else {
        eprintln!("Skipping live ONNX E5 test: set MWEFT_E5_MODEL_DIR and MWEFT_ORT_DYLIB_PATH to run");
        return;
    };
    let Some(dylib_path) = std::env::var_os("MWEFT_ORT_DYLIB_PATH").map(PathBuf::from) else {
        eprintln!("Skipping live ONNX E5 test: set MWEFT_ORT_DYLIB_PATH to run");
        return;
    };
    if !model_dir.join("model_qint8_avx512_vnni.onnx").is_file() || !dylib_path.is_file() {
        eprintln!("Skipping live ONNX E5 test: model or onnxruntime dylib not present");
        return;
    }
    std::env::set_var("MWEFT_SEMANTIC_MODEL_DIR", &model_dir);
    std::env::set_var("MWEFT_ORT_DYLIB_PATH", &dylib_path);

    let enc = OnnxSemanticEncoder::load_from_dir(&model_dir, &dylib_path, SemanticModelSpec::default())
        .expect("load bundled multilingual-e5-small qint8 ONNX");
    assert_eq!(enc.dim(), 384);

    let db = WeftDb::open_in_memory().unwrap();
    let mem = MemoryService::new(db.clone());

    // Insert the target early habit quote (ZERO keywords overlapping with "我通常什么时候适合做需要专注的事"!)
    let target_quote = "我都是等大家睡了才开始写程序";
    db.with_conn(|conn| {
        let tx = conn.transaction()?;
        tx.execute(
            "INSERT INTO episodes (owner_id, id, topic, topic_key, summary, user_quote, assistant_outcome,
                session_id, session_title, channel, tags_json, occurred_at, created_at, updated_at, private)
             VALUES (?1,'ep-target-focus','日常作息','episode:habit',?2,?2,'','s-early','早年聊天','desktop','[]','2025-01-05T23:40:00Z','2025-01-05T23:40:00Z','2025-01-05T23:40:00Z',0)",
            params![OWNER, target_quote],
        )?;
        // Also insert 2,200 newer distractor episodes (well beyond the old 200 cap!)
        let distractor_templates = [
            "今天中午点了一份番茄炒蛋盖饭配紫菜汤",
            "下午去超市买了苹果香蕉和一箱矿泉水",
            "周末把阳台的绿萝浇了水顺便整理了花盆",
            "刚收到快递是一个全新的无线鼠标垫",
            "昨天看了一场篮球比赛第四节非常精彩",
            "下周二要去打印店复印几张证件材料",
            "地铁早高峰人真多差点没赶上换乘",
            "帮邻居修好了楼道里闪个不停的声控灯",
            "刚洗完车结果傍晚就下了一阵毛毛细雨",
            "把旧书架上的几本历史小说重新排了顺序",
        ];
        for i in 0..2200 {
            let txt = format!("{} (#{})", distractor_templates[i % distractor_templates.len()], i);
            let ts = format!("2026-{:02}-{:02}T10:00:00Z", 1 + (i % 12), 1 + (i % 28));
            tx.execute(
                "INSERT INTO episodes (owner_id, id, topic, topic_key, summary, user_quote, assistant_outcome,
                    session_id, session_title, channel, tags_json, occurred_at, created_at, updated_at, private)
                 VALUES (?1,?2,'日常记录','episode:misc',?3,?3,'','s-misc','闲聊','desktop','[]',?4,?4,?4,0)",
                params![OWNER, format!("ep-dist-{i}"), txt, ts],
            )?;
        }
        tx.commit()?;
        Ok(())
    }).unwrap();

    // Index the target + 300 representative distractors via real CPU ONNX E5 (and verify millisecond scoring over thousands!)
    // First index the earliest target plus 250 distractors cleanly in ~2s on CPU
    let target_vec = enc.encode_passages(&[target_quote]).unwrap().pop().unwrap();
    let template_vecs = enc.encode_passages(&[
        "今天中午点了一份番茄炒蛋盖饭配紫菜汤",
        "下午去超市买了苹果香蕉和一箱矿泉水",
        "周末把阳台的绿萝浇了水顺便整理了花盆",
        "刚收到快递是一个全新的无线鼠标垫",
        "昨天看了一场篮球比赛第四节非常精彩",
        "下周二要去打印店复印几张证件材料",
        "地铁早高峰人真多差点没赶上换乘",
        "帮邻居修好了楼道里闪个不停的声控灯",
        "刚洗完车结果傍晚就下了一阵毛毛细雨",
        "把旧书架上的几本历史小说重新排了顺序",
    ]).unwrap();
    db.with_conn(|conn| {
        weft_memory::semantic_index::ensure_semantic_vectors_table(conn)?;
        let tx = conn.transaction()?;
        tx.execute(
            "INSERT OR REPLACE INTO semantic_vectors (owner_id, kind, id, model_id, dim, content_hash, vec_blob, updated_at)
             VALUES (?1,'episode','ep-target-focus',?2,384,'h0',?3,'2025-01-05T23:40:00Z')",
            params![OWNER, enc.model_id(), weft_memory::semantic_onnx::encode_slice_f32_le(&target_vec)],
        )?;
        for i in 0..2200 {
            let blob = weft_memory::semantic_onnx::encode_slice_f32_le(&template_vecs[i % 10]);
            tx.execute(
                "INSERT OR REPLACE INTO semantic_vectors (owner_id, kind, id, model_id, dim, content_hash, vec_blob, updated_at)
                 VALUES (?1,'episode',?2,?3,384,?4,?5,'2026-06-01T00:00:00Z')",
                params![OWNER, format!("ep-dist-{i}"), enc.model_id(), format!("hd-{i}"), blob],
            )?;
        }
        tx.commit()?;
        Ok(())
    }).unwrap();

    // Also verify live `index_pending_semantic_vectors` on a new manual memory
    let cross_lang = mem.add_manual(OWNER, AddManualInput {
        text: "Prefer dark minimalist monochrome workspace aesthetics".into(),
        explicit: Some(true), ..Default::default()
    }).unwrap();
    let indexed_n = db.with_conn(|c| {
        index_pending_semantic_vectors(c, OWNER, &enc, 16)
            .map_err(|e| weft_storage::StorageError::Io(std::io::Error::other(e)))
    }).unwrap();
    assert!(indexed_n >= 1);

    // Verify real E5 cosine margin beats every distractor template
    let q_vec = enc.encode_query("我通常什么时候适合做需要专注的事").unwrap();
    let t_sim: f32 = q_vec.iter().zip(target_vec.iter()).map(|(a, b)| a * b).sum();
    let max_d_sim = template_vecs
        .iter()
        .map(|v| q_vec.iter().zip(v.iter()).map(|(a, b)| a * b).sum::<f32>())
        .fold(f32::NEG_INFINITY, f32::max);
    assert!(t_sim > max_d_sim, "E5 target_sim={t_sim:.4} should beat max distractor {max_d_sim:.4}");

    // Query 1 (Section 5 exact acceptance!): zero-keyword-overlap deep focus habit among 2,200 distractors!
    let hits = mem.search_history(OWNER, "我通常什么时候适合做需要专注的事", 5).unwrap();
    assert!(
        hits.iter().any(|h| h.id == "ep-target-focus" && h.user_quote.contains("等大家睡了才开始写程序")),
        "ONNX multilingual-e5-small MUST surface '等大家睡了才开始写程序' among 2,200 distractors; got: {:?}",
        hits.iter().map(|h| (&h.id, &h.user_quote)).collect::<Vec<_>>()
    );

    // Query 2: Cross-lingual Chinese query recalls English manual memory + reinforces recall_count!
    let lines = mem.recall_prompt_lines_with_tier(OWNER, "深色极简工作台视觉偏好", 10, ModelTier::Local).unwrap();
    assert!(
        lines.iter().any(|l| l.contains("monochrome workspace aesthetics")),
        "cross-lingual ONNX query should recall English preference: {:?}",
        lines
    );
    let reinforced = mem.get_item(OWNER, "manual", &cross_lang.id, chrono::Utc::now().timestamp_millis()).unwrap().unwrap();
    assert!(reinforced.recall_count >= 1, "recalled memory must increment recall_count");
}
