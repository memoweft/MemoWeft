//! Integration & unit tests for EmbeddingGemma-300M Q4 (512d MRL) local CPU ONNX recall.

use rusqlite::params;
use std::path::{Path, PathBuf};
use weft_memory::semantic_index::{
    ensure_semantic_vectors_table, index_pending_semantic_vectors, score_semantic_vectors,
};
use weft_memory::semantic_onnx::{
    dot_f32_le, encode_slice_f32_le, reload_global_onnx_encoder, OnnxSemanticEncoder,
};
use weft_memory::semantic_spec::{
    discover_model_spec_and_dir_in, PoolingMode, SemanticModelSpec, DEFAULT_E5_DIM,
    DEFAULT_E5_MODEL_ID, DEFAULT_GEMMA_Q4_DIM, DEFAULT_GEMMA_Q4_MODEL_ID, E5_SMALL_DIR_NAME,
    GEMMA_Q4_DIR_NAME,
};
use weft_memory::{AddManualInput, MemoryService};
use weft_storage::WeftDb;

const OWNER: &str = "owner-gemma-q4-recall";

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

fn write_files(dir: &Path, names: &[&str]) {
    std::fs::create_dir_all(dir).unwrap();
    for name in names { std::fs::write(dir.join(name), b"stub").unwrap(); }
}

#[test]
fn spec_calibrated_thresholds_and_ranking_bonus_align_across_models() {
    let gemma = SemanticModelSpec::embeddinggemma_q4();
    let e5 = SemanticModelSpec::e5_small();

    assert_eq!(gemma.dim, DEFAULT_GEMMA_Q4_DIM);
    assert_eq!(gemma.dim, 512);
    assert!(gemma.model_id.contains("embeddinggemma-300m"));
    assert_eq!(gemma.dir_name, GEMMA_Q4_DIR_NAME);
    assert_eq!(gemma.onnx_filename, "model_q4.onnx");
    assert_eq!(gemma.external_data_filename, Some("model_q4.onnx_data"));
    assert_eq!((gemma.pad_token_id, gemma.intra_threads), (0, 4));
    assert_eq!(gemma.pooling, PoolingMode::SentenceEmbedding { mrl_dim: Some(512) });
    assert!((gemma.episode_min_score - 0.45).abs() < 1e-6);
    assert!((gemma.search_min_score - 0.40).abs() < 1e-6);
    assert!((gemma.world_min_score - 0.42).abs() < 1e-6);

    assert_eq!(e5.dim, DEFAULT_E5_DIM);
    assert_eq!(e5.dir_name, E5_SMALL_DIR_NAME);
    assert_eq!(e5.onnx_filename, "model_qint8_avx512_vnni.onnx");
    assert_eq!(e5.external_data_filename, None);
    assert_eq!((e5.pad_token_id, e5.intra_threads), (1, 2));
    assert_eq!(e5.pooling, PoolingMode::MeanPool);
    assert!((e5.episode_min_score - 0.78).abs() < 1e-6);
    assert!((e5.search_min_score - 0.76).abs() < 1e-6);
    assert!((e5.world_min_score - 0.76).abs() < 1e-6);

    assert_eq!(gemma.ranking_bonus(0.39, gemma.search_min_score), 0.0);
    assert_eq!(e5.ranking_bonus(0.75, e5.search_min_score), 0.0);
    let gemma_med = gemma.ranking_bonus(0.585, gemma.search_min_score);
    let e5_med = e5.ranking_bonus(0.905, e5.search_min_score);
    assert!((25.0..=55.0).contains(&gemma_med), "gemma median bonus: {gemma_med}");
    assert!((25.0..=55.0).contains(&e5_med), "e5 median bonus: {e5_med}");
}

#[test]
fn spec_auto_detection_prefers_gemma_q4_checks_sentinel_and_rejects_q8() {
    let root = std::env::temp_dir().join(format!("mweft-gemma-spec-{}", uuid::Uuid::new_v4().simple()));
    let (data, exe) = (root.join("data"), root.join("exe"));

    // Q8-only dir MUST be rejected (prevents 1.34 GB RSS regression)
    let q8_dir = root.join("q8-bad");
    write_files(&q8_dir, &["model_quantized.onnx", "model_quantized.onnx_data", "tokenizer.json"]);
    assert!(SemanticModelSpec::detect_in_dir(&q8_dir).is_none());

    // Complete E5 in exe/resources + downloading Gemma in data -> falls back to E5
    let res_e5 = exe.join("resources").join("models").join(E5_SMALL_DIR_NAME);
    let data_gemma = data.join("models").join(GEMMA_Q4_DIR_NAME);
    write_files(&res_e5, &["model_qint8_avx512_vnni.onnx", "tokenizer.json"]);
    write_files(&data_gemma, &["model_q4.onnx", "model_q4.onnx_data", "tokenizer.json", ".downloading"]);
    assert_eq!(discover_model_spec_and_dir_in(None, Some(&data), Some(&exe)), Some((res_e5.clone(), SemanticModelSpec::e5_small())));

    // Removing .downloading promotes EmbeddingGemma Q4 immediately
    std::fs::remove_file(data_gemma.join(".downloading")).unwrap();
    assert_eq!(discover_model_spec_and_dir_in(None, Some(&data), Some(&exe)), Some((data_gemma, SemanticModelSpec::embeddinggemma_q4())));

    // Env override auto-detects E5 when pointed explicitly at an E5 dir
    assert_eq!(discover_model_spec_and_dir_in(Some(&res_e5), Some(&data), Some(&exe)), Some((res_e5, SemanticModelSpec::e5_small())));

    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn live_embeddinggemma_q4_recall_and_multiversion_isolation() {
    let Some((model_dir, dylib_path)) = find_local_gemma_q4_and_ort() else {
        eprintln!("Skipping live EmbeddingGemma-300M Q4 test: local weights or onnxruntime.dll not present");
        return;
    };

    std::env::set_var("MWEFT_SEMANTIC_MODEL_DIR", &model_dir);
    std::env::set_var("MWEFT_ORT_DYLIB_PATH", &dylib_path);

    let enc = OnnxSemanticEncoder::load_auto_from_dir(&model_dir, &dylib_path)
        .expect("auto-load EmbeddingGemma-300M Q4 ONNX");
    assert_eq!(enc.spec().dim, 512);
    assert!(enc.spec().model_id.contains("embeddinggemma-300m"));
    assert_eq!((enc.spec().onnx_filename, enc.spec().intra_threads), ("model_q4.onnx", 4));

    let global = reload_global_onnx_encoder(None).expect("global encoder should reload EmbeddingGemma Q4");
    assert_eq!(global.spec().dim, 512);
    assert_eq!(global.model_id(), DEFAULT_GEMMA_Q4_MODEL_ID);

    let db = WeftDb::open_in_memory().unwrap();
    let mem = MemoryService::new(db.clone());
    let add = |text: &str| {
        mem.add_manual(OWNER, AddManualInput { text: text.to_string(), explicit: Some(true), ..Default::default() }).unwrap()
    };

    let m_focus = add("我都是等大家睡了才开始写程序");
    let m_backup = add("cold backup drive mounted on Z:");
    let m_dark = add("写代码习惯用深色高对比主题");
    for text in [
        "每天上午九点准时参加团队站会同步研发进度",
        "家里主路由器和 NAS 的新内网地址是 10.0.10.20",
        "客厅投影仪做汇报演示时偶尔会临时切回浅色背景",
        "今天中午在楼下吃了番茄炒蛋盖饭配紫菜蛋花汤",
        "下午去超市买了苹果香蕉酸奶和一箱矿泉水",
        "周末给阳台绿萝浇水并顺手整理了花盆和托盘",
        "Mechanical keyboard on the desk uses silent tactile switches",
        "Monthly electricity bill auto-pays from the primary bank card",
        "下周三下午要去体检中心做年度常规抽血检查",
        "把书房旧书架上的几本历史和传记小说重新排了顺序",
    ] {
        let _ = add(text);
    }

    // Seed legacy 384-dim E5-small vectors for the exact same records BEFORE Gemma backfill
    let fake_e5_blob = encode_slice_f32_le(&vec![0.05f32; DEFAULT_E5_DIM]);
    db.with_conn(|conn| {
        ensure_semantic_vectors_table(conn)?;
        for item in [&m_focus, &m_backup, &m_dark] {
            conn.execute(
                "INSERT OR REPLACE INTO semantic_vectors
                    (owner_id, kind, id, model_id, dim, content_hash, vec_blob, updated_at)
                 VALUES (?1,?2,?3,?4,?5,'legacy-e5-hash',?6,'2026-01-01T00:00:00Z')",
                params![OWNER, item.kind, item.id, DEFAULT_E5_MODEL_ID, DEFAULT_E5_DIM as i64, &fake_e5_blob],
            )?;
        }
        Ok(())
    }).unwrap();

    let indexed = db.with_conn(|conn| {
        index_pending_semantic_vectors(conn, OWNER, &enc, 64)
            .map_err(|e| weft_storage::StorageError::Io(std::io::Error::other(e)))
    }).unwrap();
    assert_eq!(indexed, 13, "all 13 manual memories should backfill for EmbeddingGemma Q4");

    // Multi-version isolation: 384d E5 rows + 512d Gemma rows coexist without dimension panic
    let (e5_count, gemma_count): (i64, i64) = db.with_conn(|conn| {
        let e5_n = conn.query_row("SELECT COUNT(*) FROM semantic_vectors WHERE owner_id=?1 AND model_id=?2 AND dim=384", params![OWNER, DEFAULT_E5_MODEL_ID], |r| r.get(0))?;
        let gemma_n = conn.query_row("SELECT COUNT(*) FROM semantic_vectors WHERE owner_id=?1 AND model_id=?2 AND dim=512", params![OWNER, DEFAULT_GEMMA_Q4_MODEL_ID], |r| r.get(0))?;
        Ok((e5_n, gemma_n))
    }).unwrap();
    assert_eq!((e5_count, gemma_count), (3, 13));

    let q_probe = enc.encode_query("dark mode coding preference").unwrap();
    assert_eq!(q_probe.len(), 512);
    assert_eq!(dot_f32_le(&q_probe, &fake_e5_blob), 0.0);

    for (label, query, expected) in [
        ("paraphrase", "我通常什么时候适合做需要专注的事", &m_focus),
        ("CN->EN", "我的冷备份硬盘在哪个盘", &m_backup),
        ("EN->CN", "dark mode coding preference", &m_dark),
    ] {
        let scores = db.with_conn(|c| Ok(score_semantic_vectors(c, OWNER, query, &enc, None, enc.spec().search_min_score).unwrap())).unwrap();
        let hits = mem.search_memories(OWNER, query, 5).unwrap();
        let cos = scores.get(&(expected.kind.clone(), expected.id.clone())).copied();
        println!("[Gemma Q4] {label} Top-1: id={} cos={cos:?} text={:?}", hits.first().map(|m| m.id.as_str()).unwrap_or("-"), hits.first().map(|m| m.text.as_str()).unwrap_or("-"));
        assert!(!hits.is_empty(), "{label} recall returned no hits");
        assert_eq!(hits[0].id, expected.id, "{label} recall must hit Top-1; got {:?}", hits.iter().map(|m| &m.text).collect::<Vec<_>>());
    }
}
