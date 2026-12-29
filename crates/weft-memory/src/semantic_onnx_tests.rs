use super::*;

fn mk_temp_dir(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!(
        "mweft-onnx-test-{tag}-{}-{}",
        std::process::id(),
        uuid::Uuid::new_v4().simple()
    ));
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn write_stub_e5_model(dir: &Path) {
    std::fs::create_dir_all(dir).unwrap();
    std::fs::write(dir.join("model_qint8_avx512_vnni.onnx"), b"stub").unwrap();
    std::fs::write(dir.join("tokenizer.json"), b"{}").unwrap();
}

fn write_stub_gemma_q4_model(dir: &Path, with_external_data: bool) {
    std::fs::create_dir_all(dir).unwrap();
    std::fs::write(dir.join("model_q4.onnx"), b"stub-q4").unwrap();
    if with_external_data {
        std::fs::write(dir.join("model_q4.onnx_data"), b"stub-q4-data").unwrap();
    }
    std::fs::write(dir.join("tokenizer.json"), b"{}").unwrap();
}

#[test]
fn discovers_resources_models_and_skips_downloading_sentinel() {
    let root = mk_temp_dir("discover");
    let data_dir = root.join("data");
    let exe_dir = root.join("exe");
    let res_e5 = exe_dir.join("resources").join("models").join("multilingual-e5-small");
    let exe_models = exe_dir.join("models").join("multilingual-e5-small");
    let dylib_name = platform_ort_dylib_names()[0];
    write_stub_e5_model(&res_e5);
    write_stub_e5_model(&exe_models);
    std::fs::write(exe_dir.join("resources").join(dylib_name), b"dll").unwrap();

    // resources/models beats exe/models
    let (found, spec) = discover_model_spec_and_dir_in(None, Some(&data_dir), Some(&exe_dir)).unwrap();
    assert_eq!(found, res_e5);
    assert_eq!(spec.dir_name, E5_SMALL_DIR_NAME);
    let dll = discover_ort_dylib_in(&[], &found, Some(&data_dir), Some(&exe_dir)).unwrap();
    assert_eq!(dll, exe_dir.join("resources").join(dylib_name));

    // Also verifies resources/models/<direct> discovery when flat layout is used
    let flat_exe = root.join("flat-exe");
    let flat_res = flat_exe.join("resources").join("models");
    write_stub_e5_model(&flat_res);
    std::fs::write(flat_res.join(dylib_name), b"dll").unwrap();
    let flat_found = discover_model_dir_in(None, None, Some(&flat_exe)).unwrap();
    assert_eq!(flat_found, flat_res);
    let flat_dll = discover_ort_dylib_in(&[], &flat_found, None, Some(&flat_exe)).unwrap();
    assert_eq!(flat_dll, flat_res.join(dylib_name));

    // data_dir with .downloading sentinel MUST be skipped in favor of resources/models
    let data_e5 = data_dir.join("models").join("multilingual-e5-small");
    write_stub_e5_model(&data_e5);
    std::fs::write(data_e5.join(".downloading"), b"in-progress").unwrap();
    let found_skip = discover_model_dir_in(None, Some(&data_dir), Some(&exe_dir)).unwrap();
    assert_eq!(found_skip, res_e5, "partial download dir with .downloading must be skipped");

    // Once .downloading is removed, data_dir takes priority over resources/models
    std::fs::remove_file(data_e5.join(".downloading")).unwrap();
    let found_after = discover_model_dir_in(None, Some(&data_dir), Some(&exe_dir)).unwrap();
    assert_eq!(found_after, data_e5);

    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn prefers_embeddinggemma_q4_requires_external_data_and_never_uses_q8() {
    let root = mk_temp_dir("gemma-prio");
    let data_dir = root.join("data");
    let exe_dir = root.join("exe");

    // Seed E5-small in data_dir and incomplete Gemma Q4 (missing model_q4.onnx_data) in resources
    let data_e5 = data_dir.join("models").join(E5_SMALL_DIR_NAME);
    let res_gemma = exe_dir.join("resources").join("models").join(GEMMA_Q4_DIR_NAME);
    write_stub_e5_model(&data_e5);
    write_stub_gemma_q4_model(&res_gemma, false);

    // Incomplete Gemma Q4 MUST fall back cleanly to E5-small
    let (dir1, spec1) = discover_model_spec_and_dir_in(None, Some(&data_dir), Some(&exe_dir)).unwrap();
    assert_eq!(dir1, data_e5);
    assert_eq!(spec1, SemanticModelSpec::e5_small());

    // Once model_q4.onnx_data is added, EmbeddingGemma Q4 beats E5-small
    std::fs::write(res_gemma.join("model_q4.onnx_data"), b"weights").unwrap();
    let (dir2, spec2) = discover_model_spec_and_dir_in(None, Some(&data_dir), Some(&exe_dir)).unwrap();
    assert_eq!(dir2, res_gemma);
    assert_eq!(spec2, SemanticModelSpec::embeddinggemma_q4());

    // A Q8-only directory (`model_quantized.onnx`) MUST be strictly rejected
    let q8_only = root.join("q8-only");
    std::fs::create_dir_all(&q8_only).unwrap();
    std::fs::write(q8_only.join("model_quantized.onnx"), b"q8").unwrap();
    std::fs::write(q8_only.join("model_quantized.onnx_data"), b"q8-data").unwrap();
    std::fs::write(q8_only.join("tokenizer.json"), b"{}").unwrap();
    assert!(SemanticModelSpec::detect_in_dir(&q8_only).is_none());

    // Env override auto-detects Q4 even if Q8 files also sit beside it
    std::fs::write(q8_only.join("model_q4.onnx"), b"q4").unwrap();
    std::fs::write(q8_only.join("model_q4.onnx_data"), b"q4-data").unwrap();
    let (env_dir, env_spec) = discover_model_spec_and_dir_in(Some(&q8_only), None, None).unwrap();
    assert_eq!(env_dir, q8_only);
    assert_eq!(env_spec, SemanticModelSpec::embeddinggemma_q4());

    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn ort_init_failure_does_not_poison_process_for_subsequent_recovery() {
    let root = mk_temp_dir("nonpoison");
    let bad_dll_1 = root.join("corrupt1_onnxruntime.dll");
    let bad_dll_2 = root.join("corrupt2_onnxruntime.dll");
    std::fs::write(&bad_dll_1, b"not-a-valid-pe-dll").unwrap();
    let mut fake_pe = vec![0u8; 8192];
    fake_pe[0..2].copy_from_slice(b"MZ");
    std::fs::write(&bad_dll_2, &fake_pe).unwrap();

    if ORT_INIT_PATH.lock().unwrap_or_else(|p| p.into_inner()).is_none() {
        let err1 = ensure_ort_initialized(&bad_dll_1).unwrap_err();
        assert!(err1.contains("corrupt1_onnxruntime.dll"));
        assert!(ORT_INIT_PATH.lock().unwrap_or_else(|p| p.into_inner()).is_none());
        assert!(get_last_init_error().unwrap_or_default().contains("corrupt1_onnxruntime.dll"));

        let err2 = ensure_ort_initialized(&bad_dll_2).unwrap_err();
        assert!(err2.contains("corrupt2_onnxruntime.dll"), "sticky OnceLock would have returned err1: {err2}");
        assert!(ORT_INIT_PATH.lock().unwrap_or_else(|p| p.into_inner()).is_none());
        assert!(get_last_init_error().unwrap_or_default().contains("corrupt2_onnxruntime.dll"));
    }
    let _ = std::fs::remove_dir_all(&root);
}
