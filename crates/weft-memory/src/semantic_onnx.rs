//! Pluggable local CPU ONNX semantic embedding encoder (zero GPU usage, zero KV cache eviction).
//!
//! Auto-discovers `embeddinggemma-300m-q4` (512d Matryoshka, `model_q4.onnx` + `model_q4.onnx_data`)
//! first and falls back seamlessly to `multilingual-e5-small` (384d qint8). Every vector is keyed
//! by `(owner_id, kind, id, model_id)` in SQLite so model upgrades backfill cleanly without
//! dimension collisions.

pub use crate::semantic_spec::*;

use ort::session::builder::GraphOptimizationLevel;
use ort::session::Session;
use ort::value::Tensor;
use serde::Serialize;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock};
use tokenizers::{PaddingParams, PaddingStrategy, Tokenizer, TruncationParams};

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct SemanticDiagnostics {
    pub ready: bool,
    pub reason: &'static str,
    pub model_id: Option<String>,
    pub model_dir: Option<PathBuf>,
    pub dylib_path: Option<PathBuf>,
    pub last_error: Option<String>,
}

pub struct OnnxSemanticEncoder {
    spec: SemanticModelSpec,
    tokenizer: Mutex<Tokenizer>,
    session: Mutex<Session>,
    has_token_type_ids: bool,
    sentence_emb_output_idx: Option<usize>,
    model_dir: PathBuf,
}

static ORT_INIT_PATH: Mutex<Option<PathBuf>> = Mutex::new(None);
static LAST_INIT_ERROR: Mutex<Option<String>> = Mutex::new(None);
static GLOBAL_ENCODER: OnceLock<Mutex<Option<Arc<OnnxSemanticEncoder>>>> = OnceLock::new();

fn set_last_init_error(err: Option<String>) {
    let mut guard = LAST_INIT_ERROR.lock().unwrap_or_else(|p| p.into_inner());
    *guard = err;
}

fn get_last_init_error() -> Option<String> {
    LAST_INIT_ERROR.lock().unwrap_or_else(|p| p.into_inner()).clone()
}

fn preflight_probe_ort_dylib(dylib_path: &Path) -> Result<(), String> {
    let meta = std::fs::metadata(dylib_path)
        .map_err(|e| format!("onnxruntime dylib unreadable {}: {e}", dylib_path.display()))?;
    if meta.len() < 4096 {
        return Err(format!("onnxruntime dylib too small/corrupt: {}", dylib_path.display()));
    }
    #[cfg(windows)]
    {
        use std::io::Read;
        use std::os::windows::ffi::OsStrExt;
        extern "system" {
            fn SetThreadErrorMode(new_mode: u32, old_mode: *mut u32) -> i32;
            fn LoadLibraryW(lp_lib_file_name: *const u16) -> *mut std::ffi::c_void;
            fn GetProcAddress(h_module: *mut std::ffi::c_void, lp_proc_name: *const i8) -> *mut std::ffi::c_void;
            fn FreeLibrary(h_lib_module: *mut std::ffi::c_void) -> i32;
        }
        let mut hdr = [0u8; 2];
        std::fs::File::open(dylib_path)
            .and_then(|mut f| f.read_exact(&mut hdr))
            .map_err(|e| format!("failed to read PE header {}: {e}", dylib_path.display()))?;
        if &hdr != b"MZ" {
            return Err(format!("invalid PE/DLL header in {}", dylib_path.display()));
        }
        let wide: Vec<u16> = dylib_path.as_os_str().encode_wide().chain(Some(0)).collect();
        let mut prev_mode = 0u32;
        unsafe {
            SetThreadErrorMode(0x0001 | 0x8000, &mut prev_mode);
            let handle = LoadLibraryW(wide.as_ptr());
            SetThreadErrorMode(prev_mode, std::ptr::null_mut());
            if handle.is_null() {
                return Err(format!(
                    "failed to load onnxruntime dylib {}: {}",
                    dylib_path.display(),
                    std::io::Error::last_os_error()
                ));
            }
            let sym = GetProcAddress(handle, b"OrtGetApiBase\0".as_ptr().cast());
            FreeLibrary(handle);
            if sym.is_null() {
                return Err(format!("OrtGetApiBase symbol missing in {}", dylib_path.display()));
            }
        }
    }
    #[cfg(unix)]
    {
        use std::ffi::CString;
        use std::io::Read;
        use std::os::unix::ffi::OsStrExt;
        extern "C" {
            fn dlopen(filename: *const std::os::raw::c_char, flags: std::os::raw::c_int) -> *mut std::ffi::c_void;
            fn dlsym(handle: *mut std::ffi::c_void, symbol: *const std::os::raw::c_char) -> *mut std::ffi::c_void;
            fn dlclose(handle: *mut std::ffi::c_void) -> std::os::raw::c_int;
        }
        let mut hdr = [0u8; 4];
        std::fs::File::open(dylib_path)
            .and_then(|mut f| f.read_exact(&mut hdr))
            .map_err(|e| format!("failed to read shared library header {}: {e}", dylib_path.display()))?;
        #[cfg(target_os = "linux")]
        if &hdr != b"\x7fELF" {
            return Err(format!("invalid ELF shared library header in {}", dylib_path.display()));
        }
        #[cfg(target_os = "macos")]
        {
            let magic = u32::from_be_bytes(hdr);
            let valid_macho = matches!(
                magic,
                0xFEED_FACE | 0xFEED_FACF | 0xCEFA_EDFE | 0xCFFA_EDFE | 0xCAFE_BABE | 0xBEBA_FECA
            );
            if !valid_macho {
                return Err(format!("invalid Mach-O dylib header in {}", dylib_path.display()));
            }
        }
        let c_path = CString::new(dylib_path.as_os_str().as_bytes())
            .map_err(|e| format!("invalid dylib path {}: {e}", dylib_path.display()))?;
        #[cfg(target_os = "macos")]
        const RTLD_FLAGS: std::os::raw::c_int = 0x1 | 0x4; // RTLD_LAZY | RTLD_LOCAL
        #[cfg(not(target_os = "macos"))]
        const RTLD_FLAGS: std::os::raw::c_int = 0x1; // RTLD_LAZY (RTLD_LOCAL is 0)
        unsafe {
            let handle = dlopen(c_path.as_ptr(), RTLD_FLAGS);
            if handle.is_null() {
                return Err(format!("failed to dlopen onnxruntime dylib {}", dylib_path.display()));
            }
            let sym = dlsym(handle, b"OrtGetApiBase\0".as_ptr().cast());
            dlclose(handle);
            if sym.is_null() {
                return Err(format!("OrtGetApiBase symbol missing in {}", dylib_path.display()));
            }
        }
    }
    Ok(())
}

fn ensure_ort_initialized(dylib_path: &Path) -> Result<(), String> {
    let mut guard = ORT_INIT_PATH.lock().unwrap_or_else(|p| p.into_inner());
    if guard.is_some() {
        return Ok(());
    }
    if let Err(msg) = preflight_probe_ort_dylib(dylib_path) {
        set_last_init_error(Some(msg.clone()));
        return Err(msg);
    }
    match ort::init_from(dylib_path) {
        Ok(builder) => {
            let _ = builder.with_name("mweft-semantic").commit();
            *guard = Some(dylib_path.to_path_buf());
            set_last_init_error(None);
            Ok(())
        }
        Err(e) => {
            let msg = format!("failed to load onnxruntime dylib {}: {e}", dylib_path.display());
            set_last_init_error(Some(msg.clone()));
            Err(msg)
        }
    }
}

fn l2_normalize(v: &mut [f32]) -> Result<(), String> {
    let norm: f32 = v.iter().map(|x| x * x).sum::<f32>().sqrt();
    if !norm.is_finite() || norm <= 1e-6 {
        return Err(format!("non-finite or zero-norm semantic embedding (norm={norm})"));
    }
    for x in v.iter_mut() {
        *x /= norm;
    }
    Ok(())
}

impl OnnxSemanticEncoder {
    /// Auto-detects the model spec inside `model_dir` (EmbeddingGemma Q4 first, then E5-small).
    pub fn load_auto_from_dir(model_dir: &Path, dylib_path: &Path) -> Result<Self, String> {
        let spec = SemanticModelSpec::detect_in_dir(model_dir).ok_or_else(|| {
            format!(
                "no supported ONNX model (embeddinggemma-300m-q4 or multilingual-e5-small) found in {}",
                model_dir.display()
            )
        })?;
        Self::load_from_dir(model_dir, dylib_path, spec)
    }

    pub fn load_from_dir(
        model_dir: &Path,
        dylib_path: &Path,
        spec: SemanticModelSpec,
    ) -> Result<Self, String> {
        ensure_ort_initialized(dylib_path)?;
        let onnx_path = model_dir.join(spec.onnx_filename);
        if !onnx_path.is_file() {
            return Err(format!(
                "expected ONNX model '{}' missing in {}",
                spec.onnx_filename,
                model_dir.display()
            ));
        }
        if let Some(ext_name) = spec.external_data_filename {
            let ext_path = model_dir.join(ext_name);
            if !ext_path.is_file() {
                return Err(format!(
                    "external weights '{}' missing in {}",
                    ext_name,
                    model_dir.display()
                ));
            }
        }
        let tok_path = model_dir.join("tokenizer.json");
        if !tok_path.is_file() {
            return Err(format!("tokenizer.json missing in {}", model_dir.display()));
        }

        let mut tokenizer = Tokenizer::from_file(&tok_path)
            .map_err(|e| format!("failed to load tokenizer: {e}"))?;
        let _ = tokenizer.with_truncation(Some(TruncationParams {
            max_length: spec.max_length,
            ..Default::default()
        }));
        tokenizer.with_padding(Some(PaddingParams {
            strategy: PaddingStrategy::BatchLongest,
            pad_id: spec.pad_token_id,
            pad_token: spec.pad_token.to_string(),
            ..Default::default()
        }));

        let session = Session::builder()
            .map_err(|e| format!("ort session builder failed: {e}"))?
            .with_optimization_level(GraphOptimizationLevel::Level3)
            .map_err(|e| format!("ort opt level failed: {e}"))?
            .with_intra_threads(spec.intra_threads.max(1))
            .map_err(|e| format!("ort intra_threads failed: {e}"))?
            .with_inter_threads(1)
            .map_err(|e| format!("ort inter_threads failed: {e}"))?
            .commit_from_file(&onnx_path)
            .map_err(|e| format!("failed to load ONNX model {}: {e}", onnx_path.display()))?;

        let has_token_type_ids = session.inputs().iter().any(|i| i.name() == "token_type_ids");
        let sentence_emb_output_idx = session
            .outputs()
            .iter()
            .position(|o| o.name() == "sentence_embedding");

        Ok(Self {
            spec,
            tokenizer: Mutex::new(tokenizer),
            session: Mutex::new(session),
            has_token_type_ids,
            sentence_emb_output_idx,
            model_dir: model_dir.to_path_buf(),
        })
    }

    pub fn spec(&self) -> &SemanticModelSpec {
        &self.spec
    }
    pub fn model_id(&self) -> &str {
        self.spec.model_id
    }
    pub fn dim(&self) -> usize {
        self.spec.dim
    }
    pub fn model_dir(&self) -> &Path {
        &self.model_dir
    }

    pub fn encode_query(&self, query: &str) -> Result<Vec<f32>, String> {
        let mut vecs = self.encode_batch(&[query], true)?;
        vecs.pop().ok_or_else(|| "empty embedding output".into())
    }

    pub fn encode_passages(&self, passages: &[&str]) -> Result<Vec<Vec<f32>>, String> {
        self.encode_batch(passages, false)
    }

    pub fn encode_batch(&self, texts: &[&str], is_query: bool) -> Result<Vec<Vec<f32>>, String> {
        if texts.is_empty() {
            return Ok(Vec::new());
        }
        let prefix = if is_query {
            self.spec.query_prefix
        } else {
            self.spec.passage_prefix
        };
        let prefixed: Vec<String> = texts.iter().map(|t| format!("{prefix}{}", t.trim())).collect();

        let encodings = {
            let tok = self
                .tokenizer
                .lock()
                .map_err(|_| "tokenizer lock poisoned".to_string())?;
            tok.encode_batch(prefixed, true)
                .map_err(|e| format!("tokenizer encode_batch failed: {e}"))?
        };

        let batch = encodings.len();
        let seq_len = encodings.first().map(|e| e.len()).unwrap_or(0);
        if seq_len == 0 {
            return Err("zero-length token sequence".into());
        }

        let mut input_ids = Vec::with_capacity(batch * seq_len);
        let mut attention_mask = Vec::with_capacity(batch * seq_len);
        for enc in &encodings {
            for &id in enc.get_ids() {
                input_ids.push(id as i64);
            }
            for &m in enc.get_attention_mask() {
                attention_mask.push(m as i64);
            }
        }

        let ids_tensor = Tensor::from_array(([batch, seq_len], input_ids))
            .map_err(|e| format!("ids tensor failed: {e}"))?;
        let mask_tensor = Tensor::from_array(([batch, seq_len], attention_mask.clone()))
            .map_err(|e| format!("mask tensor failed: {e}"))?;

        let mut sess = self
            .session
            .lock()
            .map_err(|_| "ort session lock poisoned".to_string())?;
        let outputs = if self.has_token_type_ids {
            let type_tensor = Tensor::from_array(([batch, seq_len], vec![0i64; batch * seq_len]))
                .map_err(|e| format!("token_type_ids tensor failed: {e}"))?;
            sess.run(ort::inputs![
                "input_ids" => ids_tensor,
                "attention_mask" => mask_tensor,
                "token_type_ids" => type_tensor,
            ])
            .map_err(|e| format!("ort run failed: {e}"))?
        } else {
            sess.run(ort::inputs![
                "input_ids" => ids_tensor,
                "attention_mask" => mask_tensor,
            ])
            .map_err(|e| format!("ort run failed: {e}"))?
        };

        match self.spec.pooling {
            PoolingMode::SentenceEmbedding { mrl_dim } => {
                let out_idx = self
                    .sentence_emb_output_idx
                    .unwrap_or_else(|| usize::from(outputs.len() > 1));
                let (shape, data) = outputs[out_idx]
                    .try_extract_tensor::<f32>()
                    .map_err(|e| format!("extract sentence_embedding tensor failed: {e}"))?;
                if shape.len() != 2 || shape[0] as usize != batch {
                    return Err(format!(
                        "expected 2D sentence_embedding [{batch}, hidden], got shape {:?}",
                        shape
                    ));
                }
                let hidden = shape[1] as usize;
                let keep = mrl_dim.map(|d| d.min(hidden)).unwrap_or(hidden);
                if keep != self.spec.dim || hidden < keep {
                    return Err(format!(
                        "sentence_embedding dim mismatch: hidden={hidden}, keep={keep}, spec.dim={}",
                        self.spec.dim
                    ));
                }
                let mut results = Vec::with_capacity(batch);
                for b in 0..batch {
                    let start = b * hidden;
                    let mut v = data[start..start + keep].to_vec();
                    l2_normalize(&mut v)?;
                    results.push(v);
                }
                Ok(results)
            }
            PoolingMode::MeanPool => {
                let (shape, data) = outputs[0]
                    .try_extract_tensor::<f32>()
                    .map_err(|e| format!("extract output tensor failed: {e}"))?;
                if shape.len() != 3 {
                    return Err(format!("expected 3D hidden state, got shape {:?}", shape));
                }
                let (out_batch, out_seq, hidden) =
                    (shape[0] as usize, shape[1] as usize, shape[2] as usize);
                if out_batch != batch || out_seq != seq_len || hidden != self.spec.dim {
                    return Err(format!(
                        "unexpected output shape {:?} (expected [{batch}, {seq_len}, {}])",
                        shape, self.spec.dim
                    ));
                }
                let mut results = Vec::with_capacity(batch);
                for b in 0..batch {
                    let mut pooled = vec![0.0f32; hidden];
                    let mut mask_sum = 0.0f32;
                    for t in 0..seq_len {
                        let m = attention_mask[b * seq_len + t] as f32;
                        if m <= 0.0 {
                            continue;
                        }
                        mask_sum += m;
                        let base = (b * seq_len + t) * hidden;
                        for d in 0..hidden {
                            pooled[d] += data[base + d] * m;
                        }
                    }
                    let denom = mask_sum.max(1e-6);
                    for v in &mut pooled {
                        *v /= denom;
                    }
                    l2_normalize(&mut pooled)?;
                    results.push(pooled);
                }
                Ok(results)
            }
        }
    }
}

fn load_and_store_global_encoder(data_dir: Option<&Path>) -> Option<Arc<OnnxSemanticEncoder>> {
    let slot = GLOBAL_ENCODER.get_or_init(|| Mutex::new(None));
    let Some((model_dir, spec)) = discover_model_spec_and_dir(data_dir) else {
        return None;
    };
    let Some(dylib_path) = discover_ort_dylib(&model_dir, data_dir) else {
        return None;
    };
    match OnnxSemanticEncoder::load_from_dir(&model_dir, &dylib_path, spec) {
        Ok(enc) => {
            let arc = Arc::new(enc);
            *slot.lock().unwrap_or_else(|p| p.into_inner()) = Some(arc.clone());
            set_last_init_error(None);
            tracing::info!(
                "Loaded local CPU ONNX semantic model '{}' ({}d) from {}",
                arc.model_id(),
                arc.dim(),
                model_dir.display()
            );
            Some(arc)
        }
        Err(err) => {
            set_last_init_error(Some(err.clone()));
            tracing::warn!(
                "Local CPU ONNX semantic encoder unavailable (falling back to lexical/hash): {err}"
            );
            None
        }
    }
}

/// Lazily loads and caches the process-wide CPU ONNX semantic encoder if model + DLL exist.
pub fn try_global_onnx_encoder(data_dir: Option<&Path>) -> Option<Arc<OnnxSemanticEncoder>> {
    let slot = GLOBAL_ENCODER.get_or_init(|| Mutex::new(None));
    if let Some(ref enc) = *slot.lock().unwrap_or_else(|p| p.into_inner()) {
        return Some(enc.clone());
    }
    load_and_store_global_encoder(data_dir)
}

/// Hot-reloads the process-wide ONNX semantic encoder (e.g. immediately after model pack download).
pub fn reload_global_onnx_encoder(data_dir: Option<&Path>) -> Option<Arc<OnnxSemanticEncoder>> {
    let slot = GLOBAL_ENCODER.get_or_init(|| Mutex::new(None));
    set_last_init_error(None);
    let loaded = load_and_store_global_encoder(data_dir);
    if loaded.is_none() {
        *slot.lock().unwrap_or_else(|p| p.into_inner()) = None;
    }
    loaded
}

/// Non-blocking diagnostics describing why the ONNX semantic encoder is ready or unavailable.
pub fn semantic_encoder_diagnostics(data_dir: Option<&Path>) -> SemanticDiagnostics {
    let slot = GLOBAL_ENCODER.get_or_init(|| Mutex::new(None));
    if let Some(ref enc) = *slot.lock().unwrap_or_else(|p| p.into_inner()) {
        let dylib = ORT_INIT_PATH.lock().unwrap_or_else(|p| p.into_inner()).clone();
        return SemanticDiagnostics {
            ready: true,
            reason: "ready",
            model_id: Some(enc.model_id().to_string()),
            model_dir: Some(enc.model_dir().to_path_buf()),
            dylib_path: dylib,
            last_error: None,
        };
    }
    let Some((model_dir, spec)) = discover_model_spec_and_dir(data_dir) else {
        return SemanticDiagnostics {
            ready: false,
            reason: "missing_model",
            model_id: None,
            model_dir: None,
            dylib_path: None,
            last_error: get_last_init_error(),
        };
    };
    let Some(dylib_path) = discover_ort_dylib(&model_dir, data_dir) else {
        return SemanticDiagnostics {
            ready: false,
            reason: "missing_ort_dll",
            model_id: Some(spec.model_id.to_string()),
            model_dir: Some(model_dir),
            dylib_path: None,
            last_error: get_last_init_error(),
        };
    };
    SemanticDiagnostics {
        ready: false,
        reason: "load_failed",
        model_id: Some(spec.model_id.to_string()),
        model_dir: Some(model_dir),
        dylib_path: Some(dylib_path),
        last_error: get_last_init_error(),
    }
}

pub fn dot_f32_le(query_vec: &[f32], blob: &[u8]) -> f32 {
    if blob.len() != query_vec.len() * 4 {
        return 0.0;
    }
    let mut dot = 0.0f32;
    for (i, chunk) in blob.chunks_exact(4).enumerate() {
        let val = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
        dot += query_vec[i] * val;
    }
    dot.clamp(0.0, 1.0)
}

pub fn encode_slice_f32_le(v: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(v.len() * 4);
    for &x in v {
        out.extend_from_slice(&x.to_le_bytes());
    }
    out
}

#[cfg(test)]
#[path = "semantic_onnx_tests.rs"]
mod tests;
