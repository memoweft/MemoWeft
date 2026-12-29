//! Pluggable semantic model specifications and auto-discovery for local CPU ONNX recall.
//!
//! Supports `embeddinggemma-300m-q4` (512d Matryoshka, `model_q4.onnx` + `model_q4.onnx_data`)
//! first with seamless fallback to `multilingual-e5-small` (384d qint8). Strictly excludes
//! `model_quantized.onnx` (Q8), which causes 1.34 GB RSS spikes on CPU.

use std::path::{Path, PathBuf};

pub const DEFAULT_GEMMA_Q4_MODEL_ID: &str =
    "onnx-community/embeddinggemma-300m-ONNX:q4:mrl512:l2:512";
pub const DEFAULT_GEMMA_Q4_DIM: usize = 512;
pub const GEMMA_Q4_DIR_NAME: &str = "embeddinggemma-300m-q4";

pub const DEFAULT_E5_MODEL_ID: &str =
    "intfloat/multilingual-e5-small@614241f622f53c4eeff9890bdc4f31cfecc418b3:qint8:mean:l2:512";
pub const DEFAULT_E5_DIM: usize = 384;
pub const E5_SMALL_DIR_NAME: &str = "multilingual-e5-small";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PoolingMode {
    /// Mean-pool non-masked tokens from 3D `last_hidden_state` (`[batch, seq, dim]`) + L2 normalize.
    MeanPool,
    /// Read 2D `sentence_embedding` (`[batch, hidden]`), optionally truncate to `mrl_dim`, + L2 normalize.
    SentenceEmbedding { mrl_dim: Option<usize> },
}

#[derive(Debug, Clone, PartialEq)]
pub struct SemanticModelSpec {
    pub model_id: &'static str,
    pub dir_name: &'static str,
    pub onnx_filename: &'static str,
    pub external_data_filename: Option<&'static str>,
    pub dim: usize,
    pub max_length: usize,
    pub pad_token_id: u32,
    pub pad_token: &'static str,
    pub intra_threads: usize,
    pub query_prefix: &'static str,
    pub passage_prefix: &'static str,
    pub pooling: PoolingMode,
    pub episode_min_score: f32,
    pub search_min_score: f32,
    pub world_min_score: f32,
    pub score_gain: f32,
}

impl SemanticModelSpec {
    /// EmbeddingGemma-300M Q4 (Matryoshka 512d): 96.7% R@1 / 100% R@3, 11.3ms p50, 364 MB RSS.
    pub fn embeddinggemma_q4() -> Self {
        Self {
            model_id: DEFAULT_GEMMA_Q4_MODEL_ID,
            dir_name: GEMMA_Q4_DIR_NAME,
            onnx_filename: "model_q4.onnx",
            external_data_filename: Some("model_q4.onnx_data"),
            dim: DEFAULT_GEMMA_Q4_DIM,
            max_length: 512,
            pad_token_id: 0,
            pad_token: "<pad>",
            intra_threads: 4,
            query_prefix: "task: search result | query: ",
            passage_prefix: "title: none | text: ",
            pooling: PoolingMode::SentenceEmbedding { mrl_dim: Some(DEFAULT_GEMMA_Q4_DIM) },
            episode_min_score: 0.45,
            search_min_score: 0.40,
            world_min_score: 0.42,
            score_gain: 180.0,
        }
    }

    /// Multilingual E5-small qint8 (384d): legacy lightweight fallback model.
    pub fn e5_small() -> Self {
        Self {
            model_id: DEFAULT_E5_MODEL_ID,
            dir_name: E5_SMALL_DIR_NAME,
            onnx_filename: "model_qint8_avx512_vnni.onnx",
            external_data_filename: None,
            dim: DEFAULT_E5_DIM,
            max_length: 512,
            pad_token_id: 1,
            pad_token: "<pad>",
            intra_threads: 2,
            query_prefix: "query: ",
            passage_prefix: "passage: ",
            pooling: PoolingMode::MeanPool,
            episode_min_score: 0.78,
            search_min_score: 0.76,
            world_min_score: 0.76,
            score_gain: 320.0,
        }
    }

    /// Ordered preference list: EmbeddingGemma Q4 first, then Multilingual E5-small.
    pub fn all_by_priority() -> [Self; 2] {
        [Self::embeddinggemma_q4(), Self::e5_small()]
    }

    pub fn from_model_id(model_id: &str) -> Option<Self> {
        let low = model_id.to_ascii_lowercase();
        if low.contains("embeddinggemma-300m") && low.contains("q4") {
            Some(Self::embeddinggemma_q4())
        } else if low.contains("multilingual-e5-small") {
            Some(Self::e5_small())
        } else {
            None
        }
    }

    pub fn from_dir_name(dir_name: &str) -> Option<Self> {
        match dir_name.trim() {
            GEMMA_Q4_DIR_NAME => Some(Self::embeddinggemma_q4()),
            E5_SMALL_DIR_NAME => Some(Self::e5_small()),
            _ => None,
        }
    }

    /// True when all required assets exist and no `.downloading` sentinel is present.
    pub fn is_complete_in_dir(&self, dir: &Path) -> bool {
        !is_downloading_dir(dir) && self.has_required_files(dir)
    }

    /// Checks whether all required model assets exist in `dir` (ignoring `.downloading`).
    pub fn has_required_files(&self, dir: &Path) -> bool {
        dir.join(self.onnx_filename).is_file()
            && dir.join("tokenizer.json").is_file()
            && self.external_data_filename.map_or(true, |ext| dir.join(ext).is_file())
    }

    /// Auto-detects the matching spec inside `dir`, preferring EmbeddingGemma Q4 over E5-small.
    /// Never matches `model_quantized.onnx` (Q8).
    pub fn detect_in_dir(dir: &Path) -> Option<Self> {
        Self::all_by_priority().into_iter().find(|s| s.is_complete_in_dir(dir))
    }

    /// Calibrated hybrid-ranking bonus aligned with lexical BM25 scores across model score spans.
    pub fn ranking_bonus(&self, cosine: f32, min_score: f32) -> f64 {
        if cosine >= min_score { ((cosine - min_score) * self.score_gain) as f64 + 2.0 } else { 0.0 }
    }

    /// High-precision cosine threshold for cross-lingual / paraphrased semantic forget sweeps.
    /// Higher than recall thresholds so unrelated memories (e.g. oolong tea vs cold backup HDD)
    /// are never collaterally touched.
    pub fn forget_min_score(&self) -> f32 {
        if self.dim >= 512 {
            (self.search_min_score + 0.08).max(0.50)
        } else {
            (self.search_min_score + 0.05).min(0.92)
        }
    }
}

impl Default for SemanticModelSpec {
    fn default() -> Self { Self::e5_small() }
}

pub(crate) fn is_downloading_dir(dir: &Path) -> bool {
    dir.join(".downloading").exists()
}

pub fn discover_model_spec_and_dir_in(
    env_dir: Option<&Path>,
    data_dir: Option<&Path>,
    exe_dir: Option<&Path>,
) -> Option<(PathBuf, SemanticModelSpec)> {
    if let Some(ed) = env_dir {
        if let Some(spec) = SemanticModelSpec::detect_in_dir(ed) {
            return Some((ed.to_path_buf(), spec));
        }
        for spec in SemanticModelSpec::all_by_priority() {
            let sub = ed.join(spec.dir_name);
            if spec.is_complete_in_dir(&sub) {
                return Some((sub, spec));
            }
        }
    }

    let mut roots: Vec<PathBuf> = Vec::new();
    if let Some(dd) = data_dir { roots.push(dd.join("models")); }
    if let Some(dir) = exe_dir {
        roots.push(dir.join("resources").join("models"));
        roots.push(dir.join("models"));
    }

    for spec in SemanticModelSpec::all_by_priority() {
        for root in &roots {
            let sub = root.join(spec.dir_name);
            if spec.is_complete_in_dir(&sub) { return Some((sub, spec)); }
            if spec.is_complete_in_dir(root) { return Some((root.clone(), spec)); }
        }
    }
    None
}

pub fn discover_model_spec_and_dir(data_dir: Option<&Path>) -> Option<(PathBuf, SemanticModelSpec)> {
    let env_dir = std::env::var("MWEFT_SEMANTIC_MODEL_DIR")
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .map(PathBuf::from);
    let exe_dir = std::env::current_exe().ok().and_then(|e| e.parent().map(Path::to_path_buf));
    discover_model_spec_and_dir_in(env_dir.as_deref(), data_dir, exe_dir.as_deref())
}

pub fn discover_model_dir_in(
    env_dir: Option<&Path>,
    data_dir: Option<&Path>,
    exe_dir: Option<&Path>,
) -> Option<PathBuf> {
    discover_model_spec_and_dir_in(env_dir, data_dir, exe_dir).map(|(dir, _)| dir)
}

pub fn discover_model_dir(data_dir: Option<&Path>) -> Option<PathBuf> {
    discover_model_spec_and_dir(data_dir).map(|(dir, _)| dir)
}

pub fn platform_ort_dylib_names() -> &'static [&'static str] {
    #[cfg(target_os = "windows")]
    {
        &["onnxruntime.dll"]
    }
    #[cfg(target_os = "macos")]
    {
        &["libonnxruntime.dylib"]
    }
    #[cfg(all(unix, not(target_os = "macos")))]
    {
        &["libonnxruntime.so"]
    }
}

pub fn discover_ort_dylib_in(
    env_dlls: &[PathBuf],
    model_dir: &Path,
    data_dir: Option<&Path>,
    exe_dir: Option<&Path>,
) -> Option<PathBuf> {
    let mut dirs: Vec<PathBuf> = Vec::new();
    dirs.push(model_dir.to_path_buf());
    if let Some(parent) = model_dir.parent() {
        dirs.push(parent.to_path_buf());
    }
    if let Some(dd) = data_dir {
        for rel in [
            dd.join("models").join(GEMMA_Q4_DIR_NAME),
            dd.join("models").join(E5_SMALL_DIR_NAME),
            dd.join("models"),
            dd.to_path_buf(),
        ] {
            dirs.push(rel);
        }
    }
    if let Some(dir) = exe_dir {
        for rel in [
            dir.join("resources").join("models").join(GEMMA_Q4_DIR_NAME),
            dir.join("resources").join("models").join(E5_SMALL_DIR_NAME),
            dir.join("resources").join("models"),
            dir.join("resources"),
            dir.to_path_buf(),
            dir.join("models").join(GEMMA_Q4_DIR_NAME),
            dir.join("models").join(E5_SMALL_DIR_NAME),
            dir.join("models"),
        ] {
            dirs.push(rel);
        }
    }

    let mut candidates: Vec<PathBuf> = env_dlls.to_vec();
    for dir in dirs {
        for name in platform_ort_dylib_names() {
            candidates.push(dir.join(name));
        }
    }
    candidates.into_iter().find(|p| p.is_file() && !p.parent().is_some_and(is_downloading_dir))
}

pub fn discover_ort_dylib(model_dir: &Path, data_dir: Option<&Path>) -> Option<PathBuf> {
    let mut env_dlls = Vec::new();
    for key in ["MWEFT_ORT_DYLIB_PATH", "ORT_DYLIB_PATH"] {
        if let Ok(val) = std::env::var(key) {
            if !val.trim().is_empty() { env_dlls.push(PathBuf::from(val.trim())); }
        }
    }
    let exe_dir = std::env::current_exe().ok().and_then(|e| e.parent().map(Path::to_path_buf));
    discover_ort_dylib_in(&env_dlls, model_dir, data_dir, exe_dir.as_deref())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn discovers_platform_ort_dylib_and_respects_downloading_sentinel() {
        let base = std::env::temp_dir().join(format!(
            "memoweft-ort-discover-{}",
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap_or_default()
                .as_nanos()
        ));
        let model_dir = base.join("models").join(GEMMA_Q4_DIR_NAME);
        std::fs::create_dir_all(&model_dir).unwrap();

        let dylib_name = platform_ort_dylib_names()[0];
        let dylib_path = model_dir.join(dylib_name);
        std::fs::write(&dylib_path, b"placeholder").unwrap();

        assert_eq!(
            discover_ort_dylib_in(&[], &model_dir, Some(&base), None),
            Some(dylib_path.clone())
        );

        let sentinel = model_dir.join(".downloading");
        std::fs::write(&sentinel, b"1").unwrap();
        assert_eq!(discover_ort_dylib_in(&[], &model_dir, Some(&base), None), None);

        let _ = std::fs::remove_dir_all(&base);
    }
}
