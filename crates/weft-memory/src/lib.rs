//! Pure-Rust M-Weft Memory Engine (SQLite WAL + FTS5 + 256-dim semantic vector recall).
//! Provides three-layer memory storage, Ebbinghaus retention & link graph, secret isolation,
//! auto-healing personal portraits, autonomous idle consolidation, and cleanup queue.

pub mod associations;
mod associations_build;
mod channel_context;
pub(crate) mod cloud_privacy;
mod consolidation;
pub mod distill;
mod durable;
mod episodes;
mod episodes_search;
pub(crate) mod excerpt;
pub mod galaxy;
mod galaxy_detail;
mod forget;
pub(crate) mod lexical;
mod recall_evidence;
mod recall_format;
pub mod recall_packet;
mod recall_reinforce;
pub mod recall_router;
mod search;
pub mod search_options;
pub mod session_channel;
pub mod semantic_forget;
pub mod semantic_index;
pub mod semantic_onnx;
pub mod semantic_spec;
pub mod spatial_layout;
mod sphere;
pub mod suppression;
pub mod vectors;
pub mod world_admission;
pub mod world_cleanse;
pub mod world_compiler;
mod world_compiler_schema;
pub mod world_compiler_session;
pub mod world_currentness;
pub mod world_evolution;
mod world_export;
pub mod world_forget;
pub mod world_jobs;
pub mod world_management;
pub mod world_maturity;
pub mod world_mcp_ops;
pub mod world_observed;
pub mod world_query;
pub(crate) mod world_recall_hydrate;
pub(crate) mod world_recall_rank;
pub mod world_reflection;
pub mod world_store;
pub mod world_types;

pub use associations::{SkeletonEdge, StarAssociationEdge, StarAssociationsResponse};
pub use recall_packet::{
    ExpandedContextTurn, RecallBudgetStats, RecallPacket, RecalledAdjacentTurn,
    RecalledCognitionEntry, RecalledCommitmentEntry, RecalledEventEntry, RecalledEvidenceTurn,
    RecalledHistoricalEntry, RecalledMemoryEntry, RecalledRelationshipEntry,
    RECALL_PACKET_SCHEMA_VERSION,
};
pub use search_options::{
    normalize_date_bound_iso, parse_date_bound_ms, MemorySearchOptions,
    ACTIVE_SEARCH_DEFAULT_CONTEXT_TURNS, INITIAL_RECALL_DEFAULT_CONTEXT_TURNS, MAX_CONTEXT_TURNS,
};
pub use suppression::ForgetReport;
pub use world_mcp_ops::{
    MuteCognitionResult, MutedCognitionSnapshot, WorldGraphAssociation, WorldGraphStats,
    WorldGraphSummary,
};
pub use world_cleanse::{
    CleanseAction, CleanseApplyReport, CleanseCandidate, CleanseDetail, CleansePlan,
    SecretPurgeReport,
};
pub use world_evolution::{CognitionEvolutionView, EvolutionEvidenceQuote, EvolutionTransition};
pub use world_jobs::{FormationJob, FormationQueueSnapshot, WorldClarification};
pub use world_maturity::{
    CognitionFeedbackInput, CognitionFeedbackResult, CognitionMaturity, FeedbackKind,
};
pub use world_reflection::{
    PreparedReflectionPrompt, ReflectionCluster, ReflectionOutput, ReflectionSourceCognition,
};
pub use world_types::{
    CurrentnessSurface, EpistemicOwner, ModelTier, ObservedEvidenceInput, ObservedReceipt,
    RecordEvidenceInput, RecordEventInput, UpsertCognitionInput, UpsertEntityInput,
    UpsertRelationshipInput, WorldCognition, WorldCommitment, WorldEntity, WorldEvent,
    WorldEvidence, WorldPermissions, WorldRecallBundle, WorldRelationship,
};

use regex::Regex;
use serde::{Deserialize, Serialize};
use std::sync::LazyLock;
use thiserror::Error;
use weft_core::{ConsolidationLog, ConsolidationState, MemoryLayer};
use weft_storage::{StorageError, WeftDb};

pub(crate) static EPISODE_PREFIX_STRIP_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"^「[^」]{1,40}」(?:中提到|说过)[:：]\s*").unwrap());
pub(crate) static SAID_PREFIX_STRIP_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"^说过[:：]\s*").unwrap());
pub(crate) static TRUNCATED_YEAR_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"^年生(?:[，,、\s]|$)").unwrap());
pub(crate) static SIM_CLEAN_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r#"[\s，。！？,.!?、；;：:（）()【】\[\]《》「」“”"'`~～·\-—/]+"#).unwrap()
});

#[derive(Debug, Error)]
pub enum MemoryError {
    #[error("storage error: {0}")]
    Storage(#[from] StorageError),
    #[error("sqlite error: {0}")]
    Sqlite(#[from] rusqlite::Error),
    #[error("json error: {0}")]
    Json(#[from] serde_json::Error),
    #[error("rejected by quality gate ({code}): {message}")]
    QualityRejected { code: &'static str, message: String },
    #[error("memory item not found")]
    NotFound,
    #[error("memory revision conflict (expected {expected}, current {current})")]
    RevisionConflict { expected: u64, current: u64 },
    #[error("invalid request: {0}")]
    InvalidRequest(String),
}

#[derive(Debug, Clone, Default, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct AddManualInput {
    pub text: String,
    pub layer: Option<MemoryLayer>,
    pub topic: Option<String>,
    pub pinned: Option<bool>,
    pub tags: Option<Vec<String>>,
    pub explicit: Option<bool>,
    pub source_session_id: Option<String>,
    pub source_channel: Option<String>,
    pub allow_local_read: Option<bool>,
    pub allow_cloud_read: Option<bool>,
    pub allow_inference: Option<bool>,
}

#[derive(Debug, Clone, Default, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PatchMemoryInput {
    pub text: Option<String>,
    pub pinned: Option<bool>,
    pub muted: Option<bool>,
    pub tags: Option<Vec<String>>,
    pub topic: Option<String>,
    pub agent_note: Option<String>,
    pub allow_local_read: Option<bool>,
    pub allow_cloud_read: Option<bool>,
    pub allow_inference: Option<bool>,
}

#[derive(Debug, Clone, Default, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct RecordEpisodeInput {
    pub session_id: String,
    pub session_title: Option<String>,
    pub user_text: String,
    pub assistant_text: Option<String>,
    pub channel: Option<String>,
    pub occurred_at: Option<String>,
    pub event_id: Option<String>,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct SmartCleanCandidate {
    pub id: String,
    pub kind: String,
    pub text: String,
    pub reason: String,
    pub suggested_text: Option<String>,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct ConsolidationRunResult {
    pub report: ConsolidationLog,
    pub consolidation: ConsolidationState,
}

#[derive(Clone)]
pub struct MemoryService {
    db: WeftDb,
    data_dir: Option<std::path::PathBuf>,
}

impl MemoryService {
    pub fn new(db: WeftDb) -> Self {
        Self { db, data_dir: None }
    }

    pub fn with_data_dir(db: WeftDb, data_dir: std::path::PathBuf) -> Self {
        Self { db, data_dir: Some(data_dir) }
    }

    pub fn db(&self) -> &WeftDb {
        &self.db
    }

    pub fn data_dir(&self) -> Option<&std::path::Path> {
        self.data_dir.as_deref()
    }

    pub fn semantic_encoder(&self) -> Option<std::sync::Arc<semantic_onnx::OnnxSemanticEncoder>> {
        semantic_onnx::try_global_onnx_encoder(self.data_dir.as_deref())
    }

    pub fn reload_semantic_encoder(&self) -> Option<std::sync::Arc<semantic_onnx::OnnxSemanticEncoder>> {
        semantic_onnx::reload_global_onnx_encoder(self.data_dir.as_deref())
    }

    pub fn semantic_diagnostics(&self) -> semantic_onnx::SemanticDiagnostics {
        semantic_onnx::semantic_encoder_diagnostics(self.data_dir.as_deref())
    }

    pub fn index_semantic_batch(&self, owner_id: &str, batch_limit: usize) -> Result<usize, MemoryError> {
        let Some(enc) = self.semantic_encoder() else {
            return Ok(0);
        };
        self.db
            .with_conn(|conn| {
                semantic_index::index_pending_semantic_vectors(conn, owner_id, &enc, batch_limit)
                    .map_err(|e| weft_storage::StorageError::Io(std::io::Error::other(e)))
            })
            .map_err(Into::into)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use weft_core::RetentionStage;

    const OWNER: &str = "owner-rust-test-1";

    #[test]
    fn memory_engine_full_lifecycle_sphere_consolidation_and_secret_isolation() {
        let db = WeftDb::open_in_memory().unwrap();
        let svc = MemoryService::new(db);

        let m1 = svc
            .add_manual(
                OWNER,
                AddManualInput {
                    text: "2000年生，偏爱纯白克制审美与深空沉浸模式".to_string(),
                    pinned: Some(true),
                    tags: Some(vec!["偏好".to_string()]),
                    ..Default::default()
                },
            )
            .unwrap();
        let m2 = svc
            .add_manual(
                OWNER,
                AddManualInput {
                    text: "M-Weft 架构重构采用纯 Rust 引擎与 Tauri 2 桌面壳".to_string(),
                    tags: Some(vec!["工作".to_string()]),
                    ..Default::default()
                },
            )
            .unwrap();
        let m_secret = svc
            .add_manual(
                OWNER,
                AddManualInput {
                    text: "私有订阅 https://example.invalid/s/FakeTokenAbCd1234/shadowrocket"
                        .to_string(),
                    ..Default::default()
                },
            )
            .unwrap();
        assert!(m_secret.secret);

        assert!(svc
            .record_episode(
                OWNER,
                RecordEpisodeInput {
                    session_id: "s1".to_string(),
                    user_text: "点错了，你继续".to_string(),
                    ..Default::default()
                },
            )
            .unwrap()
            .is_none());

        let ep = svc
            .record_episode(
                OWNER,
                RecordEpisodeInput {
                    session_id: "s1".to_string(),
                    session_title: Some("架构讨论".to_string()),
                    user_text: "把整个项目用 Rust 重构并在独立分支做性能对比".to_string(),
                    assistant_text: Some(
                        "## ✅ 方案\n| 模块 | 状态 |\n|---|---|\n| **weft-memory** | 完成 |"
                            .to_string(),
                    ),
                    ..Default::default()
                },
            )
            .unwrap()
            .unwrap();
        assert!(!ep.assistant_outcome.contains("|---|"));
        assert!(!ep.assistant_outcome.contains("**"));

        let sphere = svc.build_sphere(OWNER, 400, true).unwrap();
        assert_eq!(sphere.items.len(), 3);
        assert_eq!(sphere.episodes.len(), 1);
        let bullets = &sphere.portrait.as_ref().unwrap().bullets;
        assert!(bullets.iter().any(|b| b.contains("2000年生")));
        assert!(bullets.iter().all(|b| !b.contains("FakeTokenAbCd1234")));

        let hits = svc.search_memories(OWNER, "Rust", 10).unwrap();
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].id, m2.id);

        // Semantic paraphrase recall finds white-UI preference even without exact substring
        let sem_hits = svc.search_memories(OWNER, "纯白极简界面喜好", 10).unwrap();
        assert!(!sem_hits.is_empty());
        assert_eq!(sem_hits[0].id, m1.id);

        svc.patch_item(
            OWNER,
            "manual",
            &m2.id,
            PatchMemoryInput {
                muted: Some(true),
                ..Default::default()
            },
        )
        .unwrap();
        let active = svc.activate_item(OWNER, "manual", &m2.id).unwrap();
        assert_eq!(active.retention_stage, RetentionStage::Active);
        assert!(active.recall_count >= 1);

        let cons = svc.run_consolidation_now(OWNER, true).unwrap();
        assert_eq!(cons.consolidation.logs.len(), 1);

        let q = svc
            .enqueue_cleanup(
                OWNER,
                vec![(
                    "manual".to_string(),
                    m1.id.clone(),
                    "测试节点 root / SuperSecret88!".to_string(),
                    "清理测试".to_string(),
                )],
                false,
            )
            .unwrap();
        assert_eq!(q.summary.succeeded, 1);
        assert!(!q.items[0].text_preview.contains("SuperSecret88!"));

        // Vector cleanup verified: deleted m1 is no longer indexed
        let count: i64 = svc
            .db()
            .with_conn(|c| {
                c.query_row(
                    "SELECT COUNT(*) FROM memory_vectors WHERE owner_id = ?1 AND id = ?2",
                    rusqlite::params![OWNER, m1.id],
                    |r| r.get(0),
                )
                .map_err(Into::into)
            })
            .unwrap();
        assert_eq!(count, 0);
    }
}
