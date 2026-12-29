//! Domain types for the MemoWeft-parity World graph, Evidence truth layer,
//! 3-permission fail-closed currentness gate, commitments, and observed health revisions.

use crate::world_maturity::CognitionMaturity;
use serde::{Deserialize, Serialize};
use serde_json::Value;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EpistemicOwner {
    #[default]
    User,
    Shared,
    Agent,
    World,
}

impl EpistemicOwner {
    pub const fn as_code(self) -> u8 {
        match self {
            Self::User => 0,
            Self::Shared => 1,
            Self::Agent => 2,
            Self::World => 3,
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::User => "user",
            Self::Shared => "shared",
            Self::Agent => "agent",
            Self::World => "world",
        }
    }

    pub fn from_cognition_fields(
        target_kind: &str,
        perspective_kind: &str,
        speaker_kind: &str,
        content_type: &str,
    ) -> Self {
        let tk = target_kind.trim().to_ascii_lowercase();
        let pk = perspective_kind.trim().to_ascii_lowercase();
        let sk = speaker_kind.trim().to_ascii_lowercase();
        let ct = content_type.trim().to_ascii_lowercase();
        if tk == "world" || matches!(ct.as_str(), "world_knowledge" | "worldview") {
            return Self::World;
        }
        if matches!(
            ct.as_str(),
            "shared_moment" | "assistant_commitment" | "agreement" | "commitment" | "relational_bond"
        ) {
            return Self::Shared;
        }
        if tk == "assistant"
            || pk == "assistant_reflection"
            || sk == "assistant"
            || matches!(
                ct.as_str(),
                "agent_craft" | "agent_taste" | "agent_worldview"
            )
        {
            return Self::Agent;
        }
        Self::User
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ModelTier {
    Local,
    Cloud,
}

impl Default for ModelTier {
    fn default() -> Self {
        Self::Local
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CurrentnessSurface {
    Formation,
    Recall,
    Export,
    TrustLocal,
    TrustCloud,
    ModelCloud,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct WorldPermissions {
    pub allow_local_read: bool,
    pub allow_cloud_read: bool,
    pub allow_inference: bool,
}

impl WorldPermissions {
    pub const fn standard() -> Self {
        Self {
            allow_local_read: true,
            allow_cloud_read: true,
            allow_inference: true,
        }
    }

    pub const fn local_only() -> Self {
        Self {
            allow_local_read: true,
            allow_cloud_read: false,
            allow_inference: true,
        }
    }

    pub const fn observed_health(allow_cloud_read: bool) -> Self {
        Self {
            allow_local_read: true,
            allow_cloud_read,
            allow_inference: false,
        }
    }
}

impl Default for WorldPermissions {
    fn default() -> Self {
        Self::standard()
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct WorldEvidence {
    pub id: String,
    pub source_kind: String,
    pub host_id: String,
    pub origin_id: Option<String>,
    pub session_id: Option<String>,
    pub message_id: Option<String>,
    pub occurred_at: String,
    pub recorded_at: String,
    pub raw_content: String,
    pub summary: String,
    pub raw_content_hash: String,
    pub permissions: WorldPermissions,
    pub corrects_evidence_id: Option<String>,
    pub preceding_ai_context: Option<String>,
    pub deleted_at: Option<String>,
}

#[derive(Debug, Clone, Default)]
pub struct RecordEvidenceInput {
    pub id: Option<String>,
    pub source_kind: String,
    pub host_id: Option<String>,
    pub origin_id: Option<String>,
    pub session_id: Option<String>,
    pub message_id: Option<String>,
    pub occurred_at: Option<String>,
    pub raw_content: String,
    pub summary: Option<String>,
    pub permissions: Option<WorldPermissions>,
    pub corrects_evidence_id: Option<String>,
    pub preceding_ai_context: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct WorldEntity {
    pub id: String,
    pub kind: String,
    pub canonical_name: String,
    pub disambiguator: String,
    pub aliases: Vec<String>,
    pub evidence_ids: Vec<String>,
    pub invalid_at: Option<String>,
    pub created_at: String,
    pub updated_at: String,
}

#[derive(Debug, Clone, Default)]
pub struct UpsertEntityInput {
    pub id: Option<String>,
    pub kind: String,
    pub canonical_name: String,
    pub disambiguator: Option<String>,
    pub aliases: Vec<String>,
    pub evidence_ids: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct WorldRelationship {
    pub id: String,
    pub source_entity_id: String,
    pub source_name: String,
    pub target_entity_id: String,
    pub target_name: String,
    pub relation_type: String,
    pub content: String,
    pub bidirectional: bool,
    pub status: String,
    pub valid_from: Option<String>,
    pub valid_to: Option<String>,
    pub formed_by: String,
    pub confidence: f64,
    pub cred_status: String,
    pub evidence_ids: Vec<String>,
    pub invalid_at: Option<String>,
    pub created_at: String,
    pub updated_at: String,
}

#[derive(Debug, Clone, Default)]
pub struct UpsertRelationshipInput {
    pub id: Option<String>,
    pub source_entity_id: String,
    pub target_entity_id: String,
    pub relation_type: String,
    pub content: String,
    pub bidirectional: bool,
    pub valid_from: Option<String>,
    pub valid_to: Option<String>,
    pub formed_by: Option<String>,
    pub confidence: Option<f64>,
    pub cred_status: Option<String>,
    pub evidence_ids: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct WorldEvent {
    pub id: String,
    pub event_type: String,
    pub content: String,
    pub occurred_at: Option<String>,
    pub time_expression: Option<String>,
    pub participants: Vec<String>,
    pub objects: Vec<String>,
    pub facets: Value,
    pub formed_by: String,
    pub confidence: f64,
    pub cred_status: String,
    pub evidence_ids: Vec<String>,
    pub invalid_at: Option<String>,
    pub created_at: String,
    pub updated_at: String,
}

#[derive(Debug, Clone, Default)]
pub struct RecordEventInput {
    pub id: Option<String>,
    pub event_type: Option<String>,
    pub content: String,
    pub occurred_at: Option<String>,
    pub time_expression: Option<String>,
    pub participants: Vec<String>,
    pub objects: Vec<String>,
    pub facets: Option<Value>,
    pub formed_by: Option<String>,
    pub confidence: Option<f64>,
    pub evidence_ids: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct WorldCognition {
    pub id: String,
    pub target_kind: String,
    pub target_id: String,
    pub target_name: String,
    pub perspective_kind: String,
    pub perspective_entity_ids: Vec<String>,
    pub speaker_kind: String,
    pub content: String,
    pub content_type: String,
    pub scope: String,
    pub status: String,
    pub valid_at: Option<String>,
    pub invalid_at: Option<String>,
    pub superseded_by_id: Option<String>,
    pub transition_reason: Option<String>,
    pub structured_claim: Value,
    pub formed_by: String,
    pub confidence: f64,
    pub cred_status: String,
    pub pinned: bool,
    #[serde(default)]
    pub recall_count: u32,
    #[serde(default)]
    pub feedback_score: f64,
    #[serde(default)]
    pub maturity: CognitionMaturity,
    pub evidence_ids: Vec<String>,
    pub evidence_quotes: Vec<String>,
    pub created_at: String,
    pub updated_at: String,
}

#[derive(Debug, Clone, Default)]
pub struct UpsertCognitionInput {
    pub id: Option<String>,
    pub target_kind: Option<String>,
    pub target_id: Option<String>,
    pub perspective_kind: Option<String>,
    pub perspective_entity_ids: Vec<String>,
    pub speaker_kind: Option<String>,
    pub content: String,
    pub content_type: Option<String>,
    pub scope: Option<String>,
    pub valid_at: Option<String>,
    pub structured_claim: Option<Value>,
    pub formed_by: Option<String>,
    pub confidence: Option<f64>,
    pub cred_status: Option<String>,
    pub pinned: bool,
    pub evidence_ids: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct WorldCommitment {
    pub id: String,
    pub conversation_id: String,
    pub episode_id: String,
    pub assistant_message_id: Option<String>,
    pub kind: String,
    pub content: String,
    pub raw_quote: String,
    pub dependency_evidence_ids: Vec<String>,
    pub status: String,
    pub invalidated_reason: Option<String>,
    pub created_at: String,
    pub updated_at: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ObservedEvidenceInput {
    pub source_key: String,
    pub version: String,
    pub content: String,
    pub occurred_at: String,
    pub valid_at: String,
    pub valid_until: Option<String>,
    pub permissions: WorldPermissions,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ObservedReceipt {
    pub source_hash: String,
    pub evidence_id: Option<String>,
    pub result_state: String,
    pub before_revision: u64,
    pub after_revision: u64,
    pub world_revision: u64,
    pub model_call_count: u32,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct WorldRecallBundle {
    pub current_cognitions: Vec<WorldCognition>,
    pub historical_cognitions: Vec<WorldCognition>,
    pub relationships: Vec<WorldRelationship>,
    pub events: Vec<WorldEvent>,
    pub commitments: Vec<WorldCommitment>,
    pub evidence_quotes: Vec<WorldEvidence>,
}
