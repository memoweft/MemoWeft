//! Layer 2: Multi-Evidence Inductive Synthesis (Idle Reflection).
//!
//! Discovers clusters of >= 3 independent evidence-backed durable cognitions, computes the
//! fail-closed permission intersection across ALL supporting evidences, prepares concise English
//! JSON reflection prompts, and atomically applies synthesized `higher_order_principle` cognitions.

use crate::semantic_onnx::encode_slice_f32_le;
use crate::world_admission::evaluate_cognition_admission;
use crate::world_currentness::{all_evidence_current, linked_evidence_ids};
use crate::world_query::load_evidence_row;
use crate::world_types::{CurrentnessSurface, EpistemicOwner, ModelTier, WorldEvidence, WorldPermissions};
use crate::{MemoryError, MemoryService};
use chrono::Utc;
use regex::Regex;
use rusqlite::{params, Connection};
use serde::{Deserialize, Serialize};
use serde_json::json;
use std::collections::{BTreeSet, HashMap, HashSet};
use std::sync::LazyLock;
use uuid::Uuid;
use weft_core::crypto::sha256_hex;
use weft_storage::world_schema::advance_world_revision;

const MIN_CLUSTER_EVIDENCES: usize = 3;
const ONNX_CLUSTER_THRESHOLD: f32 = 0.76;
const ONNX_ENTITY_THRESHOLD: f32 = 0.68;
const HASH_CLUSTER_THRESHOLD: f32 = 0.36;

static THINK_BLOCK_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?s)<think>.*?</think>").unwrap());
static CODE_FENCE_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?s)```(?:json)?\s*(.*?)\s*```").unwrap());

/// Concise English system prompt for Dual-Subject Layer 2 inductive synthesis.
pub const WORLD_REFLECTION_SYSTEM_PROMPT: &str = r#"You are M-Weft's Dual-Subject Cognitive Reflection Synthesizer. Output ONLY one valid JSON object (no markdown, no explanation).

STRICT RULES:
1. Genuine Pattern Only: Inspect the clustered durable cognitions and verbatim source quotes (user conversations, observed health trends, or verified web research). Synthesize ONE concise, evidence-grounded insight ONLY when a genuine recurring pattern exists across at least 3 independent evidences. If unrelated, return {"synthesize":false}.
2. Dual-Subject Evolution: Choose `subject` faithfully:
   - `"user"`: higher-order principle describing the user's consistent preference, habit, or value.
   - `"agent_taste"`: M-Weft's own earned aesthetic taste or design sensibility shaped through collaboration.
   - `"agent_craft"`: M-Weft's own outcome-verified engineering or collaboration craft lesson.
   - `"relational_bond"`: recurring tacit understanding or resonance between the user and M-Weft.
   - `"agent_worldview"`: M-Weft's own independent perspective on technology, craft, or the world grounded in shared research & discussions.
3. Anti-Echo-Chamber: Ground ONLY in the supplied external/user evidences; NEVER invent unstated personal facts or medical diagnoses.
4. User Language & Verbatim Terms: Express `principle` in the user's original language (<= 120 characters, 1 clear standalone sentence) preserving exact names/codenames.

OUTPUT JSON SCHEMA:
{
  "synthesize": true | false,
  "subject": "user" | "agent_taste" | "agent_craft" | "relational_bond" | "agent_worldview",
  "principle": "string (required when synthesize=true, in user's original language)",
  "rationale": "string (concise English explanation of the shared pattern)",
  "confidence": 0.86,
  "supporting_evidence_ids": ["ev-..."]
}"#;

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ReflectionSourceCognition {
    pub id: String,
    pub content: String,
    pub content_type: String,
    pub evidence_ids: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ReflectionCluster {
    pub target_kind: String, pub target_id: String, pub perspective_kind: String,
    pub cognitions: Vec<ReflectionSourceCognition>,
    pub evidence_ids: Vec<String>, pub evidence_quotes: Vec<String>,
    pub permissions: WorldPermissions,
}

#[derive(Debug, Clone)]
pub struct PreparedReflectionPrompt {
    pub cluster: ReflectionCluster, pub system_prompt: &'static str, pub user_prompt_json: String,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct ReflectionOutput {
    pub synthesize: bool,
    #[serde(default)] pub subject: Option<String>,
    #[serde(default)] pub principle: Option<String>,
    #[serde(default)] pub rationale: Option<String>,
    #[serde(default)] pub confidence: Option<f64>,
    #[serde(default)] pub supporting_evidence_ids: Vec<String>,
}

struct CandidateNode {
    id: String, target_kind: String, target_id: String, perspective_kind: String,
    content: String, content_type: String, evidence_ids: BTreeSet<String>,
    vec256: [f32; 256], onnx_vec: Option<(String, Vec<f32>)>,
    concepts: HashSet<&'static str>, tokens: HashSet<String>,
}

pub fn parse_reflection_json(raw: &str) -> Result<ReflectionOutput, String> {
    let no_think = THINK_BLOCK_RE.replace_all(raw, "");
    let candidate = if let Some(cap) = CODE_FENCE_RE.captures(&no_think) {
        cap[1].trim().to_string()
    } else if let (Some(s), Some(e)) = (no_think.find('{'), no_think.rfind('}')) {
        no_think[s..=e].trim().to_string()
    } else {
        no_think.trim().to_string()
    };
    serde_json::from_str::<ReflectionOutput>(&candidate)
        .map_err(|e| format!("Invalid reflection JSON: {e}. Return ONLY one valid JSON object."))
}

/// Deterministic CPU-only helper for unit tests ONLY (production uses idle LLM synthesis).
pub fn deterministic_fallback_reflection(cluster: &ReflectionCluster) -> ReflectionOutput {
    if cluster.evidence_ids.len() < MIN_CLUSTER_EVIDENCES || cluster.cognitions.is_empty() {
        return ReflectionOutput { synthesize: false, subject: None, principle: None, rationale: None, confidence: None, supporting_evidence_ids: Vec::new() };
    }
    let joined: Vec<String> = cluster.cognitions.iter().take(3)
        .map(|c| weft_core::truncate_chars(c.content.trim(), 36)).collect();
    ReflectionOutput {
        synthesize: true,
        subject: Some("user".into()),
        principle: Some(format!("Consistent pattern across evidence: {}", joined.join("; "))),
        rationale: Some(format!("Synthesized from {} independent evidences.", cluster.evidence_ids.len())),
        confidence: Some(0.88), supporting_evidence_ids: cluster.evidence_ids.clone(),
    }
}

impl MemoryService {
    /// Discover clusters of >= 3 durable evidence-backed cognitions not yet covered by an
    /// active `higher_order_principle`, enforcing fail-closed permission intersection.
    pub fn find_reflection_candidates(&self, owner_id: &str, tier: ModelTier) -> Result<Vec<ReflectionCluster>, MemoryError> {
        let now = Utc::now().to_rfc3339();
        let preferred_model = self.semantic_encoder().map(|e| e.model_id().to_string());
        Ok(self.db.with_conn(|conn| {
            let sup_terms = crate::suppression::load_active_terms_conn(conn, owner_id);
            let cloud_deny = (tier == ModelTier::Cloud).then(|| crate::cloud_privacy::CloudDenySet::load(conn, owner_id)).transpose()?;
            let existing_sets = load_active_principle_evidence_sets(conn, owner_id)?;
            let onnx_map = load_cognition_onnx_vectors(conn, owner_id, preferred_model.as_deref());

            // Anti-Echo-Chamber: NEVER use prior idle_reflection or assistant-generated cognitions
            // as primary sources to bootstrap another Agent reflection!
            let mut stmt = conn.prepare(
                "SELECT id, target_kind, target_id, perspective_kind, content, content_type
                 FROM world_cognitions
                 WHERE owner_id=?1 AND status IN ('active','current')
                   AND invalid_at IS NULL AND archived_at IS NULL AND muted_at IS NULL
                   AND formed_by != 'idle_reflection'
                   AND speaker_kind != 'assistant'
                   AND content_type NOT IN ('higher_order_principle','agent_craft','agent_taste','agent_worldview','relational_bond')
                   AND scope NOT IN ('transient_state','episodic_exception')
                 ORDER BY updated_at DESC LIMIT 200",
            )?;
            let rows: Vec<_> = stmt.query_map(params![owner_id], |r| Ok((
                r.get::<_, String>(0)?, r.get::<_, String>(1)?, r.get::<_, String>(2)?,
                r.get::<_, String>(3)?, r.get::<_, String>(4)?, r.get::<_, String>(5)?,
            )))?.flatten().collect();

            let mut ev_cache: HashMap<String, WorldEvidence> = HashMap::new();
            let mut nodes = Vec::new();
            for (id, tk, tid, pk, content, ctype) in rows {
                if !sup_terms.is_empty() && crate::suppression::text_matches_terms(&content, &sup_terms) { continue; }
                let ev_ids = linked_evidence_ids(conn, owner_id, "cognition", &id)?;
                if ev_ids.is_empty()
                    || !all_evidence_current(conn, owner_id, &ev_ids, CurrentnessSurface::Formation, ModelTier::Local, &now)?
                {
                    continue;
                }
                if !cache_evidences(conn, owner_id, &ev_ids, &mut ev_cache) { continue; }
                let mut concepts = crate::vectors::matched_concept_tags(&content);
                concepts.remove("concept:preference");
                let vec256 = crate::vectors::embed_text_256(&content);
                let tokens = extract_domain_tokens(&content);
                let onnx_vec = onnx_map.get(&id).cloned();
                nodes.push(CandidateNode {
                    id, target_kind: tk, target_id: tid, perspective_kind: pk, content,
                    content_type: ctype, evidence_ids: ev_ids.into_iter().collect(),
                    vec256, onnx_vec, concepts, tokens,
                });
            }

            let mut assigned = vec![false; nodes.len()];
            let mut clusters = Vec::new();
            for i in 0..nodes.len() {
                if assigned[i] { continue; }
                let mut members = vec![i];
                for j in (i + 1)..nodes.len() {
                    if !assigned[j] && nodes_are_related(&nodes[i], &nodes[j]) {
                        members.push(j);
                    }
                }
                let ev_set: BTreeSet<String> = members.iter().flat_map(|&k| nodes[k].evidence_ids.iter().cloned()).collect();
                if ev_set.len() < MIN_CLUSTER_EVIDENCES { continue; }
                if existing_sets.contains(&ev_set) {
                    for &k in &members { assigned[k] = true; }
                    continue;
                }
                let Some(perms) = intersect_evidence_permissions(&ev_set, &ev_cache) else { continue; };
                if !perms.allow_local_read || !perms.allow_inference { continue; }
                if tier == ModelTier::Cloud {
                    if !perms.allow_cloud_read { continue; }
                    let denied = ev_set.iter().any(|e| ev_cache.get(e).is_none_or(|ev| cloud_deny.as_ref().is_some_and(|d| d.blocks_evidence(owner_id, ev))))
                        || members.iter().any(|&k| cloud_deny.as_ref().is_some_and(|d| d.text_is_denied(&nodes[k].content)));
                    if denied { continue; }
                }
                for &k in &members { assigned[k] = true; }
                let cognitions = members.iter().map(|&k| ReflectionSourceCognition {
                    id: nodes[k].id.clone(), content: nodes[k].content.clone(),
                    content_type: nodes[k].content_type.clone(),
                    evidence_ids: nodes[k].evidence_ids.iter().cloned().collect(),
                }).collect();
                let evidence_ids: Vec<String> = ev_set.into_iter().collect();
                let evidence_quotes = evidence_ids.iter().filter_map(|e| ev_cache.get(e))
                    .map(|ev| weft_core::truncate_chars(&ev.raw_content, 180)).collect();
                clusters.push(ReflectionCluster {
                    target_kind: nodes[i].target_kind.clone(), target_id: nodes[i].target_id.clone(),
                    perspective_kind: nodes[i].perspective_kind.clone(), cognitions, evidence_ids,
                    evidence_quotes, permissions: perms,
                });
            }
            Ok(clusters)
        })?)
    }

    /// Build the concise English JSON prompt for a candidate cluster, re-verifying fail-closed
    /// permissions against `(CurrentnessSurface::Formation, tier)` immediately before dispatch.
    pub fn prepare_reflection_prompt(&self, owner_id: &str, cluster: &ReflectionCluster, tier: ModelTier) -> Result<Option<PreparedReflectionPrompt>, MemoryError> {
        if cluster.evidence_ids.len() < MIN_CLUSTER_EVIDENCES { return Ok(None); }
        let now = Utc::now().to_rfc3339();
        let payload = self.db.with_conn(|conn| {
            if !all_evidence_current(conn, owner_id, &cluster.evidence_ids, CurrentnessSurface::Formation, tier, &now)? {
                return Ok(None);
            }
            let cloud_deny = (tier == ModelTier::Cloud).then(|| crate::cloud_privacy::CloudDenySet::load(conn, owner_id)).transpose()?;
            let mut quotes_json = Vec::new();
            for eid in &cluster.evidence_ids {
                let Ok(ev) = load_evidence_row(conn, owner_id, eid) else { return Ok(None); };
                if !ev.permissions.allow_local_read || !ev.permissions.allow_inference { return Ok(None); }
                if tier == ModelTier::Cloud
                    && (!ev.permissions.allow_cloud_read
                        || weft_core::is_secret_memory_text(&ev.raw_content)
                        || weft_core::contains_secret_material(&ev.raw_content)
                        || cloud_deny.as_ref().is_some_and(|d| d.blocks_evidence(owner_id, &ev)))
                {
                    return Ok(None);
                }
                quotes_json.push(json!({
                    "evidence_id": ev.id, "occurred_at": ev.occurred_at,
                    "quote": weft_core::truncate_chars(&ev.raw_content, 240),
                }));
            }
            let cogs_json: Vec<_> = cluster.cognitions.iter().map(|c| {
                json!({ "id": c.id, "content": c.content, "content_type": c.content_type, "evidence_ids": c.evidence_ids })
            }).collect();
            let user_prompt = json!({
                "target_kind": cluster.target_kind, "target_id": cluster.target_id,
                "cognitions": cogs_json, "evidence_quotes": quotes_json,
            });
            Ok(Some(serde_json::to_string(&user_prompt)?))
        })?;
        Ok(payload.map(|user_prompt_json| PreparedReflectionPrompt {
            cluster: cluster.clone(), system_prompt: WORLD_REFLECTION_SYSTEM_PROMPT, user_prompt_json,
        }))
    }

    /// Validate and atomically persist a synthesized `higher_order_principle`, linking ALL
    /// supporting evidences (`relation = 'synthesized_from'`), updating FTS5 + vectors,
    /// and logging `world_transitions` (`transition_kind = 'synthesize'`).
    pub fn apply_reflection_result(
        &self,
        owner_id: &str,
        cluster: &ReflectionCluster,
        output: &ReflectionOutput,
    ) -> Result<Option<String>, MemoryError> {
        let principle = output.principle.as_deref().map(str::trim).unwrap_or("");
        if !output.synthesize || principle.is_empty() || cluster.evidence_ids.len() < MIN_CLUSTER_EVIDENCES {
            return Ok(None);
        }
        let sup_terms = self.active_suppression_terms(owner_id).unwrap_or_default();
        if !sup_terms.is_empty() && crate::suppression::text_matches_terms(principle, &sup_terms) {
            return Ok(None);
        }
        let now = Utc::now().to_rfc3339();
        let subj = output.subject.as_deref().map(str::trim).unwrap_or("user").to_ascii_lowercase();
        let (target_kind, target_id, persp_kind, speaker_kind, content_type, epistemic_owner, max_conf) =
            match subj.as_str() {
                "agent_taste" | "agent_craft" | "relational_bond" | "agent_worldview" => {
                    let dec = evaluate_cognition_admission(
                        if subj == "agent_worldview" { "world" } else { "assistant" },
                        if subj == "agent_worldview" { "world" } else { "assistant" },
                        "assistant_reflection",
                        "assistant",
                        &subj,
                        principle,
                        true,
                    );
                    if !dec.admitted {
                        return Ok(None);
                    }
                    (
                        dec.normalized_target_kind,
                        dec.normalized_target_id,
                        dec.normalized_perspective_kind,
                        "assistant".to_string(),
                        dec.normalized_content_type,
                        dec.epistemic_owner,
                        dec.max_initial_confidence,
                    )
                }
                _ => {
                    let owner = EpistemicOwner::from_cognition_fields(
                        &cluster.target_kind, &cluster.perspective_kind, "user", "higher_order_principle",
                    );
                    (
                        cluster.target_kind.clone(),
                        cluster.target_id.clone(),
                        cluster.perspective_kind.clone(),
                        "user".to_string(),
                        "higher_order_principle".to_string(),
                        owner,
                        0.95,
                    )
                }
            };
        let confidence = output.confidence.unwrap_or(0.86).clamp(0.55, max_conf);
        let rationale = output.rationale.as_deref().map(str::trim).filter(|s| !s.is_empty())
            .unwrap_or("Multi-evidence inductive synthesis");
        let new_id = format!("cog-{}", Uuid::new_v4().simple());
        let onnx_blob = self.semantic_encoder().and_then(|enc| {
            enc.encode_passages(&[principle]).ok().and_then(|mut v| v.pop()).map(|vec| {
                (enc.model_id().to_string(), enc.dim() as i64, sha256_hex(principle.as_bytes()), encode_slice_f32_le(&vec))
            })
        });

        let inserted = self.db.with_conn(|conn| {
            let _ = crate::semantic_index::ensure_semantic_vectors_table(conn);
            let _ = crate::vectors::ensure_vectors_table(conn);
            if !all_evidence_current(conn, owner_id, &cluster.evidence_ids, CurrentnessSurface::Formation, ModelTier::Local, &now)? {
                return Ok(false);
            }
            let ev_set: BTreeSet<String> = cluster.evidence_ids.iter().cloned().collect();
            if load_active_principle_evidence_sets(conn, owner_id)?.contains(&ev_set) { return Ok(false); }
            let mut ev_map = HashMap::new();
            if !cache_evidences(conn, owner_id, &cluster.evidence_ids, &mut ev_map) { return Ok(false); }
            let Some(perms) = intersect_evidence_permissions(&ev_set, &ev_map) else { return Ok(false); };
            if !perms.allow_local_read || !perms.allow_inference { return Ok(false); }

            let src_ids: Vec<&str> = cluster.cognitions.iter().map(|c| c.id.as_str()).collect();
            let claim_json = json!({
                "kind": content_type, "subject": subj, "rationale": rationale,
                "sourceCognitionIds": src_ids, "derivedPermissions": perms,
            }).to_string();

            let tx = conn.transaction()?;
            tx.execute(
                "INSERT INTO world_cognitions (
                    owner_id, id, target_kind, target_id, perspective_kind, perspective_entity_ids_json,
                    speaker_kind, content, content_type, scope, status, valid_at, structured_claim_json,
                    formed_by, confidence, cred_status, pinned, recall_count, feedback_score, epistemic_owner, created_at, updated_at
                ) VALUES (?1,?2,?3,?4,?5,'[]',?6,?7,?8,'durable','active',?9,?10,'idle_reflection',?11,'verified',0,0,0.0,?12,?9,?9)",
                params![owner_id, new_id, target_kind, target_id, persp_kind, speaker_kind, principle, content_type, now, claim_json, confidence, epistemic_owner.as_str()],
            )?;
            tx.execute("INSERT INTO world_cognitions_fts (owner_id, id, target_id, content) VALUES (?1,?2,?3,?4)", params![owner_id, new_id, target_id, principle])?;
            for eid in &ev_set {
                tx.execute(
                    "INSERT OR IGNORE INTO world_item_evidence (owner_id, object_kind, item_id, evidence_id, relation)
                     VALUES (?1,'cognition',?2,?3,'synthesized_from')",
                    params![owner_id, new_id, eid],
                )?;
            }
            crate::vectors::upsert_memory_vector(&tx, owner_id, "world_cognition", &new_id, principle, &now);
            if let Some((ref model_id, dim, ref chash, ref blob)) = onnx_blob {
                tx.execute(
                    "INSERT OR REPLACE INTO semantic_vectors (owner_id, kind, id, model_id, dim, content_hash, vec_blob, updated_at)
                     VALUES (?1,'world_cognition',?2,?3,?4,?5,?6,?7)",
                    params![owner_id, new_id, model_id, dim, chash, blob, now],
                )?;
            }
            let rev = advance_world_revision(&tx, owner_id, &now)? as i64;
            let first_ev = cluster.evidence_ids.first().map(String::as_str);
            let sources: Vec<(&str, Option<&str>)> = if cluster.cognitions.is_empty() {
                vec![(new_id.as_str(), first_ev)]
            } else {
                cluster.cognitions.iter().map(|s| (s.id.as_str(), s.evidence_ids.first().map(String::as_str).or(first_ev))).collect()
            };
            for (prior_id, ev_ref) in sources {
                let tid = format!("trn-{}", Uuid::new_v4().simple());
                tx.execute(
                    "INSERT INTO world_transitions (owner_id, id, object_kind, prior_item_id, replacement_item_id,
                        transition_kind, reason, evidence_id, world_revision, created_at)
                     VALUES (?1,?2,'cognition',?3,?4,'synthesize',?5,?6,?7,?8)",
                    params![owner_id, tid, prior_id, new_id, rationale, ev_ref, rev, now],
                )?;
            }
            tx.commit()?;
            Ok(true)
        })?;
        Ok(inserted.then_some(new_id))
    }
}

fn cache_evidences(conn: &Connection, owner_id: &str, ids: &[String], cache: &mut HashMap<String, WorldEvidence>) -> bool {
    for eid in ids {
        if !cache.contains_key(eid) {
            match load_evidence_row(conn, owner_id, eid) {
                Ok(ev) => { cache.insert(eid.clone(), ev); }
                Err(_) => return false,
            }
        }
    }
    true
}

fn load_active_principle_evidence_sets(conn: &Connection, owner_id: &str) -> rusqlite::Result<HashSet<BTreeSet<String>>> {
    let mut sets = HashSet::new();
    let mut st = conn.prepare(
        "SELECT id FROM world_cognitions WHERE owner_id=?1
         AND (formed_by='idle_reflection' OR content_type IN ('higher_order_principle','agent_craft','agent_taste','agent_worldview','relational_bond'))
         AND status IN ('active','current') AND invalid_at IS NULL",
    )?;
    for id in st.query_map(params![owner_id], |r| r.get::<_, String>(0))?.flatten() {
        let evs = linked_evidence_ids(conn, owner_id, "cognition", &id)?;
        if !evs.is_empty() { sets.insert(evs.into_iter().collect()); }
    }
    Ok(sets)
}

fn load_cognition_onnx_vectors(conn: &Connection, owner_id: &str, model: Option<&str>) -> HashMap<String, (String, Vec<f32>)> {
    let _ = crate::semantic_index::ensure_semantic_vectors_table(conn);
    let mut map = HashMap::new();
    let sql = if model.is_some() {
        "SELECT id, model_id, vec_blob FROM semantic_vectors WHERE owner_id=?1 AND kind='world_cognition' AND model_id=?2"
    } else {
        "SELECT id, model_id, vec_blob FROM semantic_vectors WHERE owner_id=?1 AND kind='world_cognition'"
    };
    let Ok(mut st) = conn.prepare(sql) else { return map; };
    let rows: Vec<(String, String, Vec<u8>)> = match model {
        Some(m) => st.query_map(params![owner_id, m], |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?))).ok().into_iter().flatten().flatten().collect(),
        None => st.query_map(params![owner_id], |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?))).ok().into_iter().flatten().flatten().collect(),
    };
    for (id, mid, blob) in rows {
        if blob.len() >= 16 && blob.len() % 4 == 0 {
            let v = blob.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
            map.insert(id, (mid, v));
        }
    }
    map
}

fn intersect_evidence_permissions(ev_ids: &BTreeSet<String>, cache: &HashMap<String, WorldEvidence>) -> Option<WorldPermissions> {
    if ev_ids.is_empty() { return None; }
    let (mut loc, mut cld, mut inf) = (true, true, true);
    for eid in ev_ids {
        let ev = cache.get(eid)?;
        if ev.deleted_at.is_some() { return None; }
        loc &= ev.permissions.allow_local_read;
        inf &= ev.permissions.allow_inference;
        cld &= ev.permissions.allow_cloud_read
            && !weft_core::is_secret_memory_text(&ev.raw_content)
            && !weft_core::contains_secret_material(&ev.raw_content);
    }
    Some(WorldPermissions { allow_local_read: loc, allow_cloud_read: cld, allow_inference: inf })
}

fn nodes_are_related(a: &CandidateNode, b: &CandidateNode) -> bool {
    if a.target_id != b.target_id || a.perspective_kind != b.perspective_kind { return false; }
    let same_named_entity = a.target_id != "self";
    if let (Some((ma, va)), Some((mb, vb))) = (&a.onnx_vec, &b.onnx_vec) {
        if ma == mb && va.len() == vb.len() {
            let cos: f32 = va.iter().zip(vb.iter()).map(|(x, y)| x * y).sum::<f32>().clamp(0.0, 1.0);
            return cos >= if same_named_entity { ONNX_ENTITY_THRESHOLD } else { ONNX_CLUSTER_THRESHOLD };
        }
    }
    if same_named_entity || a.concepts.intersection(&b.concepts).next().is_some() { return true; }
    let cos256: f32 = a.vec256.iter().zip(b.vec256.iter()).map(|(x, y)| x * y).sum::<f32>().clamp(0.0, 1.0);
    cos256 >= HASH_CLUSTER_THRESHOLD || (a.tokens.intersection(&b.tokens).next().is_some() && cos256 >= 0.18)
}

fn extract_domain_tokens(text: &str) -> HashSet<String> {
    const STOP: &[&str] = &[
        "user", "prefers", "prefer", "likes", "like", "always", "usually", "often", "never",
        "avoid", "wants", "want", "using", "with", "that", "this", "from", "into", "when", "only",
        "用户", "喜欢", "偏好", "习惯", "平时", "经常", "总是", "比较", "希望", "不要", "避免", "使用",
    ];
    let low = text.to_lowercase();
    let mut out = HashSet::new();
    for tok in low.split(|c: char| !c.is_ascii_alphanumeric()) {
        if tok.len() >= 4 && !STOP.contains(&tok) { out.insert(tok.to_string()); }
    }
    let cjk: Vec<char> = low.chars().filter(|c| ('\u{4e00}'..='\u{9fff}').contains(c)).collect();
    for win in cjk.windows(2) {
        let bi: String = win.iter().collect();
        if !STOP.contains(&bi.as_str()) { out.insert(bi); }
    }
    out
}
