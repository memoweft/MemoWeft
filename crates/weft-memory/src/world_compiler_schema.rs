//! Compiler prompt, verbatim segmenter, JSON schema types, and parser for the M-Weft
//! Personal Memory World Compiler.

use crate::world_types::WorldEvidence;
use regex::Regex;
use serde::{Deserialize, Serialize};
use std::sync::LazyLock;

static CLAUSE_SPLIT_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"[\n，。！？；,!?;]").unwrap());
static SENT_SPLIT_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"[\n。！？；!?;]").unwrap());
static THINK_BLOCK_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?s)<think>.*?</think>").unwrap());
static CODE_FENCE_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?s)```(?:json)?\s*(.*?)\s*```").unwrap());

#[derive(Debug, Clone, Serialize)]
pub struct EvidenceSegment {
    pub id: String,
    pub text: String,
}

pub fn segment_evidence_text(raw: &str) -> Vec<EvidenceSegment> {
    let mut out = Vec::new();
    for (prefix, re) in [("s", &*CLAUSE_SPLIT_RE), ("t", &*SENT_SPLIT_RE)] {
        let mut start = 0usize;
        let mut idx = 0usize;
        for m in re.find_iter(raw) {
            let seg = raw[start..m.end()].trim();
            if !seg.is_empty() {
                out.push(EvidenceSegment { id: format!("{prefix}{idx}"), text: seg.to_string() });
                idx += 1;
            }
            start = m.end();
        }
        if start < raw.len() {
            let tail = raw[start..].trim();
            if !tail.is_empty() {
                out.push(EvidenceSegment { id: format!("{prefix}{idx}"), text: tail.to_string() });
            }
        }
    }
    out
}

pub fn is_likely_no_change_utterance(raw: &str) -> bool {
    let t = raw.trim();
    if t.chars().count() < 2 {
        return true;
    }
    if crate::suppression::is_forget_request_text(t) {
        return true;
    }
    let low = t.to_lowercase();
    if matches!(
        low.as_str(),
        "你好" | "您好" | "在吗" | "hello" | "hi" | "ok" | "好的" | "谢谢" | "明白" | "收到" | "继续" | "continue"
    ) {
        return true;
    }
    // Skip ONLY short single-clause pure questions (NEVER drop multi-sentence messages or substantive context!)
    let ends_q = t.ends_with('?') || t.ends_with('？');
    let char_len = t.chars().count();
    let body = t.trim_end_matches(|c| c == '?' || c == '？').trim();
    let multi_sentence =
        body.contains('.') || body.contains('。') || body.contains('!') || body.contains('！') || body.contains('\n');
    let has_decl = [
        "我叫", "我是", "我喜欢", "我习惯", "我只", "我平时", "其实", "改成了", "搬去了", "换成了", "以后",
        " i ", "i'm ", "i've ", "my ", "we ", "our ", "bought ", "graduated", "moved ", "attended ",
    ]
    .iter()
    .any(|k| low.contains(k));
    ends_q && !multi_sentence && char_len <= 42 && !has_decl
}

/// Strictly English system prompt enforcing dual-subject epistemic contracts, multi-turn context
/// resolution, emotional/third-party boundaries, and verbatim preservation of user spelling.
pub const WORLD_COMPILER_SYSTEM_PROMPT: &str = r#"You are M-Weft's Personal Memory World Compiler (covering the user, shared moments, M-Weft's own earned cognitions, and verified world knowledge). Output ONLY one valid JSON object matching the schema below (no markdown, no explanation).

STRICT RULES:
1. Grounding: Extract ONLY items grounded in `user_evidence_segments` (or explicitly accepted from `previous_assistant_turn`). Every item MUST cite valid `segment_ids` from the current turn.
2. Self-Contained Propositions & Multi-Turn Context Resolution: Use `recent_same_session_user_turns` and `previous_assistant_turn` to resolve omitted subjects, objects, or pronouns (especially fragmented follow-up messages) into 100% self-contained propositions (NEVER emit context-less fragments like "哈哈猜对了", "很难看", "汤太咸了"). NEVER create an entity named "本人", "我", or "用户" — always map self-references directly to `target: "self"`.
3. No-Self-Evidence & Third-Party Separation: NEVER treat unconfirmed assistant guesses as facts about the user. Distinguish tasks done on behalf of someone else or hypothetical prompts (e.g., asking for a meal plan for a relative or travel tips for a friend) from the user's own attributes — anchor third-party facts to that named entity (or skip temporary task prompts), NEVER attribute third-party conditions or tastes to `target: "self"`.
4. Four-Quadrant Agent Speech Admission: You MAY emit an M-Weft cognition (`speaker: "assistant"`, `target: "assistant"|"world"`, `perspective: "assistant_reflection"`) ONLY for:
   - `assistant_commitment`: concrete promise, follow-up, or accepted recommendation.
   - `shared_moment` / `relational_bond`: accepted co-created consensus or recurring relational resonance.
   - `agent_craft`: real outcome-verified collaboration/engineering lesson.
   - `agent_taste` / `agent_worldview`: M-Weft's earned subjective aesthetic taste or independent worldview formed through genuine discussion or research.
   NEVER admit small talk, step logs, tool status, or encyclopedic dumps.
5. Verbatim Spelling & Secret Gate: Preserve the user's original language/names verbatim. NEVER store passwords, API keys, tokens, OTPs, or proxy credentials. Noise/greetings return `{"status":"no_change"}`.
6. Scopes, Emotional Venting & Transitions:
   - `durable`: lasting facts, habits, or settled preferences.
   - `episodic_exception`: one-off past experiences, purchases, or visits (NEVER supersede durable preferences; do NOT mark completed past events as `transient_state`).
   - `transient_state`: ONLY short-lived current states (e.g., sick/tired today, auto-expires).
   - Emotional venting, jokes, sarcasm, or undecided thoughts (e.g., "气死了明天辞职", "有点想换车还没定"): return `no_change` for pure venting/jokes, or store as low-commitment `transient_state`/`episodic_exception` — NEVER overwrite durable profile facts with venting.
   - When a user genuinely updates or changes a preference/fact, emit `supersede` for ALL contradicted prior `existing_cognitions` IDs (do NOT leave stale siblings active). Preserve explicit dates/time expressions in `events.occurred_at` and `time_expression`.
7. Conservative Ambiguity & Atomicity: For ambiguous homonyms in `existing_entities`, return `status: "clarification_required"`. Max 6 atomic cognitions per turn.

OUTPUT JSON SCHEMA:
{
  "status": "extract" | "no_change" | "clarification_required",
  "entities": [
    {"canonical_name": "string", "kind": "person|place|project|device|organization|topic|other", "disambiguator": "", "aliases": [], "segment_ids": ["s0"]}
  ],
  "relationships": [
    {"source": "self|<entity_name>", "target": "<entity_name>", "relation_type": "string", "content": "string", "segment_ids": ["s0"]}
  ],
  "events": [
    {"event_type": "shared_moment|milestone|occurred|planned|episodic_exception", "content": "string", "occurred_at": null, "time_expression": null, "participants": [], "objects": [], "segment_ids": ["s0"]}
  ],
  "cognitions": [
    {"action": "upsert|supersede|correct|retract|contradict", "prior_cognition_id": null, "target": "self|assistant|world|<entity_name>", "perspective": "self|assistant_reflection|external_source|<entity_name>", "speaker": "user|assistant", "content": "string", "content_type": "fact|preference|state|opinion|plan|rule|world_knowledge|assistant_commitment|shared_moment|relational_bond|agent_craft|agent_taste|agent_worldview", "scope": "durable|episodic_exception|transient_state", "reason": "", "segment_ids": ["s0"]}
  ],
  "clarification": {"question": "string", "target_hint": "string", "candidate_ids": []}
}"#;

#[derive(Debug, Clone, Deserialize)]
pub struct CompilerOutput {
    pub status: String,
    #[serde(default)] pub entities: Vec<CompilerEntity>,
    #[serde(default)] pub relationships: Vec<CompilerRelationship>,
    #[serde(default)] pub events: Vec<CompilerEvent>,
    #[serde(default)] pub cognitions: Vec<CompilerCognition>,
    #[serde(default)] pub clarification: Option<CompilerClarification>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct CompilerEntity {
    pub canonical_name: String,
    #[serde(default = "def_other")] pub kind: String,
    #[serde(default)] pub disambiguator: String,
    #[serde(default)] pub aliases: Vec<String>,
    #[serde(default)] pub segment_ids: Vec<String>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct CompilerRelationship {
    pub source: String,
    pub target: String,
    pub relation_type: String,
    pub content: String,
    #[serde(default)] pub segment_ids: Vec<String>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct CompilerEvent {
    #[serde(default = "def_occurred")] pub event_type: String,
    pub content: String,
    #[serde(default)] pub occurred_at: Option<String>,
    #[serde(default)] pub time_expression: Option<String>,
    #[serde(default)] pub participants: Vec<String>,
    #[serde(default)] pub objects: Vec<String>,
    #[serde(default)] pub segment_ids: Vec<String>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct CompilerCognition {
    #[serde(default = "def_upsert")] pub action: String,
    #[serde(default)] pub prior_cognition_id: Option<String>,
    #[serde(default = "def_self")] pub target: String,
    #[serde(default = "def_self")] pub perspective: String,
    #[serde(default = "def_user")] pub speaker: String,
    pub content: String,
    #[serde(default = "def_fact")] pub content_type: String,
    #[serde(default = "def_durable")] pub scope: String,
    #[serde(default)] pub reason: String,
    #[serde(default)] pub segment_ids: Vec<String>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct CompilerClarification {
    pub question: String,
    #[serde(default)] pub target_hint: Option<String>,
    #[serde(default)] pub candidate_ids: Vec<String>,
}

fn def_other() -> String { "other".into() }
fn def_occurred() -> String { "occurred".into() }
fn def_upsert() -> String { "upsert".into() }
fn def_self() -> String { "self".into() }
fn def_user() -> String { "user".into() }
fn def_fact() -> String { "fact".into() }
fn def_durable() -> String { "durable".into() }

#[derive(Debug, Clone, Default)]
pub struct CompilerApplyResult {
    pub state: String,          // "applied" | "no_change"
    pub terminal_state: String, // "applied" | "no_change" | "clarification_required"
    pub detail: Option<String>,
    pub entities_written: usize,
    pub relationships_written: usize,
    pub events_written: usize,
    pub cognitions_written: usize,
    pub transitions_written: usize,
    pub items_dropped_invalid_ref: usize,
}

#[derive(Debug, Clone)]
pub struct PreparedCompilerPrompt {
    pub evidence: WorldEvidence,
    pub segments: Vec<EvidenceSegment>,
    pub user_prompt_json: String,
}

pub fn parse_compiler_json(raw: &str) -> Result<CompilerOutput, String> {
    let no_think = THINK_BLOCK_RE.replace_all(raw, "");
    let candidate = if let Some(cap) = CODE_FENCE_RE.captures(&no_think) {
        cap[1].trim().to_string()
    } else if let (Some(start), Some(end)) = (no_think.find('{'), no_think.rfind('}')) {
        no_think[start..=end].trim().to_string()
    } else {
        no_think.trim().to_string()
    };
    serde_json::from_str::<CompilerOutput>(&candidate)
        .map_err(|e| format!("Invalid JSON response: {e}. Return ONLY one valid JSON object matching the schema."))
}
