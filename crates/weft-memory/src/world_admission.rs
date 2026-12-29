//! Dual-Subject Memory Admission Gate & Self-Reference Normalization (`M-Weft 3.0`).
//!
//! Enforces:
//! 1. Canonical self-reference normalization (`"本人"`, `"我"`, `"用户"`, `"self"` -> center `"我"`),
//!    permanently preventing disconnected self-islands like `"本人在江苏无锡"`.
//! 2. Four-Quadrant Agent Speech Admission Gate:
//!    - Quadrant 1 (`assistant_commitment`): concrete promises, follow-ups, key recommendations.
//!    - Quadrant 2 (`shared_moment` / `relational_bond`): accepted co-created consensus & shared moments.
//!    - Quadrant 3 (`agent_craft`): real outcome-verified collaboration/engineering lessons.
//!    - Quadrant 4 (`agent_taste` / `agent_worldview`): M-Weft's earned aesthetic taste & worldview.
//!    - Hard-blocks small talk, step logs, unconfirmed guesses about the user, encyclopedic dumps,
//!      and secret material; caps newly admitted Agent reflections at `Tentative` (`<= 0.62`).

use crate::world_types::EpistemicOwner;

/// Exact labels that refer to the primary user (`self` / center `"我"`).
pub fn is_self_reference_name(raw: &str) -> bool {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return true;
    }
    let low = trimmed.to_ascii_lowercase();
    matches!(
        low.as_str(),
        "self" | "user" | "me" | "myself" | "owner" | "用户" | "我" | "本人" | "我自己" | "用户本人"
    )
}

/// Normalize `"本人..."` / `"用户本人..."` prefixes so self-referential memories stay crystal clear
/// without spawning an orphan `"本人"` entity.
pub fn normalize_self_content(raw: &str) -> String {
    let t = raw.trim();
    if let Some(rest) = t.strip_prefix("用户本人") {
        let r = rest.trim_start_matches(['为', '是', '：', ':', ' ']);
        if !r.is_empty() {
            return format!("常居/个人情况：{r}");
        }
    }
    t.to_string()
}

/// Detects core identity, home location, calling name, and primary workplace facts that MUST
/// carry an explicit `self_anchor` link to center `"我"`.
pub fn is_self_anchored_text(text: &str) -> bool {
    const SELF_ANCHOR_PATTERNS: &[&str] = &[
        "本人", "叫我", "喊我", "称呼", "昵称", "名字", "常居", "住在", "居住", "定居",
        "老家", "家乡", "出身", "年生", "出生", "年龄", "工作", "上班", "就职", "在职",
        "任职", "公司", "我的职业", "我的身份", "我是",
    ];
    let t = text.trim();
    if t.is_empty() {
        return false;
    }
    SELF_ANCHOR_PATTERNS.iter().any(|kw| t.contains(kw))
}

#[derive(Debug, Clone, PartialEq)]
pub struct AgentAdmissionDecision {
    pub admitted: bool,
    pub epistemic_owner: EpistemicOwner,
    pub normalized_content_type: String,
    pub normalized_target_kind: String,
    pub normalized_target_id: String,
    pub normalized_perspective_kind: String,
    pub max_initial_confidence: f64,
    pub rejection_reason: Option<&'static str>,
}

/// Trivial filler / status-log / meta-chatter phrases that MUST NEVER enter the starfield.
fn is_agent_chatter_or_step_log(text: &str) -> bool {
    let clean = text.trim();
    let chars = clean.chars().count();
    if chars < 6 {
        return true;
    }
    let low = clean.to_ascii_lowercase();
    const NOISE_EXACT: &[&str] = &[
        "好的", "明白", "收到", "没问题", "当然可以", "不客气", "随时告诉我",
        "ok", "sure", "got it", "done", "completed",
    ];
    if NOISE_EXACT.iter().any(|n| low == *n) {
        return true;
    }
    const STEP_LOG_PREFIXES: &[&str] = &[
        "正在搜索", "正在读取", "正在执行", "工具调用", "已为您", "已帮你", "已完成本次",
        "让我查一下", "我来试试", "请稍候", "已切换", "步骤", "tool_call", "http 200",
    ];
    if STEP_LOG_PREFIXES.iter().any(|p| low.starts_with(p)) {
        return true;
    }
    // Reject encyclopedic dumps / markdown tables / raw code blocks
    if chars > 220 || clean.contains("|---|") || clean.contains("```") || clean.matches('\n').count() >= 3 {
        return true;
    }
    false
}

/// Four-Quadrant Agent Speech & Dual-Subject Cognition Admission Gate.
///
/// Enforces strict No-Self-Evidence for user facts while admitting M-Weft's own earned
/// commitments, shared moments, verified craft lessons, aesthetic taste, relational bonds,
/// and independent worldview (capped at `Tentative` until externally reinforced).
pub fn evaluate_cognition_admission(
    target_kind: &str,
    target_id: &str,
    perspective_kind: &str,
    speaker_kind: &str,
    content_type: &str,
    content: &str,
    has_user_evidence: bool,
) -> AgentAdmissionDecision {
    let text = content.trim();
    if text.is_empty()
        || weft_core::is_secret_memory_text(text)
        || weft_core::contains_secret_material(text)
    {
        return AgentAdmissionDecision {
            admitted: false,
            epistemic_owner: EpistemicOwner::User,
            normalized_content_type: content_type.to_string(),
            normalized_target_kind: target_kind.to_string(),
            normalized_target_id: target_id.to_string(),
            normalized_perspective_kind: perspective_kind.to_string(),
            max_initial_confidence: 0.0,
            rejection_reason: Some("secret_or_empty"),
        };
    }

    let mut tk = target_kind.trim().to_ascii_lowercase();
    let mut tid = target_id.trim().to_string();
    let mut pk = perspective_kind.trim().to_ascii_lowercase();
    let sk = speaker_kind.trim().to_ascii_lowercase();
    let mut ct = content_type.trim().to_ascii_lowercase();

    // Normalize any self-alias target (`本人`, `用户`, `我`, `self`) directly to center `self`
    if tk == "self" || (tk == "entity" && is_self_reference_name(&tid)) || is_self_reference_name(&tid) {
        if tk != "assistant" && tk != "world" {
            tk = "self".to_string();
            tid = "self".to_string();
        }
    }

    let is_agent_quadrant = matches!(
        ct.as_str(),
        "assistant_commitment"
            | "shared_moment"
            | "relational_bond"
            | "agent_craft"
            | "agent_taste"
            | "agent_worldview"
            | "worldview"
    ) || tk == "assistant"
        || pk == "assistant_reflection"
        || sk == "assistant";

    if !is_agent_quadrant {
        // User-facing or external world knowledge path
        let owner = EpistemicOwner::from_cognition_fields(&tk, &pk, &sk, &ct);
        if !has_user_evidence && owner == EpistemicOwner::User {
            return AgentAdmissionDecision {
                admitted: false,
                epistemic_owner: owner,
                normalized_content_type: ct,
                normalized_target_kind: tk,
                normalized_target_id: tid,
                normalized_perspective_kind: pk,
                max_initial_confidence: 0.0,
                rejection_reason: Some("missing_user_evidence"),
            };
        }
        return AgentAdmissionDecision {
            admitted: true,
            epistemic_owner: owner,
            normalized_content_type: if ct.is_empty() { "fact".into() } else { ct },
            normalized_target_kind: if tk.is_empty() { "self".into() } else { tk },
            normalized_target_id: if tid.is_empty() { "self".into() } else { tid },
            normalized_perspective_kind: if pk.is_empty() { "self".into() } else { pk },
            max_initial_confidence: 0.92,
            rejection_reason: None,
        };
    }

    // Hard gate: assistant speech CANNOT emit unconfirmed personal facts about `self`!
    if sk == "assistant"
        && tk == "self"
        && matches!(ct.as_str(), "fact" | "preference" | "state" | "plan" | "rule" | "")
        && !has_user_evidence
    {
        return AgentAdmissionDecision {
            admitted: false,
            epistemic_owner: EpistemicOwner::User,
            normalized_content_type: ct,
            normalized_target_kind: tk,
            normalized_target_id: tid,
            normalized_perspective_kind: pk,
            max_initial_confidence: 0.0,
            rejection_reason: Some("no_self_evidence_for_user_fact"),
        };
    }

    // Hard gate: reject small talk, step logs, and encyclopedic dumps in Agent quadrants
    if is_agent_chatter_or_step_log(text) {
        return AgentAdmissionDecision {
            admitted: false,
            epistemic_owner: EpistemicOwner::Agent,
            normalized_content_type: ct,
            normalized_target_kind: tk,
            normalized_target_id: tid,
            normalized_perspective_kind: pk,
            max_initial_confidence: 0.0,
            rejection_reason: Some("agent_chatter_or_step_log"),
        };
    }

    // Classify into the Four Admitted Quadrants cleanly
    let (owner, max_conf) = match ct.as_str() {
        "assistant_commitment" => {
            if tk.is_empty() || tk == "self" {
                tk = "assistant".into();
                tid = "assistant".into();
            }
            if pk.is_empty() {
                pk = "assistant_reflection".into();
            }
            (EpistemicOwner::Shared, 0.80)
        }
        "shared_moment" | "relational_bond" => {
            if tk.is_empty() || tk == "self" {
                tk = "assistant".into();
                tid = "assistant".into();
            }
            if pk.is_empty() || pk == "self" {
                pk = "assistant_reflection".into();
            }
            (EpistemicOwner::Shared, 0.72)
        }
        "agent_worldview" | "worldview" => {
            tk = "world".into();
            tid = "world".into();
            pk = "assistant_reflection".into();
            ct = "agent_worldview".into();
            (EpistemicOwner::World, 0.62)
        }
        "agent_craft" | "agent_taste" | "higher_order_principle" => {
            tk = "assistant".into();
            tid = "assistant".into();
            pk = "assistant_reflection".into();
            (EpistemicOwner::Agent, 0.62)
        }
        _ => {
            // Default earned assistant reflection starts as Tentative (`<= 0.62`)
            tk = "assistant".into();
            tid = "assistant".into();
            pk = "assistant_reflection".into();
            ct = "agent_craft".into();
            (EpistemicOwner::Agent, 0.62)
        }
    };

    AgentAdmissionDecision {
        admitted: true,
        epistemic_owner: owner,
        normalized_content_type: ct,
        normalized_target_kind: tk,
        normalized_target_id: tid,
        normalized_perspective_kind: pk,
        max_initial_confidence: max_conf,
        rejection_reason: None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normalizes_benren_to_self_and_anchors_wuxi_identity() {
        assert!(is_self_reference_name("本人"));
        assert!(is_self_reference_name("用户本人"));
        assert!(is_self_reference_name("self"));
        assert!(!is_self_reference_name("无锡大普"));
        assert!(is_self_anchored_text("本人在江苏无锡"));
        assert!(is_self_anchored_text("在无锡大普工作"));

        let dec = evaluate_cognition_admission(
            "entity", "本人", "self", "user", "fact", "本人在江苏无锡", true,
        );
        assert!(dec.admitted);
        assert_eq!(dec.normalized_target_kind, "self");
        assert_eq!(dec.normalized_target_id, "self");
        assert_eq!(dec.epistemic_owner, EpistemicOwner::User);
    }

    #[test]
    fn four_quadrant_gate_admits_earned_agent_cognition_and_blocks_noise() {
        let noise = evaluate_cognition_admission(
            "assistant", "assistant", "assistant_reflection", "assistant", "agent_craft", "好的", true,
        );
        assert!(!noise.admitted);
        assert_eq!(noise.rejection_reason, Some("agent_chatter_or_step_log"));

        let step = evaluate_cognition_admission(
            "assistant", "assistant", "assistant_reflection", "assistant", "agent_craft",
            "正在搜索桌面窗口并返回工具调用结果", true,
        );
        assert!(!step.admitted);

        let guess = evaluate_cognition_admission(
            "self", "self", "self", "assistant", "fact", "用户大概喜欢吃甜食", false,
        );
        assert!(!guess.admitted);
        assert_eq!(guess.rejection_reason, Some("no_self_evidence_for_user_fact"));

        let taste = evaluate_cognition_admission(
            "assistant", "assistant", "assistant_reflection", "assistant", "agent_taste",
            "真正高级的星图审美应当克制锐利，用交互反馈替代说教文案", true,
        );
        assert!(taste.admitted);
        assert_eq!(taste.epistemic_owner, EpistemicOwner::Agent);
        assert!(taste.max_initial_confidence <= 0.62);

        let wv = evaluate_cognition_admission(
            "world", "world", "assistant_reflection", "assistant", "agent_worldview",
            "端侧纯本地 Rust 单进程架构比随包多运行时更能守住隐私与长期可维护性", true,
        );
        assert!(wv.admitted);
        assert_eq!(wv.epistemic_owner, EpistemicOwner::World);
        assert!(wv.max_initial_confidence <= 0.62);
    }
}
