//! Whitelisted MCP tool definitions for Memoweft 3.x (`memoweft-mcp`).
//!
//! Security boundary:
//! - Exposes exactly 9 tools: 6 read tools + 3 non-destructive light-write tools.
//! - Destructive, authorization-mutating, or full-consolidation operations (`forget`, `reset`,
//!   `delete`, `invalidate`, `remove`, `archive`, `updateEvidenceAuthorization`, `export`,
//!   `import`) are intentionally excluded.
//! - All descriptions use neutral protocol wording with no persona framing.

use serde_json::{json, Value};

pub const READ_TOOL_NAMES: &[&str] = &[
    "memoweft_recall",
    "memoweft_list_cognitions",
    "memoweft_list_evidence",
    "memoweft_list_events",
    "memoweft_graph",
    "memoweft_session_window",
];

pub const WRITE_TOOL_NAMES: &[&str] = &[
    "memoweft_ingest_user_message",
    "memoweft_ingest_tool_result",
    "memoweft_mute_cognition",
];

pub const ALL_TOOL_NAMES: &[&str] = &[
    "memoweft_recall",
    "memoweft_list_cognitions",
    "memoweft_list_evidence",
    "memoweft_list_events",
    "memoweft_graph",
    "memoweft_session_window",
    "memoweft_ingest_user_message",
    "memoweft_ingest_tool_result",
    "memoweft_mute_cognition",
];

fn tier_schema() -> Value {
    json!({
        "type": "string",
        "enum": ["local", "cloud"],
        "description": "Visibility tier ('local' or 'cloud'). Defaults to the server's configured tier and cannot widen a cloud-locked server."
    })
}

pub fn tool_definitions() -> Vec<Value> {
    vec![
        json!({
            "name": "memoweft_recall",
            "title": "Recall memory",
            "description": "Recall stored knowledge, events, relationships, verbatim evidence turns, and matched sessions relevant to a query. Returns a versioned RecallPacket (schemaVersion 3) with budget statistics.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "minLength": 1,
                        "description": "The query string to recall stored memory for."
                    },
                    "limit": {
                        "type": "integer",
                        "minimum": 1,
                        "maximum": 36,
                        "description": "Target maximum recall items (default 14)."
                    },
                    "tier": tier_schema(),
                    "contentTypes": {
                        "type": "array",
                        "items": { "type": "string", "minLength": 1 },
                        "description": "Optional allow-list of cognition content types (e.g. 'fact', 'plan', 'preference'). Omit for all types."
                    },
                    "excludeSessionIds": {
                        "type": "array",
                        "items": { "type": "string", "minLength": 1 },
                        "maxItems": 100,
                        "description": "Optional sessionIds to exclude before top-K ranking so follow-up calls surface additional sessions."
                    },
                    "after": {
                        "type": "string",
                        "minLength": 1,
                        "description": "Optional inclusive lower bound on recorded conversation timestamp (YYYY-MM-DD or RFC3339). Filters by recorded date; widen or omit if an event was mentioned later."
                    },
                    "before": {
                        "type": "string",
                        "minLength": 1,
                        "description": "Optional inclusive upper bound on recorded conversation timestamp (YYYY-MM-DD or RFC3339). Filters by recorded date; widen or omit if an event was mentioned later."
                    },
                    "contextTurns": {
                        "type": "integer",
                        "minimum": 0,
                        "maximum": 2,
                        "description": "Optional adjacent chronological turns (±N, 0..=2, default 1) to expand around matched turns within each session. Pass 0 for compact single-turn snippets."
                    },
                    "charBudget": {
                        "type": "integer",
                        "minimum": 4000,
                        "maximum": 28000,
                        "description": "Optional read-time character budget for recalled evidence (default 9500; e.g. 20000 with contextTurns=2 for Deep Recall)."
                    }
                },
                "required": ["query"],
                "additionalProperties": false
            },
            "annotations": {
                "readOnlyHint": true,
                "destructiveHint": false,
                "idempotentHint": true,
                "openWorldHint": false
            }
        }),
        json!({
            "name": "memoweft_list_cognitions",
            "title": "List cognitions",
            "description": "List visible stored cognitions with maturity classifications, confidence scores, and evidence provenance links. Read-only.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "limit": {
                        "type": "integer",
                        "minimum": 1,
                        "maximum": 200,
                        "description": "Maximum number of cognitions to return (default 50)."
                    },
                    "tier": tier_schema(),
                    "includeHistorical": {
                        "type": "boolean",
                        "description": "Whether to include superseded or historical cognitions (default false)."
                    }
                },
                "additionalProperties": false
            },
            "annotations": {
                "readOnlyHint": true,
                "destructiveHint": false,
                "idempotentHint": true,
                "openWorldHint": false
            }
        }),
        json!({
            "name": "memoweft_list_evidence",
            "title": "List evidence",
            "description": "List visible raw evidence records (source quotes) respecting the active visibility tier. Read-only; does not modify permissions.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "limit": {
                        "type": "integer",
                        "minimum": 1,
                        "maximum": 200,
                        "description": "Maximum number of evidence entries to return (default 50)."
                    },
                    "tier": tier_schema()
                },
                "additionalProperties": false
            },
            "annotations": {
                "readOnlyHint": true,
                "destructiveHint": false,
                "idempotentHint": true,
                "openWorldHint": false
            }
        }),
        json!({
            "name": "memoweft_list_events",
            "title": "List events",
            "description": "List visible structured timeline events (occurred and planned) respecting the active visibility tier. Read-only.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "limit": {
                        "type": "integer",
                        "minimum": 1,
                        "maximum": 200,
                        "description": "Maximum number of events to return (default 50)."
                    },
                    "tier": tier_schema()
                },
                "additionalProperties": false
            },
            "annotations": {
                "readOnlyHint": true,
                "destructiveHint": false,
                "idempotentHint": true,
                "openWorldHint": false
            }
        }),
        json!({
            "name": "memoweft_graph",
            "title": "Read memory graph",
            "description": "Return a tier-isolated summary of visible entities, relationships, and association edges. Read-only.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "limit": {
                        "type": "integer",
                        "minimum": 1,
                        "maximum": 200,
                        "description": "Maximum items per graph section (default 50)."
                    },
                    "tier": tier_schema()
                },
                "additionalProperties": false
            },
            "annotations": {
                "readOnlyHint": true,
                "destructiveHint": false,
                "idempotentHint": true,
                "openWorldHint": false
            }
        }),
        json!({
            "name": "memoweft_session_window",
            "title": "Read session memory window",
            "description": "Read ordered conversation turns from one session (sessionId) or a batch of up to 5 sessions (sessionIds), optionally centered around query-matching turns.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "sessionId": {
                        "type": "string",
                        "minLength": 1,
                        "description": "Single session identifier to inspect."
                    },
                    "sessionIds": {
                        "type": "array",
                        "items": { "type": "string", "minLength": 1 },
                        "minItems": 1,
                        "maxItems": 5,
                        "description": "Batch of up to 5 session identifiers to inspect in one call."
                    },
                    "query": {
                        "type": "string",
                        "description": "Optional query to focus long session windows around matching turns."
                    },
                    "limit": {
                        "type": "integer",
                        "minimum": 1,
                        "maximum": 36,
                        "description": "Maximum turns per session (default 14 single / 10 batch)."
                    },
                    "tier": tier_schema()
                },
                "additionalProperties": false
            },
            "annotations": {
                "readOnlyHint": true,
                "destructiveHint": false,
                "idempotentHint": true,
                "openWorldHint": false
            }
        }),
        json!({
            "name": "memoweft_ingest_user_message",
            "title": "Ingest user message",
            "description": "Store a single verbatim user message as spoken evidence. Records raw evidence only; does not modify existing cognitions or run consolidation. Defaults to local-only (allowCloudRead=false).",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "content": {
                        "type": "string",
                        "minLength": 1,
                        "description": "Verbatim user message text to store."
                    },
                    "sessionId": {
                        "type": "string",
                        "description": "Optional session identifier associating the message with a conversation."
                    },
                    "occurredAt": {
                        "type": "string",
                        "description": "Optional RFC3339 timestamp when the message occurred."
                    },
                    "allowCloudRead": {
                        "type": "boolean",
                        "default": false,
                        "description": "Whether cloud-tier queries may read this evidence. Defaults to false (local-only)."
                    },
                    "originId": {
                        "type": "string",
                        "description": "Optional idempotency key; repeated calls with the same originId store once."
                    }
                },
                "required": ["content"],
                "additionalProperties": false
            },
            "annotations": {
                "readOnlyHint": false,
                "destructiveHint": false,
                "idempotentHint": false,
                "openWorldHint": false
            }
        }),
        json!({
            "name": "memoweft_ingest_tool_result",
            "title": "Ingest tool result",
            "description": "Store the verbatim output returned by an external tool execution as tool evidence. Records returned data only (not model call arguments or intent), does not run consolidation, and defaults to local-only (allowCloudRead=false).",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "toolName": {
                        "type": "string",
                        "minLength": 1,
                        "description": "Name of the tool that produced the result."
                    },
                    "result": {
                        "type": "string",
                        "minLength": 1,
                        "description": "Verbatim output payload returned by the tool."
                    },
                    "sessionId": {
                        "type": "string",
                        "description": "Optional session identifier."
                    },
                    "occurredAt": {
                        "type": "string",
                        "description": "Optional RFC3339 timestamp when the tool result was produced."
                    },
                    "allowCloudRead": {
                        "type": "boolean",
                        "default": false,
                        "description": "Whether cloud-tier queries may read this evidence. Defaults to false (local-only)."
                    },
                    "originId": {
                        "type": "string",
                        "description": "Optional idempotency key (e.g. toolCallId)."
                    }
                },
                "required": ["toolName", "result"],
                "additionalProperties": false
            },
            "annotations": {
                "readOnlyHint": false,
                "destructiveHint": false,
                "idempotentHint": false,
                "openWorldHint": false
            }
        }),
        json!({
            "name": "memoweft_mute_cognition",
            "title": "Mute cognition",
            "description": "Toggle whether a single cognition is excluded from recall without deleting it, changing its confidence, or altering any cloud-read permissions.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "cognitionId": {
                        "type": "string",
                        "minLength": 1,
                        "description": "Identifier of the cognition to mute or unmute."
                    },
                    "muted": {
                        "type": "boolean",
                        "default": true,
                        "description": "true to exclude from recall (default), false to restore to recall."
                    },
                    "reason": {
                        "type": "string",
                        "description": "Optional note describing why recall visibility was toggled."
                    }
                },
                "required": ["cognitionId"],
                "additionalProperties": false
            },
            "annotations": {
                "readOnlyHint": false,
                "destructiveHint": false,
                "idempotentHint": true,
                "openWorldHint": false
            }
        }),
    ]
}
