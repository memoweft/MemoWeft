//! Whitelisted MCP tool dispatch, strict JSON-RPC parameter validation (`-32602`),
//! fail-closed cloud-tier enforcement, single-retry write paths, and safe degradation.

use crate::protocol::{DegradedEvent, McpServer};
use serde::Serialize;
use serde_json::{json, Map, Value};
use weft_memory::{
    normalize_date_bound_iso, MemoryError, MemorySearchOptions, ModelTier, RecallPacket,
    RecordEvidenceInput, WorldGraphSummary, WorldPermissions,
};

const DEFAULT_RECALL_CHAR_BUDGET: usize = 9_500;

#[derive(Debug)]
pub enum ToolDispatchError {
    InvalidParams(String),
}

pub fn ok_tool_result<T: Serialize>(payload: &T) -> Value {
    let val = serde_json::to_value(payload).unwrap_or(Value::Null);
    let text = serde_json::to_string_pretty(&val).unwrap_or_else(|_| "{}".to_string());
    json!({
        "isError": false,
        "structuredContent": { "result": val },
        "content": [{ "type": "text", "text": text }]
    })
}

fn require_object(args: &Value) -> Result<&Map<String, Value>, ToolDispatchError> {
    args.as_object()
        .ok_or_else(|| ToolDispatchError::InvalidParams("tool arguments must be a JSON object".into()))
}

fn check_allowed_keys(obj: &Map<String, Value>, allowed: &[&str]) -> Result<(), ToolDispatchError> {
    for key in obj.keys() {
        if !allowed.contains(&key.as_str()) {
            return Err(ToolDispatchError::InvalidParams(format!("unknown argument '{key}'")));
        }
    }
    Ok(())
}

fn req_non_empty_str<'a>(obj: &'a Map<String, Value>, key: &str) -> Result<&'a str, ToolDispatchError> {
    let val = obj
        .get(key)
        .ok_or_else(|| ToolDispatchError::InvalidParams(format!("missing required string '{key}'")))?;
    let s = val
        .as_str()
        .ok_or_else(|| ToolDispatchError::InvalidParams(format!("'{key}' must be a string")))?
        .trim();
    if s.is_empty() {
        return Err(ToolDispatchError::InvalidParams(format!("'{key}' must be non-empty")));
    }
    Ok(s)
}

fn opt_str<'a>(obj: &'a Map<String, Value>, key: &str) -> Result<Option<&'a str>, ToolDispatchError> {
    match obj.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(v) => v
            .as_str()
            .map(|s| {
                let t = s.trim();
                (!t.is_empty()).then_some(t)
            })
            .ok_or_else(|| ToolDispatchError::InvalidParams(format!("'{key}' must be a string"))),
    }
}

fn opt_usize(obj: &Map<String, Value>, key: &str, min: usize, max: usize) -> Result<Option<usize>, ToolDispatchError> {
    match obj.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(v) => {
            let n = v
                .as_u64()
                .ok_or_else(|| ToolDispatchError::InvalidParams(format!("'{key}' must be a positive integer")))?;
            let n = n as usize;
            if n < min || n > max {
                return Err(ToolDispatchError::InvalidParams(format!(
                    "'{key}' must be between {min} and {max}"
                )));
            }
            Ok(Some(n))
        }
    }
}

fn opt_bool(obj: &Map<String, Value>, key: &str) -> Result<Option<bool>, ToolDispatchError> {
    match obj.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(v) => v
            .as_bool()
            .map(Some)
            .ok_or_else(|| ToolDispatchError::InvalidParams(format!("'{key}' must be a boolean"))),
    }
}

fn opt_str_array(obj: &Map<String, Value>, key: &str, max_len: Option<usize>) -> Result<Option<Vec<String>>, ToolDispatchError> {
    match obj.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(v) => {
            let arr = v
                .as_array()
                .ok_or_else(|| ToolDispatchError::InvalidParams(format!("'{key}' must be an array of strings")))?;
            if let Some(cap) = max_len {
                if arr.len() > cap {
                    return Err(ToolDispatchError::InvalidParams(format!(
                        "'{key}' supports at most {cap} items"
                    )));
                }
            }
            let mut out = Vec::with_capacity(arr.len());
            for item in arr {
                let s = item
                    .as_str()
                    .ok_or_else(|| ToolDispatchError::InvalidParams(format!("'{key}' entries must be strings")))?
                    .trim();
                if s.is_empty() {
                    return Err(ToolDispatchError::InvalidParams(format!("'{key}' entries must be non-empty")));
                }
                out.push(s.to_string());
            }
            Ok(Some(out))
        }
    }
}

fn resolve_tier(obj: &Map<String, Value>, server_tier: ModelTier) -> Result<ModelTier, ToolDispatchError> {
    let requested = match obj.get("tier") {
        None | Some(Value::Null) => server_tier,
        Some(v) => match v.as_str() {
            Some("local") => ModelTier::Local,
            Some("cloud") => ModelTier::Cloud,
            _ => return Err(ToolDispatchError::InvalidParams("'tier' must be 'local' or 'cloud'".into())),
        },
    };
    // Fail-closed: a cloud-locked server can never be widened to local by tool arguments.
    Ok(if server_tier == ModelTier::Cloud { ModelTier::Cloud } else { requested })
}

fn validate_opt_rfc3339(obj: &Map<String, Value>, key: &str) -> Result<Option<String>, ToolDispatchError> {
    match opt_str(obj, key)? {
        None => Ok(None),
        Some(raw) => {
            let dt = chrono::DateTime::parse_from_rfc3339(raw)
                .map_err(|_| ToolDispatchError::InvalidParams(format!("'{key}' must be valid RFC3339")))?;
            Ok(Some(dt.with_timezone(&chrono::Utc).to_rfc3339()))
        }
    }
}

fn retry_once<T, F>(mut run: F) -> Result<T, MemoryError>
where
    F: FnMut() -> Result<T, MemoryError>,
{
    match run() {
        Ok(v) => Ok(v),
        Err(_) => run(),
    }
}

pub fn dispatch_tool_call(
    server: &McpServer,
    tool_name: &str,
    arguments: &Value,
) -> Result<Value, ToolDispatchError> {
    let obj = require_object(arguments)?;
    match tool_name {
        "memoweft_recall" => handle_recall(server, obj),
        "memoweft_list_cognitions" => handle_list_cognitions(server, obj),
        "memoweft_list_evidence" => handle_list_evidence(server, obj),
        "memoweft_list_events" => handle_list_events(server, obj),
        "memoweft_graph" => handle_graph(server, obj),
        "memoweft_session_window" => handle_session_window(server, obj),
        "memoweft_ingest_user_message" => handle_ingest_user_message(server, obj),
        "memoweft_ingest_tool_result" => handle_ingest_tool_result(server, obj),
        "memoweft_mute_cognition" => handle_mute_cognition(server, obj),
        other => Err(ToolDispatchError::InvalidParams(format!("Unknown tool: {other}"))),
    }
}

fn validate_opt_date_bound(
    obj: &Map<String, Value>,
    key: &str,
    is_end: bool,
) -> Result<Option<String>, ToolDispatchError> {
    match opt_str(obj, key)? {
        None => Ok(None),
        Some(raw) => normalize_date_bound_iso(raw, is_end)
            .map(Some)
            .ok_or_else(|| {
                ToolDispatchError::InvalidParams(format!(
                    "'{key}' must be YYYY-MM-DD or valid RFC3339"
                ))
            }),
    }
}

fn handle_recall(server: &McpServer, obj: &Map<String, Value>) -> Result<Value, ToolDispatchError> {
    check_allowed_keys(
        obj,
        &[
            "query",
            "limit",
            "tier",
            "contentTypes",
            "excludeSessionIds",
            "after",
            "before",
            "contextTurns",
            "charBudget",
        ],
    )?;
    let query = req_non_empty_str(obj, "query")?;
    let limit = opt_usize(obj, "limit", 1, 36)?.unwrap_or(14);
    let tier = resolve_tier(obj, server.default_tier())?;
    let content_types = opt_str_array(obj, "contentTypes", Some(32))?;
    let exclude_session_ids = opt_str_array(obj, "excludeSessionIds", Some(100))?.unwrap_or_default();
    let after = validate_opt_date_bound(obj, "after", false)?;
    let before = validate_opt_date_bound(obj, "before", true)?;
    let context_turns = opt_usize(obj, "contextTurns", 0, 2)?.unwrap_or(1);
    let char_budget = opt_usize(obj, "charBudget", 4_000, 28_000)?;
    let opts = MemorySearchOptions {
        exclude_session_ids,
        after,
        before,
        context_turns,
        char_budget,
    };

    match server
        .memory()
        .build_recall_packet_with_options(server.owner_id(), query, limit, tier, &opts)
    {
        Ok(mut packet) => {
            if let Some(ref allowed) = content_types {
                packet.filter_content_types(allowed);
            }
            Ok(ok_tool_result(&packet))
        }
        Err(_) => {
            server.log_degraded(DegradedEvent::error("memoweft_recall", "recall"));
            let empty = RecallPacket::empty(query, limit.max(14), DEFAULT_RECALL_CHAR_BUDGET);
            Ok(ok_tool_result(&empty))
        }
    }
}

fn handle_list_cognitions(server: &McpServer, obj: &Map<String, Value>) -> Result<Value, ToolDispatchError> {
    check_allowed_keys(obj, &["limit", "tier", "includeHistorical"])?;
    let limit = opt_usize(obj, "limit", 1, 200)?.unwrap_or(50);
    let tier = resolve_tier(obj, server.default_tier())?;
    let include_historical = opt_bool(obj, "includeHistorical")?.unwrap_or(false);

    match server
        .memory()
        .list_visible_world_cognitions(server.owner_id(), tier, include_historical, limit)
    {
        Ok(list) => Ok(ok_tool_result(&list)),
        Err(_) => {
            server.log_degraded(DegradedEvent::error("memoweft_list_cognitions", "read"));
            Ok(ok_tool_result(&Vec::<Value>::new()))
        }
    }
}

fn handle_list_evidence(server: &McpServer, obj: &Map<String, Value>) -> Result<Value, ToolDispatchError> {
    check_allowed_keys(obj, &["limit", "tier"])?;
    let limit = opt_usize(obj, "limit", 1, 200)?.unwrap_or(50);
    let tier = resolve_tier(obj, server.default_tier())?;

    match server.memory().list_visible_world_evidence(server.owner_id(), tier, limit) {
        Ok(list) => Ok(ok_tool_result(&list)),
        Err(_) => {
            server.log_degraded(DegradedEvent::error("memoweft_list_evidence", "read"));
            Ok(ok_tool_result(&Vec::<Value>::new()))
        }
    }
}

fn handle_list_events(server: &McpServer, obj: &Map<String, Value>) -> Result<Value, ToolDispatchError> {
    check_allowed_keys(obj, &["limit", "tier"])?;
    let limit = opt_usize(obj, "limit", 1, 200)?.unwrap_or(50);
    let tier = resolve_tier(obj, server.default_tier())?;

    match server.memory().list_visible_world_events(server.owner_id(), tier, limit) {
        Ok(list) => Ok(ok_tool_result(&list)),
        Err(_) => {
            server.log_degraded(DegradedEvent::error("memoweft_list_events", "read"));
            Ok(ok_tool_result(&Vec::<Value>::new()))
        }
    }
}

fn handle_graph(server: &McpServer, obj: &Map<String, Value>) -> Result<Value, ToolDispatchError> {
    check_allowed_keys(obj, &["limit", "tier"])?;
    let limit = opt_usize(obj, "limit", 1, 200)?.unwrap_or(50);
    let tier = resolve_tier(obj, server.default_tier())?;

    match server.memory().build_visible_world_graph(server.owner_id(), tier, limit) {
        Ok(graph) => Ok(ok_tool_result(&graph)),
        Err(_) => {
            server.log_degraded(DegradedEvent::error("memoweft_graph", "read"));
            Ok(ok_tool_result(&WorldGraphSummary::default()))
        }
    }
}

fn handle_session_window(server: &McpServer, obj: &Map<String, Value>) -> Result<Value, ToolDispatchError> {
    check_allowed_keys(obj, &["sessionId", "sessionIds", "query", "limit", "tier"])?;
    let session_id = opt_str(obj, "sessionId")?;
    let session_ids = opt_str_array(obj, "sessionIds", Some(5))?;
    let query = opt_str(obj, "query")?;
    let limit = opt_usize(obj, "limit", 1, 36)?;
    let tier = resolve_tier(obj, server.default_tier())?;

    if let Some(sids) = session_ids {
        if sids.is_empty() {
            return Err(ToolDispatchError::InvalidParams("'sessionIds' must contain at least 1 sessionId".into()));
        }
        let per_limit = limit.unwrap_or(10);
        return match server.memory().read_multi_session_memory_windows(
            server.owner_id(),
            &sids,
            query,
            per_limit,
            tier,
        ) {
            Ok(sessions) => Ok(ok_tool_result(&json!({ "sessions": sessions }))),
            Err(_) => {
                server.log_degraded(DegradedEvent::error("memoweft_session_window", "read"));
                Ok(ok_tool_result(&json!({ "sessions": [] })))
            }
        };
    }

    let Some(sid) = session_id else {
        return Err(ToolDispatchError::InvalidParams(
            "provide 'sessionId' or 'sessionIds' (up to 5)".into(),
        ));
    };
    let cap = limit.unwrap_or(14);
    match server
        .memory()
        .read_session_memory_window_for_query(server.owner_id(), sid, query, cap, tier)
    {
        Ok(bundle) => Ok(ok_tool_result(&bundle)),
        Err(_) => {
            server.log_degraded(DegradedEvent::error("memoweft_session_window", "read"));
            Ok(ok_tool_result(&json!({ "sessionId": sid, "totalTurns": 0, "turns": [] })))
        }
    }
}

fn safe_ingest_permissions(raw_content: &str, requested_cloud: bool) -> WorldPermissions {
    let allow_cloud_read = requested_cloud
        && !weft_core::is_secret_memory_text(raw_content)
        && !weft_core::contains_secret_material(raw_content);
    WorldPermissions {
        allow_local_read: true,
        allow_cloud_read,
        allow_inference: true,
    }
}

fn handle_ingest_user_message(server: &McpServer, obj: &Map<String, Value>) -> Result<Value, ToolDispatchError> {
    check_allowed_keys(obj, &["content", "sessionId", "occurredAt", "allowCloudRead", "originId"])?;
    let content = req_non_empty_str(obj, "content")?.to_string();
    let session_id = opt_str(obj, "sessionId")?.map(str::to_string);
    let occurred_at = validate_opt_rfc3339(obj, "occurredAt")?;
    // Fail-closed local-only default matching @memoweft/mcp-server@0.2.3 security boundary!
    let allow_cloud = opt_bool(obj, "allowCloudRead")?.unwrap_or(false);
    let origin_id = opt_str(obj, "originId")?.map(str::to_string);
    let permissions = safe_ingest_permissions(&content, allow_cloud);

    let res = retry_once(|| {
        server.memory().record_world_evidence(
            server.owner_id(),
            RecordEvidenceInput {
                source_kind: "spoken".into(),
                host_id: Some("mcp".into()),
                origin_id: origin_id.clone(),
                session_id: session_id.clone(),
                occurred_at: occurred_at.clone(),
                raw_content: content.clone(),
                permissions: Some(permissions),
                ..Default::default()
            },
        )
    });
    match res {
        Ok(ev) => Ok(ok_tool_result(&json!({
            "stored": true,
            "id": ev.id,
            "ownerId": server.owner_id(),
            "sourceKind": ev.source_kind,
            "sessionId": ev.session_id,
            "occurredAt": ev.occurred_at,
            "recordedAt": ev.recorded_at,
            "allowCloudRead": ev.permissions.allow_cloud_read,
        }))),
        Err(_) => {
            server.log_degraded(DegradedEvent::error("memoweft_ingest_user_message", "ingest"));
            Ok(ok_tool_result(&json!({ "stored": false, "degraded": true })))
        }
    }
}

fn handle_ingest_tool_result(server: &McpServer, obj: &Map<String, Value>) -> Result<Value, ToolDispatchError> {
    check_allowed_keys(obj, &["toolName", "result", "sessionId", "occurredAt", "allowCloudRead", "originId"])?;
    let tool_name = req_non_empty_str(obj, "toolName")?.to_string();
    let result_text = req_non_empty_str(obj, "result")?.to_string();
    let session_id = opt_str(obj, "sessionId")?.map(str::to_string);
    let occurred_at = validate_opt_rfc3339(obj, "occurredAt")?;
    // Fail-closed local-only default!
    let allow_cloud = opt_bool(obj, "allowCloudRead")?.unwrap_or(false);
    let origin_id = opt_str(obj, "originId")?.map(str::to_string);
    let raw_content = format!("[tool:{tool_name}] {result_text}");
    let permissions = safe_ingest_permissions(&raw_content, allow_cloud);

    let res = retry_once(|| {
        server.memory().record_world_evidence(
            server.owner_id(),
            RecordEvidenceInput {
                source_kind: "tool".into(),
                host_id: Some("mcp".into()),
                origin_id: origin_id.clone(),
                session_id: session_id.clone(),
                occurred_at: occurred_at.clone(),
                raw_content: raw_content.clone(),
                permissions: Some(permissions),
                ..Default::default()
            },
        )
    });
    match res {
        Ok(ev) => Ok(ok_tool_result(&json!({
            "stored": true,
            "id": ev.id,
            "ownerId": server.owner_id(),
            "sourceKind": ev.source_kind,
            "toolName": tool_name,
            "sessionId": ev.session_id,
            "occurredAt": ev.occurred_at,
            "recordedAt": ev.recorded_at,
            "allowCloudRead": ev.permissions.allow_cloud_read,
        }))),
        Err(_) => {
            server.log_degraded(DegradedEvent::error("memoweft_ingest_tool_result", "ingest"));
            Ok(ok_tool_result(&json!({ "stored": false, "degraded": true })))
        }
    }
}

fn handle_mute_cognition(server: &McpServer, obj: &Map<String, Value>) -> Result<Value, ToolDispatchError> {
    check_allowed_keys(obj, &["cognitionId", "muted", "reason"])?;
    let cognition_id = req_non_empty_str(obj, "cognitionId")?;
    let muted = opt_bool(obj, "muted")?.unwrap_or(true);
    let reason = opt_str(obj, "reason")?;

    let res = retry_once(|| {
        server
            .memory()
            .mute_world_cognition(server.owner_id(), cognition_id, muted, reason)
    });
    match res {
        Ok(out) => Ok(ok_tool_result(&out)),
        Err(_) => {
            server.log_degraded(DegradedEvent::error("memoweft_mute_cognition", "ingest"));
            Ok(ok_tool_result(&json!({ "muted": false, "degraded": true })))
        }
    }
}
