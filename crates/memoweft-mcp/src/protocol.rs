//! MCP JSON-RPC 2.0 stdio transport loop, lifecycle handlers (`initialize`,
//! `notifications/initialized`, `ping`, `tools/list`, `tools/call`), and
//! privacy-safe structured degradation event logging (strictly to `stderr`).

use crate::handlers::{dispatch_tool_call, ToolDispatchError};
use crate::tools::tool_definitions;
use serde::Serialize;
use serde_json::{json, Value};
use std::io::{BufRead, Write};
use std::sync::Arc;
use weft_memory::{MemoryService, ModelTier};

pub const DEFAULT_PROTOCOL_VERSION: &str = "2025-03-26";
const SUPPORTED_PROTOCOL_VERSIONS: &[&str] = &["2024-11-05", "2025-03-26", "2025-06-18"];

const JSONRPC_PARSE_ERROR: i64 = -32700;
const JSONRPC_INVALID_REQUEST: i64 = -32600;
const JSONRPC_METHOD_NOT_FOUND: i64 = -32601;
const JSONRPC_INVALID_PARAMS: i64 = -32602;

/// Structured degradation event emitted strictly to `stderr` (never contains user text or secrets).
#[derive(Debug, Clone, Serialize)]
pub struct DegradedEvent {
    pub event: &'static str,
    pub tool: &'static str,
    pub op: &'static str,
    pub reason: &'static str,
}

impl DegradedEvent {
    pub const fn error(tool: &'static str, op: &'static str) -> Self {
        Self { event: "memory_degraded", tool, op, reason: "error" }
    }
}

pub type DegradedLogger = Arc<dyn Fn(DegradedEvent) + Send + Sync>;

#[derive(Debug, Clone)]
pub struct McpServerConfig {
    pub owner_id: String,
    pub default_tier: ModelTier,
}

impl Default for McpServerConfig {
    fn default() -> Self {
        Self {
            owner_id: "owner-local-default".to_string(),
            default_tier: ModelTier::Local,
        }
    }
}

pub struct McpServer {
    memory: MemoryService,
    owner_id: String,
    default_tier: ModelTier,
    logger: DegradedLogger,
}

impl McpServer {
    pub fn new(memory: MemoryService, config: McpServerConfig) -> Self {
        let default_logger: DegradedLogger = Arc::new(|ev: DegradedEvent| {
            if let Ok(line) = serde_json::to_string(&ev) {
                let _ = writeln!(std::io::stderr(), "{line}");
            }
        });
        Self::with_logger(memory, config, default_logger)
    }

    pub fn with_logger(
        memory: MemoryService,
        config: McpServerConfig,
        logger: DegradedLogger,
    ) -> Self {
        Self {
            memory,
            owner_id: config.owner_id,
            default_tier: config.default_tier,
            logger,
        }
    }

    pub fn memory(&self) -> &MemoryService {
        &self.memory
    }

    pub fn owner_id(&self) -> &str {
        &self.owner_id
    }

    pub fn default_tier(&self) -> ModelTier {
        self.default_tier
    }

    pub fn log_degraded(&self, event: DegradedEvent) {
        (self.logger)(event);
    }

    /// Process a single newline-delimited JSON-RPC 2.0 message.
    /// Returns `None` for blank lines or JSON-RPC notifications (e.g. `notifications/initialized`).
    pub fn handle_line(&self, raw_line: &str) -> Option<String> {
        let trimmed = raw_line.trim();
        if trimmed.is_empty() {
            return None;
        }
        let msg: Value = match serde_json::from_str(trimmed) {
            Ok(v) => v,
            Err(e) => {
                return Some(error_line(
                    Value::Null,
                    JSONRPC_PARSE_ERROR,
                    &format!("Parse error: {e}"),
                ));
            }
        };
        self.handle_value(&msg)
            .map(|v| serde_json::to_string(&v).unwrap_or_default())
    }

    pub fn handle_value(&self, msg: &Value) -> Option<Value> {
        let Some(obj) = msg.as_object() else {
            return Some(error_value(Value::Null, JSONRPC_INVALID_REQUEST, "Invalid Request"));
        };
        let id = obj.get("id").cloned();
        let is_notification = id.is_none();

        if obj.get("jsonrpc").and_then(Value::as_str) != Some("2.0") {
            return (!is_notification).then(|| {
                error_value(id.unwrap_or(Value::Null), JSONRPC_INVALID_REQUEST, "Invalid jsonrpc version")
            });
        }
        let Some(method) = obj.get("method").and_then(Value::as_str) else {
            return (!is_notification).then(|| {
                error_value(id.unwrap_or(Value::Null), JSONRPC_INVALID_REQUEST, "Missing method")
            });
        };

        // Notifications must not receive any JSON-RPC response.
        if is_notification || method == "notifications/initialized" || method.starts_with("notifications/") {
            return None;
        }

        let req_id = id.unwrap_or(Value::Null);
        let params = obj.get("params").cloned().unwrap_or_else(|| json!({}));

        match method {
            "initialize" => Some(ok_value(req_id, handle_initialize(&params))),
            "ping" => Some(ok_value(req_id, json!({}))),
            "tools/list" => Some(ok_value(req_id, json!({ "tools": tool_definitions() }))),
            "tools/call" => Some(handle_tools_call(self, req_id, &params)),
            _ => Some(error_value(
                req_id,
                JSONRPC_METHOD_NOT_FOUND,
                &format!("Method not found: {method}"),
            )),
        }
    }

    /// Run the blocking newline-delimited JSON-RPC stdio loop until EOF.
    /// Guarantees `writer` (`stdout`) receives strictly valid JSON-RPC lines only.
    pub fn run_stdio<R: BufRead, W: Write>(&self, mut reader: R, writer: &mut W) -> std::io::Result<()> {
        let mut line = String::new();
        loop {
            line.clear();
            let n = reader.read_line(&mut line)?;
            if n == 0 {
                break;
            }
            if let Some(resp) = self.handle_line(&line) {
                writer.write_all(resp.as_bytes())?;
                writer.write_all(b"\n")?;
                writer.flush()?;
            }
        }
        Ok(())
    }
}

fn handle_initialize(params: &Value) -> Value {
    let negotiated = params
        .get("protocolVersion")
        .and_then(Value::as_str)
        .filter(|v| SUPPORTED_PROTOCOL_VERSIONS.contains(v))
        .unwrap_or(DEFAULT_PROTOCOL_VERSION);
    json!({
        "protocolVersion": negotiated,
        "capabilities": {
            "tools": {}
        },
        "serverInfo": {
            "name": "memoweft-mcp",
            "version": env!("CARGO_PKG_VERSION")
        },
        "instructions": "Memoweft portable memory server. Use read tools (recall, list_*, graph, session_window) to query stored knowledge and session turns, and non-destructive write tools to record verbatim messages/tool outputs or toggle recall muting. Destructive and authorization-changing operations are intentionally excluded."
    })
}

fn handle_tools_call(server: &McpServer, req_id: Value, params: &Value) -> Value {
    let Some(obj) = params.as_object() else {
        return error_value(req_id, JSONRPC_INVALID_PARAMS, "tools/call params must be an object");
    };
    let Some(name) = obj.get("name").and_then(Value::as_str).map(str::trim).filter(|s| !s.is_empty()) else {
        return error_value(req_id, JSONRPC_INVALID_PARAMS, "tools/call requires non-empty 'name'");
    };
    let arguments = match obj.get("arguments") {
        None | Some(Value::Null) => json!({}),
        Some(v) if v.is_object() => v.clone(),
        Some(_) => {
            return error_value(req_id, JSONRPC_INVALID_PARAMS, "tools/call 'arguments' must be an object");
        }
    };
    match dispatch_tool_call(server, name, &arguments) {
        Ok(res) => ok_value(req_id, res),
        Err(ToolDispatchError::InvalidParams(msg)) => error_value(req_id, JSONRPC_INVALID_PARAMS, &msg),
    }
}

fn ok_value(id: Value, result: Value) -> Value {
    json!({ "jsonrpc": "2.0", "id": id, "result": result })
}

fn error_value(id: Value, code: i64, message: &str) -> Value {
    json!({
        "jsonrpc": "2.0",
        "id": id,
        "error": { "code": code, "message": message }
    })
}

fn error_line(id: Value, code: i64, message: &str) -> String {
    serde_json::to_string(&error_value(id, code, message)).unwrap_or_default()
}
