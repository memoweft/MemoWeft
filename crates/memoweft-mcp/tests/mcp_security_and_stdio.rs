//! Cloud-tier isolation, JSON-RPC error validation, safe degradation, and stdio binary E2E tests.

use memoweft_mcp::{DegradedEvent, McpServer, McpServerConfig};
use serde_json::{json, Value};
use std::io::{BufRead, BufReader, Cursor, Write};
use std::process::{Command, Stdio};
use std::sync::{Arc, Mutex};
use weft_memory::{MemoryService, ModelTier, RecallPacket};
use weft_storage::WeftDb;

const OWNER: &str = "owner-mcp-security";

fn make_server(tier: ModelTier) -> McpServer {
    let db = WeftDb::open_in_memory().unwrap();
    McpServer::new(
        MemoryService::new(db),
        McpServerConfig { owner_id: OWNER.to_string(), default_tier: tier },
    )
}

fn rpc(server: &McpServer, req: Value) -> Value {
    let line = serde_json::to_string(&req).unwrap();
    let resp = server.handle_line(&line).expect("expected JSON-RPC response");
    serde_json::from_str(&resp).unwrap()
}

fn call_tool(server: &McpServer, id: i64, name: &str, args: Value) -> Value {
    let resp = rpc(
        server,
        json!({
            "jsonrpc": "2.0",
            "id": id,
            "method": "tools/call",
            "params": { "name": name, "arguments": args }
        }),
    );
    assert!(resp.get("error").is_none(), "unexpected RPC error for {name}: {resp}");
    assert_eq!(resp["result"]["isError"], false);
    resp["result"]["structuredContent"]["result"].clone()
}

#[test]
fn cloud_tier_isolation_blocks_default_local_only_ingests() {
    let server = make_server(ModelTier::Local);

    // Default allowCloudRead = false (fail-closed local-only!)
    call_tool(
        &server,
        1,
        "memoweft_ingest_user_message",
        json!({
            "content": "Private local medical note: titanium knee brace serial XZ9941.",
            "sessionId": "sess-private-local"
        }),
    );
    call_tool(
        &server,
        2,
        "memoweft_ingest_tool_result",
        json!({
            "toolName": "local_vault",
            "result": "Internal local ledger code QZ7788",
            "sessionId": "sess-private-local"
        }),
    );
    // Explicitly authorized cloud-readable message
    call_tool(
        &server,
        3,
        "memoweft_ingest_user_message",
        json!({
            "content": "Public hobby note: enjoys weekend acoustic guitar practice.",
            "sessionId": "sess-public-cloud",
            "allowCloudRead": true
        }),
    );

    // Local tier sees private local message
    let local_pkt: RecallPacket = serde_json::from_value(call_tool(
        &server,
        4,
        "memoweft_recall",
        json!({ "query": "titanium knee brace XZ9941", "tier": "local" }),
    ))
    .unwrap();
    assert!(!local_pkt.evidence_turns.is_empty());

    // Cloud tier MUST NOT leak default-ingested message or tool result across ANY read tool
    let cloud_pkt: RecallPacket = serde_json::from_value(call_tool(
        &server,
        5,
        "memoweft_recall",
        json!({ "query": "titanium knee brace XZ9941 QZ7788", "tier": "cloud" }),
    ))
    .unwrap();
    assert!(cloud_pkt.evidence_turns.is_empty(), "cloud recall leaked local-only evidence: {cloud_pkt:?}");
    assert!(cloud_pkt.matched_sessions.is_empty());

    let cloud_ev = call_tool(&server, 6, "memoweft_list_evidence", json!({ "tier": "cloud" }));
    let ev_arr = cloud_ev.as_array().unwrap();
    assert_eq!(ev_arr.len(), 1);
    assert!(ev_arr[0]["rawContent"].as_str().unwrap().contains("acoustic guitar"));

    let cloud_win = call_tool(
        &server,
        7,
        "memoweft_session_window",
        json!({ "sessionId": "sess-private-local", "tier": "cloud" }),
    );
    assert_eq!(cloud_win["totalTurns"], 0);

    // Cloud-locked server cannot be widened to local via tool parameter
    let cloud_locked = make_server(ModelTier::Cloud);
    call_tool(
        &cloud_locked,
        8,
        "memoweft_ingest_user_message",
        json!({ "content": "Local-only secret project Orion-77", "sessionId": "sess-orion" }),
    );
    let attempted_local: RecallPacket = serde_json::from_value(call_tool(
        &cloud_locked,
        9,
        "memoweft_recall",
        json!({ "query": "Orion-77", "tier": "local" }),
    ))
    .unwrap();
    assert!(attempted_local.evidence_turns.is_empty(), "cloud-locked server must not widen to local");
}

#[test]
fn invalid_params_and_protocol_errors_return_jsonrpc_error_codes() {
    let server = make_server(ModelTier::Local);

    let parse_err: Value = serde_json::from_str(&server.handle_line("{bad json").unwrap()).unwrap();
    assert_eq!(parse_err["error"]["code"], -32700);

    let missing_method = rpc(&server, json!({ "jsonrpc": "2.0", "id": 1, "method": "no/such" }));
    assert_eq!(missing_method["error"]["code"], -32601);

    let empty_q = rpc(
        &server,
        json!({ "jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": { "name": "memoweft_recall", "arguments": { "query": "   " } } }),
    );
    assert_eq!(empty_q["error"]["code"], -32602);

    let bad_tier = rpc(
        &server,
        json!({ "jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": { "name": "memoweft_list_evidence", "arguments": { "tier": "root" } } }),
    );
    assert_eq!(bad_tier["error"]["code"], -32602);

    let too_many_sids = rpc(
        &server,
        json!({
            "jsonrpc": "2.0", "id": 4, "method": "tools/call",
            "params": { "name": "memoweft_session_window", "arguments": { "sessionIds": ["s1","s2","s3","s4","s5","s6"] } }
        }),
    );
    assert_eq!(too_many_sids["error"]["code"], -32602);

    let input = concat!(
        "{\"jsonrpc\":\"2.0\",\"id\":1,\"method\":\"ping\"}\n",
        "{\"jsonrpc\":\"2.0\",\"method\":\"notifications/initialized\"}\n",
        "{\"jsonrpc\":\"2.0\",\"id\":2,\"method\":\"tools/list\"}\n"
    );
    let mut output = Vec::new();
    server.run_stdio(Cursor::new(input.as_bytes()), &mut output).unwrap();
    let out_lines: Vec<&str> = std::str::from_utf8(&output).unwrap().lines().collect();
    assert_eq!(out_lines.len(), 2, "notifications must not produce stdout lines");
}

#[test]
fn memory_layer_failure_degrades_safely_and_logs_metadata_only() {
    let db = WeftDb::open_in_memory().unwrap();
    db.with_conn(|conn| {
        conn.execute_batch("DROP TABLE world_evidence; DROP TABLE world_cognitions;")?;
        Ok(())
    })
    .unwrap();
    let logged: Arc<Mutex<Vec<DegradedEvent>>> = Arc::new(Mutex::new(Vec::new()));
    let logged_clone = logged.clone();
    let server = McpServer::with_logger(
        MemoryService::new(db),
        McpServerConfig { owner_id: OWNER.to_string(), default_tier: ModelTier::Local },
        Arc::new(move |ev| logged_clone.lock().unwrap().push(ev)),
    );

    let secret_user_text = "SUPER_SENSITIVE_USER_SECRET_TEXT_42";
    let ingest_res = call_tool(
        &server,
        1,
        "memoweft_ingest_user_message",
        json!({ "content": secret_user_text }),
    );
    assert_eq!(ingest_res["stored"], false);
    assert_eq!(ingest_res["degraded"], true);

    let list_res = call_tool(&server, 2, "memoweft_list_evidence", json!({}));
    assert_eq!(list_res, json!([]));

    let mute_res = call_tool(&server, 3, "memoweft_mute_cognition", json!({ "cognitionId": "cog-1" }));
    assert_eq!(mute_res["muted"], false);
    assert_eq!(mute_res["degraded"], true);

    let events = logged.lock().unwrap();
    assert_eq!(events.len(), 3);
    let serialized = serde_json::to_string(&*events).unwrap();
    assert!(!serialized.contains(secret_user_text), "degradation log must never contain user text");
    assert_eq!(events[0].event, "memory_degraded");
    assert_eq!(events[0].tool, "memoweft_ingest_user_message");
    assert_eq!(events[0].op, "ingest");
    assert_eq!(events[1].tool, "memoweft_list_evidence");
    assert_eq!(events[1].op, "read");
}

#[test]
fn stdio_binary_e2e_keeps_stdout_pure_jsonrpc() {
    let mut child = Command::new(env!("CARGO_BIN_EXE_memoweft-mcp"))
        .args(["--db", ":memory:", "--owner", "owner-e2e-bin", "--tier", "local"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn memoweft-mcp binary");

    {
        let mut stdin = child.stdin.take().unwrap();
        writeln!(
            stdin,
            "{}",
            json!({ "jsonrpc": "2.0", "id": 1, "method": "initialize", "params": { "protocolVersion": "2025-03-26" } })
        )
        .unwrap();
        writeln!(stdin, r#"{{"jsonrpc":"2.0","method":"notifications/initialized"}}"#).unwrap();
        writeln!(
            stdin,
            "{}",
            json!({
                "jsonrpc": "2.0", "id": 2, "method": "tools/call",
                "params": { "name": "memoweft_ingest_user_message", "arguments": { "content": "Stdio e2e cycling route around Taihu Lake", "sessionId": "s-e2e" } }
            })
        )
        .unwrap();
        writeln!(
            stdin,
            "{}",
            json!({
                "jsonrpc": "2.0", "id": 3, "method": "tools/call",
                "params": { "name": "memoweft_recall", "arguments": { "query": "Taihu Lake cycling" } }
            })
        )
        .unwrap();
        stdin.flush().unwrap();
    }

    let stdout = child.stdout.take().unwrap();
    let lines: Vec<String> = BufReader::new(stdout).lines().map(Result::unwrap).collect();
    let status = child.wait().unwrap();
    assert!(status.success(), "memoweft-mcp exited with {status}");
    assert_eq!(lines.len(), 3, "expected exactly 3 pure JSON-RPC response lines on stdout: {lines:?}");

    let r1: Value = serde_json::from_str(&lines[0]).unwrap();
    assert_eq!(r1["result"]["serverInfo"]["name"], "memoweft-mcp");
    let r2: Value = serde_json::from_str(&lines[1]).unwrap();
    assert_eq!(r2["result"]["structuredContent"]["result"]["allowCloudRead"], false);
    let r3: Value = serde_json::from_str(&lines[2]).unwrap();
    let pkt: RecallPacket =
        serde_json::from_value(r3["result"]["structuredContent"]["result"].clone()).unwrap();
    assert_eq!(pkt.schema_version, 3);
    assert!(pkt.evidence_turns.iter().any(|t| t.user_excerpt.contains("Taihu Lake")));
}
