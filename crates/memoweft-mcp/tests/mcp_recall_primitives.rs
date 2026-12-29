//! MCP integration tests for Memoweft 3.2 Stage A retrieval primitives on `memoweft_recall`:
//! `excludeSessionIds`, `after`/`before` inclusive boundaries, `contextTurns` (0..=2),
//! backward compatibility when omitted, strict `-32602` validation, and cloud-tier privacy.

use memoweft_mcp::{McpServer, McpServerConfig};
use serde_json::{json, Value};
use weft_memory::{MemoryService, ModelTier, RecallPacket};
use weft_storage::WeftDb;

const OWNER: &str = "owner-mcp-primitives";

fn make_server() -> McpServer {
    let db = WeftDb::open_in_memory().unwrap();
    McpServer::new(
        MemoryService::new(db),
        McpServerConfig {
            owner_id: OWNER.to_string(),
            default_tier: ModelTier::Local,
        },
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
fn mcp_recall_supports_exclude_sessions_date_bounds_context_turns_and_cloud_privacy() {
    let server = make_server();

    // Seed 4 sessions across April..June with multi-turn context in May
    let seed_msgs = [
        ("s-apr", "2023-04-30T23:30:00Z", "April sourdough starter sourdough sourdough bake note", true),
        ("s-may1", "2023-05-01T08:00:00Z", "May1 bought rye flour for baking.", true),
        ("s-may1", "2023-05-01T08:02:00Z", "May1 fed my sourdough starter on May Day.", true),
        ("s-may1", "2023-05-01T08:04:00Z", "May1 let the dough cold proof overnight.", true),
        ("s-may2", "2023-05-31T23:40:00Z", "May31 PRIVATE_PIN_4411 secret bakery safe combo.", false),
        ("s-may2", "2023-05-31T23:45:00Z", "May31 baked country sourdough boule in Dutch oven.", true),
        ("s-may2", "2023-05-31T23:50:00Z", "May31 shared warm crust slices with friends.", true),
        ("s-jun", "2023-06-01T00:10:00Z", "June sourdough starter sourdough sourdough loaf log", true),
    ];
    for (idx, (sid, ts, content, cloud_ok)) in seed_msgs.iter().enumerate() {
        call_tool(
            &server,
            (idx + 1) as i64,
            "memoweft_ingest_user_message",
            json!({
                "content": content,
                "sessionId": sid,
                "occurredAt": ts,
                "allowCloudRead": cloud_ok
            }),
        );
    }

    // 1. Default `memoweft_recall` now expands ±1 chronological neighbor turns (contextTurns=1),
    //    while explicit `contextTurns: 0` still yields compact single-turn snippets.
    let default_pkt: RecallPacket = serde_json::from_value(call_tool(
        &server,
        100,
        "memoweft_recall",
        json!({ "query": "sourdough starter" }),
    ))
    .unwrap();
    assert_eq!(default_pkt.schema_version, 3);
    assert!(default_pkt.evidence_turns.iter().any(|t| !t.context_turns.is_empty()));

    let compact: RecallPacket = serde_json::from_value(call_tool(
        &server,
        1001,
        "memoweft_recall",
        json!({ "query": "sourdough starter", "contextTurns": 0 }),
    ))
    .unwrap();
    assert_eq!(compact.schema_version, 3);
    assert!(compact.evidence_turns.iter().all(|t| t.context_turns.is_empty()));

    // 2. Inclusive `after`/`before` + `excludeSessionIds` + `contextTurns = 1`
    let may_all: RecallPacket = serde_json::from_value(call_tool(
        &server,
        101,
        "memoweft_recall",
        json!({
            "query": "sourdough",
            "after": "2023-05-01",
            "before": "2023-05-31",
            "contextTurns": 1
        }),
    ))
    .unwrap();
    let may_sids: Vec<String> = may_all.matched_sessions.iter().map(|s| s.session_id.clone()).collect();
    assert!(may_sids.contains(&"s-may1".to_string()), "sids={may_sids:?}");
    assert!(may_sids.contains(&"s-may2".to_string()), "sids={may_sids:?}");
    assert!(!may_sids.contains(&"s-apr".to_string()));
    assert!(!may_sids.contains(&"s-jun".to_string()));

    // Context turns around May1 turn 2 MUST pull in turns 1 and 3
    let may1_turn = may_all
        .evidence_turns
        .iter()
        .find(|t| t.session_id.as_deref() == Some("s-may1"))
        .expect("s-may1 turn expected");
    assert_eq!(may1_turn.turn_range, Some((1, 3)));
    let blob1 = may1_turn.render_line();
    assert!(blob1.contains("rye flour") && blob1.contains("cold proof"), "got: {blob1}");

    // Excluding s-may1 leaves ONLY s-may2 inside May window
    let may_excl: RecallPacket = serde_json::from_value(call_tool(
        &server,
        102,
        "memoweft_recall",
        json!({
            "query": "sourdough",
            "after": "2023-05-01",
            "before": "2023-05-31",
            "excludeSessionIds": ["s-may1"],
            "contextTurns": 1
        }),
    ))
    .unwrap();
    let excl_sids: Vec<String> = may_excl.matched_sessions.iter().map(|s| s.session_id.clone()).collect();
    assert_eq!(excl_sids, vec!["s-may2".to_string()]);

    // 3. Cloud tier with contextTurns=2 MUST NOT leak private local-only neighbor in s-may2!
    let cloud_ctx: RecallPacket = serde_json::from_value(call_tool(
        &server,
        103,
        "memoweft_recall",
        json!({
            "query": "sourdough boule Dutch oven",
            "tier": "cloud",
            "contextTurns": 2
        }),
    ))
    .unwrap();
    let cloud_blob = cloud_ctx.render_prompt_lines().join("\n");
    assert!(cloud_blob.contains("Dutch oven") && cloud_blob.contains("warm crust"));
    assert!(!cloud_blob.contains("PRIVATE_PIN_4411"), "cloud leaked local-only neighbor: {cloud_blob}");

    // 4. Invalid `after` or out-of-range `contextTurns` returns JSON-RPC -32602
    let bad_date = rpc(
        &server,
        json!({
            "jsonrpc": "2.0", "id": 104, "method": "tools/call",
            "params": { "name": "memoweft_recall", "arguments": { "query": "sourdough", "after": "last-tuesday" } }
        }),
    );
    assert_eq!(bad_date["error"]["code"], -32602);

    let bad_ctx = rpc(
        &server,
        json!({
            "jsonrpc": "2.0", "id": 105, "method": "tools/call",
            "params": { "name": "memoweft_recall", "arguments": { "query": "sourdough", "contextTurns": 5 } }
        }),
    );
    assert_eq!(bad_ctx["error"]["code"], -32602);
}
