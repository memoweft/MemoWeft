//! MCP protocol handshake, whitelist enforcement, and full 9-tool lifecycle tests.

use memoweft_mcp::{McpServer, McpServerConfig, ALL_TOOL_NAMES};
use serde_json::{json, Value};
use weft_memory::{
    MemoryService, ModelTier, RecallPacket, RecordEventInput, UpsertCognitionInput,
    UpsertEntityInput, UpsertRelationshipInput, RECALL_PACKET_SCHEMA_VERSION,
};
use weft_storage::WeftDb;

const OWNER: &str = "owner-mcp-lifecycle";

fn make_server() -> (McpServer, MemoryService) {
    let db = WeftDb::open_in_memory().unwrap();
    let mem = MemoryService::new(db);
    let server = McpServer::new(
        mem.clone(),
        McpServerConfig { owner_id: OWNER.to_string(), default_tier: ModelTier::Local },
    );
    (server, mem)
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
    let result = &resp["result"];
    assert_eq!(result["isError"], false);
    assert!(result["content"][0]["text"].as_str().is_some());
    result["structuredContent"]["result"].clone()
}

#[test]
fn initialize_ping_notifications_and_exact_nine_whitelisted_tools() {
    let (server, _) = make_server();

    let init = rpc(
        &server,
        json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {
                "protocolVersion": "2025-03-26",
                "capabilities": {},
                "clientInfo": { "name": "test", "version": "1.0" }
            }
        }),
    );
    assert_eq!(init["result"]["protocolVersion"], "2025-03-26");
    assert_eq!(init["result"]["capabilities"], json!({ "tools": {} }));
    assert_eq!(init["result"]["serverInfo"]["name"], "memoweft-mcp");
    assert_eq!(init["result"]["serverInfo"]["version"], env!("CARGO_PKG_VERSION"));

    // notifications/initialized MUST emit zero response
    assert!(server
        .handle_line(r#"{"jsonrpc":"2.0","method":"notifications/initialized"}"#)
        .is_none());

    let ping = rpc(&server, json!({ "jsonrpc": "2.0", "id": 2, "method": "ping" }));
    assert_eq!(ping["result"], json!({}));

    let listed = rpc(&server, json!({ "jsonrpc": "2.0", "id": 3, "method": "tools/list" }));
    let tools = listed["result"]["tools"].as_array().unwrap();
    let mut names: Vec<&str> = tools.iter().map(|t| t["name"].as_str().unwrap()).collect();
    names.sort();
    let mut expected: Vec<&str> = ALL_TOOL_NAMES.to_vec();
    expected.sort();
    assert_eq!(names, expected, "must expose exact 9 whitelisted tools");
    assert_eq!(names.len(), 9);

    let forbidden = [
        "forget", "reset", "delete", "remove", "invalidate", "authorization",
        "archive", "merge", "export", "import", "portable", "update_profile",
    ];
    for tool in tools {
        let name = tool["name"].as_str().unwrap();
        let desc = tool["description"].as_str().unwrap().to_lowercase();
        for bad in forbidden {
            assert!(!name.contains(bad), "forbidden tool surface '{bad}' found in '{name}'");
        }
        for persona in ["i remember", "about you", "关于你", "回忆起"] {
            assert!(!desc.contains(persona), "non-neutral persona wording '{persona}' in '{name}'");
        }
    }
}

#[test]
fn full_mcp_lifecycle_ingest_recall_window_listings_graph_and_mute() {
    let (server, mem) = make_server();

    // 1. Ingest user message (defaults to allowCloudRead=false!)
    let ing1 = call_tool(
        &server,
        10,
        "memoweft_ingest_user_message",
        json!({
            "content": "My daily pour-over recipe uses 15g Ethiopian Yirgacheffe beans at 93C.",
            "sessionId": "sess-coffee-1",
            "occurredAt": "2026-05-01T08:00:00Z",
            "originId": "orig-coffee-1"
        }),
    );
    assert_eq!(ing1["stored"], true);
    assert_eq!(ing1["sourceKind"], "spoken");
    assert_eq!(ing1["allowCloudRead"], false);
    let ev1_id = ing1["id"].as_str().unwrap().to_string();

    // Idempotency check with same originId
    let ing1_dup = call_tool(
        &server,
        11,
        "memoweft_ingest_user_message",
        json!({
            "content": "My daily pour-over recipe uses 15g Ethiopian Yirgacheffe beans at 93C.",
            "sessionId": "sess-coffee-1",
            "originId": "orig-coffee-1"
        }),
    );
    assert_eq!(ing1_dup["id"].as_str().unwrap(), ev1_id);

    // 2. Ingest tool result (defaults to allowCloudRead=false!)
    let ing_tool = call_tool(
        &server,
        12,
        "memoweft_ingest_tool_result",
        json!({
            "toolName": "weather_api",
            "result": "{\"city\":\"Kyoto\",\"tempC\":21}",
            "sessionId": "sess-coffee-1",
            "occurredAt": "2026-05-01T08:05:00Z"
        }),
    );
    assert_eq!(ing_tool["stored"], true);
    assert_eq!(ing_tool["sourceKind"], "tool");
    assert_eq!(ing_tool["allowCloudRead"], false);

    // Seed active + historical cognitions, entity, relationship, and event tied to ev1
    let cog_id = mem
        .upsert_world_cognition(
            OWNER,
            UpsertCognitionInput {
                content: "Prefers 15g Ethiopian Yirgacheffe pour-over coffee at 93C".into(),
                content_type: Some("preference".into()),
                evidence_ids: vec![ev1_id.clone()],
                ..Default::default()
            },
        )
        .unwrap();
    let old_cog = mem
        .upsert_world_cognition(
            OWNER,
            UpsertCognitionInput {
                content: "Previously brewed French press dark roast coffee".into(),
                content_type: Some("preference".into()),
                evidence_ids: vec![ev1_id.clone()],
                ..Default::default()
            },
        )
        .unwrap();
    mem.transition_world_cognition(OWNER, &old_cog, "supersede", None, "switched brewer", Some(&ev1_id))
        .unwrap();

    let ent = mem
        .upsert_world_entity(
            OWNER,
            UpsertEntityInput {
                kind: "thing".into(),
                canonical_name: "Yirgacheffe".into(),
                evidence_ids: vec![ev1_id.clone()],
                ..Default::default()
            },
        )
        .unwrap();
    mem.upsert_world_relationship(
        OWNER,
        UpsertRelationshipInput {
            source_entity_id: "self".into(),
            target_entity_id: ent.id.clone(),
            relation_type: "brews".into(),
            content: "Brews Ethiopian Yirgacheffe every morning".into(),
            evidence_ids: vec![ev1_id.clone()],
            ..Default::default()
        },
    )
    .unwrap();
    mem.record_world_event(
        OWNER,
        RecordEventInput {
            event_type: Some("occurred".into()),
            content: "Dialed in Ethiopian Yirgacheffe pour-over recipe".into(),
            occurred_at: Some("2026-05-01T08:00:00Z".into()),
            evidence_ids: vec![ev1_id.clone()],
            ..Default::default()
        },
    )
    .unwrap();

    // 3. memoweft_recall returns valid RecallPacket v3 in structuredContent.result AND text content
    let recall_resp = rpc(
        &server,
        json!({
            "jsonrpc": "2.0",
            "id": 13,
            "method": "tools/call",
            "params": {
                "name": "memoweft_recall",
                "arguments": { "query": "Ethiopian Yirgacheffe coffee recipe", "limit": 16 }
            }
        }),
    );
    let structured_pkt: RecallPacket =
        serde_json::from_value(recall_resp["result"]["structuredContent"]["result"].clone()).unwrap();
    let text_pkt: RecallPacket =
        serde_json::from_str(recall_resp["result"]["content"][0]["text"].as_str().unwrap()).unwrap();
    assert_eq!(structured_pkt.schema_version, RECALL_PACKET_SCHEMA_VERSION);
    assert_eq!(text_pkt.schema_version, 3);
    assert!(structured_pkt.cognitions.iter().any(|c| c.id == cog_id));
    assert!(structured_pkt.evidence_turns.iter().any(|e| e.user_excerpt.contains("Yirgacheffe")));
    assert!(structured_pkt.matched_sessions.iter().any(|s| s.session_id == "sess-coffee-1"));

    // contentTypes filter narrows cognitions accurately
    let plan_only: RecallPacket = serde_json::from_value(call_tool(
        &server,
        130,
        "memoweft_recall",
        json!({ "query": "Ethiopian Yirgacheffe coffee recipe", "contentTypes": ["plan"] }),
    ))
    .unwrap();
    assert!(plan_only.cognitions.is_empty());

    // 4. memoweft_session_window (single & batch)
    let win = call_tool(
        &server,
        14,
        "memoweft_session_window",
        json!({ "sessionId": "sess-coffee-1", "query": "Yirgacheffe" }),
    );
    assert_eq!(win["sessionId"], "sess-coffee-1");
    assert_eq!(win["totalTurns"], 2);

    let batch = call_tool(
        &server,
        15,
        "memoweft_session_window",
        json!({ "sessionIds": ["sess-coffee-1"] }),
    );
    assert_eq!(batch["sessions"].as_array().unwrap().len(), 1);

    // 5. list_cognitions (active vs includeHistorical), list_evidence, list_events, graph
    let active_cogs = call_tool(&server, 16, "memoweft_list_cognitions", json!({}));
    assert_eq!(active_cogs.as_array().unwrap().len(), 1);
    assert_eq!(active_cogs[0]["id"], cog_id);

    let all_cogs = call_tool(&server, 161, "memoweft_list_cognitions", json!({ "includeHistorical": true }));
    assert_eq!(all_cogs.as_array().unwrap().len(), 2);

    let evs = call_tool(&server, 17, "memoweft_list_evidence", json!({}));
    assert_eq!(evs.as_array().unwrap().len(), 2);

    let events = call_tool(&server, 18, "memoweft_list_events", json!({}));
    assert_eq!(events.as_array().unwrap().len(), 1);

    let graph = call_tool(&server, 19, "memoweft_graph", json!({}));
    assert_eq!(graph["stats"]["entityCount"], 1);
    assert_eq!(graph["stats"]["relationshipCount"], 1);

    // 6. memoweft_mute_cognition hides from recall without deleting or changing confidence
    let muted = call_tool(&server, 20, "memoweft_mute_cognition", json!({ "cognitionId": cog_id }));
    assert_eq!(muted["muted"], true);
    assert_eq!(muted["cognition"]["id"], cog_id);
    assert!(muted["cognition"]["mutedAt"].is_string());

    let after_mute: RecallPacket = serde_json::from_value(call_tool(
        &server,
        21,
        "memoweft_recall",
        json!({ "query": "Ethiopian Yirgacheffe coffee recipe" }),
    ))
    .unwrap();
    assert!(!after_mute.cognitions.iter().any(|c| c.id == cog_id));

    let unmuted = call_tool(
        &server,
        22,
        "memoweft_mute_cognition",
        json!({ "cognitionId": cog_id, "muted": false }),
    );
    assert_eq!(unmuted["muted"], false);
    assert!(unmuted["cognition"]["mutedAt"].is_null());

    // Nonexistent cognition returns not-found cleanly (not degraded)
    let missing = call_tool(
        &server,
        23,
        "memoweft_mute_cognition",
        json!({ "cognitionId": "cog-does-not-exist" }),
    );
    assert_eq!(missing["muted"], false);
    assert!(missing["cognition"].is_null());
}
