//! Neutral JSONL stdin/stdout evaluation bridge wrapping the unmodified production `MemoryService`.
//! Used by offline benchmark runners (LoCoMo / LongMemEval / M-Weft Chinese Dual-Subject Suite)
//! so evaluation exercises the exact real Rust memory kernel without special-casing.

use serde_json::{json, Value};
use std::io::{self, BufRead, Write};
use std::path::PathBuf;
use std::time::Instant;
use weft_memory::world_compiler::{
    is_likely_no_change_utterance, parse_compiler_json, WORLD_COMPILER_SYSTEM_PROMPT,
};
use weft_memory::world_reflection::{parse_reflection_json, ReflectionCluster};
use weft_memory::{
    AddManualInput, MemorySearchOptions, MemoryService, ModelTier, RecordEpisodeInput,
    RecordEvidenceInput, WorldPermissions, MAX_CONTEXT_TURNS,
};
use weft_storage::WeftDb;

fn parse_tier(v: Option<&str>) -> ModelTier {
    match v.unwrap_or("local").to_ascii_lowercase().as_str() {
        "cloud" => ModelTier::Cloud,
        _ => ModelTier::Local,
    }
}

fn parse_search_options(req: &Value, default_context_turns: usize) -> MemorySearchOptions {
    let exclude_session_ids = req
        .get("excludeSessionIds")
        .and_then(Value::as_array)
        .map(|arr| {
            arr.iter()
                .filter_map(Value::as_str)
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty())
                .collect()
        })
        .unwrap_or_default();
    let after = req
        .get("after")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string);
    let before = req
        .get("before")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string);
    let context_turns = req
        .get("contextTurns")
        .and_then(Value::as_u64)
        .map(|n| (n as usize).min(MAX_CONTEXT_TURNS))
        .unwrap_or(default_context_turns.min(MAX_CONTEXT_TURNS));
    let char_budget = req
        .get("charBudget")
        .and_then(Value::as_u64)
        .map(|n| n as usize);
    MemorySearchOptions {
        exclude_session_ids,
        after,
        before,
        context_turns,
        char_budget,
    }
}

pub fn run_eval_stdio(data_dir: PathBuf, db_path: PathBuf) -> anyhow::Result<()> {
    if let Some(parent) = db_path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let db = WeftDb::open(&db_path)?;
    let mem = MemoryService::with_data_dir(db, data_dir);
    let onnx_model = mem.semantic_encoder().map(|e| e.model_id().to_string());

    let stdin = io::stdin();
    let mut stdout = io::stdout().lock();
    writeln!(
        stdout,
        "{}",
        json!({ "ready": true, "onnxModel": onnx_model, "dbPath": db_path.display().to_string() })
    )?;
    stdout.flush()?;

    let mut last_clusters: Vec<ReflectionCluster> = Vec::new();
    for line in stdin.lock().lines() {
        let line = line?;
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let req: Value = match serde_json::from_str(trimmed) {
            Ok(v) => v,
            Err(e) => {
                writeln!(stdout, "{}", json!({ "ok": false, "error": format!("bad json: {e}") }))?;
                stdout.flush()?;
                continue;
            }
        };
        let cmd = req.get("cmd").and_then(Value::as_str).unwrap_or("");
        let owner = req.get("owner").and_then(Value::as_str).unwrap_or("eval-owner");

        let resp = match cmd {
            "ping" => json!({ "ok": true, "onnxModel": onnx_model }),

            "record_turn" => {
                let session_id = req.get("sessionId").and_then(Value::as_str).unwrap_or("sess-eval");
                let user_text = req.get("userText").and_then(Value::as_str).unwrap_or("");
                let assistant_text = req.get("assistantText").and_then(Value::as_str).map(str::to_string);
                let preceding_ai = req.get("precedingAi").and_then(Value::as_str).map(str::to_string);
                let occurred_at = req.get("occurredAt").and_then(Value::as_str).map(str::to_string);
                let allow_cloud = req.get("allowCloudRead").and_then(Value::as_bool).unwrap_or(true);
                let record_ep = req.get("recordEpisode").and_then(Value::as_bool).unwrap_or(true);
                let tier = parse_tier(req.get("tier").and_then(Value::as_str));

                if record_ep && !user_text.trim().is_empty() {
                    let _ = mem.record_episode(
                        owner,
                        RecordEpisodeInput {
                            session_id: session_id.to_string(),
                            session_title: req.get("sessionTitle").and_then(Value::as_str).map(str::to_string),
                            user_text: user_text.to_string(),
                            assistant_text,
                            channel: Some("eval".to_string()),
                            occurred_at: occurred_at.clone(),
                            event_id: None,
                        },
                    );
                }

                let ev_res = mem.record_world_evidence(
                    owner,
                    RecordEvidenceInput {
                        source_kind: "chat".to_string(),
                        session_id: Some(session_id.to_string()),
                        occurred_at,
                        raw_content: user_text.to_string(),
                        preceding_ai_context: preceding_ai,
                        permissions: Some(WorldPermissions {
                            allow_local_read: true,
                            allow_cloud_read: allow_cloud,
                            allow_inference: true,
                        }),
                        ..Default::default()
                    },
                );
                match ev_res {
                    Ok(ev) => {
                        let skip = is_likely_no_change_utterance(&ev.raw_content);
                        let prepared = if skip {
                            None
                        } else {
                            mem.prepare_compiler_prompt(owner, &ev.id, tier).ok().flatten()
                        };
                        json!({
                            "ok": true,
                            "evidenceId": ev.id,
                            "noChange": prepared.is_none(),
                            "systemPrompt": WORLD_COMPILER_SYSTEM_PROMPT,
                            "userPromptJson": prepared.map(|p| p.user_prompt_json),
                        })
                    }
                    Err(e) => json!({ "ok": false, "error": e.to_string() }),
                }
            }

            "apply_compile" => {
                let session_id = req.get("sessionId").and_then(Value::as_str).unwrap_or("sess-eval");
                let evidence_id = req.get("evidenceId").and_then(Value::as_str).unwrap_or("");
                let raw_llm = req.get("rawLlm").and_then(Value::as_str).unwrap_or("");
                let tier = parse_tier(req.get("tier").and_then(Value::as_str));
                match mem.prepare_compiler_prompt(owner, evidence_id, tier) {
                    Ok(Some(prepared)) => match parse_compiler_json(raw_llm) {
                        Ok(parsed) => match mem.validate_and_apply_compiler_output(owner, session_id, None, &prepared, &parsed) {
                            Ok(applied) => json!({ "ok": true, "state": applied.state, "terminalState": applied.terminal_state, "detail": applied.detail, "debug": format!("{applied:?}") }),
                            Err(feedback) => json!({ "ok": false, "validationFeedback": feedback }),
                        },
                        Err(err) => json!({ "ok": false, "parseError": err }),
                    },
                    Ok(None) => json!({ "ok": true, "result": { "state": "ineligible" } }),
                    Err(e) => json!({ "ok": false, "error": e.to_string() }),
                }
            }

            "prepare_session_compile" => {
                let session_id = req.get("sessionId").and_then(Value::as_str).unwrap_or("sess-eval");
                let tier = parse_tier(req.get("tier").and_then(Value::as_str));
                match mem.prepare_session_compiler_prompt(owner, session_id, tier) {
                    Ok(Some(prepared)) => json!({
                        "ok": true,
                        "noChange": false,
                        "turnCount": prepared.turn_count,
                        "systemPrompt": WORLD_COMPILER_SYSTEM_PROMPT,
                        "userPromptJson": prepared.user_prompt_json,
                    }),
                    Ok(None) => json!({ "ok": true, "noChange": true, "turnCount": 0 }),
                    Err(e) => json!({ "ok": false, "error": e.to_string() }),
                }
            }

            "apply_session_compile" => {
                let session_id = req.get("sessionId").and_then(Value::as_str).unwrap_or("sess-eval");
                let raw_llm = req.get("rawLlm").and_then(Value::as_str).unwrap_or("");
                let tier = parse_tier(req.get("tier").and_then(Value::as_str));
                match mem.prepare_session_compiler_prompt(owner, session_id, tier) {
                    Ok(Some(prepared)) => match parse_compiler_json(raw_llm) {
                        Ok(parsed) => match mem.validate_and_apply_session_compiler_output(owner, session_id, None, &prepared, &parsed) {
                            Ok(applied) => json!({
                                "ok": true,
                                "state": applied.state,
                                "terminalState": applied.terminal_state,
                                "entitiesWritten": applied.entities_written,
                                "relationshipsWritten": applied.relationships_written,
                                "eventsWritten": applied.events_written,
                                "cognitionsWritten": applied.cognitions_written,
                                "transitionsWritten": applied.transitions_written,
                                "itemsDroppedInvalidRef": applied.items_dropped_invalid_ref,
                            }),
                            Err(feedback) => json!({ "ok": false, "validationFeedback": feedback }),
                        },
                        Err(err) => json!({ "ok": false, "parseError": err }),
                    },
                    Ok(None) => json!({ "ok": true, "state": "ineligible" }),
                    Err(e) => json!({ "ok": false, "error": e.to_string() }),
                }
            }

            "add_manual" => {
                let text = req.get("text").and_then(Value::as_str).unwrap_or("").to_string();
                let topic = req.get("topic").and_then(Value::as_str).map(str::to_string);
                let pinned = req.get("pinned").and_then(Value::as_bool);
                let allow_cloud = req.get("allowCloudRead").and_then(Value::as_bool);
                match mem.add_manual(
                    owner,
                    AddManualInput {
                        text,
                        topic,
                        pinned,
                        explicit: Some(true),
                        allow_cloud_read: allow_cloud,
                        ..Default::default()
                    },
                ) {
                    Ok(item) => json!({ "ok": true, "item": item }),
                    Err(e) => json!({ "ok": false, "error": e.to_string() }),
                }
            }

            "index_and_associate" => {
                let t0 = Instant::now();
                let mut onnx_indexed = 0usize;
                if let Some(enc) = mem.semantic_encoder() {
                    let _ = mem.db().with_conn(|c| {
                        loop {
                            let n = weft_memory::semantic_index::index_pending_semantic_vectors(c, owner, &enc, 200).unwrap_or(0);
                            onnx_indexed += n;
                            if n < 200 {
                                break;
                            }
                        }
                        Ok(())
                    });
                }
                let assoc_edges = mem.rebuild_associations(owner).unwrap_or(0);
                let expired = mem.expire_stale_transient_cognitions(owner, 7).unwrap_or(0);
                json!({
                    "ok": true,
                    "onnxIndexed": onnx_indexed,
                    "assocEdges": assoc_edges,
                    "expiredTransient": expired,
                    "elapsedMs": (t0.elapsed().as_secs_f64() * 1000.0 * 100.0).round() / 100.0
                })
            }

            "prepare_reflections" => {
                let tier = parse_tier(req.get("tier").and_then(Value::as_str));
                last_clusters = mem.find_reflection_candidates(owner, tier).unwrap_or_default();
                let mut prompts = Vec::new();
                for (idx, cl) in last_clusters.iter().enumerate() {
                    if let Ok(Some(p)) = mem.prepare_reflection_prompt(owner, cl, tier) {
                        prompts.push(json!({
                            "idx": idx,
                            "systemPrompt": p.system_prompt,
                            "userPromptJson": p.user_prompt_json,
                            "sourceCount": cl.cognitions.len(),
                        }));
                    }
                }
                json!({ "ok": true, "prompts": prompts })
            }

            "apply_reflection" => {
                let idx = req.get("idx").and_then(Value::as_u64).unwrap_or(0) as usize;
                let raw_llm = req.get("rawLlm").and_then(Value::as_str).unwrap_or("");
                if let Some(cl) = last_clusters.get(idx) {
                    match parse_reflection_json(raw_llm) {
                        Ok(parsed) => match mem.apply_reflection_result(owner, cl, &parsed) {
                            Ok(cid) => json!({ "ok": true, "cognitionId": cid }),
                            Err(e) => json!({ "ok": false, "error": e.to_string() }),
                        },
                        Err(e) => json!({ "ok": false, "parseError": e }),
                    }
                } else {
                    json!({ "ok": false, "error": "invalid cluster idx" })
                }
            }

            "recall" => {
                let query = req.get("query").and_then(Value::as_str).unwrap_or("");
                let limit = req.get("limit").and_then(Value::as_u64).unwrap_or(16) as usize;
                let tier = parse_tier(req.get("tier").and_then(Value::as_str));
                let opts = parse_search_options(&req, 1);
                let t0 = Instant::now();
                match mem.build_recall_packet_with_options(owner, query, limit, tier, &opts) {
                    Ok(pkt) => json!({
                        "ok": true,
                        "lines": pkt.render_prompt_lines(),
                        "matchedSessions": pkt.matched_sessions,
                        "elapsedMs": (t0.elapsed().as_secs_f64() * 1000.0 * 100.0).round() / 100.0
                    }),
                    Err(e) => json!({ "ok": false, "error": e.to_string() }),
                }
            }

            "memory_search" => {
                let query = req.get("query").and_then(Value::as_str).unwrap_or("");
                let limit = req.get("limit").and_then(Value::as_u64).unwrap_or(12) as usize;
                let tier = parse_tier(req.get("tier").and_then(Value::as_str));
                let opts = parse_search_options(&req, 0);
                let t0 = Instant::now();
                match mem.search_ranked_memory_channel_with_options(owner, query, limit, tier, &opts) {
                    Ok(ch) => json!({
                        "ok": true,
                        "channel": ch,
                        "elapsedMs": (t0.elapsed().as_secs_f64() * 1000.0 * 100.0).round() / 100.0
                    }),
                    Err(e) => json!({ "ok": false, "error": e.to_string() }),
                }
            }

            "session_window" => {
                let sid = req.get("sessionId").and_then(Value::as_str).unwrap_or("").trim();
                let sids: Vec<String> = req
                    .get("sessionIds")
                    .and_then(Value::as_array)
                    .map(|arr| {
                        arr.iter()
                            .filter_map(Value::as_str)
                            .map(|s| s.trim().to_string())
                            .filter(|s| !s.is_empty())
                            .collect()
                    })
                    .unwrap_or_default();
                let query_opt = req
                    .get("query")
                    .and_then(Value::as_str)
                    .map(str::trim)
                    .filter(|s| !s.is_empty());
                let limit = req.get("limit").and_then(Value::as_u64).unwrap_or(18) as usize;
                let tier = parse_tier(req.get("tier").and_then(Value::as_str));
                let t0 = Instant::now();
                if !sids.is_empty() {
                    match mem.read_multi_session_memory_windows(owner, &sids, query_opt, limit, tier) {
                        Ok(sessions) => json!({
                            "ok": true,
                            "sessions": sessions,
                            "elapsedMs": (t0.elapsed().as_secs_f64() * 1000.0 * 100.0).round() / 100.0
                        }),
                        Err(e) => json!({ "ok": false, "error": e.to_string() }),
                    }
                } else {
                    match mem.read_session_memory_window_for_query(owner, sid, query_opt, limit, tier) {
                        Ok(bundle) => json!({
                            "ok": true,
                            "sessionId": bundle.session_id,
                            "totalTurns": bundle.total_turns,
                            "turns": bundle.turns,
                            "elapsedMs": (t0.elapsed().as_secs_f64() * 1000.0 * 100.0).round() / 100.0
                        }),
                        Err(e) => json!({ "ok": false, "error": e.to_string() }),
                    }
                }
            }

            "inspect_world" => {
                let tier = parse_tier(req.get("tier").and_then(Value::as_str));
                let bundle = mem.query_visible_world_bundle(owner, "", tier, 200).unwrap_or_default();
                let assoc_count = mem.load_galaxy_skeleton_edges(owner, 2_000).map(|v| v.len()).unwrap_or(0);
                json!({
                    "ok": true,
                    "currentCognitions": bundle.current_cognitions,
                    "historicalCognitions": bundle.historical_cognitions,
                    "relationships": bundle.relationships,
                    "events": bundle.events,
                    "commitments": bundle.commitments,
                    "associationCount": assoc_count
                })
            }

            "quit" => {
                writeln!(stdout, "{}", json!({ "ok": true, "bye": true }))?;
                stdout.flush()?;
                break;
            }

            _ => json!({ "ok": false, "error": format!("unknown cmd: {cmd}") }),
        };

        writeln!(stdout, "{resp}")?;
        stdout.flush()?;
    }
    Ok(())
}
