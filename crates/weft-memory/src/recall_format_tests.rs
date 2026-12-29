use crate::{MemoryService, ModelTier, RecordEpisodeInput, RecordEvidenceInput};
use weft_storage::WeftDb;

#[test]
fn dated_evidence_orders_chronologically_and_separates_prior_assistant_provenance() {
    let db = WeftDb::open_in_memory().unwrap();
    let svc = MemoryService::new(db);
    let owner = "owner-v32-chrono-prov";

    // Older shorter quote (higher raw term density) vs newer update quote
    svc.record_world_evidence(owner, RecordEvidenceInput {
        source_kind: "chat".into(),
        session_id: Some("session_010".into()),
        raw_content: "My friend Rachel moved to Chicago.".into(),
        occurred_at: Some("2023-05-24T10:00:00Z".into()),
        ..Default::default()
    }).unwrap();
    svc.record_world_evidence(owner, RecordEvidenceInput {
        source_kind: "chat".into(),
        session_id: Some("session_025".into()),
        raw_content: "Miami Beach sounds fun, but I've been there before. My friend Rachel actually just moved back to the suburbs again, so I want somewhere relaxed.".into(),
        occurred_at: Some("2023-05-27T10:00:00Z".into()),
        ..Default::default()
    }).unwrap();

    let lines = svc
        .recall_prompt_lines_with_tier(owner, "Where did Rachel move to?", 12, ModelTier::Local)
        .unwrap();
    let idx_old = lines.iter().position(|l| l.contains("2023-05-24") && l.contains("Chicago")).unwrap();
    let idx_new = lines.iter().position(|l| l.contains("2023-05-27") && l.contains("suburbs")).unwrap();
    assert!(idx_old < idx_new, "chronological timeline MUST place 2023-05-24 before 2023-05-27: {lines:?}");

    // Prior assistant price estimate MUST carry compact Prior AI provenance tag
    svc.record_episode(owner, RecordEpisodeInput {
        session_id: "session_006".into(),
        user_text: "I took a taxi from Tokyo airport for $60. Are there other transit options?".into(),
        assistant_text: Some("The Airport Limousine Bus takes you to major Tokyo hotels, and the bus fare is around $10-$20 depending on destination.".into()),
        occurred_at: Some("2023-05-20T09:00:00Z".into()),
        ..Default::default()
    }).unwrap();
    let bus_lines = svc
        .recall_prompt_lines_with_tier(owner, "How much is the Airport Limousine Bus fare to Tokyo hotels?", 12, ModelTier::Local)
        .unwrap();
    assert!(
        bus_lines.iter().any(|l| l.contains("| Prior AI:") && l.contains("$10-$20")),
        "assistant estimate must be tagged as compact Prior AI reference, got: {bus_lines:?}"
    );
}

#[test]
fn assistant_reply_is_preserved_even_when_user_turn_also_matches_query() {
    let db = WeftDb::open_in_memory().unwrap();
    let svc = MemoryService::new(db);
    let owner = "owner-v321-asst-preserve";

    svc.record_episode(owner, RecordEpisodeInput {
        session_id: "session_033".into(),
        user_text: "Summarize this Lawrence Livermore National Laboratory fusion ignition breakthrough article for me.".into(),
        assistant_text: Some("The Lawrence Livermore National Laboratory fusion ignition announcement quoted Dr. Arati Prabhakar, the President's Chief Advisor for Science and Technology.".into()),
        occurred_at: Some("2023-05-26T10:00:00Z".into()),
        ..Default::default()
    }).unwrap();
    svc.record_world_evidence(owner, RecordEvidenceInput {
        source_kind: "chat".into(),
        session_id: Some("session_033".into()),
        raw_content: "Summarize this Lawrence Livermore National Laboratory fusion ignition breakthrough article for me.".into(),
        occurred_at: Some("2023-05-26T10:00:00Z".into()),
        ..Default::default()
    }).unwrap();

    let lines = svc
        .recall_prompt_lines_with_tier(
            owner,
            "In our chat about the fusion breakthrough at Lawrence Livermore National Laboratory, who was the Chief Advisor mentioned?",
            12,
            ModelTier::Local,
        )
        .unwrap();
    assert!(
        lines.iter().any(|l| l.contains("| Prior AI:") && l.contains("Arati Prabhakar")),
        "assistant reply must not be dropped when user turn also shares topic keywords: {lines:?}"
    );
}

#[test]
fn breadth_first_budget_guarantees_multi_session_coverage_across_five_sessions() {
    let db = WeftDb::open_in_memory().unwrap();
    let svc = MemoryService::new(db);
    let owner = "owner-v321-five-sessions";
    let topics = [
        "repotting phalaenopsis moss pots and misting cedar shelves",
        "building terracotta drainage trays with pine bark chips",
        "pruning dendrobium spikes after the morning greenhouse tour",
        "mixing charcoal substrate for hanging glass terrariums",
        "arranging cattleya blooms near the south sunny window",
    ];
    for s_idx in 1..=5 {
        let sid = format!("session_00{s_idx}");
        let dt = format!("2023-05-0{s_idx}T10:00:00Z");
        let reps = if s_idx == 1 { 3 } else { 1 };
        for r in 0..reps {
            let raw = format!(
                "During my weekend botanical garden workshop #{s_idx}-{r}, I bought rare orchid item_{s_idx}_{r} while {}. {}",
                topics[s_idx - 1],
                format!("Session {s_idx} turn {r} unique greenhouse log note. ").repeat(10),
            );
            svc.record_world_evidence(owner, RecordEvidenceInput {
                source_kind: "chat".into(),
                session_id: Some(sid.clone()),
                raw_content: raw,
                occurred_at: Some(dt.clone()),
                ..Default::default()
            }).unwrap();
        }
    }

    let lines = svc
        .recall_prompt_lines_with_tier(
            owner,
            "How many botanical garden workshops and rare orchids did I buy across all sessions?",
            14,
            ModelTier::Local,
        )
        .unwrap();
    for s_idx in 1..=5 {
        let marker = format!("session_00{s_idx}");
        assert!(
            lines.iter().any(|l| l.contains(&marker)),
            "expected breadth-first guarantee to include {marker}, got: {lines:?}"
        );
    }
}

#[test]
fn dynamic_60_30_10_budget_prevents_evidence_starvation_and_preserves_historical_plan_tag() {
    use crate::{UpsertCognitionInput, world_compiler_schema::parse_compiler_json};
    let db = WeftDb::open_in_memory().unwrap();
    let svc = MemoryService::new(db);
    let owner = "owner-v321-budget-hist-plan";

    // Seed 10 genuinely distinct aquarium cognitions + 10 distinct raw evidence turns across 6 sessions
    let tank_logs = [
        "Set up Amazonia 20-gallon planted aquarium tank with neon tetras and driftwood.",
        "Cleaned canister filter sponge and tested nitrate levels in my main aquarium tank.",
        "Added five harlequin rasboras and java fern moss into the living room fish tank.",
        "Built a tiny 1-gallon desktop aquarium tank with guppies for my friend's kid.",
        "Replaced the LED timer hood on my saltwater nano reef tank near the balcony.",
        "Bought frozen brine shrimp and algae wafers for the community aquarium fish.",
        "Trimmed overgrown anubias roots and vacuumed gravel inside the betta tank.",
        "Installed a quiet sponge air pump in the breeding aquarium tank downstairs.",
        "Measured pH balance and added botanical almond leaves to the blackwater tank.",
        "Picked up ceramic bio-rings and replacement tubing for the aquarium tank sump.",
    ];
    for (idx, log) in tank_logs.iter().enumerate() {
        let i = idx + 1;
        let sid = format!("session_{:03}", (idx % 6) + 1);
        let ev = svc.record_world_evidence(owner, RecordEvidenceInput {
            source_kind: "chat".into(),
            session_id: Some(sid),
            raw_content: (*log).to_string(),
            occurred_at: Some(format!("2023-05-{:02}T10:00:00Z", i)),
            ..Default::default()
        }).unwrap();
        svc.upsert_world_cognition(owner, UpsertCognitionInput {
            content: format!("Aquarium note #{i}: {log}"),
            content_type: Some("fact".into()),
            scope: Some("durable".into()),
            evidence_ids: vec![ev.id],
            ..Default::default()
        }).unwrap();
    }
    // Seed an expired transient PLAN cognition (>7d old -> Historical, MUST render as [Historical Plan], NOT [Historical Fact]!)
    let plan_ev = svc.record_world_evidence(owner, RecordEvidenceInput {
        source_kind: "chat".into(),
        session_id: Some("session_009".into()),
        raw_content: "I am considering buying a quarantine aquarium tank next month.".into(),
        occurred_at: Some("2023-05-12T10:00:00Z".into()),
        ..Default::default()
    }).unwrap();
    let _plan_cog = svc.upsert_world_cognition(owner, UpsertCognitionInput {
        content: "Considering buying a quarantine aquarium tank".into(),
        content_type: Some("plan".into()),
        scope: Some("transient_state".into()),
        valid_at: Some("2023-05-12T10:00:00Z".into()),
        evidence_ids: vec![plan_ev.id.clone()],
        ..Default::default()
    }).unwrap();

    let lines = svc
        .recall_prompt_lines_with_tier(owner, "How many aquarium tanks and fish do I have?", 16, ModelTier::Local)
        .unwrap();
    let raw_ev_lines: Vec<&String> = lines
        .iter()
        .filter(|l| l.starts_with("[Source Quote") || l.starts_with("[Past Conversation"))
        .collect();
    let raw_ev_turns: usize = raw_ev_lines
        .iter()
        .map(|l| l.matches(" User: ").count().max(1))
        .sum();
    let st_cnt = lines.len().saturating_sub(raw_ev_lines.len());
    assert!(raw_ev_turns >= 8, "60% evidence floor must prevent evidence starvation, got raw_ev_turns={raw_ev_turns} across {} blocks, st={st_cnt}: {lines:?}", raw_ev_lines.len());
    assert!(st_cnt >= 4, "30% structured floor must preserve compiled cognitions, got st={st_cnt}: {lines:?}");
    assert!(
        lines.iter().any(|l| l.contains("Prior Plan") || l.contains("Historical Plan")),
        "historical plan MUST keep Plan modality rather than turning into Historical Fact: {lines:?}"
    );
    assert!(
        !lines.iter().any(|l| l.contains("Historical Fact") && l.contains("quarantine aquarium")),
        "plan cognition must never render as Historical Fact: {lines:?}"
    );

    // Also verify item-level batch validation rejects invalid entities AND dependent cognitions while preserving valid items
    let p = svc.prepare_session_compiler_prompt(owner, "session_009", ModelTier::Local).unwrap().unwrap();
    let valid_seg = p.segments[0].id.clone();
    let mixed = serde_json::json!({
        "status": "extract",
        "entities": [
            {"canonical_name": "BadGhostEntity", "kind": "person", "segment_ids": ["nonexistent_seg"]},
            {"canonical_name": "GoodAquarium", "kind": "topic", "segment_ids": [valid_seg]}
        ],
        "relationships": [
            {"source": "self", "target": "BadGhostEntity", "relation_type": "knows", "content": "Depends on rejected entity", "segment_ids": [valid_seg]}
        ],
        "events": [],
        "cognitions": [
            {"action": "upsert", "target": "BadGhostEntity", "perspective": "self", "speaker": "user", "content": "Bad entity cognition", "content_type": "fact", "scope": "durable", "segment_ids": [valid_seg]},
            {"action": "upsert", "target": "self", "perspective": "self", "speaker": "user", "content": "Valid quarantine plan note", "content_type": "plan", "scope": "durable", "segment_ids": [valid_seg]}
        ]
    });
    let parsed = parse_compiler_json(&mixed.to_string()).unwrap();
    let applied = svc.validate_and_apply_session_compiler_output(owner, "session_009", None, &p, &parsed).unwrap();
    assert_eq!(applied.entities_written, 1, "only GoodAquarium should be written");
    assert_eq!(applied.relationships_written, 0, "relationship referencing rejected BadGhostEntity must be dropped");
    assert_eq!(applied.cognitions_written, 1, "only valid cognition not referencing rejected entity should be written");
    assert_eq!(applied.items_dropped_invalid_ref, 3, "1 bad entity + 1 dependent rel + 1 dependent cognition dropped");
}

#[test]
fn recall_packet_v3_json_budget_modality_and_prompt_parity() {
    use crate::{
        RecallPacket, RecordEventInput, UpsertCognitionInput, RECALL_PACKET_SCHEMA_VERSION,
    };
    let db = WeftDb::open_in_memory().unwrap();
    let svc = MemoryService::new(db);
    let owner = "owner-v3-recall-packet";

    let ev1 = svc
        .record_world_evidence(
            owner,
            RecordEvidenceInput {
                source_kind: "spoken".into(),
                session_id: Some("sess-kyoto-1".into()),
                raw_content: "I am planning to visit Kyoto bamboo grove next spring with my camera.".into(),
                occurred_at: Some("2026-04-01T09:00:00Z".into()),
                ..Default::default()
            },
        )
        .unwrap();
    let ev2 = svc
        .record_world_evidence(
            owner,
            RecordEvidenceInput {
                source_kind: "spoken".into(),
                session_id: Some("sess-kyoto-1".into()),
                raw_content: "I bought a Fuji X100VI camera specifically for the Kyoto bamboo trip.".into(),
                occurred_at: Some("2026-04-01T09:05:00Z".into()),
                ..Default::default()
            },
        )
        .unwrap();
    // Active plan cognition
    let _active_plan = svc
        .upsert_world_cognition(
            owner,
            UpsertCognitionInput {
                content: "Plans to photograph Kyoto bamboo grove with Fuji X100VI".into(),
                content_type: Some("plan".into()),
                scope: Some("durable".into()),
                valid_at: Some("2026-04-01T09:00:00Z".into()),
                evidence_ids: vec![ev1.id.clone(), ev2.id.clone()],
                ..Default::default()
            },
        )
        .unwrap();
    // Superseded historical plan cognition
    let old_plan = svc
        .upsert_world_cognition(
            owner,
            UpsertCognitionInput {
                content: "Earlier plan to bring Sony camera to Kyoto bamboo grove".into(),
                content_type: Some("plan".into()),
                scope: Some("durable".into()),
                valid_at: Some("2025-11-01T09:00:00Z".into()),
                evidence_ids: vec![ev1.id.clone()],
                ..Default::default()
            },
        )
        .unwrap();
    svc.transition_world_cognition(
        owner,
        &old_plan,
        "supersede",
        None,
        "switched camera",
        Some(&ev2.id),
    )
    .unwrap();
    // Planned event
    svc.record_world_event(
        owner,
        RecordEventInput {
            event_type: Some("planned".into()),
            content: "Kyoto bamboo grove photography walk".into(),
            occurred_at: Some("2026-04-15T08:00:00Z".into()),
            time_expression: Some("next spring".into()),
            evidence_ids: vec![ev1.id.clone()],
            ..Default::default()
        },
    )
    .unwrap();

    let packet = svc
        .build_recall_packet_with_tier(owner, "Kyoto bamboo camera plan", 16, ModelTier::Local)
        .unwrap();
    assert_eq!(packet.schema_version, RECALL_PACKET_SCHEMA_VERSION);
    assert_eq!(packet.schema_version, 3);
    assert!(packet.elapsed_ms >= 0.0);
    assert_eq!(packet.budget.max_items, 16);
    assert_eq!(packet.budget.char_budget, 9_500);

    let expected_st = packet.cognitions.len()
        + packet.events.len()
        + packet.historical.len()
        + packet.relationships.len()
        + packet.commitments.len()
        + packet.durable_memories.len();
    assert_eq!(packet.budget.structured_items, expected_st);
    assert_eq!(packet.budget.evidence_items, packet.evidence_turns.len());
    assert_eq!(packet.budget.adjacent_items, packet.adjacent_context.len());
    assert!(packet.budget.structured_chars > 0);
    assert!(packet.budget.evidence_chars > 0);
    assert!(packet.matched_sessions.iter().any(|s| s.session_id == "sess-kyoto-1"));

    // Modality preservation checks
    assert!(packet.cognitions.iter().any(|c| c.content_type == "plan" && c.prompt_tag == "Plan"));
    assert!(packet.historical.iter().any(|h| h.content_type == "plan" && h.tag == "Historical Plan"));
    assert!(packet.events.iter().any(|e| e.event_type == "planned"));

    // JSON serialization round-trip preserves schemaVersion == 3
    let val = serde_json::to_value(&packet).unwrap();
    assert_eq!(val["schemaVersion"], 3);
    let roundtrip: RecallPacket = serde_json::from_value(val).unwrap();
    assert_eq!(roundtrip.render_prompt_lines(), packet.render_prompt_lines());

    // Rendered lines carry exact tags and match recall_prompt_lines_with_tier 100%
    let rendered = packet.render_prompt_lines();
    assert!(rendered.iter().any(|l| l.starts_with("[Plan]") && l.contains("Kyoto bamboo")));
    assert!(rendered.iter().any(|l| l.starts_with("[Historical Plan") && l.contains("Sony camera")));
    assert!(rendered.iter().any(|l| l.starts_with("[Planned Event")));
    let direct_lines = svc
        .recall_prompt_lines_with_tier(owner, "Kyoto bamboo camera plan", 16, ModelTier::Local)
        .unwrap();
    assert_eq!(rendered, direct_lines);

    // Content-type allow-list filtering works cleanly
    let mut filtered = packet.clone();
    filtered.filter_content_types(&["preference".to_string()]);
    assert!(filtered.cognitions.is_empty());
    assert!(filtered.historical.is_empty());
}

#[test]
fn initial_auto_recall_recovers_neighboring_subject_turn_without_language_heuristics() {
    let db = WeftDb::open_in_memory().unwrap();
    let svc = MemoryService::new(db);
    let owner = "owner-v313-neighbor-subject";

    svc.record_episode(owner, RecordEpisodeInput {
        session_id: "sess_family".into(),
        user_text: "刚从深圳出差回到南京，在宝安盯产线站得脚底板发酸。".into(),
        assistant_text: Some("出差辛苦了！去深圳有没有顺便见见你妹妹思思？".into()),
        occurred_at: Some("2026-03-01T20:00:00Z".into()),
        ..Default::default()
    }).unwrap();
    svc.record_episode(owner, RecordEpisodeInput {
        session_id: "sess_family".into(),
        user_text: "见了，跟她吃了顿牛肉火锅。她驾照刚过科目二，这阵子周末都在驾校练科目三。".into(),
        assistant_text: Some("思思行动力真强，边上班边考驾照。".into()),
        occurred_at: Some("2026-03-01T20:02:00Z".into()),
        ..Default::default()
    }).unwrap();

    let lines = svc
        .recall_prompt_lines_with_tier(owner, "最近在驾校练科目三的是谁？", 12, ModelTier::Local)
        .unwrap();
    let joined = lines.join("\n");
    assert!(
        joined.contains("科目三") && joined.contains("妹妹思思"),
        "default initial auto-recall must preserve ±1 neighbor context so dangling pronouns resolve to subject: {joined}"
    );
}
