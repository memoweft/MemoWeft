//! Comprehensive tests for Memoweft 3.2 Stage A Pure-Rust Retrieval Channel Primitives:
//! 1. `exclude_session_ids` applied BEFORE Top-K scoring/truncation across episodes, world evidence,
//!    and world cognitions (genuinely paging from sessions #1-#2 to sessions #3-#5+).
//! 2. `after` / `before` inclusive recorded-timestamp bounds (`YYYY-MM-DD` -> 00:00:00Z .. 23:59:59.999Z)
//!    applied BEFORE Top-K scoring/truncation.
//! 3. `context_turns = 1 / 2` chronological neighbor expansion, overlapping range merging within
//!    a session, session-boundary preservation, ~9,500-char budget cap, and fail-closed privacy/
//!    cloud-deny/suppression enforcement.

use weft_memory::{
    MemorySearchOptions, MemoryService, ModelTier, RecordEpisodeInput, RecordEvidenceInput,
    UpsertCognitionInput, WorldPermissions,
};
use weft_storage::WeftDb;

#[test]
fn exclude_session_ids_filters_before_top_k_and_pages_to_deeper_sessions() {
    let db = WeftDb::open_in_memory().unwrap();
    let svc = MemoryService::new(db);
    let owner = "owner-prim-exclude";

    // Seed 14 distinct sessions all about ceramic pottery workshops, with sessions 1..=2 having
    // the densest keyword repetition so they naturally win Top-K first.
    for i in 1..=14usize {
        let sid = format!("session_{i:03}");
        let dt = format!("2023-05-{i:02}T10:00:00Z");
        let boost = if i <= 2 {
            "ceramic pottery kiln stoneware glaze pottery workshop ceramic studio"
        } else {
            "ceramic pottery workshop"
        };
        let text = format!(
            "At {boost} #{i}, I crafted unique artifact pot_item_{i:02} with birch ash glaze."
        );
        svc.record_episode(
            owner,
            RecordEpisodeInput {
                session_id: sid.clone(),
                user_text: text.clone(),
                assistant_text: Some(format!("Logged ceramic artifact pot_item_{i:02}.")),
                occurred_at: Some(dt.clone()),
                ..Default::default()
            },
        )
        .unwrap();
        let ev = svc
            .record_world_evidence(
                owner,
                RecordEvidenceInput {
                    source_kind: "chat".into(),
                    session_id: Some(sid),
                    raw_content: text,
                    occurred_at: Some(dt.clone()),
                    ..Default::default()
                },
            )
            .unwrap();
        svc.upsert_world_cognition(
            owner,
            UpsertCognitionInput {
                content: format!("Crafted ceramic pottery artifact pot_item_{i:02}"),
                content_type: Some("fact".into()),
                valid_at: Some(dt),
                evidence_ids: vec![ev.id],
                ..Default::default()
            },
        )
        .unwrap();
    }

    // Page 1: baseline search surfaces top sessions including session_001 and session_002
    let p1 = svc
        .search_ranked_memory_channel_with_options(
            owner,
            "ceramic pottery kiln stoneware workshop",
            12,
            ModelTier::Local,
            &MemorySearchOptions::default(),
        )
        .unwrap();
    let p1_sids: Vec<String> = p1.matched_sessions.iter().map(|s| s.session_id.clone()).collect();
    assert!(p1_sids.contains(&"session_001".to_string()), "page1={p1_sids:?}");
    assert!(p1_sids.contains(&"session_002".to_string()), "page1={p1_sids:?}");

    // Page 2: exclude ALL sessions returned in page 1 -> MUST surface previously unseen sessions
    // (sessions #11-#14) and ZERO excluded sessions in either recalled_lines or matched_sessions!
    let p2 = svc
        .search_ranked_memory_channel_with_options(
            owner,
            "ceramic pottery kiln stoneware workshop",
            12,
            ModelTier::Local,
            &MemorySearchOptions {
                exclude_session_ids: p1_sids.clone(),
                ..Default::default()
            },
        )
        .unwrap();
    let p2_sids: Vec<String> = p2.matched_sessions.iter().map(|s| s.session_id.clone()).collect();
    assert!(!p2_sids.is_empty(), "excluding page 1 must surface deeper sessions!");
    for ex in &p1_sids {
        assert!(!p2_sids.contains(ex), "excluded {ex} leaked into matched_sessions: {p2_sids:?}");
        assert!(
            !p2.recalled_lines.iter().any(|l| l.contains(ex)),
            "excluded {ex} leaked into recalled_lines: {:?}",
            p2.recalled_lines
        );
    }

    // Also verify excluding just top 2 sessions surfaces sessions #3, #4, #5 in top results,
    // and that sessions #1/#2 remain directly readable via session_window (never permanently muted).
    let p_skip2 = svc
        .search_ranked_memory_channel_with_options(
            owner,
            "ceramic pottery kiln stoneware workshop",
            12,
            ModelTier::Local,
            &MemorySearchOptions {
                exclude_session_ids: vec!["session_001".into(), "session_002".into()],
                ..Default::default()
            },
        )
        .unwrap();
    let skip2_sids: Vec<String> = p_skip2
        .matched_sessions
        .iter()
        .map(|s| s.session_id.clone())
        .collect();
    assert!(!skip2_sids.contains(&"session_001".to_string()));
    assert!(!skip2_sids.contains(&"session_002".to_string()));
    assert!(
        skip2_sids.len() >= 5,
        "excluding top 2 must still fill deeper sessions: {skip2_sids:?}"
    );
    let win1 = svc
        .read_session_memory_window_for_query(owner, "session_001", None, 10, ModelTier::Local)
        .unwrap();
    assert_eq!(win1.total_turns, 1, "excluded session must remain inspectable via session_window");
}

#[test]
fn after_and_before_inclusive_date_bounds_filter_before_top_k() {
    let db = WeftDb::open_in_memory().unwrap();
    let svc = MemoryService::new(db);
    let owner = "owner-prim-dates";

    let records = [
        ("session_apr", "2023-04-30T23:59:59Z", "April marathon training run marathon run marathon 10k"),
        ("session_may_start", "2023-05-01T00:05:00Z", "May Day morning marathon training run 5k"),
        ("session_may_mid", "2023-05-15T14:30:00Z", "Mid-May riverside marathon training run 8k"),
        ("session_may_end", "2023-05-31T23:55:00Z", "Late night May 31 marathon training run 6k"),
        ("session_jun", "2023-06-01T00:00:01Z", "June marathon training run marathon run marathon 12k"),
    ];
    for (sid, ts, text) in records {
        svc.record_episode(
            owner,
            RecordEpisodeInput {
                session_id: sid.into(),
                user_text: text.into(),
                occurred_at: Some(ts.into()),
                ..Default::default()
            },
        )
        .unwrap();
        svc.record_world_evidence(
            owner,
            RecordEvidenceInput {
                source_kind: "chat".into(),
                session_id: Some(sid.into()),
                raw_content: text.into(),
                occurred_at: Some(ts.into()),
                ..Default::default()
            },
        )
        .unwrap();
    }

    // Inclusive May window: MUST include 2023-05-01T00:05Z AND 2023-05-31T23:55Z,
    // MUST exclude 2023-04-30T23:59:59Z and 2023-06-01T00:00:01Z even though Apr/Jun have denser keywords!
    let may = svc
        .search_ranked_memory_channel_with_options(
            owner,
            "marathon training run",
            10,
            ModelTier::Local,
            &MemorySearchOptions {
                after: Some("2023-05-01".into()),
                before: Some("2023-05-31".into()),
                ..Default::default()
            },
        )
        .unwrap();
    let sids: Vec<String> = may.matched_sessions.iter().map(|s| s.session_id.clone()).collect();
    assert!(sids.contains(&"session_may_start".to_string()), "boundary start dropped: {sids:?}");
    assert!(sids.contains(&"session_may_mid".to_string()), "mid-range dropped: {sids:?}");
    assert!(sids.contains(&"session_may_end".to_string()), "boundary end day dropped: {sids:?}");
    assert!(!sids.contains(&"session_apr".to_string()), "April leaked: {sids:?}");
    assert!(!sids.contains(&"session_jun".to_string()), "June leaked: {sids:?}");

    // Single exact day window (`after == before`)
    let single = svc
        .search_ranked_memory_channel_with_options(
            owner,
            "marathon training run",
            10,
            ModelTier::Local,
            &MemorySearchOptions {
                after: Some("2023-05-31".into()),
                before: Some("2023-05-31".into()),
                ..Default::default()
            },
        )
        .unwrap();
    let single_sids: Vec<String> = single.matched_sessions.iter().map(|s| s.session_id.clone()).collect();
    assert_eq!(single_sids, vec!["session_may_end".to_string()]);
}

#[test]
fn context_turns_expands_merges_overlapping_ranges_respects_boundaries_and_privacy() {
    let db = WeftDb::open_in_memory().unwrap();
    let svc = MemoryService::new(db);
    let owner = "owner-prim-ctx";

    // Session A: 7 turns where turns 3 and 5 match "espresso", so with context_turns=1:
    //   turn 3 -> [2, 4] and turn 5 -> [4, 6] => MUST merge into a single range turns 2-6!
    //   turn 1 and turn 7 stay outside ±1 of turns 3 & 5.
    let turns_a = [
        ("Turn1 unrelated weather chatter about sunny park walks.", "Enjoy the walk!"),
        ("Turn2 I cleared space on the kitchen counter near the sink.", "Great setup space!"),
        ("Turn3 I unboxed my new Breville espresso grinder today.", "Awesome espresso upgrade!"),
        ("Turn4 I dialed the burr grind setting to level four.", "Level four is a solid start."),
        ("Turn5 The first double espresso shot had rich hazelnut crema.", "Sounds delicious!"),
        ("Turn6 Tomorrow I will try Ethiopian beans in that hopper.", "Ethiopian beans shine bright."),
        ("Turn7 Unrelated evening movie plans with neighbors.", "Have fun at the movie!"),
    ];
    for (idx, (u, a)) in turns_a.iter().enumerate() {
        let ts = format!("2023-06-10T09:{:02}:00Z", idx * 2);
        svc.record_episode(
            owner,
            RecordEpisodeInput {
                session_id: "sess_espresso".into(),
                user_text: (*u).into(),
                assistant_text: Some((*a).into()),
                occurred_at: Some(ts.clone()),
                ..Default::default()
            },
        )
        .unwrap();
        svc.record_world_evidence(
            owner,
            RecordEvidenceInput {
                source_kind: "chat".into(),
                session_id: Some("sess_espresso".into()),
                raw_content: (*u).into(),
                occurred_at: Some(ts),
                ..Default::default()
            },
        )
        .unwrap();
    }

    // Session B: separate session with a cloud-denied neighbor turn between visible turns!
    let turns_b = [
        ("TurnB1 Setting up morning barista routine at home.", true),
        ("TurnB2 PRIVATE_SECRET_TOKEN_9988 bank vault code for espresso cafe.", false),
        ("TurnB3 Brewed a bright espresso cortado on Sunday morning.", true),
        ("TurnB4 Paired the cortado with almond croissant pastries.", true),
    ];
    for (idx, (raw, allow_cloud)) in turns_b.iter().enumerate() {
        let ts = format!("2023-06-12T08:{:02}:00Z", idx * 2);
        svc.record_world_evidence(
            owner,
            RecordEvidenceInput {
                source_kind: "chat".into(),
                session_id: Some("sess_cortado".into()),
                raw_content: (*raw).into(),
                occurred_at: Some(ts),
                permissions: Some(WorldPermissions {
                    allow_local_read: true,
                    allow_cloud_read: *allow_cloud,
                    allow_inference: true,
                }),
                ..Default::default()
            },
        )
        .unwrap();
    }

    // 1. context_turns = 1 on Local: merges [2..4] + [4..6] into turns 2-6 inside sess_espresso,
    //    preserves User:/Assistant: roles, date, session boundary, and excludes Turn1 / Turn7.
    let pkt1 = svc
        .build_recall_packet_with_options(
            owner,
            "Breville espresso grinder hazelnut crema",
            14,
            ModelTier::Local,
            &MemorySearchOptions {
                context_turns: 1,
                ..Default::default()
            },
        )
        .unwrap();
    let esp_wins: Vec<_> = pkt1
        .evidence_turns
        .iter()
        .filter(|t| t.session_id.as_deref() == Some("sess_espresso"))
        .collect();
    assert_eq!(esp_wins.len(), 1, "overlapping ranges [2-4] & [4-6] must merge into 1 range: {esp_wins:?}");
    assert_eq!(esp_wins[0].turn_range, Some((2, 6)));
    let indices: Vec<usize> = esp_wins[0].context_turns.iter().map(|t| t.turn_index).collect();
    assert_eq!(indices, vec![2, 3, 4, 5, 6], "zero duplicates & exact merged range");
    let rendered_esp = esp_wins[0].render_line();
    assert!(rendered_esp.contains("2023-06-10"));
    assert!(rendered_esp.contains("sess_espresso"));
    assert!(rendered_esp.contains("User:") && rendered_esp.contains("Prior AI:"));
    assert!(rendered_esp.contains("Turn2") && rendered_esp.contains("Turn6"));
    assert!(!rendered_esp.contains("Turn1") && !rendered_esp.contains("Turn7"));
    // Session boundaries must never bleed across sessions
    assert!(!rendered_esp.contains("TurnB3"));

    // 2. context_turns = 2 reaches Turn1 and Turn7 inside sess_espresso and clamps >2 safely
    let pkt2 = svc
        .build_recall_packet_with_options(
            owner,
            "Breville espresso grinder hazelnut crema",
            14,
            ModelTier::Local,
            &MemorySearchOptions {
                context_turns: 9, // clamped to 2
                ..Default::default()
            },
        )
        .unwrap();
    let esp2 = pkt2
        .evidence_turns
        .iter()
        .find(|t| t.session_id.as_deref() == Some("sess_espresso"))
        .unwrap();
    assert_eq!(esp2.turn_range, Some((1, 7)));

    // 3. Cloud tier with context_turns = 2 MUST NEVER leak cloud-denied neighbor TurnB2!
    let pkt_cloud = svc
        .build_recall_packet_with_options(
            owner,
            "espresso cortado almond croissant",
            14,
            ModelTier::Cloud,
            &MemorySearchOptions {
                context_turns: 2,
                ..Default::default()
            },
        )
        .unwrap();
    let cloud_blob = pkt_cloud.render_prompt_lines().join("\n");
    assert!(cloud_blob.contains("TurnB3") && cloud_blob.contains("TurnB4"), "visible turns missing: {cloud_blob}");
    assert!(
        !cloud_blob.contains("PRIVATE_SECRET_TOKEN_9988") && !cloud_blob.contains("TurnB2"),
        "cloud-denied neighbor leaked via context_turns: {cloud_blob}"
    );
    assert!(
        cloud_blob.chars().count() <= 9_600,
        "expanded context must respect ~9,500-char budget cap"
    );
}
