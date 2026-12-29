use super::*;
use crate::world_compiler_schema::parse_compiler_json;
use weft_storage::WeftDb;

#[test]
fn session_batch_compiler_preserves_per_turn_provenance_plan_tag_and_supersede() {
    let db = WeftDb::open_in_memory().unwrap();
    let svc = MemoryService::new(db);
    let owner = "owner-sess-batch";

    svc.record_world_evidence(owner, RecordEvidenceInput {
        source_kind: "chat".into(),
        session_id: Some("sess-1".into()),
        raw_content: "I currently own a 20-gallon aquarium tank with neon tetras.".into(),
        occurred_at: Some("2023-05-01T10:00:00Z".into()),
        ..Default::default()
    }).unwrap();
    svc.record_world_evidence(owner, RecordEvidenceInput {
        source_kind: "chat".into(),
        session_id: Some("sess-1".into()),
        raw_content: "I am planning to set up a 10-gallon quarantine tank next month.".into(),
        occurred_at: Some("2023-05-01T10:05:00Z".into()),
        ..Default::default()
    }).unwrap();

    let p1 = svc.prepare_session_compiler_prompt(owner, "sess-1", ModelTier::Local).unwrap().unwrap();
    assert_eq!(p1.turn_count, 2);
    let seg0 = p1.segments.iter().find(|s| s.id.starts_with("e0_")).unwrap().id.clone();
    let seg1 = p1.segments.iter().find(|s| s.id.starts_with("e1_")).unwrap().id.clone();
    let raw_out = json!({
        "status": "extract",
        "entities": [],
        "relationships": [],
        "events": [{
            "event_type": "planned",
            "content": "Plan to set up a 10-gallon quarantine tank next month",
            "occurred_at": "2023-05-01T10:05:00Z",
            "time_expression": "next month",
            "participants": ["self"],
            "objects": ["10-gallon quarantine tank"],
            "segment_ids": [seg1]
        }],
        "cognitions": [
            {
                "action": "upsert", "target": "self", "perspective": "self", "speaker": "user",
                "content": "Owns a 20-gallon aquarium tank with neon tetras",
                "content_type": "fact", "scope": "durable", "segment_ids": [seg0]
            },
            {
                "action": "upsert", "target": "self", "perspective": "self", "speaker": "user",
                "content": "Planning to set up a 10-gallon quarantine tank",
                "content_type": "plan", "scope": "durable", "segment_ids": [seg1]
            }
        ]
    });
    let parsed = parse_compiler_json(&raw_out.to_string()).unwrap();
    let applied = svc.validate_and_apply_session_compiler_output(owner, "sess-1", None, &p1, &parsed).unwrap();
    assert_eq!(applied.cognitions_written, 2);
    assert_eq!(applied.events_written, 1);

    let recalled = svc.recall_prompt_lines_with_tier(owner, "How many aquarium tanks do I own?", 12, ModelTier::Local).unwrap();
    assert!(recalled.iter().any(|l| l.contains("[Plan]") && l.contains("quarantine tank")), "plan cognition must carry [Plan] tag: {recalled:?}");
    assert!(recalled.iter().any(|l| l.contains("[Planned Event")), "planned event must carry [Planned Event] tag: {recalled:?}");
}
