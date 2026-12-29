//! Phase 2 integration tests: World graph, homonyms, perspectives, transitions,
//! alias evidence revocation, commitments propagation, and observed health revisions.

use rusqlite::params;
use weft_memory::{
    CurrentnessSurface, MemoryService, ModelTier, ObservedEvidenceInput, RecordEvidenceInput,
    RecordEventInput, UpsertCognitionInput, UpsertEntityInput, UpsertRelationshipInput,
    WorldPermissions,
};
use weft_storage::WeftDb;

const OWNER: &str = "owner-phase2-world-test";

#[test]
fn world_graph_homonyms_perspectives_transitions_alias_revocation_and_commitments() {
    let db = WeftDb::open_in_memory().unwrap();
    let mem = MemoryService::new(db.clone());

    let err = mem
        .record_world_evidence(
            OWNER,
            RecordEvidenceInput {
                source_kind: "assistant".into(),
                raw_content: "我觉得你住在成都".into(),
                ..Default::default()
            },
        )
        .unwrap_err();
    assert!(err.to_string().contains("NO_SELF_EVIDENCE"));

    let ev1 = mem
        .record_world_evidence(
            OWNER,
            RecordEvidenceInput {
                source_kind: "conversation".into(),
                origin_id: Some("msg-1".into()),
                raw_content: "我姐小岚在成都开花店，她喝拿铁，我只喝茶".into(),
                ..Default::default()
            },
        )
        .unwrap();
    let ev_alias = mem
        .record_world_evidence(
            OWNER,
            RecordEvidenceInput {
                source_kind: "conversation".into(),
                origin_id: Some("msg-alias".into()),
                raw_content: "大学同学小王外号叫大王，公司同事小王负责测试".into(),
                ..Default::default()
            },
        )
        .unwrap();
    let ev_move = mem
        .record_world_evidence(
            OWNER,
            RecordEvidenceInput {
                source_kind: "conversation".into(),
                origin_id: Some("msg-move".into()),
                raw_content: "小岚把花店搬去了重庆，我没搬".into(),
                ..Default::default()
            },
        )
        .unwrap();

    let wang_college = mem
        .upsert_world_entity(
            OWNER,
            UpsertEntityInput {
                kind: "person".into(),
                canonical_name: "小王".into(),
                disambiguator: Some("大学同学".into()),
                aliases: vec![],
                evidence_ids: vec![ev1.id.clone()],
                ..Default::default()
            },
        )
        .unwrap();
    let wang_college = mem
        .upsert_world_entity(
            OWNER,
            UpsertEntityInput {
                id: Some(wang_college.id.clone()),
                kind: "person".into(),
                canonical_name: "小王".into(),
                disambiguator: Some("大学同学".into()),
                aliases: vec!["大王".into()],
                evidence_ids: vec![ev_alias.id.clone()],
            },
        )
        .unwrap();
    let wang_work = mem
        .upsert_world_entity(
            OWNER,
            UpsertEntityInput {
                kind: "person".into(),
                canonical_name: "小王".into(),
                disambiguator: Some("公司同事".into()),
                evidence_ids: vec![ev_alias.id.clone()],
                ..Default::default()
            },
        )
        .unwrap();
    assert_ne!(wang_college.id, wang_work.id);
    assert_eq!(wang_college.aliases, vec!["大王".to_string()]);

    let xiaolan = mem
        .upsert_world_entity(
            OWNER,
            UpsertEntityInput {
                kind: "person".into(),
                canonical_name: "小岚".into(),
                evidence_ids: vec![ev1.id.clone()],
                ..Default::default()
            },
        )
        .unwrap();

    let _rel_id = mem
        .upsert_world_relationship(
            OWNER,
            UpsertRelationshipInput {
                source_entity_id: "self".into(),
                target_entity_id: xiaolan.id.clone(),
                relation_type: "sister".into(),
                content: "小岚是我的姐姐".into(),
                evidence_ids: vec![ev1.id.clone()],
                ..Default::default()
            },
        )
        .unwrap();
    let sphere = mem.build_sphere(OWNER, 100, true).unwrap();
    assert_eq!(sphere.relation_links.len(), 1);
    assert_eq!(sphere.relation_links[0].relation_type, "sister");
    assert_eq!(sphere.relation_links[0].target_name, "小岚");
    assert!(sphere.world_revision > 1);

    let _ev_obj = mem
        .record_world_event(
            OWNER,
            RecordEventInput {
                event_type: Some("occurred".into()),
                content: "小岚把花店从成都搬到重庆".into(),
                participants: vec![xiaolan.id.clone()],
                objects: vec!["花店".into(), "重庆".into()],
                evidence_ids: vec![ev_move.id.clone()],
                ..Default::default()
            },
        )
        .unwrap();

    let cog_cd = mem
        .upsert_world_cognition(
            OWNER,
            UpsertCognitionInput {
                target_kind: Some("entity".into()),
                target_id: Some(xiaolan.id.clone()),
                perspective_kind: Some("entity".into()),
                perspective_entity_ids: vec![xiaolan.id.clone()],
                content: "小岚的花店在成都".into(),
                content_type: Some("fact".into()),
                evidence_ids: vec![ev1.id.clone()],
                ..Default::default()
            },
        )
        .unwrap();
    let cog_cq = mem
        .transition_world_cognition(
            OWNER,
            &cog_cd,
            "supersede",
            Some(UpsertCognitionInput {
                target_kind: Some("entity".into()),
                target_id: Some(xiaolan.id.clone()),
                content: "小岚的花店在重庆".into(),
                content_type: Some("fact".into()),
                evidence_ids: vec![ev_move.id.clone()],
                ..Default::default()
            }),
            "moved_shop",
            Some(&ev_move.id),
        )
        .unwrap()
        .unwrap();

    let bundle = mem
        .query_visible_world_bundle(OWNER, "小岚 花店", ModelTier::Local, 10)
        .unwrap();
    assert!(bundle.current_cognitions.iter().any(|c| c.id == cog_cq && c.content.contains("重庆")));
    assert!(bundle.historical_cognitions.iter().any(|c| c.id == cog_cd && c.status == "superseded"));
    assert_eq!(bundle.relationships.len(), 1);
    assert_eq!(bundle.events.len(), 1);

    let cmt = mem
        .record_world_commitment(
            OWNER,
            "sess-1",
            "ep-1",
            Some("asst-1"),
            "agreement",
            "双方决定按大学同学小王的方案排期",
            "我们就按大王的方案排期",
            &[ev_alias.id.clone()],
        )
        .unwrap()
        .unwrap();
    assert!(!cmt.is_empty());
    assert!(mem
        .record_world_commitment(OWNER, "sess-1", "ep-1", None, "commitment", "好的", "好的", &[])
        .unwrap()
        .is_none());

    let (_rev, invalidated) = mem
        .retract_world_evidence(OWNER, &ev_alias.id, true, "user_retracted")
        .unwrap();
    assert_eq!(invalidated, 1);
    let after_bundle = mem
        .query_visible_world_bundle(OWNER, "小王 排期", ModelTier::Local, 10)
        .unwrap();
    assert!(after_bundle.commitments.is_empty());

    let resurrect = mem.record_world_evidence(
        OWNER,
        RecordEvidenceInput {
            source_kind: "conversation".into(),
            origin_id: Some("msg-alias".into()),
            raw_content: "大学同学小王外号叫大王".into(),
            ..Default::default()
        },
    );
    assert!(resurrect.is_err());

    let cur_aliases = db
        .with_conn(|c| {
            Ok(weft_memory::world_currentness::current_entity_aliases(
                c,
                OWNER,
                &wang_college.id,
                CurrentnessSurface::Recall,
                ModelTier::Local,
                &chrono::Utc::now().to_rfc3339(),
            )?)
        })
        .unwrap();
    assert!(cur_aliases.is_empty());
}

#[test]
fn observed_health_revisions_permissions_and_true_withdrawal() {
    let db = WeftDb::open_in_memory().unwrap();
    let mem = MemoryService::new(db.clone());
    let key = "health:daily:2026-12-20";

    let r1 = mem
        .upsert_observed(
            OWNER,
            "desktop-1",
            ObservedEvidenceInput {
                source_key: key.into(),
                version: "2026-12-20T08:00:00.000Z".into(),
                content: "2026-12-20 睡眠 7.5 小时，静息心率 58".into(),
                occurred_at: "2026-12-20T00:00:00.000Z".into(),
                valid_at: "2026-12-20T00:00:00.000Z".into(),
                valid_until: None,
                permissions: WorldPermissions::observed_health(false),
            },
        )
        .unwrap();
    assert_eq!(r1.result_state, "applied");
    assert_eq!(mem.list_visible_observed_health(OWNER, ModelTier::Local).unwrap().len(), 1);
    assert_eq!(mem.list_visible_observed_health(OWNER, ModelTier::Cloud).unwrap().len(), 0);

    assert!(mem
        .upsert_observed(
            OWNER,
            "desktop-1",
            ObservedEvidenceInput {
                source_key: key.into(),
                version: "2026-12-20T07:00:00.000Z".into(),
                content: "stale".into(),
                occurred_at: "2026-12-20T00:00:00.000Z".into(),
                valid_at: "2026-12-20T00:00:00.000Z".into(),
                valid_until: None,
                permissions: WorldPermissions::observed_health(false),
            },
        )
        .is_err());

    let r2 = mem
        .update_observed_permissions(
            OWNER,
            "desktop-1",
            key,
            "2026-12-20T09:00:00.000Z",
            WorldPermissions::observed_health(true),
        )
        .unwrap();
    assert_eq!(r2.result_state, "applied");
    assert_eq!(mem.list_visible_observed_health(OWNER, ModelTier::Cloud).unwrap().len(), 1);

    let r3 = mem
        .retract_observed(OWNER, "desktop-1", key, "2026-12-20T10:00:00.000Z")
        .unwrap();
    assert_eq!(r3.result_state, "applied");
    assert_eq!(mem.list_visible_observed_health(OWNER, ModelTier::Local).unwrap().len(), 0);
    assert!(mem
        .upsert_observed(
            OWNER,
            "desktop-1",
            ObservedEvidenceInput {
                source_key: key.into(),
                version: "2026-12-20T09:30:00.000Z".into(),
                content: "delayed replay".into(),
                occurred_at: "2026-12-20T00:00:00.000Z".into(),
                valid_at: "2026-12-20T00:00:00.000Z".into(),
                valid_until: None,
                permissions: WorldPermissions::observed_health(false),
            },
        )
        .is_err());

    let hint: String = db
        .with_conn(|c| {
            Ok(c.query_row(
                "SELECT source_key_hint FROM world_observed_sources WHERE owner_id=?1",
                params![OWNER],
                |r| r.get(0),
            )?)
        })
        .unwrap();
    assert!(hint.is_empty());
}
