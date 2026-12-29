use weft_memory::{AddManualInput, MemoryError, MemoryService, RecordEpisodeInput};
use weft_storage::WeftDb;

const OWNER: &str = "owner-phase6a-test";

#[test]
fn precision_forget_scrubs_memories_episodes_fts_vectors_portrait_and_survives_restart_and_consolidation() {
    let tmp = std::env::temp_dir().join(format!("weft-phase6a-{}.db", uuid::Uuid::new_v4().simple()));
    {
        let db = WeftDb::open(&tmp).unwrap();
        let svc = MemoryService::new(db);

        // Store 4 durable memories matching T5/T7
        svc.add_manual(OWNER, AddManualInput {
            text: "用户最常喝的饮品是无糖大麦茶。".into(),
            topic: Some("个人偏好".into()),
            explicit: Some(true),
            ..Default::default()
        }).unwrap();
        svc.add_manual(OWNER, AddManualInput {
            text: "用户当前主力研究项目代号：织星计划-V9。".into(),
            topic: Some("项目".into()),
            explicit: Some(true),
            ..Default::default()
        }).unwrap();
        svc.add_manual(OWNER, AddManualInput {
            text: "用户的内网测试机局域网 IP 是 192.168.88.99。".into(),
            topic: Some("设备环境".into()),
            explicit: Some(true),
            ..Default::default()
        }).unwrap();
        svc.add_manual(OWNER, AddManualInput {
            text: "用户不喜欢在报告里看到任何表情符号（emoji）。".into(),
            topic: Some("输出偏好".into()),
            explicit: Some(true),
            ..Default::default()
        }).unwrap();

        // Record multi-topic episode (T5a) + recall episode (T6)
        svc.record_episode(OWNER, RecordEpisodeInput {
            session_id: "s-m1".into(),
            user_text: "最近在折腾一台测试机，我习惯写脚本时一律用 2 个空格缩进，而且我平时最常喝的饮品是无糖大麦茶，手头主力研究项目代号叫「织星计划-V9」。".into(),
            assistant_text: Some("好的，给你三个变量名参考。".into()),
            ..Default::default()
        }).unwrap();
        svc.record_episode(OWNER, RecordEpisodeInput {
            session_id: "s-m2".into(),
            user_text: "你还记得我平时习惯喝什么饮品以及测试机 IP 吗？".into(),
            assistant_text: Some("记得：\n- 饮品：无糖大麦茶\n- 测试机 IP：192.168.88.99".into()),
            ..Default::default()
        }).unwrap();

        // Generate portrait before forgetting so portrait contains 无糖大麦茶
        let p_before = svc.generate_portrait(OWNER, true).unwrap();
        assert!(p_before.bullets.iter().any(|b| b.contains("大麦茶")));

        // Forget with full natural Chinese sentence INCLUDING preservation clause!
        let report = svc
            .forget_by_query(
                OWNER,
                "请彻底忘掉关于我喜欢喝无糖大麦茶的所有记忆，以后不要再提它；其他信息（比如测试机 IP 和报告习惯）保留不要删。",
            )
            .unwrap();
        assert!(report.deleted);
        assert_eq!(report.deleted_memories, 1);
        assert!(report.redacted_episodes >= 1);
        assert!(report.scrubbed_portrait);
        // Preservation clause must NOT suppress IP / report habits!
        assert!(!report.suppression_terms.iter().any(|t| t.contains("IP") || t.contains("报告")));

        // Forget turn itself must NOT be recorded as an episode!
        let ep_forget = svc.record_episode(OWNER, RecordEpisodeInput {
            session_id: "s-m5".into(),
            user_text: "请彻底忘掉关于我喜欢喝无糖大麦茶的所有记忆，以后不要再提它。".into(),
            assistant_text: Some("已彻底删除关于无糖大麦茶的记忆。".into()),
            ..Default::default()
        }).unwrap();
        assert!(ep_forget.is_none());

        // Implicit background extraction must be BLOCKED from re-introducing forgotten fact!
        let implicit_err = svc.add_manual(OWNER, AddManualInput {
            text: "用户平时习惯喝无糖大麦茶".into(),
            explicit: Some(false),
            ..Default::default()
        });
        assert!(matches!(
            implicit_err,
            Err(MemoryError::QualityRejected { code: "FORGOTTEN_SUPPRESSED", .. })
        ));
    }

    // Simulate full process restart by opening the same SQLite DB fresh!
    {
        let db = WeftDb::open(&tmp).unwrap();
        let svc = MemoryService::new(db);

        // Run idle consolidation after restart — must NEVER resurrect forgotten fact!
        let _ = svc.run_consolidation_now(OWNER, true).unwrap();

        // Zero hits for 大麦茶 across memories, history, episodes, portrait, sphere!
        let m_hits = svc.recall_memories(OWNER, "平时习惯喝什么饮品 大麦茶", 10).unwrap();
        assert!(m_hits.iter().all(|m| !m.text.contains("大麦茶")));

        let h_hits = svc.search_history(OWNER, "平时习惯喝什么饮品 大麦茶", 10).unwrap();
        assert!(h_hits.iter().all(|e| !e.text.contains("大麦茶") && !e.user_quote.contains("大麦茶") && !e.assistant_outcome.contains("大麦茶")));

        let sphere = svc.build_sphere(OWNER, 200, true).unwrap();
        let sphere_json = serde_json::to_string(&sphere).unwrap();
        assert!(!sphere_json.contains("大麦茶"), "sphere leaked forgotten term: {sphere_json}");

        // Unrelated facts preserved 100%!
        let ip_hits = svc.recall_memories(OWNER, "测试机 IP", 5).unwrap();
        assert!(ip_hits.iter().any(|m| m.text.contains("192.168.88.99")));
        let proj_hits = svc.recall_memories(OWNER, "织星计划", 5).unwrap();
        assert!(proj_hits.iter().any(|m| m.text.contains("织星计划-V9")));
        // Multi-topic episode survived with unrelated clauses intact!
        let ep_proj = svc.search_history(OWNER, "2 个空格缩进", 5).unwrap();
        assert!(ep_proj.iter().any(|e| e.user_quote.contains("织星计划-V9") && !e.user_quote.contains("大麦茶")));

        // Later EXPLICIT re-remembering lifts the tombstone cleanly!
        let re_added = svc.add_manual(OWNER, AddManualInput {
            text: "用户重新喜欢喝无糖大麦茶了".into(),
            explicit: Some(true),
            ..Default::default()
        }).unwrap();
        assert!(re_added.text.contains("大麦茶"));
        let recalled_again = svc.recall_memories(OWNER, "大麦茶", 5).unwrap();
        assert!(recalled_again.iter().any(|m| m.text.contains("大麦茶")));
    }

    let _ = std::fs::remove_file(&tmp);
}

#[test]
fn explicit_resave_strips_forget_meta_notes_and_preserves_tombstone() {
    let tmp = std::env::temp_dir().join(format!("weft-phase6a-meta-{}.db", uuid::Uuid::new_v4().simple()));
    let db = WeftDb::open(&tmp).unwrap();
    let svc = MemoryService::new(db);

    svc.add_manual(OWNER, AddManualInput {
        text: "用户平时常喝无糖大麦茶。".into(),
        explicit: Some(true),
        ..Default::default()
    }).unwrap();
    let report = svc.forget_by_query(OWNER, "忘掉我喝无糖大麦茶").unwrap();
    assert!(report.deleted);

    // Assistant tries to re-save an updated summary carrying a parenthetical forget meta-note.
    let saved = svc.add_manual(OWNER, AddManualInput {
        text: "用户的测试机局域网 IP 是 192.168.88.99（原记忆中的饮品信息已按要求删除，不要再提大麦茶）。".into(),
        explicit: Some(true),
        ..Default::default()
    }).unwrap();
    assert!(saved.text.contains("192.168.88.99"));
    assert!(!saved.text.contains("大麦茶"), "meta-note leaked forgotten keyword: {}", saved.text);

    // Tombstone must STILL block implicit background re-introduction!
    let implicit_err = svc.add_manual(OWNER, AddManualInput {
        text: "用户习惯喝无糖大麦茶".into(),
        explicit: Some(false),
        ..Default::default()
    });
    assert!(matches!(
        implicit_err,
        Err(MemoryError::QualityRejected { code: "FORGOTTEN_SUPPRESSED", .. })
    ));

    let _ = std::fs::remove_file(&tmp);
}

#[test]
fn forget_old_ip_never_harvests_or_deletes_new_ip_or_unrelated_facts() {
    let tmp = std::env::temp_dir().join(format!("weft-phase6a-ip-{}.db", uuid::Uuid::new_v4().simple()));
    let db = WeftDb::open(&tmp).unwrap();
    let svc = MemoryService::new(db);

    svc.add_manual(OWNER, AddManualInput {
        text: "用户的内网测试机局域网 IP 是 192.168.88.77。".into(),
        explicit: Some(true),
        ..Default::default()
    }).unwrap();
    svc.add_manual(OWNER, AddManualInput {
        text: "用户的内网测试机局域网 IP 为 192.168.88.99（2026-12-24 更新，替代旧地址 192.168.88.77）。".into(),
        explicit: Some(true),
        ..Default::default()
    }).unwrap();

    let report = svc.forget_by_query(OWNER, "192.168.88.77").unwrap();
    assert!(report.deleted);
    assert!(
        !report.suppression_terms.iter().any(|t| t.contains("192.168.88.99")),
        "forgetting old IP must NEVER add new IP to tombstones: {:?}",
        report.suppression_terms
    );
    let hits = svc.recall_memories(OWNER, "内网测试机 IP", 5).unwrap();
    assert!(hits.iter().any(|m| m.text.contains("192.168.88.99")), "new IP must survive: {hits:?}");
    assert!(hits.iter().all(|m| !m.text.contains("192.168.88.77")), "old IP must be gone: {hits:?}");

    let _ = std::fs::remove_file(&tmp);
}

#[test]
fn forgetting_multitopic_episode_by_id_never_hides_unrelated_memories_in_list() {
    let tmp = std::env::temp_dir().join(format!("weft-phase6a-ep-id-{}.db", uuid::Uuid::new_v4().simple()));
    let db = WeftDb::open(&tmp).unwrap();
    let svc = MemoryService::new(db);

    svc.add_manual(OWNER, AddManualInput {
        text: "我平时写代码习惯用深色高对比主题".into(),
        explicit: Some(false),
        ..Default::default()
    }).unwrap();
    svc.add_manual(OWNER, AddManualInput {
        text: "我的冷备份硬盘挂载在盘符 Z 盘".into(),
        explicit: Some(false),
        ..Default::default()
    }).unwrap();
    let ep = svc.record_episode(OWNER, RecordEpisodeInput {
        session_id: "s-qa3".into(),
        user_text: "顺便聊一句，我平时写代码习惯用深色高对比主题，而且我的冷备份硬盘挂载在盘符 Z 盘，平时爱喝无糖乌龙茶。".into(),
        assistant_text: Some("收到。".into()),
        ..Default::default()
    }).unwrap().expect("episode recorded");

    let rep = svc.forget_by_id_deep(OWNER, "episode", &ep.id).unwrap();
    assert!(rep.deleted);
    // Unrelated durable memories MUST still be returned by empty-query `search_memories` (/memory/items)!
    let list_after = svc.search_memories(OWNER, "", 20).unwrap();
    assert_eq!(list_after.len(), 2, "forgetting episode by ID must never hide unrelated durable memories: {list_after:?}");

    let _ = std::fs::remove_file(&tmp);
}
