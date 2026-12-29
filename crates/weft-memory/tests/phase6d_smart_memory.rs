//! Phase 6D integration tests:
//! - Pure-Rust implicit natural-conversation memory distillation (without `memory_remember`)
//! - Chinese synonym / semantic concept recall across sessions
//! - Natural correction/update versioning existing durable items cleanly
//! - Cross-session episode fallback recall + Phase 6A forget suppression non-resurrection

use weft_memory::{MemoryService, RecordEpisodeInput};
use weft_storage::WeftDb;

const OWNER: &str = "owner-p6d-smart";

#[test]
fn implicit_distillation_chinese_semantic_recall_update_and_forget_safety() {
    let db = WeftDb::open_in_memory().unwrap();
    let svc = MemoryService::new(db);

    // 1. Natural casual user turn WITHOUT explicit "记住" or model calling `memory_remember`:
    let natural_turn = "顺便聊一句，我平时写报告最喜欢喝冷萃拿铁，另外我的测试树莓派地址是 192.168.50.88，以后技术文档不要用 emoji";
    let distilled = svc.distill_from_turn(OWNER, "sess-nat-1", natural_turn).unwrap();
    assert!(
        distilled.len() >= 3,
        "expected >= 3 distilled durable items from natural turn, got: {:?}",
        distilled.iter().map(|m| &m.text).collect::<Vec<_>>()
    );

    // 2. Cross-session Chinese synonym/paraphrase recall (sharing ZERO exact characters with stored nouns!):
    let drink_hits = svc.recall_for_turn(OWNER, "帮我点杯我爱喝的饮品", 6).unwrap();
    assert!(
        drink_hits.iter().any(|m| m.text.contains("冷萃拿铁")),
        "querying '饮品' must semantically recall '冷萃拿铁', got: {:?}",
        drink_hits.iter().map(|m| &m.text).collect::<Vec<_>>()
    );

    let net_hits = svc.recall_for_turn(OWNER, "我内网开发主机的 IP 是多少？", 6).unwrap();
    assert!(
        net_hits.iter().any(|m| m.text.contains("192.168.50.88")),
        "querying '内网主机 IP' must recall Raspberry Pi address, got: {:?}",
        net_hits.iter().map(|m| &m.text).collect::<Vec<_>>()
    );

    let style_hits = svc.recall_for_turn(OWNER, "写文档有什么格式忌讳或排版要求？", 6).unwrap();
    assert!(
        style_hits.iter().any(|m| m.text.to_lowercase().contains("emoji")),
        "querying '格式忌讳/排版' must recall no-emoji rule, got: {:?}",
        style_hits.iter().map(|m| &m.text).collect::<Vec<_>>()
    );

    // 3. Natural correction updates existing beverage memory in-place with revision history!
    let updated = svc
        .distill_from_turn(OWNER, "sess-nat-2", "我现在改喝冰美式，不再喝拿铁了")
        .unwrap();
    assert!(!updated.is_empty(), "natural correction must update durable memory");
    let drink_after = svc.recall_for_turn(OWNER, "我平时喝什么饮料？", 6).unwrap();
    assert!(
        drink_after.iter().any(|m| m.text.contains("冰美式") && m.version >= 2),
        "updated beverage memory should have version >= 2 and contain 冰美式, got: {:?}",
        drink_after.iter().map(|m| (&m.text, m.version)).collect::<Vec<_>>()
    );

    // 4. Precision forget scrubs beverage memory & blocks future implicit distillation from resurrecting it,
    //    while preserving unrelated Raspberry Pi IP and no-emoji formatting rule!
    let rep = svc
        .forget_by_query(OWNER, "请彻底忘掉我喝冰美式和拿铁的事，其他信息保留不要删")
        .unwrap();
    assert!(rep.deleted_memories >= 1);
    let after_forget = svc.recall_for_turn(OWNER, "我平时喝什么饮料？", 6).unwrap();
    assert!(
        after_forget.iter().all(|m| !m.text.contains("冰美式") && !m.text.contains("拿铁")),
        "forgotten beverage must not be recalled: {:?}",
        after_forget.iter().map(|m| &m.text).collect::<Vec<_>>()
    );
    // Re-running implicit distillation on old text MUST NOT resurrect the forgotten beverage!
    let re_distill = svc
        .distill_from_turn(OWNER, "sess-nat-3", "顺便说下我平时爱喝冰美式")
        .unwrap();
    assert!(re_distill.is_empty(), "suppressed tombstone must block implicit resurrection");
    // Unrelated facts MUST remain intact!
    let keep_net = svc.recall_for_turn(OWNER, "内网 IP", 6).unwrap();
    assert!(keep_net.iter().any(|m| m.text.contains("192.168.50.88")));
    let keep_style = svc.recall_for_turn(OWNER, "排版规范", 6).unwrap();
    assert!(keep_style.iter().any(|m| m.text.to_lowercase().contains("emoji")));

    // 5. Cross-session recall bridges non-suppressed episodes too!
    svc.record_episode(
        OWNER,
        RecordEpisodeInput {
            session_id: "sess-ep-1".into(),
            session_title: Some("会议记录".into()),
            user_text: "周五下午三点和产品评审会确认里程碑 V4 交付节点".into(),
            assistant_text: Some("好的，已了解周五评审会时间。".into()),
            ..Default::default()
        },
    )
    .unwrap();
    let ep_recall = svc.recall_for_turn(OWNER, "周五评审会和里程碑 V4", 6).unwrap();
    assert!(
        ep_recall.iter().any(|m| m.kind == "episode" && m.user_quote.contains("里程碑 V4")),
        "recall_for_turn must bridge matching non-suppressed episodes"
    );

    // 6. Interrogatives and one-off commands must NOT pollute durable memory!
    let q_res = svc
        .distill_from_turn(OWNER, "sess-q", "请问我平时喜欢喝什么饮料？帮我查一下今天的天气")
        .unwrap();
    assert!(q_res.is_empty(), "questions/one-off commands must not distill into durable memory");

    // 7. Storage/drive/mount + omitted-subject Chinese clauses must all distill with origin="auto"!
    let env_turn = "顺便聊一句，我平时写代码习惯用深色高对比主题，而且我的冷备份硬盘挂载在盘符 Z 盘，平时爱喝无糖乌龙茶。这次不需要调用任何工具，简短回复收到即可。";
    let env_distilled = svc.distill_from_turn(OWNER, "sess-env", env_turn).unwrap();
    assert!(
        env_distilled.iter().any(|m| m.text.contains("深色高对比主题"))
            && env_distilled.iter().any(|m| m.text.contains("Z 盘"))
            && env_distilled.iter().any(|m| m.text.contains("无糖乌龙茶"))
            && env_distilled.iter().all(|m| m.origin == "auto"),
        "theme, Z drive, and omitted-subject tea facts must all distill as origin=auto: {:?}",
        env_distilled.iter().map(|m| (&m.text, &m.origin)).collect::<Vec<_>>()
    );
}
