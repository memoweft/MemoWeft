//! Unified Rust SQLite schema for MemoWeft World objects, Evidence truth layer,
//! 3-permission currentness gates, observed health sources, commitments, formation jobs,
//! clarifications, and hard-deleted origin tombstones.

use rusqlite::{params, Connection, OptionalExtension};

const WORLD_SCHEMA_SQL: &str = r#"
CREATE TABLE IF NOT EXISTS world_meta (
    owner_id TEXT PRIMARY KEY,
    world_revision INTEGER NOT NULL DEFAULT 1,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS world_evidence (
    owner_id TEXT NOT NULL,
    id TEXT NOT NULL,
    source_kind TEXT NOT NULL,
    host_id TEXT NOT NULL DEFAULT 'desktop',
    origin_id TEXT,
    session_id TEXT,
    message_id TEXT,
    occurred_at TEXT NOT NULL,
    recorded_at TEXT NOT NULL,
    raw_content TEXT NOT NULL,
    summary TEXT NOT NULL DEFAULT '',
    raw_content_hash TEXT NOT NULL DEFAULT '',
    allow_local_read INTEGER NOT NULL DEFAULT 1,
    allow_cloud_read INTEGER NOT NULL DEFAULT 1,
    allow_inference INTEGER NOT NULL DEFAULT 1,
    corrects_evidence_id TEXT,
    preceding_ai_context TEXT,
    deleted_at TEXT,
    PRIMARY KEY (owner_id, id)
);

CREATE UNIQUE INDEX IF NOT EXISTS ux_world_evidence_origin
    ON world_evidence (owner_id, origin_id) WHERE origin_id IS NOT NULL;
CREATE INDEX IF NOT EXISTS ix_world_evidence_occurred
    ON world_evidence (owner_id, occurred_at DESC);

CREATE VIRTUAL TABLE IF NOT EXISTS world_evidence_fts USING fts5(
    owner_id UNINDEXED,
    id UNINDEXED,
    summary,
    raw_content,
    tokenize = 'unicode61'
);

CREATE TABLE IF NOT EXISTS world_entities (
    owner_id TEXT NOT NULL,
    id TEXT NOT NULL,
    kind TEXT NOT NULL,
    canonical_name TEXT NOT NULL,
    disambiguator TEXT NOT NULL DEFAULT '',
    aliases_json TEXT NOT NULL DEFAULT '[]',
    archived_at TEXT,
    muted_at TEXT,
    invalid_at TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    PRIMARY KEY (owner_id, id)
);

CREATE UNIQUE INDEX IF NOT EXISTS ux_world_entities_name
    ON world_entities (owner_id, canonical_name, disambiguator) WHERE invalid_at IS NULL;
CREATE INDEX IF NOT EXISTS ix_world_entities_owner
    ON world_entities (owner_id, kind, canonical_name);

CREATE TABLE IF NOT EXISTS world_entity_aliases (
    owner_id TEXT NOT NULL,
    entity_id TEXT NOT NULL,
    alias TEXT NOT NULL,
    evidence_id TEXT NOT NULL,
    created_at TEXT NOT NULL,
    PRIMARY KEY (owner_id, entity_id, alias, evidence_id)
);

CREATE INDEX IF NOT EXISTS ix_world_entity_aliases_ev
    ON world_entity_aliases (owner_id, evidence_id);

CREATE TABLE IF NOT EXISTS world_relationships (
    owner_id TEXT NOT NULL,
    id TEXT NOT NULL,
    source_entity_id TEXT NOT NULL,
    target_entity_id TEXT NOT NULL,
    relation_type TEXT NOT NULL,
    content TEXT NOT NULL,
    bidirectional INTEGER NOT NULL DEFAULT 0,
    status TEXT NOT NULL DEFAULT 'active',
    valid_from TEXT,
    valid_to TEXT,
    formed_by TEXT NOT NULL DEFAULT 'compiler',
    confidence REAL NOT NULL DEFAULT 0.85,
    cred_status TEXT NOT NULL DEFAULT 'verified',
    archived_at TEXT,
    muted_at TEXT,
    invalid_at TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    PRIMARY KEY (owner_id, id)
);

CREATE INDEX IF NOT EXISTS ix_world_rel_owner_src
    ON world_relationships (owner_id, source_entity_id);
CREATE INDEX IF NOT EXISTS ix_world_rel_owner_dst
    ON world_relationships (owner_id, target_entity_id);

CREATE TABLE IF NOT EXISTS world_events (
    owner_id TEXT NOT NULL,
    id TEXT NOT NULL,
    event_type TEXT NOT NULL DEFAULT 'occurred',
    content TEXT NOT NULL,
    occurred_at TEXT,
    time_expression TEXT,
    participants_json TEXT NOT NULL DEFAULT '[]',
    objects_json TEXT NOT NULL DEFAULT '[]',
    facets_json TEXT NOT NULL DEFAULT '{}',
    formed_by TEXT NOT NULL DEFAULT 'compiler',
    confidence REAL NOT NULL DEFAULT 0.85,
    cred_status TEXT NOT NULL DEFAULT 'verified',
    archived_at TEXT,
    muted_at TEXT,
    invalid_at TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    PRIMARY KEY (owner_id, id)
);

CREATE INDEX IF NOT EXISTS ix_world_events_owner_time
    ON world_events (owner_id, occurred_at DESC);

CREATE TABLE IF NOT EXISTS world_cognitions (
    owner_id TEXT NOT NULL,
    id TEXT NOT NULL,
    target_kind TEXT NOT NULL DEFAULT 'self',
    target_id TEXT NOT NULL DEFAULT 'self',
    perspective_kind TEXT NOT NULL DEFAULT 'self',
    perspective_entity_ids_json TEXT NOT NULL DEFAULT '[]',
    speaker_kind TEXT NOT NULL DEFAULT 'user',
    content TEXT NOT NULL,
    content_type TEXT NOT NULL DEFAULT 'fact',
    scope TEXT NOT NULL DEFAULT 'durable',
    status TEXT NOT NULL DEFAULT 'active',
    valid_at TEXT,
    invalid_at TEXT,
    superseded_by_id TEXT,
    transition_reason TEXT,
    structured_claim_json TEXT NOT NULL DEFAULT '{}',
    formed_by TEXT NOT NULL DEFAULT 'compiler',
    confidence REAL NOT NULL DEFAULT 0.85,
    cred_status TEXT NOT NULL DEFAULT 'verified',
    pinned INTEGER NOT NULL DEFAULT 0,
    recall_count INTEGER NOT NULL DEFAULT 0,
    feedback_score REAL NOT NULL DEFAULT 0.0,
    last_accessed_at TEXT,
    archived_at TEXT,
    muted_at TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    PRIMARY KEY (owner_id, id)
);

CREATE INDEX IF NOT EXISTS ix_world_cog_owner_target
    ON world_cognitions (owner_id, target_kind, target_id, status);

CREATE VIRTUAL TABLE IF NOT EXISTS world_cognitions_fts USING fts5(
    owner_id UNINDEXED,
    id UNINDEXED,
    target_id UNINDEXED,
    content,
    tokenize = 'unicode61'
);

CREATE TABLE IF NOT EXISTS world_item_evidence (
    owner_id TEXT NOT NULL,
    object_kind TEXT NOT NULL,
    item_id TEXT NOT NULL,
    evidence_id TEXT NOT NULL,
    relation TEXT NOT NULL DEFAULT 'support',
    PRIMARY KEY (owner_id, object_kind, item_id, evidence_id, relation)
);

CREATE INDEX IF NOT EXISTS ix_world_item_ev_reverse
    ON world_item_evidence (owner_id, evidence_id);

CREATE TABLE IF NOT EXISTS world_transitions (
    owner_id TEXT NOT NULL,
    id TEXT NOT NULL,
    object_kind TEXT NOT NULL,
    prior_item_id TEXT NOT NULL,
    replacement_item_id TEXT,
    transition_kind TEXT NOT NULL,
    reason TEXT NOT NULL DEFAULT '',
    evidence_id TEXT,
    world_revision INTEGER NOT NULL DEFAULT 1,
    created_at TEXT NOT NULL,
    PRIMARY KEY (owner_id, id)
);

CREATE INDEX IF NOT EXISTS ix_world_transitions_prior
    ON world_transitions (owner_id, object_kind, prior_item_id);

CREATE TABLE IF NOT EXISTS world_observed_sources (
    owner_id TEXT NOT NULL,
    host_id TEXT NOT NULL,
    source_hash TEXT NOT NULL,
    source_key_hint TEXT NOT NULL DEFAULT '',
    evidence_id TEXT,
    version TEXT NOT NULL,
    payload_hash TEXT NOT NULL,
    permission_version TEXT NOT NULL,
    withdrawn_through TEXT,
    valid_at TEXT NOT NULL,
    valid_until TEXT,
    updated_at TEXT NOT NULL,
    PRIMARY KEY (owner_id, host_id, source_hash)
);

CREATE INDEX IF NOT EXISTS ix_world_observed_ev
    ON world_observed_sources (owner_id, evidence_id);

CREATE TABLE IF NOT EXISTS world_commitments (
    owner_id TEXT NOT NULL,
    id TEXT NOT NULL,
    conversation_id TEXT NOT NULL DEFAULT '',
    episode_id TEXT NOT NULL DEFAULT '',
    assistant_message_id TEXT,
    kind TEXT NOT NULL,
    content TEXT NOT NULL,
    raw_quote TEXT NOT NULL DEFAULT '',
    dependency_evidence_ids_json TEXT NOT NULL DEFAULT '[]',
    status TEXT NOT NULL DEFAULT 'active',
    invalidated_reason TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    PRIMARY KEY (owner_id, id)
);

CREATE INDEX IF NOT EXISTS ix_world_commitments_owner_status
    ON world_commitments (owner_id, status, updated_at DESC);

CREATE TABLE IF NOT EXISTS world_formation_jobs (
    owner_id TEXT NOT NULL,
    job_id TEXT NOT NULL,
    session_id TEXT NOT NULL,
    evidence_ids_json TEXT NOT NULL DEFAULT '[]',
    state TEXT NOT NULL DEFAULT 'pending',
    attempts INTEGER NOT NULL DEFAULT 0,
    next_attempt_at TEXT,
    last_error TEXT,
    terminal_state TEXT,
    terminal_detail TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    completed_at TEXT,
    PRIMARY KEY (owner_id, job_id)
);

CREATE INDEX IF NOT EXISTS ix_world_formation_jobs_ready
    ON world_formation_jobs (owner_id, state, next_attempt_at, created_at);

CREATE TABLE IF NOT EXISTS world_clarifications (
    owner_id TEXT NOT NULL,
    clarification_id TEXT NOT NULL,
    session_id TEXT NOT NULL DEFAULT '',
    source_job_id TEXT,
    question TEXT NOT NULL,
    target_hint TEXT,
    candidate_ids_json TEXT NOT NULL DEFAULT '[]',
    state TEXT NOT NULL DEFAULT 'open',
    answer_evidence_id TEXT,
    opened_at TEXT NOT NULL,
    answered_at TEXT,
    resolved_at TEXT,
    PRIMARY KEY (owner_id, clarification_id)
);

CREATE INDEX IF NOT EXISTS ix_world_clarifications_owner_state
    ON world_clarifications (owner_id, state, opened_at DESC);

CREATE TABLE IF NOT EXISTS world_hard_deleted_origins (
    owner_id TEXT NOT NULL,
    origin_hash TEXT NOT NULL,
    evidence_id TEXT NOT NULL,
    deleted_at TEXT NOT NULL,
    PRIMARY KEY (owner_id, origin_hash)
);

CREATE TABLE IF NOT EXISTS memory_associations (
    owner_id TEXT NOT NULL,
    src_kind TEXT NOT NULL,
    src_id TEXT NOT NULL,
    dst_kind TEXT NOT NULL,
    dst_id TEXT NOT NULL,
    weight REAL NOT NULL DEFAULT 0.0,
    reason_kind TEXT NOT NULL DEFAULT 'semantic',
    co_recall_count INTEGER NOT NULL DEFAULT 0,
    updated_at TEXT NOT NULL,
    PRIMARY KEY (owner_id, src_kind, src_id, dst_kind, dst_id)
);

CREATE INDEX IF NOT EXISTS ix_memory_assoc_src
    ON memory_associations (owner_id, src_kind, src_id, weight DESC);
CREATE INDEX IF NOT EXISTS ix_memory_assoc_owner_src_id
    ON memory_associations (owner_id, src_id, weight DESC);
CREATE INDEX IF NOT EXISTS ix_memory_assoc_dst
    ON memory_associations (owner_id, dst_kind, dst_id, weight DESC);
CREATE INDEX IF NOT EXISTS ix_memories_owner_id
    ON memories (owner_id, id);
CREATE INDEX IF NOT EXISTS ix_memories_owner_domain_topic
    ON memories (owner_id, domain, topic_key);
CREATE INDEX IF NOT EXISTS ix_memories_owner_pinned
    ON memories (owner_id, pinned DESC, updated_at DESC);
CREATE INDEX IF NOT EXISTS ix_memories_owner_updated
    ON memories (owner_id, updated_at DESC);
CREATE INDEX IF NOT EXISTS ix_memories_owner_text
    ON memories (owner_id, text);

CREATE TABLE IF NOT EXISTS memory_spatial_layout (
    owner_id TEXT NOT NULL,
    kind TEXT NOT NULL,
    id TEXT NOT NULL,
    x REAL NOT NULL,
    y REAL NOT NULL,
    z REAL NOT NULL,
    birth_x REAL NOT NULL,
    birth_y REAL NOT NULL,
    birth_z REAL NOT NULL,
    peak_x REAL NOT NULL,
    peak_y REAL NOT NULL,
    peak_z REAL NOT NULL,
    layout_rev INTEGER NOT NULL DEFAULT 1,
    updated_at TEXT NOT NULL,
    PRIMARY KEY (owner_id, kind, id)
);

CREATE INDEX IF NOT EXISTS ix_memory_spatial_owner_rev
    ON memory_spatial_layout (owner_id, layout_rev DESC);
"#;

pub fn initialize_world_schema(conn: &Connection) -> rusqlite::Result<()> {
    conn.execute_batch(WORLD_SCHEMA_SQL)?;
    let has_local_col: bool = conn.query_row(
        "SELECT EXISTS(SELECT 1 FROM pragma_table_info('memories') WHERE name='allow_local_read')",
        [],
        |r| r.get(0),
    )?;
    if !has_local_col {
        conn.execute_batch(
            "ALTER TABLE memories ADD COLUMN allow_local_read INTEGER NOT NULL DEFAULT 1;
             ALTER TABLE memories ADD COLUMN allow_cloud_read INTEGER NOT NULL DEFAULT 1;
             ALTER TABLE memories ADD COLUMN allow_inference INTEGER NOT NULL DEFAULT 1;
             ALTER TABLE memories ADD COLUMN edited_text TEXT;
             UPDATE memories SET allow_cloud_read = 0 WHERE secret = 1;",
        )?;
    }
    let has_feedback_col: bool = conn.query_row(
        "SELECT EXISTS(SELECT 1 FROM pragma_table_info('world_cognitions') WHERE name='feedback_score')",
        [],
        |r| r.get(0),
    )?;
    if !has_feedback_col {
        conn.execute_batch(
            "ALTER TABLE world_cognitions ADD COLUMN feedback_score REAL NOT NULL DEFAULT 0.0;",
        )?;
    }
    let has_owner_col: bool = conn.query_row(
        "SELECT EXISTS(SELECT 1 FROM pragma_table_info('world_cognitions') WHERE name='epistemic_owner')",
        [],
        |r| r.get(0),
    )?;
    if !has_owner_col {
        conn.execute_batch(
            "ALTER TABLE world_cognitions ADD COLUMN epistemic_owner TEXT NOT NULL DEFAULT 'user';",
        )?;
    }
    Ok(())
}

pub fn current_world_revision(conn: &Connection, owner_id: &str) -> rusqlite::Result<u64> {
    let rev: Option<i64> = conn
        .query_row(
            "SELECT world_revision FROM world_meta WHERE owner_id = ?1",
            params![owner_id],
            |r| r.get(0),
        )
        .optional()?;
    Ok(rev.unwrap_or(1).max(1) as u64)
}

pub fn advance_world_revision(
    conn: &Connection,
    owner_id: &str,
    now_iso: &str,
) -> rusqlite::Result<u64> {
    let next = current_world_revision(conn, owner_id)?.saturating_add(1);
    conn.execute(
        "INSERT INTO world_meta (owner_id, world_revision, updated_at) VALUES (?1, ?2, ?3)
         ON CONFLICT(owner_id) DO UPDATE SET world_revision = excluded.world_revision, updated_at = excluded.updated_at",
        params![owner_id, next as i64, now_iso],
    )?;
    Ok(next)
}

pub fn ensure_world_revision_at_least(
    conn: &Connection,
    owner_id: &str,
    min_rev: u64,
    now_iso: &str,
) -> rusqlite::Result<u64> {
    let cur = current_world_revision(conn, owner_id)?;
    let target = cur.max(min_rev.max(1));
    conn.execute(
        "INSERT INTO world_meta (owner_id, world_revision, updated_at) VALUES (?1, ?2, ?3)
         ON CONFLICT(owner_id) DO UPDATE SET world_revision = MAX(world_meta.world_revision, excluded.world_revision), updated_at = excluded.updated_at",
        params![owner_id, target as i64, now_iso],
    )?;
    Ok(target)
}
