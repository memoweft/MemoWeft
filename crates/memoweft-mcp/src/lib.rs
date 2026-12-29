//! Standalone Pure-Rust Memoweft 3.x MCP JSON-RPC 2.0 Server (`memoweft-mcp`).
//!
//! Exposes a strict 9-tool whitelisted protocol surface over stdio (6 read tools +
//! 3 non-destructive write tools), enforcing fail-closed local-only ingestion defaults,
//! cloud-tier privacy isolation, strict JSON-RPC parameter validation, and safe memory-layer
//! degradation with zero user-content logging.

pub mod handlers;
pub mod protocol;
pub mod tools;

pub use protocol::{DegradedEvent, McpServer, McpServerConfig};
pub use tools::{ALL_TOOL_NAMES, READ_TOOL_NAMES, WRITE_TOOL_NAMES};
