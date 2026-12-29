//! CLI entrypoint for the standalone Pure-Rust `memoweft-mcp` stdio JSON-RPC server.
//!
//! All diagnostic/startup messages write strictly to `stderr` so `stdout` remains 100% pure
//! MCP JSON-RPC 2.0 protocol traffic.

use memoweft_mcp::{McpServer, McpServerConfig};
use std::io::{self, Write};
use std::path::PathBuf;
use std::process::ExitCode;
use weft_memory::{MemoryService, ModelTier};
use weft_storage::WeftDb;

const DEFAULT_OWNER: &str = "owner-local-default";

struct CliArgs {
    db_path: Option<String>,
    data_dir: Option<PathBuf>,
    owner_id: String,
    tier: ModelTier,
}

fn usage_text() -> &'static str {
    "Usage: memoweft-mcp [--db <path|:memory:>] [--data-dir <path>] [--owner <id>] [--tier <local|cloud>]\n\
     \n\
     Options:\n\
       --db <path>        Path to SQLite database file (or ':memory:'). Env: MEMOWEFT_DB_PATH\n\
       --data-dir <path>  Data directory containing mweft.db and optional semantic models. Env: MEMOWEFT_DATA_DIR\n\
       --owner <id>       Owner namespace (default: 'owner-local-default'). Env: MEMOWEFT_OWNER_ID\n\
       --tier <tier>      Default visibility tier: 'local' or 'cloud' (default: 'local'). Env: MEMOWEFT_TIER\n\
       -V, --version      Print version to stderr and exit\n\
       -h, --help         Print help to stderr and exit"
}

fn parse_tier(raw: &str) -> Result<ModelTier, String> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "local" => Ok(ModelTier::Local),
        "cloud" => Ok(ModelTier::Cloud),
        other => Err(format!("invalid --tier '{other}': expected 'local' or 'cloud'")),
    }
}

fn parse_args<I: IntoIterator<Item = String>>(args: I) -> Result<Option<CliArgs>, String> {
    let mut db_path = std::env::var("MEMOWEFT_DB_PATH")
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty());
    let mut data_dir = std::env::var("MEMOWEFT_DATA_DIR")
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .map(PathBuf::from);
    let mut owner_id = std::env::var("MEMOWEFT_OWNER_ID")
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| DEFAULT_OWNER.to_string());
    let mut tier = match std::env::var("MEMOWEFT_TIER") {
        Ok(v) if !v.trim().is_empty() => parse_tier(&v)?,
        _ => ModelTier::Local,
    };

    let mut it = args.into_iter().skip(1);
    while let Some(arg) = it.next() {
        match arg.as_str() {
            "-h" | "--help" => {
                let _ = writeln!(io::stderr(), "{}", usage_text());
                return Ok(None);
            }
            "-V" | "--version" => {
                let _ = writeln!(io::stderr(), "memoweft-mcp {}", env!("CARGO_PKG_VERSION"));
                return Ok(None);
            }
            "--db" => {
                let v = it.next().ok_or_else(|| "--db requires a path argument".to_string())?;
                if v.trim().is_empty() {
                    return Err("--db path cannot be empty".into());
                }
                db_path = Some(v);
            }
            "--data-dir" => {
                let v = it.next().ok_or_else(|| "--data-dir requires a path argument".to_string())?;
                if v.trim().is_empty() {
                    return Err("--data-dir path cannot be empty".into());
                }
                data_dir = Some(PathBuf::from(v));
            }
            "--owner" => {
                let v = it.next().ok_or_else(|| "--owner requires an id argument".to_string())?;
                let trimmed = v.trim();
                if trimmed.is_empty() {
                    return Err("--owner cannot be empty".into());
                }
                owner_id = trimmed.to_string();
            }
            "--tier" => {
                let v = it.next().ok_or_else(|| "--tier requires 'local' or 'cloud'".to_string())?;
                tier = parse_tier(&v)?;
            }
            unknown => return Err(format!("unrecognized argument: '{unknown}'")),
        }
    }

    if db_path.is_none() && data_dir.is_none() {
        return Err(
            "either --db <path|:memory:> or --data-dir <path> (or MEMOWEFT_DB_PATH) is required; refusing to guess a default database path".into(),
        );
    }
    Ok(Some(CliArgs { db_path, data_dir, owner_id, tier }))
}

fn open_memory_service(cli: &CliArgs) -> Result<MemoryService, String> {
    let db = match cli.db_path.as_deref() {
        Some(":memory:") => WeftDb::open_in_memory().map_err(|e| e.to_string())?,
        Some(path) => WeftDb::open(path).map_err(|e| e.to_string())?,
        None => {
            let dir = cli.data_dir.as_ref().expect("validated above");
            std::fs::create_dir_all(dir).map_err(|e| e.to_string())?;
            let preferred = dir.join("mweft.db");
            let legacy = dir.join("weftmate.db");
            let chosen = if preferred.exists() || !legacy.exists() { preferred } else { legacy };
            WeftDb::open(chosen).map_err(|e| e.to_string())?
        }
    };
    Ok(match cli.data_dir.clone() {
        Some(dir) => MemoryService::with_data_dir(db, dir),
        None => MemoryService::new(db),
    })
}

fn main() -> ExitCode {
    let cli = match parse_args(std::env::args()) {
        Ok(Some(c)) => c,
        Ok(None) => return ExitCode::SUCCESS,
        Err(msg) => {
            let _ = writeln!(io::stderr(), "[memoweft-mcp] {msg}\n{}", usage_text());
            return ExitCode::from(2);
        }
    };
    let memory = match open_memory_service(&cli) {
        Ok(m) => m,
        Err(e) => {
            let _ = writeln!(io::stderr(), "[memoweft-mcp] failed to open memory store: {e}");
            return ExitCode::from(1);
        }
    };
    let server = McpServer::new(
        memory,
        McpServerConfig { owner_id: cli.owner_id, default_tier: cli.tier },
    );
    let _ = writeln!(io::stderr(), "[memoweft-mcp] ready on stdio");
    let stdin = io::stdin();
    let stdout = io::stdout();
    let mut out_lock = stdout.lock();
    if let Err(e) = server.run_stdio(stdin.lock(), &mut out_lock) {
        let _ = writeln!(io::stderr(), "[memoweft-mcp] stdio io error: {e}");
        return ExitCode::from(1);
    }
    ExitCode::SUCCESS
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cli_flag_parsing_defaults_and_validation() {
        let parsed = parse_args([
            "memoweft-mcp".to_string(),
            "--db".to_string(),
            ":memory:".to_string(),
        ])
        .unwrap()
        .unwrap();
        assert_eq!(parsed.db_path.as_deref(), Some(":memory:"));
        assert_eq!(parsed.owner_id, "owner-local-default");
        assert_eq!(parsed.tier, ModelTier::Local);

        let custom = parse_args([
            "memoweft-mcp".to_string(),
            "--data-dir".to_string(),
            "tmp-data".to_string(),
            "--owner".to_string(),
            "alice".to_string(),
            "--tier".to_string(),
            "cloud".to_string(),
        ])
        .unwrap()
        .unwrap();
        assert_eq!(custom.data_dir, Some(PathBuf::from("tmp-data")));
        assert_eq!(custom.owner_id, "alice");
        assert_eq!(custom.tier, ModelTier::Cloud);

        assert!(parse_args([
            "memoweft-mcp".to_string(),
            "--db".to_string(),
            ":memory:".to_string(),
            "--tier".to_string(),
            "invalid".to_string(),
        ])
        .is_err());
    }
}
