mod eval_stdio;

use std::path::PathBuf;

fn main() -> anyhow::Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut eval_mode = false;
    let mut data_dir: Option<PathBuf> = None;
    let mut db_path: Option<PathBuf> = None;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--eval-stdio" => eval_mode = true,
            "--data-dir" => {
                i += 1;
                if let Some(v) = args.get(i) {
                    data_dir = Some(PathBuf::from(v));
                }
            }
            "--db" => {
                i += 1;
                if let Some(v) = args.get(i) {
                    db_path = Some(PathBuf::from(v));
                }
            }
            "--help" | "-h" => {
                eprintln!(
                    "Usage: memoweft-bench --eval-stdio --data-dir <dir> --db <sqlite-path>"
                );
                return Ok(());
            }
            _ => {}
        }
        i += 1;
    }

    if !eval_mode {
        anyhow::bail!(
            "Pass --eval-stdio --data-dir <dir> --db <sqlite-path> (run --help for usage)"
        );
    }

    let db = db_path.unwrap_or_else(|| PathBuf::from("memoweft-eval.db"));
    let data = data_dir.unwrap_or_else(|| {
        db.parent()
            .map(PathBuf::from)
            .unwrap_or_else(|| PathBuf::from("."))
    });
    eval_stdio::run_eval_stdio(data, db)
}
