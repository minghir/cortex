use super::{Tool, ToolContext};
use serde_json::Value;
use std::fs;

const MAX_MATCHES: usize = 30;
const MAX_LINE_LEN: usize = 200;

pub struct GrepTool;

impl Tool for GrepTool {
    fn name(&self) -> &'static str {
        "grep_in_project"
    }

    fn description(&self) -> &'static str {
        "Caută un cuvânt sau subșir (case-insensitive) în toate fișierele proiectului și returnează fișier:linie: text."
    }

    fn parameters_schema(&self) -> &'static str {
        r#"{"query": "string"}"#
    }

    fn execute(&self, ctx: &ToolContext, args: &Value) -> Result<String, String> {
        let query = args
            .get("query")
            .and_then(|v| v.as_str())
            .map(str::trim)
            .filter(|q| !q.is_empty())
            .ok_or_else(|| "Parametrul 'query' lipsește sau este gol.".to_string())?;

        let query_lower = query.to_ascii_lowercase();
        let files = ctx
            .store
            .list_source_files(ctx.project_id)
            .map_err(|e| format!("Eroare la listarea fișierelor: {}", e))?;

        let mut matches = Vec::new();
        for sf in files {
            if matches.len() >= MAX_MATCHES {
                break;
            }

            let abs_path = if std::path::Path::new(&sf.path).is_absolute() {
                std::path::PathBuf::from(&sf.path)
            } else {
                ctx.root_path.join(&sf.path)
            };

            let Ok(content) = fs::read_to_string(&abs_path) else {
                continue;
            };

            let rel_display = make_relative(&ctx.root_path, &sf.path);
            for (idx, line) in content.lines().enumerate() {
                if line.to_ascii_lowercase().contains(&query_lower) {
                    let clipped: String = line.trim().chars().take(MAX_LINE_LEN).collect();
                    matches.push(format!("{}:{}: {}", rel_display, idx + 1, clipped));
                    if matches.len() >= MAX_MATCHES {
                        break;
                    }
                }
            }
        }

        if matches.is_empty() {
            return Ok(format!("Niciun rezultat pentru '{}'.", query));
        }

        let suffix = if matches.len() >= MAX_MATCHES {
            format!("\n... (afișate primele {} potriviri)", MAX_MATCHES)
        } else {
            String::new()
        };

        Ok(format!("{}{}", matches.join("\n"), suffix))
    }
}

fn make_relative(root: &std::path::Path, full: &str) -> String {
    let root_norm = root.to_string_lossy().replace('\\', "/").to_ascii_lowercase();
    let full_norm = full.replace('\\', "/");
    let full_lower = full_norm.to_ascii_lowercase();

    if let Some(rest) = full_lower.strip_prefix(&root_norm) {
        let trimmed = rest.trim_start_matches('/');
        let start = full_norm.len() - trimmed.len();
        full_norm[start..].to_string()
    } else {
        full_norm
    }
}
