use super::{Tool, ToolContext};
use serde_json::Value;
use std::path::Path;

pub struct ListFilesTool;

impl Tool for ListFilesTool {
    fn name(&self) -> &'static str {
        "list_project_files"
    }

    fn description(&self) -> &'static str {
        "Listează toate fișierele indexate din proiectul curent."
    }

    fn parameters_schema(&self) -> &'static str {
        "{}"
    }

    fn execute(&self, ctx: &ToolContext, _args: &Value) -> Result<String, String> {
        let files = ctx
            .store
            .list_source_files(ctx.project_id)
            .map_err(|e| format!("Eroare la listarea fișierelor: {}", e))?;

        if files.is_empty() {
            return Ok("Nu există fișiere indexate în proiect.".to_string());
        }

        let mut out = Vec::with_capacity(files.len());
        for sf in files {
            let display = make_relative(&ctx.root_path, &sf.path);
            out.push(display);
        }
        out.sort();
        Ok(out.join("\n"))
    }
}

fn make_relative(root: &Path, full: &str) -> String {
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
