use super::{Tool, ToolContext};
use serde_json::Value;
use std::fs;

pub struct WriteFileTool;

impl Tool for WriteFileTool {
    fn name(&self) -> &'static str {
        "write_file"
    }

    fn description(&self) -> &'static str {
        "Creează un fișier nou sau suprascrie complet un fișier existent în proiect cu `content`. \
         Folosește ÎNTOTDEAUNA acest tool pentru a crea fișiere noi (niciodată echo/cat/printf în `sys_exec`)."
    }

    fn parameters_schema(&self) -> &'static str {
        r#"{"path": "string", "content": "string"}"#
    }

    fn execute(&self, ctx: &ToolContext, args: &Value) -> Result<String, String> {
        let rel_path = args
            .get("path")
            .and_then(|v| v.as_str())
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .ok_or_else(|| "Parametrul 'path' lipsește.".to_string())?;

        let content = args
            .get("content")
            .and_then(|v| v.as_str())
            .ok_or_else(|| "Parametrul 'content' lipsește.".to_string())?;

        let target = ctx.resolve_safe_new_path(rel_path)?;

        if let Some(parent) = target.parent() {
            if !parent.exists() {
                fs::create_dir_all(parent)
                    .map_err(|e| format!("Nu pot crea directorul părinte pentru '{}': {}", rel_path, e))?;
            }
        }

        let clean_content = content.replace("\r\n", "\n");
        let bytes = clean_content.len();
        let lines = clean_content.lines().count();

        fs::write(&target, &clean_content)
            .map_err(|e| format!("Nu pot scrie în '{}': {}", rel_path, e))?;

        Ok(format!(
            "Scris cu succes '{}' ({} linii, {} bytes).",
            rel_path, lines, bytes
        ))
    }
}
