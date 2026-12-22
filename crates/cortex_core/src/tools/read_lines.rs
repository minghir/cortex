use super::{Tool, ToolContext};
use serde_json::Value;
use std::fs;

const MAX_LINES_PER_READ: usize = 120;

pub struct ReadLinesTool;

impl Tool for ReadLinesTool {
    fn name(&self) -> &'static str {
        "read_file_lines"
    }

    fn description(&self) -> &'static str {
        "Citește un interval de linii dintr-un fișier al proiectului (numerotat). Maxim 120 de linii per apel."
    }

    fn parameters_schema(&self) -> &'static str {
        r#"{"path": "string", "start": number, "end": number}"#
    }

    fn execute(&self, ctx: &ToolContext, args: &Value) -> Result<String, String> {
        let path = args
            .get("path")
            .and_then(|v| v.as_str())
            .ok_or_else(|| "Parametrul 'path' lipsește.".to_string())?;

        let start = args
            .get("start")
            .and_then(|v| v.as_u64())
            .unwrap_or(1)
            .max(1) as usize;

        let requested_end = args
            .get("end")
            .and_then(|v| v.as_u64())
            .unwrap_or((start + 60) as u64) as usize;

        let end = requested_end.max(start).min(start + MAX_LINES_PER_READ - 1);

        let full_path = ctx.resolve_safe_path(path)?;
        let content = fs::read_to_string(&full_path)
            .map_err(|e| format!("Nu pot citi fișierul '{}': {}", path, e))?;

        let lines: Vec<&str> = content.lines().collect();
        let total = lines.len();
        if start > total {
            return Ok(format!(
                "Fișierul '{}' are doar {} linii (cerut start={}).",
                path, total, start
            ));
        }

        let actual_end = end.min(total);
        let mut out = Vec::with_capacity(actual_end - start + 2);
        out.push(format!(
            "=== {} (liniile {}-{} din {}) ===",
            path, start, actual_end, total
        ));

        for line_no in start..=actual_end {
            out.push(format!("{:>4} | {}", line_no, lines[line_no - 1]));
        }

        Ok(out.join("\n"))
    }
}
