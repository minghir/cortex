use super::{Tool, ToolContext};
use serde_json::Value;
use std::fs;

pub struct ReplaceInFileTool;

impl Tool for ReplaceInFileTool {
    fn name(&self) -> &'static str {
        "replace_in_file"
    }

    fn description(&self) -> &'static str {
        "Înlocuiește un bloc de text (`old_text`) cu altul (`new_text`) într-un fișier din proiect. Implicit `old_text` trebuie să fie unic; setează `replace_all: true` pentru a înlocui toate aparițiile."
    }

    fn parameters_schema(&self) -> &'static str {
        r#"{"path": "string", "old_text": "string", "new_text": "string", "replace_all": "boolean (opțional, implicit false)"}"#
    }

    fn execute(&self, ctx: &ToolContext, args: &Value) -> Result<String, String> {
        let rel_path = args
            .get("path")
            .and_then(|v| v.as_str())
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .ok_or_else(|| "Parametrul 'path' lipsește.".to_string())?;

        let old_text = args
            .get("old_text")
            .and_then(|v| v.as_str())
            .filter(|s| !s.is_empty())
            .ok_or_else(|| "Parametrul 'old_text' lipsește sau este gol.".to_string())?;

        let new_text = args
            .get("new_text")
            .and_then(|v| v.as_str())
            .ok_or_else(|| "Parametrul 'new_text' lipsește.".to_string())?;

        let replace_all = args
            .get("replace_all")
            .and_then(|v| v.as_bool())
            .unwrap_or(false);

        let target = ctx.resolve_safe_path(rel_path)?;
        if !target.is_file() {
            return Err(format!("Fișierul nu există: {}", rel_path));
        }

        let raw_content = fs::read_to_string(&target)
            .map_err(|e| format!("Nu pot citi '{}': {}", rel_path, e))?;

        let uses_crlf = raw_content.contains("\r\n");
        let content = raw_content.replace("\r\n", "\n");
        let old_norm = old_text.replace("\r\n", "\n");
        let new_norm = new_text.replace("\r\n", "\n");

        let exact_matches = content.matches(&old_norm).count();

        let (mut updated, count, used_fuzzy) = if exact_matches > 0 {
            if exact_matches > 1 && !replace_all {
                return Err(format!(
                    "`old_text` apare de {} ori în '{}'. Include mai multe linii de context sau setează `\"replace_all\": true`.",
                    exact_matches, rel_path
                ));
            }
            let out = if replace_all {
                content.replace(&old_norm, &new_norm)
            } else {
                content.replacen(&old_norm, &new_norm, 1)
            };
            (out, exact_matches, false)
        } else {
            // Fallback: potrivire ignorând spațiile de la începutul/sfârșitul fiecărei linii
            let content_lines: Vec<&str> = content.split('\n').collect();
            let old_lines: Vec<&str> = old_norm.split('\n').map(str::trim).collect();
            let new_lines: Vec<&str> = new_norm.split('\n').collect();

            if old_lines.is_empty() || old_lines.iter().all(|l| l.is_empty()) {
                return Err(format!(
                    "`old_text` nu a fost găsit în '{}'. Citește liniile exacte cu `read_file_lines` înainte să modifici.",
                    rel_path
                ));
            }

            let mut match_starts = Vec::new();
            if old_lines.len() <= content_lines.len() {
                for i in 0..=(content_lines.len() - old_lines.len()) {
                    let is_match = old_lines
                        .iter()
                        .enumerate()
                        .all(|(j, expected)| content_lines[i + j].trim() == *expected);
                    if is_match {
                        match_starts.push(i);
                    }
                }
            }

            if match_starts.is_empty() {
                return Err(format!(
                    "`old_text` nu a fost găsit în '{}'. Citește liniile exacte cu `read_file_lines` înainte să modifici.",
                    rel_path
                ));
            }
            if match_starts.len() > 1 && !replace_all {
                return Err(format!(
                    "`old_text` (potrivire fără indentare) apare de {} ori în '{}'. Include mai multe linii de context sau setează `\"replace_all\": true`.",
                    match_starts.len(),
                    rel_path
                ));
            }

            let mut result_lines: Vec<String> = Vec::with_capacity(content_lines.len());
            let mut i = 0;
            let mut replaced = 0;
            while i < content_lines.len() {
                if match_starts.contains(&i) {
                    // Păstrăm indentarea primei linii potrivite dacă noua linie e singură
                    if old_lines.len() == 1 && new_lines.len() == 1 {
                        let indent: String = content_lines[i]
                            .chars()
                            .take_while(|c| c.is_whitespace())
                            .collect();
                        result_lines.push(format!("{}{}", indent, new_lines[0].trim_start()));
                    } else {
                        for nl in &new_lines {
                            result_lines.push((*nl).to_string());
                        }
                    }
                    i += old_lines.len();
                    replaced += 1;
                } else {
                    result_lines.push(content_lines[i].to_string());
                    i += 1;
                }
            }

            (result_lines.join("\n"), replaced, true)
        };

        if uses_crlf {
            updated = updated.replace('\n', "\r\n");
        }

        fs::write(&target, updated)
            .map_err(|e| format!("Nu pot scrie în '{}': {}", rel_path, e))?;

        let mode_note = if used_fuzzy { " (potrivire tolerantă la indentare)" } else { "" };
        Ok(format!(
            "Modificat cu succes '{}' — {} apariție/apariții înlocuite{}.",
            rel_path, count, mode_note
        ))
    }
}
