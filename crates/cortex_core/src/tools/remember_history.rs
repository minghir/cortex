use super::{Tool, ToolContext};
use serde_json::Value;

pub struct RememberHistoryTool;

impl Tool for RememberHistoryTool {
    fn name(&self) -> &'static str {
        "remember_from_history"
    }

    fn description(&self) -> &'static str {
        "Caută în mesajele anterioare din istoricul acestui proiect după un cuvânt cheie sau subiect. \
         Folosește-l când utilizatorul face referire la o discuție, decizie sau eroare mai veche."
    }

    fn parameters_schema(&self) -> &'static str {
        r#"{"query": "string", "limit": "number (opțional, implicit 5)"}"#
    }

    fn execute(&self, ctx: &ToolContext, args: &Value) -> Result<String, String> {
        let query = args
            .get("query")
            .and_then(|v| v.as_str())
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .ok_or_else(|| "Parametrul 'query' lipsește.".to_string())?;

        let limit = args
            .get("limit")
            .and_then(|v| v.as_u64())
            .unwrap_or(5)
            .clamp(1, 15) as usize;

        let hits = ctx
            .store
            .search_chat_history(ctx.project_id, query, limit)
            .map_err(|e| format!("Eroare la căutarea în istoric: {}", e))?;

        if hits.is_empty() {
            return Ok(format!(
                "Nu am găsit mesaje relevante pentru '{}' în istoric.",
                query
            ));
        }

        let mut out = format!("Am găsit {} mesaje relevante în istoric:\n", hits.len());
        for (i, msg) in hits.iter().enumerate() {
            let snippet: String = msg.content.chars().take(400).collect();
            let ellipsis = if msg.content.chars().count() > 400 { "..." } else { "" };
            out.push_str(&format!(
                "{}. [{}]: {}{}\n",
                i + 1,
                msg.role,
                snippet.replace('\n', " "),
                ellipsis
            ));
        }
        Ok(out)
    }
}
