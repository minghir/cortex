pub mod grep;
pub mod list_files;
pub mod read_lines;
pub mod replace_in_file;
pub mod sys_exec;
pub mod write_file;
pub mod remember_history;
pub mod web_search;
pub mod fetch_url;


use crate::vengine_store::VEngineStore;
use serde_json::Value;
use std::collections::HashMap;
use std::path::{Component, Path, PathBuf};
use std::sync::Arc;

pub struct ToolContext {
    pub project_id: i64,
    pub root_path: PathBuf,
    pub store: VEngineStore,
    pub event_tx: Option<std::sync::mpsc::Sender<crate::agent::AgentEvent>>,
}

impl ToolContext {
    /// Rezolvă o cale relativă în siguranță în interiorul `root_path`.
    pub fn resolve_safe_path(&self, rel_path: &str) -> Result<PathBuf, String> {
        let clean = rel_path.trim().replace('\\', "/");
        if clean.is_empty() {
            return Err("Calea fișierului este goală.".to_string());
        }

        let mut safe_rel = PathBuf::new();
        for comp in Path::new(&clean).components() {
            match comp {
                Component::Normal(p) => safe_rel.push(p),
                Component::CurDir => {}
                _ => return Err("Cale invalidă (nu este permisă ieșirea din proiect).".to_string()),
            }
        }

        if safe_rel.as_os_str().is_empty() {
            return Err("Calea relativă este goală.".to_string());
        }

        let joined = self.root_path.join(&safe_rel);
        let canon_root = self
            .root_path
            .canonicalize()
            .map_err(|e| format!("Nu pot accesa root_path: {}", e))?;
        let canon_file = joined
            .canonicalize()
            .map_err(|e| format!("Fișierul '{}' nu există sau nu poate fi accesat: {}", rel_path, e))?;

        if !canon_file.starts_with(&canon_root) {
            return Err("Acces refuzat: fișierul este în afara directorului proiectului.".to_string());
        }

        Ok(canon_file)
    }

        /// Rezolvă o cale relativă în siguranță chiar dacă fișierul NU există încă (pentru `write_file`).
    pub fn resolve_safe_new_path(&self, rel_path: &str) -> Result<PathBuf, String> {
        let clean = rel_path.trim().replace('\\', "/");
        if clean.is_empty() {
            return Err("Calea fișierului este goală.".to_string());
        }

        let mut safe_rel = PathBuf::new();
        for comp in Path::new(&clean).components() {
            match comp {
                Component::Normal(p) => safe_rel.push(p),
                Component::CurDir => {}
                _ => return Err("Cale invalidă (nu este permisă ieșirea din proiect).".to_string()),
            }
        }

        if safe_rel.as_os_str().is_empty() {
            return Err("Calea relativă este goală.".to_string());
        }

        let canon_root = self
            .root_path
            .canonicalize()
            .map_err(|e| format!("Nu pot accesa root_path: {}", e))?;

        Ok(canon_root.join(&safe_rel))
    }

}

pub trait Tool: Send + Sync {
    fn name(&self) -> &'static str;
    fn description(&self) -> &'static str;
    fn parameters_schema(&self) -> &'static str;
    fn execute(&self, ctx: &ToolContext, args: &Value) -> Result<String, String>;
}

pub struct ToolRegistry {
    tools: HashMap<String, Arc<dyn Tool>>,
}

impl ToolRegistry {
    pub fn new() -> Self {
        Self {
            tools: HashMap::new(),
        }
    }

    /// Registrul implicit — aici adaugi orice unealtă nouă pe viitor.
    pub fn default_registry() -> Self {
        let mut reg = Self::new();
        reg.register(list_files::ListFilesTool);
        reg.register(grep::GrepTool);
        reg.register(read_lines::ReadLinesTool);
        reg.register(replace_in_file::ReplaceInFileTool); // <-- linia nouă
        reg.register(sys_exec::SysExecTool);
        reg.register(write_file::WriteFileTool);
        reg.register(remember_history::RememberHistoryTool);
        reg.register(web_search::WebSearchTool::duckduckgo());
        reg.register(fetch_url::FetchUrlTool);
        reg
    }

    pub fn register<T: Tool + 'static>(&mut self, tool: T) {
        self.tools
            .insert(tool.name().to_string(), Arc::new(tool));
    }

    pub fn execute(&self, name: &str, ctx: &ToolContext, args: &Value) -> Result<String, String> {
        let tool = self
            .tools
            .get(name)
            .ok_or_else(|| format!("Unealta '{}' nu există.", name))?;
        tool.execute(ctx, args)
    }

    pub fn prompt_catalog(&self) -> String {
        let mut names: Vec<_> = self.tools.keys().collect();
        names.sort();

        names
            .into_iter()
            .filter_map(|name| self.tools.get(name))
            .map(|tool| {
                format!(
                    "- `{}`: {} | args: {}",
                    tool.name(),
                    tool.description(),
                    tool.parameters_schema()
                )
            })
            .collect::<Vec<_>>()
            .join("\n")
    }
}

impl Default for ToolRegistry {
    fn default() -> Self {
        Self::default_registry()
    }
}
