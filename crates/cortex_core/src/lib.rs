pub mod config;
pub mod indexer;
pub mod rag_chat;
pub mod types;
pub mod vengine_store;

pub use vengine_store::{VChatMessage, VEngineStore, VMemoryHit, VSourceFile};

use cortex_parser::parser_for_project_type;
use indexer::{CodeIndexer, IndexStats};
use rag_chat::{ApiChatReply, RagChat};
use std::path::Path;
use types::{ChatHistoryEntryDto, ProjectDto, RemoteFilePayload};

pub type BoxError = Box<dyn std::error::Error + Send + Sync>;

#[derive(Clone)]
pub struct CortexEngine {
    store: VEngineStore,
}

impl CortexEngine {
    /// Inițializează motorul vEngine local (`libvengine.dll` + fișier `.vdb`)
    pub fn open<P: AsRef<Path>, Q: AsRef<Path>>(dll_path: P, db_path: Q) -> Result<Self, BoxError> {
        let store = VEngineStore::open(dll_path, db_path)
            .map_err(|e| -> BoxError { e.into() })?;
        Ok(Self { store })
    }

    /// Citește `VENGINE_DLL_PATH` / `VENGINE_DB_PATH` din `.env` (cu fallback-uri implicite)
    pub fn connect(db_path_override: Option<&str>) -> Result<Self, BoxError> {
        let _ = dotenvy::dotenv();
        let dll_path = std::env::var("VENGINE_DLL_PATH")
            .unwrap_or_else(|_| "libvengine.dll".to_string());
        let db_path = match db_path_override {
            Some(p) if !p.trim().is_empty() => p.to_string(),
            _ => std::env::var("VENGINE_DB_PATH")
                .unwrap_or_else(|_| "data/cortex_brain.vdb".to_string()),
        };
        Self::open(dll_path, db_path)
    }

    pub fn from_store(store: VEngineStore) -> Self {
        Self { store }
    }

    pub fn store(&self) -> &VEngineStore {
        &self.store
    }

    pub async fn list_projects(&self) -> Result<Vec<ProjectDto>, BoxError> {
        self.store.list_projects().map_err(|e| e.into())
    }

    pub async fn update_project_root(
        &self,
        project_id: i64,
        root_path: &Path,
    ) -> Result<ProjectDto, BoxError> {
        let canon = std::fs::canonicalize(root_path)
            .unwrap_or_else(|_| root_path.to_path_buf())
            .to_string_lossy()
            .into_owned();

        self.store
            .update_project_root(project_id, &canon)
            .map_err(|e| e.into())
    }

    pub async fn load_history(
        &self,
        project_id: i64,
        limit: i64,
    ) -> Result<Vec<ChatHistoryEntryDto>, BoxError> {
        let msgs = self
            .store
            .load_chat_history(project_id, limit.max(0) as usize)
            .map_err(|e| -> BoxError { e.into() })?;

        Ok(msgs
            .into_iter()
            .filter(|m| !m.content.is_empty())
            .map(|m| ChatHistoryEntryDto {
                role: m.role,
                content: m.content,
            })
            .collect())
    }

    pub async fn clear_history(&self, project_id: i64) -> Result<(), BoxError> {
        self.store
            .clear_chat_history(project_id)
            .map_err(|e| e.into())
    }

    pub async fn resolve_or_create_project(
        &self,
        project_id: Option<i64>,
        name: Option<&str>,
        root_path: Option<&Path>,
        git_remote: Option<&str>,
        project_type: Option<&str>,
        create_if_missing: bool,
    ) -> Result<Option<ProjectDto>, BoxError> {
        let canon_root = root_path
            .and_then(|p| std::fs::canonicalize(p).ok().or_else(|| Some(p.to_path_buf())))
            .map(|p| p.to_string_lossy().into_owned());

        let projects = self.store.list_projects().map_err(|e| -> BoxError { e.into() })?;

        if let Some(pid) = project_id {
            if let Some(found) = projects.iter().find(|p| p.id == pid) {
                return Ok(Some(found.clone()));
            }
        }

        if let Some(ref rp) = canon_root {
            if let Some(found) = projects.iter().find(|p| p.root_path.as_deref() == Some(rp.as_str())) {
                return Ok(Some(found.clone()));
            }
        }

        if let Some(proj_name) = name.map(str::trim).filter(|s| !s.is_empty()) {
            if let Some(found) = projects
                .iter()
                .find(|p| p.name.eq_ignore_ascii_case(proj_name))
            {
                return Ok(Some(found.clone()));
            }

            if create_if_missing {
                let ptype = project_type.unwrap_or("code");
                let created = self
                    .store
                    .add_project(proj_name, ptype, canon_root.as_deref(), git_remote)
                    .map_err(|e| -> BoxError { e.into() })?;
                return Ok(Some(created));
            }
        }

        Ok(None)
    }

    pub async fn index_project_dir(&self, project_id: i64) -> Result<(), BoxError> {
        let project = self
            .store
            .get_project(project_id)
            .ok_or("Proiectul nu a fost găsit")?;
        let root_path = project
            .root_path
            .ok_or("Proiectul nu are root_path configurat")?;

        let parser = parser_for_project_type(&project.project_type);
        CodeIndexer::new(self.store.clone())
            .index_and_store(project_id, &root_path, parser.as_ref())
            .await
    }

    pub async fn index_files(
        &self,
        project_id: i64,
        files: &[RemoteFilePayload],
    ) -> Result<IndexStats, BoxError> {
        let project_type = self
            .store
            .get_project(project_id)
            .map(|p| p.project_type)
            .unwrap_or_else(|| "code".to_string());

        CodeIndexer::new(self.store.clone())
            .index_remote_files(project_id, files, &project_type)
            .await
    }

    pub async fn ask(
        &self,
        project_id: i64,
        query: &str,
        provider: &str,
        ollama_model: Option<String>,
        active_file: Option<RemoteFilePayload>,
        mentioned_files: Vec<RemoteFilePayload>,
    ) -> Result<ApiChatReply, BoxError> {
        RagChat::new(self.store.clone())
            .ask_from_api(
                project_id,
                query,
                provider,
                ollama_model,
                active_file,
                mentioned_files,
            )
            .await
    }
}