use crate::types::ProjectDto;
use libloading::{Library, Symbol};
use serde::Deserialize;
use std::ffi::{CStr, CString};
use std::os::raw::c_char;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, MutexGuard};

#[repr(C)]
pub struct vEngineHandle {
    _private: [u8; 0],
}

#[derive(Debug, Clone, Deserialize)]
pub struct VSourceFile {
    pub path: String,
    pub extension: String,
    pub content_hash: Option<String>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct VMemoryHit {
    pub content: String,
    pub content_type: String,
    pub similarity: f64,
}

#[derive(Debug, Clone, Deserialize)]
pub struct VChatMessage {
    pub role: String,
    pub content: String,
}

#[derive(Debug, Clone, Deserialize)]
pub struct SqlQueryResult {
    pub ok: bool,
    #[serde(default)]
    pub columns: Vec<String>,
    #[serde(default)]
    pub rows: Vec<Vec<String>>,
    #[serde(default)]
    pub message: String,
}

#[derive(Debug, Clone, Deserialize)]
pub struct ArchitectureDecision {
    pub id: i64,
    pub project_id: i64,
    pub title: String,
    pub reason: String,
    pub decision: String,
}

struct VEngineBindings {
    _lib: Library,
    create: unsafe extern "C" fn() -> *mut vEngineHandle,
    destroy: unsafe extern "C" fn(*mut vEngineHandle),
    init_cortex: unsafe extern "C" fn(*mut vEngineHandle) -> i32,
    save_state: unsafe extern "C" fn(*mut vEngineHandle, *const c_char) -> i32,
    load_state: unsafe extern "C" fn(*mut vEngineHandle, *const c_char) -> i32,
    add_project: unsafe extern "C" fn(*mut vEngineHandle, *const c_char, *const c_char, *const c_char, *const c_char) -> i64,
    update_project_root: unsafe extern "C" fn(*mut vEngineHandle, i64, *const c_char) -> i32,
    update_project_system_prompt: Option<unsafe extern "C" fn(*mut vEngineHandle, i64, *const c_char) -> i32>,
    delete_project: unsafe extern "C" fn(*mut vEngineHandle, i64) -> i32,
    list_projects: unsafe extern "C" fn(*mut vEngineHandle) -> *mut c_char,
    clear_project_index: unsafe extern "C" fn(*mut vEngineHandle, i64) -> i32,
    upsert_source_file: unsafe extern "C" fn(*mut vEngineHandle, i64, *const c_char, *const c_char, *const c_char) -> i32,
    delete_source_file: unsafe extern "C" fn(*mut vEngineHandle, i64, *const c_char) -> i32,
    list_source_files: unsafe extern "C" fn(*mut vEngineHandle, i64) -> *mut c_char,
    delete_file_memories: unsafe extern "C" fn(*mut vEngineHandle, i64, *const c_char) -> i32,
    insert_memory: unsafe extern "C" fn(*mut vEngineHandle, i64, *const c_char, *const c_char, *const c_char, *const f32, usize, *const c_char) -> i32,
    search_memories: unsafe extern "C" fn(*mut vEngineHandle, i64, *const f32, usize, usize, f64) -> *mut c_char,
    append_chat: unsafe extern "C" fn(*mut vEngineHandle, i64, *const c_char, *const c_char, usize) -> i32,
    load_chat_history: unsafe extern "C" fn(*mut vEngineHandle, i64, usize) -> *mut c_char,
    clear_chat_history: unsafe extern "C" fn(*mut vEngineHandle, i64) -> i32,
    exec_sql: Option<unsafe extern "C" fn(*mut vEngineHandle, *const c_char) -> *mut c_char>,
    free_string: unsafe extern "C" fn(*mut c_char),
    add_architecture_decision: Option<
        unsafe extern "C" fn(
            *mut vEngineHandle,
            i64,
            *const c_char,
            *const c_char,
            *const c_char,
        ) -> i64,
    >,
    list_architecture_decisions: Option<
        unsafe extern "C" fn(*mut vEngineHandle, i64) -> *mut c_char,
    >,
}

struct VEngineInner {
    api: VEngineBindings,
    handle: *mut vEngineHandle,
    db_path: PathBuf,
    mutex: Mutex<()>,
}

unsafe impl Send for VEngineInner {}
unsafe impl Sync for VEngineInner {}

impl Drop for VEngineInner {
    fn drop(&mut self) {
        if !self.handle.is_null() {
            let _ = self.persist_locked();
            unsafe { (self.api.destroy)(self.handle) };
            self.handle = std::ptr::null_mut();
        }
    }
}

impl VEngineInner {
    fn lock(&self) -> MutexGuard<'_, ()> {
        self.mutex.lock().expect("vEngine handle mutex poisoned")
    }

    fn persist_locked(&self) -> Result<(), String> {
        if let Some(parent) = self.db_path.parent() {
            let _ = std::fs::create_dir_all(parent);
        }
        let c_path = CString::new(self.db_path.to_string_lossy().as_ref())
            .map_err(|e| e.to_string())?;
        let ok = unsafe {
            let _guard = self.lock();
            (self.api.save_state)(self.handle, c_path.as_ptr())
        };
        if ok == 1 {
            Ok(())
        } else {
            Err(format!("Failed to save vEngine state to {:?}", self.db_path))
        }
    }

    unsafe fn take_owned_string(&self, ptr: *mut c_char) -> String {
        if ptr.is_null() {
            return String::new();
        }
        let s = CStr::from_ptr(ptr).to_string_lossy().into_owned();
        (self.api.free_string)(ptr);
        s
    }
}

#[derive(Clone)]
pub struct VEngineStore {
    inner: Arc<VEngineInner>,
}

impl VEngineStore {
    pub fn open<P: AsRef<Path>, Q: AsRef<Path>>(dll_path: P, db_path: Q) -> Result<Self, String> {
        unsafe {
            let lib = Library::new(dll_path.as_ref())
                .map_err(|e| format!("Nu pot încărca {:?}: {}", dll_path.as_ref(), e))?;

            macro_rules! load_sym {
                ($name:literal, $ty:ty) => {{
                    let sym: Symbol<$ty> = lib
                        .get($name)
                        .map_err(|e| format!("Simbol lipsă {:?}: {}", $name, e))?;
                    *sym
                }};
            }

            let api = VEngineBindings {
                create: load_sym!(b"vengine_create\0", unsafe extern "C" fn() -> *mut vEngineHandle),
                destroy: load_sym!(b"vengine_destroy\0", unsafe extern "C" fn(*mut vEngineHandle)),
                init_cortex: load_sym!(b"vengine_init_cortex\0", unsafe extern "C" fn(*mut vEngineHandle) -> i32),
                save_state: load_sym!(b"vengine_save_state\0", unsafe extern "C" fn(*mut vEngineHandle, *const c_char) -> i32),
                load_state: load_sym!(b"vengine_load_state\0", unsafe extern "C" fn(*mut vEngineHandle, *const c_char) -> i32),
                add_project: load_sym!(b"vengine_add_project\0", unsafe extern "C" fn(*mut vEngineHandle, *const c_char, *const c_char, *const c_char, *const c_char) -> i64),
                update_project_root: load_sym!(b"vengine_update_project_root\0", unsafe extern "C" fn(*mut vEngineHandle, i64, *const c_char) -> i32),
                update_project_system_prompt: lib
                    .get::<unsafe extern "C" fn(*mut vEngineHandle, i64, *const c_char) -> i32>(b"vengine_update_project_system_prompt\0")
                    .ok()
                    .map(|sym| *sym),
                delete_project: load_sym!(b"vengine_delete_project\0", unsafe extern "C" fn(*mut vEngineHandle, i64) -> i32),
                list_projects: load_sym!(b"vengine_list_projects\0", unsafe extern "C" fn(*mut vEngineHandle) -> *mut c_char),
                clear_project_index: load_sym!(b"vengine_clear_project_index\0", unsafe extern "C" fn(*mut vEngineHandle, i64) -> i32),
                upsert_source_file: load_sym!(b"vengine_upsert_source_file\0", unsafe extern "C" fn(*mut vEngineHandle, i64, *const c_char, *const c_char, *const c_char) -> i32),
                delete_source_file: load_sym!(b"vengine_delete_source_file\0", unsafe extern "C" fn(*mut vEngineHandle, i64, *const c_char) -> i32),
                list_source_files: load_sym!(b"vengine_list_source_files\0", unsafe extern "C" fn(*mut vEngineHandle, i64) -> *mut c_char),
                delete_file_memories: load_sym!(b"vengine_delete_file_memories\0", unsafe extern "C" fn(*mut vEngineHandle, i64, *const c_char) -> i32),
                insert_memory: load_sym!(b"vengine_insert_memory\0", unsafe extern "C" fn(*mut vEngineHandle, i64, *const c_char, *const c_char, *const c_char, *const f32, usize, *const c_char) -> i32),
                search_memories: load_sym!(b"vengine_search_memories\0", unsafe extern "C" fn(*mut vEngineHandle, i64, *const f32, usize, usize, f64) -> *mut c_char),
                append_chat: load_sym!(b"vengine_append_chat\0", unsafe extern "C" fn(*mut vEngineHandle, i64, *const c_char, *const c_char, usize) -> i32),
                load_chat_history: load_sym!(b"vengine_load_chat_history\0", unsafe extern "C" fn(*mut vEngineHandle, i64, usize) -> *mut c_char),
                clear_chat_history: load_sym!(b"vengine_clear_chat_history\0", unsafe extern "C" fn(*mut vEngineHandle, i64) -> i32),
                exec_sql: lib
                    .get::<unsafe extern "C" fn(*mut vEngineHandle, *const c_char) -> *mut c_char>(b"vengine_exec_sql\0")
                    .ok()
                    .map(|sym| *sym),
                free_string: load_sym!(b"vengine_free_string\0", unsafe extern "C" fn(*mut c_char)),
                add_architecture_decision: lib
                    .get::<unsafe extern "C" fn(
                        *mut vEngineHandle,
                        i64,
                        *const c_char,
                        *const c_char,
                        *const c_char,
                    ) -> i64>(b"vengine_add_architecture_decision\0")
                    .ok()
                    .map(|sym| *sym),
                list_architecture_decisions: lib
                    .get::<unsafe extern "C" fn(*mut vEngineHandle, i64) -> *mut c_char>(
                        b"vengine_list_architecture_decisions\0",
                    )
                    .ok()
                    .map(|sym| *sym),
                _lib: lib,
            };

            let handle = (api.create)();
            if handle.is_null() {
                return Err("vengine_create a returnat null".into());
            }

            let db_path = db_path.as_ref().to_path_buf();
            if db_path.exists() {
                let c_path = CString::new(db_path.to_string_lossy().as_ref())
                    .map_err(|e| e.to_string())?;
                (api.load_state)(handle, c_path.as_ptr());
            }

            (api.init_cortex)(handle);

            let store = Self {
                inner: Arc::new(VEngineInner {
                    api,
                    handle,
                    db_path,
                    mutex: Mutex::new(()),
                }),
            };

            if !store.inner.db_path.exists() {
                store.inner.persist_locked()?;
            }

            Ok(store)
        }
    }

    pub fn save(&self) -> Result<(), String> {
        self.inner.persist_locked()
    }

    /// Caută mesaje anterioare din istoricul proiectului care conțin `query`.
    /// Dacă `query` este gol/"*" sau nu găsește nimic, întoarce ultimele `limit` mesaje.
    pub fn search_chat_history(
        &self,
        project_id: i64,
        query: &str,
        limit: usize,
    ) -> Result<Vec<VChatMessage>, String> {
        let all_msgs = self.load_chat_history(project_id, 200)?;

        let q = query.trim().to_lowercase();
        let mut results: Vec<VChatMessage> = if q.is_empty() || q == "*" {
            all_msgs
        } else {
            let filtered: Vec<VChatMessage> = all_msgs
                .iter()
                .filter(|m| m.content.to_lowercase().contains(&q))
                .cloned()
                .collect();
            if filtered.is_empty() {
                all_msgs
            } else {
                filtered
            }
        };

        if results.len() > limit {
            let start = results.len() - limit;
            results.drain(0..start);
        }

        Ok(results)
    }




    pub fn exec_sql(&self, sql: &str) -> Result<SqlQueryResult, String> {
        let exec_fn = self.inner.api.exec_sql
            .ok_or_else(|| "DLL-ul nu exportă vengine_exec_sql".to_string())?;
        let c_sql = CString::new(sql).map_err(|e| e.to_string())?;
        let raw = unsafe {
            let _guard = self.inner.lock();
            let ptr = exec_fn(self.inner.handle, c_sql.as_ptr());
            if ptr.is_null() {
                return Err("vengine_exec_sql a întors null".to_string());
            }

            self.inner.take_owned_string(ptr)
        };
        serde_json::from_str(&raw).map_err(|e| format!("JSON SQL invalid: {e} ({raw})"))
    }

    pub fn add_architecture_decision(
        &self,
        project_id: i64,
        title: &str,
        reason: &str,
        decision: &str,
    ) -> Result<i64, String> {
        let add_fn = self
            .inner
            .api
            .add_architecture_decision
            .ok_or_else(|| {
                "DLL-ul nu exportă vengine_add_architecture_decision".to_string()
            })?;

        let c_title = CString::new(title).map_err(|e| e.to_string())?;
        let c_reason = CString::new(reason).map_err(|e| e.to_string())?;
        let c_decision = CString::new(decision).map_err(|e| e.to_string())?;

        let id = unsafe {
            let _guard = self.inner.lock();
            add_fn(
                self.inner.handle,
                project_id,
                c_title.as_ptr(),
                c_reason.as_ptr(),
                c_decision.as_ptr(),
            )
        };

        if id < 0 {
            return Err("Eroare la adăugarea deciziei de arhitectură".into());
        }
        self.save()?;
        Ok(id)
    }

    pub fn list_architecture_decisions(
        &self,
        project_id: i64,
    ) -> Result<Vec<ArchitectureDecision>, String> {
        let Some(list_fn) = self.inner.api.list_architecture_decisions else {
            return Ok(Vec::new());
        };

        let raw = unsafe {
            let _guard = self.inner.lock();
            let ptr = list_fn(self.inner.handle, project_id);
            self.inner.take_owned_string(ptr)
        };

        serde_json::from_str(&raw)
            .map_err(|e| format!("JSON architecture_decisions: {e}"))
    }

    pub fn list_projects(&self) -> Result<Vec<ProjectDto>, String> {
        let raw = unsafe {
            let _guard = self.inner.lock();
            let ptr = (self.inner.api.list_projects)(self.inner.handle);
            self.inner.take_owned_string(ptr)
        };
        let mut projects: Vec<ProjectDto> =
            serde_json::from_str(&raw).map_err(|e| format!("JSON projects: {}", e))?;
        projects.sort_by(|a, b| b.id.cmp(&a.id));
        Ok(projects)
    }

    pub fn get_project(&self, project_id: i64) -> Option<ProjectDto> {
        self.list_projects()
            .ok()
            .and_then(|list| list.into_iter().find(|p| p.id == project_id))
    }

    pub fn add_project(
        &self,
        name: &str,
        project_type: &str,
        root_path: Option<&str>,
        git_remote: Option<&str>,
    ) -> Result<ProjectDto, String> {
        let c_name = CString::new(name).map_err(|e| e.to_string())?;
        let c_type = CString::new(project_type).map_err(|e| e.to_string())?;
        let c_root = CString::new(root_path.unwrap_or("")).map_err(|e| e.to_string())?;
        let c_git = CString::new(git_remote.unwrap_or("")).map_err(|e| e.to_string())?;

        let id = unsafe {
            let _guard = self.inner.lock();
            (self.inner.api.add_project)(
                self.inner.handle,
                c_name.as_ptr(),
                c_type.as_ptr(),
                c_root.as_ptr(),
                c_git.as_ptr(),
            )
        };
        if id < 0 {
            return Err("Eroare la adăugarea proiectului în vEngine".into());
        }
        self.save()?;
        Ok(ProjectDto {
            id,
            name: name.to_string(),
            project_type: project_type.to_string(),
            root_path: root_path.filter(|s| !s.is_empty()).map(str::to_string),
            git_remote: git_remote.filter(|s| !s.is_empty()).map(str::to_string),
            system_prompt: None,
        })
    }

    pub fn update_project_system_prompt(
        &self,
        project_id: i64,
        system_prompt: Option<&str>,
    ) -> Result<(), String> {
        let update = self.inner.api.update_project_system_prompt
            .ok_or_else(|| "DLL-ul nu exportă vengine_update_project_system_prompt".to_string())?;
        let prompt = CString::new(system_prompt.unwrap_or("")).map_err(|e| e.to_string())?;
        let ok = unsafe {
            let _guard = self.inner.lock();
            update(self.inner.handle, project_id, prompt.as_ptr())
        };
        if ok != 1 {
            return Err(format!("Nu s-a putut actualiza system_prompt pentru proiectul {project_id}"));
        }
        self.save()
    }

    pub fn update_project_root(
        &self,
        project_id: i64,
        root_path: Option<&str>,
    ) -> Result<ProjectDto, String> {
        let c_root = CString::new(root_path.unwrap_or("")).map_err(|e| e.to_string())?;
        let ok = unsafe {
            let _guard = self.inner.lock();
            (self.inner.api.update_project_root)(self.inner.handle, project_id, c_root.as_ptr())
        };
        if ok != 1 {
            return Err(format!("Proiectul {} nu a fost găsit", project_id));
        }
        self.save()?;
        self.get_project(project_id)
            .ok_or_else(|| format!("Proiectul {} nu a fost găsit", project_id))
    }

    pub fn delete_project(&self, project_id: i64) -> Result<bool, String> {
        let ok = unsafe {
            let _guard = self.inner.lock();
            (self.inner.api.delete_project)(self.inner.handle, project_id)
        };
        if ok == 1 {
            self.save()?;
            Ok(true)
        } else {
            Ok(false)
        }
    }

    pub fn clear_project_index(&self, project_id: i64) -> Result<(), String> {
        unsafe {
            let _guard = self.inner.lock();
            (self.inner.api.clear_project_index)(self.inner.handle, project_id)
        };
        Ok(())
    }

    pub fn upsert_source_file(
        &self,
        project_id: i64,
        path: &str,
        extension: &str,
        content_hash: Option<&str>,
    ) -> Result<(), String> {
        let c_path = CString::new(path).map_err(|e| e.to_string())?;
        let c_ext = CString::new(extension).map_err(|e| e.to_string())?;
        let c_hash = CString::new(content_hash.unwrap_or("")).map_err(|e| e.to_string())?;
        let ok = unsafe {
            let _guard = self.inner.lock();
            (self.inner.api.upsert_source_file)(
                self.inner.handle,
                project_id,
                c_path.as_ptr(),
                c_ext.as_ptr(),
                c_hash.as_ptr(),
            )
        };
        if ok == 1 {
            Ok(())
        } else {
            Err("Eroare la upsert_source_file".into())
        }
    }

    pub fn delete_source_file(&self, project_id: i64, path: &str) -> Result<(), String> {
        let c_path = CString::new(path).map_err(|e| e.to_string())?;
        unsafe {
            let _guard = self.inner.lock();
            (self.inner.api.delete_source_file)(self.inner.handle, project_id, c_path.as_ptr())
        };
        Ok(())
    }

    pub fn list_source_files(&self, project_id: i64) -> Result<Vec<VSourceFile>, String> {
        let raw = unsafe {
            let _guard = self.inner.lock();
            let ptr = (self.inner.api.list_source_files)(self.inner.handle, project_id);
            self.inner.take_owned_string(ptr)
        };
        serde_json::from_str(&raw).map_err(|e| format!("JSON source_files: {}", e))
    }

    pub fn delete_file_memories(&self, project_id: i64, file_path: &str) -> Result<(), String> {
        let c_path = CString::new(file_path).map_err(|e| e.to_string())?;
        unsafe {
            let _guard = self.inner.lock();
            (self.inner.api.delete_file_memories)(self.inner.handle, project_id, c_path.as_ptr())
        };
        Ok(())
    }

    pub fn insert_memory(
        &self,
        project_id: i64,
        file_path: Option<&str>,
        content: &str,
        content_type: &str,
        embedding: &[f32],
        meta_json: Option<&str>,
    ) -> Result<(), String> {
        let c_fpath = CString::new(file_path.unwrap_or("")).map_err(|e| e.to_string())?;
        let c_content = CString::new(content).map_err(|e| e.to_string())?;
        let c_type = CString::new(content_type).map_err(|e| e.to_string())?;
        let c_meta = CString::new(meta_json.unwrap_or("")).map_err(|e| e.to_string())?;

        let ok = unsafe {
            let _guard = self.inner.lock();
            (self.inner.api.insert_memory)(
                self.inner.handle,
                project_id,
                c_fpath.as_ptr(),
                c_content.as_ptr(),
                c_type.as_ptr(),
                embedding.as_ptr(),
                embedding.len(),
                c_meta.as_ptr(),
            )
        };
        if ok == 1 {
            Ok(())
        } else {
            Err("Eroare la insert_memory".into())
        }
    }

    pub fn search_memories(
        &self,
        project_id: i64,
        query_vec: &[f32],
        top_k: usize,
        min_similarity: f64,
    ) -> Result<Vec<VMemoryHit>, String> {
        let raw = unsafe {
            let _guard = self.inner.lock();
            let ptr = (self.inner.api.search_memories)(
                self.inner.handle,
                project_id,
                query_vec.as_ptr(),
                query_vec.len(),
                top_k,
                min_similarity,
            );
            self.inner.take_owned_string(ptr)
        };
        serde_json::from_str(&raw).map_err(|e| format!("JSON search_memories: {}", e))
    }

    pub fn append_chat(&self, project_id: i64, role: &str, content: &str, max_keep: usize) -> Result<(), String> {
        let c_role = CString::new(role).map_err(|e| e.to_string())?;
        let c_content = CString::new(content).map_err(|e| e.to_string())?;
        let ok = unsafe {
            let _guard = self.inner.lock();
            (self.inner.api.append_chat)(
                self.inner.handle,
                project_id,
                c_role.as_ptr(),
                c_content.as_ptr(),
                max_keep,
            )
        };
        if ok == 1 {
            Ok(())
        } else {
            Err("Eroare la append_chat".into())
        }
    }

    pub fn load_chat_history(&self, project_id: i64, limit: usize) -> Result<Vec<VChatMessage>, String> {
        let raw = unsafe {
            let _guard = self.inner.lock();
            let ptr = (self.inner.api.load_chat_history)(self.inner.handle, project_id, limit);
            self.inner.take_owned_string(ptr)
        };
        serde_json::from_str(&raw).map_err(|e| format!("JSON chat_history: {}", e))
    }

    pub fn clear_chat_history(&self, project_id: i64) -> Result<(), String> {
        unsafe {
            let _guard = self.inner.lock();
            (self.inner.api.clear_chat_history)(self.inner.handle, project_id)
        };
        self.save()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    static FREED: AtomicUsize = AtomicUsize::new(0);
    static PROMPT_UPDATE: Mutex<Option<(i64, String)>> = Mutex::new(None);
    static SAVES: AtomicUsize = AtomicUsize::new(0);
    static ROOT_UPDATE: Mutex<Option<(i64, String)>> = Mutex::new(None);
    static ROOT_SAVES: AtomicUsize = AtomicUsize::new(0);
    static DELETE_SAVES: AtomicUsize = AtomicUsize::new(0);

    macro_rules! unused_ffi {
        ($name:ident($($arg:ident: $ty:ty),*) -> $ret:ty) => {
            unsafe extern "C" fn $name($($arg: $ty),*) -> $ret {
                unreachable!(concat!(stringify!($name), " should not be called"))
            }
        };
    }

    unused_ffi!(create() -> *mut vEngineHandle);
    unused_ffi!(destroy(_handle: *mut vEngineHandle) -> ());
    unused_ffi!(init(_handle: *mut vEngineHandle) -> i32);
    unused_ffi!(path(_handle: *mut vEngineHandle, _path: *const c_char) -> i32);
    unused_ffi!(add_project(_handle: *mut vEngineHandle, _name: *const c_char, _kind: *const c_char, _root: *const c_char, _remote: *const c_char) -> i64);
    unused_ffi!(id_path(_handle: *mut vEngineHandle, _id: i64, _path: *const c_char) -> i32);
    unused_ffi!(id(_handle: *mut vEngineHandle, _id: i64) -> i32);
    unused_ffi!(list(_handle: *mut vEngineHandle) -> *mut c_char);
    unused_ffi!(upsert(_handle: *mut vEngineHandle, _id: i64, _path: *const c_char, _ext: *const c_char, _hash: *const c_char) -> i32);
    unused_ffi!(list_id(_handle: *mut vEngineHandle, _id: i64) -> *mut c_char);
    unused_ffi!(insert(_handle: *mut vEngineHandle, _id: i64, _path: *const c_char, _content: *const c_char, _kind: *const c_char, _embedding: *const f32, _len: usize, _meta: *const c_char) -> i32);
    unused_ffi!(search(_handle: *mut vEngineHandle, _id: i64, _embedding: *const f32, _len: usize, _top: usize, _similarity: f64) -> *mut c_char);
    unused_ffi!(append(_handle: *mut vEngineHandle, _id: i64, _role: *const c_char, _content: *const c_char, _max: usize) -> i32);
    unused_ffi!(history(_handle: *mut vEngineHandle, _id: i64, _limit: usize) -> *mut c_char);

    unsafe extern "C" fn exec(_handle: *mut vEngineHandle, sql: *const c_char) -> *mut c_char {
        let result = match CStr::from_ptr(sql).to_str().unwrap() {
            "select" => r#"{"ok":true,"columns":["name"],"rows":[["value"]],"message":"done"}"#,
            "defaults" => r#"{"ok":false}"#,
            "invalid" => r#"{"ok":"not a boolean"}"#,
            "null" => return std::ptr::null_mut(),
            _ => unreachable!(),
        };
        CString::new(result).unwrap().into_raw()
    }

    unsafe extern "C" fn free(ptr: *mut c_char) {
        drop(CString::from_raw(ptr));
        FREED.fetch_add(1, Ordering::SeqCst);
    }

    unsafe extern "C" fn free_untracked(ptr: *mut c_char) {
        drop(CString::from_raw(ptr));
    }

    unsafe extern "C" fn update_prompt(_handle: *mut vEngineHandle, id: i64, prompt: *const c_char) -> i32 {
        *PROMPT_UPDATE.lock().unwrap() = Some((id, CStr::from_ptr(prompt).to_str().unwrap().to_string()));
        i32::from(id == 42)
    }

    unsafe extern "C" fn save(_handle: *mut vEngineHandle, _path: *const c_char) -> i32 {
        SAVES.fetch_add(1, Ordering::SeqCst);
        1
    }

    unsafe extern "C" fn update_root(_handle: *mut vEngineHandle, id: i64, root: *const c_char) -> i32 {
        *ROOT_UPDATE.lock().unwrap() =
            Some((id, CStr::from_ptr(root).to_str().unwrap().to_string()));
        i32::from(id == 42)
    }

    unsafe extern "C" fn save_root(_handle: *mut vEngineHandle, _path: *const c_char) -> i32 {
        ROOT_SAVES.fetch_add(1, Ordering::SeqCst);
        1
    }

    unsafe extern "C" fn list_updated_project(_handle: *mut vEngineHandle) -> *mut c_char {
        CString::new(
            r#"[{"id":42,"name":"chat","project_type":"chat","root_path":null,"git_remote":null,"system_prompt":null}]"#,
        )
        .unwrap()
        .into_raw()
    }

    unsafe extern "C" fn delete_existing_project(_handle: *mut vEngineHandle, id: i64) -> i32 {
        i32::from(id == 42)
    }

    unsafe extern "C" fn save_delete(_handle: *mut vEngineHandle, _path: *const c_char) -> i32 {
        DELETE_SAVES.fetch_add(1, Ordering::SeqCst);
        1
    }

    fn store(exec_sql: Option<unsafe extern "C" fn(*mut vEngineHandle, *const c_char) -> *mut c_char>) -> VEngineStore {
        #[cfg(windows)]
        let lib = libloading::os::windows::Library::this().unwrap().into();
        #[cfg(unix)]
        let lib = libloading::os::unix::Library::this().into();

        VEngineStore {
            inner: Arc::new(VEngineInner {
                api: VEngineBindings {
                    _lib: lib,
                    create,
                    destroy,
                    init_cortex: init,
                    save_state: path,
                    load_state: path,
                    add_project,
                    update_project_root: id_path,
                    update_project_system_prompt: None,
                    delete_project: id,
                    list_projects: list,
                    clear_project_index: id,
                    upsert_source_file: upsert,
                    delete_source_file: id_path,
                    list_source_files: list_id,
                    delete_file_memories: id_path,
                    insert_memory: insert,
                    search_memories: search,
                    append_chat: append,
                    load_chat_history: history,
                    clear_chat_history: id,
                    exec_sql,
                    free_string: free,
                    add_architecture_decision: None,
                    list_architecture_decisions: None,
                },
                handle: std::ptr::null_mut(),
                db_path: PathBuf::new(),
                mutex: Mutex::new(()),
            }),
        }
    }

    #[test]
    fn exec_sql_handles_results_and_errors() {
        let missing = store(None);
        assert!(missing.exec_sql("select").unwrap_err().contains("vengine_exec_sql"));

        let store = store(Some(exec));
        let result = store.exec_sql("select").unwrap();
        assert!(result.ok);
        assert_eq!(result.columns, ["name"]);
        assert_eq!(result.rows, [vec!["value".to_string()]]);
        assert_eq!(result.message, "done");

        let result = store.exec_sql("defaults").unwrap();
        assert!(!result.ok);
        assert!(result.columns.is_empty() && result.rows.is_empty() && result.message.is_empty());
        assert!(store.exec_sql("invalid").unwrap_err().contains(r#"{"ok":"not a boolean"}"#));
        assert!(store.exec_sql("null").unwrap_err().contains("null"));
        assert!(store.exec_sql("bad\0sql").is_err());
        assert_eq!(FREED.load(Ordering::SeqCst), 3);
    }

    #[test]
    fn project_persona_update_validates_and_persists() {
        let mut store = store(None);
        assert!(store.update_project_system_prompt(42, Some("persona"))
            .unwrap_err().contains("vengine_update_project_system_prompt"));
        let inner = Arc::get_mut(&mut store.inner).unwrap();
        inner.api.update_project_system_prompt = Some(update_prompt);
        inner.api.save_state = save;

        store.update_project_system_prompt(42, Some("rol\nromână")).unwrap();
        assert_eq!(*PROMPT_UPDATE.lock().unwrap(), Some((42, "rol\nromână".to_string())));
        assert_eq!(SAVES.load(Ordering::SeqCst), 1);
        store.update_project_system_prompt(42, None).unwrap();
        assert_eq!(*PROMPT_UPDATE.lock().unwrap(), Some((42, String::new())));
        assert_eq!(SAVES.load(Ordering::SeqCst), 2);
        assert!(store.update_project_system_prompt(7, Some("rol")).is_err());
        assert!(store.update_project_system_prompt(42, Some("bad\0value")).is_err());
        assert_eq!(SAVES.load(Ordering::SeqCst), 2);
    }

    #[test]
    #[ignore = "requires VENGINE_TEST_DLL and a new VENGINE_TEST_DB path"]
    fn real_dll_persists_project_persona() {
        let dll = std::env::var_os("VENGINE_TEST_DLL").expect("VENGINE_TEST_DLL");
        let db = PathBuf::from(std::env::var_os("VENGINE_TEST_DB").expect("VENGINE_TEST_DB"));
        assert!(!db.exists(), "test database must not already exist");

        let store = VEngineStore::open(&dll, &db).unwrap();
        let project = store.add_project("test", "chat", None, None).unwrap();
        store.update_project_system_prompt(project.id, Some("Rol\nromână")).unwrap();
        drop(store);

        let store = VEngineStore::open(&dll, &db).unwrap();
        assert_eq!(store.get_project(project.id).unwrap().system_prompt.as_deref(), Some("Rol\nromână"));
        store.update_project_system_prompt(project.id, None).unwrap();
        drop(store);

        let store = VEngineStore::open(&dll, &db).unwrap();
        assert_eq!(store.get_project(project.id).unwrap().system_prompt, None);
        drop(store);
        std::fs::remove_file(db).unwrap();
    }

    #[test]
    fn root_update_and_delete_persist_state() {
        let mut root_store = store(None);
        let inner = Arc::get_mut(&mut root_store.inner).unwrap();
        inner.api.update_project_root = update_root;
        inner.api.list_projects = list_updated_project;
        inner.api.save_state = save_root;
        inner.api.free_string = free_untracked;

        let updated = root_store.update_project_root(42, None).unwrap();
        assert_eq!(*ROOT_UPDATE.lock().unwrap(), Some((42, String::new())));
        assert_eq!(ROOT_SAVES.load(Ordering::SeqCst), 1);
        assert_eq!(updated.root_path, None);

        let mut delete_store = store(None);
        let inner = Arc::get_mut(&mut delete_store.inner).unwrap();
        inner.api.delete_project = delete_existing_project;
        inner.api.save_state = save_delete;

        assert!(!delete_store.delete_project(7).unwrap());
        assert!(delete_store.delete_project(42).unwrap());
        assert_eq!(DELETE_SAVES.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn project_deserialization_reads_optional_persona() {
        let raw = r#"{"id":1,"name":"chat","project_type":"chat","root_path":null,"git_remote":null}"#;
        let project: ProjectDto = serde_json::from_str(raw).unwrap();
        assert_eq!(project.system_prompt, None);
        let raw = r#"{"id":1,"name":"chat","project_type":"chat","root_path":null,"git_remote":null,"system_prompt":"rol"}"#;
        let project: ProjectDto = serde_json::from_str(raw).unwrap();
        assert_eq!(project.system_prompt.as_deref(), Some("rol"));
    }
}
