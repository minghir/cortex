use crate::types::ProjectDto;
use libloading::{Library, Symbol};
use serde::Deserialize;
use std::ffi::{CStr, CString};
use std::os::raw::c_char;
use std::path::{Path, PathBuf};
use std::sync::Arc;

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

struct VEngineBindings {
    _lib: Library,
    create: unsafe extern "C" fn() -> *mut vEngineHandle,
    destroy: unsafe extern "C" fn(*mut vEngineHandle),
    init_cortex: unsafe extern "C" fn(*mut vEngineHandle) -> i32,
    save_state: unsafe extern "C" fn(*mut vEngineHandle, *const c_char) -> i32,
    load_state: unsafe extern "C" fn(*mut vEngineHandle, *const c_char) -> i32,
    add_project: unsafe extern "C" fn(*mut vEngineHandle, *const c_char, *const c_char, *const c_char, *const c_char) -> i64,
    update_project_root: unsafe extern "C" fn(*mut vEngineHandle, i64, *const c_char) -> i32,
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
    free_string: unsafe extern "C" fn(*mut c_char),
}

struct VEngineInner {
    api: VEngineBindings,
    handle: *mut vEngineHandle,
    db_path: PathBuf,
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
    fn persist_locked(&self) -> Result<(), String> {
        if let Some(parent) = self.db_path.parent() {
            let _ = std::fs::create_dir_all(parent);
        }
        let c_path = CString::new(self.db_path.to_string_lossy().as_ref())
            .map_err(|e| e.to_string())?;
        let ok = unsafe { (self.api.save_state)(self.handle, c_path.as_ptr()) };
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
                free_string: load_sym!(b"vengine_free_string\0", unsafe extern "C" fn(*mut c_char)),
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

    pub fn list_projects(&self) -> Result<Vec<ProjectDto>, String> {
        let raw = unsafe {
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
        })
    }

    pub fn update_project_root(&self, project_id: i64, root_path: &str) -> Result<ProjectDto, String> {
        let c_root = CString::new(root_path).map_err(|e| e.to_string())?;
        let ok = unsafe {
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
        let ok = unsafe { (self.inner.api.delete_project)(self.inner.handle, project_id) };
        if ok == 1 {
            self.save()?;
            Ok(true)
        } else {
            Ok(false)
        }
    }

    pub fn clear_project_index(&self, project_id: i64) -> Result<(), String> {
        unsafe { (self.inner.api.clear_project_index)(self.inner.handle, project_id) };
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
        unsafe { (self.inner.api.delete_source_file)(self.inner.handle, project_id, c_path.as_ptr()) };
        Ok(())
    }

    pub fn list_source_files(&self, project_id: i64) -> Result<Vec<VSourceFile>, String> {
        let raw = unsafe {
            let ptr = (self.inner.api.list_source_files)(self.inner.handle, project_id);
            self.inner.take_owned_string(ptr)
        };
        serde_json::from_str(&raw).map_err(|e| format!("JSON source_files: {}", e))
    }

    pub fn delete_file_memories(&self, project_id: i64, file_path: &str) -> Result<(), String> {
        let c_path = CString::new(file_path).map_err(|e| e.to_string())?;
        unsafe {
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
            let ptr = (self.inner.api.load_chat_history)(self.inner.handle, project_id, limit);
            self.inner.take_owned_string(ptr)
        };
        serde_json::from_str(&raw).map_err(|e| format!("JSON chat_history: {}", e))
    }

    pub fn clear_chat_history(&self, project_id: i64) -> Result<(), String> {
        unsafe { (self.inner.api.clear_chat_history)(self.inner.handle, project_id) };
        self.save()
    }
}