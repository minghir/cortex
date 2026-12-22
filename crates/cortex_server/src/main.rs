use axum::{
    extract::{Path, State},
    routing::{get, post},
    Json, Router,
};
use cortex_core::vengine_store::{VChatMessage, VEngineStore};
use serde::{Deserialize, Serialize};
use std::sync::Arc;

#[derive(Clone)]
struct AppState {
    store: VEngineStore,
}

#[derive(Deserialize)]
struct ChatRequest {
    project_id: i64,
    message: String,
}

#[derive(Serialize)]
struct ChatResponse {
    project_id: i64,
    reply: String,
}

#[tokio::main]
async fn main() {
    let dll_path = std::env::var("VENGINE_DLL")
        .unwrap_or_else(|_| "D:/Programming/lib_winui/x64/Release/libvengine.dll".to_string());
    let db_path = std::env::var("CORTEX_VDB").unwrap_or_else(|_| {
        let local = std::env::var("LOCALAPPDATA").unwrap_or_else(|_| ".".to_string());
        format!(r"{}\cortex\cortex_brain.vdb", local)
    });

    let store = VEngineStore::open(&dll_path, &db_path)
        .expect("Nu pot inițializa VEngineStore");

    let state = Arc::new(AppState { store });

    let app = Router::new()
        .route("/health", get(|| async { "ok" }))
        .route("/projects", get(list_projects))
        .route("/projects/{id}/history", get(get_history))
        .route("/chat", post(chat))
        .with_state(state);

    let addr = "127.0.0.1:8088";
    let listener = tokio::net::TcpListener::bind(addr)
        .await
        .expect("Nu pot deschide portul 8088");

    println!("🚀 Cortex Server pornit pe http://{addr}");
    axum::serve(listener, app).await.unwrap();
}

async fn list_projects(
    State(state): State<Arc<AppState>>,
) -> Result<Json<serde_json::Value>, String> {
    let projects = state.store.list_projects()?;
    Ok(Json(serde_json::to_value(projects).map_err(|e| e.to_string())?))
}

async fn get_history(
    State(state): State<Arc<AppState>>,
    Path(project_id): Path<i64>,
) -> Result<Json<Vec<VChatMessage>>, String> {
    let history = state.store.load_chat_history(project_id, 50)?;
    Ok(Json(history))
}

async fn chat(
    State(state): State<Arc<AppState>>,
    Json(req): Json<ChatRequest>,
) -> Result<Json<ChatResponse>, String> {
    // Aici legi apelul exact pe care îl faci în cortex_brain către run_agent_loop.
    // Folosim spawn_blocking dacă run_agent_loop face I/O blocant (ex: reqwest::blocking / vEngine FFI).
    let store = state.store.clone();
    let project_id = req.project_id;
    let user_msg = req.message;

    let reply = tokio::task::spawn_blocking(move || -> Result<String, String> {
        let _ = store.append_chat(project_id, "user", &user_msg, 200);
        // TODO: înlocuiește cu apelul tău real: cortex_core::agent::run_agent_loop(...)
        Ok(format!("Am primit mesajul pentru proiectul {project_id}: {user_msg}"))
    })
    .await
    .map_err(|e| e.to_string())??;

    Ok(Json(ChatResponse {
        project_id: req.project_id,
        reply,
    }))
}
