use cortex_core::indexer::CodeIndexer;
use cortex_core::rag_chat::RagChat;
use cortex_core::CortexEngine;
use cortex_parser::parser_for_project_type;
use std::error::Error;
use std::io;
use std::path::Path;

mod server;

#[tokio::main]
async fn main() -> Result<(), Box<dyn Error + Send + Sync>> {
    println!("=== Cortex Brain Initializer ===");

    if let Err(error) = dotenvy::dotenv() {
        if !error.not_found() {
            return Err(error.into());
        }
    }

    println!("[1/3] Inițializez vEngine (local .vdb)...");
    let engine = CortexEngine::connect(None)?;
    println!("[2/3] Motor vEngine pregătit!");

    // Mod Server HTTP pentru conectare din RED (local sau prin Cloudflare Tunnel / Tailscale)
    let serve_mode = std::env::args().any(|arg| arg == "--serve" || arg == "serve")
        || std::env::var("CORTEX_SERVER_MODE").as_deref() == Ok("1");

    if serve_mode {
        println!("[3/3] Pornire în modul Cortex HTTP Server...");
        server::start_server(engine).await?;
        return Ok(());
    }

    // --- Modul REPL ---
    let target_dir =
        std::env::var("PROJECT_SOURCE_DIR").unwrap_or_else(|_| "../nanovi".to_string());

    let project_name = match std::env::var("PROJECT_NAME") {
        Ok(name) => name,
        Err(_) => Path::new(&target_dir)
            .file_name()
            .and_then(|name| name.to_str())
            .map(str::to_string)
            .ok_or_else(|| {
                io::Error::new(
                    io::ErrorKind::InvalidInput,
                    "Setează PROJECT_NAME sau folosește un director cu nume valid.",
                )
            })?,
    };

    let default_project_type =
        std::env::var("PROJECT_TYPE").unwrap_or_else(|_| "cpp_code".to_string());

    let project = engine
        .resolve_or_create_project(
            None,
            Some(&project_name),
            Some(Path::new(&target_dir)),
            None,
            Some(&default_project_type),
            true,
        )
        .await?
        .ok_or("Nu s-a putut crea sau găsi proiectul")?;

    let project = if project.root_path.is_none() {
        engine
            .update_project_root(project.id, Path::new(&target_dir))
            .await?
    } else {
        project
    };

    println!(
        "📌 Proiect selectat: '{}' [tip: {}] (ID: {})",
        project.name, project.project_type, project.id
    );

    let files_count = engine
        .store()
        .list_source_files(project.id)
        .map(|f| f.len())
        .unwrap_or(0);

    if files_count > 0 {
        println!(
            "⚡ Proiectul este deja indexat (găsite {} fișiere în vEngine). Sare peste scanare!",
            files_count
        );
    } else {
        println!("[3/3] Pornim scanarea inițială din: {}", target_dir);
        let indexer = CodeIndexer::new(engine.store().clone());
        let parser = parser_for_project_type(&project.project_type);

        indexer
            .index_and_store(project.id, &target_dir, parser.as_ref())
            .await?;
        println!("✅ Indexare finalizată!");
    }

    let chat = RagChat::new(engine.store().clone());
    chat.start_repl(project.id).await?;

    Ok(())
}