use crate::tools::{ToolContext, ToolRegistry};
use serde::Deserialize;
use serde_json::Value;
use std::collections::HashSet;
use std::future::Future;
use std::io::{self, Write};
use std::sync::mpsc::{self, Sender, SyncSender};

pub const MAX_AGENT_STEPS: usize = 30;

#[derive(Debug, Deserialize)]
struct ToolCall {
    tool: String,
    #[serde(default)]
    args: Value,
}


#[derive(Debug)]
pub enum AgentEvent {
    VEngineHints {
        count: usize,
        preview: String,
    },
    ToolCall {
        step: usize,
        max_steps: usize,
        tool: String,
        args: String,
    },
    ToolResult {
        preview: String,
        is_error: bool,
    },
    BuildReset {
        reset: usize,
        max_resets: usize,
    },
    Reindexed {
        files: Vec<String>,
    },
    Log { message: String },
    /// Cerere interactivă pentru `replace_in_file`
    ConfirmEdit {
        path: String,
        old_text: String,
        new_text: String,
        reply_tx: SyncSender<bool>,
    },
    /// Cerere interactivă pentru `sys_exec`
    ConfirmExec {
        command: String,
        reply_tx: SyncSender<bool>,
    },
    ExecOutput {
    line: String,
    is_stderr: bool,
    },
    PromptSent {
        system: String,
        prompt: String,
    },
}

fn sanitize_json_newlines(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut in_string = false;
    let mut escaped = false;

    for ch in s.chars() {
                if in_string {
            if escaped {
                if ch == '\n' {
                    // '\' urmat de Enter literal (line continuation generat greșit de LLM)
                    out.pop(); // șterge '\' pus anterior
                    out.push_str("\\n");
                } else if ch == '\r' {
                    // ignorăm CR; lăsăm escaped=true ca să prindem '\n' imediat după
                    continue;
                } else {
                    out.push(ch);
                }
                escaped = false;
            } else if ch == '\\' {
                out.push(ch);
                escaped = true;
            } else if ch == '"' {
                out.push(ch);
                in_string = false;
            } else if ch == '\n' {
                out.push_str("\\n");
            } else if ch == '\r' {
                // ignorăm CR
            } else if ch == '\t' {
                out.push_str("\\t");
            } else {
                out.push(ch);
            }
        }
         else {
            if ch == '"' {
                in_string = true;
            }
            out.push(ch);
        }
    }
    out
}


/// Extrage primul apel JSON valid `{"tool": "...", "args": {...}}` chiar dacă LLM-ul
/// adaugă explicații, blocuri ```json ... ``` sau mai multe apeluri în același răspuns.
fn parse_tool_call(raw: &str) -> Option<ToolCall> {
    let trimmed = raw.trim();

    // 1. Încearcă direct JSON pur
    if let Ok(call) = serde_json::from_str::<ToolCall>(trimmed) {
        return Some(call);
    }

    // Helper local: încearcă parsarea directă, apoi sanitizarea newline-urilor, apoi repararea `\"}}`
    let try_parse = |candidate: &str| -> Option<ToolCall> {
        if let Ok(call) = serde_json::from_str::<ToolCall>(candidate) {
            return Some(call);
        }
        let fixed = sanitize_json_newlines(candidate);
        if let Ok(call) = serde_json::from_str::<ToolCall>(&fixed) {
            return Some(call);
        }
        if let Some(prefix) = fixed.trim_end().strip_suffix("\\\"}}") {
            let repaired = format!("{}\"}}", prefix);
            if let Ok(call) = serde_json::from_str::<ToolCall>(&repaired) {
                return Some(call);
            }
        }
        None
    };

    // 2. Scanează toate obiectele JSON {...} echilibrate și îl returnează pe primul valid
    let mut in_string = false;
    let mut escaped = false;
    let mut depth = 0usize;
    let mut start: Option<usize> = None;

    for (idx, ch) in trimmed.char_indices() {
        if in_string {
            if escaped {
                escaped = false;
            } else if ch == '\\' {
                escaped = true;
            } else if ch == '"' {
                in_string = false;
            }
            continue;
        }

        match ch {
            '"' => in_string = true,
            '{' => {
                if depth == 0 {
                    start = Some(idx);
                }
                depth += 1;
            }
            '}' if depth > 0 => {
                depth -= 1;
                if depth == 0 {
                    if let Some(s) = start.take() {
                        if let Some(call) = try_parse(&trimmed[s..=idx]) {
                            return Some(call);
                        }
                    }
                }
            }
            _ => {}
        }
    }

    // 3. Fallback: dacă un `\"` scăpat la final a blocat `in_string = true`
    // și bucla de mai sus nu a închis acoladele, încearcă între primul `{` și ultimul `}`.
    if let (Some(first_brace), Some(last_brace)) = (trimmed.find('{'), trimmed.rfind('}')) {
        if last_brace > first_brace {
            if let Some(call) = try_parse(&trimmed[first_brace..=last_brace]) {
                return Some(call);
            }
        }
    }

    None
}



pub fn emit_log(event_tx: Option<&Sender<AgentEvent>>, message: impl Into<String>) {
    let msg = message.into();
    if let Some(tx) = event_tx {
        let _ = tx.send(AgentEvent::Log { message: msg });
    } else {
        println!("{msg}");
    }
}



pub fn build_agent_system_prompt(registry: &ToolRegistry, project_persona: Option<&str>) -> String {
    let persona = project_persona
        .filter(|s| !s.trim().is_empty())
        .unwrap_or("Ești un inginer senior de software care ajută utilizatorul la un proiect de cod de pe disc.");
    format!(
        "{}\n\
         Răspunde EXCLUSIV în limba română.\n\
         - Dacă mesajul utilizatorului este un salut, o mulțumire, o confirmare sau o întrebare conversațională care NU cere citirea/modificarea codului sau informații de pe internet, răspunde DIRECT în limba română, FĂRĂ să apelezi niciun tool.\n\
         - Dacă întrebarea cere analiză de cod, căutare în proiect sau modificări, NU răspunde din memorie și NU inventa. Apelează uneltele disponibile.\n\
         Pentru a apela o unealtă, răspunde STRICT cu un singur obiect JSON (fără alt text înainte sau după):\n\
         {{\"tool\": \"nume_unealta\", \"args\": {{...}}}}\n\n\
         REGULI IMPORTANTE:\n\
         - Pentru a crea sau rescrie un fișier, folosește ÎNTOTDEAUNA `write_file`. Este STRICT INTERZIS să folosești `echo`, `printf` sau `cat << EOF` în `sys_exec`.\n\
         - Folosește `sys_exec` doar pentru comenzi scurte pe o singură linie (ex: `wsl gcc test5.c -o test5 && wsl ./test5`).\n\
         - Pentru orice căutare pe internet (definiții, documentație, erori, știri), folosește ÎNTOTDEAUNA `web_search`. Este STRICT INTERZIS să folosești `curl` sau `wget` în `sys_exec`.\n\n\
         Exemplu de flux corect pentru cod:\n\
         - Pas 1: {{\"tool\": \"grep_in_project\", \"args\": {{\"query\": \"find\"}}}}\n\
         - Pas 2: {{\"tool\": \"read_file_lines\", \"args\": {{\"path\": \"vi.c\", \"start\": 300, \"end\": 380}}}}\n\
         - Pas 3: Răspunsul final în limba română, citând fișierul și linia.\n\n\
         UNELTE DISPONIBILE:\n{}",
        persona, registry.prompt_catalog()
    )
}


fn confirm_file_edit(args: &Value) -> bool {
    let path = args
        .get("path")
        .and_then(|v| v.as_str())
        .unwrap_or("<necunoscut>");
    let old_text = args.get("old_text").and_then(|v| v.as_str()).unwrap_or("");
    let new_text = args.get("new_text").and_then(|v| v.as_str()).unwrap_or("");

    println!("\n   ================ MODIFICARE PROPUSĂ ================");
    println!("   📄 Fișier: {}", path);
    println!("   --- VECHI (old_text) ---");
    for line in old_text.lines() {
        println!("   - {}", line);
    }
    println!("   +++ NOU (new_text) +++");
    for line in new_text.lines() {
        println!("   + {}", line);
    }
    println!("   ====================================================");
    print!("   Aplic această modificare pe disc? [y/N]: ");
    let _ = io::stdout().flush();

    let mut input = String::new();
    if io::stdin().read_line(&mut input).is_err() {
        return false;
    }

    matches!(
        input.trim().to_ascii_lowercase().as_str(),
        "y" | "yes" | "d" | "da"
    )
}
fn confirm_command(args: &serde_json::Value) -> bool {
    let cmd = args
        .get("command")
        .and_then(|v| v.as_str())
        .unwrap_or("<necunoscut>");
    print!("\n   ⚠️ [SYS_EXEC] Rulez comanda: `{}`? [y/N]: ", cmd);
    let _ = std::io::Write::flush(&mut std::io::stdout());
    let mut input = String::new();
    if std::io::stdin().read_line(&mut input).is_ok() {
        matches!(
            input.trim().to_ascii_lowercase().as_str(),
            "y" | "yes" | "da"
        )
    } else {
        false
    }
}

/// 1. Helper: trimite un eveniment către RED sau afișează în consolă în modul CLI.
fn emit_tool_call(
    event_tx: Option<&Sender<AgentEvent>>,
    step: usize,
    tool: &str,
    args: &serde_json::Value,
) {
    if let Some(tx) = event_tx {
        let _ = tx.send(AgentEvent::ToolCall {
            step,
            max_steps: MAX_AGENT_STEPS,
            tool: tool.to_string(),
            args: args.to_string(),
        });
    } else {
        println!(
            "   🛠️ [Agent pas {}/{}] {} {}",
            step, MAX_AGENT_STEPS, tool, args
        );
    }
}

/// 2. Helper: cere aprobare (buton în RED / [y/N] în CLI) și execută unealta.
/// 2. Helper: cere aprobare (buton în RED / [y/N] în CLI) și execută unealta.
fn execute_with_confirmation(
    registry: &ToolRegistry,
    ctx: &ToolContext,
    tool: &str,
    args: &serde_json::Value,
    event_tx: Option<&Sender<AgentEvent>>,
) -> String {
    let has_str = |key: &str| {
        args.get(key)
            .and_then(|v| v.as_str())
            .is_some_and(|s| !s.trim().is_empty())
    };

    if matches!(tool, "replace_in_file" | "write_file") && has_str("path") {
        let approved = if let Some(tx) = event_tx {
            let (reply_tx, reply_rx) = mpsc::sync_channel(1);
            let old_text = if tool == "write_file" {
                String::new()
            } else {
                args.get("old_text")
                    .and_then(|v| v.as_str())
                    .unwrap_or("")
                    .to_string()
            };
            let new_text = args
                .get("new_text")
                .or_else(|| args.get("content"))
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .to_string();

            let _ = tx.send(AgentEvent::ConfirmEdit {
                path: args
                    .get("path")
                    .and_then(|v| v.as_str())
                    .unwrap_or("")
                    .to_string(),
                old_text,
                new_text,
                reply_tx,
            });
            reply_rx.recv().unwrap_or(false)
        } else {
            confirm_file_edit(args)
        };

        if !approved {
            if event_tx.is_none() {
                println!("   🚫 [Agent] Modificare anulată de utilizator.");
            }
            return "Modificare refuzată/anulată de utilizator. NU încerca din nou aceeași modificare; întreabă utilizatorul ce preferă să facă.".to_string();
        }
    } else if tool == "sys_exec" && has_str("command") {
        let approved = if let Some(tx) = event_tx {
            let (reply_tx, reply_rx) = mpsc::sync_channel(1);
            let _ = tx.send(AgentEvent::ConfirmExec {
                command: args
                    .get("command")
                    .and_then(|v| v.as_str())
                    .unwrap_or("")
                    .to_string(),
                reply_tx,
            });
            reply_rx.recv().unwrap_or(false)
        } else {
            confirm_command(args)
        };

        if !approved {
            if event_tx.is_none() {
                println!("   🚫 [Agent] Comandă anulată de utilizator.");
            }
            return "Comandă refuzată/anulată de utilizator. NU reîncerca aceeași comandă; întreabă utilizatorul ce preferă să facă.".to_string();
        }
    }

    registry
        .execute(tool, ctx, args)
        .unwrap_or_else(|e| format!("EROARE: {}", e))
}


/// 3. Helper: decide mesajul de ghidaj pentru LLM, actualizează `modified_files`, `did_run_sys_exec` și build-reset.
fn evaluate_tool_result(
    tool: &str,
    args: &serde_json::Value,
    result: &str,
    modified_files: &mut HashSet<String>,
    did_run_sys_exec: &mut bool,
    seen_calls: &mut HashSet<String>,
    step: &mut usize,
    build_resets: &mut usize,
    max_build_resets: usize,
    event_tx: Option<&Sender<AgentEvent>>,
) -> &'static str {
    if matches!(tool, "replace_in_file" | "write_file")
        && !result.starts_with("EROARE")
        && !result.starts_with("Modificare refuzată")
    {
        if let Some(path) = args.get("path").and_then(|v| v.as_str()) {
            modified_files.insert(path.to_string());
        }
        return "FIȘIERUL A FOST SCRIS/MODIFICAT CU SUCCES! Dacă vrei să verifici că se compilează și rulează fără erori, apelează `sys_exec` cu o comandă scurtă pe o singură linie (ex: `{\"command\": \"wsl gcc test5.c -o test5 && wsl ./test5\"}`), apoi răspunde final în limba română (fără JSON).";
    }


    if tool == "sys_exec" {
        if result.starts_with("Comandă refuzată") {
            return "Utilizatorul a refuzat comanda. Răspunde ACUM final în română (fără JSON) și întreabă cum preferă să continue.";
        }
        *did_run_sys_exec = true;
        if result.starts_with("EXIT CODE: 0") {
            return "COMPILAREA A REUȘIT (EXIT CODE: 0)! Răspunde ACUM final în limba română (fără JSON), rezumând ce ai făcut.";
        }
        seen_calls.clear();
        if *build_resets < max_build_resets {
            *build_resets += 1;
            *step = 0; // la finalul buclei devine 1
            if let Some(tx) = event_tx {
                let _ = tx.send(AgentEvent::BuildReset {
                    reset: *build_resets,
                    max_resets: max_build_resets,
                });
            } else {
                println!(
                    "   🔄 [Agent] Compilare eșuată — resetez pașii și cache-ul de apeluri ({}/{}).",
                    build_resets, max_build_resets
                );
            }
        }
        return "COMPILAREA A EȘUAT! Analizează eroarea din STDERR de mai sus, folosește `grep_in_project` / `read_file_lines` ca să verifici codul și corectează cu `replace_in_file`, apoi rulează din nou `sys_exec`.";
    }

    "Continuă cu alt apel JSON (ex: `read_file_lines` ca să citești codul exact) sau oferă răspunsul final în română."
}

fn is_build_command(args: &serde_json::Value) -> bool {
    let Some(cmd) = args.get("command").and_then(|v| v.as_str()) else {
        return false;
    };
    let c = cmd.to_ascii_lowercase();
    c.contains("cargo check")
        || c.contains("cargo build")
        || c.contains("cargo run")
        || c.contains("cargo test")
        || c.contains("gcc ")
        || c.contains("clang ")
        || c.contains("g++ ")
        || c.contains("rustc ")
        || c.contains("make")
        || c.contains("cmake --build")
        || c.contains("msbuild")
}

fn build_scratchpad(
    header: &str,
    history: &[(String, String)],
    keep_full: usize,
) -> String {
    let mut out = String::from(header);
    let split = history.len().saturating_sub(keep_full);

    if split > 0 {
        out.push_str("\n[PAȘI ANTERIORI - REZUMAT]:\n");
        for (short, _) in &history[..split] {
            out.push_str(short);
            out.push('\n');
        }
    }
    for (_, full) in &history[split..] {
        out.push_str(full);
    }
    out
}

fn truncate_for_scratchpad(s: &str, max_chars: usize) -> String {
    if s.chars().count() <= max_chars {
        return s.to_string();
    }
    let head: String = s.chars().take(max_chars / 2).collect();
    let tail: String = s
        .chars()
        .rev()
        .take(max_chars / 2)
        .collect::<String>()
        .chars()
        .rev()
        .collect();
    format!(
        "{}\n... [trunchiat pentru economie de context] ...\n{}",
        head, tail
    )
}

fn compact_args_for_scratchpad(tool: &str, args: &serde_json::Value) -> String {
    if tool == "write_file" {
        let path = args.get("path").and_then(|v| v.as_str()).unwrap_or("?");
        let len = args
            .get("content")
            .and_then(|v| v.as_str())
            .map(|s| s.len())
            .unwrap_or(0);
        return format!(r#"{{"path": "{}", "content": "<{} bytes>"}}"#, path, len);
    }
    args.to_string()
}

/// Rulează bucla de agent (max `MAX_AGENT_STEPS` pași).
/// Returnează `(răspuns_final, fișiere_modificate, a_rulat_sys_exec)`.
pub async fn run_agent_loop<F, Fut>(
    registry: &ToolRegistry,
    ctx: &ToolContext,
    user_question: &str,
    vengine_hints: Option<&str>,
    project_persona: Option<&str>,
    event_tx: Option<&Sender<AgentEvent>>,
    mut ask_llm: F,
) -> Result<(String, Vec<String>, bool), String>
where
    F: FnMut(String, String) -> Fut,
    Fut: Future<Output = Result<String, String>>,
{
    let system_prompt = build_agent_system_prompt(registry, project_persona);
    let mut header = format!("ÎNTREBARE UTILIZATOR:\n{}\n", user_question);

    if let Some(hints) = vengine_hints.filter(|h| !h.trim().is_empty()) {
        if let Some(tx) = event_tx {
            let _ = tx.send(AgentEvent::VEngineHints {
                count: hints.lines().count(),
                preview: hints.to_string(),
            });
        }
        header.push_str(&format!(
            "\n[HARTĂ DIN VENGINE - LOCAȚII PROBABILE ÎN PROIECT]:\n{}\n\
             (Folosește această hartă ca să sari direct la fișierul relevant cu `read_file_lines` sau `grep_in_project`.)\n",
            hints
        ));
    }

    let mut history: Vec<(String, String)> = Vec::new();
    const KEEP_FULL_STEPS: usize = 4;

    let mut did_call_grep = false;
    let mut did_read_file = false;
    let mut seen_calls: HashSet<String> = HashSet::new();
    let mut modified_files: HashSet<String> = HashSet::new();
    let mut did_run_sys_exec = false;
    let mut last_build_ok = false;
    let mut needs_rebuild = false;

    let mut consecutive_duplicates: usize = 0;
    let mut nudge_count: usize = 0;

    let mut step = 1;
    let mut build_resets = 0;
    const MAX_BUILD_RESETS: usize = 5;

    while step <= MAX_AGENT_STEPS {
        let scratchpad = build_scratchpad(&header, &history, KEEP_FULL_STEPS);
        let reply = ask_llm(system_prompt.clone(), scratchpad).await?;

        if let Some(call) = parse_tool_call(&reply) {
            let call_key = format!("{}:{}", call.tool, call.args);
            if call.tool != "sys_exec" && !seen_calls.insert(call_key) {
                consecutive_duplicates += 1;
                if consecutive_duplicates >= 3 {
                    break;
                }
                let msg = format!(
                    "\n[EROARE] Ai apelat DEJA `{}` cu `{}`. NU repeta același apel!\n",
                    call.tool,
                    compact_args_for_scratchpad(&call.tool, &call.args)
                );
                history.push((format!("- Pas {}: duplicat `{}` blocat", step, call.tool), msg));
                step += 1;
                continue;
            }

            consecutive_duplicates = 0;
            nudge_count = 0;
            if call.tool == "grep_in_project" {
                did_call_grep = true;
            }
            if matches!(
                call.tool.as_str(),
                "read_file_lines"
                    | "sys_exec"
                    | "write_file"
                    | "remember_from_history"
                    | "web_search"
            ) {
                did_read_file = true;
            }

            emit_tool_call(event_tx, step, &call.tool, &call.args);
            let result = execute_with_confirmation(registry, ctx, &call.tool, &call.args, event_tx);

            let preview: String = result.lines().take(3).collect::<Vec<_>>().join(" | ");
            let is_error = result.starts_with("EROARE")
                || result.starts_with("Modificare refuzată")
                || result.starts_with("Comandă refuzată")
                || (call.tool == "sys_exec" && !result.starts_with("EXIT CODE: 0"));

            // Actualizare stare build (invalidare la editări, validare doar pe comenzi reale de build)
            if matches!(call.tool.as_str(), "replace_in_file" | "write_file") && !is_error {
                needs_rebuild = true;
                last_build_ok = false;
            } else if call.tool == "sys_exec" && is_build_command(&call.args) {
                let has_compiler_error = result.contains("error[E")
                    || result.contains("error: could not compile");
                if result.starts_with("EXIT CODE: 0") && !has_compiler_error {
                    last_build_ok = true;
                    needs_rebuild = false;
                } else if !result.starts_with("Comandă refuzată") {
                    last_build_ok = false;
                    needs_rebuild = true;
                }
            }

            if let Some(tx) = event_tx {
                let _ = tx.send(AgentEvent::ToolResult {
                    preview: preview.clone(),
                    is_error,
                });
            } else {
                println!("      ↳ {}", preview);
            }

            let next_hint = evaluate_tool_result(
                &call.tool,
                &call.args,
                &result,
                &mut modified_files,
                &mut did_run_sys_exec,
                &mut seen_calls,
                &mut step,
                &mut build_resets,
                MAX_BUILD_RESETS,
                event_tx,
            );

            let max_result_chars = if call.tool == "sys_exec" { 3000 } else { 4500 };
            let compact_args = compact_args_for_scratchpad(&call.tool, &call.args);
            let compact_result = truncate_for_scratchpad(&result, max_result_chars);

            let short_summary = format!("- Pas {}: `{}` -> {}", step, call.tool, preview);
            let full_entry = format!(
                "\n[PASUL {} - AI APELAT `{}`]\nARGS: {}\nREZULTAT:\n{}\n\n{}\n",
                step, call.tool, compact_args, compact_result, next_hint
            );
            history.push((short_summary, full_entry));
        } else if did_call_grep && !did_read_file && step < MAX_AGENT_STEPS {
            let msg = "\nAi găsit rezultate cu grep, dar NU ai citit încă fișierul! Apelează ACUM `read_file_lines`.\n".to_string();
            history.push(("- Nudge: citește fișierul găsit cu grep".to_string(), msg));
        } else if needs_rebuild && !last_build_ok && nudge_count < 5 && step < MAX_AGENT_STEPS {
            nudge_count += 1;
            let msg = "\nSTOP — încă NU ai verificat că proiectul se compilează fără erori după ultimele modificări!\n\
                 Apelează ACUM `sys_exec` cu o comandă de build (ex: `cargo check` sau `cargo build`) răspunzând STRICT cu JSON: \
                 {\"tool\": \"sys_exec\", \"args\": {\"command\": \"cargo check\"}}\n".to_string();
            history.push(("- Nudge: verifică compilarea cu cargo check".to_string(), msg));
        } else if nudge_count < 3
            && step < MAX_AGENT_STEPS
            && (reply.contains("Voi începe")
                || reply.contains("Voi modifica")
                || reply.contains("Plan de acțiune")
                || reply.contains("Mai întâi, voi"))
        {
            nudge_count += 1;
            let msg = "\nNu descrie ce urmează să faci — execută ACUM pasul următor răspunzând STRICT cu un obiect JSON `{\"tool\": ..., \"args\": {...}}`.\n".to_string();
            history.push(("- Nudge: execută pasul cu JSON".to_string(), msg));
        } else {
            return Ok((reply, modified_files.into_iter().collect(), did_run_sys_exec));
        }

        step += 1;
    }

    let mut final_scratchpad = build_scratchpad(&header, &history, KEEP_FULL_STEPS);
    final_scratchpad.push_str(
        "\nSTOP. Nu mai apela nicio unealtă (NU mai răspunde cu JSON). \
         Scrie ACUM răspunsul final pentru utilizator în limba română, strict pe baza codului citit mai sus.\n",
    );
    let final_instruction = project_persona
        .filter(|s| !s.trim().is_empty())
        .map(|persona| format!("{persona}\nRăspunde EXCLUSIV în limba română, concis, strict pe baza codului citit în pașii anteriori. NU returna JSON."))
        .unwrap_or_else(|| "Ești un inginer senior de software. Răspunde EXCLUSIV în limba română, concis, strict pe baza codului citit în pașii anteriori. NU returna JSON.".to_string());
    let final_reply = ask_llm(final_instruction, final_scratchpad).await?;

    Ok((final_reply, modified_files.into_iter().collect(), did_run_sys_exec))
}




#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn agent_prompt_uses_persona_without_losing_tools_or_rules() {
        let registry = ToolRegistry::default_registry();
        let default = build_agent_system_prompt(&registry, None);
        assert!(default.starts_with("Ești un inginer senior"));
        assert_eq!(build_agent_system_prompt(&registry, Some(" \n")), default);

        let prompt = build_agent_system_prompt(&registry, Some("Ești traducător."));
        assert!(prompt.starts_with("Ești traducător.\n"));
        assert!(prompt.contains("{\"tool\": \"nume_unealta\", \"args\": {...}}"));
        assert!(prompt.contains(&registry.prompt_catalog()));
    }
}




