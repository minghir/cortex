use super::{Tool, ToolContext};
use crate::agent::AgentEvent;
use serde_json::Value;
use std::io::{BufRead, BufReader};
use std::process::{Command, Stdio};

pub struct SysExecTool;

impl Tool for SysExecTool {
    fn name(&self) -> &'static str {
        "sys_exec"
    }

    fn description(&self) -> &'static str {
        "Rulează o comandă shell în directorul proiectului (ex: `wsl make`, `dir`, `git status`, `cargo check`). \
         Orice comandă este afișată utilizatorului pentru aprobare [y/N] înainte de execuție. \
         Returnează exit code, stdout și stderr."
    }

    fn parameters_schema(&self) -> &'static str {
        r#"{"command": "string"}"#
    }

    fn execute(&self, ctx: &ToolContext, args: &Value) -> Result<String, String> {
        let cmd_str = args
            .get("command")
            .and_then(|v| v.as_str())
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .ok_or_else(|| "Parametrul 'command' lipsește.".to_string())?;

        let mut child = if cfg!(target_os = "windows") {
            Command::new("cmd")
                .args(["/C", cmd_str])
                .current_dir(&ctx.root_path)
                .stdout(Stdio::piped())
                .stderr(Stdio::piped())
                .spawn()
        } else {
            Command::new("sh")
                .args(["-c", cmd_str])
                .current_dir(&ctx.root_path)
                .stdout(Stdio::piped())
                .stderr(Stdio::piped())
                .spawn()
        }
        .map_err(|e| format!("Nu pot porni comanda '{}': {}", cmd_str, e))?;

        let mut stdout_buf = String::new();
        let mut stderr_buf = String::new();

        let stdout_handle = child.stdout.take().map(|out| {
            let tx = ctx.event_tx.clone();
            std::thread::spawn(move || {
                let mut collected = String::new();
                for line in BufReader::new(out).lines().flatten() {
                    if let Some(ref tx) = tx {
                        let _ = tx.send(AgentEvent::ExecOutput {
                            line: line.clone(),
                            is_stderr: false,
                        });
                    }
                    collected.push_str(&line);
                    collected.push('\n');
                }
                collected
            })
        });

        let stderr_handle = child.stderr.take().map(|err| {
            let tx = ctx.event_tx.clone();
            std::thread::spawn(move || {
                let mut collected = String::new();
                for line in BufReader::new(err).lines().flatten() {
                    if let Some(ref tx) = tx {
                        let _ = tx.send(AgentEvent::ExecOutput {
                            line: line.clone(),
                            is_stderr: true,
                        });
                    }
                    collected.push_str(&line);
                    collected.push('\n');
                }
                collected
            })
        });

        if let Some(h) = stdout_handle {
            stdout_buf = h.join().unwrap_or_default();
        }
        if let Some(h) = stderr_handle {
            stderr_buf = h.join().unwrap_or_default();
        }

        let status = child
            .wait()
            .map_err(|e| format!("Eroare la așteptarea comenzii '{}': {}", cmd_str, e))?;
        let code = status.code().unwrap_or(-1);

        let mut combined = format!("EXIT CODE: {}\n", code);
        if !stdout_buf.trim().is_empty() {
            combined.push_str(&format!(
                "STDOUT:\n{}\n",
                stdout_buf.chars().take(2000).collect::<String>()
            ));
        }
        if !stderr_buf.trim().is_empty() {
            combined.push_str(&format!(
                "STDERR:\n{}\n",
                stderr_buf.chars().take(3000).collect::<String>()
            ));
        }

        Ok(combined)
    }
}
