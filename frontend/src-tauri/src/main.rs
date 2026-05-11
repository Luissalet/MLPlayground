// Prevents additional console window on Windows in release.
#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

use std::process::Stdio;
use std::sync::Arc;
use std::time::Duration;

use once_cell::sync::OnceCell;
use serde::{Deserialize, Serialize};
use tauri::{AppHandle, Manager, State};
use tokio::io::{AsyncBufReadExt, BufReader};
use tokio::process::{Child, Command};
use tokio::sync::Mutex;

// ─── Sidecar state ────────────────────────────────────────────────────────────

/// Shared runtime state holding the child process and its announced port.
pub struct SidecarState {
    pub port: Mutex<Option<u16>>,
    pub child: Mutex<Option<Child>>,
    pub http: reqwest::Client,
}

impl Default for SidecarState {
    fn default() -> Self {
        Self {
            port: Mutex::new(None),
            child: Mutex::new(None),
            http: reqwest::Client::builder()
                .timeout(Duration::from_secs(600))
                .build()
                .expect("failed to build http client"),
        }
    }
}

// A one-shot cell so we only spawn the sidecar once, even if setup is called twice.
static SIDECAR_READY: OnceCell<()> = OnceCell::new();

// ─── Commands ─────────────────────────────────────────────────────────────────

#[derive(Serialize, Deserialize, Debug, Clone)]
pub struct SidecarStatus {
    pub ready: bool,
    pub port: Option<u16>,
}

#[tauri::command]
async fn sidecar_status(state: State<'_, Arc<SidecarState>>) -> Result<SidecarStatus, String> {
    let port = *state.port.lock().await;
    Ok(SidecarStatus {
        ready: port.is_some(),
        port,
    })
}

#[derive(Serialize, Deserialize, Debug)]
pub struct ProxyRequest {
    pub method: String,
    pub path: String,
    #[serde(default)]
    pub query: Option<String>,
    #[serde(default)]
    pub body: Option<serde_json::Value>,
}

#[derive(Serialize, Deserialize, Debug)]
pub struct ProxyResponse {
    pub status: u16,
    pub body: serde_json::Value,
}

/// Thin JSON passthrough to the Python sidecar. Kept here so the frontend
/// doesn't need to know the ephemeral port.
#[tauri::command]
async fn api_call(
    state: State<'_, Arc<SidecarState>>,
    req: ProxyRequest,
) -> Result<ProxyResponse, String> {
    let port = {
        let guard = state.port.lock().await;
        guard.ok_or_else(|| "Sidecar not ready".to_string())?
    };

    let mut url = format!("http://127.0.0.1:{}{}", port, req.path);
    if let Some(q) = &req.query {
        if !q.is_empty() {
            url.push('?');
            url.push_str(q);
        }
    }

    let method = reqwest::Method::from_bytes(req.method.as_bytes())
        .map_err(|e| format!("Invalid method: {e}"))?;

    let mut builder = state.http.request(method, &url);
    if let Some(body) = req.body {
        builder = builder.json(&body);
    }

    let resp = builder.send().await.map_err(|e| e.to_string())?;
    let status = resp.status().as_u16();
    let text = resp.text().await.map_err(|e| e.to_string())?;
    let body: serde_json::Value = serde_json::from_str(&text)
        .unwrap_or_else(|_| serde_json::Value::String(text));
    Ok(ProxyResponse { status, body })
}

// ─── Sidecar lifecycle ────────────────────────────────────────────────────────

/// Resolve the path to the bundled Python sidecar binary.
/// In dev, falls back to `python backend/main.py` from the workspace root.
fn sidecar_command(app: &AppHandle) -> Command {
    #[cfg(debug_assertions)]
    {
        // In dev, run the Python source directly from the workspace.
        // Assumes `python` (3.11) is on PATH and backend/ dependencies installed.
        let mut cmd = Command::new("python");
        cmd.arg("-u"); // unbuffered stdout so the port line is seen immediately
        cmd.arg("../../backend/main.py");
        cmd
    }
    #[cfg(not(debug_assertions))]
    {
        // In release, the binary is bundled as an `externalBin` at the app root.
        let resource_dir = app
            .path()
            .resource_dir()
            .expect("no resource dir");
        let exe = if cfg!(windows) {
            resource_dir.join("binaries/ml-playground-sidecar.exe")
        } else {
            resource_dir.join("binaries/ml-playground-sidecar")
        };
        Command::new(exe)
    }
}

async fn spawn_sidecar(app: AppHandle, state: Arc<SidecarState>) -> anyhow::Result<()> {
    let mut cmd = sidecar_command(&app);
    cmd.stdout(Stdio::piped());
    cmd.stderr(Stdio::piped());
    cmd.kill_on_drop(true);

    let mut child = cmd.spawn()?;
    let stdout = child.stdout.take().expect("no stdout");
    let stderr = child.stderr.take().expect("no stderr");

    // Store the child so we can kill it on shutdown.
    {
        let mut guard = state.child.lock().await;
        *guard = Some(child);
    }

    // Read stdout looking for the ML_PLAYGROUND_PORT=XXXX line.
    let state_clone = state.clone();
    let app_clone = app.clone();
    tokio::spawn(async move {
        let mut reader = BufReader::new(stdout).lines();
        while let Ok(Some(line)) = reader.next_line().await {
            log::info!("[sidecar stdout] {line}");
            if let Some(rest) = line.strip_prefix("ML_PLAYGROUND_PORT=") {
                if let Ok(port) = rest.trim().parse::<u16>() {
                    log::info!("Sidecar announced port {port}");
                    *state_clone.port.lock().await = Some(port);
                    // Emit an event so the frontend can react.
                    let _ = app_clone.emit("sidecar-ready", port);
                }
            }
        }
    });

    // Pipe stderr to logs for visibility.
    tokio::spawn(async move {
        let mut reader = BufReader::new(stderr).lines();
        while let Ok(Some(line)) = reader.next_line().await {
            log::warn!("[sidecar stderr] {line}");
        }
    });

    Ok(())
}

// ─── Entry point ──────────────────────────────────────────────────────────────

fn main() {
    env_logger::Builder::from_env(env_logger::Env::default().default_filter_or("info")).init();

    let state = Arc::new(SidecarState::default());

    tauri::Builder::default()
        .plugin(tauri_plugin_shell::init())
        .plugin(tauri_plugin_dialog::init())
        .plugin(tauri_plugin_fs::init())
        .manage(state.clone())
        .setup(move |app| {
            if SIDECAR_READY.set(()).is_ok() {
                let handle = app.handle().clone();
                let state_for_spawn = state.clone();
                tauri::async_runtime::spawn(async move {
                    if let Err(e) = spawn_sidecar(handle, state_for_spawn).await {
                        log::error!("Failed to spawn sidecar: {e}");
                    }
                });
            }
            Ok(())
        })
        .invoke_handler(tauri::generate_handler![sidecar_status, api_call])
        .on_window_event(|window, event| {
            if let tauri::WindowEvent::Destroyed = event {
                // Kill the sidecar when the main window closes.
                let state = window.state::<Arc<SidecarState>>().inner().clone();
                tauri::async_runtime::block_on(async move {
                    if let Some(mut child) = state.child.lock().await.take() {
                        let _ = child.kill().await;
                    }
                });
            }
        })
        .run(tauri::generate_context!())
        .expect("error while running tauri application");
}
