use serde::Serialize;
use serde_json::{json, Value};
use std::fs;
use std::io::{BufRead, BufReader, Read};
use std::collections::{HashMap, HashSet};
use std::ffi::OsString;
use std::os::unix::process::CommandExt;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, SystemTime, UNIX_EPOCH};
use tauri::{AppHandle, Emitter, Manager};

#[derive(Debug, Serialize, Clone)]
struct BackendEvent {
  job_id: String,
  event: Value,
}

fn emit_backend_event(app: &AppHandle, job_id: &str, event: Value) {
  let payload = BackendEvent {
    job_id: job_id.to_string(),
    event,
  };
  if let Err(error) = app.emit("passaggio://backend-event", payload) {
    eprintln!("Failed to emit backend event: {error}");
  }
}

/// Running jobs: job id -> CLI process id (also its process group id).
fn running_jobs() -> &'static Mutex<HashMap<String, u32>> {
  static JOBS: OnceLock<Mutex<HashMap<String, u32>>> = OnceLock::new();
  JOBS.get_or_init(|| Mutex::new(HashMap::new()))
}

fn cancelled_jobs() -> &'static Mutex<HashSet<String>> {
  static CANCELLED: OnceLock<Mutex<HashSet<String>>> = OnceLock::new();
  CANCELLED.get_or_init(|| Mutex::new(HashSet::new()))
}

fn send_signal(signal: &str, target: &str) {
  let _ = Command::new("/bin/kill").arg(signal).arg(target).status();
}

/// Stop a running job. The CLI gets SIGTERM (it stops its own worker processes and reports
/// "cancelled"); anything left in its process group gets SIGKILL a few seconds later.
/// The job folder is removed when the CLI has exited.
#[tauri::command]
fn cancel_job(job_id: String) -> Result<bool, String> {
  let pid = running_jobs().lock().map_err(|e| e.to_string())?.get(&job_id).copied();
  let Some(pid) = pid else {
    return Ok(false);
  };
  cancelled_jobs().lock().map_err(|e| e.to_string())?.insert(job_id);
  send_signal("-TERM", &pid.to_string());
  std::thread::spawn(move || {
    std::thread::sleep(Duration::from_secs(4));
    send_signal("-KILL", &format!("-{pid}"));
  });
  Ok(true)
}

// ---------------------------------------------------------------- MIDI keyboard input
// The macOS WebView has no Web MIDI, so the app reads the port here (midir/CoreMIDI) and sends
// each message's raw bytes to the page as "passaggio://midi" ({bytes}).

#[derive(Debug, Serialize, Clone)]
struct MidiInputDevice {
  id: String,
  name: String,
}

#[derive(Debug, Serialize, Clone)]
struct MidiBytes {
  bytes: Vec<u8>,
}

fn midi_connection() -> &'static Mutex<Option<midir::MidiInputConnection<()>>> {
  static CONNECTION: OnceLock<Mutex<Option<midir::MidiInputConnection<()>>>> = OnceLock::new();
  CONNECTION.get_or_init(|| Mutex::new(None))
}

#[tauri::command]
fn midi_list_inputs() -> Result<Vec<MidiInputDevice>, String> {
  let input = midir::MidiInput::new("Passaggio").map_err(|e| e.to_string())?;
  Ok(
    input
      .ports()
      .iter()
      .map(|port| MidiInputDevice {
        id: port.id(),
        name: input.port_name(port).unwrap_or_else(|_| port.id()),
      })
      .collect(),
  )
}

#[tauri::command]
fn midi_connect(app: AppHandle, id: String) -> Result<(), String> {
  let mut slot = midi_connection().lock().map_err(|e| e.to_string())?;
  if let Some(old) = slot.take() {
    old.close();
  }
  let mut input = midir::MidiInput::new("Passaggio").map_err(|e| e.to_string())?;
  input.ignore(midir::Ignore::All);
  let port = input
    .find_port_by_id(&id)
    .ok_or_else(|| "That MIDI input is not connected.".to_string())?;
  let connection = input
    .connect(
      &port,
      "passaggio-in",
      move |_stamp, message, _| {
        let _ = app.emit("passaggio://midi", MidiBytes { bytes: message.to_vec() });
      },
      (),
    )
    .map_err(|e| e.to_string())?;
  *slot = Some(connection);
  Ok(())
}

#[tauri::command]
fn midi_disconnect() -> Result<(), String> {
  if let Some(connection) = midi_connection().lock().map_err(|e| e.to_string())?.take() {
    connection.close();
  }
  Ok(())
}

fn safe_file_name(file_name: &str) -> String {
  Path::new(file_name)
    .file_name()
    .and_then(|name| name.to_str())
    .filter(|name| !name.is_empty())
    .unwrap_or("input.audio")
    .to_string()
}

fn bundled_sidecar(app: &AppHandle, project_root: &Path) -> Option<std::path::PathBuf> {
  let candidates = [
    project_root.join("dist/passaggio-backend/passaggio-backend"),
    project_root.join(
      "src-tauri/binaries/passaggio-backend-aarch64-apple-darwin/passaggio-backend",
    ),
    app.path()
      .resource_dir()
      .ok()?
      .join("_up_/dist/passaggio-backend/passaggio-backend"),
  ];
  candidates.into_iter().find(|candidate| candidate.is_file())
}

#[tauri::command]
fn start_python_job(
  app: AppHandle,
  kind: String,
  mode: Option<String>,
  file_name: String,
  file_bytes: Vec<u8>,
  beat_grid: Option<bool>,
) -> Result<String, String> {
  spawn_job(app, kind, mode, Some((file_name, &file_bytes)), None, Vec::new(), beat_grid)
}

fn header(request: &tauri::ipc::Request<'_>, name: &str) -> Option<String> {
  request
    .headers()
    .get(name)
    .and_then(|value| value.to_str().ok())
    .map(|value| value.chars().filter(|c| c.is_ascii_alphanumeric() || *c == '-').take(16).collect())
}

/// Same jobs as start_python_job, but the file arrives as a raw binary body (videos are too
/// large for a JSON number array). Headers: x-kind, x-file-ext, optional x-mode and x-beat-grid.
#[tauri::command]
fn start_raw_job(app: AppHandle, request: tauri::ipc::Request<'_>) -> Result<String, String> {
  let tauri::ipc::InvokeBody::Raw(bytes) = request.body() else {
    return Err("Expected the file as raw bytes.".to_string());
  };
  let kind = header(&request, "x-kind").unwrap_or_default();
  let ext = header(&request, "x-file-ext").filter(|e| !e.is_empty()).unwrap_or_else(|| "mp4".to_string());
  let mode = header(&request, "x-mode");
  let beat_grid = header(&request, "x-beat-grid").map(|value| value == "true");
  spawn_job(app, kind, mode, Some((format!("input.{ext}"), bytes)), None, Vec::new(), beat_grid)
}

/// Studio version from an earlier separation in this app: reuse its upload and stems.
/// Both paths must be inside the app's own job folder.
#[tauri::command]
fn start_studio_from_stems(
  app: AppHandle,
  source_path: String,
  stems_dir: String,
  start: Option<f64>,
  duration: Option<f64>,
) -> Result<String, String> {
  let root = fs::canonicalize(std::env::temp_dir().join("passaggio"))
    .map_err(|error| format!("No earlier separation found: {error}"))?;
  let inside = |path: &str| {
    fs::canonicalize(path).ok().filter(|resolved| resolved.starts_with(&root))
  };
  let source = inside(&source_path).ok_or("That separation is not available any more. Upload the file again.")?;
  let stems = inside(&stems_dir).ok_or("That separation is not available any more. Upload the file again.")?;
  let mut extra: Vec<OsString> = vec!["--stems-dir".into(), stems.into_os_string()];
  if let Some(start) = start {
    extra.push("--start".into());
    extra.push(format!("{start:.3}").into());
  }
  if let Some(duration) = duration {
    extra.push("--duration".into());
    extra.push(format!("{duration:.3}").into());
  }
  spawn_job(app, "studio".to_string(), None, None, Some(source), extra, None)
}

/// Play an earlier studio version again with other sounds per track (`sounds` is JSON
/// {"<track index>": sound}). The job folder must be one of this app's own.
#[tauri::command]
fn start_studio_rerender(app: AppHandle, job_dir: String, sounds: String) -> Result<String, String> {
  let root = fs::canonicalize(std::env::temp_dir().join("passaggio"))
    .map_err(|error| format!("No earlier studio version found: {error}"))?;
  let dir = fs::canonicalize(&job_dir)
    .ok()
    .filter(|resolved| resolved.starts_with(&root))
    .ok_or("That studio version is not available any more. Make it again.")?;
  serde_json::from_str::<Value>(&sounds).map_err(|_| "Sounds must be a JSON object.".to_string())?;
  let extra: Vec<OsString> = vec!["--job-dir".into(), dir.into_os_string(), "--sounds".into(), sounds.into()];
  spawn_job(app, "studio-rerender".to_string(), None, None, None, extra, None)
}

/// List the VST3 / Audio Unit instruments installed on this Mac (backend/pipeline.py list_instruments).
#[tauri::command]
fn start_list_instruments(app: AppHandle) -> Result<String, String> {
  spawn_job(app, "instruments".to_string(), None, None, None, Vec::new(), None)
}

#[derive(Debug, serde::Deserialize)]
struct RenderPart {
  midi: Vec<u8>,
  label: String,
  instrument: Value,
}

/// Play MIDI parts through the user's own instruments and mix them to one WAV
/// (backend/pipeline.py render_instruments). Each part brings its own MIDI bytes.
#[tauri::command]
fn start_instrument_render(app: AppHandle, parts: Vec<RenderPart>) -> Result<String, String> {
  if parts.is_empty() {
    return Err("Choose an instrument for at least one track.".to_string());
  }
  let staging = std::env::temp_dir()
    .join("passaggio")
    .join(format!("render-parts-{}", SystemTime::now().duration_since(UNIX_EPOCH).map_err(|e| e.to_string())?.as_nanos()));
  fs::create_dir_all(&staging).map_err(|error| format!("Could not prepare the parts: {error}"))?;
  let mut listed = Vec::new();
  for (index, part) in parts.iter().enumerate() {
    let name = format!("part{}.mid", index + 1);
    fs::write(staging.join(&name), &part.midi).map_err(|error| format!("Could not write a part: {error}"))?;
    listed.push(json!({"midiPath": name, "label": part.label, "instrument": part.instrument}));
  }
  let parts_file = staging.join("parts.json");
  fs::write(&parts_file, Value::Array(listed).to_string()).map_err(|error| format!("Could not write the parts: {error}"))?;
  spawn_job(app, "instrument-render".to_string(), None, None, None, vec!["--parts".into(), parts_file.into_os_string()], None)
}

/// Download and unpack the studio sample pack (backend/pipeline.py install_studio_samples).
#[tauri::command]
fn start_install_samples(app: AppHandle) -> Result<String, String> {
  spawn_job(app, "install-samples".to_string(), None, None, None, Vec::new(), None)
}

fn spawn_job(
  app: AppHandle,
  kind: String,
  mode: Option<String>,
  file: Option<(String, &[u8])>,
  input_path: Option<PathBuf>,
  extra_args: Vec<OsString>,
  beat_grid: Option<bool>,
) -> Result<String, String> {
  // "studio" is the fancam -> studio version demo (backend/pipeline.py studio()).
  if !matches!(
    kind.as_str(),
    "transcribe" | "separate" | "studio" | "studio-rerender" | "install-samples" | "instruments" | "instrument-render"
  ) {
    return Err(format!("Unsupported backend job: {kind}"));
  }

  let mode = if kind == "transcribe" {
    let value = mode.ok_or_else(|| "A transcription mode is required.".to_string())?;
    match value.as_str() {
      "piano" | "bass" | "drums" | "general" => Some(value),
      _ => return Err(format!("Unsupported transcription mode: {value}")),
    }
  } else {
    None
  };

  let project_root = std::env::current_dir()
    .map_err(|error| format!("Could not locate the project directory: {error}"))?;
  let python = project_root.join(".venv-backend/bin/python");
  let cli = project_root.join("backend/cli.py");
  let sidecar = bundled_sidecar(&app, &project_root);
  if sidecar.is_none() && (!cfg!(debug_assertions) || !python.is_file() || !cli.is_file()) {
    return Err(format!(
      "Passaggio sidecar not found. Expected sidecar under {}/dist/passaggio-backend.",
      project_root.display()
    ));
  }

  let nonce = SystemTime::now()
    .duration_since(UNIX_EPOCH)
    .map_err(|error| format!("Could not create job id: {error}"))?
    .as_nanos();
  let job_id = format!("desktop-{nonce}");
  let job_dir = std::env::temp_dir().join("passaggio").join(&job_id);
  let output_dir = job_dir.join("outputs");
  fs::create_dir_all(&output_dir)
    .map_err(|error| format!("Could not create job directory: {error}"))?;
  let input_path = match file {
    Some((file_name, bytes)) => {
      let path = job_dir.join(safe_file_name(&file_name));
      fs::write(&path, bytes).map_err(|error| format!("Could not write the selected file: {error}"))?;
      Some(path)
    }
    None => input_path,
  };

  let mut command = if let Some(sidecar) = sidecar {
    let mut command = Command::new(sidecar);
    command.arg(&kind);
    if let Ok(resource_dir) = app.path().resource_dir() {
      command.env("PASSAGGIO_RESOURCE_DIR", resource_dir);
    }
    command
  } else {
    let mut command = Command::new(&python);
    command.arg(&cli).arg(&kind);
    command
  };
  command
    .current_dir(&project_root)
    // Own process group, so a cancel can reach everything the CLI started.
    .process_group(0)
    .env("PYTHONUNBUFFERED", "1")
    .stdout(Stdio::piped())
    .stderr(Stdio::piped());
  if kind == "instrument-render" {
    command.arg("--output-dir").arg(&output_dir);
  } else if !matches!(kind.as_str(), "install-samples" | "studio-rerender" | "instruments") {
    let input_path = input_path.ok_or("This job needs an input file.")?;
    command.arg("--input").arg(&input_path).arg("--output-dir").arg(&output_dir);
  }
  command.args(&extra_args);

  if let Some(mode) = mode {
    command.arg("--mode").arg(mode);
    // Beat tracking writes the song's tempo map into the MIDI (note times are unchanged).
    if beat_grid.unwrap_or(false) {
      command.arg("--beat-grid");
    }
  }

  let mut child = command
    .spawn()
    .map_err(|error| format!("Could not start Passaggio CLI: {error}"))?;
  let stdout = child
    .stdout
    .take()
    .ok_or_else(|| "Passaggio CLI stdout was not available.".to_string())?;
  let stderr = child.stderr.take();
  let app_for_job = app.clone();
  let job_id_for_job = job_id.clone();
  if let Ok(mut jobs) = running_jobs().lock() {
    jobs.insert(job_id.clone(), child.id());
  }

  std::thread::spawn(move || {
    if let Some(stderr) = stderr {
      std::thread::spawn(move || {
        let mut text = String::new();
        let mut reader = BufReader::new(stderr);
        if reader.read_to_string(&mut text).is_ok() && !text.trim().is_empty() {
          eprintln!("Passaggio CLI stderr:\n{text}");
        }
      });
    }

    let mut saw_terminal_event = false;
    for line in BufReader::new(stdout).lines() {
      match line {
        Ok(line) if line.trim().is_empty() => continue,
        Ok(line) => match serde_json::from_str::<Value>(&line) {
          Ok(event) => {
            if matches!(event.get("type").and_then(Value::as_str), Some("completed" | "error" | "cancelled")) {
              saw_terminal_event = true;
            }
            emit_backend_event(&app_for_job, &job_id_for_job, event);
          }
          Err(error) => eprintln!("Ignoring non-JSON CLI stdout: {error}: {line}"),
        },
        Err(error) => eprintln!("Could not read Passaggio CLI stdout: {error}"),
      }
    }

    let waited = child.wait();
    if let Ok(mut jobs) = running_jobs().lock() {
      jobs.remove(&job_id_for_job);
    }
    let was_cancelled = cancelled_jobs()
      .lock()
      .map(|mut cancelled| cancelled.remove(&job_id_for_job))
      .unwrap_or(false);
    if was_cancelled {
      let _ = fs::remove_dir_all(&job_dir);
      if !saw_terminal_event {
        emit_backend_event(&app_for_job, &job_id_for_job, json!({"type": "cancelled"}));
      }
      return;
    }
    match waited {
      Ok(status) if !status.success() && !saw_terminal_event => emit_backend_event(
        &app_for_job,
        &job_id_for_job,
        json!({"type": "error", "error": format!("Passaggio CLI exited with {status}")}),
      ),
      Err(error) => emit_backend_event(
        &app_for_job,
        &job_id_for_job,
        json!({"type": "error", "error": format!("Could not wait for Passaggio CLI: {error}")}),
      ),
      _ => {}
    }
  });

  Ok(job_id)
}

#[cfg_attr(mobile, tauri::mobile_entry_point)]
pub fn run() {
  tauri::Builder::default()
    .invoke_handler(tauri::generate_handler![
      start_python_job,
      start_raw_job,
      start_studio_from_stems,
      start_studio_rerender,
      start_install_samples,
      cancel_job,
      start_list_instruments,
      start_instrument_render,
      midi_list_inputs,
      midi_connect,
      midi_disconnect
    ])
    .setup(|app| {
      if cfg!(debug_assertions) {
        app.handle().plugin(
          tauri_plugin_log::Builder::default()
            .level(log::LevelFilter::Info)
            .build(),
        )?;
      }
      Ok(())
    })
    .run(tauri::generate_context!())
    .expect("error while running tauri application");
}

#[cfg(test)]
mod midi_tests {
  /// Needs a virtual MIDI source named "Passaggio Test Keyboard" that plays a phrase once the
  /// file in PASSAGGIO_MIDI_GO exists (eval/tools/virtual_midi_keyboard.py). Run with
  /// `cargo test -- --ignored midi_reads_virtual_keyboard`.
  #[test]
  #[ignore]
  fn midi_reads_virtual_keyboard() {
    let devices = super::midi_list_inputs().expect("list inputs");
    let device = devices
      .iter()
      .find(|device| device.name.contains("Passaggio Test Keyboard"))
      .expect("virtual keyboard listed");
    let mut input = midir::MidiInput::new("Passaggio test").unwrap();
    input.ignore(midir::Ignore::All);
    let port = input.find_port_by_id(&device.id).expect("port by id");
    let (tx, rx) = std::sync::mpsc::channel::<Vec<u8>>();
    let _connection = input
      .connect(&port, "passaggio-test", move |_, message, _| { let _ = tx.send(message.to_vec()); }, ())
      .expect("connect");
    std::thread::sleep(std::time::Duration::from_millis(500));
    std::fs::write(std::env::var("PASSAGGIO_MIDI_GO").expect("PASSAGGIO_MIDI_GO"), b"go").unwrap();
    let mut got = Vec::new();
    while let Ok(message) = rx.recv_timeout(std::time::Duration::from_secs(4)) {
      got.push(message);
    }
    assert_eq!(
      got,
      vec![
        vec![0x90, 60, 100], vec![0x80, 60, 0], vec![0x90, 64, 60], vec![0xB0, 64, 127],
        vec![0x80, 64, 0], vec![0xB0, 64, 0], vec![0x90, 67, 120], vec![0x90, 67, 0],
      ]
    );
  }
}
