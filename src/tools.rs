//! Agentic tool runtime: models with tool-calling support can execute
//! Python/bash, SAVE their own tools into data/py-tools/ and data/bash-tools/,
//! and reuse them across turns. Gated by `[tools] enabled` in config.toml —
//! this executes model-generated code locally, on purpose.
//!
//! Ported from rusty-streamer's streamer-server. Tool-call *parsing* is not
//! ported: llama-server's --jinja templates parse the model's native format
//! and hand us OpenAI-shaped `tool_calls`, so this module only declares and
//! executes tools.

use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

use crate::fs_tools::FsTools;

pub struct ToolRuntime {
    pub py_dir: PathBuf,
    pub bash_dir: PathBuf,
    /// Confinement for the tools that execute code. See Sandbox.
    sandbox: Sandbox,
    /// Resolved bash executable. On Windows a bare "bash" usually hits
    /// System32's WSL relay, which fails without a distro — prefer Git Bash.
    bash_exe: PathBuf,
    /// The filesystem half of the suite. Runs in-process, so it is confined by
    /// path resolution rather than by the sandbox above — see `fs_tools`.
    fs: FsTools,
    /// `[tools] script_tools`: declare run_python/save_tool/run_tool. Off by
    /// default — a model offered a scripting escape hatch writes a script for
    /// work a built-in already does, and the script has none of the built-ins'
    /// checks (workspace confinement, atomic verified writes, uniqueness).
    scripts: bool,
}

/// Tool names the runtime knows. Shared with the serving layer, which uses
/// them to decide whether a truncated or malformed turn was *trying* to call
/// something (`looks_like_tool_attempt`).
///
/// `write_file` and `edit_file` write inside the selected workspace, and
/// nowhere else: `fs_tools::resolve` refuses any path that leaves it, so the
/// blast radius is the repo the user picked. `save_tool` also writes, but only
/// into the runtime's own tool directories, which `sanitize()` confines to a
/// bare filename.
pub const TOOL_NAMES: [&str; 15] = [
    "run_bash",
    "run_python",
    "save_tool",
    "run_tool",
    "rag_search",
    "read_file",
    "outline_file",
    "write_file",
    "edit_file",
    "regex_replace",
    "move_file",
    "delete_file",
    "list_dir",
    "glob_files",
    "grep_files",
];

/// Tools handled in-process by `fs_tools` rather than by spawning anything:
/// the full create/read/update/delete set plus search.
const FS_TOOL_NAMES: [&str; 10] = [
    "read_file",
    "outline_file",
    "write_file",
    "edit_file",
    "regex_replace",
    "move_file",
    "delete_file",
    "list_dir",
    "glob_files",
    "grep_files",
];

/// Tools that let the model write and run its own code. Declared only with
/// `[tools] script_tools = true`.
const SCRIPT_TOOL_NAMES: [&str; 3] = ["run_python", "save_tool", "run_tool"];

pub fn is_script_tool(name: &str) -> bool {
    SCRIPT_TOOL_NAMES.contains(&name)
}

/// Whether a tool belongs to the filesystem set — the set the small hardware
/// tiers declare (and the only set they may execute).
pub fn is_fs_tool(name: &str) -> bool {
    FS_TOOL_NAMES.contains(&name)
}

const TIMEOUT_SECS: u64 = 60;
const MAX_OUTPUT: usize = 8192;

/// Outcome of one tool call: `output` goes to the model, `ok`/`status` let
/// the caller assert success vs failure (UI status chips, [FAILED] framing).
pub struct ToolResult {
    pub ok: bool,
    /// Compact machine-readable status: "ok", "exit N", "timeout", "error".
    pub status: String,
    pub output: String,
}

impl ToolResult {
    pub fn ok(output: String) -> Self {
        Self { ok: true, status: "ok".into(), output }
    }
    pub fn err(output: String) -> Self {
        Self { ok: false, status: "error".into(), output }
    }
}

/// On Windows "python3" is the dead Microsoft Store alias; on Linux it is the
/// name that reliably exists.
fn python_exe() -> &'static str {
    if cfg!(windows) { "python" } else { "python3" }
}

fn resolve_bash(config_override: &str) -> PathBuf {
    if !config_override.is_empty() {
        return PathBuf::from(config_override);
    }
    if let Ok(p) = std::env::var("RUSTY_LLAMA_BASH") {
        if !p.is_empty() {
            return PathBuf::from(p);
        }
    }
    #[cfg(windows)]
    for cand in [
        r"C:\Program Files\Git\bin\bash.exe",
        r"C:\Program Files\Git\usr\bin\bash.exe",
        r"C:\Program Files (x86)\Git\bin\bash.exe",
    ] {
        if std::path::Path::new(cand).exists() {
            return PathBuf::from(cand);
        }
    }
    PathBuf::from("bash")
}

/// How shell-executing tools are confined.
///
/// The workspace boundary is enforced by the kernel or it does not exist: a
/// command filter cannot bound `run_bash`, because `python -c` walks straight
/// past anything that greps for `rm`. Where no sandbox exists (Windows), the
/// shell tools run unconfined by explicit choice, and the boot log says so —
/// a boundary that silently is not one is worse than a known-absent one,
/// because you stop watching for it.
enum Sandbox {
    /// bubblewrap: the workspace and tool dirs are the only project paths the
    /// process can see at all.
    Bwrap(PathBuf),
    /// No confinement available on this platform. Shell tools reach the whole
    /// filesystem, exactly as any program the user runs would.
    None,
}

/// Where bubblewrap is, if it is anywhere.
fn find_bwrap() -> Option<PathBuf> {
    if !cfg!(unix) {
        return None;
    }
    if let Ok(p) = std::env::var("RUSTY_LLAMA_BWRAP") {
        if !p.is_empty() && Path::new(&p).exists() {
            return Some(PathBuf::from(p));
        }
    }
    ["/usr/bin/bwrap", "/bin/bwrap", "/usr/local/bin/bwrap"]
        .iter()
        .map(PathBuf::from)
        .find(|p| p.exists())
}

/// bubblewrap where it exists, nothing where it does not.
fn resolve_sandbox() -> Sandbox {
    find_bwrap().map(Sandbox::Bwrap).unwrap_or(Sandbox::None)
}

impl ToolRuntime {
    /// A command that can read anything but write only to the tool directories.
    ///
    /// Binds are applied in order, so the read-only root is laid down first and
    /// the writable paths override it. `--die-with-parent` keeps a wedged tool
    /// from outliving the server.
    fn confined(&self, cwd: &Path, program: &str, args: &[String]) -> Result<Command, String> {
        let bwrap = match &self.sandbox {
            Sandbox::Bwrap(p) => p,
            Sandbox::None => {
                let mut c = Command::new(program);
                for a in args {
                    c.arg(a);
                }
                c.current_dir(cwd);
                return Ok(c);
            }
        };
        let mut c = Command::new(bwrap);
        // System paths read-only so an interpreter exists at all; -try because
        // /lib and /lib64 are symlinks into /usr on merged-usr distributions.
        for p in ["/usr", "/bin", "/sbin", "/lib", "/lib64", "/etc"] {
            c.arg("--ro-bind-try").arg(p).arg(p);
        }
        c.arg("--proc").arg("/proc")
            .arg("--dev").arg("/dev")
            .arg("--tmpfs").arg("/tmp")
            // The only project paths that exist inside: the chosen workspace
            // and the tool directories. Everything else — home, other repos,
            // the rest of the disk — is simply not in the namespace, so there
            // is nothing to escape to rather than a rule to get around.
            .arg("--bind").arg(cwd).arg(cwd)
            .arg("--bind").arg(&self.py_dir).arg(&self.py_dir)
            .arg("--bind").arg(&self.bash_dir).arg(&self.bash_dir)
            .arg("--chdir").arg(cwd)
            .arg("--die-with-parent")
            .arg("--")
            .arg(program);
        for a in args {
            c.arg(a);
        }
        Ok(c)
    }
}

impl ToolRuntime {
    /// `data_dir` holds the runtime's own tool directories; `bash_override`
    /// is the `[tools] bash` config value (empty = autodetect).
    pub fn new(data_dir: &Path, bash_override: &str, scripts: bool) -> std::io::Result<Self> {
        let py_dir = data_dir.join("py-tools");
        let bash_dir = data_dir.join("bash-tools");
        let trash = data_dir.join("trash");
        std::fs::create_dir_all(&py_dir)?;
        std::fs::create_dir_all(&bash_dir)?;
        std::fs::create_dir_all(&trash)?;
        let trash = std::fs::canonicalize(&trash).unwrap_or(trash);
        // bwrap binds need absolute paths; these are built from "." at boot.
        let py_dir = std::fs::canonicalize(&py_dir).unwrap_or(py_dir);
        let bash_dir = std::fs::canonicalize(&bash_dir).unwrap_or(bash_dir);
        let bash_exe = resolve_bash(bash_override);
        let sandbox = resolve_sandbox();
        match &sandbox {
            Sandbox::Bwrap(p) => eprintln!(
                "[tools] sandbox: {} — shell tools see only the workspace and {} / {}",
                p.display(), py_dir.display(), bash_dir.display()
            ),
            Sandbox::None => eprintln!(
                "[tools] no sandbox on this platform — shell tools reach the whole \
                 filesystem, not just the workspace"
            ),
        }
        eprintln!("[tools] bash: {}", bash_exe.display());
        Ok(Self { py_dir, bash_dir, bash_exe, sandbox, fs: FsTools::with_trash(trash), scripts })
    }

    /// The OpenAI `tools` array sent with every agentic request; llama-server's
    /// jinja template renders it into the model's native declaration format.
    ///
    /// Ordered deliberately: the filesystem tools come first because they are
    /// what the model should reach for, and a model scanning a long tool list
    /// picks from the top of it. `run_bash` sits below them and its description
    /// says what it is *for* — an escape hatch for the things nothing above
    /// covers (git, cargo, tests), not the way to read and write files.
    ///
    /// `fs_only` (the small hardware tiers) declares just the filesystem set:
    /// measured, the full block renders to ~1150 tokens of system prefix and
    /// fs-only to ~760 — a real fraction of an 8-16k window. The caller must
    /// refuse execution of undeclared tools too; declaration is not a boundary
    /// (though llama-server's grammar also cannot emit an undeclared call).
    /// `rag_available` additionally declares rag_search — on BOTH tiers: its
    /// declaration costs ~60 tokens and retrieval is precisely the cheap path
    /// a small window wants (one round instead of a grep-read chain). It is
    /// executed by the serving layer (it needs the vector store), not here.
    pub fn tool_specs(&self, fs_only: bool, rag_available: bool) -> serde_json::Value {
        let mut specs = self.full_tool_specs();
        let Some(arr) = specs.as_array_mut() else { return specs };
        if fs_only {
            arr.retain(|t| t["function"]["name"].as_str().is_some_and(is_fs_tool));
        } else if !self.scripts {
            arr.retain(|t| !t["function"]["name"].as_str().is_some_and(is_script_tool));
        }
        if rag_available {
            let decl = serde_json::json!({"type": "function", "function": {
                "name": "rag_search",
                "description": "Semantic search over the indexed workspace. Returns the most relevant chunks with their source file. Use when you know WHAT you want but not WHERE it is; grep_files is better once you know the name to look for.",
                "parameters": {"type": "object", "properties": {
                    "query": {"type": "string"},
                    "limit": {"type": "integer", "description": "how many chunks to return (default 5, max 20). Start small and ask again with a larger limit only if the first results miss — every chunk you pull costs context."}
                }, "required": ["query"]}}});
            // After the grep/glob cluster: retrieval is the "know WHAT, not
            // WHERE" complement to grep's "know the name" — adjacency teaches
            // the model they are alternatives, not duplicates.
            let at = arr.iter()
                .position(|t| t["function"]["name"] == "list_dir")
                .unwrap_or(arr.len());
            arr.insert(at, decl);
        }
        specs
    }

    fn full_tool_specs(&self) -> serde_json::Value {
        serde_json::json!([
            {"type": "function", "function": {"name": "read_file", "description": "Read a text file. Returns lines prefixed with their line number. Use offset/limit to page through a long file rather than reading it whole.", "parameters": {"type": "object", "properties": {"file_path": {"type": "string"}, "offset": {"type": "integer", "description": "first line to show, 1-based"}, "limit": {"type": "integer", "description": "how many lines"}}, "required": ["file_path"]}}},
            {"type": "function", "function": {"name": "outline_file", "description": "List the functions, types and other blocks in a source file with their line ranges and signatures. Use it before read_file on a long file, then read only the range you need.", "parameters": {"type": "object", "properties": {"file_path": {"type": "string"}}, "required": ["file_path"]}}},
            {"type": "function", "function": {"name": "edit_file", "description": "Replace exact text in one file. old_string must match byte for byte including indentation, and must be unique unless replace_all is true. The write is atomic and read back to verify. The right tool for one change in one place.", "parameters": {"type": "object", "properties": {"file_path": {"type": "string"}, "old_string": {"type": "string"}, "new_string": {"type": "string"}, "replace_all": {"type": "boolean"}}, "required": ["file_path", "old_string", "new_string"]}}},
            {"type": "function", "function": {"name": "regex_replace", "description": "Regex find-and-replace in one file or every file under a directory. By default the pattern must match exactly once in total (otherwise the error lists the matches); all=true replaces every match. Use \\bname\\b for whole words and $1 for capture groups; literal=true searches for the text as written; dry_run=true previews. The right tool for renames across files.", "parameters": {"type": "object", "properties": {"pattern": {"type": "string"}, "replacement": {"type": "string"}, "path": {"type": "string", "description": "file or directory; default the whole workspace"}, "glob": {"type": "string", "description": "only files matching this, e.g. *.cpp"}, "all": {"type": "boolean"}, "literal": {"type": "boolean"}, "dry_run": {"type": "boolean"}}, "required": ["pattern", "replacement"]}}},
            {"type": "function", "function": {"name": "write_file", "description": "Create a NEW file, making parent directories as needed. It will not overwrite a file that already exists — use edit_file or regex_replace to change one.", "parameters": {"type": "object", "properties": {"file_path": {"type": "string"}, "content": {"type": "string"}}, "required": ["file_path", "content"]}}},
            {"type": "function", "function": {"name": "move_file", "description": "Move or rename a file or directory inside the workspace. Never overwrites an existing destination.", "parameters": {"type": "object", "properties": {"from": {"type": "string"}, "to": {"type": "string"}}, "required": ["from", "to"]}}},
            {"type": "function", "function": {"name": "delete_file", "description": "Delete one file; a copy is kept in the server's trash. Directories are refused.", "parameters": {"type": "object", "properties": {"file_path": {"type": "string"}}, "required": ["file_path"]}}},
            {"type": "function", "function": {"name": "grep_files", "description": "Regular-expression search across the workspace. output_mode content (default) returns path:line:text, files_with_matches returns paths only, count returns per-file totals.", "parameters": {"type": "object", "properties": {"pattern": {"type": "string"}, "path": {"type": "string"}, "glob": {"type": "string", "description": "optional; only search files matching this, e.g. *.rs. Omit it unless you are sure of the extension — a glob that matches nothing searches nothing."}, "output_mode": {"type": "string", "enum": ["content", "files_with_matches", "count"]}, "-i": {"type": "boolean"}, "-C": {"type": "integer", "description": "context lines"}}, "required": ["pattern"]}}},
            {"type": "function", "function": {"name": "glob_files", "description": "Find files by path pattern (** matches any depth), newest first. Use when you know the shape of the filename but not where it is.", "parameters": {"type": "object", "properties": {"pattern": {"type": "string"}, "path": {"type": "string"}}, "required": ["pattern"]}}},
            {"type": "function", "function": {"name": "list_dir", "description": "List one directory with file types and sizes", "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "all": {"type": "boolean", "description": "include dotfiles"}}, "required": []}}},
            {"type": "function", "function": {"name": "run_bash", "description": "Run a shell command for building, testing and git only. Reading, searching, editing, moving and deleting files must go through the tools above; shell commands that do those are refused.", "parameters": {"type": "object", "properties": {"command": {"type": "string"}}, "required": ["command"]}}},
            {"type": "function", "function": {"name": "run_python", "description": "Execute Python for computation the other tools cannot do; stdout+stderr returned. Scripts that write, delete, move or search files are refused — use the file tools.", "parameters": {"type": "object", "properties": {"code": {"type": "string"}}, "required": ["code"]}}},
            {"type": "function", "function": {"name": "save_tool", "description": "Save a reusable tool script into py-tools/ (lang=python) or bash-tools/ (lang=bash) for later runs", "parameters": {"type": "object", "properties": {"lang": {"type": "string", "enum": ["python", "bash"]}, "name": {"type": "string"}, "code": {"type": "string"}}, "required": ["lang", "name", "code"]}}},
            {"type": "function", "function": {"name": "run_tool", "description": "Run a previously saved tool by name with arguments", "parameters": {"type": "object", "properties": {"lang": {"type": "string", "enum": ["python", "bash"]}, "name": {"type": "string"}, "args": {"type": "string"}}, "required": ["lang", "name"]}}}
        ])
    }

    /// Static system-prompt addendum for agentic turns. The declarations
    /// themselves travel in the `tools` array; this carries only the behavior
    /// the schemas cannot. Byte-stable per conversation, so it never disturbs
    /// the KV prefix. The fs-only variant must not mention saved tools —
    /// naming a capability that is not declared invites calls to it.
    pub fn system_addendum(&self, fs_only: bool) -> String {
        let base = "\n\nTools are available for this conversation. Paths are relative \
                    to the workspace and nothing outside it can be reached. Do all file \
                    work with the built-in tools: outline_file to see a file's structure, \
                    read_file to read; grep_files, \
                    glob_files and list_dir to find; edit_file for one exact change; \
                    regex_replace for pattern edits and renames across files; write_file \
                    to create; move_file; delete_file. Read a file before you edit it, \
                    and quote old_string from what read_file showed you.";
        if fs_only {
            return base.to_string();
        }
        let shell = " run_bash is for builds, tests and git only. Never write a script \
                     to do what a built-in tool already does.";
        if self.scripts {
            format!(
                "{base}{shell} Saved tools live in {} and {}.",
                self.py_dir.display(),
                self.bash_dir.display()
            )
        } else {
            format!("{base}{shell}")
        }
    }

    /// Execute one parsed tool call; always returns SOMETHING printable.
    /// `name`/`args` come from llama-server's parsed `tool_calls` (arguments
    /// already through `normalize_args`). `workspace` roots the fs tools and
    /// is the working directory for run_python/run_bash/run_tool, so relative
    /// paths hit the repo the user chose without the model having to `cd`.
    pub fn execute(&self, name: &str, args: &serde_json::Value, workspace: Option<&Path>) -> ToolResult {
        if FS_TOOL_NAMES.contains(&name) {
            // The filesystem tools are rooted at the workspace. Without one
            // they would be rooted at the server's own directory, where the
            // model would be editing this server's source while answering a
            // question about someone else's repo — refuse instead.
            let Some(root) = workspace else {
                return ToolResult::err(format!(
                    "error: {name} needs a workspace — none is selected. \
                     Set one in config.toml [tools] or the request."
                ));
            };
            return self.fs.execute(name, args, root);
        }
        match name {
            "run_python" => {
                if !self.scripts {
                    return ToolResult::err(script_tools_off("run_python"));
                }
                let code = args["code"].as_str().unwrap_or("");
                if code.trim().is_empty() {
                    return ToolResult::err(
                        "error: run_python called with empty `code` — pass the Python source in the `code` argument".into(),
                    );
                }
                if let Some(why) = python_builtin_redirect(code) {
                    return ToolResult::err(why);
                }
                let path = self.py_dir.join("_scratch.py");
                if let Err(e) = std::fs::write(&path, code) {
                    return ToolResult::err(format!("error: {e}"));
                }
                let dir = workspace.unwrap_or(&self.py_dir).to_path_buf();
                match self.confined(&dir, python_exe(), &[path.display().to_string()]) {
                    Ok(mut c) => run_captured(&mut c),
                    Err(why) => ToolResult::err(format!("error: {why}")),
                }
            }
            "run_bash" => {
                let cmd = args["command"].as_str().unwrap_or("");
                if cmd.trim().is_empty() {
                    // bash -c "" exits 0 — an empty call must fail loudly, not
                    // report ok with no output.
                    return ToolResult::err(
                        "error: run_bash called with empty `command` — pass the shell command in the `command` argument".into(),
                    );
                }
                if let Some(why) = shell_builtin_redirect(cmd) {
                    return ToolResult::err(why);
                }
                let dir = workspace.unwrap_or(&self.bash_dir).to_path_buf();
                let bash = self.bash_exe.display().to_string();
                match self.confined(&dir, &bash, &["-c".into(), cmd.to_string()]) {
                    Ok(mut c) => run_captured(&mut c),
                    Err(why) => ToolResult::err(format!("error: {why}")),
                }
            }
            "save_tool" => {
                if !self.scripts {
                    return ToolResult::err(script_tools_off("save_tool"));
                }
                let lang = args["lang"].as_str().unwrap_or("python");
                let name = sanitize(args["name"].as_str().unwrap_or(""));
                let code = args["code"].as_str().unwrap_or("");
                if name.is_empty() {
                    return ToolResult::err("error: tool name required".into());
                }
                let (dir, ext) = if lang == "bash" {
                    (&self.bash_dir, "sh")
                } else {
                    (&self.py_dir, "py")
                };
                let path = dir.join(format!("{name}.{ext}"));
                match std::fs::write(&path, code) {
                    Ok(()) => ToolResult::ok(format!("saved: {}", path.display())),
                    Err(e) => ToolResult::err(format!("error: {e}")),
                }
            }
            "run_tool" => {
                if !self.scripts {
                    return ToolResult::err(script_tools_off("run_tool"));
                }
                let lang = args["lang"].as_str().unwrap_or("python");
                let name = sanitize(args["name"].as_str().unwrap_or(""));
                let extra = args["args"].as_str().unwrap_or("");
                if lang == "bash" {
                    let path = self.bash_dir.join(format!("{name}.sh"));
                    // Forward slashes: bash -c strips backslashes from the
                    // unquoted-looking Windows path inside the command string.
                    let script = path.display().to_string().replace('\\', "/");
                    let dir = workspace.unwrap_or(&self.bash_dir).to_path_buf();
                    let bash = self.bash_exe.display().to_string();
                    match self.confined(&dir, &bash, &["-c".into(), format!("bash '{script}' {extra}")]) {
                        Ok(mut c) => run_captured(&mut c),
                        Err(why) => ToolResult::err(format!("error: {why}")),
                    }
                } else {
                    let path = self.py_dir.join(format!("{name}.py"));
                    let mut argv = vec![path.display().to_string()];
                    argv.extend(extra.split_whitespace().map(str::to_string));
                    let dir = workspace.unwrap_or(&self.py_dir).to_path_buf();
                    match self.confined(&dir, python_exe(), &argv) {
                        Ok(mut c) => run_captured(&mut c),
                        Err(why) => ToolResult::err(format!("error: {why}")),
                    }
                }
            }
            other => ToolResult::err(format!("error: unknown tool '{other}'")),
        }
    }
}

fn script_tools_off(name: &str) -> String {
    format!(
        "error: {name} is not enabled. Use the built-in tools: read_file, grep_files, \
         glob_files, list_dir, edit_file, regex_replace, write_file, move_file, \
         delete_file; run_bash for builds, tests and git."
    )
}

/// The built-in tool a shell command should have been, or None when the
/// command is legitimate shell work (build, test, git, anything else).
///
/// Two rules. Mutations are refused in ANY segment of a command line: `rm`,
/// `mv`, `touch`, `tee`, in-place `sed`/`perl`, and `echo`/`printf`/`cat`
/// redirected into a file — `cargo build && sed -i …` edits a file as surely
/// as a bare `sed -i`. Reads and searches are refused only as the FIRST
/// command: `cat f`, `grep x`, `find .` are file work, while `cargo test 2>&1
/// | grep FAIL` is a test run that happens to filter its output.
pub fn shell_builtin_redirect(cmd: &str) -> Option<String> {
    let segments: Vec<&str> = cmd
        .split(|c| c == '\n' || c == ';' || c == '|' || c == '&')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .collect();
    let program = |seg: &str| -> (String, Vec<String>) {
        let mut words = seg.split_whitespace()
            .skip_while(|w| w.contains('=') && !w.starts_with('-'))   // FOO=bar env prefixes
            .map(str::to_string);
        let mut first = words.next().unwrap_or_default();
        while matches!(first.as_str(), "sudo" | "command" | "env" | "time" | "nice" | "xargs") {
            first = words.next().unwrap_or_default();
        }
        let base = first.rsplit('/').next().unwrap_or("").to_string();
        (base, words.collect())
    };
    let writes_file = |seg: &str| -> bool {
        // `>` or `>>` not preceded by a digit (2>&1) and not into /dev/*.
        let b = seg.as_bytes();
        for (i, &c) in b.iter().enumerate() {
            if c != b'>' || (i > 0 && (b[i - 1] == b'>' || b[i - 1].is_ascii_digit())) { continue; }
            let rest = seg[i..].trim_start_matches('>').trim_start();
            if !rest.starts_with("/dev/") && !rest.starts_with('&') && !rest.is_empty() {
                return true;
            }
        }
        false
    };
    let refuse = |what: &str, use_: &str| -> Option<String> {
        Some(format!(
            "error: run_bash refused `{what}` — use {use_}. run_bash is for builds, tests and \
             git; file work goes through the built-in tools."
        ))
    };
    let mut first_real = true;
    for seg in &segments {
        let (prog, args) = program(seg);
        if prog == "cd" || prog.is_empty() { continue; }
        let has = |flag: &str| args.iter().any(|a| a == flag || (flag.len() == 2 && a.starts_with('-') && !a.starts_with("--") && a.contains(&flag[1..])));
        match prog.as_str() {
            "rm" | "unlink" | "rmdir" | "shred" => return refuse(&prog, "delete_file"),
            "mv" => return refuse("mv", "move_file"),
            "touch" => return refuse("touch", "write_file"),
            "tee" => return refuse("tee", "write_file or edit_file"),
            "sed" if has("-i") || args.iter().any(|a| a.starts_with("--in-place")) => {
                return refuse("sed -i", "regex_replace")
            }
            "perl" if args.iter().any(|a| a.starts_with("-pi") || a.starts_with("-i")) => {
                return refuse("perl -i", "regex_replace")
            }
            "echo" | "printf" | "cat" if writes_file(seg) => {
                return refuse(&format!("{prog} > file"), "write_file to create a file, edit_file to change one")
            }
            _ => {}
        }
        if first_real {
            match prog.as_str() {
                "cat" | "head" | "tail" | "less" | "more" | "nl" | "bat" | "sed" | "awk" => {
                    return refuse(&prog, "read_file (offset/limit page through long files)")
                }
                "grep" | "egrep" | "fgrep" | "rg" | "ag" | "ack" => return refuse(&prog, "grep_files"),
                "find" | "fd" | "locate" => return refuse(&prog, "glob_files"),
                "ls" | "tree" | "dir" => return refuse(&prog, "list_dir"),
                _ => {}
            }
        }
        first_real = false;
    }
    None
}

/// The run_python counterpart: refuse scripts that write, delete, move or
/// walk files. Reading a file to compute on it stays allowed.
pub fn python_builtin_redirect(code: &str) -> Option<String> {
    let write_mode = regex::Regex::new(r#"open\s*\([^)]*,\s*(?:mode\s*=\s*)?['"][rb+]*[wax]"#).ok()?;
    let checks: [(&str, &str); 4] = [
        ("writes a file", "write_file or edit_file"),
        ("deletes or moves a file", "delete_file or move_file"),
        ("walks the directory tree", "glob_files, list_dir or grep_files"),
        ("rewrites file text", "regex_replace"),
    ];
    let hit = if write_mode.is_match(code) || code.contains(".write_text(") || code.contains(".write_bytes(") {
        Some(0)
    } else if ["os.remove(", "os.unlink(", "os.rename(", "os.replace(", "shutil.move(", "shutil.rmtree(", ".unlink(", "os.rmdir("]
        .iter().any(|p| code.contains(p)) {
        Some(1)
    } else if ["os.walk(", "glob.glob(", ".rglob(", "os.listdir(", "os.scandir(", "glob.iglob("]
        .iter().any(|p| code.contains(p)) {
        Some(2)
    } else if code.contains("fileinput") {
        Some(3)
    } else {
        None
    }?;
    let (what, use_) = checks[hit];
    Some(format!(
        "error: run_python refused — the script {what}. Use {use_}. run_python is for \
         computation only; file work goes through the built-in tools."
    ))
}

/// Arguments of a parsed tool call, whichever shape the model used.
///
/// llama-server hands us `function.arguments` as a JSON string; models still
/// vary the shape inside it — sometimes the args object directly, sometimes
/// wrapped under an `arguments`/`params` key, sometimes flattened beside a
/// repeated `name`. Callers pass the whole parsed call object here.
pub fn normalize_args(parsed: &serde_json::Value) -> serde_json::Value {
    let raw = match ["arguments", "parameters", "params", "args"]
        .iter()
        .find_map(|k| parsed.get(*k))
        .cloned()
    {
        Some(v) => v,
        // Flattened form: {"name": "run_bash", "command": "ls"} — the
        // parameters sit beside the name rather than under an "arguments"
        // key. Qwen-family models emit this regularly; treating it as "no
        // arguments" ran the tool with an empty command and reported a
        // bare `error` the model could not learn anything from.
        None => {
            let mut m = parsed.as_object().cloned().unwrap_or_default();
            m.remove("name");
            serde_json::Value::Object(m)
        }
    };
    match raw {
        serde_json::Value::String(s) => serde_json::from_str(&s).unwrap_or(serde_json::Value::Null),
        v => v,
    }
}

fn sanitize(name: &str) -> String {
    name.chars()
        .filter(|c| c.is_ascii_alphanumeric() || *c == '_' || *c == '-')
        .take(64)
        .collect()
}

/// Run with captured stdout/stderr, a hard timeout, and output truncation.
fn run_captured(cmd: &mut Command) -> ToolResult {
    let child = cmd
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn();
    let mut child = match child {
        Ok(c) => c,
        Err(e) => return ToolResult::err(format!("error: spawn: {e}")),
    };
    // Drain pipes on threads so a full pipe can never deadlock the child.
    let mut stdout = child.stdout.take().unwrap();
    let mut stderr = child.stderr.take().unwrap();
    let out_h = std::thread::spawn(move || {
        let mut buf = Vec::new();
        let _ = stdout.read_to_end(&mut buf);
        buf
    });
    let err_h = std::thread::spawn(move || {
        let mut buf = Vec::new();
        let _ = stderr.read_to_end(&mut buf);
        buf
    });
    let deadline = Instant::now() + Duration::from_secs(TIMEOUT_SECS);
    let mut exit: Option<std::process::ExitStatus> = None;
    let timed_out = loop {
        match child.try_wait() {
            Ok(Some(s)) => {
                exit = Some(s);
                break false;
            }
            Ok(None) if Instant::now() >= deadline => {
                let _ = child.kill();
                let _ = child.wait();
                break true;
            }
            Ok(None) => std::thread::sleep(Duration::from_millis(50)),
            Err(_) => break false,
        }
    };
    let mut text = String::new();
    let out = out_h.join().unwrap_or_default();
    let err = err_h.join().unwrap_or_default();
    text.push_str(&String::from_utf8_lossy(&out));
    if !err.is_empty() {
        text.push_str("\n[stderr]\n");
        text.push_str(&String::from_utf8_lossy(&err));
    }
    if timed_out {
        text.push_str(&format!("\n[killed after {TIMEOUT_SECS}s timeout]"));
    }
    if text.trim().is_empty() {
        text = "(no output)".into();
    }
    if text.len() > MAX_OUTPUT {
        let cut: String = text.chars().take(MAX_OUTPUT).collect();
        text = format!("{cut}\n[truncated]");
    }
    let (ok, status) = if timed_out {
        (false, "timeout".to_string())
    } else {
        match exit {
            Some(s) if s.success() => (true, "ok".to_string()),
            Some(s) => (false, format!("exit {}", s.code().unwrap_or(-1))),
            None => (false, "error".to_string()),
        }
    };
    ToolResult { ok, status, output: text }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    // Ported from streamer_server.rs: a wrapped `arguments` object must win
    // over keys flattened beside the name.
    #[test]
    fn wrapped_arguments_still_win_over_flattened_keys() {
        let call = json!({"name": "run_bash", "command": "WRONG",
                          "arguments": {"command": "ls"}});
        let args = normalize_args(&call);
        assert_eq!(args["command"].as_str(), Some("ls"));
    }

    #[test]
    fn flattened_args_are_lifted_and_name_removed() {
        let call = json!({"name": "run_bash", "command": "ls -la"});
        let args = normalize_args(&call);
        assert_eq!(args["command"].as_str(), Some("ls -la"));
        assert!(args.get("name").is_none());
    }

    #[test]
    fn stringified_arguments_blob_is_parsed() {
        let call = json!({"name": "read_file", "arguments": "{\"file_path\": \"src/main.rs\"}"});
        let args = normalize_args(&call);
        assert_eq!(args["file_path"].as_str(), Some("src/main.rs"));
    }

    #[test]
    fn sanitize_confines_tool_names_to_bare_filenames() {
        assert_eq!(sanitize("../../etc/passwd"), "etcpasswd");
        assert_eq!(sanitize("my_tool-2"), "my_tool-2");
    }

    #[test]
    fn slim_specs_declare_exactly_the_fs_set() {
        let rt = ToolRuntime::new(&std::env::temp_dir().join("rl_tools_test"), "", true).unwrap();
        let names = |v: &serde_json::Value| -> Vec<String> {
            v.as_array().unwrap().iter()
                .map(|t| t["function"]["name"].as_str().unwrap().to_string())
                .collect()
        };
        // full_tool_specs holds every tool except rag_search (serving-layer).
        let full = names(&rt.tool_specs(false, false));
        assert_eq!(full.len(), TOOL_NAMES.len() - 1);
        let slim = names(&rt.tool_specs(true, false));
        assert_eq!(slim.len(), FS_TOOL_NAMES.len());
        assert!(slim.iter().all(|n| is_fs_tool(n)));
        // The fs-first ordering survives the filter.
        assert_eq!(slim[0], "read_file");
        // And the slim addendum never names undeclared capabilities.
        assert!(!rt.system_addendum(true).contains("Saved tools"));
    }

    #[test]
    fn script_tools_are_declared_only_when_enabled() {
        let names = |rt: &ToolRuntime| -> Vec<String> {
            rt.tool_specs(false, false).as_array().unwrap().iter()
                .map(|t| t["function"]["name"].as_str().unwrap().to_string())
                .collect()
        };
        let off = ToolRuntime::new(&std::env::temp_dir().join("rl_tools_test"), "", false).unwrap();
        let n = names(&off);
        assert!(n.iter().all(|t| !is_script_tool(t)), "{n:?}");
        assert!(n.contains(&"run_bash".to_string()));
        for t in ["regex_replace", "move_file", "delete_file"] {
            assert!(n.contains(&t.to_string()), "{t} declared");
        }
        assert!(off.execute("save_tool", &json!({"name": "x", "code": "print(1)"}), None).output.contains("not enabled"));
        assert!(!off.system_addendum(false).contains("Saved tools"));
        let on = ToolRuntime::new(&std::env::temp_dir().join("rl_tools_test"), "", true).unwrap();
        assert!(names(&on).contains(&"save_tool".to_string()));
    }

    #[test]
    fn shell_file_work_is_redirected_to_builtins() {
        for (cmd, tool) in [
            ("cat src/main.rs", "read_file"),
            ("head -n 40 a.cpp", "read_file"),
            ("grep -rn foo engine", "grep_files"),
            ("cd engine && grep -rn foo .", "grep_files"),
            ("find . -name '*.h'", "glob_files"),
            ("ls -la engine", "list_dir"),
            ("rm -f a.txt", "delete_file"),
            ("mv a.h b.h", "move_file"),
            ("sed -i 's/a/b/' x.cpp", "regex_replace"),
            ("cargo build && sed -i 's/a/b/' x.cpp", "regex_replace"),
            ("perl -pi -e 's/a/b/' x.cpp", "regex_replace"),
            ("echo hi > notes.md", "write_file"),
            ("cat <<EOF > new.txt\nhello\nEOF", "write_file"),
            ("make 2>&1 | tee build.log", "write_file"),
        ] {
            let why = shell_builtin_redirect(cmd).unwrap_or_else(|| panic!("{cmd} not refused"));
            assert!(why.contains(tool), "{cmd}: {why}");
        }
        for ok in [
            "cargo test 2>&1 | grep FAIL",
            "cmake --build build -j 2>&1 | tail -20",
            "git status --short",
            "git grep -n foo",
            "git mv a.h b.h",
            "ctest --output-on-failure > /dev/null",
            "python3 -c 'print(1+1)'",
        ] {
            assert!(shell_builtin_redirect(ok).is_none(), "{ok} wrongly refused");
        }
    }

    #[test]
    fn python_file_work_is_redirected_to_builtins() {
        assert!(python_builtin_redirect("open('a.txt', 'w').write('x')").unwrap().contains("write_file"));
        assert!(python_builtin_redirect("with open(p, mode='a') as f: f.write(s)").unwrap().contains("write_file"));
        assert!(python_builtin_redirect("import os\nos.remove('a')").unwrap().contains("delete_file"));
        assert!(python_builtin_redirect("for r, d, f in os.walk('.'): pass").unwrap().contains("glob_files"));
        assert!(python_builtin_redirect("print(sum(range(10)))").is_none());
        assert!(python_builtin_redirect("data = open('a.csv').read()\nprint(len(data))").is_none());
    }

    #[test]
    fn rag_search_is_declared_on_both_tiers_next_to_grep() {
        let rt = ToolRuntime::new(&std::env::temp_dir().join("rl_tools_test"), "", true).unwrap();
        for fs_only in [false, true] {
            let specs = rt.tool_specs(fs_only, true);
            let arr = specs.as_array().unwrap();
            let pos = arr.iter()
                .position(|t| t["function"]["name"] == "rag_search")
                .expect("rag_search declared");
            // Sits with the search cluster, right after glob_files.
            assert_eq!(arr[pos - 1]["function"]["name"], "glob_files");
            let without = rt.tool_specs(fs_only, false);
            assert!(without.as_array().unwrap().iter()
                .all(|t| t["function"]["name"] != "rag_search"));
        }
    }
}
