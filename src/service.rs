//! `kute service install` and `kute service uninstall`: the systemd user unit that runs
//! `kute daemon` at login. On macOS they write a launchd agent instead (`launchd`).

use crate::config::Config;
use crate::detect::Phase;
use crate::ipc::{self, Request, Response, Status};
use anyhow::{Context, Result, bail};
use std::ffi::OsStr;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::{Duration, Instant};

/// The unit's name, as `systemctl --user` knows it.
pub const UNIT: &str = "kute.service";

/// The first line of every unit kute writes. A unit without it was written by hand, and is
/// only replaced with `--force`.
const MARKER: &str = "# Written by `kute service install`; it rewrites this file.";

/// What goes into the unit.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UnitSpec {
    /// The `kute` binary the daemon runs.
    pub exe: PathBuf,
    /// The daemon's `PATH`: where it finds pw-record, ffmpeg and a summarizer command.
    pub path: String,
    /// The optional file with the daemon's secrets, as the unit names it.
    pub env_file: String,
}

impl UnitSpec {
    /// The unit for this binary and the caller's `PATH`. `argv0` is how kute was started:
    /// see `daemon_exe`.
    pub fn current(argv0: Option<&OsStr>) -> Result<UnitSpec> {
        let shell_path = std::env::var_os("PATH").unwrap_or_default();
        let exe = daemon_exe(argv0, &shell_path)?;
        let home = dirs::home_dir().context("cannot find your home folder")?;
        let config = dirs::config_dir().context("cannot find your config folder")?;
        Ok(UnitSpec {
            path: daemon_path(&shell_path, &home, exe.parent()),
            env_file: env_file(&config.join("kute").join("env"), &home),
            exe,
        })
    }

    /// The unit file's text.
    pub fn render(&self) -> String {
        format!(
            "{MARKER}
[Unit]
Description=kute: record, transcribe and summarize calls
Documentation=https://github.com/ThinkerDreamer/kute
After=pipewire.service wireplumber.service
Wants=pipewire.service

[Service]
ExecStart={exe} daemon
Restart=on-failure
RestartSec=5
# A stop ends the current recording; the next start finishes what it left.
TimeoutStopSec=10
Environment={path}
# API keys for a summarizer, e.g. ANTHROPIC_API_KEY=...; keep the file private (chmod 600).
EnvironmentFile=-{env_file}

[Install]
WantedBy=default.target
",
            exe = quote(&self.exe.to_string_lossy()),
            path = quote(&format!("PATH={}", self.path)),
            env_file = self.env_file,
        )
    }
}

/// The binary the daemon should run: the one running now. When kute was started through a
/// link that leads to this binary (`~/.nix-profile/bin/kute`, `~/.cargo/bin/kute`), the link
/// is kept, so an update that moves the binary (a new Nix store path) still finds it.
///
/// On macOS, a binary inside an `.app` bundle must be launched by its bundle path (not a
/// symlink in `/opt/homebrew/bin`) so launchd attributes TCC permissions to the app bundle.
fn daemon_exe(argv0: Option<&OsStr>, shell_path: &OsStr) -> Result<PathBuf> {
    let exe = std::env::current_exe().context("cannot find the running kute binary")?;
    let real = exe.canonicalize().unwrap_or_else(|_| exe.clone());
    if cfg!(target_os = "macos") && is_app_bundle_exe(&real) {
        return Ok(real);
    }
    let started_as = argv0.and_then(|a| find_program(Path::new(a), shell_path));
    Ok(match started_as {
        Some(link) if link.canonicalize().is_ok_and(|l| l == real) => link,
        _ => real,
    })
}

pub(crate) fn is_app_bundle_exe(path: &Path) -> bool {
    path.to_string_lossy().contains(".app/Contents/MacOS/")
}

/// Where `program` (as typed: a bare name searched on `shell_path`, or a path) is, as an
/// absolute path without resolving links.
fn find_program(program: &Path, shell_path: &OsStr) -> Option<PathBuf> {
    if program.components().count() > 1 {
        return std::path::absolute(program).ok();
    }
    crate::program::find(program, shell_path)
}

/// The daemon's `PATH`: `~/.local/bin`, `~/.cargo/bin` and the binary's own folder first
/// (summarizer commands live there), then the `PATH` of the shell that ran the install,
/// which knows where pw-record and ffmpeg are on this system. No duplicates, and no
/// relative entries, which mean nothing to a service.
fn daemon_path(shell_path: &OsStr, home: &Path, exe_dir: Option<&Path>) -> String {
    let first = [home.join(".local/bin"), home.join(".cargo/bin")];
    let mut dirs: Vec<PathBuf> = Vec::new();
    let candidates = first
        .into_iter()
        .chain(exe_dir.map(Path::to_path_buf))
        .chain(std::env::split_paths(shell_path));
    for dir in candidates {
        if dir.is_absolute() && !dir.as_os_str().is_empty() && !dirs.contains(&dir) {
            dirs.push(dir);
        }
    }
    if !dirs.iter().any(|d| d == Path::new("/usr/bin")) {
        dirs.push("/usr/bin".into());
    }
    dirs.iter()
        .map(|d| d.to_string_lossy())
        .collect::<Vec<_>>()
        .join(":")
}

/// The secrets file as the unit names it: under `%h` when it is in the home folder, so the
/// unit reads the same for everyone.
fn env_file(file: &Path, home: &Path) -> String {
    match file.strip_prefix(home) {
        Ok(rest) => format!("%h/{}", rest.to_string_lossy().replace('%', "%%")),
        Err(_) => file.to_string_lossy().replace('%', "%%"),
    }
}

/// One word on a systemd command or assignment line: `%` doubled (systemd expands `%h` and
/// friends), and in double quotes with `\` and `"` escaped when it has spaces or quotes.
fn quote(word: &str) -> String {
    let word = word.replace('%', "%%");
    if !word.contains([' ', '\t', '"', '\'', '\\']) {
        return word;
    }
    format!("\"{}\"", word.replace('\\', "\\\\").replace('"', "\\\""))
}

/// `~/.config/systemd/user/kute.service` (honouring `XDG_CONFIG_HOME`).
pub fn unit_path() -> Result<PathBuf> {
    let config = dirs::config_dir().context("cannot find your config folder")?;
    Ok(config.join("systemd").join("user").join(UNIT))
}

/// What installing does to the unit file that is there.
#[derive(Debug, PartialEq, Eq)]
pub enum Write {
    /// No unit yet.
    Create,
    /// The unit is already this one.
    Same,
    /// A unit kute wrote earlier, for another binary or an older kute.
    Update,
    /// A unit written by hand: moved to `kute.service.bak`, with `--force` only.
    Replace,
}

pub fn plan_write(existing: Option<&str>, new: &str, force: bool) -> Result<Write> {
    Ok(match existing {
        None => Write::Create,
        Some(old) if old == new => Write::Same,
        Some(old) if old.starts_with(MARKER) => Write::Update,
        Some(_) if force => Write::Replace,
        Some(_) => bail!(
            "a kute.service that kute didn't write is already installed; \
             `kute service install --force` replaces it and keeps the old one as kute.service.bak \
             (`--print` shows the new one)"
        ),
    })
}

/// What to do about a daemon that is running when the unit changes.
#[derive(Debug, PartialEq, Eq)]
pub enum Restart {
    /// Nothing runs: start the service.
    Start,
    /// The service runs and the unit is the same: leave it.
    Keep,
    /// The service runs an older unit and is idle: restart it now.
    Now,
    /// The service is recording or working: restarting would cut the recording in two.
    Later(String),
    /// A daemon runs outside systemd (in a terminal): starting the service would fail.
    Foreign,
}

/// `active` is whether systemd runs the service; `status` is the daemon's answer on the
/// control socket, `None` when nothing answers.
pub fn plan_restart(active: bool, changed: bool, status: Option<&Status>) -> Restart {
    match (active, status) {
        (false, Some(_)) => Restart::Foreign,
        (false, None) => Restart::Start,
        (true, _) if !changed => Restart::Keep,
        (true, Some(s)) if s.phase != Phase::Idle => Restart::Later(format!(
            "it may be recording a call ({}, {})",
            format!("{:?}", s.phase).to_lowercase(),
            s.session.as_deref().unwrap_or("no session")
        )),
        (true, Some(s)) if s.running_job.is_some() => Restart::Later(format!(
            "it is running {}",
            s.running_job.as_deref().unwrap_or("a job")
        )),
        (true, _) => Restart::Now,
    }
}

/// The app launcher's entry, `~/.local/share/applications/kute.desktop` (honouring
/// `XDG_DATA_HOME`). It runs `kute start`.
pub fn desktop_entry_path(data: &Path) -> PathBuf {
    data.join("applications").join("kute.desktop")
}

/// The launcher entry's text, for the `kute` binary at `exe`.
pub fn desktop_entry(exe: &Path) -> String {
    format!(
        "{MARKER}
[Desktop Entry]
Type=Application
Name=Kute
GenericName=Call recorder
Comment=Record, transcribe and summarize calls
Exec={exe} start
Icon=kute-listening-symbolic
Terminal=false
Categories=AudioVideo;Audio;Recorder;
Keywords=record;transcribe;call;meeting;
StartupNotify=false
",
        exe = exec_arg(&exe.to_string_lossy()),
    )
}

/// One argument of a desktop entry's `Exec` line: `%` doubled (field codes), in double
/// quotes with `"`, `` ` ``, `$` and `\` escaped when it has a reserved character, and then
/// every `\` doubled again, as the key's value is a string with its own escapes.
fn exec_arg(arg: &str) -> String {
    let arg = arg.replace('%', "%%");
    let quoted = if arg.contains(|c| " \t\n\"'\\><~|&;$*?#()`".contains(c)) {
        let mut q = String::from('"');
        for c in arg.chars() {
            if matches!(c, '"' | '`' | '$' | '\\') {
                q.push('\\');
            }
            q.push(c);
        }
        q.push('"');
        q
    } else {
        arg
    };
    quoted.replace('\\', "\\\\")
}

/// Writes the launcher entry under `data` (the user's data folder) unless it is already
/// this one, and kute's icons into the user's icon theme for it. Returns where it is and
/// whether it changed. An entry written by hand stays.
pub fn write_desktop_entry(data: &Path, exe: &Path) -> Result<(PathBuf, bool)> {
    let path = desktop_entry_path(data);
    let entry = desktop_entry(exe);
    let existing = std::fs::read_to_string(&path).ok();
    if let Err(e) = crate::tray::write_theme_icons(data) {
        eprintln!("kute: can't add kute's icons to your icon theme: {e:#}");
    }
    match existing {
        Some(old) if old == entry => return Ok((path, false)),
        Some(old) if !old.starts_with(MARKER) => {
            bail!("{} wasn't written by kute, so it stays", path.display())
        }
        _ => {}
    }
    let dir = path.parent().expect("the entry path has a folder");
    std::fs::create_dir_all(dir).with_context(|| format!("creating {}", dir.display()))?;
    std::fs::write(&path, entry).with_context(|| format!("writing {}", path.display()))?;
    Ok((path, true))
}

/// Removes the launcher entry kute wrote under `data`; one written by hand stays. Returns
/// whether it removed one.
pub fn remove_desktop_entry(data: &Path) -> Result<bool> {
    let path = desktop_entry_path(data);
    match std::fs::read_to_string(&path) {
        Ok(text) if text.starts_with(MARKER) => {
            std::fs::remove_file(&path).with_context(|| format!("removing {}", path.display()))?;
            Ok(true)
        }
        _ => Ok(false),
    }
}

/// Whether the app launcher has kute's entry, which the Quit question points to.
pub fn has_desktop_entry() -> bool {
    dirs::data_dir().is_some_and(|data| desktop_entry_path(&data).exists())
}

/// How `kute start` starts the daemon.
#[derive(Debug, PartialEq, Eq)]
pub enum Start {
    /// A daemon already answers on the control socket.
    Running,
    /// The daemon answering is quitting (Quit in the tray, finishing its work): wait until
    /// it has exited, then start kute again.
    AfterQuit,
    /// Through the systemd unit or the launchd agent, so it runs as it does at login.
    Service,
    /// No service: `kute daemon`, detached from the terminal.
    Spawn,
}

/// `status` is the daemon's answer on the control socket, `None` when nothing answers.
pub fn plan_start(status: Option<&Status>, service: bool) -> Start {
    match status {
        Some(s) if s.quitting => Start::AfterQuit,
        Some(_) => Start::Running,
        None if service => Start::Service,
        None => Start::Spawn,
    }
}

/// How long `kute start` waits for a quitting daemon to finish its work and exit.
const QUIT_WAIT: Duration = Duration::from_secs(10 * 60);
/// How long `kute start` waits for a daemon it ran in the background to answer.
const STARTUP_WAIT: Duration = Duration::from_secs(10);
const POLL: Duration = Duration::from_millis(250);

/// Calls `check` every `interval` until it returns something or `timeout` has passed.
fn wait_for<T>(
    timeout: Duration,
    interval: Duration,
    mut check: impl FnMut() -> Option<T>,
) -> Option<T> {
    let deadline = Instant::now() + timeout;
    loop {
        if let Some(found) = check() {
            return Some(found);
        }
        if Instant::now() >= deadline {
            return None;
        }
        std::thread::sleep(interval);
    }
}

/// The daemon's status, or `None` when nothing answers on the control socket.
fn daemon_status() -> Option<Status> {
    let socket = ipc::socket_path().ok()?;
    match ipc::request(&socket, &Request::Status).ok().flatten()? {
        Response::Status { status } => Some(status),
        _ => None,
    }
}

/// Whether the daemon that was quitting has gone. A daemon that has left its event loop
/// still holds the socket for a moment, refusing requests (an error, not "nothing there"),
/// and systemd still counts the unit as active until the process has exited: starting it
/// then would do nothing.
fn quit_is_over(service: bool) -> Option<Option<Status>> {
    let socket = ipc::socket_path().ok()?;
    match ipc::request(&socket, &Request::Status) {
        Ok(Some(Response::Status { status })) if !status.quitting => Some(Some(status)),
        Ok(None) if !(service && cfg!(target_os = "linux") && is_active().unwrap_or(false)) => {
            Some(None)
        }
        _ => None,
    }
}

/// `kute start`: starts the daemon if it isn't running (the app launcher's entry runs
/// this). `config` is the `--config` given, passed on to a daemon started here.
pub fn start(config: Option<&Path>) -> Result<()> {
    let service = if cfg!(target_os = "macos") {
        crate::launchd::agent_path().is_ok_and(|p| p.exists())
    } else {
        has_unit()
    };
    let mut status = daemon_status();
    if plan_start(status.as_ref(), service) == Start::AfterQuit {
        println!("kute is quitting; starting it again once it has finished its work");
        // Done once that daemon has gone, or a daemon that isn't quitting answers.
        status = wait_for(QUIT_WAIT, POLL, || quit_is_over(service)).context(
            "kute is still quitting after 10 minutes; run `kute start` again once it has",
        )?;
    }
    match plan_start(status.as_ref(), service) {
        Start::Running => println!("already running"),
        Start::AfterQuit => unreachable!("waited above until it wasn't quitting"),
        Start::Service if cfg!(target_os = "macos") => {
            crate::launchd::start()?;
            println!("started");
        }
        Start::Service => {
            systemctl(&["start", UNIT])?;
            println!("started; follow its log with `kute log -f`");
        }
        Start::Spawn => {
            let mut child = spawn_daemon(config)?;
            let started = await_startup(
                STARTUP_WAIT,
                POLL,
                || child.try_wait().ok().flatten(),
                || daemon_status().is_some(),
            )?;
            if started {
                println!("started `kute daemon` in the background");
            } else {
                println!(
                    "started `kute daemon` in the background, but it isn't answering yet; \
                     `kute status` shows when it does"
                );
            }
        }
    }
    Ok(())
}

/// Whether systemd knows a `kute.service` for this user, kute's or one written by hand.
fn has_unit() -> bool {
    Command::new("systemctl")
        .args(["--user", "cat", UNIT])
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .status()
        .is_ok_and(|s| s.success())
}

/// Runs `kute daemon` in a session of its own, so closing the terminal (or the launcher
/// that ran `kute start`) leaves it running.
fn spawn_daemon(config: Option<&Path>) -> Result<std::process::Child> {
    use std::os::unix::process::CommandExt;
    let exe = std::env::current_exe().context("cannot find the running kute binary")?;
    let mut command = Command::new(exe);
    if let Some(config) = config {
        command.arg("--config").arg(config);
    }
    command
        .arg("daemon")
        // A launcher that runs apps as systemd units sets this; the daemon would take it to
        // mean it runs as kute's service.
        .env_remove("INVOCATION_ID")
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null());
    // SAFETY: setsid is async-signal-safe and touches no memory of the parent.
    unsafe {
        command.pre_exec(|| {
            libc::setsid();
            Ok(())
        });
    }
    command.spawn().context("starting `kute daemon`")
}

/// Waits for a daemon `kute start` ran in the background to answer on its socket. Its
/// output goes nowhere, so a daemon that exits at once (a bad config, say) is an error
/// here, or nobody would see it. `exited` is the child's exit status once it has one.
/// Returns whether it answered in time.
fn await_startup(
    timeout: Duration,
    interval: Duration,
    mut exited: impl FnMut() -> Option<std::process::ExitStatus>,
    mut answers: impl FnMut() -> bool,
) -> Result<bool> {
    let outcome = wait_for(timeout, interval, || {
        if let Some(status) = exited() {
            return Some(Err(status));
        }
        answers().then_some(Ok(()))
    });
    match outcome {
        Some(Ok(())) => Ok(true),
        Some(Err(status)) => bail!(
            "`kute daemon` exited at once ({status}); run `kute daemon` in a terminal to see why"
        ),
        None => Ok(false),
    }
}

/// `kute service install`.
pub fn install(force: bool, print: bool) -> Result<()> {
    let argv0 = std::env::args_os().next();
    let spec = UnitSpec::current(argv0.as_deref())?;
    if !print {
        write_default_config()?;
    }
    if cfg!(target_os = "macos") {
        return crate::launchd::install(&spec, force, print);
    }
    let unit = spec.render();
    if print {
        print!("{unit}");
        return Ok(());
    }
    let path = unit_path()?;
    let existing = match std::fs::read_to_string(&path) {
        Ok(text) => Some(text),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => None,
        Err(e) => return Err(e).with_context(|| format!("reading {}", path.display())),
    };
    let write = plan_write(existing.as_deref(), &unit, force)?;
    if write == Write::Replace {
        let backup = path.with_extension("service.bak");
        std::fs::rename(&path, &backup)
            .with_context(|| format!("moving {} aside", path.display()))?;
        println!("kept the old unit as {}", backup.display());
    }
    if write != Write::Same {
        let dir = path.parent().expect("the unit path has a folder");
        std::fs::create_dir_all(dir).with_context(|| format!("creating {}", dir.display()))?;
        std::fs::write(&path, &unit).with_context(|| format!("writing {}", path.display()))?;
        println!("wrote {}", path.display());
    }
    println!("daemon: {}", spec.exe.display());
    match dirs::data_dir().context("cannot find your data folder") {
        Ok(data) => match write_desktop_entry(&data, &spec.exe) {
            Ok((path, true)) => {
                println!("wrote {} (Kute in your applications menu)", path.display())
            }
            Ok((_, false)) => {}
            Err(e) => eprintln!("kute: no applications menu entry: {e:#}"),
        },
        Err(e) => eprintln!("kute: no applications menu entry: {e:#}"),
    }

    systemctl(&["daemon-reload"])?;
    systemctl(&["enable", UNIT])?;
    let status = ipc::socket_path()
        .ok()
        .and_then(|socket| ipc::request(&socket, &Request::Status).ok().flatten())
        .and_then(|response| match response {
            Response::Status { status } => Some(status),
            _ => None,
        });
    match plan_restart(is_active()?, write != Write::Same, status.as_ref()) {
        Restart::Start => {
            systemctl(&["start", UNIT])?;
            println!("started; follow its log with `kute log -f`");
        }
        Restart::Keep => println!("already running"),
        Restart::Now => {
            systemctl(&["restart", UNIT])?;
            println!("restarted with the new unit");
        }
        Restart::Later(why) => println!(
            "not restarted, since {why}; run `systemctl --user restart kute` when it is done"
        ),
        Restart::Foreign => println!(
            "a kute daemon is running outside systemd; stop it, then run \
             `systemctl --user start kute`"
        ),
    }
    Ok(())
}

/// Gives the daemon a config file to edit: the defaults, commented out, unless there is one.
fn write_default_config() -> Result<()> {
    let path = Config::default_path().context("cannot find your config folder")?;
    if Config::write_default(&path)? {
        println!(
            "wrote a default config to {}; every key in it is commented out, so uncomment \
             one to change it",
            path.display()
        );
    } else {
        println!("config: {}", path.display());
    }
    Ok(())
}

/// `kute service uninstall`: stops and disables the service and removes the unit kute wrote.
/// A unit written by hand is only disabled.
pub fn uninstall() -> Result<()> {
    if cfg!(target_os = "macos") {
        return crate::launchd::uninstall();
    }
    let path = unit_path()?;
    let text = match std::fs::read_to_string(&path) {
        Ok(text) => text,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            println!("no {} to remove", path.display());
            return Ok(());
        }
        Err(e) => return Err(e).with_context(|| format!("reading {}", path.display())),
    };
    systemctl(&["disable", "--now", UNIT])?;
    if let Some(data) = dirs::data_dir()
        && remove_desktop_entry(&data)?
    {
        println!("removed {}", desktop_entry_path(&data).display());
    }
    if text.starts_with(MARKER) {
        std::fs::remove_file(&path).with_context(|| format!("removing {}", path.display()))?;
        systemctl(&["daemon-reload"])?;
        println!("stopped kute and removed {}", path.display());
    } else {
        println!(
            "stopped and disabled kute; {} wasn't written by kute, so it stays",
            path.display()
        );
    }
    Ok(())
}

/// `kute log`: the daemon's recent log, from the journal on Linux and from the launchd
/// agent's log file on macOS. Runs `journalctl` or `tail` in place of kute, so its pager,
/// colours and Ctrl-C behave as they do when run by hand.
pub fn log(lines: u32, follow: bool) -> Result<()> {
    use std::os::unix::process::CommandExt;
    let mut command = if cfg!(target_os = "macos") {
        let path = crate::launchd::log_path()?;
        if !path.exists() {
            bail!(
                "no log at {} yet; it appears once `kute service install` starts the daemon",
                path.display()
            );
        }
        log_command(Logger::Tail(&path), lines, follow)
    } else {
        log_command(Logger::Journal, lines, follow)
    };
    let program = command.get_program().to_string_lossy().into_owned();
    // exec returns only when it fails.
    let err = command.exec();
    Err(err).with_context(|| format!("running {program}"))
}

/// Where `kute log` reads the daemon's log from.
#[derive(Debug, Clone, Copy)]
enum Logger<'a> {
    /// The systemd user journal of [`UNIT`].
    Journal,
    /// A file the daemon writes to (the launchd agent's log).
    Tail(&'a Path),
}

fn log_command(logger: Logger, lines: u32, follow: bool) -> Command {
    let lines = lines.to_string();
    match logger {
        Logger::Journal => {
            let mut c = Command::new("journalctl");
            c.args(["--user", "--unit", UNIT, "--lines", &lines]);
            if follow {
                c.arg("--follow");
            }
            c
        }
        Logger::Tail(path) => {
            let mut c = Command::new("tail");
            c.args(["-n", &lines]);
            if follow {
                // -F keeps following when the file is replaced.
                c.arg("-F");
            }
            c.arg(path);
            c
        }
    }
}

fn systemctl(args: &[&str]) -> Result<()> {
    let status = Command::new("systemctl")
        .arg("--user")
        .args(args)
        .status()
        .context("running systemctl (is systemd running?)")?;
    if !status.success() {
        bail!("`systemctl --user {}` failed ({status})", args.join(" "));
    }
    Ok(())
}

fn is_active() -> Result<bool> {
    let status = Command::new("systemctl")
        .args(["--user", "--quiet", "is-active", UNIT])
        .status()
        .context("running systemctl (is systemd running?)")?;
    Ok(status.success())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn status(phase: Phase, running_job: Option<&str>) -> Status {
        Status {
            phase,
            paused: false,
            session: Some("2026-10-08T090312".into()),
            app: None,
            queued: 0,
            retrying: 0,
            quitting: false,
            running_job: running_job.map(Into::into),
        }
    }

    #[test]
    fn the_launcher_entry_starts_this_kute() {
        let entry = desktop_entry(Path::new("/home/alex/.cargo/bin/kute"));
        assert!(entry.starts_with(MARKER), "{entry}");
        for line in [
            "[Desktop Entry]",
            "Type=Application",
            "Name=Kute",
            "Exec=/home/alex/.cargo/bin/kute start",
            "Icon=kute-listening-symbolic",
            "Terminal=false",
            "Categories=AudioVideo;Audio;Recorder;",
        ] {
            assert!(entry.lines().any(|l| l == line), "no {line:?} in {entry}");
        }
        // A space, a quote and a backslash: quoted, escaped, then escaped as a string.
        let entry = desktop_entry(Path::new("/home/alex/My Apps/k\"u\\te"));
        assert!(
            entry
                .lines()
                .any(|l| l == r#"Exec="/home/alex/My Apps/k\\"u\\\\te" start"#),
            "{entry}"
        );
        assert_eq!(exec_arg("/opt/100%/kute"), "/opt/100%%/kute");
    }

    #[test]
    fn install_writes_the_launcher_entry_and_uninstall_removes_it() {
        let data = tempfile::tempdir().unwrap();
        let exe = Path::new("/home/alex/.cargo/bin/kute");
        let (path, changed) = write_desktop_entry(data.path(), exe).unwrap();
        assert!(changed);
        assert_eq!(path, data.path().join("applications/kute.desktop"));
        assert_eq!(std::fs::read_to_string(&path).unwrap(), desktop_entry(exe));
        assert!(
            data.path()
                .join("icons/hicolor/scalable/apps/kute-listening-symbolic.svg")
                .exists()
        );
        assert!(!write_desktop_entry(data.path(), exe).unwrap().1);
        assert!(
            write_desktop_entry(data.path(), Path::new("/usr/bin/kute"))
                .unwrap()
                .1
        );

        assert!(remove_desktop_entry(data.path()).unwrap());
        assert!(!path.exists());
        assert!(!remove_desktop_entry(data.path()).unwrap());

        // One written by hand is neither replaced nor removed.
        std::fs::write(&path, "[Desktop Entry]\nName=Mine\n").unwrap();
        assert!(write_desktop_entry(data.path(), exe).is_err());
        assert!(!remove_desktop_entry(data.path()).unwrap());
        assert!(path.exists());
    }

    #[test]
    fn start_uses_the_service_when_there_is_one() {
        let running = status(Phase::Idle, None);
        assert_eq!(plan_start(Some(&running), true), Start::Running);
        assert_eq!(plan_start(Some(&running), false), Start::Running);
        assert_eq!(plan_start(None, true), Start::Service);
        assert_eq!(plan_start(None, false), Start::Spawn);
        let quitting = Status {
            quitting: true,
            ..running
        };
        assert_eq!(plan_start(Some(&quitting), true), Start::AfterQuit);
    }

    #[test]
    fn waiting_polls_until_found_or_out_of_time() {
        let tick = Duration::from_millis(1);
        let mut calls = 0;
        let found = wait_for(Duration::from_secs(5), tick, || {
            calls += 1;
            (calls == 3).then_some("gone")
        });
        assert_eq!((found, calls), (Some("gone"), 3));
        assert_eq!(
            wait_for(Duration::from_millis(20), tick, || None::<()>),
            None
        );
    }

    #[test]
    fn a_background_daemon_that_exits_at_once_is_an_error() {
        use std::os::unix::process::ExitStatusExt;
        use std::process::ExitStatus;
        let tick = Duration::from_millis(1);
        let wait = Duration::from_secs(5);
        // It answers: started.
        let mut polls = 0;
        assert!(
            await_startup(
                wait,
                tick,
                || None,
                || {
                    polls += 1;
                    polls == 2
                }
            )
            .unwrap()
        );
        // It exits before answering: the error says how to see why.
        let err = await_startup(wait, tick, || Some(ExitStatus::from_raw(1 << 8)), || false)
            .unwrap_err()
            .to_string();
        assert!(err.contains("exited at once"), "{err}");
        assert!(err.contains("run `kute daemon` in a terminal"), "{err}");
        // Still running but not answering yet: not an error.
        assert!(!await_startup(Duration::from_millis(20), tick, || None, || false).unwrap());
    }

    #[test]
    fn log_reads_the_journal_of_the_unit() {
        let command = log_command(Logger::Journal, 20, false);
        assert_eq!(command.get_program(), "journalctl");
        let args: Vec<_> = command.get_args().collect();
        assert_eq!(args, ["--user", "--unit", UNIT, "--lines", "20"]);

        let command = log_command(Logger::Journal, 5, true);
        let args: Vec<_> = command.get_args().collect();
        assert_eq!(args, ["--user", "--unit", UNIT, "--lines", "5", "--follow"]);
    }

    #[test]
    fn log_tails_the_agent_log_file() {
        let path = Path::new("/Users/alex/Library/Logs/kute.log");
        let command = log_command(Logger::Tail(path), 20, false);
        assert_eq!(command.get_program(), "tail");
        let args: Vec<_> = command.get_args().collect();
        assert_eq!(args, [OsStr::new("-n"), "20".as_ref(), path.as_os_str()]);

        let command = log_command(Logger::Tail(path), 100, true);
        let args: Vec<_> = command.get_args().collect();
        assert_eq!(
            args,
            [
                OsStr::new("-n"),
                "100".as_ref(),
                "-F".as_ref(),
                path.as_os_str()
            ]
        );
    }

    #[test]
    fn the_unit_runs_the_given_binary_with_the_given_path() {
        let unit = UnitSpec {
            exe: "/nix/store/abc-kute-0.1.0/bin/kute".into(),
            path: "/home/alex/.local/bin:/usr/bin".into(),
            env_file: env_file(
                Path::new("/home/alex/.config/kute/env"),
                Path::new("/home/alex"),
            ),
        }
        .render();
        assert!(unit.starts_with(MARKER), "{unit}");
        assert!(unit.contains("\nExecStart=/nix/store/abc-kute-0.1.0/bin/kute daemon\n"));
        assert!(unit.contains("\nEnvironment=PATH=/home/alex/.local/bin:/usr/bin\n"));
        assert!(unit.contains("\nEnvironmentFile=-%h/.config/kute/env\n"));
        assert!(unit.contains("\nWantedBy=default.target\n"));
    }

    #[test]
    fn odd_characters_are_quoted_for_systemd() {
        assert_eq!(quote("/usr/bin/kute"), "/usr/bin/kute");
        assert_eq!(quote("/opt/50%/kute"), "/opt/50%%/kute");
        assert_eq!(quote("/home/a b/kute"), "\"/home/a b/kute\"");
        assert_eq!(quote(r#"/x/"y"\z"#), r#""/x/\"y\"\\z""#);
    }

    #[test]
    fn the_path_puts_user_bins_first_without_duplicates() {
        let path = daemon_path(
            OsStr::new("/run/current-system/sw/bin:relative:/home/alex/.cargo/bin::/usr/bin"),
            Path::new("/home/alex"),
            Some(Path::new("/home/alex/.nix-profile/bin")),
        );
        assert_eq!(
            path,
            "/home/alex/.local/bin:/home/alex/.cargo/bin:/home/alex/.nix-profile/bin:\
             /run/current-system/sw/bin:/usr/bin"
        );
    }

    #[test]
    fn the_path_always_has_usr_bin() {
        let path = daemon_path(OsStr::new(""), Path::new("/home/alex"), None);
        assert_eq!(path, "/home/alex/.local/bin:/home/alex/.cargo/bin:/usr/bin");
    }

    #[test]
    fn app_bundle_executables_are_detected() {
        assert!(is_app_bundle_exe(Path::new(
            "/Applications/Kute.app/Contents/MacOS/kute"
        )));
        assert!(!is_app_bundle_exe(Path::new("/opt/homebrew/bin/kute")));
    }

    #[test]
    fn a_link_to_the_running_binary_is_kept() {
        let tmp = tempfile::tempdir().unwrap();
        let bin = tmp.path().join("bin");
        std::fs::create_dir(&bin).unwrap();
        let exe = std::env::current_exe().unwrap();
        std::os::unix::fs::symlink(&exe, bin.join("kute")).unwrap();
        let found = daemon_exe(Some(OsStr::new("kute")), bin.as_os_str()).unwrap();
        assert_eq!(found, bin.join("kute"));
    }

    #[test]
    fn a_name_that_leads_elsewhere_gives_the_running_binary() {
        let tmp = tempfile::tempdir().unwrap();
        std::fs::write(tmp.path().join("kute"), "#!/bin/sh\n").unwrap();
        let found = daemon_exe(Some(OsStr::new("kute")), tmp.path().as_os_str()).unwrap();
        assert_eq!(
            found,
            std::env::current_exe().unwrap().canonicalize().unwrap()
        );
    }

    #[test]
    fn a_hand_written_unit_needs_force() {
        let ours = UnitSpec {
            exe: "/usr/bin/kute".into(),
            path: "/usr/bin".into(),
            env_file: "/etc/kute/env".into(),
        }
        .render();
        let theirs = "[Unit]\nDescription=kute\n";
        assert_eq!(plan_write(None, &ours, false).unwrap(), Write::Create);
        assert_eq!(plan_write(Some(&ours), &ours, false).unwrap(), Write::Same);
        let older = ours.replace("/usr/bin/kute", "/home/alex/.cargo/bin/kute");
        assert_eq!(
            plan_write(Some(&older), &ours, false).unwrap(),
            Write::Update
        );
        let err = plan_write(Some(theirs), &ours, false).unwrap_err();
        assert!(err.to_string().contains("--force"), "{err}");
        assert_eq!(
            plan_write(Some(theirs), &ours, true).unwrap(),
            Write::Replace
        );
    }

    #[test]
    fn a_busy_daemon_is_not_restarted() {
        let idle = status(Phase::Idle, None);
        let recording = status(Phase::Recording, None);
        let working = status(Phase::Idle, Some("process 2026-10-08T090312"));
        assert_eq!(plan_restart(false, true, None), Restart::Start);
        assert_eq!(plan_restart(false, true, Some(&idle)), Restart::Foreign);
        assert_eq!(plan_restart(true, false, Some(&recording)), Restart::Keep);
        assert_eq!(plan_restart(true, true, Some(&idle)), Restart::Now);
        assert_eq!(plan_restart(true, true, None), Restart::Now);
        assert_eq!(
            plan_restart(true, true, Some(&recording)),
            Restart::Later("it may be recording a call (recording, 2026-10-08T090312)".into())
        );
        assert_eq!(
            plan_restart(true, true, Some(&status(Phase::Tentative, None))),
            Restart::Later("it may be recording a call (tentative, 2026-10-08T090312)".into())
        );
        assert_eq!(
            plan_restart(true, true, Some(&working)),
            Restart::Later("it is running process 2026-10-08T090312".into())
        );
    }
}
