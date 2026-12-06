//! `kute service install` and `uninstall` on macOS: a launchd agent that runs `kute daemon`
//! at login, in `~/Library/LaunchAgents`.
//!
//! macOS grants Microphone and System Audio Recording to the app that runs kute. Installed
//! from `Kute.app`'s own binary, the agent runs inside that bundle and the permissions are
//! Kute's; installed from a plain binary, macOS asks on behalf of whatever it holds
//! responsible, which may be nothing it can show a prompt for.

use crate::ipc::{self, Request, Response};
use crate::service::{Restart, UnitSpec, is_app_bundle_exe, plan_restart};
use anyhow::{Context, Result, bail};
use std::path::{Path, PathBuf};
use std::process::Command;

/// The agent's label, as `launchctl` knows it.
pub const LABEL: &str = "kute";

/// A comment in every agent kute writes. One without it was written by hand.
const MARKER: &str = "Written by `kute service install`; it rewrites this file.";

/// `~/Library/LaunchAgents/kute.plist`.
pub fn agent_path() -> Result<PathBuf> {
    let home = dirs::home_dir().context("cannot find your home folder")?;
    Ok(home
        .join("Library/LaunchAgents")
        .join(format!("{LABEL}.plist")))
}

/// Where the daemon's output goes: `~/Library/Logs/kute.log`.
pub fn log_path() -> Result<PathBuf> {
    let home = dirs::home_dir().context("cannot find your home folder")?;
    Ok(home.join("Library/Logs/kute.log"))
}

fn xml_escape(text: &str) -> String {
    text.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
}

/// The agent's plist. It restarts the daemon when it fails, and runs it as interactive in the
/// Aqua GUI session so macOS doesn't throttle recordings and can show TCC permission prompts.
pub fn render(spec: &UnitSpec, log: &Path) -> String {
    render_with_bundle(spec, log, bundle_id_for_exe(&spec.exe).as_deref())
}

fn render_with_bundle(spec: &UnitSpec, log: &Path, bundle_id: Option<&str>) -> String {
    let exe = xml_escape(&spec.exe.to_string_lossy());
    let path = xml_escape(&spec.path);
    let log = xml_escape(&log.to_string_lossy());
    let associated = match bundle_id {
        Some(id) => format!(
            "\t<key>AssociatedBundleIdentifiers</key>\n\t<string>{}</string>\n",
            xml_escape(id)
        ),
        None => String::new(),
    };
    format!(
        r#"<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<!-- {MARKER} -->
<plist version="1.0">
<dict>
	<key>Label</key>
	<string>{LABEL}</string>
{associated}	<key>ProgramArguments</key>
	<array>
		<string>{exe}</string>
		<string>daemon</string>
	</array>
	<key>EnvironmentVariables</key>
	<dict>
		<key>PATH</key>
		<string>{path}</string>
	</dict>
	<key>LimitLoadToSessionType</key>
	<string>Aqua</string>
	<key>RunAtLoad</key>
	<true/>
	<key>KeepAlive</key>
	<dict>
		<key>SuccessfulExit</key>
		<false/>
	</dict>
	<key>ThrottleInterval</key>
	<integer>5</integer>
	<key>ProcessType</key>
	<string>Interactive</string>
	<key>StandardOutPath</key>
	<string>{log}</string>
	<key>StandardErrorPath</key>
	<string>{log}</string>
</dict>
</plist>
"#
    )
}

#[cfg(target_os = "macos")]
fn bundle_id_for_exe(exe: &Path) -> Option<String> {
    let bundle = crate::coreaudio::permissions::app_bundle_from_path(&exe.to_string_lossy())?;
    crate::coreaudio::permissions::bundle_identifier(&bundle)
}

#[cfg(not(target_os = "macos"))]
fn bundle_id_for_exe(_exe: &Path) -> Option<String> {
    None
}

/// `gui/<uid>`: the login session's launchd domain.
fn domain() -> String {
    // SAFETY: getuid has no preconditions.
    format!("gui/{}", unsafe { libc::getuid() })
}

fn launchctl(args: &[&str]) -> Result<std::process::Output> {
    Command::new("launchctl")
        .args(args)
        .output()
        .context("running launchctl")
}

fn is_loaded() -> Result<bool> {
    Ok(launchctl(&["print", &format!("{}/{LABEL}", domain())])?
        .status
        .success())
}

fn bootstrap(path: &Path) -> Result<()> {
    let out = launchctl(&["bootstrap", &domain(), &path.to_string_lossy()])?;
    if !out.status.success() {
        bail!(
            "`launchctl bootstrap` failed: {}",
            String::from_utf8_lossy(&out.stderr).trim()
        );
    }
    Ok(())
}

fn bootout() -> Result<()> {
    // Fails when the agent isn't loaded, which is fine.
    launchctl(&["bootout", &format!("{}/{LABEL}", domain())])?;
    Ok(())
}

/// `kute start` with the agent installed: loads it if launchd hasn't, or starts it again.
pub fn start() -> Result<()> {
    if !is_loaded()? {
        return bootstrap(&agent_path()?);
    }
    let out = launchctl(&["kickstart", &format!("{}/{LABEL}", domain())])?;
    if !out.status.success() {
        bail!(
            "`launchctl kickstart` failed: {}",
            String::from_utf8_lossy(&out.stderr).trim()
        );
    }
    Ok(())
}

pub fn install(spec: &UnitSpec, force: bool, print: bool) -> Result<()> {
    let log = log_path()?;
    let plist = render(spec, &log);
    if print {
        print!("{plist}");
        return Ok(());
    }
    let path = agent_path()?;
    let existing = match std::fs::read_to_string(&path) {
        Ok(text) => Some(text),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => None,
        Err(e) => return Err(e).with_context(|| format!("reading {}", path.display())),
    };
    let changed = existing.as_deref() != Some(plist.as_str());
    if let Some(old) = &existing
        && changed
        && !old.contains(MARKER)
    {
        if !force {
            bail!(
                "a {LABEL}.plist that kute didn't write is already installed; \
                 `kute service install --force` replaces it and keeps the old one as \
                 {LABEL}.plist.bak (`--print` shows the new one)"
            );
        }
        let backup = path.with_extension("plist.bak");
        std::fs::rename(&path, &backup)
            .with_context(|| format!("moving {} aside", path.display()))?;
        println!("kept the old agent as {}", backup.display());
    }
    if changed {
        let dir = path.parent().expect("the agent path has a folder");
        std::fs::create_dir_all(dir).with_context(|| format!("creating {}", dir.display()))?;
        std::fs::write(&path, &plist).with_context(|| format!("writing {}", path.display()))?;
        println!("wrote {}", path.display());
    }
    println!("daemon: {}", spec.exe.display());
    if !is_app_bundle_exe(&spec.exe) {
        println!(
            "note: this kute is not inside an app bundle, so macOS may not ask it for \
             Microphone and System Audio Recording; see docs/macos.md"
        );
    }

    let status = ipc::socket_path()
        .ok()
        .and_then(|socket| ipc::request(&socket, &Request::Status).ok().flatten())
        .and_then(|response| match response {
            Response::Status { status } => Some(status),
            _ => None,
        });
    match plan_restart(is_loaded()?, changed, status.as_ref()) {
        Restart::Start => {
            bootstrap(&path)?;
            println!("started; its log is {}", log.display());
        }
        Restart::Keep => println!("already running"),
        Restart::Now => {
            bootout()?;
            bootstrap(&path)?;
            println!("restarted with the new agent");
        }
        Restart::Later(why) => {
            println!("not restarted, since {why}; run `kute service install` again when it is done")
        }
        Restart::Foreign => println!(
            "a kute daemon is running outside launchd; stop it, then run \
             `kute service install` again"
        ),
    }
    Ok(())
}

pub fn uninstall() -> Result<()> {
    let path = agent_path()?;
    let text = match std::fs::read_to_string(&path) {
        Ok(text) => text,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            println!("no {} to remove", path.display());
            return Ok(());
        }
        Err(e) => return Err(e).with_context(|| format!("reading {}", path.display())),
    };
    bootout()?;
    if text.contains(MARKER) {
        std::fs::remove_file(&path).with_context(|| format!("removing {}", path.display()))?;
        println!("stopped kute and removed {}", path.display());
    } else {
        println!(
            "stopped kute; {} wasn't written by kute, so it stays",
            path.display()
        );
    }
    Ok(())
}

/// Reads `KEY=value` lines (blank lines and `#` comments skipped, optional quotes around
/// the value), as systemd's `EnvironmentFile=` does. launchd has nothing like it, so the
/// daemon reads the file itself.
pub fn parse_env_file(text: &str) -> Vec<(String, String)> {
    text.lines()
        .map(str::trim)
        .filter(|l| !l.is_empty() && !l.starts_with('#'))
        .filter_map(|l| {
            let (key, value) = l.split_once('=')?;
            let key = key
                .trim()
                .strip_prefix("export ")
                .unwrap_or(key.trim())
                .trim();
            let value = value.trim();
            let value = value
                .strip_prefix('"')
                .and_then(|v| v.strip_suffix('"'))
                .or_else(|| value.strip_prefix('\'').and_then(|v| v.strip_suffix('\'')))
                .unwrap_or(value);
            (!key.is_empty()).then(|| (key.to_string(), value.to_string()))
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_agent_runs_the_daemon_with_its_path() {
        let spec = UnitSpec {
            exe: "/Applications/Kute.app/Contents/MacOS/kute".into(),
            path: "/opt/homebrew/bin:/usr/bin".into(),
            env_file: String::new(),
        };
        let plist = render_with_bundle(
            &spec,
            Path::new("/Users/alex/Library/Logs/kute.log"),
            Some("io.github.thinkerdreamer.kute"),
        );
        assert!(plist.contains("<string>/Applications/Kute.app/Contents/MacOS/kute</string>"));
        assert!(plist.contains("<string>daemon</string>"));
        assert!(plist.contains("<string>/opt/homebrew/bin:/usr/bin</string>"));
        assert!(plist.contains("<key>LimitLoadToSessionType</key>\n\t<string>Aqua</string>"));
        assert!(plist.contains(
            "<key>AssociatedBundleIdentifiers</key>\n\t<string>io.github.thinkerdreamer.kute</string>"
        ));
        assert!(plist.contains(MARKER));
    }

    #[test]
    fn paths_are_escaped() {
        let spec = UnitSpec {
            exe: "/Users/alex/A&B/kute".into(),
            path: "/usr/bin".into(),
            env_file: String::new(),
        };
        assert!(render(&spec, Path::new("/tmp/l")).contains("/Users/alex/A&amp;B/kute"));
    }

    #[test]
    fn env_files_read_like_systemds() {
        let text = "# keys\nANTHROPIC_API_KEY=sk-1\n\nexport OPENAI_API_KEY=\"sk 2\"\nX='y'\nbad\n";
        assert_eq!(
            parse_env_file(text),
            [
                ("ANTHROPIC_API_KEY".to_string(), "sk-1".to_string()),
                ("OPENAI_API_KEY".to_string(), "sk 2".to_string()),
                ("X".to_string(), "y".to_string()),
            ]
        );
    }
}
