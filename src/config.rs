//! User configuration (`~/.config/kute/config.toml`). Every key has a default.

use anyhow::{Context, Result, bail};
use jiff::SignedDuration;
use serde::{Deserialize, Serialize};
use std::num::NonZeroUsize;
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, Default, Deserialize)]
#[serde(default)]
pub struct Config {
    pub user: UserConfig,
    pub labels: Labels,
    pub storage: StorageConfig,
    pub transcribe: TranscribeConfig,
    pub summary: SummaryConfig,
    pub search: SearchConfig,
    pub detect: DetectConfig,
    pub capture: CaptureConfig,
    pub notify: NotifyConfig,
    pub tray: TrayConfig,
    pub processing: ProcessingConfig,
    /// The file this config was read from, canonicalized; `None` for the defaults (no file).
    #[serde(skip)]
    pub source: Option<PathBuf>,
}

#[derive(Debug, Clone, Default, Deserialize)]
#[serde(default)]
pub struct UserConfig {
    /// Used in summary prompts as the person behind the "me" track.
    pub name: String,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(default)]
pub struct Labels {
    pub me: String,
    pub others: String,
}

impl Default for Labels {
    fn default() -> Self {
        Self {
            me: "Me".into(),
            others: "Others".into(),
        }
    }
}

#[derive(Debug, Clone, Default, Deserialize)]
#[serde(default)]
pub struct StorageConfig {
    pub dir: Option<PathBuf>,
    /// Keep each track's WAV after it is compressed to Opus, instead of deleting it.
    pub keep_wav: bool,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum TranscribeBackend {
    #[default]
    Whisper,
    Command,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(default)]
pub struct TranscribeConfig {
    /// `whisper` (built in) or `command` (a helper program, see `transcribe::command`).
    pub backend: TranscribeBackend,
    /// `command` backend: the program and its arguments.
    pub command: Vec<String>,
    /// `whisper` backend: a model name from `kute model list`, or a path to a ggml `.bin` file.
    pub model: String,
    /// `auto`, a Whisper language code such as `it` to force it, or several such as `ru,en`
    /// to detect among them. A session's own languages (`kute language`) win.
    pub language: String,
    /// Transcribe on the GPU. Unset: only on a discrete GPU (see `gpu::use_gpu`).
    pub gpu: Option<bool>,
    /// `whisper` backend: CPU threads. Unset: one per physical core (see
    /// `transcribe::whisper::threads`).
    pub threads: Option<NonZeroUsize>,
}

impl Default for TranscribeConfig {
    fn default() -> Self {
        Self {
            backend: TranscribeBackend::Whisper,
            command: Vec::new(),
            model: "large-v3-turbo".into(),
            language: "auto".into(),
            gpu: None,
            threads: None,
        }
    }
}

/// The config `kute service install` writes when there is none, with placeholders for the
/// defaults that depend on the platform or live elsewhere (see `Config::default_text`).
const DEFAULT_TEXT: &str = include_str!("default-config.toml");

/// The most `transcribe.threads` accepts; whisper.cpp takes the count as an `i32`.
const MAX_THREADS: usize = 1024;

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum SummaryBackend {
    #[default]
    None,
    Openai,
    Anthropic,
    Command,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(default)]
pub struct SummaryConfig {
    pub backend: SummaryBackend,
    /// `auto` (dominant language of the transcript) or a language code.
    pub language: String,
    pub min_words: usize,
    pub prompt: Option<PathBuf>,
    /// Notes for every summary, before a session's own (`kute notes`): names the
    /// transcript gets wrong, who people are, how to write the notes.
    pub notes: String,
    pub command: Vec<String>,
    pub timeout: SignedDuration,
    pub base_url: Option<String>,
    pub model: Option<String>,
    pub api_key_env: Option<String>,
}

impl Default for SummaryConfig {
    fn default() -> Self {
        Self {
            backend: SummaryBackend::None,
            language: "auto".into(),
            min_words: 80,
            prompt: None,
            notes: String::new(),
            command: Vec::new(),
            timeout: SignedDuration::from_secs(600),
            base_url: None,
            model: None,
            api_key_env: None,
        }
    }
}

#[derive(Debug, Clone, Deserialize)]
#[serde(default)]
pub struct SearchConfig {
    /// The sentence encoder for semantic search (`kute model list`), or `none` for keyword
    /// search only.
    pub model: String,
}

impl Default for SearchConfig {
    fn default() -> Self {
        Self {
            model: crate::semantic::model::DEFAULT_MODEL.into(),
        }
    }
}

/// When the daemon starts and stops recording, and how it splits conversations.
#[derive(Debug, Clone, Deserialize)]
#[serde(default)]
pub struct DetectConfig {
    /// A call must be live this long before a session starts.
    pub min_duration: SignedDuration,
    /// How long the call may be gone before the session stops.
    pub stop_grace: SignedDuration,
    /// Silence on both tracks that ends a conversation.
    pub conversation_gap: SignedDuration,
    pub ignore_apps: Vec<String>,
    /// When set, only these apps trigger a recording.
    pub allow_apps: Option<Vec<String>>,
    /// Screen and sound recorders (`detect::RECORDERS`, such as OBS) never start a session
    /// or keep one alive. Off when `allow_apps` is set, which then decides alone.
    pub ignore_recorders: bool,
    /// A manual session that a call joins (its mic open for `min_duration`) ends with that
    /// call, like an automatic one.
    pub end_manual: bool,
}

impl Default for DetectConfig {
    fn default() -> Self {
        Self {
            min_duration: SignedDuration::from_secs(20),
            stop_grace: SignedDuration::from_secs(15),
            conversation_gap: SignedDuration::from_mins(5),
            ignore_apps: Vec::new(),
            allow_apps: None,
            ignore_recorders: true,
            end_manual: true,
        }
    }
}

#[derive(Debug, Clone, Default, Deserialize)]
#[serde(default)]
pub struct CaptureConfig {
    /// A substring of the microphone's name; the default source when unset.
    pub mic: Option<String>,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(default)]
pub struct NotifyConfig {
    /// The command that opens a summary when its notification is clicked; the file's path is
    /// added as the last argument.
    pub open: Vec<String>,
}

/// `notify.open`'s default: the desktop's own way to open a file or folder.
pub const DEFAULT_OPEN: &str = if cfg!(target_os = "macos") {
    "open"
} else {
    "xdg-open"
};

impl Default for NotifyConfig {
    fn default() -> Self {
        Self {
            open: vec![DEFAULT_OPEN.into()],
        }
    }
}

/// The tray icon the daemon shows.
#[derive(Debug, Clone, Deserialize)]
#[serde(default)]
pub struct TrayConfig {
    pub enabled: bool,
}

impl Default for TrayConfig {
    fn default() -> Self {
        Self { enabled: true }
    }
}

/// How the daemon's worker shares the machine with the call it is recording.
#[derive(Debug, Clone, Default, Deserialize)]
#[serde(default)]
pub struct ProcessingConfig {
    /// Hold transcriptions and summaries until the recording ends, instead of starting on
    /// each conversation as soon as it closes. Edits (title, notes, languages) still run.
    pub wait_for_recording_end: bool,
    /// Run the worker at the lowest CPU and I/O priority (nice 19, idle I/O class), so it
    /// gets only the time other programs leave over.
    pub low_priority: bool,
}

impl Config {
    pub fn default_path() -> Option<PathBuf> {
        dirs::config_dir().map(|d| d.join("kute").join("config.toml"))
    }

    /// Loads `path`, or the default path. A missing default file means "all defaults";
    /// a missing explicit file is an error.
    pub fn load(path: Option<&Path>) -> Result<Config> {
        let path = match path {
            Some(p) => {
                if !p.is_file() {
                    bail!("config file {} does not exist", p.display());
                }
                p.to_path_buf()
            }
            None => match Self::default_path() {
                Some(p) if p.is_file() => p,
                _ => return Ok(Config::default()),
            },
        };
        let text = std::fs::read_to_string(&path)
            .with_context(|| format!("reading {}", path.display()))?;
        let mut config =
            Self::parse(&text).with_context(|| format!("parsing {}", path.display()))?;
        config.source = Some(std::fs::canonicalize(&path).unwrap_or(path));
        Ok(config)
    }

    pub fn parse(text: &str) -> Result<Config> {
        let config: Config = toml::from_str(text)?;
        crate::transcribe::parse_languages(&config.transcribe.language)
            .context("transcribe.language")?;
        if let Some(n) = config.transcribe.threads
            && n.get() > MAX_THREADS
        {
            bail!("transcribe.threads = {n} is more than {MAX_THREADS}");
        }
        if config.search.model != "none"
            && crate::semantic::model::find(&config.search.model).is_none()
        {
            bail!(
                "unknown search.model {:?}; use one of {}",
                config.search.model,
                crate::semantic::model::known_names()
            );
        }
        if config.transcribe.backend == TranscribeBackend::Command
            && config.transcribe.command.is_empty()
        {
            bail!(
                "transcribe.backend = \"command\" needs transcribe.command, e.g. [\"~/kute-qwen/.venv/bin/python\", \"kute-qwen3-asr.py\"]"
            );
        }
        Ok(config)
    }

    /// The commented-out config that `write_default` writes: every key with its default.
    pub fn default_text() -> String {
        DEFAULT_TEXT
            .replace("@SEARCH_MODEL@", crate::semantic::model::DEFAULT_MODEL)
            .replace("@OPEN@", DEFAULT_OPEN)
    }

    /// Writes `default_text` to `path` unless a file is already there. Returns whether it
    /// wrote one.
    pub fn write_default(path: &Path) -> Result<bool> {
        if let Some(dir) = path.parent() {
            std::fs::create_dir_all(dir).with_context(|| format!("creating {}", dir.display()))?;
        }
        let mut file = match std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(path)
        {
            Ok(file) => file,
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => return Ok(false),
            Err(e) => return Err(e).with_context(|| format!("creating {}", path.display())),
        };
        std::io::Write::write_all(&mut file, Self::default_text().as_bytes())
            .with_context(|| format!("writing {}", path.display()))?;
        Ok(true)
    }

    pub fn data_dir(&self) -> Result<PathBuf> {
        match &self.storage.dir {
            Some(d) => Ok(expand_tilde(d)),
            None => dirs::data_dir()
                .map(|d| d.join("kute"))
                .context("no XDG data directory found; set storage.dir in the config"),
        }
    }
}

/// Expands a leading `~` to the home directory.
/// Sets `[transcribe] <key>` in the config file, keeping its comments and layout, and creates
/// the file when there is none.
pub fn write_transcribe_setting(
    path: &Path,
    key: &str,
    value: impl Into<toml_edit::Value>,
) -> Result<()> {
    let text = match std::fs::read_to_string(path) {
        Ok(text) => text,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => String::new(),
        Err(e) => return Err(e).with_context(|| format!("reading {}", path.display())),
    };
    let updated = set_transcribe_key(&text, key, value)
        .with_context(|| format!("editing {}", path.display()))?;
    if let Some(dir) = path.parent() {
        std::fs::create_dir_all(dir).with_context(|| format!("creating {}", dir.display()))?;
    }
    crate::store::write_atomic(path, updated.as_bytes())
}

fn set_transcribe_key(text: &str, key: &str, value: impl Into<toml_edit::Value>) -> Result<String> {
    let mut doc: toml_edit::DocumentMut = text.parse()?;
    let table = doc
        .entry("transcribe")
        .or_insert_with(toml_edit::table)
        .as_table_like_mut()
        .context("`transcribe` is not a table")?;
    table.insert(key, toml_edit::value(value));
    let updated = doc.to_string();
    // Never leave behind a config that kute can't read.
    Config::parse(&updated)?;
    Ok(updated)
}

pub fn expand_tilde(p: &Path) -> PathBuf {
    if let Ok(rest) = p.strip_prefix("~")
        && let Some(home) = dirs::home_dir()
    {
        return home.join(rest);
    }
    p.to_path_buf()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn set_transcribe_key_keeps_comments_and_other_keys() {
        let text = "# my config\n[transcribe]\nmodel = \"small\" # fast\ngpu = true\n\n\
                    [summary]\nbackend = \"none\"\n";
        let out = set_transcribe_key(text, "gpu", false).unwrap();
        assert_eq!(
            out,
            "# my config\n[transcribe]\nmodel = \"small\" # fast\ngpu = false\n\n\
             [summary]\nbackend = \"none\"\n"
        );
    }

    #[test]
    fn set_transcribe_key_adds_the_key_and_the_table() {
        let out = set_transcribe_key("[transcribe]\nmodel = \"small\"\n", "gpu", false).unwrap();
        assert_eq!(Config::parse(&out).unwrap().transcribe.gpu, Some(false));
        assert_eq!(Config::parse(&out).unwrap().transcribe.model, "small");

        let out = set_transcribe_key("[user]\nname = \"Alex\"\n", "gpu", false).unwrap();
        let config = Config::parse(&out).unwrap();
        assert_eq!(config.transcribe.gpu, Some(false));
        assert_eq!(config.user.name, "Alex");

        let out = set_transcribe_key("", "gpu", true).unwrap();
        assert_eq!(Config::parse(&out).unwrap().transcribe.gpu, Some(true));
    }

    #[test]
    fn set_transcribe_key_works_on_an_inline_table() {
        let out = set_transcribe_key("transcribe = { model = \"small\" }\n", "gpu", false).unwrap();
        let config = Config::parse(&out).unwrap();
        assert_eq!(config.transcribe.gpu, Some(false));
        assert_eq!(config.transcribe.model, "small");
    }

    #[test]
    fn write_transcribe_setting_creates_the_file() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("kute").join("config.toml");
        write_transcribe_setting(&path, "gpu", false).unwrap();
        let config = Config::load(Some(&path)).unwrap();
        assert_eq!(config.transcribe.gpu, Some(false));
    }

    #[test]
    fn set_transcribe_key_sets_a_string() {
        let out = set_transcribe_key("[transcribe]\ngpu = true\n", "model", "small").unwrap();
        assert_eq!(out, "[transcribe]\ngpu = true\nmodel = \"small\"\n");
        assert!(
            set_transcribe_key("", "model", 3).is_err(),
            "kute can't read the result"
        );
    }

    #[test]
    fn empty_file_gives_defaults() {
        let c = Config::parse("").unwrap();
        assert_eq!(c.labels.me, "Me");
        assert_eq!(c.labels.others, "Others");
        assert_eq!(c.transcribe.model, "large-v3-turbo");
        assert_eq!(c.transcribe.language, "auto");
        assert_eq!(c.transcribe.gpu, None);
        assert_eq!(c.summary.backend, SummaryBackend::None);
        assert_eq!(c.summary.language, "auto");
        assert_eq!(c.summary.min_words, 80);
        assert_eq!(c.summary.timeout, jiff::SignedDuration::from_secs(600));
        assert!(c.storage.dir.is_none());
        assert_eq!(c.search.model, "multilingual-e5-small");
    }

    #[test]
    fn search_model_must_be_known_or_none() {
        assert!(Config::parse("[search]\nmodel = \"bge-m3\"").is_ok());
        assert!(Config::parse("[search]\nmodel = \"none\"").is_ok());
        let err = Config::parse("[search]\nmodel = \"e5\"").unwrap_err();
        assert!(
            format!("{err:#}").contains("multilingual-e5-small"),
            "{err:#}"
        );
    }

    #[test]
    fn out_of_range_transcribe_threads_is_an_error() {
        assert!(Config::parse("[transcribe]\nthreads = 0").is_err());
        assert!(Config::parse("[transcribe]\nthreads = 4294967296").is_err());
        assert!(Config::parse("[transcribe]\nthreads = 1024").is_ok());
    }

    #[test]
    fn full_example_parses() {
        let c = Config::parse(
            r#"
            [user]
            name = "Alex"
            [labels]
            me = "Alex"
            others = "Team"
            [storage]
            dir = "~/Calls"
            [transcribe]
            model = "small"
            language = "it"
            gpu = false
            threads = 6
            [summary]
            backend = "command"
            command = ["claude", "-p"]
            language = "en"
            min_words = 10
            timeout = "2m"
            "#,
        )
        .unwrap();
        assert_eq!(c.user.name, "Alex");
        assert_eq!(c.labels.others, "Team");
        assert_eq!(c.transcribe.model, "small");
        assert_eq!(c.transcribe.gpu, Some(false));
        assert_eq!(c.transcribe.threads, NonZeroUsize::new(6));
        assert_eq!(c.summary.backend, SummaryBackend::Command);
        assert_eq!(c.summary.command, vec!["claude", "-p"]);
        assert_eq!(c.summary.timeout, jiff::SignedDuration::from_secs(120));
        let home = dirs::home_dir().unwrap();
        assert_eq!(c.data_dir().unwrap(), home.join("Calls"));
    }

    #[test]
    fn transcribe_language_takes_several_codes() {
        let c = Config::parse("[transcribe]\nlanguage = \"ru,en\"").unwrap();
        assert_eq!(c.transcribe.language, "ru,en");
        let err = Config::parse("[transcribe]\nlanguage = \"xx\"").unwrap_err();
        assert!(
            format!("{err:#}").contains("transcribe.language"),
            "{err:#}"
        );
    }

    #[test]
    fn transcribe_backend() {
        let c = Config::parse("").unwrap();
        assert_eq!(c.transcribe.backend, TranscribeBackend::Whisper);
        let c = Config::parse(
            "[transcribe]\nbackend = \"command\"\ncommand = [\"python3\", \"asr.py\"]\n",
        )
        .unwrap();
        assert_eq!(c.transcribe.backend, TranscribeBackend::Command);
        assert_eq!(c.transcribe.command, ["python3", "asr.py"]);
        let err = Config::parse("[transcribe]\nbackend = \"command\"\n").unwrap_err();
        assert!(format!("{err:#}").contains("transcribe.command"), "{err:#}");
    }

    #[test]
    fn unknown_backend_is_an_error() {
        let err = Config::parse("[summary]\nbackend = \"gpt\"").unwrap_err();
        assert!(format!("{err:#}").contains("gpt"), "{err:#}");
    }

    #[test]
    fn missing_default_file_is_fine_but_missing_explicit_file_is_not() {
        let tmp = tempfile::tempdir().unwrap();
        let missing = tmp.path().join("nope.toml");
        assert!(Config::load(Some(&missing)).is_err());
    }

    #[test]
    fn expand_tilde_only_touches_leading_tilde() {
        let home = dirs::home_dir().unwrap();
        assert_eq!(expand_tilde(Path::new("~/a/b")), home.join("a/b"));
        assert_eq!(expand_tilde(Path::new("/x/~/y")), PathBuf::from("/x/~/y"));
    }

    #[test]
    fn the_tray_is_on_unless_turned_off() {
        assert!(Config::parse("").unwrap().tray.enabled);
        assert!(
            !Config::parse("[tray]\nenabled = false\n")
                .unwrap()
                .tray
                .enabled
        );
    }

    #[test]
    fn notify_open_defaults_to_the_desktops_opener() {
        assert_eq!(Config::parse("").unwrap().notify.open, [DEFAULT_OPEN]);
        let c = Config::parse("[notify]\nopen = [\"kate\"]\n").unwrap();
        assert_eq!(c.notify.open, ["kate"]);
    }

    #[test]
    fn detect_and_capture_defaults() {
        let c = Config::parse("").unwrap();
        assert_eq!(c.detect.min_duration, SignedDuration::from_secs(20));
        assert_eq!(c.detect.stop_grace, SignedDuration::from_secs(15));
        assert_eq!(c.detect.conversation_gap, SignedDuration::from_mins(5));
        assert!(c.detect.ignore_apps.is_empty() && c.detect.allow_apps.is_none());
        assert!(c.detect.end_manual);
        assert!(c.detect.ignore_recorders);
        assert!(
            !Config::parse("[detect]\nend_manual = false\n")
                .unwrap()
                .detect
                .end_manual
        );
        assert!(c.capture.mic.is_none());
    }

    #[test]
    fn processing_starts_right_away_at_normal_priority_unless_set() {
        let c = Config::parse("").unwrap();
        assert!(!c.processing.wait_for_recording_end && !c.processing.low_priority);
        let c = Config::parse("[processing]\nwait_for_recording_end = true\nlow_priority = true\n")
            .unwrap();
        assert!(c.processing.wait_for_recording_end && c.processing.low_priority);
    }

    #[test]
    fn detect_values_parse() {
        let c = Config::parse(
            "[detect]\nmin_duration = \"30s\"\nconversation_gap = \"2m\"\nallow_apps = [\"Jitsi Meet\"]\n[capture]\nmic = \"USB\"\n",
        )
        .unwrap();
        assert_eq!(c.detect.min_duration, SignedDuration::from_secs(30));
        assert_eq!(c.detect.conversation_gap, SignedDuration::from_mins(2));
        assert_eq!(
            c.detect.allow_apps.as_deref(),
            Some(&["Jitsi Meet".to_string()][..])
        );
        assert_eq!(c.capture.mic.as_deref(), Some("USB"));
    }

    #[test]
    fn keep_wav_parses_and_defaults_off() {
        assert!(!Config::default().storage.keep_wav);
        let c = Config::parse("[storage]\nkeep_wav = true\n").unwrap();
        assert!(c.storage.keep_wav);
    }

    #[test]
    fn default_text_parses_to_the_defaults() {
        let text = Config::default_text();
        assert!(!text.contains('@'), "a placeholder is left: {text}");
        let c = Config::parse(&text).unwrap();
        assert_eq!(format!("{c:?}"), format!("{:?}", Config::default()));
    }

    /// Uncommenting every `# key = value` line gives the defaults, except for the keys that
    /// are unset by default, which show an example instead.
    #[test]
    fn default_text_shows_the_defaults() {
        let uncommented: String = Config::default_text()
            .lines()
            .map(|line| match line.strip_prefix("# ") {
                Some(rest) if is_key_line(rest) => rest,
                _ => line,
            })
            .map(|line| format!("{line}\n"))
            .collect();
        let c = Config::parse(&uncommented).unwrap();
        let mut expected = Config::default();
        expected.storage.dir = Some("~/Calls".into());
        expected.detect.allow_apps = Some(vec!["zoom".into(), "firefox".into()]);
        expected.capture.mic = Some("USB".into());
        expected.transcribe.gpu = Some(true);
        expected.transcribe.threads = NonZeroUsize::new(4);
        expected.transcribe.command = vec![
            "~/kute-qwen/.venv/bin/python".into(),
            "~/kute-qwen/kute-qwen3-asr.py".into(),
        ];
        expected.summary.command = vec!["claude".into(), "-p".into()];
        expected.summary.model = Some("qwen3:8b".into());
        expected.summary.base_url = Some("http://localhost:11434/v1".into());
        expected.summary.api_key_env = Some("OPENROUTER_API_KEY".into());
        expected.summary.prompt = Some("~/.config/kute/prompt.md".into());
        expected.summary.notes = "The transcript often writes Jordan as Jordon.".into();
        assert_eq!(format!("{c:?}"), format!("{expected:?}"));
    }

    /// Whether `line` starts with `key = `.
    fn is_key_line(line: &str) -> bool {
        line.split_once(" = ").is_some_and(|(k, _)| {
            !k.is_empty() && k.chars().all(|c| c.is_ascii_lowercase() || c == '_')
        })
    }

    #[test]
    fn write_default_never_overwrites() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("kute").join("config.toml");
        assert!(Config::write_default(&path).unwrap());
        assert_eq!(
            std::fs::read_to_string(&path).unwrap(),
            Config::default_text()
        );
        std::fs::write(&path, "[user]\nname = \"Alex\"\n").unwrap();
        assert!(!Config::write_default(&path).unwrap());
        assert_eq!(
            std::fs::read_to_string(&path).unwrap(),
            "[user]\nname = \"Alex\"\n"
        );
    }
}
