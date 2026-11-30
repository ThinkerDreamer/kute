//! Known Whisper and VAD models, where they live, and checksum-verified downloads.

use crate::config::expand_tilde;
use anyhow::{Context, Result, bail};
use sha2::{Digest, Sha256};
use std::fs::{self, File, OpenOptions};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::time::Duration;

pub struct ModelInfo {
    pub name: &'static str,
    pub file: &'static str,
    pub url: &'static str,
    pub sha256: &'static str,
    pub size: u64,
}

pub const WHISPER_MODELS: &[ModelInfo] = &[
    ModelInfo {
        name: "tiny",
        file: "ggml-tiny.bin",
        url: "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-tiny.bin",
        sha256: "be07e048e1e599ad46341c8d2a135645097a538221678b7acdd1b1919c6e1b21",
        size: 77_691_713,
    },
    ModelInfo {
        name: "base",
        file: "ggml-base.bin",
        url: "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-base.bin",
        sha256: "60ed5bc3dd14eea856493d334349b405782ddcaf0028d4b5df4088345fba2efe",
        size: 147_951_465,
    },
    ModelInfo {
        name: "small",
        file: "ggml-small.bin",
        url: "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-small.bin",
        sha256: "1be3a9b2063867b937e64e2ec7483364a79917e157fa98c5d94b5c1fffea987b",
        size: 487_601_967,
    },
    ModelInfo {
        name: "medium",
        file: "ggml-medium.bin",
        url: "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-medium.bin",
        sha256: "6c14d5adee5f86394037b4e4e8b59f1673b6cee10e3cf0b11bbdbee79c156208",
        size: 1_533_763_059,
    },
    ModelInfo {
        name: "large-v3",
        file: "ggml-large-v3.bin",
        url: "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-large-v3.bin",
        sha256: "64d182b440b98d5203c4f9bd541544d84c605196c4f7b845dfa11fb23594d1e2",
        size: 3_095_033_483,
    },
    ModelInfo {
        name: "large-v3-turbo",
        file: "ggml-large-v3-turbo.bin",
        url: "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-large-v3-turbo.bin",
        sha256: "1fc70f774d38eb169993ac391eea357ef47c88757ef72ee5943879b7e8e2bc69",
        size: 1_624_555_275,
    },
    ModelInfo {
        name: "large-v3-turbo-q5_0",
        file: "ggml-large-v3-turbo-q5_0.bin",
        url: "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-large-v3-turbo-q5_0.bin",
        sha256: "394221709cd5ad1f40c46e6031ca61bce88931e6e088c188294c6d5a55ffa7e2",
        size: 574_041_195,
    },
];

pub const VAD_MODEL: ModelInfo = ModelInfo {
    name: "silero-v6.2.0",
    file: "ggml-silero-v6.2.0.bin",
    url: "https://huggingface.co/ggml-org/whisper-vad/resolve/main/ggml-silero-v6.2.0.bin",
    sha256: "2aa269b785eeb53a82983a20501ddf7c1d9c48e33ab63a41391ac6c9f7fb6987",
    size: 885_098,
};

pub fn find_whisper(name: &str) -> Option<&'static ModelInfo> {
    WHISPER_MODELS.iter().find(|m| m.name == name)
}

pub fn path_for(models_dir: &Path, info: &ModelInfo) -> PathBuf {
    models_dir.join(info.file)
}

/// `model` is a known name or a path to a ggml `.bin` file. Returns the file and a name
/// to record in `meta.toml`.
pub fn resolve_whisper(models_dir: &Path, model: &str) -> Result<(PathBuf, String)> {
    let as_path = expand_tilde(Path::new(model));
    if as_path.extension().is_some_and(|e| e == "bin") && as_path.is_file() {
        let name = as_path
            .file_stem()
            .map(|s| s.to_string_lossy().into_owned())
            .unwrap_or_default();
        return Ok((as_path, name));
    }
    let Some(info) = find_whisper(model) else {
        let known: Vec<_> = WHISPER_MODELS.iter().map(|m| m.name).collect();
        bail!(
            "unknown Whisper model {model:?}; use one of {} or a path to a ggml .bin file",
            known.join(", ")
        );
    };
    let path = path_for(models_dir, info);
    if !path.is_file() {
        bail!("{}", missing_whisper(models_dir, model));
    }
    Ok((path, model.to_string()))
}

/// The known Whisper models that are in `models_dir`, smallest first.
pub fn downloaded_whispers(models_dir: &Path) -> Vec<&'static ModelInfo> {
    WHISPER_MODELS
        .iter()
        .filter(|m| path_for(models_dir, m).is_file())
        .collect()
}

/// Why the configured `model` can't be used, pointing at any other model that is already
/// downloaded before the download of `model` itself.
fn missing_whisper(models_dir: &Path, model: &str) -> String {
    let download = format!("run `kute model download {model}`");
    let names: Vec<_> = downloaded_whispers(models_dir)
        .into_iter()
        .map(|m| m.name)
        .collect();
    match names.as_slice() {
        [] => format!("the Whisper model {model} is not downloaded yet; {download}"),
        [name] => format!(
            "the Whisper model {model} is not downloaded, but {name} is: set \
             transcribe.model = \"{name}\" in the config to use it (`kute doctor` offers to), \
             or {download}"
        ),
        _ => format!(
            "the Whisper model {model} is not downloaded, but {} are: set transcribe.model to \
             one of them in the config (`kute doctor` offers to), or {download}",
            names.join(", ")
        ),
    }
}

pub fn resolve_vad(models_dir: &Path) -> Result<PathBuf> {
    let path = path_for(models_dir, &VAD_MODEL);
    if !path.is_file() {
        bail!("the VAD model is not downloaded yet; run `kute model download`");
    }
    Ok(path)
}

/// Downloads `info` into `models_dir` unless an intact copy is already there.
pub fn download(
    models_dir: &Path,
    info: &ModelInfo,
    progress: &mut dyn FnMut(u64, u64),
) -> Result<PathBuf> {
    let dest = path_for(models_dir, info);
    // Search models are several files in a folder of their own.
    if let Some(dir) = dest.parent() {
        fs::create_dir_all(dir).with_context(|| format!("creating {}", dir.display()))?;
    }
    if dest.is_file() && sha256_file(&dest)? == info.sha256 {
        progress(info.size, info.size);
        return Ok(dest);
    }
    download_from(info.url, &dest, info.sha256, info.size, progress)?;
    Ok(dest)
}

/// Waits between automatic attempts when a download is cut off.
const RETRY_DELAYS: &[Duration] = &[
    Duration::from_secs(1),
    Duration::from_secs(5),
    Duration::from_secs(15),
];

/// Streams `url` to `<dest>.part`, checks the SHA-256, then renames to `dest`.
///
/// A `.part` file left by an earlier, interrupted run is continued with an HTTP `Range`
/// request, and a connection that drops mid-download is resumed the same way a few times.
/// When the server ignores the range the file starts over, and when a resumed file fails the
/// checksum (say, a leftover from a different upstream version) it is downloaded once more
/// from scratch.
pub(crate) fn download_from(
    url: &str,
    dest: &Path,
    sha256: &str,
    size: u64,
    progress: &mut dyn FnMut(u64, u64),
) -> Result<()> {
    download_with_retries(url, dest, sha256, size, progress, RETRY_DELAYS)
}

fn download_with_retries(
    url: &str,
    dest: &Path,
    sha256: &str,
    size: u64,
    progress: &mut dyn FnMut(u64, u64),
    delays: &[Duration],
) -> Result<()> {
    let part = PathBuf::from(format!("{}.part", dest.display()));
    let mut fresh = false;
    loop {
        // Only a file that kept earlier bytes can be wrong without the server being wrong.
        let resumed = part_len(&part)? > 0;
        let mut retries = delays.iter();
        loop {
            match fetch_into(url, &part, size, progress) {
                Ok(()) => break,
                Err(Fetch::Fatal(err)) => return Err(err),
                Err(Fetch::Interrupted(err)) => match retries.next() {
                    Some(delay) => std::thread::sleep(*delay),
                    None => {
                        return Err(err.context(
                            "the download was interrupted; run the command again to resume it",
                        ));
                    }
                },
            }
        }
        let got = sha256_file(&part)?;
        if got == sha256 {
            break;
        }
        let _ = fs::remove_file(&part);
        if resumed && !fresh {
            fresh = true;
            continue;
        }
        bail!("checksum mismatch for {url}: expected {sha256}, got {got}");
    }
    fs::rename(&part, dest).with_context(|| format!("moving download to {}", dest.display()))
}

enum Fetch {
    /// Worth another try: the connection failed or dropped, or the server had a hiccup.
    Interrupted(anyhow::Error),
    /// Another try won't help: the URL is wrong, or the local disk failed.
    Fatal(anyhow::Error),
}

fn part_len(part: &Path) -> Result<u64> {
    match fs::metadata(part) {
        Ok(meta) => Ok(meta.len()),
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => Ok(0),
        Err(err) => Err(err).with_context(|| format!("reading {}", part.display())),
    }
}

/// Fills `part` up to the end of the file, continuing from what it already holds.
fn fetch_into(
    url: &str,
    part: &Path,
    size: u64,
    progress: &mut dyn FnMut(u64, u64),
) -> std::result::Result<(), Fetch> {
    let fatal = |err: anyhow::Error| Fetch::Fatal(err);
    let mut have = part_len(part).map_err(fatal)?;
    if have >= size {
        // Complete, or longer than it should be: the checksum decides.
        return Ok(());
    }
    let response = loop {
        // Compressed bytes would not line up with the offset in the file.
        let mut request = ureq::get(url).header("Accept-Encoding", "identity");
        if have > 0 {
            request = request.header("Range", format!("bytes={have}-"));
        }
        match request.call() {
            Ok(response) => break response,
            // The server's file is shorter than what we kept: not the same file.
            Err(ureq::Error::StatusCode(416)) if have > 0 => have = 0,
            Err(err @ ureq::Error::StatusCode(code)) if (400..500).contains(&code) => {
                return Err(fatal(
                    anyhow::Error::new(err).context(format!("downloading {url}")),
                ));
            }
            Err(err) => {
                return Err(Fetch::Interrupted(
                    anyhow::Error::new(err).context(format!("downloading {url}")),
                ));
            }
        }
    };
    let continues = have > 0
        && response.status() == 206
        && response
            .headers()
            .get("Content-Range")
            .and_then(|v| v.to_str().ok())
            .is_some_and(|v| range_starts_at(v, have));
    let mut file = if continues {
        OpenOptions::new().append(true).open(part)
    } else {
        // A plain 200 (the server ignored the range) or a range we didn't ask for.
        have = 0;
        File::create(part)
    }
    .with_context(|| format!("opening {}", part.display()))
    .map_err(fatal)?;
    progress(have, size);

    let mut reader = response.into_body().into_reader();
    let mut buf = vec![0u8; 1 << 16];
    let result = loop {
        let n = match reader.read(&mut buf) {
            // A close-delimited response can end early without an error.
            Ok(0) if have < size => {
                break Err(Fetch::Interrupted(anyhow::anyhow!(
                    "downloading {url}: the connection closed after {have} of {size} bytes"
                )));
            }
            Ok(0) => break Ok(()),
            Ok(n) => n,
            Err(err) => {
                break Err(Fetch::Interrupted(
                    anyhow::Error::new(err).context(format!("downloading {url}")),
                ));
            }
        };
        if let Err(err) = file.write_all(&buf[..n]) {
            break Err(fatal(
                anyhow::Error::new(err).context(format!("writing {}", part.display())),
            ));
        }
        have += n as u64;
        progress(have, size);
    };
    // Keep what arrived, so the next attempt can pick up from there.
    file.sync_all()
        .with_context(|| format!("writing {}", part.display()))
        .map_err(fatal)?;
    result
}

/// Whether a `Content-Range` value (`bytes 100-199/200`) starts at byte `offset`.
fn range_starts_at(value: &str, offset: u64) -> bool {
    value
        .strip_prefix("bytes ")
        .and_then(|rest| rest.split_once('-'))
        .and_then(|(start, _)| start.trim().parse::<u64>().ok())
        == Some(offset)
}

pub fn sha256_file(path: &Path) -> Result<String> {
    let mut file = File::open(path).with_context(|| format!("opening {}", path.display()))?;
    let mut hasher = Sha256::new();
    let mut buf = vec![0u8; 1 << 16];
    loop {
        let n = file.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok(hex(&hasher.finalize()))
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    const HELLO_SHA256: &str = "2cf24dba5fb0a30e26e83b2ac5b9e29e1b161e5c1fa7425e73043362938b9824";

    #[test]
    fn registry_lookup() {
        assert_eq!(
            find_whisper("large-v3-turbo").unwrap().file,
            "ggml-large-v3-turbo.bin"
        );
        assert!(find_whisper("huge").is_none());
        assert_eq!(VAD_MODEL.file, "ggml-silero-v6.2.0.bin");
    }

    #[test]
    fn resolve_whisper_by_name_path_and_missing() {
        let tmp = tempfile::tempdir().unwrap();
        let err = resolve_whisper(tmp.path(), "tiny").unwrap_err();
        assert!(
            format!("{err:#}").contains("kute model download tiny"),
            "{err:#}"
        );
        assert!(
            format!("{:#}", resolve_whisper(tmp.path(), "huge").unwrap_err()).contains("unknown")
        );

        std::fs::write(tmp.path().join("ggml-tiny.bin"), b"x").unwrap();
        let (path, name) = resolve_whisper(tmp.path(), "tiny").unwrap();
        assert_eq!(
            (path, name.as_str()),
            (tmp.path().join("ggml-tiny.bin"), "tiny")
        );

        // Another model on disk is offered before the download.
        let err = format!(
            "{:#}",
            resolve_whisper(tmp.path(), "large-v3-turbo").unwrap_err()
        );
        assert!(err.contains("but tiny is"), "{err}");
        assert!(err.contains("transcribe.model = \"tiny\""), "{err}");
        assert!(err.contains("kute model download large-v3-turbo"), "{err}");
        std::fs::write(tmp.path().join("ggml-small.bin"), b"x").unwrap();
        // A leftover partial download is not a model.
        std::fs::write(tmp.path().join("ggml-medium.bin.part"), b"x").unwrap();
        let err = format!(
            "{:#}",
            resolve_whisper(tmp.path(), "large-v3-turbo").unwrap_err()
        );
        assert!(err.contains("but tiny, small are"), "{err}");

        let custom = tmp.path().join("my-finetune.bin");
        std::fs::write(&custom, b"x").unwrap();
        let (path, name) = resolve_whisper(tmp.path(), custom.to_str().unwrap()).unwrap();
        assert_eq!((path, name.as_str()), (custom.clone(), "my-finetune"));
    }

    #[test]
    fn sha256_of_file() {
        let tmp = tempfile::tempdir().unwrap();
        let p = tmp.path().join("f");
        std::fs::write(&p, b"hello").unwrap();
        assert_eq!(sha256_file(&p).unwrap(), HELLO_SHA256);
    }

    #[test]
    fn download_verifies_checksum_and_reports_progress() {
        let mut server = mockito::Server::new();
        server.mock("GET", "/good.bin").with_body("hello").create();
        server
            .mock("GET", "/bad.bin")
            .with_body("tampered")
            .create();
        let tmp = tempfile::tempdir().unwrap();

        let dest = tmp.path().join("good.bin");
        let mut seen = Vec::new();
        download_from(
            &format!("{}/good.bin", server.url()),
            &dest,
            HELLO_SHA256,
            5,
            &mut |d, t| seen.push((d, t)),
        )
        .unwrap();
        assert_eq!(std::fs::read(&dest).unwrap(), b"hello");
        assert_eq!(seen.last(), Some(&(5, 5)));

        let bad = tmp.path().join("bad.bin");
        let err = download_from(
            &format!("{}/bad.bin", server.url()),
            &bad,
            HELLO_SHA256,
            5,
            &mut |_, _| {},
        )
        .unwrap_err();
        assert!(format!("{err:#}").contains("checksum"), "{err:#}");
        assert!(!bad.exists());
        assert!(!tmp.path().join("bad.bin.part").exists());
    }

    fn url(server: &mockito::Server, path: &str) -> String {
        format!("{}{path}", server.url())
    }

    #[test]
    fn download_resumes_a_part_file_with_a_range_request() {
        let mut server = mockito::Server::new();
        let ranged = server
            .mock("GET", "/f.bin")
            .match_header("range", "bytes=3-")
            .with_status(206)
            .with_header("content-range", "bytes 3-4/5")
            .with_body("lo")
            .create();
        let tmp = tempfile::tempdir().unwrap();
        let dest = tmp.path().join("f.bin");
        std::fs::write(tmp.path().join("f.bin.part"), b"hel").unwrap();

        let mut seen = Vec::new();
        download_from(
            &url(&server, "/f.bin"),
            &dest,
            HELLO_SHA256,
            5,
            &mut |d, t| seen.push((d, t)),
        )
        .unwrap();
        ranged.assert();
        assert_eq!(std::fs::read(&dest).unwrap(), b"hello");
        assert_eq!(seen.first(), Some(&(3, 5)));
        assert_eq!(seen.last(), Some(&(5, 5)));
        assert!(!tmp.path().join("f.bin.part").exists());
    }

    #[test]
    fn download_starts_over_when_the_server_ignores_the_range() {
        let mut server = mockito::Server::new();
        server.mock("GET", "/f.bin").with_body("hello").create();
        let tmp = tempfile::tempdir().unwrap();
        let dest = tmp.path().join("f.bin");
        std::fs::write(tmp.path().join("f.bin.part"), b"hel").unwrap();

        download_from(
            &url(&server, "/f.bin"),
            &dest,
            HELLO_SHA256,
            5,
            &mut |_, _| {},
        )
        .unwrap();
        assert_eq!(std::fs::read(&dest).unwrap(), b"hello");
    }

    #[test]
    fn download_starts_over_when_a_resumed_file_fails_the_checksum() {
        let mut server = mockito::Server::new();
        server
            .mock("GET", "/f.bin")
            .match_header("range", "bytes=3-")
            .with_status(206)
            .with_header("content-range", "bytes 3-4/5")
            .with_body("lo")
            .create();
        let full = server
            .mock("GET", "/f.bin")
            .match_header("range", mockito::Matcher::Missing)
            .with_body("hello")
            .create();
        let tmp = tempfile::tempdir().unwrap();
        let dest = tmp.path().join("f.bin");
        // A leftover from some other file.
        std::fs::write(tmp.path().join("f.bin.part"), b"xyz").unwrap();

        download_from(
            &url(&server, "/f.bin"),
            &dest,
            HELLO_SHA256,
            5,
            &mut |_, _| {},
        )
        .unwrap();
        full.assert();
        assert_eq!(std::fs::read(&dest).unwrap(), b"hello");
    }

    #[test]
    fn download_starts_over_when_the_range_is_not_satisfiable() {
        let mut server = mockito::Server::new();
        server
            .mock("GET", "/f.bin")
            .match_header("range", "bytes=3-")
            .with_status(416)
            .create();
        server
            .mock("GET", "/f.bin")
            .match_header("range", mockito::Matcher::Missing)
            .with_body("hello")
            .create();
        let tmp = tempfile::tempdir().unwrap();
        let dest = tmp.path().join("f.bin");
        std::fs::write(tmp.path().join("f.bin.part"), b"hel").unwrap();

        download_from(
            &url(&server, "/f.bin"),
            &dest,
            HELLO_SHA256,
            5,
            &mut |_, _| {},
        )
        .unwrap();
        assert_eq!(std::fs::read(&dest).unwrap(), b"hello");
    }

    #[test]
    fn download_gives_up_on_a_missing_file_without_retrying() {
        let mut server = mockito::Server::new();
        let missing = server
            .mock("GET", "/f.bin")
            .with_status(404)
            .expect(1)
            .create();
        let tmp = tempfile::tempdir().unwrap();
        let err = download_from(
            &url(&server, "/f.bin"),
            &tmp.path().join("f.bin"),
            HELLO_SHA256,
            5,
            &mut |_, _| {},
        )
        .unwrap_err();
        missing.assert();
        assert!(format!("{err:#}").contains("404"), "{err:#}");
    }

    /// Serves `hello` in two halves: the first connection (`first`, which must send `hel`) drops
    /// after three bytes, the second must ask for the rest.
    fn flaky_server(first: &'static str) -> (String, std::thread::JoinHandle<Vec<String>>) {
        use std::io::{BufRead, BufReader};
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let handle = std::thread::spawn(move || {
            let mut ranges = Vec::new();
            for reply in [
                first,
                "HTTP/1.1 206 Partial Content\r\nContent-Length: 2\r\n\
                 Content-Range: bytes 3-4/5\r\nConnection: close\r\n\r\nlo",
            ] {
                let (mut stream, _) = listener.accept().unwrap();
                let mut range = String::new();
                for line in BufReader::new(stream.try_clone().unwrap()).lines() {
                    let line = line.unwrap();
                    if line.is_empty() {
                        break;
                    }
                    if let Some(v) = line.to_ascii_lowercase().strip_prefix("range: ") {
                        range = v.to_string();
                    }
                }
                ranges.push(range);
                stream.write_all(reply.as_bytes()).unwrap();
            }
            ranges
        });
        (format!("http://{addr}/f.bin"), handle)
    }

    const SHORT_WITH_LENGTH: &str =
        "HTTP/1.1 200 OK\r\nContent-Length: 5\r\nConnection: close\r\n\r\nhel";
    /// No length: the body ends when the connection closes, which looks like a clean end.
    const SHORT_CLOSE_DELIMITED: &str = "HTTP/1.1 200 OK\r\nConnection: close\r\n\r\nhel";

    #[test]
    fn download_resumes_when_a_close_delimited_response_ends_early() {
        let (url, server) = flaky_server(SHORT_CLOSE_DELIMITED);
        let tmp = tempfile::tempdir().unwrap();
        let dest = tmp.path().join("f.bin");
        download_with_retries(
            &url,
            &dest,
            HELLO_SHA256,
            5,
            &mut |_, _| {},
            &[Duration::ZERO],
        )
        .unwrap();
        assert_eq!(std::fs::read(&dest).unwrap(), b"hello");
        assert_eq!(server.join().unwrap(), ["", "bytes=3-"]);
    }

    #[test]
    fn download_resumes_after_the_connection_drops() {
        let (url, server) = flaky_server(SHORT_WITH_LENGTH);
        let tmp = tempfile::tempdir().unwrap();
        let dest = tmp.path().join("f.bin");
        download_with_retries(
            &url,
            &dest,
            HELLO_SHA256,
            5,
            &mut |_, _| {},
            &[Duration::ZERO],
        )
        .unwrap();
        assert_eq!(std::fs::read(&dest).unwrap(), b"hello");
        assert_eq!(server.join().unwrap(), ["", "bytes=3-"]);
    }

    #[test]
    fn an_interrupted_download_keeps_its_part_file() {
        let (url, _server) = flaky_server(SHORT_WITH_LENGTH);
        let tmp = tempfile::tempdir().unwrap();
        let dest = tmp.path().join("f.bin");
        let err =
            download_with_retries(&url, &dest, HELLO_SHA256, 5, &mut |_, _| {}, &[]).unwrap_err();
        assert!(format!("{err:#}").contains("resume"), "{err:#}");
        assert_eq!(
            std::fs::read(tmp.path().join("f.bin.part")).unwrap(),
            b"hel"
        );
        assert!(!dest.exists());
    }

    #[test]
    fn content_range_start() {
        assert!(range_starts_at("bytes 100-199/200", 100));
        assert!(!range_starts_at("bytes 0-199/200", 100));
        assert!(!range_starts_at("bytes */200", 100));
    }
}
