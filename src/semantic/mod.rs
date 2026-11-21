//! Semantic search: transcripts, summaries and notes cut into chunks, each embedded by a local
//! sentence encoder ([`model`]), and searched by meaning alongside the keyword index.
//!
//! The chunks live in the search index next to the full-text tables and are rebuilt with
//! them. Their vectors are kept by text hash, so a rebuild only embeds text it hasn't seen.

pub mod model;

use crate::config::Config;
use crate::index::Index;
use crate::merge::Line;
use crate::store::Store;
use anyhow::Result;
use model::{EmbedModel, Embedder};
use sha2::{Digest, Sha256};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ChunkKind {
    Lines,
    Summary,
    Notes,
}

impl ChunkKind {
    pub fn as_str(self) -> &'static str {
        match self {
            ChunkKind::Lines => "lines",
            ChunkKind::Summary => "summary",
            ChunkKind::Notes => "notes",
        }
    }

    pub fn parse(s: &str) -> Option<ChunkKind> {
        match s {
            "lines" => Some(ChunkKind::Lines),
            "summary" => Some(ChunkKind::Summary),
            "notes" => Some(ChunkKind::Notes),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct Chunk {
    pub kind: ChunkKind,
    /// `None` for the session's notes.
    pub conversation: Option<u32>,
    /// Lines: the first and last line's start. Others: `None`.
    pub start_ms: Option<u64>,
    pub end_ms: Option<u64>,
    pub text: String,
}

impl Chunk {
    pub fn hash(&self) -> String {
        text_hash(&self.text)
    }
}

pub fn text_hash(text: &str) -> String {
    Sha256::digest(text.as_bytes())
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect()
}

/// Chunks with fewer words get no vector (see `Index::unembedded`); they still map keyword
/// hits.
pub const MIN_WORDS: usize = 5;

/// The words in `text` that have a letter or digit.
pub fn words(text: &str) -> usize {
    units(text)
        .filter(|w| w.chars().any(char::is_alphanumeric))
        .count()
}

/// Scripts written without spaces between words (Chinese, Japanese, Thai, Lao, Khmer,
/// Burmese). Each of their characters counts as a word: a character is about a token, so
/// chunks stay under the models' limit there too.
fn unspaced(c: char) -> bool {
    matches!(c as u32,
        0x0E00..=0x0EFF // Thai, Lao
        | 0x1000..=0x109F // Myanmar
        | 0x1780..=0x17FF // Khmer
        | 0x3040..=0x30FF // Hiragana, Katakana
        | 0x3400..=0x4DBF | 0x4E00..=0x9FFF | 0xF900..=0xFAFF | 0x20000..=0x2FFFF // Han
    )
}

/// `text` cut into words: runs between spaces, and single characters of [`unspaced`]
/// scripts. Slices of `text`, so a run of them can be cut out as it was written.
fn units(text: &str) -> impl Iterator<Item = &str> {
    let mut out = Vec::new();
    let mut start = None;
    for (i, c) in text.char_indices() {
        if c.is_whitespace() || unspaced(c) {
            if let Some(s) = start.take() {
                out.push(&text[s..i]);
            }
            if unspaced(c) {
                out.push(&text[i..i + c.len_utf8()]);
            }
        } else if start.is_none() {
            start = Some(i);
        }
    }
    if let Some(s) = start {
        out.push(&text[s..]);
    }
    out.into_iter()
}

/// About this many words per chunk: enough context to carry a topic, short enough that one
/// chunk is about one thing (and far below the models' 512-token limit).
const CHUNK_WORDS: usize = 120;

/// Lines and paragraphs longer than this are cut into pieces first. A chunk is at most
/// [`CHUNK_WORDS`] plus one piece, about 180 words: under the models' 512 tokens even in
/// languages that take two or three tokens a word, so nothing is cut off unseen.
const MAX_PIECE_WORDS: usize = CHUNK_WORDS / 2;

/// `text` trimmed, or cut into runs of at most `max` words if it is longer.
fn pieces(text: &str, max: usize) -> Vec<String> {
    let words: Vec<&str> = units(text).collect();
    if words.len() <= max {
        return vec![text.trim().to_string()];
    }
    // Each run as written, from its first word to its last.
    let offset = |w: &str| w.as_ptr() as usize - text.as_ptr() as usize;
    words
        .chunks(max)
        .map(|run| {
            let (first, last) = (run[0], run[run.len() - 1]);
            text[offset(first)..offset(last) + last.len()].to_string()
        })
        .collect()
}

/// Cuts a conversation's lines into chunks of about [`CHUNK_WORDS`] words. Each chunk after
/// the first repeats the line before it, so a thought split across a boundary is still
/// whole in one of them.
pub fn line_chunks(conversation: u32, lines: &[Line]) -> Vec<Chunk> {
    // A very long line becomes several, so no chunk outgrows what the model reads.
    let split: Vec<Line> = lines
        .iter()
        .flat_map(|l| {
            pieces(&l.text, MAX_PIECE_WORDS)
                .into_iter()
                .map(move |text| Line {
                    start_ms: l.start_ms,
                    track: l.track,
                    text,
                })
        })
        .collect();
    let lines = split.as_slice();
    let mut chunks = Vec::new();
    let mut start = 0;
    while start < lines.len() {
        let mut end = start;
        let mut words = 0;
        while end < lines.len() && (words < CHUNK_WORDS || end == start) {
            words += units(&lines[end].text).count();
            end += 1;
        }
        let part = &lines[start..end];
        chunks.push(Chunk {
            kind: ChunkKind::Lines,
            conversation: Some(conversation),
            start_ms: Some(part[0].start_ms),
            end_ms: Some(part[part.len() - 1].start_ms),
            text: part
                .iter()
                .map(|l| l.text.trim())
                .collect::<Vec<_>>()
                .join("\n"),
        });
        if end == lines.len() {
            break;
        }
        // Overlap one line, unless the chunk was that one line.
        start = if end - start > 1 { end - 1 } else { end };
    }
    chunks
}

/// Cuts a summary (or notes) into chunks at paragraph breaks, of about [`CHUNK_WORDS`] words.
pub fn text_chunks(kind: ChunkKind, conversation: Option<u32>, text: &str) -> Vec<Chunk> {
    let mut chunks = Vec::new();
    let mut current = String::new();
    let mut words = 0;
    let mut flush = |current: &mut String, words: &mut usize| {
        if !current.trim().is_empty() {
            chunks.push(Chunk {
                kind,
                conversation,
                start_ms: None,
                end_ms: None,
                text: current.trim().to_string(),
            });
        }
        current.clear();
        *words = 0;
    };
    for para in text.split("\n\n").flat_map(|p| pieces(p, MAX_PIECE_WORDS)) {
        let para = para.as_str();
        let n = units(para).count();
        if n == 0 {
            continue;
        }
        if words > 0 && words + n > CHUNK_WORDS {
            flush(&mut current, &mut words);
        }
        if !current.is_empty() {
            current.push_str("\n\n");
        }
        current.push_str(para.trim());
        words += n;
    }
    flush(&mut current, &mut words);
    chunks
}

/// The model `search.model` names; `None` when semantic search is off.
pub fn configured_model(config: &Config) -> Option<&'static EmbedModel> {
    model::find(&config.search.model)
}

/// The configured model, loaded; `None` when semantic search is off or the model isn't
/// downloaded (keyword search still works then).
pub fn embedder(config: &Config, store: &Store) -> Result<Option<Embedder>> {
    match configured_model(config) {
        Some(info) if info.is_downloaded(&store.models_dir()) => {
            Ok(Some(Embedder::load(&store.models_dir(), info)?))
        }
        _ => Ok(None),
    }
}

/// Texts embedded and saved together, so an interrupted run keeps most of its work.
const SAVE_EVERY: usize = 64;

/// Embeds every chunk (of one session, or all) that has no vector from the configured model
/// yet. Loads the model only when there is something to embed. Returns how many texts it
/// embedded; `progress` gets (done, total).
pub fn embed_pending(
    config: &Config,
    store: &Store,
    index: &Index,
    session: Option<&str>,
    progress: &mut dyn FnMut(usize, usize),
) -> Result<usize> {
    let Some(info) = configured_model(config) else {
        return Ok(0);
    };
    if !info.is_downloaded(&store.models_dir()) {
        return Ok(0);
    }
    let pending = index.unembedded(info.name, session)?;
    if pending.is_empty() {
        return Ok(0);
    }
    let embedder = Embedder::load(&store.models_dir(), info)?;
    embed_with(&embedder, index, &pending, progress)
}

pub fn embed_with(
    embedder: &Embedder,
    index: &Index,
    pending: &[(String, String)],
    progress: &mut dyn FnMut(usize, usize),
) -> Result<usize> {
    let mut done = 0;
    for part in pending.chunks(SAVE_EVERY) {
        let texts: Vec<&str> = part.iter().map(|(_, t)| t.as_str()).collect();
        let vectors = embedder.embed_passages(&texts)?;
        let rows: Vec<(&str, &[f32])> = part
            .iter()
            .zip(&vectors)
            .map(|((h, _), v)| (h.as_str(), v.as_slice()))
            .collect();
        index.store_vectors(embedder.info.name, &rows)?;
        done += part.len();
        progress(done, pending.len());
    }
    Ok(done)
}

/// Like [`embed_pending`] for one session, for the end of a job: a failure is reported, not
/// returned, since the transcript and summary are already saved and `kute reindex` retries.
pub fn embed_session(config: &Config, store: &Store, session: &str) {
    let result = crate::pipeline::open_index(store)
        .and_then(|index| embed_pending(config, store, &index, Some(session), &mut |_, _| {}));
    if let Err(e) = result {
        eprintln!("kute: semantic search index for {session}: {e:#}");
    }
}

/// Reciprocal rank fusion: each list adds 1 / (K + rank) to an item's score. Robust to the
/// two lists' scores being on different scales (BM25 vs cosine). Returns ids best first.
pub fn fuse(lists: &[&[i64]], limit: usize) -> Vec<i64> {
    const K: f64 = 60.0;
    let mut scores: Vec<(i64, f64)> = Vec::new();
    for list in lists {
        for (rank, id) in list.iter().enumerate() {
            let add = 1.0 / (K + rank as f64 + 1.0);
            match scores.iter_mut().find(|(i, _)| i == id) {
                Some((_, s)) => *s += add,
                None => scores.push((*id, add)),
            }
        }
    }
    // Stable sort: ties keep the order they were first seen in (keyword list first).
    scores.sort_by(|a, b| b.1.total_cmp(&a.1));
    scores.into_iter().take(limit).map(|(id, _)| id).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::store::Track;

    fn line(ms: u64, words: usize) -> Line {
        Line {
            start_ms: ms,
            track: Track::Me,
            text: vec!["w"; words].join(" "),
        }
    }

    #[test]
    fn line_chunks_overlap_one_line_and_cover_everything() {
        let lines: Vec<Line> = (0..10).map(|i| line(i * 1000, 50)).collect();
        let chunks = line_chunks(2, &lines);
        // 50 words a line: 3 lines reach 120 words; each next chunk starts on the last line.
        let spans: Vec<_> = chunks
            .iter()
            .map(|c| (c.start_ms.unwrap(), c.end_ms.unwrap()))
            .collect();
        assert_eq!(
            spans,
            vec![
                (0, 2000),
                (2000, 4000),
                (4000, 6000),
                (6000, 8000),
                (8000, 9000)
            ]
        );
        assert!(chunks.iter().all(|c| c.conversation == Some(2)));
    }

    #[test]
    fn lines_that_fill_a_chunk_end_it() {
        let lines = vec![line(0, 60), line(1000, 60), line(2000, 5)];
        let chunks = line_chunks(1, &lines);
        assert_eq!(chunks.len(), 2);
        assert_eq!(chunks[0].end_ms, Some(1000));
        assert_eq!(chunks[1].start_ms, Some(1000));
        assert_eq!(chunks[1].end_ms, Some(2000));
        assert!(line_chunks(1, &[]).is_empty());
    }

    #[test]
    fn text_chunks_split_at_paragraphs() {
        let para = vec!["w"; 55].join(" ");
        let text = format!("{para}\n\n{para}\n\n\n\n{para}\n\nshort");
        let chunks = text_chunks(ChunkKind::Summary, Some(1), &text);
        assert_eq!(chunks.len(), 2);
        assert_eq!(chunks[0].text, format!("{para}\n\n{para}"));
        assert_eq!(chunks[1].text, format!("{para}\n\nshort"));
        assert!(text_chunks(ChunkKind::Notes, None, " \n\n ").is_empty());
    }

    #[test]
    fn long_lines_and_paragraphs_are_cut_into_pieces() {
        let chunks = line_chunks(1, &[line(0, 500)]);
        assert!(chunks.len() >= 3, "{}", chunks.len());
        assert!(
            chunks
                .iter()
                .all(|c| words(&c.text) <= CHUNK_WORDS + MAX_PIECE_WORDS)
        );
        assert!(chunks.iter().all(|c| c.start_ms == Some(0)));
        let total: usize = line_chunks(1, &[line(0, 500)])
            .iter()
            .map(|c| words(&c.text))
            .sum();
        assert!(total >= 500);

        let long = vec!["w"; 400].join(" ");
        let chunks = text_chunks(ChunkKind::Notes, None, &long);
        assert!(chunks.len() >= 3);
        assert!(
            chunks
                .iter()
                .all(|c| words(&c.text) <= CHUNK_WORDS + MAX_PIECE_WORDS)
        );
        assert_eq!(pieces(" a b ", 5), vec!["a b".to_string()]);
    }

    #[test]
    fn words_ignore_punctuation() {
        assert_eq!(words("... — ?"), 0);
        assert_eq!(words("Okay, so the 3 of us"), 6);
    }

    #[test]
    fn unspaced_scripts_count_each_character() {
        assert_eq!(words("预算会议"), 4);
        assert_eq!(words("会議は 3時から"), 7);
        // A long paragraph with no spaces is still cut, and nothing is lost or added.
        let long = "预算".repeat(200);
        let chunks = text_chunks(ChunkKind::Summary, Some(1), &long);
        assert!(chunks.len() >= 3);
        assert!(
            chunks
                .iter()
                .all(|c| words(&c.text) <= CHUNK_WORDS + MAX_PIECE_WORDS)
        );
        let joined: String = chunks.iter().map(|c| c.text.replace("\n\n", "")).collect();
        assert_eq!(joined, long);
        assert_eq!(pieces("ab  cd ef", 2), vec!["ab  cd", "ef"]);
    }

    #[test]
    fn fusion_rewards_agreement() {
        // 3 is second in both lists, so it beats 1 and 4, which top only one each.
        assert_eq!(fuse(&[&[1, 3, 5], &[4, 3, 6]], 3), vec![3, 1, 4]);
        assert_eq!(fuse(&[&[], &[7]], 5), vec![7]);
    }
}
