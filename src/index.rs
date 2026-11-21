//! Full-text search over transcripts and summaries, and the chunks and vectors semantic
//! search uses (see `semantic`). Derived from the session folders and rebuildable at any time.

use crate::merge::Line;
use crate::semantic::{self, Chunk, ChunkKind};
use crate::store::Meta;
use anyhow::{Context, Result};
use rusqlite::{Connection, OptionalExtension, params};
use std::path::Path;
use std::time::Duration;

/// Bump on any change to `SCHEMA`. An index with another version is dropped and rebuilt from the
/// session folders, so there are no migrations.
const SCHEMA_VERSION: i64 = 2;

const SCHEMA: &str = "
CREATE TABLE IF NOT EXISTS sessions (
    id TEXT PRIMARY KEY,
    title TEXT,
    started_at TEXT NOT NULL,
    ended_at TEXT,
    app TEXT NOT NULL,
    conversation_count INTEGER NOT NULL
);
CREATE VIRTUAL TABLE IF NOT EXISTS lines USING fts5(
    text, session_id UNINDEXED, conversation UNINDEXED, t_ms UNINDEXED, track UNINDEXED,
    tokenize = 'unicode61 remove_diacritics 2'
);
CREATE VIRTUAL TABLE IF NOT EXISTS summaries USING fts5(
    text, session_id UNINDEXED, conversation UNINDEXED,
    tokenize = 'unicode61 remove_diacritics 2'
);
CREATE VIRTUAL TABLE IF NOT EXISTS notes USING fts5(
    text, session_id UNINDEXED,
    tokenize = 'unicode61 remove_diacritics 2'
);
CREATE TABLE IF NOT EXISTS chunks (
    id INTEGER PRIMARY KEY,
    session_id TEXT NOT NULL,
    conversation INTEGER,
    kind TEXT NOT NULL,
    start_ms INTEGER,
    end_ms INTEGER,
    text TEXT NOT NULL,
    hash TEXT NOT NULL,
    -- Words with a letter or digit; chunks with fewer than semantic::MIN_WORDS get no vector.
    words INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS chunks_session ON chunks (session_id, conversation);
CREATE INDEX IF NOT EXISTS chunks_hash ON chunks (hash);
";

/// Chunk vectors by model and text hash. Outside `SCHEMA` on purpose: a schema bump rebuilds
/// the chunks, and their vectors are still here, so nothing is embedded twice. Vectors no
/// chunk uses any more are deleted (`prune_vectors`), so a deleted session leaves none.
const VECTORS: &str = "
CREATE TABLE IF NOT EXISTS vectors (
    model TEXT NOT NULL,
    hash TEXT NOT NULL,
    vector BLOB NOT NULL,
    PRIMARY KEY (model, hash)
) WITHOUT ROWID;
";

pub struct Index {
    conn: Connection,
    recreated: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HitKind {
    Line,
    Summary,
    Notes,
}

#[derive(Debug, Clone)]
pub struct Hit {
    pub kind: HitKind,
    pub session_id: String,
    pub title: Option<String>,
    /// RFC 9557, as stored in `meta.toml`.
    pub started_at: String,
    pub conversation: u32,
    pub t_ms: Option<u64>,
    pub track: Option<String>,
    /// The line, or for a summary or notes a snippet with the matched words in `[...]`.
    pub text: String,
    /// The first word a summary or notes snippet matched, to find its chunk.
    pub matched: Option<String>,
}

/// What `snippet()` puts around matched words: control characters, so a `[` in the text
/// itself is never taken for one. Shown as `[...]`.
const MARK_OPEN: char = '\u{2}';
const MARK_CLOSE: char = '\u{3}';

impl Index {
    pub fn open(path: &Path) -> Result<Index> {
        let conn = Connection::open(path).with_context(|| format!("opening {}", path.display()))?;
        conn.pragma_update(None, "journal_mode", "WAL")?;
        // The daemon's worker and a foreground command can write at the same time.
        conn.busy_timeout(Duration::from_secs(5))?;
        Index::init(conn)
    }

    pub fn open_in_memory() -> Result<Index> {
        Index::init(Connection::open_in_memory()?)
    }

    /// Creates the tables, first dropping them if they were made by another schema version.
    fn init(conn: Connection) -> Result<Index> {
        let version: i64 = conn.pragma_query_value(None, "user_version", |r| r.get(0))?;
        let recreated = version != SCHEMA_VERSION;
        if recreated {
            conn.execute_batch(
                "DROP TABLE IF EXISTS lines; DROP TABLE IF EXISTS summaries;
                 DROP TABLE IF EXISTS sessions; DROP TABLE IF EXISTS chunks;
                 DROP TABLE IF EXISTS notes;",
            )?;
        }
        conn.execute_batch(SCHEMA)?;
        conn.execute_batch(VECTORS)?;
        conn.pragma_update(None, "user_version", SCHEMA_VERSION)?;
        Ok(Index { conn, recreated })
    }

    /// Whether `open` found no index, or one from another schema version, and started empty.
    /// The caller should then reindex every session (`pipeline::open_index` does).
    pub fn recreated(&self) -> bool {
        self.recreated
    }

    pub fn upsert_session(&self, meta: &Meta) -> Result<()> {
        self.conn.execute(
            "INSERT INTO sessions (id, title, started_at, ended_at, app, conversation_count)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6)
             ON CONFLICT(id) DO UPDATE SET title = ?2, started_at = ?3, ended_at = ?4, app = ?5,
                 conversation_count = ?6",
            params![
                meta.id,
                meta.title,
                meta.started_at.to_string(),
                meta.ended_at.as_ref().map(|z| z.to_string()),
                meta.app_label(),
                meta.conversations.len() as i64,
            ],
        )?;
        Ok(())
    }

    pub fn replace_lines(&self, session_id: &str, conversation: u32, lines: &[Line]) -> Result<()> {
        let tx = self.conn.unchecked_transaction()?;
        tx.execute(
            "DELETE FROM lines WHERE session_id = ?1 AND conversation = ?2",
            params![session_id, conversation],
        )?;
        {
            let mut insert = tx.prepare(
                "INSERT INTO lines (text, session_id, conversation, t_ms, track) VALUES (?1, ?2, ?3, ?4, ?5)",
            )?;
            for l in lines {
                insert.execute(params![
                    l.text,
                    session_id,
                    conversation,
                    l.start_ms as i64,
                    l.track.as_str()
                ])?;
            }
        }
        tx.commit()?;
        Ok(())
    }

    pub fn replace_summary(
        &self,
        session_id: &str,
        conversation: u32,
        text: Option<&str>,
    ) -> Result<()> {
        let tx = self.conn.unchecked_transaction()?;
        tx.execute(
            "DELETE FROM summaries WHERE session_id = ?1 AND conversation = ?2",
            params![session_id, conversation],
        )?;
        if let Some(text) = text {
            tx.execute(
                "INSERT INTO summaries (text, session_id, conversation) VALUES (?1, ?2, ?3)",
                params![text, session_id, conversation],
            )?;
        }
        tx.commit()?;
        Ok(())
    }

    /// Removes everything about a session, its vectors included.
    pub fn delete_session(&self, session_id: &str) -> Result<()> {
        self.clear_session(session_id)?;
        self.prune_vectors()
    }

    /// Removes a session's rows but keeps its vectors, for a reindex that writes the same
    /// chunks again; call `prune_vectors` once it is done.
    pub fn clear_session(&self, session_id: &str) -> Result<()> {
        let tx = self.conn.unchecked_transaction()?;
        tx.execute(
            "DELETE FROM chunks WHERE session_id = ?1",
            params![session_id],
        )?;
        tx.execute(
            "DELETE FROM lines WHERE session_id = ?1",
            params![session_id],
        )?;
        tx.execute(
            "DELETE FROM summaries WHERE session_id = ?1",
            params![session_id],
        )?;
        tx.execute(
            "DELETE FROM notes WHERE session_id = ?1",
            params![session_id],
        )?;
        tx.execute("DELETE FROM sessions WHERE id = ?1", params![session_id])?;
        tx.commit()?;
        Ok(())
    }

    /// Removes every session but keeps the vectors (see `clear_session`).
    pub fn clear(&self) -> Result<()> {
        self.conn.execute_batch(
            "DELETE FROM lines; DELETE FROM summaries; DELETE FROM sessions; DELETE FROM chunks;
             DELETE FROM notes;",
        )?;
        Ok(())
    }

    /// Adds a session's notes (`kute notes`) to keyword search; `clear_session` removes them.
    pub fn add_notes(&self, session_id: &str, notes: &str) -> Result<()> {
        self.conn.execute(
            "INSERT INTO notes (text, session_id) VALUES (?1, ?2)",
            params![notes, session_id],
        )?;
        Ok(())
    }

    pub fn add_chunks(&self, session_id: &str, chunks: &[Chunk]) -> Result<()> {
        let tx = self.conn.unchecked_transaction()?;
        {
            let mut insert = tx.prepare(
                "INSERT INTO chunks (session_id, conversation, kind, start_ms, end_ms, text, hash,
                                     words)
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8)",
            )?;
            for c in chunks {
                insert.execute(params![
                    session_id,
                    c.conversation,
                    c.kind.as_str(),
                    c.start_ms.map(|v| v as i64),
                    c.end_ms.map(|v| v as i64),
                    c.text,
                    c.hash(),
                    semantic::words(&c.text) as i64,
                ])?;
            }
        }
        tx.commit()?;
        Ok(())
    }

    /// Deletes vectors no chunk has the text of any more.
    pub fn prune_vectors(&self) -> Result<()> {
        self.conn.execute(
            "DELETE FROM vectors WHERE hash NOT IN (SELECT hash FROM chunks)",
            [],
        )?;
        Ok(())
    }

    /// (hash, text) of each distinct chunk text, of one session or all, with no vector from
    /// `model` yet. Chunks too short to mean anything (a lone "..." or "Okay.") are left out:
    /// they would be close to every query.
    pub fn unembedded(
        &self,
        model: &str,
        session_id: Option<&str>,
    ) -> Result<Vec<(String, String)>> {
        let mut stmt = self.conn.prepare(
            "SELECT hash, MIN(text) FROM chunks
              WHERE (?2 IS NULL OR session_id = ?2) AND words >= ?3
                AND hash NOT IN (SELECT hash FROM vectors WHERE model = ?1)
              GROUP BY hash ORDER BY MIN(id)",
        )?;
        let rows = stmt.query_map(
            params![model, session_id, semantic::MIN_WORDS as i64],
            |r| Ok((r.get(0)?, r.get(1)?)),
        )?;
        Ok(rows.collect::<rusqlite::Result<Vec<_>>>()?)
    }

    /// Saves vectors from `model`, and drops any from other models: only one is searched.
    pub fn store_vectors(&self, model: &str, rows: &[(&str, &[f32])]) -> Result<()> {
        let tx = self.conn.unchecked_transaction()?;
        tx.execute("DELETE FROM vectors WHERE model != ?1", params![model])?;
        {
            let mut insert = tx.prepare(
                "INSERT OR REPLACE INTO vectors (model, hash, vector) VALUES (?1, ?2, ?3)",
            )?;
            for (hash, v) in rows {
                let blob: Vec<u8> = v.iter().flat_map(|x| x.to_le_bytes()).collect();
                insert.execute(params![model, hash, blob])?;
            }
        }
        tx.commit()?;
        Ok(())
    }

    /// (chunks with a vector from `model`, chunks long enough to get one).
    pub fn embedded_count(&self, model: &str) -> Result<(usize, usize)> {
        Ok(self.conn.query_row(
            "SELECT COUNT(v.hash), COUNT(*) FROM chunks c
               LEFT JOIN vectors v ON v.hash = c.hash AND v.model = ?1
              WHERE c.words >= ?2",
            params![model, semantic::MIN_WORDS as i64],
            |r| Ok((r.get::<_, i64>(0)? as usize, r.get::<_, i64>(1)? as usize)),
        )?)
    }

    /// The `limit` chunks closest to `query` (a unit vector from `model`), best first, with
    /// their cosine similarity. Compares against every vector: at a few hundred thousand
    /// chunks that is still well under a second, and needs no vector extension.
    pub fn nearest(&self, model: &str, query: &[f32], limit: usize) -> Result<Vec<(i64, f32)>> {
        let mut stmt = self.conn.prepare(
            "SELECT c.id, v.vector FROM chunks c JOIN vectors v ON v.hash = c.hash AND v.model = ?1",
        )?;
        let mut rows = stmt.query(params![model])?;
        if limit == 0 {
            return Ok(Vec::new());
        }
        let mut best: Vec<(i64, f32)> = Vec::with_capacity(limit + 1);
        while let Some(row) = rows.next()? {
            let blob = row.get_ref(1)?.as_blob()?;
            if blob.len() != query.len() * 4 {
                continue;
            }
            let score: f32 = blob
                .as_chunks::<4>()
                .0
                .iter()
                .zip(query)
                .map(|(b, q)| f32::from_le_bytes(*b) * q)
                .sum();
            if best.len() < limit || score > best[best.len() - 1].1 {
                let at = best.partition_point(|(_, s)| *s >= score);
                best.insert(at, (row.get(0)?, score));
                best.truncate(limit);
            }
        }
        Ok(best)
    }

    /// The chunk a keyword hit falls in: for a line, the first chunk spanning its time; for
    /// a summary or notes, the chunk with the first word the snippet marks as matched (the
    /// first chunk if none has it).
    pub fn chunk_for(&self, hit: &Hit) -> Result<Option<i64>> {
        let (kind, conversation, t) = match hit.kind {
            HitKind::Line => (
                ChunkKind::Lines,
                Some(hit.conversation),
                hit.t_ms.map(|t| t as i64),
            ),
            HitKind::Summary => (ChunkKind::Summary, Some(hit.conversation), None),
            HitKind::Notes => (ChunkKind::Notes, None, None),
        };
        let mut stmt = self.conn.prepare(
            "SELECT id, text FROM chunks
              WHERE session_id = ?1 AND conversation IS ?2 AND kind = ?3
                AND (?4 IS NULL OR (start_ms <= ?4 AND end_ms >= ?4))
              ORDER BY id",
        )?;
        let candidates = stmt
            .query_map(
                params![hit.session_id, conversation, kind.as_str(), t],
                |r| Ok((r.get::<_, i64>(0)?, r.get::<_, String>(1)?)),
            )?
            .collect::<rusqlite::Result<Vec<_>>>()?;
        let matched = hit.matched.as_ref().map(|w| w.to_lowercase());
        let best = matched
            .and_then(|w| candidates.iter().find(|(_, text)| has_word(text, &w)))
            .or(candidates.first())
            .map(|(id, _)| *id);
        Ok(best)
    }

    pub fn chunk(&self, id: i64) -> Result<Option<ChunkHit>> {
        Ok(self
            .conn
            .query_row(
                "SELECT c.session_id, s.title, s.started_at, c.conversation, c.kind, c.start_ms,
                        c.end_ms, c.text
                   FROM chunks c JOIN sessions s ON s.id = c.session_id WHERE c.id = ?1",
                params![id],
                |r| {
                    Ok(ChunkHit {
                        session_id: r.get(0)?,
                        title: r.get(1)?,
                        started_at: r.get(2)?,
                        conversation: r.get::<_, Option<i64>>(3)?.map(|v| v as u32),
                        kind: r.get::<_, String>(4)?,
                        start_ms: r.get::<_, Option<i64>>(5)?.map(|v| v as u64),
                        end_ms: r.get::<_, Option<i64>>(6)?.map(|v| v as u64),
                        text: r.get(7)?,
                    })
                },
            )
            .optional()?)
    }

    /// Lines and summaries with every word of `query`, best first.
    pub fn search(&self, query: &str, limit: usize) -> Result<Vec<Hit>> {
        match fts_query(query) {
            Some(fts) => self.search_fts(&fts, limit),
            None => Ok(Vec::new()),
        }
    }

    /// Lines and summaries with any word of `query`, best first: BM25 ranks the ones with
    /// more (and rarer) words higher. For hybrid search, where a question in plain words
    /// rarely has all of them in one line.
    pub fn search_any(&self, query: &str, limit: usize) -> Result<Vec<Hit>> {
        match fts_terms(query) {
            Some(terms) => self.search_fts(&terms.join(" OR "), limit),
            None => Ok(Vec::new()),
        }
    }

    fn search_fts(&self, fts: &str, limit: usize) -> Result<Vec<Hit>> {
        let mut stmt = self.conn.prepare(
            "SELECT 'line', lines.session_id, lines.conversation, lines.t_ms, lines.track, lines.text,
                    s.started_at, s.title, bm25(lines) AS rank
               FROM lines JOIN sessions s ON s.id = lines.session_id
              WHERE lines MATCH ?1
             UNION ALL
             SELECT 'summary', summaries.session_id, summaries.conversation, NULL, NULL,
                    snippet(summaries, 0, char(2), char(3), '…', 12),
                    s.started_at, s.title, bm25(summaries) AS rank
               FROM summaries JOIN sessions s ON s.id = summaries.session_id
              WHERE summaries MATCH ?1
             UNION ALL
             SELECT 'notes', notes.session_id, 0, NULL, NULL,
                    snippet(notes, 0, char(2), char(3), '…', 12),
                    s.started_at, s.title, bm25(notes) AS rank
               FROM notes JOIN sessions s ON s.id = notes.session_id
              WHERE notes MATCH ?1
             ORDER BY rank
             LIMIT ?2",
        )?;
        let rows = stmt.query_map(params![fts, limit as i64], |r| {
            let kind: String = r.get(0)?;
            let text: String = r.get(5)?;
            Ok(Hit {
                kind: match kind.as_str() {
                    "line" => HitKind::Line,
                    "summary" => HitKind::Summary,
                    _ => HitKind::Notes,
                },
                session_id: r.get(1)?,
                conversation: r.get::<_, i64>(2)? as u32,
                t_ms: r.get::<_, Option<i64>>(3)?.map(|v| v as u64),
                track: r.get(4)?,
                matched: marked_word(&text).map(str::to_string),
                text: text.replace(MARK_OPEN, "[").replace(MARK_CLOSE, "]"),
                started_at: r.get(6)?,
                title: r.get(7)?,
            })
        })?;
        Ok(rows.collect::<rusqlite::Result<Vec<_>>>()?)
    }
}

/// A chunk found by semantic or hybrid search.
#[derive(Debug, Clone)]
pub struct ChunkHit {
    pub session_id: String,
    pub title: Option<String>,
    /// RFC 9557, as stored in `meta.toml`.
    pub started_at: String,
    pub conversation: Option<u32>,
    /// `lines`, `summary` or `notes` (`ChunkKind::parse`).
    pub kind: String,
    pub start_ms: Option<u64>,
    pub end_ms: Option<u64>,
    pub text: String,
}

/// Turns free text into an FTS5 query where every term is a quoted literal.
pub fn fts_query(input: &str) -> Option<String> {
    fts_terms(input).map(|terms| terms.join(" "))
}

/// Whether `text` has `word` (lowercase) as a whole word, as FTS5's tokenizer splits them:
/// "art" is not in "partial".
fn has_word(text: &str, word: &str) -> bool {
    text.split(|c: char| !c.is_alphanumeric())
        .any(|t| t.to_lowercase() == word)
}

/// The first word `snippet()` marked as matched, if any.
fn marked_word(snippet: &str) -> Option<&str> {
    let start = snippet.find(MARK_OPEN)? + MARK_OPEN.len_utf8();
    let len = snippet[start..].find(MARK_CLOSE)?;
    Some(&snippet[start..start + len]).filter(|w| !w.is_empty())
}

/// The words of `input` as quoted FTS5 literals; `None` when it has none.
fn fts_terms(input: &str) -> Option<Vec<String>> {
    let terms: Vec<String> = input
        .split_whitespace()
        .filter(|t| t.chars().any(char::is_alphanumeric))
        .map(|t| format!("\"{}\"", t.replace('"', "\"\"")))
        .collect();
    (!terms.is_empty()).then_some(terms)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::store::{Track, Trigger, TriggerKind};

    fn meta(id: &str) -> Meta {
        let mut m = Meta::new(
            id.into(),
            "2026-10-08T09:00:00+02:00[+02:00]".parse().unwrap(),
            Trigger {
                kind: TriggerKind::Import,
                app_name: None,
                binary: None,
            },
            "auto".into(),
        );
        m.title = Some("Sync".into());
        m
    }

    fn line(start_ms: u64, track: Track, text: &str) -> Line {
        Line {
            start_ms,
            track,
            text: text.into(),
        }
    }

    fn seeded() -> Index {
        let idx = Index::open_in_memory().unwrap();
        idx.upsert_session(&meta("s1")).unwrap();
        idx.replace_lines(
            "s1",
            1,
            &[
                line(1_000, Track::Me, "Perché l'ho fatto in C++?"),
                line(2_000, Track::Others, "the differential download is ready"),
            ],
        )
        .unwrap();
        idx.replace_summary(
            "s1",
            1,
            Some("## Decisions\n\nShip the differential download."),
        )
        .unwrap();
        idx
    }

    #[test]
    fn fts_query_quotes_every_term() {
        assert_eq!(fts_query("  "), None);
        assert_eq!(fts_query("\" -- ?"), None);
        assert_eq!(fts_query("a \"b\""), Some("\"a\" \"\"\"b\"\"\"".into()));
    }

    #[test]
    fn finds_lines_and_summaries() {
        let idx = seeded();
        let hits = idx.search("differential", 10).unwrap();
        assert_eq!(hits.len(), 2);
        let line_hit = hits.iter().find(|h| h.kind == HitKind::Line).unwrap();
        assert_eq!(line_hit.t_ms, Some(2_000));
        assert_eq!(line_hit.track.as_deref(), Some("others"));
        assert_eq!(line_hit.title.as_deref(), Some("Sync"));
        assert!(
            hits.iter()
                .any(|h| h.kind == HitKind::Summary && h.text.contains("differential"))
        );
    }

    #[test]
    fn search_handles_fts_syntax_literally() {
        let idx = seeded();
        for q in [
            "l'ho",
            "C++",
            "perche",
            "\"",
            "-x",
            "AND",
            "differential AND",
        ] {
            let result = idx.search(q, 10);
            assert!(result.is_ok(), "{q:?}: {:?}", result.err());
        }
        assert_eq!(idx.search("perche", 10).unwrap().len(), 1);
        assert_eq!(idx.search("l'ho", 10).unwrap().len(), 1);
        assert_eq!(idx.search("C++", 10).unwrap().len(), 1);
        assert!(idx.search("AND", 10).unwrap().is_empty());
    }

    #[test]
    fn search_any_needs_only_one_word() {
        let idx = seeded();
        assert!(
            idx.search("when is the download ready", 10)
                .unwrap()
                .is_empty()
        );
        let hits = idx.search_any("when is the download ready", 10).unwrap();
        // The line has "download" and "ready", the summary only "download": it ranks lower.
        assert_eq!(hits.len(), 2);
        assert_eq!(hits[0].kind, HitKind::Line);
        assert!(idx.search_any("\" OR", 10).unwrap().len() <= 2);
    }

    #[test]
    fn replace_and_delete() {
        let idx = seeded();
        idx.replace_lines("s1", 1, &[line(0, Track::Me, "something else")])
            .unwrap();
        assert!(
            idx.search("differential", 10)
                .unwrap()
                .iter()
                .all(|h| h.kind == HitKind::Summary)
        );
        idx.replace_summary("s1", 1, None).unwrap();
        assert!(idx.search("differential", 10).unwrap().is_empty());
        idx.delete_session("s1").unwrap();
        assert!(idx.search("something", 10).unwrap().is_empty());
    }

    fn chunk(conversation: u32, start: u64, end: u64, text: &str) -> Chunk {
        Chunk {
            kind: ChunkKind::Lines,
            conversation: Some(conversation),
            start_ms: Some(start),
            end_ms: Some(end),
            text: text.into(),
        }
    }

    fn unit(v: &[f32]) -> Vec<f32> {
        let n = v.iter().map(|x| x * x).sum::<f32>().sqrt();
        v.iter().map(|x| x / n).collect()
    }

    #[test]
    fn nearest_ranks_chunks_by_similarity() {
        let idx = seeded();
        idx.add_chunks(
            "s1",
            &[
                chunk(1, 1_000, 2_000, "the download is ready now"),
                chunk(1, 2_000, 3_000, "what do we eat for lunch"),
            ],
        )
        .unwrap();
        assert_eq!(idx.unembedded("m", None).unwrap().len(), 2);
        let download = semantic::text_hash("the download is ready now");
        let lunch = semantic::text_hash("what do we eat for lunch");
        idx.store_vectors(
            "m",
            &[
                (&download, &unit(&[1.0, 0.0])),
                (&lunch, &unit(&[0.0, 1.0])),
            ],
        )
        .unwrap();
        assert!(idx.unembedded("m", None).unwrap().is_empty());
        assert_eq!(idx.embedded_count("m").unwrap(), (2, 2));
        // Too short to embed: it maps keyword hits but gets no vector.
        idx.add_chunks("s1", &[chunk(1, 3_000, 3_000, "...")])
            .unwrap();
        assert!(idx.unembedded("m", None).unwrap().is_empty());
        assert_eq!(idx.embedded_count("m").unwrap(), (2, 2));

        let near = idx.nearest("m", &unit(&[0.9, 0.1]), 5).unwrap();
        assert_eq!(near.len(), 2);
        let first = idx.chunk(near[0].0).unwrap().unwrap();
        assert_eq!(first.text, "the download is ready now");
        assert_eq!(first.title.as_deref(), Some("Sync"));
        assert!(near[0].1 > near[1].1);
        assert_eq!(idx.nearest("m", &unit(&[0.9, 0.1]), 1).unwrap().len(), 1);
        assert!(idx.nearest("m", &unit(&[0.9, 0.1]), 0).unwrap().is_empty());
        // Another model's vectors replace these: only one model is searched.
        idx.store_vectors("other", &[(&lunch, &unit(&[1.0, 1.0]))])
            .unwrap();
        assert!(idx.nearest("m", &[1.0, 0.0], 5).unwrap().is_empty());
    }

    #[test]
    fn keyword_hits_map_to_their_chunk() {
        let idx = seeded();
        idx.add_chunks(
            "s1",
            &[
                chunk(1, 0, 1_000, "first"),
                chunk(1, 1_000, 2_000, "second"),
                Chunk {
                    kind: ChunkKind::Summary,
                    conversation: Some(1),
                    start_ms: None,
                    end_ms: None,
                    text: "summary".into(),
                },
            ],
        )
        .unwrap();
        let hits = idx.search("differential", 10).unwrap();
        for hit in hits {
            let id = idx.chunk_for(&hit).unwrap().unwrap();
            let c = idx.chunk(id).unwrap().unwrap();
            match hit.kind {
                // The line at 2 s is only in the second chunk.
                HitKind::Line => assert_eq!(c.text, "second"),
                HitKind::Summary => assert_eq!(c.text, "summary"),
                HitKind::Notes => unreachable!("no notes in this index"),
            }
        }
    }

    #[test]
    fn a_summary_hit_maps_to_the_chunk_with_the_word() {
        let idx = Index::open_in_memory().unwrap();
        idx.upsert_session(&meta("s1")).unwrap();
        let first = "Budget and hiring were discussed at length today [timeline].";
        let second = "[Timeline] the heating gets fixed next week by the landlord.";
        idx.replace_summary("s1", 1, Some(&format!("{first}\n\n{second}")))
            .unwrap();
        let summary = |text: &str| Chunk {
            kind: ChunkKind::Summary,
            conversation: Some(1),
            start_ms: None,
            end_ms: None,
            text: text.into(),
        };
        idx.add_chunks("s1", &[summary(first), summary(second)])
            .unwrap();
        let hit = idx.search("heating", 5).unwrap().remove(0);
        let id = idx.chunk_for(&hit).unwrap().unwrap();
        assert_eq!(idx.chunk(id).unwrap().unwrap().text, second);
        // The brackets in the text aren't taken for the match, and the match shows as [...].
        assert_eq!(hit.matched.as_deref(), Some("heating"));
        assert!(
            hit.text.contains("[Timeline] the [heating]"),
            "{}",
            hit.text
        );
        assert_eq!(marked_word("…the \u{2}heating\u{3} gets"), Some("heating"));
        assert_eq!(marked_word("no marks"), None);
        assert!(has_word("The Heating, fixed", "heating"));
        assert!(!has_word("a partial fix", "art"));
    }

    #[test]
    fn notes_are_found_by_keyword_and_map_to_their_chunk() {
        let idx = seeded();
        let notes = "Jordan is the new contractor for the roof";
        idx.add_notes("s1", notes).unwrap();
        idx.add_chunks(
            "s1",
            &[Chunk {
                kind: ChunkKind::Notes,
                conversation: None,
                start_ms: None,
                end_ms: None,
                text: notes.into(),
            }],
        )
        .unwrap();
        let hits = idx.search("contractor", 5).unwrap();
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].kind, HitKind::Notes);
        let id = idx.chunk_for(&hits[0]).unwrap().unwrap();
        assert_eq!(idx.chunk(id).unwrap().unwrap().kind, "notes");
        idx.clear_session("s1").unwrap();
        assert!(idx.search("contractor", 5).unwrap().is_empty());
    }

    #[test]
    fn vectors_outlive_a_reindex_but_not_a_delete() {
        let idx = seeded();
        idx.add_chunks("s1", &[chunk(1, 0, 0, "this chunk keeps its vector")])
            .unwrap();
        let hash = semantic::text_hash("this chunk keeps its vector");
        idx.store_vectors("m", &[(&hash, &[1.0])]).unwrap();
        // A reindex clears the rows and writes the same chunk again.
        idx.clear_session("s1").unwrap();
        idx.add_chunks("s1", &[chunk(1, 0, 0, "this chunk keeps its vector")])
            .unwrap();
        idx.prune_vectors().unwrap();
        assert!(idx.unembedded("m", Some("s1")).unwrap().is_empty());
        // Deleting the session takes its vectors with it.
        idx.delete_session("s1").unwrap();
        let left: i64 = idx
            .conn
            .query_row("SELECT COUNT(*) FROM vectors", [], |r| r.get(0))
            .unwrap();
        assert_eq!(left, 0);
    }

    #[test]
    fn an_index_from_another_schema_version_is_recreated() {
        let tmp = tempfile::tempdir().unwrap();
        let path = tmp.path().join("index.sqlite");
        // A table with the right name and the wrong columns, and no version: an older kute.
        Connection::open(&path)
            .unwrap()
            .execute_batch("CREATE TABLE sessions (id TEXT PRIMARY KEY);")
            .unwrap();

        let idx = Index::open(&path).unwrap();
        assert!(idx.recreated());
        idx.upsert_session(&meta("s1")).unwrap();
        drop(idx);

        let idx = Index::open(&path).unwrap();
        assert!(!idx.recreated());
        let version: i64 = idx
            .conn
            .pragma_query_value(None, "user_version", |r| r.get(0))
            .unwrap();
        assert_eq!(version, SCHEMA_VERSION);
    }
}
