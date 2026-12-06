//! `kute daemon`: detects calls, records them, and queues their processing on the worker.
//!
//! `Daemon::handle` is the only place state changes. `run` feeds it events from the
//! PipeWire monitor, the control socket, the worker and a 500 ms tick, with the time
//! since the daemon started; tests feed it directly with a fake clock.

use crate::capture::CaptureSource;
use crate::config::Config;
use crate::detect::{Action, DetectError, Detector, Phase};
use crate::ipc::{self, Incoming, Request, Response, Status};
use crate::jobs::Job;
use crate::live::{self, LiveSession, StartRequest};
use crate::models;
use crate::notify::{self, Click, Desktop, Notifier, Silent};
use crate::pipeline;
use crate::pw::{App, MonitorEvent, Snapshot};
use crate::recorder::VadFactory;
use crate::store::Store;
use crate::transcribe::SpeechDetector;
use crate::transcribe::whisper::SileroVad;
use crate::tray::{Tray, TrayAction};
use crate::worker::{self, WorkerDone, WorkerMsg};
use anyhow::{Context, Result, bail};
use std::collections::VecDeque;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::mpsc::{self, Receiver, Sender};
use std::thread;
use std::time::{Duration, Instant};

/// How often the detector and the live session are looked at between graph changes.
const TICK: Duration = Duration::from_millis(500);
/// A capture that dies this soon after its session started points at pw-record itself.
const BROKEN_CAPTURE_MS: u64 = 5_000;

pub enum Event {
    Monitor(MonitorEvent),
    Ipc(Incoming),
    Worker(WorkerDone),
    /// A notification's Stop or Discard button.
    Click(Click),
    /// The tray icon's menu.
    Tray(TrayAction),
    Tick,
}

pub struct Daemon {
    store: Store,
    config: Config,
    detector: Detector,
    live: Option<LiveSession>,
    /// The last graph snapshot: default devices and sources for the next session.
    snapshot: Snapshot,
    queue: VecDeque<Job>,
    running: Option<Job>,
    /// Processing to run again once its time (daemon ms) comes, after failed transcriptions.
    retries: Vec<(u64, Job)>,
    /// Sessions discarded while a job was running: that job may index them again before
    /// it notices the folder is gone, so they leave the index once more when it ends.
    discarded: Vec<String>,
    worker: Sender<WorkerMsg>,
    source: Box<dyn CaptureSource>,
    vad: VadFactory,
    notifier: Box<dyn Notifier>,
    /// The tray's Quit: the event loop ends once all the queued and running work is done.
    quitting: bool,
}

impl Daemon {
    pub fn new(
        store: Store,
        config: Config,
        source: Box<dyn CaptureSource>,
        vad: VadFactory,
        worker: Sender<WorkerMsg>,
    ) -> Daemon {
        Daemon {
            detector: Detector::new(&config.detect, std::process::id()),
            store,
            config,
            live: None,
            snapshot: Snapshot::default(),
            queue: VecDeque::new(),
            running: None,
            retries: Vec::new(),
            discarded: Vec::new(),
            worker,
            source,
            vad,
            notifier: Box::new(Silent),
            quitting: false,
        }
    }

    /// True once Quit was chosen, nothing is recording, and every queued and running job is
    /// done. Scheduled retries don't count: quitting drops them, and their sessions stay in
    /// `processing`, which the next start processes again.
    pub fn ready_to_quit(&self) -> bool {
        self.quitting && self.live.is_none() && self.queue.is_empty() && self.running.is_none()
    }

    /// Where announcements go (recording, a summary is ready, a failure). Silent unless set.
    pub fn with_notifier(mut self, notifier: Box<dyn Notifier>) -> Daemon {
        self.notifier = notifier;
        self
    }

    pub fn handle(&mut self, event: Event, now_ms: u64) -> Result<()> {
        match event {
            Event::Monitor(MonitorEvent::Snapshot(snapshot)) => {
                self.snapshot = snapshot;
                let streams = self.snapshot.streams.clone();
                self.detect(|d| d.streams(&streams, now_ms))
            }
            Event::Monitor(MonitorEvent::Disconnected(reason)) => {
                self.disconnected(&reason, now_ms)
            }
            Event::Tick => self.tick(now_ms),
            Event::Ipc(Incoming { request, reply }) => {
                let response = self.request(request, now_ms);
                // The client may have given up waiting.
                let _ = reply.send(response);
                Ok(())
            }
            Event::Worker(done) => self.done(done, now_ms),
            Event::Click(click) => {
                self.click(click, now_ms);
                Ok(())
            }
            Event::Tray(action) => {
                self.tray(action, now_ms);
                Ok(())
            }
        }
    }

    pub fn status(&self) -> Status {
        Status {
            phase: self.detector.phase(),
            paused: self.detector.paused(),
            session: self.live.as_ref().map(|l| l.id().to_owned()),
            app: self.detector.trigger().and_then(app_label),
            queued: self.queue.len(),
            retrying: self.retries.len(),
            running_job: self.running.as_ref().map(ToString::to_string),
            quitting: self.quitting,
        }
    }

    /// Spec: "close the current session as if it ended". The graph is unknown until the
    /// monitor reconnects, so the detector sees no streams: an automatic session ends the
    /// way it would if the call had ended, unless the call is back in time; a manual one
    /// carries on. Not the user's stop, so nothing blocks the call from being picked up
    /// again (R24); a block the user's stop already set stays until a snapshot after the
    /// reconnect shows the mic gone (R26).
    fn disconnected(&mut self, reason: &str, now_ms: u64) -> Result<()> {
        eprintln!("kute: lost the PipeWire graph: {reason}");
        self.snapshot = Snapshot::default();
        self.detect(|d| d.graph_lost(now_ms))
    }

    fn tick(&mut self, now_ms: u64) -> Result<()> {
        if let Some(live) = &mut self.live {
            let id = live.id().to_owned();
            let pumped = live.pump();
            let mut failed = live.failed().map(str::to_owned);
            let has_audio = live.has_audio();
            match pumped {
                Ok(closed) if !closed.is_empty() => {
                    self.enqueue(Job::Process { id: id.clone() })?
                }
                Ok(_) => {}
                // Saving a conversation failed (disk full): keep what was written.
                Err(e) => failed = failed.or(Some(format!("{e:#}"))),
            }
            if let Some(reason) = failed {
                eprintln!("kute: {id}: ending the session: {reason}");
                self.end_failed(&id, &reason, has_audio, now_ms)?;
            }
        }
        self.detect(|d| d.tick(now_ms))?;

        let (due, later) = std::mem::take(&mut self.retries)
            .into_iter()
            .partition(|(at, _)| *at <= now_ms);
        self.retries = later;
        for (_, job) in due {
            self.enqueue(job)?;
        }
        // Work held for a recording that ended without queuing anything new.
        self.start_next()
    }

    /// Ends a session whose recording failed. That is not the user's stop, so a call still
    /// in progress may start a new session (R24), unless the capture died within
    /// `BROKEN_CAPTURE_MS` of starting: pw-record itself is then likely broken, and would
    /// fail the same way every tick. A Tentative session with no audio is discarded.
    fn end_failed(&mut self, id: &str, reason: &str, has_audio: bool, now_ms: u64) -> Result<()> {
        let discard = self.detector.phase() == Phase::Tentative && !has_audio;
        let app = self.status().app;
        self.notifier.notify(notify::recording_failed_note(
            id,
            app.as_deref(),
            reason,
            !discard,
        ));
        let early = self
            .detector
            .started_ms()
            .is_some_and(|started| now_ms.saturating_sub(started) < BROKEN_CAPTURE_MS);
        let ended = match (discard, early) {
            (false, false) => self.detector.stop_unblocked(),
            (false, true) => self.detector.stop(),
            (true, false) => self.detector.discard_unblocked(),
            (true, true) => self.detector.discard(),
        };
        // The detector already counts the session as over: end it here too, so the two
        // agree and this doesn't come back every tick.
        let actions = ended.unwrap_or_else(|_| {
            vec![if discard {
                Action::Discard
            } else {
                Action::Finish
            }]
        });
        self.apply(actions)
    }

    /// A notification's Stop or Discard, for the session it was shown for: by the time it is
    /// clicked, that one may be over and another recording.
    fn click(&mut self, click: Click, now_ms: u64) {
        let (request, id) = match click {
            Click::Stop(id) => (Request::Stop, id),
            Click::Discard(id) => (Request::Discard, id),
            Click::OpenSummary(_) | Click::OpenFolder(_) => return,
        };
        self.act(request, Some(&id), "the notification", now_ms);
    }

    /// The tray menu's choice. Stop and Discard name the session the menu showed, like a
    /// notification's buttons.
    fn tray(&mut self, action: TrayAction, now_ms: u64) {
        let (request, id) = match action {
            // The session's details, typed in while it records (or since it stopped).
            TrayAction::Edit(job) => {
                eprintln!("kute: {job} (from the tray)");
                if let Err(e) = self.enqueue(job) {
                    eprintln!("kute: {e:#}");
                }
                return;
            }
            TrayAction::Record => (Request::Record { title: None }, None),
            TrayAction::Stop(id) => (Request::Stop, Some(id)),
            TrayAction::Discard(id) => (Request::Discard, Some(id)),
            TrayAction::Pause => (Request::Pause, None),
            TrayAction::Resume => (Request::Resume, None),
            TrayAction::Quit => return self.quit(now_ms),
        };
        self.act(request, id.as_deref(), "the tray", now_ms);
    }

    /// Ends the recording the way pausing does, a call kept and a mic check (Tentative)
    /// dropped, stops listening for calls, then has the event loop end once every queued and
    /// running job is done, the recording's transcription included (see `ready_to_quit`).
    /// A clean exit is not restarted by the systemd unit (`Restart=on-failure`) or the
    /// launchd agent (`SuccessfulExit` false).
    fn quit(&mut self, now_ms: u64) {
        if self.live.is_some() {
            let request = if self.detector.phase() == Phase::Tentative {
                Request::Discard
            } else {
                Request::Stop
            };
            self.act(request, None, "Quit in the tray", now_ms);
        }
        // If stopping failed, drop the session anyway so quitting can't get stuck. That stops
        // the recording, and the next start recovers the session.
        if let Some(live) = self.live.take() {
            eprintln!(
                "kute: couldn't stop {}; it will be recovered on next start",
                live.id()
            );
        }
        // No new call is picked up while the last jobs finish.
        let actions = self.detector.pause();
        if let Err(e) = self.apply(actions) {
            eprintln!("kute: {e:#}");
        }
        self.quitting = true;
        // Retries can be minutes away, so they don't hold Quit. Their sessions are still in
        // `processing`, so the next start processes them again.
        self.retries.clear();
        // Stopping queued the recording's processing; with nothing running yet, nothing
        // else would start it.
        if let Err(e) = self.start_next() {
            eprintln!("kute: {e:#}");
        }
        if self.ready_to_quit() {
            eprintln!("kute: quitting (from the tray)");
        } else {
            eprintln!("kute: quitting (from the tray) once the queued jobs are done");
        }
    }

    /// Runs a request from a button, and logs what came of it. `for_id` is the session the
    /// button was shown for; if another one is recording by now, nothing happens.
    fn act(&mut self, request: Request, for_id: Option<&str>, from: &str, now_ms: u64) {
        if let Some(id) = for_id
            && self.live_id() != id
        {
            eprintln!("kute: {id} is no longer recording; ignoring {from}");
            return;
        }
        match self.request(request, now_ms) {
            Response::Ok { message } => eprintln!("kute: {message} (from {from})"),
            Response::Error { message } => eprintln!("kute: {message}"),
            Response::Status { .. } | Response::Identity { .. } => {}
        }
    }

    /// Answers a control request. Errors become the reply; the ones that are not just a
    /// request that doesn't apply are logged too.
    fn request(&mut self, request: Request, now_ms: u64) -> Response {
        self.control(request, now_ms).unwrap_or_else(|e| {
            if e.downcast_ref::<DetectError>().is_none() {
                eprintln!("kute: {e:#}");
            }
            Response::Error {
                message: format!("{e:#}"),
            }
        })
    }

    fn control(&mut self, request: Request, now_ms: u64) -> Result<Response> {
        let message = match request {
            Request::Status => {
                return Ok(Response::Status {
                    status: self.status(),
                });
            }
            Request::Identity => {
                return Ok(Response::Identity {
                    config: self.config.source.clone(),
                    // Absolute, so a client in another working directory compares the
                    // same folder.
                    archive: std::fs::canonicalize(self.store.root())
                        .unwrap_or_else(|_| self.store.root().to_path_buf()),
                });
            }
            Request::Record { .. } | Request::Resume if self.quitting => {
                bail!("kute is quitting");
            }
            Request::Record { title } => {
                let actions = match self.detector.record(now_ms) {
                    Err(DetectError::AlreadyRecording) => {
                        return Ok(Response::Error {
                            message: format!("already recording {}", self.live_id()),
                        });
                    }
                    other => other?,
                };
                self.apply(actions)?;
                let id = self.live_id();
                if let Some(title) = title {
                    self.store
                        .session(&id)?
                        .update_meta(|m| m.title = Some(title))?;
                }
                format!("recording {id}")
            }
            Request::Stop => {
                let id = self.live_id();
                let actions = self.detector.stop()?;
                self.apply(actions)?;
                format!("stopped {id}")
            }
            Request::Discard => {
                let id = self.live_id();
                let actions = self.detector.discard()?;
                self.apply(actions)?;
                format!("discarded {id}")
            }
            Request::Pause => {
                let actions = self.detector.pause();
                self.apply(actions)?;
                "paused".into()
            }
            Request::Resume => {
                self.detector.resume();
                // A call already in progress shows up in the last snapshot, which may be
                // the last one for a while.
                let streams = self.snapshot.streams.clone();
                self.detect(|d| d.streams(&streams, now_ms))?;
                "resumed".into()
            }
            Request::Delete { id } => {
                let session = self.store.session(&id)?;
                if self.live.as_ref().is_some_and(|l| l.id() == id) {
                    bail!("{id} is still recording; `kute discard` stops and deletes it");
                }
                // A failed delete leaves the session whole, jobs and all.
                session.delete()?;
                self.forget(&id, true);
                eprintln!("kute: deleted {id}");
                format!("deleted {id}")
            }
            Request::Job { job } => {
                let message = format!("queued {job}");
                self.enqueue(job)?;
                message
            }
        };
        Ok(Response::Ok { message })
    }

    fn done(&mut self, done: WorkerDone, now_ms: u64) -> Result<()> {
        self.running = None;
        match &done.result {
            Ok(outcome) if !outcome.message.is_empty() => {
                eprintln!(
                    "kute: {}: {}",
                    done.job,
                    outcome.message.replace('\n', "; ")
                )
            }
            Ok(_) => eprintln!("kute: {}: done", done.job),
            Err(e) => eprintln!("kute: {} failed: {e}", done.job),
        }
        // An import can take an id freed by a delete while it ran (same start time). The
        // session it made is a new one, so none of the cleanup below is for it.
        if matches!(done.job, Job::Import { .. })
            && let Some(id) = &done.session
            && self.store.session(id).is_ok()
        {
            self.discarded.retain(|d| d != id);
        }
        if let Ok(outcome) = &done.result {
            self.announce_summaries(outcome);
        }
        self.announce_problems(&done);
        let discarded = std::mem::take(&mut self.discarded);
        for id in &discarded {
            unindex(&self.store, id);
            // The job may have written into the folder after it was removed (a summary
            // creates its folder), leaving a stray copy behind. Which session a failed import
            // was on isn't always known, so this checks every one deleted while it ran.
            remove_leftovers(&self.store, id);
        }
        // Always `Process`, even after an `Import`: the session exists now. Not while
        // quitting: the session stays in `processing`, and the next start retries it.
        if let (Some(delay), Some(id)) = (done.retry_after, done.session)
            && !discarded.contains(&id)
            && !self.quitting
        {
            eprintln!("kute: transcribing {id} again in {} s", delay.as_secs());
            let at = now_ms.saturating_add(delay.as_millis() as u64);
            self.retries.push((at, Job::Process { id }));
        }
        self.start_next()
    }

    /// A notification for the summaries a job just wrote, if any. A session that's gone
    /// (discarded meanwhile) gets none.
    fn announce_summaries(&self, outcome: &crate::jobs::Outcome) {
        let Some(id) = &outcome.session else { return };
        if outcome.summarized.is_empty() {
            return;
        }
        let Ok(session) = self.store.session(id) else {
            return;
        };
        let Ok(meta) = session.load_meta() else {
            return;
        };
        if let Some(note) = notify::summary_note(&session, &meta, &outcome.summarized) {
            self.notifier.notify(note);
        }
    }

    /// A notification for what a job left failed, once nothing more will happen on its own
    /// (a transcription with retries left waits for them), or for a job that failed outright.
    fn announce_problems(&self, done: &WorkerDone) {
        // A job whose session was discarded or deleted while it ran fails on the missing
        // folder; that is no news.
        if done
            .job
            .session()
            .or(done.session.as_deref())
            .is_some_and(|id| self.discarded.iter().any(|d| d == id))
        {
            return;
        }
        if done.problems.is_empty() {
            if let Err(e) = &done.result {
                self.notifier
                    .notify(notify::job_failed_note(&done.job.to_string(), e));
            }
            return;
        }
        let Some(id) = &done.session else { return };
        let Ok(session) = self.store.session(id) else {
            return;
        };
        let Ok(meta) = session.load_meta() else {
            return;
        };
        if let Some(note) = notify::problems_note(&session, &meta, &done.problems) {
            self.notifier.notify(note);
        }
    }

    /// Queues a job and starts it if the worker is free. A `Process` already waiting
    /// covers a second one; one that is running doesn't, since it may have started before
    /// the conversations that prompted the second.
    fn enqueue(&mut self, job: Job) -> Result<()> {
        let covered = matches!(job, Job::Process { .. }) && self.queue.contains(&job);
        if job.edits_details() {
            // Saved now, so a Process job already running for the session uses the new
            // languages, notes and names from its next conversation on.
            if let Err(e) = crate::jobs::save_details(&job, &self.store) {
                eprintln!("kute: {job}: {e:#}");
            }
            // The job rewrites the documents; it is quick, so it goes ahead of all but
            // earlier edits.
            let at = self.queue.iter().take_while(|j| j.edits_details()).count();
            self.queue.insert(at, job);
        } else if !covered {
            self.queue.push_back(job);
        }
        self.start_next()
    }

    /// Starts the next queued job if the worker is free. With
    /// `processing.wait_for_recording_end`, audio work waits while a session records; edits
    /// queue ahead of it, so they still run.
    fn start_next(&mut self) -> Result<()> {
        if self.running.is_some() {
            return Ok(());
        }
        let holding = self.config.processing.wait_for_recording_end && self.live.is_some();
        if holding && self.queue.front().is_some_and(|job| !job.edits_details()) {
            return Ok(());
        }
        let Some(job) = self.queue.pop_front() else {
            return Ok(());
        };
        if self.worker.send(WorkerMsg::Run(job.clone())).is_err() {
            self.queue.push_front(job);
            anyhow::bail!("the worker has stopped");
        }
        self.running = Some(job);
        Ok(())
    }

    /// Runs the detector on a change the user didn't make. A manual session that ends there
    /// followed a call that has ended: the user expected to stop it, so a note says so.
    fn detect(&mut self, run: impl FnOnce(&mut Detector) -> Vec<Action>) -> Result<()> {
        let following = self
            .detector
            .following()
            .then(|| (self.live_id(), self.status().app));
        let actions = run(&mut self.detector);
        let ended = following.filter(|_| actions.contains(&Action::Finish));
        self.apply(actions)?;
        if let Some((id, app)) = ended {
            eprintln!("kute: {id}: the call ended, so the manual session did too");
            self.notifier
                .notify(notify::call_ended_note(&id, app.as_deref()));
        }
        Ok(())
    }

    fn apply(&mut self, actions: Vec<Action>) -> Result<()> {
        for action in actions {
            match action {
                Action::Start { trigger } => {
                    if let Err(e) = self.start(trigger) {
                        // Back to Idle: there is no session for the detector to track.
                        let _ = self.detector.discard();
                        return Err(e.context("could not start recording"));
                    }
                }
                Action::Commit => {
                    let app = self.status().app;
                    let id = self.live_id();
                    eprintln!(
                        "kute: recording {id} ({})",
                        app.as_deref().unwrap_or("manual")
                    );
                    self.notifier
                        .notify(notify::recording_note(&id, app.as_deref()));
                }
                Action::Finish => {
                    self.notifier.withdraw(notify::RECORDING);
                    let Some(live) = self.live.take() else {
                        continue;
                    };
                    let id = live.id().to_owned();
                    let session = live.finish().with_context(|| format!("finishing {id}"))?;
                    eprintln!("kute: finished {id}");
                    self.enqueue(Job::Process { id: session.id })?;
                }
                Action::Discard => {
                    self.notifier.withdraw(notify::RECORDING);
                    let Some(live) = self.live.take() else {
                        continue;
                    };
                    let id = live.id().to_owned();
                    let closed = live.has_closed_conversation();
                    live.discard().with_context(|| format!("discarding {id}"))?;
                    eprintln!("kute: discarded {id}");
                    self.forget(&id, closed);
                    // Work held back for the recording (`wait_for_recording_end`) may go.
                    self.start_next()?;
                }
            }
        }
        Ok(())
    }

    /// Drops what is left of a discarded session: the work queued for it and its rows in
    /// the search index, when it may have some: a conversation `closed`, or a job for it
    /// was queued, running or retrying. A mic check never gets that far, and skips opening
    /// the index here, which can wait on the worker's writes.
    fn forget(&mut self, id: &str, closed: bool) {
        let ours = |job: &Job| job.session() == Some(id);
        let indexed = closed
            || self.queue.iter().any(ours)
            || self.running.as_ref().is_some_and(ours)
            || self.retries.iter().any(|(_, job)| ours(job));
        self.queue.retain(|job| !ours(job));
        self.retries.retain(|(_, job)| !ours(job));
        if self.running.is_some() {
            self.discarded.push(id.to_owned());
        }
        if indexed {
            unindex(&self.store, id);
        }
    }

    fn start(&mut self, trigger: Option<App>) -> Result<()> {
        let mic_target = self.config.capture.mic.as_deref().and_then(|mic| {
            let found = self.snapshot.find_source(mic);
            if found.is_none() {
                eprintln!("kute: capture.mic {mic:?} matches no source; using the default");
            }
            found
        });
        let devices = (
            mic_target
                .clone()
                .or_else(|| self.snapshot.default_source.clone()),
            self.snapshot
                .default_sink
                .as_ref()
                .map(|sink| format!("{sink}.monitor")),
        );
        let app = trigger.as_ref().and_then(app_label);
        let req = StartRequest {
            trigger,
            title: None,
            mic_target,
            devices,
        };
        let live = LiveSession::start(
            &self.store,
            &self.config,
            req,
            self.source.as_ref(),
            self.vad.clone(),
        )?;
        eprintln!(
            "kute: started {} ({})",
            live.id(),
            app.as_deref().unwrap_or("manual")
        );
        self.live = Some(live);
        Ok(())
    }

    /// The live session's ID; empty when there is none.
    fn live_id(&self) -> String {
        self.live
            .as_ref()
            .map(|l| l.id().to_owned())
            .unwrap_or_default()
    }
}

/// Removes what a job wrote into a session folder that was deleted or discarded under it.
/// A job can't bring back `meta.toml` (it can only update one that is there), so a folder
/// that has one is a new session that took the freed id, say an import, and stays.
fn remove_leftovers(store: &Store, id: &str) {
    let dir = store.sessions_dir().join(id);
    if dir.exists()
        && !dir.join("meta.toml").exists()
        && let Err(e) = std::fs::remove_dir_all(&dir)
    {
        eprintln!("kute: removing what is left of {id}: {e}");
    }
}

/// Removes a session from the search index. A failure is only logged: the session is gone
/// either way, and `kute reindex` rebuilds the index from what is on disk.
fn unindex(store: &Store, id: &str) {
    let removed = pipeline::open_index(store).and_then(|index| index.delete_session(id));
    if let Err(e) = removed {
        eprintln!("kute: removing {id} from the search index: {e:#}");
    }
}

fn app_label(app: &App) -> Option<String> {
    app.name.clone().or_else(|| app.binary.clone())
}

/// The daemon itself: wires PipeWire, the socket, the worker and the clock into `Daemon`.
pub fn run(store: Store, config: Config) -> Result<()> {
    #[cfg(target_os = "macos")]
    load_env_file();
    let socket = ipc::socket_path()?;
    let (events_tx, events) = mpsc::channel();
    let (ipc_tx, ipc_rx) = mpsc::channel();
    // Bind first: it fails while another daemon runs, before recovery could take that
    // daemon's live sessions for crashed ones.
    ipc::serve(&socket, ipc_tx)?;
    let _socket = RemoveOnDrop(socket);
    forward(ipc_rx, &events_tx, Event::Ipc);

    live::recover(&store)?;
    let startup = worker::startup_jobs(&store)?;

    let (work_tx, work_rx) = mpsc::channel();
    let (done_tx, done_rx) = mpsc::channel();
    worker::spawn(store.clone(), config.clone(), work_rx, done_tx);
    forward(done_rx, &events_tx, Event::Worker);

    let (monitor_tx, monitor_rx) = mpsc::channel();
    #[cfg(target_os = "macos")]
    crate::coreaudio::spawn(monitor_tx);
    #[cfg(not(target_os = "macos"))]
    crate::pw::spawn(monitor_tx);
    forward(monitor_rx, &events_tx, Event::Monitor);

    let tick = events_tx.clone();
    thread::spawn(move || {
        while tick.send(Event::Tick).is_ok() {
            thread::sleep(TICK);
        }
    });
    let (click_tx, click_rx) = mpsc::channel();
    forward(click_rx, &events_tx, Event::Click);

    let tray = if config.tray.enabled && cfg!(target_os = "macos") {
        eprintln!("kute: no tray icon: there is no menu bar icon on macOS yet");
        None
    } else if config.tray.enabled {
        let (tray_tx, tray_rx) = mpsc::channel();
        forward(tray_rx, &events_tx, Event::Tray);
        Tray::spawn(tray_tx, store.clone(), config.notify.open.clone())
            .inspect_err(|e| eprintln!("kute: no tray icon: {e:#}"))
            .ok()
    } else {
        None
    };
    drop(events_tx);

    let vad = vad_factory(&store);
    let desktop = Box::new(Desktop::new(&config.notify, store.clone(), click_tx));
    let mut daemon =
        Daemon::new(store, config, capture_source(), vad, work_tx).with_notifier(desktop);
    for job in startup {
        daemon.enqueue(job)?;
    }
    eprintln!("kute: daemon started");
    #[cfg(target_os = "macos")]
    thread::spawn(check_macos_permissions);
    let clock = Instant::now();
    let mut shown = None;
    for event in events {
        let now_ms = clock.elapsed().as_millis() as u64;
        if let Err(e) = daemon.handle(event, now_ms) {
            eprintln!("kute: {e:#}");
        }
        if daemon.ready_to_quit() {
            break;
        }
        if let Some(tray) = &tray {
            let status = daemon.status();
            if shown.as_ref() != Some(&status) {
                tray.show(&status);
                shown = Some(status);
            }
        }
    }
    let _ = daemon.worker.send(WorkerMsg::Shutdown);
    Ok(())
}

/// Checks and (when running under an app with usage descriptions) requests macOS Microphone
/// and System Audio Recording permissions on startup so prompts appear before the first call.
#[cfg(target_os = "macos")]
fn check_macos_permissions() {
    use crate::coreaudio::permissions;
    let (status, responsible) = permissions::ensure_microphone(Duration::from_secs(60));
    if let Some(msg) = permissions::microphone_problem(status, &responsible) {
        eprintln!("kute: {msg}");
    }
    if let Some(msg) = permissions::audio_capture_warning(&responsible) {
        eprintln!("kute: {msg}");
    } else if let Err(e) = crate::coreaudio::capture::probe_system_audio_tap() {
        eprintln!("kute: probing system audio permission: {e:#}");
    }
}

/// The summarizer's API keys from kute's env file, which systemd loads for the daemon on
/// Linux and launchd can't. Variables already set win.
#[cfg(target_os = "macos")]
fn load_env_file() {
    let Some(path) = dirs::config_dir().map(|d| d.join("kute").join("env")) else {
        return;
    };
    let Ok(text) = std::fs::read_to_string(&path) else {
        return;
    };
    for (key, value) in crate::launchd::parse_env_file(&text) {
        if std::env::var_os(&key).is_none() {
            // SAFETY: the daemon has started no threads yet.
            unsafe { std::env::set_var(key, value) };
        }
    }
}

/// Where the two tracks come from: Core Audio on macOS, `pw-record` elsewhere.
fn capture_source() -> Box<dyn CaptureSource> {
    #[cfg(target_os = "macos")]
    return Box::new(crate::coreaudio::capture::CoreAudio);
    #[cfg(not(target_os = "macos"))]
    return Box::new(crate::capture::PwRecord);
}

/// Moves everything from `rx` into the event channel, on its own thread.
fn forward<T: Send + 'static>(rx: Receiver<T>, tx: &Sender<Event>, wrap: fn(T) -> Event) {
    let tx = tx.clone();
    thread::spawn(move || {
        for item in rx {
            if tx.send(wrap(item)).is_err() {
                break;
            }
        }
    });
}

/// Silero for live conversation splitting, when its model is downloaded. Checked per
/// session, so a model downloaded while the daemon runs is picked up.
fn vad_factory(store: &Store) -> VadFactory {
    let path = models::path_for(&store.models_dir(), &models::VAD_MODEL);
    if !path.is_file() {
        eprintln!(
            "kute: the VAD model is not downloaded (`kute model download`); until it is, \
             each recording becomes one conversation"
        );
    }
    Arc::new(move || {
        if !path.is_file() {
            return None;
        }
        match SileroVad::load(&path) {
            Ok(vad) => Some(Box::new(vad) as Box<dyn SpeechDetector>),
            Err(e) => {
                eprintln!("kute: {e:#}");
                None
            }
        }
    })
}

struct RemoveOnDrop(PathBuf);

impl Drop for RemoveOnDrop {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::notify::Note;
    use crate::pw::{Stream, StreamKind};
    use crate::store::{SessionState, Track};
    use crate::testing::{FakeSource, run_vad};
    use std::sync::Mutex;

    #[derive(Clone, Default)]
    struct Notes(Arc<Mutex<Vec<Note>>>);

    impl Notifier for Notes {
        fn notify(&self, note: Note) {
            self.0.lock().unwrap().push(note);
        }
    }

    fn snapshot(streams: Vec<Stream>) -> Event {
        Event::Monitor(MonitorEvent::Snapshot(Snapshot {
            streams,
            ..Snapshot::default()
        }))
    }

    #[test]
    fn a_manual_session_that_ends_with_its_call_says_so() {
        let tmp = tempfile::tempdir().unwrap();
        let store = Store::open(tmp.path().join("kute")).unwrap();
        let (tx, worker) = mpsc::channel();
        let notes = Notes::default();
        let mut d = Daemon::new(
            store.clone(),
            Config::default(),
            Box::new(FakeSource::default()),
            run_vad(),
            tx,
        )
        .with_notifier(Box::new(notes.clone()));
        d.control(Request::Record { title: None }, 0).unwrap();
        let id = d.live_id();
        let jitsi = App {
            name: Some("Jitsi Meet".into()),
            binary: Some("electron".into()),
        };
        let mic = Stream {
            serial: 88,
            kind: StreamKind::Mic,
            app: jitsi,
            node_name: None,
            pid: Some(4242),
            monitor: false,
            running: true,
        };
        d.handle(snapshot(vec![mic]), 1_000).unwrap();
        d.handle(Event::Tick, 21_000).unwrap();
        assert_eq!(d.status().app.as_deref(), Some("Jitsi Meet"));
        d.handle(snapshot(Vec::new()), 30_000).unwrap();
        d.handle(Event::Tick, 32_000).unwrap();
        assert_eq!(d.status().phase, Phase::Grace);
        d.handle(Event::Tick, 45_000).unwrap();
        assert!(d.live.is_none());
        assert_eq!(d.status().phase, Phase::Idle);
        let notes = notes.0.lock().unwrap();
        let last = notes.last().expect("a note");
        assert_eq!(last.title, "Recording stopped: Jitsi Meet");
        assert_eq!(last.default, Some(Click::OpenFolder(id.clone())));
        assert!(matches!(
            worker.try_recv(),
            Ok(WorkerMsg::Run(Job::Process { id: queued })) if queued == id
        ));
    }

    #[test]
    fn quit_keeps_the_recording_and_ends_the_loop() {
        let tmp = tempfile::tempdir().unwrap();
        let store = Store::open(tmp.path().join("kute")).unwrap();
        let (tx, worker) = mpsc::channel();
        let mut d = Daemon::new(
            store.clone(),
            Config::default(),
            Box::new(FakeSource::default()),
            run_vad(),
            tx,
        );
        d.handle(Event::Tray(TrayAction::Quit), 0).unwrap();
        assert!(d.ready_to_quit());

        let mut d = Daemon::new(
            store.clone(),
            Config::default(),
            Box::new(FakeSource::default()),
            run_vad(),
            d.worker.clone(),
        );
        d.control(Request::Record { title: None }, 0).unwrap();
        let id = d.live_id();
        assert!(!d.ready_to_quit());
        d.handle(Event::Tray(TrayAction::Quit), 1_000).unwrap();
        assert!(d.live.is_none());
        // Kept, not deleted, and transcribed before kute exits.
        let meta = store.session(&id).unwrap().load_meta().unwrap();
        assert_eq!(meta.state, SessionState::Processing);
        let process = Job::Process { id: id.clone() };
        assert!(matches!(worker.try_recv(), Ok(WorkerMsg::Run(job)) if job == process));
        assert!(!d.ready_to_quit());
        d.done(
            WorkerDone {
                job: process,
                result: Ok(Default::default()),
                retry_after: None,
                session: None,
                problems: crate::jobs::Problems::default(),
            },
            2_000,
        )
        .unwrap();
        assert!(d.ready_to_quit());
    }

    #[test]
    fn quit_does_not_hang_on_a_recording_it_cannot_stop() {
        let tmp = tempfile::tempdir().unwrap();
        let store = Store::open(tmp.path().join("kute")).unwrap();
        let (tx, _worker) = mpsc::channel();
        let mut d = Daemon::new(
            store.clone(),
            Config::default(),
            Box::new(FakeSource::default()),
            run_vad(),
            tx,
        );
        d.control(Request::Record { title: None }, 0).unwrap();
        let id = d.live_id();
        // The detector and the session came apart: Stop fails, as it has nothing to stop.
        d.detector = Detector::new(&d.config.detect, 1);
        assert!(d.control(Request::Stop, 500).is_err());

        d.handle(Event::Tray(TrayAction::Quit), 1_000).unwrap();
        assert!(d.live.is_none());
        assert!(d.ready_to_quit());
        assert!(d.status().quitting);
        // Left in `recording`, which the next start repairs.
        let meta = store.session(&id).unwrap().load_meta().unwrap();
        assert_eq!(meta.state, SessionState::Recording);
        let recovered = live::recover(&store).unwrap();
        assert_eq!(recovered.len(), 1);
        let meta = store.session(&id).unwrap().load_meta().unwrap();
        assert_eq!(meta.state, SessionState::Processing);
    }

    #[test]
    fn quit_waits_for_every_job_but_not_for_retries() {
        let tmp = tempfile::tempdir().unwrap();
        let store = Store::open(tmp.path().join("kute")).unwrap();
        let (tx, worker) = mpsc::channel();
        let mut d = Daemon::new(
            store.clone(),
            Config::default(),
            Box::new(FakeSource::default()),
            run_vad(),
            tx,
        );
        let summarize = Job::Summarize {
            id: "2026-10-19T100000".into(),
            conversation: None,
            lang: None,
            backend: None,
        };
        let process = Job::Process {
            id: "2026-10-19T090000".into(),
        };
        d.running = Some(summarize.clone());
        d.queue = [process.clone(), Job::Reindex].into();
        // A transcription to try again in a minute: its session stays in `processing`, and
        // the next start does it.
        d.retries.push((
            60_000,
            Job::Process {
                id: "2026-10-19T080000".into(),
            },
        ));
        let done = |job, retry_after| WorkerDone {
            job,
            result: Ok(Default::default()),
            retry_after,
            session: Some("2026-10-19T090000".to_string()),
            problems: crate::jobs::Problems::default(),
        };

        d.handle(Event::Tray(TrayAction::Quit), 0).unwrap();
        assert!(d.retries.is_empty());
        assert!(!d.ready_to_quit(), "the summary is still being written");
        assert!(d.detector.paused());
        assert!(matches!(
            d.control(Request::Record { title: None }, 0),
            Err(e) if e.to_string() == "kute is quitting"
        ));

        // Every job runs, in order.
        d.done(done(summarize, None), 1_000).unwrap();
        assert!(matches!(worker.try_recv(), Ok(WorkerMsg::Run(job)) if job == process));
        assert!(!d.ready_to_quit());
        // A failure that would be retried isn't, while quitting.
        let later = Some(std::time::Duration::from_secs(60));
        d.done(done(process, later), 1_500).unwrap();
        assert!(d.retries.is_empty());
        assert!(matches!(
            worker.try_recv(),
            Ok(WorkerMsg::Run(Job::Reindex))
        ));
        assert!(!d.ready_to_quit());
        d.done(done(Job::Reindex, None), 2_000).unwrap();
        assert!(worker.try_recv().is_err());
        assert!(d.ready_to_quit());
    }

    #[test]
    fn delete_removes_a_session_but_not_the_one_recording() {
        let tmp = tempfile::tempdir().unwrap();
        let store = Store::open(tmp.path().join("kute")).unwrap();
        let (tx, _worker) = mpsc::channel();
        let mut d = Daemon::new(
            store.clone(),
            Config::default(),
            Box::new(FakeSource::default()),
            run_vad(),
            tx,
        );
        let old = store
            .create_session(&"2026-10-19T10:00:00+02:00[+02:00]".parse().unwrap())
            .unwrap();
        let old_id = old.id.clone();
        let meta = crate::store::Meta::new(
            old_id.clone(),
            "2026-10-19T10:00:00+02:00[+02:00]".parse().unwrap(),
            crate::store::Trigger {
                kind: crate::store::TriggerKind::Import,
                app_name: None,
                binary: None,
            },
            "auto".into(),
        );
        old.save_meta(&meta).unwrap();
        d.queue.push_back(Job::Process { id: old_id.clone() });
        d.control(Request::Record { title: None }, 0).unwrap();
        let live = d.live_id();
        assert!(
            d.control(Request::Delete { id: live.clone() }, 1_000)
                .is_err()
        );
        assert!(store.session(&live).is_ok());
        d.control(Request::Delete { id: old_id.clone() }, 1_000)
            .unwrap();
        assert!(store.session(&old_id).is_err());
        assert!(d.queue.iter().all(|j| j.session() != Some(old_id.as_str())));
    }

    #[test]
    fn what_a_job_writes_into_a_deleted_session_goes_too() {
        let tmp = tempfile::tempdir().unwrap();
        let store = Store::open(tmp.path().join("kute")).unwrap();
        let (tx, _worker) = mpsc::channel();
        let mut d = Daemon::new(
            store.clone(),
            Config::default(),
            Box::new(FakeSource::default()),
            run_vad(),
            tx,
        );
        let session = store
            .create_session(&"2026-10-19T10:00:00+02:00[+02:00]".parse().unwrap())
            .unwrap();
        let id = session.id.clone();
        let meta = crate::store::Meta::new(
            id.clone(),
            "2026-10-19T10:00:00+02:00[+02:00]".parse().unwrap(),
            crate::store::Trigger {
                kind: crate::store::TriggerKind::Import,
                app_name: None,
                binary: None,
            },
            "auto".into(),
        );
        session.save_meta(&meta).unwrap();
        let job = Job::Summarize {
            id: id.clone(),
            conversation: None,
            lang: None,
            backend: None,
        };
        d.running = Some(job.clone());
        d.control(Request::Delete { id: id.clone() }, 0).unwrap();
        // The summary the job was writing lands after the folder is gone.
        std::fs::create_dir_all(session.summaries_dir()).unwrap();
        d.done(
            WorkerDone {
                job,
                result: Err("no session".into()),
                retry_after: None,
                session: Some(id.clone()),
                problems: crate::jobs::Problems::default(),
            },
            1_000,
        )
        .unwrap();
        assert!(!session.dir.exists());

        // A new session that took the freed id (an import with the same start) stays, and is
        // still treated as a live one: it keeps its retry.
        let import = Job::Import {
            me: "me.wav".into(),
            others: "others.wav".into(),
            start: Some("2026-10-19T10:00:00".into()),
            title: None,
            languages: Default::default(),
            process: true,
        };
        let reused = store
            .create_session(&"2026-10-19T10:00:00+02:00[+02:00]".parse().unwrap())
            .unwrap();
        assert_eq!(reused.id, id);
        reused.save_meta(&meta).unwrap();
        d.running = Some(import.clone());
        d.discarded.push(id.clone());
        d.done(
            WorkerDone {
                job: import,
                result: Ok(Default::default()),
                retry_after: Some(std::time::Duration::from_secs(60)),
                session: Some(id.clone()),
                problems: crate::jobs::Problems::default(),
            },
            1_500,
        )
        .unwrap();
        assert!(reused.meta_path().is_file());
        assert!(
            d.retries
                .iter()
                .any(|(_, job)| job.session() == Some(id.as_str()))
        );
        d.retries.clear();
        reused.delete().unwrap();

        // An import whose session isn't known from its result.
        let session = store
            .create_session(&"2026-10-20T10:00:00+02:00[+02:00]".parse().unwrap())
            .unwrap();
        let id = session.id.clone();
        session.save_meta(&meta).unwrap();
        let job = Job::Import {
            me: "me.wav".into(),
            others: "others.wav".into(),
            start: None,
            title: None,
            languages: Default::default(),
            process: true,
        };
        d.running = Some(job.clone());
        d.control(Request::Delete { id: id.clone() }, 2_000)
            .unwrap();
        std::fs::create_dir_all(session.summaries_dir()).unwrap();
        d.done(
            WorkerDone {
                job,
                result: Err("no session".into()),
                // A failed import doesn't always say which session it made.
                retry_after: None,
                session: None,
                problems: crate::jobs::Problems::default(),
            },
            3_000,
        )
        .unwrap();
        assert!(!session.dir.exists());
    }

    #[test]
    fn wait_for_recording_end_holds_audio_work_but_not_edits() {
        let tmp = tempfile::tempdir().unwrap();
        let store = Store::open(tmp.path().join("kute")).unwrap();
        let (tx, worker) = mpsc::channel();
        let mut config = Config::default();
        config.processing.wait_for_recording_end = true;
        let mut d = Daemon::new(
            store.clone(),
            config,
            Box::new(FakeSource::default()),
            run_vad(),
            tx,
        );
        d.control(Request::Record { title: None }, 0).unwrap();
        let id = d.live_id();
        d.enqueue(Job::Reindex).unwrap();
        d.handle(Event::Tick, 1_000).unwrap();
        assert!(worker.try_recv().is_err(), "nothing runs while recording");

        let title = Job::Title {
            id: id.clone(),
            title: "Planning".into(),
        };
        d.enqueue(title.clone()).unwrap();
        assert!(matches!(worker.try_recv(), Ok(WorkerMsg::Run(job)) if job == title));
        d.running = None;
        d.handle(Event::Tick, 2_000).unwrap();
        assert!(
            worker.try_recv().is_err(),
            "the edit doesn't let audio work through"
        );

        d.control(Request::Stop, 3_000).unwrap();
        assert!(d.live.is_none());
        assert!(matches!(
            worker.try_recv(),
            Ok(WorkerMsg::Run(Job::Reindex))
        ));
        assert_eq!(d.queue, [Job::Process { id }]);
    }

    #[test]
    fn a_failed_capture_ends_the_session_even_when_the_detector_is_idle() {
        let tmp = tempfile::tempdir().unwrap();
        let store = Store::open(tmp.path().join("kute")).unwrap();
        let source = FakeSource::default();
        let (tx, worker) = mpsc::channel();
        let mut d = Daemon::new(
            store.clone(),
            Config::default(),
            Box::new(source.clone()),
            run_vad(),
            tx,
        );
        d.control(Request::Record { title: None }, 0).unwrap();
        let id = d.live_id();
        // However the two came apart, the detector has no session.
        d.detector = Detector::new(&d.config.detect, 1);
        source.close(Track::Me);
        let deadline = Instant::now() + Duration::from_secs(30);
        while d.live.is_some() {
            assert!(Instant::now() < deadline, "the session never ended");
            thread::sleep(Duration::from_millis(10));
            d.handle(Event::Tick, 10_000).unwrap();
        }
        let meta = store.session(&id).unwrap().load_meta().unwrap();
        assert_eq!(meta.state, SessionState::Processing);
        assert!(matches!(
            worker.try_recv(),
            Ok(WorkerMsg::Run(Job::Process { .. }))
        ));
    }
}
