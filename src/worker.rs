//! The daemon's single background worker: runs one job at a time, so transcription and
//! summarization never share the GPU.

use crate::config::Config;
use crate::jobs::{self, ConversationsFailed, Job, Outcome, Problems};
use crate::pipeline::AsrProvider;
use crate::store::{SessionState, Store};
use anyhow::Result;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::mpsc::{Receiver, Sender};
use std::thread::JoinHandle;
use std::time::Duration;

pub enum WorkerMsg {
    Run(Job),
    Shutdown,
}

#[derive(Debug)]
pub struct WorkerDone {
    pub job: Job,
    pub result: Result<Outcome, String>,
    /// When to run the session's processing again, after a failed transcription.
    pub retry_after: Option<Duration>,
    /// The session the job worked on, when it got as far as having one: an `Import`'s
    /// retry processes the session it created.
    pub session: Option<String>,
    /// What the job left failed, whether or not it returned an error.
    pub problems: Problems,
}

/// Starts the worker. It runs jobs until `Shutdown`, or until either channel closes. The
/// transcription provider is kept between jobs; the pipeline frees its models after each
/// transcription run, so nothing stays in VRAM while the worker waits.
pub fn spawn(
    store: Store,
    config: Config,
    rx: Receiver<WorkerMsg>,
    done: Sender<WorkerDone>,
) -> JoinHandle<()> {
    spawn_with(store, config, rx, done, jobs::run)
}

type RunJob = fn(&Store, &Config, &mut Option<Box<dyn AsrProvider>>, &Job) -> Result<Outcome>;

/// `spawn` with the function that runs each job, so tests can make one panic.
fn spawn_with(
    store: Store,
    config: Config,
    rx: Receiver<WorkerMsg>,
    done: Sender<WorkerDone>,
    run: RunJob,
) -> JoinHandle<()> {
    std::thread::Builder::new()
        .name("kute-worker".into())
        .spawn(move || {
            if config.processing.low_priority {
                lower_priority();
            }
            let mut asr = None;
            while let Ok(WorkerMsg::Run(job)) = rx.recv() {
                let ran = catch_unwind(AssertUnwindSafe(|| run(&store, &config, &mut asr, &job)));
                let result = match ran {
                    Ok(result) => result,
                    Err(panic) => {
                        // The provider may be half-loaded; build a fresh one next time.
                        asr = None;
                        Err(anyhow::anyhow!("job panicked: {}", panic_message(&*panic)))
                    }
                };
                if let Err(e) = &result
                    && let Some(failed) = e.downcast_ref::<ConversationsFailed>()
                {
                    for line in &failed.written {
                        eprintln!("kute: {}: {line}", failed.session);
                    }
                }
                let session = session_of(&result);
                let problems = problems_of(&result);
                let retry_after = session
                    .as_deref()
                    .and_then(|id| retry_after(&store, &job, id));
                let done_msg = WorkerDone {
                    job,
                    result: result.map_err(|e| format!("{e:#}")),
                    retry_after,
                    session,
                    problems,
                };
                if done.send(done_msg).is_err() {
                    break;
                }
            }
        })
        .expect("spawning the worker thread")
}

#[cfg(not(target_os = "macos"))]
/// Puts the calling thread at the lowest CPU and I/O priority: nice 19 and the idle I/O
/// class. Threads it starts (the transcriber's) and programs it runs (a `command` backend
/// or summarizer) inherit both. Failing only costs the setting, so it is just logged.
fn lower_priority() {
    // SAFETY: gettid has no preconditions.
    let tid = unsafe { libc::gettid() };
    // SAFETY: plain syscalls on this thread's own scheduling attributes.
    if unsafe { libc::setpriority(libc::PRIO_PROCESS, tid as libc::id_t, 19) } != 0 {
        eprintln!(
            "kute: could not lower the worker's CPU priority: {}",
            std::io::Error::last_os_error()
        );
    }
    const IOPRIO_WHO_PROCESS: libc::c_int = 1;
    const IOPRIO_CLASS_IDLE: libc::c_int = 3;
    const IOPRIO_CLASS_SHIFT: libc::c_int = 13;
    // SAFETY: as above; ioprio_set takes three integers.
    let set = unsafe {
        libc::syscall(
            libc::SYS_ioprio_set,
            IOPRIO_WHO_PROCESS,
            tid,
            IOPRIO_CLASS_IDLE << IOPRIO_CLASS_SHIFT,
        )
    };
    if set != 0 {
        eprintln!(
            "kute: could not lower the worker's I/O priority: {}",
            std::io::Error::last_os_error()
        );
    }
}

/// Puts the calling thread in the background QoS class: the lowest CPU priority, with its disk
/// I/O throttled. Threads it starts inherit it; programs it runs don't. Failing only costs the
/// setting, so it is just logged.
#[cfg(target_os = "macos")]
fn lower_priority() {
    // SAFETY: sets the calling thread's own QoS class; no other preconditions.
    let rc =
        unsafe { libc::pthread_set_qos_class_self_np(libc::qos_class_t::QOS_CLASS_BACKGROUND, 0) };
    if rc != 0 {
        eprintln!(
            "kute: could not lower the worker's priority: {}",
            std::io::Error::from_raw_os_error(rc)
        );
    }
}

/// The jobs to queue at daemon start: one `Process` for every session left in `processing`
/// state, oldest first.
pub fn startup_jobs(store: &Store) -> Result<Vec<Job>> {
    let mut jobs = Vec::new();
    for session in store.list()? {
        match session.load_meta() {
            Ok(meta) if meta.state == SessionState::Processing => {
                jobs.push(Job::Process { id: session.id })
            }
            Ok(_) => {}
            Err(e) => eprintln!("kute: skipping {}: {e:#}", session.id),
        }
    }
    Ok(jobs)
}

/// The session a job's result names: its outcome's, or the one whose conversations failed.
fn session_of(result: &Result<Outcome>) -> Option<String> {
    match result {
        Ok(outcome) => outcome.session.clone(),
        Err(e) => Some(e.downcast_ref::<ConversationsFailed>()?.session.clone()),
    }
}

/// What a job's result left failed: its outcome's problems, or the failed conversations'.
fn problems_of(result: &Result<Outcome>) -> Problems {
    match result {
        Ok(outcome) => outcome.problems.clone(),
        Err(e) => e
            .downcast_ref::<ConversationsFailed>()
            .map(|failed| failed.problems.clone())
            .unwrap_or_default(),
    }
}

/// For a job that transcribes, the backoff before session `id`'s failed transcriptions are
/// tried again.
fn retry_after(store: &Store, job: &Job, id: &str) -> Option<Duration> {
    let transcribes = matches!(job, Job::Process { .. } | Job::Import { process: true, .. });
    if !transcribes {
        return None;
    }
    let meta = store.session(id).and_then(|s| s.load_meta());
    match meta {
        Ok(meta) => jobs::retry_delay(&meta),
        Err(e) => {
            eprintln!("kute: cannot schedule a retry for {id}: {e:#}");
            None
        }
    }
}

fn panic_message(panic: &(dyn std::any::Any + Send)) -> &str {
    if let Some(s) = panic.downcast_ref::<&str>() {
        s
    } else if let Some(s) = panic.downcast_ref::<String>() {
        s
    } else {
        "unknown panic"
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::Config;
    use crate::store::{Meta, SessionState, Store, Trigger, TriggerKind};
    use std::sync::mpsc;

    fn store() -> (tempfile::TempDir, Store) {
        let tmp = tempfile::tempdir().unwrap();
        let store = Store::open(tmp.path().join("kute")).unwrap();
        (tmp, store)
    }

    fn add_session(store: &Store, start: &str, state: SessionState) -> String {
        let start: jiff::Zoned = start.parse().unwrap();
        let session = store.create_session(&start).unwrap();
        let trigger = Trigger {
            kind: TriggerKind::Import,
            app_name: None,
            binary: None,
        };
        let mut meta = Meta::new(session.id.clone(), start, trigger, "auto".into());
        meta.state = state;
        session.save_meta(&meta).unwrap();
        session.id
    }

    #[test]
    fn startup_jobs_lists_processing_sessions_in_order() {
        let (_tmp, store) = store();
        let newer = add_session(
            &store,
            "2026-10-19T11:00:00+02:00[+02:00]",
            SessionState::Processing,
        );
        add_session(
            &store,
            "2026-10-19T09:00:00+02:00[+02:00]",
            SessionState::Done,
        );
        let older = add_session(
            &store,
            "2026-10-19T10:00:00+02:00[+02:00]",
            SessionState::Processing,
        );
        assert_eq!(
            startup_jobs(&store).unwrap(),
            vec![Job::Process { id: older }, Job::Process { id: newer }]
        );
    }

    #[test]
    fn worker_survives_a_failing_job() {
        let (_tmp, store) = store();
        let (tx, rx) = mpsc::channel();
        let (done_tx, done_rx) = mpsc::channel();
        let handle = spawn(store, Config::default(), rx, done_tx);
        tx.send(WorkerMsg::Run(Job::Process {
            id: "missing".into(),
        }))
        .unwrap();
        tx.send(WorkerMsg::Run(Job::Reindex)).unwrap();

        let first = done_rx.recv().unwrap();
        assert_eq!(
            first.job,
            Job::Process {
                id: "missing".into()
            }
        );
        assert!(first.result.is_err());
        assert_eq!(first.retry_after, None);
        assert_eq!(first.session, None);
        let second = done_rx.recv().unwrap();
        assert_eq!(second.job, Job::Reindex);
        assert_eq!(second.result.unwrap().message, "indexed 0 sessions");

        tx.send(WorkerMsg::Shutdown).unwrap();
        handle.join().unwrap();
    }

    #[test]
    fn worker_reports_a_panicking_job_and_keeps_going() {
        fn run(
            store: &Store,
            config: &Config,
            asr: &mut Option<Box<dyn AsrProvider>>,
            job: &Job,
        ) -> Result<Outcome> {
            if matches!(job, Job::Title { .. }) {
                panic!("boom");
            }
            jobs::run(store, config, asr, job)
        }
        let (_tmp, store) = store();
        let (tx, rx) = mpsc::channel();
        let (done_tx, done_rx) = mpsc::channel();
        let handle = spawn_with(store, Config::default(), rx, done_tx, run);
        let title = Job::Title {
            id: "x".into(),
            title: "Planning".into(),
        };
        tx.send(WorkerMsg::Run(title)).unwrap();
        tx.send(WorkerMsg::Run(Job::Reindex)).unwrap();

        let err = done_rx.recv().unwrap().result.unwrap_err();
        assert!(err.contains("panicked: boom"), "{err}");
        assert!(done_rx.recv().unwrap().result.is_ok());
        drop(tx);
        handle.join().unwrap();
    }

    /// The nice value and I/O priority class of the calling thread.
    #[cfg(not(target_os = "macos"))]
    fn priority() -> (i32, i64) {
        // SAFETY: as in `lower_priority`.
        unsafe {
            let tid = libc::gettid();
            let nice = libc::getpriority(libc::PRIO_PROCESS, tid as libc::id_t);
            let ioprio = libc::syscall(libc::SYS_ioprio_get, 1, tid);
            (nice, ioprio >> 13)
        }
    }

    /// The calling thread's QoS class.
    #[cfg(target_os = "macos")]
    fn priority() -> u32 {
        let mut class = libc::qos_class_t::QOS_CLASS_UNSPECIFIED;
        let mut relative = 0;
        // SAFETY: reads the calling thread's own QoS class into valid out pointers.
        unsafe { libc::pthread_get_qos_class_np(libc::pthread_self(), &mut class, &mut relative) };
        class as u32
    }

    #[cfg(not(target_os = "macos"))]
    #[test]
    fn low_priority_lowers_only_the_worker() {
        fn run(
            _: &Store,
            _: &Config,
            _: &mut Option<Box<dyn AsrProvider>>,
            _: &Job,
        ) -> Result<Outcome> {
            let (nice, class) = priority();
            Ok(Outcome {
                message: format!("{nice} {class}"),
                ..Outcome::default()
            })
        }
        let ran = |low_priority| {
            let (_tmp, store) = store();
            let mut config = Config::default();
            config.processing.low_priority = low_priority;
            let (tx, rx) = mpsc::channel();
            let (done_tx, done_rx) = mpsc::channel();
            let handle = spawn_with(store, config, rx, done_tx, run);
            tx.send(WorkerMsg::Run(Job::Reindex)).unwrap();
            let message = done_rx.recv().unwrap().result.unwrap().message;
            drop(tx);
            handle.join().unwrap();
            message
        };
        let (nice, _) = priority();
        assert_eq!(ran(true), "19 3");
        assert_ne!(ran(false), "19 3");
        assert_eq!(priority().0, nice, "the caller's priority is unchanged");
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn low_priority_lowers_only_the_worker() {
        fn run(
            _: &Store,
            _: &Config,
            _: &mut Option<Box<dyn AsrProvider>>,
            _: &Job,
        ) -> Result<Outcome> {
            let background = priority() == libc::qos_class_t::QOS_CLASS_BACKGROUND as u32;
            Ok(Outcome {
                message: background.to_string(),
                ..Outcome::default()
            })
        }
        let ran = |low_priority| {
            let (_tmp, store) = store();
            let mut config = Config::default();
            config.processing.low_priority = low_priority;
            let (tx, rx) = mpsc::channel();
            let (done_tx, done_rx) = mpsc::channel();
            let handle = spawn_with(store, config, rx, done_tx, run);
            tx.send(WorkerMsg::Run(Job::Reindex)).unwrap();
            let message = done_rx.recv().unwrap().result.unwrap().message;
            drop(tx);
            handle.join().unwrap();
            message
        };
        let before = priority();
        assert_eq!(ran(true), "true");
        assert_eq!(ran(false), "false");
        assert_eq!(priority(), before, "the caller's priority is unchanged");
    }
}
