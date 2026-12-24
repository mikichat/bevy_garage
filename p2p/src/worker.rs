// 통로마다 전용 스레드와 tokio 런타임을 띄우고, drop할 때 정리를 요청하고 기다리는 모듈
#[cfg(test)]
use std::sync::{
    atomic::{AtomicBool, Ordering},
    Arc,
};
use std::{
    future::Future,
    sync::{mpsc, Mutex, MutexGuard},
    thread,
    time::Duration,
};

use tokio::{runtime::Builder, sync::oneshot};

/// Longest time `drop` waits for the worker to close its connections.
const DROP_WAIT: Duration = Duration::from_millis(900);
/// Time a runtime may keep its leftover tasks after the body returns.
const RUNTIME_GRACE: Duration = Duration::from_millis(100);

/// One background thread that runs a tunnel. Dropping it stops the thread.
pub(crate) struct Worker {
    stop: Option<oneshot::Sender<()>>,
    done: mpsc::Receiver<()>,
    #[cfg(test)]
    finished: Arc<AtomicBool>,
}

impl Worker {
    /// `body` gets a receiver that fires when the worker is dropped.
    pub(crate) fn spawn<F, Fut>(body: F) -> Self
    where
        F: FnOnce(oneshot::Receiver<()>) -> Fut + Send + 'static,
        Fut: Future<Output = ()>,
    {
        let (stop, stop_rx) = oneshot::channel();
        let (done_tx, done) = mpsc::channel();
        #[cfg(test)]
        let finished = Arc::new(AtomicBool::new(false));
        #[cfg(test)]
        let thread_finished = Arc::clone(&finished);
        thread::Builder::new()
            .name("bevy-garage-p2p".to_string())
            .spawn(move || {
                let runtime = Builder::new_current_thread()
                    .enable_all()
                    .build()
                    .expect("a current-thread tokio runtime always builds");
                runtime.block_on(body(stop_rx));
                runtime.shutdown_timeout(RUNTIME_GRACE);
                let _ = done_tx.send(());
                #[cfg(test)]
                thread_finished.store(true, Ordering::Relaxed);
            })
            .expect("the OS allows one more thread");
        Self {
            stop: Some(stop),
            done,
            #[cfg(test)]
            finished,
        }
    }

    /// Shared flag that turns true when the worker thread has returned. Tests only.
    #[cfg(test)]
    pub(crate) fn finished_flag(&self) -> Arc<AtomicBool> {
        Arc::clone(&self.finished)
    }
}

impl Drop for Worker {
    fn drop(&mut self) {
        if let Some(stop) = self.stop.take() {
            let _ = stop.send(());
        }
        // The thread may already be gone, which also ends the wait.
        let _ = self.done.recv_timeout(DROP_WAIT);
    }
}

/// Locks shared status. A panic elsewhere must not stop the game from reading it.
pub(crate) fn lock<T>(shared: &Mutex<T>) -> MutexGuard<'_, T> {
    shared
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}
