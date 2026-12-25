//! A lazy, bounded queue for preparing cuts independently of terrain streaming.
use std::{
    io,
    panic::{AssertUnwindSafe, catch_unwind},
    sync::{
        Arc, Weak,
        mpsc::{Receiver, SyncSender, TryRecvError, TrySendError, sync_channel},
    },
    thread,
};

type Work = Box<dyn FnOnce() + Send>;

#[derive(Default)]
pub(crate) struct Worker(Option<SyncSender<Work>>);

impl Worker {
    // At most one running and one queued. The caller retains any overflow.
    fn submit(&mut self, work: Work) -> io::Result<Option<Work>> {
        if self.0.is_none() {
            let (send, recv) = sync_channel::<Work>(1);
            thread::Builder::new()
                .name("roxlap-demolition".into())
                .spawn(move || {
                    for task in recv {
                        // A panicking callback disconnects only its own reply channel.
                        let _ = catch_unwind(AssertUnwindSafe(task));
                    }
                })?;
            self.0 = Some(send);
        }
        match self.0.as_ref().unwrap().try_send(work) {
            Ok(()) => Ok(None),
            Err(TrySendError::Full(work)) => Ok(Some(work)),
            Err(TrySendError::Disconnected(_)) => {
                Err(io::Error::other("demolition worker stopped"))
            }
        }
    }
}

// Keep overflow with the caller. Dropping this handle also cancels a callback
// still waiting in the worker's input channel.
pub(crate) struct Task<T> {
    pending: Option<Work>,
    reply: Receiver<io::Result<T>>,
    live: Arc<()>,
}

impl<T: Send + 'static> Task<T> {
    pub(crate) fn new(prepare: impl FnOnce() -> io::Result<T> + Send + 'static) -> Self {
        let (send, reply) = sync_channel(1);
        let live = Arc::new(());
        let ticket = Arc::downgrade(&live);
        let work = move || {
            if ticket.upgrade().is_some() {
                let _ = send.send(prepare());
            }
        };
        Self {
            pending: Some(Box::new(work)),
            reply,
            live,
        }
    }

    pub(crate) fn ticket(&self) -> Weak<()> {
        Arc::downgrade(&self.live)
    }

    pub(crate) fn submit(&mut self, worker: &mut Worker) -> io::Result<()> {
        if let Some(task) = self.pending.take() {
            self.pending = worker.submit(task)?;
        }
        Ok(())
    }

    pub(crate) fn poll(&mut self, worker: &mut Worker) -> io::Result<Option<T>> {
        if self.pending.is_some() {
            self.submit(worker)?;
            return Ok(None);
        }
        match self.reply.try_recv() {
            Ok(result) => result.map(Some),
            Err(TryRecvError::Empty) => Ok(None),
            Err(TryRecvError::Disconnected) => {
                Err(io::Error::other("destruction preparation failed"))
            }
        }
    }
}
