//! A lazy, bounded queue for preparing cuts independently of terrain streaming.
use std::{
    io,
    panic::{AssertUnwindSafe, catch_unwind},
    sync::mpsc::{SyncSender, TrySendError, sync_channel},
    thread,
};

pub(crate) type Work = Box<dyn FnOnce() + Send>;

#[derive(Default)]
pub(crate) struct Worker(Option<SyncSender<Work>>);

impl Worker {
    // At most one running and one queued. The caller retains any overflow.
    pub(crate) fn submit(&mut self, work: Work) -> io::Result<Option<Work>> {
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
