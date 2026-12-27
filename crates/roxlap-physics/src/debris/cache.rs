//! Bounded session cache. Keep host metadata on the simulation thread and
//! send only self-contained payloads to the worker. Use local coordinates
//! for the index so moving a grid never invalidates its disk entries.
use super::{
    Anchor, DebrisConfig, DebrisStatus, invalid,
    storage::{Job, Record, Reply, Worker},
};
use rstar::{
    PointDistance, RTree,
    primitives::{GeomWithData, Rectangle},
};
use std::{
    collections::{BTreeMap, HashMap},
    io,
    sync::mpsc,
};

pub(crate) type Bounds = Rectangle<[f64; 3]>;
type Indexed = GeomWithData<Bounds, u64>;

pub(crate) fn gap(rect: &Bounds, anchors: &[Anchor]) -> f64 {
    anchors
        .iter()
        .map(|a| rect.distance_2(&a.center.to_array()).sqrt() - a.radius)
        .fold(f64::INFINITY, f64::min)
}

struct Entry<M> {
    metadata: M,
    bounds: Bounds,
    busy: bool,
    fallback: bool,
}

pub(crate) struct Cache<R: Record, M> {
    config: DebrisConfig,
    scale: f64,
    anchors: Vec<Anchor>,
    cold: HashMap<u64, Entry<M>>,
    index: RTree<Indexed>,
    serial: u64,
    worker: Worker<R>,
    in_flight: usize,
    fallbacks: usize,
}

pub(crate) fn disconnected() -> io::Error {
    io::Error::other("debris worker stopped")
}

impl<R: Record, M> Cache<R, M> {
    pub(crate) fn new(config: DebrisConfig, dir: std::path::PathBuf) -> io::Result<Self> {
        if !(config.prefetch >= 0. && config.prefetch < config.retain && config.retain.is_finite())
            || config.max_in_flight == 0
        {
            return Err(invalid("invalid debris margins or worker limit"));
        }
        Ok(Self {
            config,
            scale: 1.,
            anchors: Vec::new(),
            cold: HashMap::new(),
            index: RTree::new(),
            serial: 0,
            worker: Worker::spawn(dir)?,
            in_flight: 0,
            fallbacks: 0,
        })
    }

    pub(crate) fn len(&self) -> usize {
        self.cold.len()
    }

    pub(crate) fn distance(&self, rect: &Bounds) -> f64 {
        gap(rect, &self.anchors) * self.scale
    }

    pub(crate) fn can_unload(&self, distance: f64) -> bool {
        distance > self.config.retain
            && self.in_flight < self.config.max_in_flight
            && self.fallbacks == 0
    }

    pub(crate) fn store(&mut self, bounds: Bounds, metadata: M, data: R) -> Result<(), R> {
        let key = self.serial;
        if let Err(mpsc::SendError(Job::Store(_, data))) =
            self.worker.tx.send(Job::Store(key, data))
        {
            return Err(data);
        }
        self.cold.insert(
            key,
            Entry {
                metadata,
                bounds,
                busy: true,
                fallback: false,
            },
        );
        self.index.insert(Indexed::new(bounds, key));
        self.serial += 1;
        self.in_flight += 1;
        Ok(())
    }

    // An inspect request follows any pending writes on this worker. Reads
    // are non-destructive until the simulation accepts them in finish().
    pub(crate) fn visit(
        &self,
        mut write: impl FnMut(&M, &Bounds, R) -> io::Result<()>,
    ) -> io::Result<()> {
        let mut keys: Vec<_> = self.cold.keys().copied().collect();
        keys.sort_unstable();
        for key in keys {
            let (send, receive) = mpsc::channel();
            self.worker
                .tx
                .send(Job::Inspect(key, send))
                .map_err(|_| disconnected())?;
            write(
                &self.cold[&key].metadata,
                &self.cold[&key].bounds,
                receive.recv().map_err(|_| disconnected())??,
            )?;
        }
        Ok(())
    }

    // Seed a fresh cache without queuing a whole saved world in RAM.
    pub(crate) fn seed(&mut self, bounds: Bounds, metadata: M, data: R) -> io::Result<()> {
        if self.in_flight != 0 || self.fallbacks != 0 {
            return Err(invalid("expected an idle, writable cache"));
        }
        self.store(bounds, metadata, data)
            .map_err(|_| disconnected())?;
        let (key, reply) = self.worker.rx.recv().map_err(|_| disconnected())?;
        self.finish(key, reply, &mut |_, _| unreachable!())?;
        if self.fallbacks != 0 {
            return Err(io::Error::other("cannot restore the session cache on disk"));
        }
        Ok(())
    }

    fn finish(
        &mut self,
        key: u64,
        reply: Reply<R::Ready>,
        restore: &mut impl FnMut(M, R::Ready),
    ) -> io::Result<()> {
        self.in_flight -= 1;
        let entry = self.cold.get_mut(&key).unwrap();
        entry.busy = false;
        match reply {
            Reply::Stored(fallback) => {
                entry.fallback = fallback;
                self.fallbacks += usize::from(fallback);
            }
            Reply::Loaded(result) => {
                // Ignore cancelled prefetches, even if the request failed.
                if gap(&entry.bounds, &self.anchors) * self.scale <= self.config.prefetch {
                    let data = result?;
                    let entry = self.cold.remove(&key).unwrap();
                    self.index.remove(&Indexed::new(entry.bounds, key));
                    self.fallbacks -= usize::from(entry.fallback);
                    restore(entry.metadata, data);
                    self.worker
                        .tx
                        .send(Job::Forget(key))
                        .map_err(|_| disconnected())?;
                }
            }
        }
        Ok(())
    }

    fn requested(&self) -> Vec<(u64, f64)> {
        let mut wanted = BTreeMap::<u64, f64>::new();
        for a in &self.anchors {
            let at = a.center.to_array();
            let radius = a.radius + self.config.prefetch / self.scale;
            for leaf in self.index.locate_within_distance(at, radius * radius) {
                let distance = leaf.distance_2(&at).sqrt() - a.radius;
                let best = wanted.entry(leaf.data).or_insert(distance);
                *best = best.min(distance);
            }
        }
        let mut wanted: Vec<_> = wanted.into_iter().collect();
        wanted.sort_by(|a, b| a.1.total_cmp(&b.1));
        wanted
    }

    pub(crate) fn pump(
        &mut self,
        anchors: &[Anchor],
        scale: f64,
        mut restore: impl FnMut(M, R::Ready),
    ) -> io::Result<DebrisStatus> {
        if anchors
            .iter()
            .any(|a| !(a.center.is_finite() && a.radius >= 0. && a.radius.is_finite()))
        {
            return Err(invalid("invalid debris anchor"));
        }
        self.scale = scale;
        self.anchors.clear();
        self.anchors.extend_from_slice(anchors);
        self.receive(&mut restore)?;
        self.request_reads()
    }

    fn receive(&mut self, restore: &mut impl FnMut(M, R::Ready)) -> io::Result<()> {
        loop {
            match self.worker.rx.try_recv() {
                Ok((key, reply)) => self.finish(key, reply, restore)?,
                Err(mpsc::TryRecvError::Empty) => break,
                Err(mpsc::TryRecvError::Disconnected) => return Err(disconnected()),
            }
        }
        Ok(())
    }

    fn request_reads(&mut self) -> io::Result<DebrisStatus> {
        let wanted = self.requested();
        let blocking = wanted.iter().take_while(|(_, d)| *d <= 0.).count();
        let pending = wanted.len();
        for (key, _) in wanted {
            if self.in_flight == self.config.max_in_flight {
                break;
            }
            let entry = self.cold.get_mut(&key).unwrap();
            if !entry.busy {
                self.worker
                    .tx
                    .send(Job::Load(key))
                    .map_err(|_| disconnected())?;
                entry.busy = true;
                self.in_flight += 1;
            }
        }
        Ok(DebrisStatus {
            pending,
            blocking,
            in_flight: self.in_flight,
            memory_fallbacks: self.fallbacks,
        })
    }
}
