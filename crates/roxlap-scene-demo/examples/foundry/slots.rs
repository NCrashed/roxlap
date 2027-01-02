//! One explicit checkpoint per location. Rendering benchmarks and tours
//! always use their authored starting conditions.
use crate::{
    Live, Viewer,
    play::{Location, Playground},
};
use std::{
    io,
    path::PathBuf,
    time::{Duration, Instant},
};

pub struct Slots(PathBuf);

fn data_home() -> PathBuf {
    if cfg!(windows) {
        return std::env::var_os("LOCALAPPDATA").map_or_else(std::env::temp_dir, PathBuf::from);
    }
    let home = std::env::var_os("HOME").map_or_else(|| PathBuf::from("."), PathBuf::from);
    if cfg!(target_os = "macos") {
        return home.join("Library/Application Support");
    }
    std::env::var_os("XDG_DATA_HOME")
        .map(PathBuf::from)
        .filter(|p| p.is_absolute())
        .unwrap_or_else(|| home.join(".local/share"))
}

impl Slots {
    pub fn new() -> Self {
        let dir = std::env::args().find_map(|s| s.strip_prefix("--save-dir=").map(PathBuf::from));
        Self(dir.unwrap_or_else(|| data_home().join("roxlap/foundry")))
    }

    fn path(&self, location: Location) -> PathBuf {
        self.0.join(match location {
            Location::Dune => "tanit.rxsave",
            Location::Flood => "kallipolis.rxsave",
            Location::City => "city.rxsave",
            Location::Foundry => "workshop.rxsave",
            Location::Temple => "temple.rxsave",
            Location::Aqueduct => "aqueduct.rxsave",
            Location::Breach => "breach.rxsave",
        })
    }

    fn latest(&self) -> Option<Location> {
        [
            Location::Foundry,
            Location::Aqueduct,
            Location::Breach,
            Location::Dune,
            Location::Flood,
            Location::Temple,
            Location::City,
        ]
        .into_iter()
        .filter_map(|location| {
            Some((
                self.path(location).metadata().ok()?.modified().ok()?,
                location,
            ))
        })
        .max_by_key(|(time, _)| *time)
        .map(|(_, location)| location)
    }

    pub fn open(&self, location: Location) -> io::Result<Playground> {
        let path = self.path(location);
        if path.try_exists()? {
            eprintln!("Restoring {}", path.display());
            Playground::load(location, &path)
        } else {
            Playground::open(location)
        }
    }

    pub fn start(&self, interactive: bool) -> io::Result<(Playground, &'static str)> {
        if !interactive || std::env::args().any(|a| a == "--fresh") {
            return Ok((Playground::new()?, ""));
        }
        let location = Location::selected()
            .or_else(|| self.latest())
            .unwrap_or(Location::Foundry);
        match self.open(location) {
            Ok(p) => Ok((p, "")),
            Err(error) => {
                eprintln!("Cannot restore {} — {error}", self.path(location).display());
                Ok((
                    Playground::open(location)?,
                    "Load failed · Original file kept",
                ))
            }
        }
    }
}

pub struct Save {
    path: PathBuf,
    result: std::sync::mpsc::Sender<io::Result<()>>,
}

impl Save {
    pub fn new(path: PathBuf) -> (Self, std::sync::mpsc::Receiver<io::Result<()>>) {
        let (result, receiver) = std::sync::mpsc::channel();
        (Self { path, result }, receiver)
    }

    pub fn run(self, play: &mut Playground) {
        let fail = self.result.clone();
        let path = self.path.clone();
        if let Err(e) = play.save_async(&path, move |result| {
            match &result {
                Ok(stats) => eprintln!(
                    "Saved {} · {} changed chunks, {} records written, {} reused",
                    self.path.display(),
                    stats.captured_chunks,
                    stats.written,
                    stats.reused
                ),
                Err(e) => eprintln!("Cannot save {} — {e}", self.path.display()),
            }
            let _ = self.result.send(result.map(|_| ()));
        }) {
            eprintln!("Cannot stage {} — {e}", path.display());
            let _ = fail.send(Err(e));
        }
    }
}

pub struct Notice(Instant, &'static str);

impl Notice {
    pub fn new(text: &'static str) -> Self {
        Self(Instant::now(), text)
    }

    pub fn text(&self) -> Option<&'static str> {
        (!self.1.is_empty() && self.0.elapsed() < Duration::from_secs(4)).then_some(self.1)
    }
}

impl Viewer<Live> {
    pub(super) fn save(&mut self) {
        self.play.save(self.screen.slots.path(self.play.location));
    }

    pub(super) fn restore(&mut self, location: Location, explicit: bool) {
        if self.play.saving() {
            return;
        }
        let path = self.screen.slots.path(location);
        let result = if explicit {
            Playground::load(location, &path)
        } else {
            self.screen.slots.open(location)
        };
        match result {
            Ok(next) => {
                self.replace_playground(next);
                if explicit {
                    self.screen.notice = Notice::new("Loaded");
                }
            }
            Err(error) => {
                eprintln!("Cannot load {} — {error}", path.display());
                self.screen.notice = Notice::new(if error.kind() == io::ErrorKind::NotFound {
                    "No saved game here"
                } else {
                    "Load failed · Current scene kept"
                });
            }
        }
    }

    pub(super) fn save_notice(&mut self) -> Option<&'static str> {
        if let Some(result) = self.play.saved() {
            self.screen.notice = Notice::new(if result.is_ok() {
                "Saved"
            } else {
                "Save failed · Check the console"
            });
        }
        if self.play.saving() {
            Some("Saving…")
        } else {
            self.screen.notice.text()
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn city_slot_resumes_from_startup_without_overwriting_the_temple() {
        let dir = tempfile::tempdir().unwrap();
        let slots = Slots(dir.path().join("saves"));
        let mut city = Playground::open(Location::City).unwrap();
        city.yaw = 0.31;
        city.save(&slots.path(Location::City)).unwrap();
        drop(city);
        let (resumed, notice) = slots.start(true).unwrap();
        assert_eq!(resumed.location, Location::City);
        assert_eq!(resumed.yaw, 0.31);
        assert!(notice.is_empty());
        assert!(!slots.path(Location::Temple).exists());
    }

    #[test]
    fn selects_latest_slot_and_keeps_locations_separate() {
        let dir = tempfile::tempdir().unwrap();
        let slots = Slots(dir.path().join("saves"));
        assert_eq!(slots.latest(), None);
        let mut p = Playground::open(Location::Aqueduct).unwrap();
        p.yaw = 0.235;
        let (save, ack) = Save::new(slots.path(Location::Aqueduct));
        save.run(&mut p);
        ack.recv().unwrap().unwrap();
        drop(p);
        assert_eq!(slots.latest(), Some(Location::Aqueduct));
        assert_eq!(slots.open(Location::Aqueduct).unwrap().yaw, 0.235);
        assert!(!slots.path(Location::Temple).exists());
        assert!(!slots.path(Location::Foundry).exists());
    }
}
