//! Gravity loading of a sparse, user-selected patch of bonded masonry.
mod courses;
use crate::{DT, PhysicsWorld, invalid, positive, worker::Task};
use glam::IVec3;
use std::{collections::HashMap, io};

/// Properties of one solid voxel. Strengths apply to one voxel face.
/// Scale masses by volume and strengths by face area when changing resolution.
#[derive(Clone, Copy, Debug)]
pub struct MasonryMaterial {
    /// Mass of this voxel in kilograms.
    pub mass_kg: f64,
    /// Crushing load on one horizontal face in newtons.
    pub compression_n: f64,
    /// Pull-off load on one horizontal face in newtons.
    pub tension_n: f64,
}

impl MasonryMaterial {
    fn valid(self) -> bool {
        positive(self.mass_kg) && positive(self.compression_n) && positive(self.tension_n)
    }
}

/// One horizontal course bearing on the course(s) below it.
#[derive(Debug)]
pub struct Bearing {
    /// Upper voxel of the joint most likely to break.
    pub peak: IVec3,
    /// Signed total vertical reaction in newtons, positive in compression.
    pub force_n: f64,
    /// Worst local face load divided by its tensile or compressive rating.
    pub utilization: f64,
    /// True if the peak is pulling away from the support.
    pub tension: bool,
    contacts: courses::Contacts,
    damage: f64,
}

impl Bearing {
    /// Sustained overload, from zero to one. At one the host should break
    /// part of this joint and re-evaluate the edited geometry.
    #[must_use]
    pub fn damage(&self) -> f64 {
        self.damage
    }

    /// A subset of the most stressed contacts, limited to a patch
    /// near the peak. The host can choose a different material-specific cut.
    pub fn crack(&self) -> impl Iterator<Item = IVec3> + '_ {
        let n = self.contacts().len();
        // Beyond the initial edge chip the shrinking contact patch can
        // become catastrophically overloaded and unzip in a single step.
        let limit = if n <= 6 || self.utilization >= 6. {
            n
        } else {
            n.div_ceil(3)
        };
        self.contacts()
            .iter()
            .copied()
            .filter(move |p| (p.as_dvec3() - self.peak.as_dvec3()).length_squared() <= 100.)
            .take(limit)
    }

    /// Contact faces, highest utilization first. Only the upper cells are
    /// listed. A progressive crack can remove a small patch and solve again.
    #[must_use]
    pub fn contacts(&self) -> &[IVec3] {
        self.contacts.ranked()
    }
}

/// Equilibrium of a local set of solids in grid coordinates (+Z down).
///
/// Each four-connected horizontal course acts as a rigid section. Loads and
/// bending moments pass down through overlapping faces. A course needs a
/// downward path to a fixed voxel. Hanging pieces, shear and elastic deflection
/// are outside this model. Use [`crate::LoadGraph`] for authored load paths.
///
/// Recompute only when the solids, materials or foundations change. Include
/// all participating solids in the snapshot. Omitted neighbours are air.
#[derive(Default, Debug)]
pub struct Masonry {
    stack: courses::Stack,
    bearings: Vec<Bearing>,
    loose: Vec<IVec3>,
}

impl Masonry {
    /// Infer connections and evaluate reactions. A fixed voxel anchors its
    /// horizontal course. Fixed courses terminate the load path.
    ///
    /// # Errors
    /// Duplicate positions, nonpositive or nonfinite properties, or overflow.
    pub fn solve(
        cells: impl IntoIterator<Item = (IVec3, MasonryMaterial)>,
        fixed: impl Fn(IVec3) -> bool,
    ) -> io::Result<Self> {
        courses::solve(cells, fixed)
    }

    /// Queue the same calculation on the world's bounded demolition worker.
    /// Drop the handle if the snapshot goes stale before publication.
    #[must_use]
    pub fn prepare(
        cells: Vec<(IVec3, MasonryMaterial)>,
        fixed: impl Fn(IVec3) -> bool + Send + 'static,
    ) -> AsyncMasonry {
        Self::prepare_with(move || Self::solve(cells, fixed))
    }

    /// Defer both voxel sampling and analysis to the demolition worker.
    /// Capture an immutable snapshot of the contributing chunks. Cancel
    /// the task if any of them change before publication. The closure runs
    /// once, after the first poll that gets a worker slot.
    #[must_use]
    pub fn prepare_with(build: impl FnOnce() -> io::Result<Self> + Send + 'static) -> AsyncMasonry {
        AsyncMasonry(Task::new(build))
    }

    /// Replace the external downward forces for this geometry. Each pair is
    /// a grid cell and a force in newtons applied at its centre. Contributions
    /// add, including contacts from multiple bodies. Cells outside the model,
    /// unsupported cells and foundations are ignored. Pass an empty iterator
    /// to remove all live loads. Call before [`Self::step`].
    ///
    /// Reuses the existing courses and support graph. A still overloaded
    /// interface retains its damage as the centre of pressure moves.
    ///
    /// # Errors
    /// Rejects negative or nonfinite forces and nonfinite reactions without
    /// replacing the previous readings.
    pub fn set_loads(&mut self, loads: impl IntoIterator<Item = (IVec3, f64)>) -> io::Result<()> {
        if let Some(mut next) = self.stack.loads(loads)? {
            for (b, old) in next.iter_mut().zip(&self.bearings) {
                if b.utilization > 1. {
                    b.damage = old.damage;
                }
            }
            self.bearings = next;
        }
        Ok(())
    }

    /// Total external load in newtons carried by this snapshot. Excludes
    /// masonry self-weight and contacts on fixed, loose or unmodelled cells.
    #[must_use]
    pub fn live_load_n(&self) -> f64 {
        self.stack.live_load_n
    }

    /// Resume overload at surviving stress peaks after a local edit.
    /// Unloaded, relocated and newly exposed peaks start clean.
    pub fn resume(&mut self, previous: &Self) {
        let damage: HashMap<_, _> = previous
            .bearings
            .iter()
            .filter(|b| b.damage > 0.)
            .map(|b| (b.peak, b.damage))
            .collect();
        for b in &mut self.bearings {
            if b.utilization > 1. {
                b.damage = damage.get(&b.peak).copied().unwrap_or_default();
            }
        }
    }

    /// Advance once per completed physics tick. Twice the local strength
    /// breaks a joint in `seconds`. Higher loads break it sooner. The result
    /// stays pending until the host commits a cut and replaces this snapshot.
    ///
    /// # Errors
    /// Rejects nonpositive or nonfinite failure intervals.
    pub fn step(&mut self, seconds: f64) -> io::Result<()> {
        if !positive(seconds) {
            return Err(invalid("expected a positive finite overload interval"));
        }
        for b in &mut self.bearings {
            b.damage = (b.damage + (b.utilization - 1.).max(0.) * DT / seconds).min(1.);
        }
        Ok(())
    }

    /// Loaded interfaces, including stable ones. Fixed courses are omitted.
    #[must_use]
    pub fn bearings(&self) -> &[Bearing] {
        &self.bearings
    }

    /// Cells with no downward path to a foundation. The host can hand these
    /// to [`crate::TerrainDemolition`] for conversion into rigid bodies.
    #[must_use]
    pub fn loose(&self) -> &[IVec3] {
        &self.loose
    }
}

/// One asynchronous [`Masonry`] snapshot.
pub struct AsyncMasonry(Task<Masonry>);

impl AsyncMasonry {
    /// Poll with the same world until a result is available. The first call
    /// submits the work. Discard the handle after success or failure.
    ///
    /// # Errors
    /// Reports invalid inputs from [`Masonry::solve`] or worker failure.
    pub fn poll(&mut self, world: &mut PhysicsWorld) -> io::Result<Option<Masonry>> {
        self.0.poll(&mut world.demolition)
    }
}
