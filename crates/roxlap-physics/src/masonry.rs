//! Gravity loading of a sparse, user-selected patch of bonded masonry.
mod courses;
use crate::{DT, PhysicsWorld, invalid, positive, worker::Task};
use glam::{DVec2, DVec3, IVec3};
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
    pub(crate) fn valid(self) -> bool {
        positive(self.mass_kg) && positive(self.compression_n) && positive(self.tension_n)
    }
}

/// Approximation of a uniformly loaded arch with two springings.
/// Supply the upper cell of the joint where the crown divides into two
/// banks. A missing crown or loss of one bank disables arch action.
#[derive(Clone, Copy, Debug)]
pub struct Arch {
    /// Any cell of the continuous course immediately above the opening.
    pub crown: IVec3,
    /// Clear span of the opening in voxels.
    pub span: f64,
    /// Height from springing line to crown in voxels.
    pub rise: f64,
}

impl Arch {
    pub(crate) fn valid(self) -> bool {
        positive(self.span) && positive(self.rise) && positive(self.span / self.rise)
    }
}

/// One horizontal course bearing on the course(s) below it.
#[derive(Debug)]
pub struct Bearing {
    /// Upper voxel of the joint most likely to break.
    pub peak: IVec3,
    /// Signed total vertical reaction in newtons, positive in compression.
    pub force_n: f64,
    /// Net in-plane load transmitted to the lower courses, in newtons.
    pub shear_n: DVec2,
    /// Moment around +Z through the contact centroid in newton-voxels.
    pub torque_n_voxels: f64,
    /// Worst local face load divided by its tensile or compressive rating.
    pub utilization: f64,
    /// True if the peak is pulling away from the support.
    pub tension: bool,
    contacts: courses::Contacts,
    damage: f64,
}

impl Bearing {
    fn accumulate(&mut self, seconds: f64) {
        self.damage = (self.damage + (self.utilization - 1.).max(0.) * DT / seconds).min(1.);
    }

    /// Sustained overload, from zero to one. At one the host should break
    /// part of this joint and re-evaluate the edited geometry.
    #[must_use]
    pub fn damage(&self) -> f64 {
        self.damage
    }

    /// In-plane reaction at the centre of one contact, or zero outside
    /// this joint. Includes local torsion even under zero resultant shear.
    #[must_use]
    pub fn shear_at(&self, at: IVec3) -> DVec2 {
        self.contacts.shear_at(at)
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
/// downward path to a fixed voxel. Hanging pieces and elastic deflection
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
        courses::solve(cells, fixed, None)
    }

    /// Solve with balanced horizontal thrust at an authored arch. The
    /// direction and areas of both abutments come from the contact geometry.
    ///
    /// # Errors
    /// Like [Self::solve]. Span and rise must also be positive and finite.
    pub fn solve_with_arch(
        cells: impl IntoIterator<Item = (IVec3, MasonryMaterial)>,
        fixed: impl Fn(IVec3) -> bool,
        arch: Arch,
    ) -> io::Result<Self> {
        if !arch.valid() {
            return Err(invalid("invalid arch span or rise"));
        }
        courses::solve(cells, fixed, Some(arch))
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
    /// Only courses on the old and new load paths are solved again. An overloaded
    /// interface retains its damage as the centre of pressure moves.
    ///
    /// # Errors
    /// Rejects negative or nonfinite forces and nonfinite reactions without
    /// replacing the previous readings.
    pub fn set_loads(&mut self, loads: impl IntoIterator<Item = (IVec3, f64)>) -> io::Result<()> {
        self.set_forces(loads.into_iter().map(|(p, f)| (p, DVec3::Z * f)))
    }

    /// Replace all loads with forces at voxel centres, in local axes and
    /// newtons. An opposing pair at separate cells imposes a pure torque.
    /// Horizontal reactions also bend each lower section through its lever arm.
    ///
    /// # Errors
    /// Rejects uplift, nonfinite forces and overflow without committing them.
    pub fn set_forces(
        &mut self,
        loads: impl IntoIterator<Item = (IVec3, DVec3)>,
    ) -> io::Result<()> {
        self.stack.loads(loads, &mut self.bearings)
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

    /// Record the stress peaks of damaged joints. Live forces are transient.
    ///
    /// # Errors
    /// Reports checkpoint write failures.
    pub fn save_damage(&self, out: &mut crate::checkpoint::Writer) -> io::Result<()> {
        out.write(&self.damage_record())
    }

    pub(crate) fn damage_record(&self) -> Vec<(IVec3, f64)> {
        self.bearings
            .iter()
            .filter(|b| b.damage > 0.)
            .map(|b| (b.peak, b.damage))
            .collect()
    }

    /// Restore damage after solving the saved geometry. A live force can
    /// shift the peak, so match the old peak anywhere on the same joint.
    ///
    /// # Errors
    /// Reports invalid damage values and checkpoint read failures.
    pub fn load_damage(&mut self, input: &mut crate::checkpoint::Reader) -> io::Result<()> {
        let peaks: Vec<(IVec3, f64)> = input.read()?;
        if peaks.iter().any(|(_, v)| !(0.0..=1.0).contains(v)) {
            return Err(crate::checkpoint::damaged());
        }
        self.restore_damage(&peaks);
        Ok(())
    }

    pub(crate) fn restore_damage(&mut self, peaks: &[(IVec3, f64)]) {
        let peaks: HashMap<_, _> = peaks.iter().copied().collect();
        for b in &mut self.bearings {
            b.damage = b
                .contacts
                .points()
                .filter_map(|p| peaks.get(p).copied())
                .fold(0., f64::max);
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
            b.accumulate(seconds);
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
