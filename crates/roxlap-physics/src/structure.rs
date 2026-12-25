//! Quasi-static vertical loads on an authored, acyclic network of bearings.
use crate::{DT, GRAVITY, invalid, positive};
use std::io;

/// Current properties of one surviving member, including any cargo it carries.
#[derive(Clone, Copy, Debug)]
pub struct MemberLoad {
    /// Own mass in kilograms, excluding the weight arriving from other members.
    pub mass_kg: f64,
    /// Maximum sustained vertical force in newtons. For a uniform post,
    /// multiply the remaining area at its weakest section by material strength.
    pub capacity_n: f64,
}

/// Result for one member at the last successful simulation step.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum MemberState {
    /// Already removed. Sends and receives no weight.
    Missing,
    /// Present but without a load path to any foundation.
    Unsupported,
    /// Weight can reach a foundation through this member.
    Carrying {
        /// Self-weight plus forces transmitted from above, in newtons.
        force_n: f64,
        /// Force divided by capacity. One is the safe limit.
        utilization: f64,
        /// Progress of sustained overload from zero to one.
        damage: f64,
    },
}

impl MemberState {
    /// The host should detach an unsupported member or fracture an overloaded one.
    #[must_use]
    pub fn failed(self) -> bool {
        match self {
            Self::Missing => false,
            Self::Unsupported => true,
            Self::Carrying { damage, .. } => damage >= 1.,
        }
    }

    fn damage(self) -> f64 {
        match self {
            Self::Carrying { damage, .. } => damage,
            _ => 0.,
        }
    }
}

/// A local structure in foundation-first order. Each member divides its weight
/// equally among its remaining grounded bearings. This approximates vertical
/// compression, without moments, bending or contact forces from the solver.
///
/// Keep one graph per structure. Each step takes linear time in members plus
/// bearings and does not read the scene or allocate additional storage.
pub struct LoadGraph {
    bearings: Vec<Vec<usize>>,
    states: Vec<MemberState>,
    failure_seconds: f64,
}

impl LoadGraph {
    /// At twice the rated force a member fails after `failure_seconds` of
    /// uninterrupted overload. Returning to safe load resets progress.
    ///
    /// # Errors
    /// The interval must be finite and positive.
    pub fn new(failure_seconds: f64) -> io::Result<Self> {
        if !positive(failure_seconds) {
            return Err(invalid("expected a positive finite overload interval"));
        }
        Ok(Self {
            bearings: Vec::new(),
            states: Vec::new(),
            failure_seconds,
        })
    }

    /// Return the stable index of a new member. An empty list means the
    /// member bears directly on a foundation. All other bearings must already
    /// exist, so cyclic load paths cannot be constructed.
    ///
    /// # Errors
    /// Rejects unknown and duplicate bearing indices.
    pub fn add_member(&mut self, bearings: &[usize]) -> io::Result<usize> {
        let id = self.states.len();
        let mut sorted = bearings.to_vec();
        sorted.sort_unstable();
        if sorted.last().is_some_and(|&last| last >= id) || sorted.windows(2).any(|p| p[0] == p[1])
        {
            return Err(invalid("expected distinct, earlier bearing indices"));
        }
        self.bearings.push(sorted);
        self.states.push(MemberState::Missing);
        Ok(id)
    }

    /// The last solved state, in registration order. New members start missing.
    #[must_use]
    pub fn states(&self) -> &[MemberState] {
        &self.states
    }

    /// Advance once per successful [`crate::PhysicsWorld`] tick. Pass one
    /// entry per index, using `None` for a removed member. A failure is a
    /// request, not an edit. Keep a member present until its actual fracture
    /// commits so an asynchronous or cancelled cut cannot transfer weight early.
    ///
    /// # Errors
    /// Wrong length, invalid mass, overflowing weight or invalid capacity.
    /// No damage accumulates on a rejected step.
    pub fn step(&mut self, members: &[Option<MemberLoad>]) -> io::Result<&[MemberState]> {
        self.validate(members)?;
        for (i, &load) in members.iter().enumerate() {
            self.states[i] = self.supported(i, load);
        }
        for (i, load) in members.iter().enumerate().rev() {
            if let Some(load) = load {
                self.transfer(i, load.capacity_n);
            }
        }
        Ok(&self.states)
    }

    fn validate(&self, members: &[Option<MemberLoad>]) -> io::Result<()> {
        if members.len() != self.states.len() {
            return Err(invalid("expected one load per member"));
        }
        let mut total = 0.;
        for m in members.iter().flatten() {
            total += m.mass_kg * GRAVITY;
            if m.mass_kg < 0. || !total.is_finite() || !positive(m.capacity_n) {
                return Err(invalid("invalid mass, total weight or load capacity"));
            }
        }
        Ok(())
    }

    fn supported(&self, i: usize, load: Option<MemberLoad>) -> MemberState {
        let Some(load) = load else {
            return MemberState::Missing;
        };
        let bases = &self.bearings[i];
        if !bases.is_empty() && self.grounded_count(i) == 0 {
            return MemberState::Unsupported;
        }
        MemberState::Carrying {
            force_n: load.mass_kg * GRAVITY,
            utilization: 0.,
            damage: self.states[i].damage(),
        }
    }

    fn grounded_count(&self, i: usize) -> usize {
        self.bearings[i]
            .iter()
            .filter(|&&b| matches!(self.states[b], MemberState::Carrying { .. }))
            .count()
    }

    fn transfer(&mut self, i: usize, capacity: f64) {
        let count = self.grounded_count(i);
        let MemberState::Carrying {
            force_n,
            utilization,
            damage,
        } = &mut self.states[i]
        else {
            return;
        };
        *utilization = *force_n / capacity;
        *damage = if *utilization > 1. {
            (*damage + (*utilization - 1.) * DT / self.failure_seconds).min(1.)
        } else {
            0.
        };
        if count == 0 {
            return;
        }
        let share = *force_n / count as f64;
        for &b in &self.bearings[i] {
            if let MemberState::Carrying { force_n, .. } = &mut self.states[b] {
                *force_n += share;
            }
        }
    }
}
