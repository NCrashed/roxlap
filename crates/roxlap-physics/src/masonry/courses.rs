use super::{Bearing, Masonry, MasonryMaterial, invalid, io};
use crate::GRAVITY;
use glam::{DVec2, DVec3, IVec3, Vec2Swizzles};
use std::sync::{Arc, OnceLock};
mod index;
mod lateral;
use index::Index;

type Solids = [(IVec3, MasonryMaterial)];

#[derive(Debug)]
struct Face {
    at: IVec3,
    below: usize,
    compression: f64,
    tension: f64,
}

#[derive(Default, Debug)]
struct Course {
    weight: f64,
    moment: DVec2,
    faces: Arc<Vec<Face>>,
    footprint: Footprint,
    lateral: lateral::Lateral,
}

impl Course {
    fn add(&mut self, force: f64, moment: DVec2) {
        self.weight += force;
        self.moment += moment;
    }

    fn rest_on(&mut self, at: IVec3, index: usize, upper: MasonryMaterial, lower: MasonryMaterial) {
        Arc::get_mut(&mut self.faces).unwrap().push(Face {
            at,
            below: index,
            compression: upper.compression_n.min(lower.compression_n),
            tension: upper.tension_n.min(lower.tension_n),
        });
    }
}

// Use a nearby origin to preserve the moment of a small offset far from (0,0).
fn xy(p: IVec3, origin: DVec2) -> DVec2 {
    p.as_dvec3().truncate() - origin
}

// Integrate a linear pressure field over the actual contact footprint.
// Each face contributes its own second moment of area (1/12), so even a
// single remaining voxel can carry a finite bending moment before cracking.
#[derive(Default, Debug)]
struct Footprint {
    center: DVec2,
    diagonal: DVec2,
    cross: f64,
    supports: Box<[usize]>,
    corners: Option<[usize; 4]>,
    spread: Option<lateral::Spread>,
}

impl Footprint {
    fn new(faces: &[Face], origin: DVec2) -> Self {
        let n = faces.len() as f64;
        let points = faces.iter().map(|f| xy(f.at, origin));
        let center = points.clone().sum::<DVec2>() / n;
        let mut diagonal = DVec2::splat(n / 12.);
        let mut cross = 0.;
        for point in points {
            let d = point - center;
            diagonal += d * d;
            cross += d.x * d.y;
        }
        let below = faces[0].below;
        let supports = if faces.iter().all(|f| f.below == below) {
            vec![below]
        } else {
            let mut ids: Vec<_> = faces.iter().map(|f| f.below).collect();
            ids.sort_unstable();
            ids.dedup();
            ids
        };
        Self {
            center,
            diagonal,
            cross,
            supports: supports.into_boxed_slice(),
            corners: corners(faces),
            spread: None,
        }
    }
}

// A linear pressure field reaches both extrema at bounding corners. Gaps
// inside that rectangle are fine if all four corners are present and every
// face has the same strength. The fit itself always uses the actual faces.
fn corners(faces: &[Face]) -> Option<[usize; 4]> {
    let first = &faces[0];
    let (mut lo, mut hi) = (first.at, first.at);
    for f in faces {
        if f.compression.to_bits() != first.compression.to_bits()
            || f.tension.to_bits() != first.tension.to_bits()
        {
            return None;
        }
        lo = lo.min(f.at);
        hi = hi.max(f.at);
    }
    let mut ids = [0; 4];
    for (i, p) in [lo, lo.with_x(hi.x), hi.with_x(lo.x), hi]
        .into_iter()
        .enumerate()
    {
        ids[i] = faces.iter().position(|f| f.at == p)?;
    }
    ids.sort_unstable();
    Some(ids)
}

#[derive(Debug)]
struct Pressure {
    origin: DVec2,
    center: DVec2,
    mean: f64,
    slope: DVec2,
    shear: Option<lateral::Field>,
}

impl Pressure {
    fn fit(course: &Course, origin: DVec2) -> Self {
        let Footprint {
            center,
            diagonal,
            cross,
            ..
        } = course.footprint;
        let m = course.moment - course.weight * center;
        let det = diagonal.x * diagonal.y - cross * cross;
        let slope = (diagonal.yx() * m - cross * m.yx()) / det;
        Self {
            origin,
            center,
            mean: course.weight / course.faces.len() as f64,
            slope,
            shear: (course.lateral.force != DVec2::ZERO
                || course.lateral.moment != 0.
                || course.footprint.spread.is_some())
            .then(|| lateral::Field::new(course)),
        }
    }

    fn force(&self, point: DVec2) -> f64 {
        self.mean + self.slope.dot(point - self.center)
    }

    fn stress(&self, face: &Face) -> (f64, bool) {
        let force = self.force(xy(face.at, self.origin));
        let edge = self.slope.abs().element_sum() * 0.5;
        let push = (force + edge) / face.compression;
        let pull = (edge - force) / face.tension;
        let normal = push.max(pull);
        let ratio = self.shear.as_ref().map_or(normal, |field| {
            normal.hypot(field.ratio(face, xy(face.at, self.origin) - self.center))
        });
        (ratio, pull > push)
    }

    fn distribute(&self, course: &Course, lower: &mut [Course], receives: impl Fn(usize) -> bool) {
        if let &[i] = course.footprint.supports.as_ref() {
            // With one receiver the entire resultant and moment pass through.
            if receives(i) {
                lower[i].add(course.weight, course.moment + course.lateral.force);
                lower[i]
                    .lateral
                    .apply_at(DVec2::ZERO, course.lateral.force, course.lateral.moment);
            }
        } else {
            for face in course.faces.iter().filter(|f| receives(f.below)) {
                let p = xy(face.at, self.origin);
                let force = self.force(p);
                lower[face.below].add(force, force * p + self.slope / 12.);
                if let Some(field) = &self.shear {
                    field.transmit(face, p, self.center, &mut lower[face.below]);
                }
            }
        }
    }
}

// Only a crack or an explicit contacts() query needs the complete ranking.
#[derive(Debug)]
pub(super) struct Contacts {
    faces: Arc<Vec<Face>>,
    field: Pressure,
    order: OnceLock<Vec<IVec3>>,
}
impl Contacts {
    pub(super) fn shear_at(&self, at: IVec3) -> DVec2 {
        let Some(ref shear) = self.field.shear else {
            return DVec2::ZERO;
        };
        let offset = xy(at, self.field.origin) - self.field.center;
        self.faces
            .iter()
            .find(|f| f.at == at)
            .map_or(DVec2::ZERO, |f| shear.force(f, offset))
    }

    pub(super) fn points(&self) -> impl Iterator<Item = &IVec3> {
        self.faces.iter().map(|face| &face.at)
    }

    pub(super) fn ranked(&self) -> &[IVec3] {
        self.order.get_or_init(|| {
            let mut ranked: Vec<_> = self
                .faces
                .iter()
                .map(|f| (self.field.stress(f).0, f.at))
                .collect();
            ranked.sort_by(|a, b| b.0.total_cmp(&a.0));
            ranked.into_iter().map(|(_, p)| p).collect()
        })
    }
}

fn resolve(course: &Course, origin: DVec2, lower: &mut [Course]) -> io::Result<Bearing> {
    let field = Pressure::fit(course, origin);
    let mut worst = (f64::NEG_INFINITY, false, IVec3::ZERO);
    let mut consider = |face: &Face| -> io::Result<()> {
        let (ratio, tension) = field.stress(face);
        if !ratio.is_finite() {
            return Err(invalid("nonfinite masonry reaction"));
        }
        if ratio > worst.0 {
            worst = (ratio, tension, face.at);
        }
        Ok(())
    };
    if let Some(ids) = course.footprint.corners
        && course.footprint.spread.is_none()
    {
        for i in ids {
            consider(&course.faces[i])?;
        }
    } else {
        for face in course.faces.iter() {
            consider(face)?;
        }
    }
    field.distribute(course, lower, |_| true);
    let (utilization, tension, peak) = worst;
    Ok(Bearing {
        peak,
        damage: 0.,
        force_n: course.weight,
        shear_n: course.lateral.force,
        torque_n_voxels: course.lateral.moment
            - course.footprint.center.perp_dot(course.lateral.force),
        utilization,
        tension,
        contacts: Contacts {
            faces: course.faces.clone(),
            field,
            order: OnceLock::new(),
        },
    })
}

const UNSEEN: usize = usize::MAX;
const LOOSE: usize = usize::MAX - 1;

#[derive(Default, Debug)]
struct Assignments {
    index: Index,
    groups: Vec<usize>,
}

impl Assignments {
    fn new(cells: &Solids) -> io::Result<Self> {
        let mut index = Index::new(cells.iter().map(|(p, _)| *p));
        for (i, &(p, m)) in cells.iter().enumerate() {
            if !m.valid() || !index.insert(p, i) {
                return Err(invalid(
                    "expected distinct solid cells and valid masonry materials",
                ));
            }
        }
        Ok(Self {
            index,
            groups: vec![UNSEEN; cells.len()],
        })
    }

    fn flood(&mut self, cells: &Solids, start: usize, id: usize, queue: &mut Vec<usize>) {
        queue.clear();
        queue.push(start);
        self.groups[start] = id;
        let mut cursor = 0;
        while cursor < queue.len() {
            let p = cells[queue[cursor]].0;
            for dir in [IVec3::X, IVec3::NEG_X, IVec3::Y, IVec3::NEG_Y] {
                if let Some(q) = p.checked_add(dir)
                    && let Some(i) = self.index.get(q)
                    && self.groups[i] == UNSEEN
                {
                    self.groups[i] = id;
                    queue.push(i);
                }
            }
            cursor += 1;
        }
    }

    fn course(&self, points: &[usize], cells: &Solids, origin: DVec2) -> Course {
        let mut course = Course::default();
        for &slot in points {
            let (p, m) = cells[slot];
            let force = GRAVITY * m.mass_kg;
            course.add(force, force * xy(p, origin));
            if let Some(q) = p.checked_add(IVec3::Z)
                && let Some(i) = self.index.get(q)
                && self.groups[i] != LOOSE
            {
                course.rest_on(p, self.groups[i], m, cells[i].1);
            }
        }
        if !course.faces.is_empty() {
            course.footprint = Footprint::new(&course.faces, origin);
        }
        course
    }
}

pub(super) fn solve(
    input: impl IntoIterator<Item = (IVec3, MasonryMaterial)>,
    fixed: impl Fn(IVec3) -> bool,
    arch: Option<crate::Arch>,
) -> io::Result<Masonry> {
    let cells: Vec<_> = input.into_iter().collect();
    let mut indices = Assignments::new(&cells)?;
    let order = indices.index.bottom_up(cells.len());
    let origin = order
        .first()
        .map_or(DVec2::ZERO, |&i| cells[i].0.as_dvec3().truncate());
    let mut courses = Vec::new();
    let mut result = Masonry::default();
    let mut group = Vec::new();
    for i in order {
        if indices.groups[i] != UNSEEN {
            continue;
        }
        indices.flood(&cells, i, courses.len(), &mut group);
        if group.iter().any(|&i| fixed(cells[i].0)) {
            courses.push(Course::default());
            continue;
        }
        let course = indices.course(&group, &cells, origin);
        if course.faces.is_empty() {
            for &q in &group {
                indices.groups[q] = LOOSE;
                result.loose.push(cells[q].0);
            }
        } else {
            courses.push(course);
        }
    }
    if let Some(arch) = arch
        && let Some(slot) = indices.index.get(arch.crown)
        && let Some(course) = courses.get_mut(indices.groups[slot])
    {
        course.footprint.spread = lateral::Spread::new(course, arch, origin);
    }
    let dead = courses.iter().map(|c| (c.weight, c.moment)).collect();
    result.stack = Stack {
        dirty: vec![false; courses.len()],
        courses,
        indices,
        origin,
        dead,
        ..Stack::default()
    };
    result.bearings = result.stack.reactions()?;
    Ok(result)
}

// Geometry is immutable between edits. Keep the flood results and face
// connectivity so changing a load needs only a top-down pass.
#[derive(Default, Debug)]
pub(super) struct Stack {
    pub(super) live_load_n: f64,
    courses: Vec<Course>,
    indices: Assignments,
    origin: DVec2,
    dead: Vec<(f64, DVec2)>,
    applied: Vec<(usize, IVec3, DVec3)>,
    pending: Vec<(usize, IVec3, DVec3)>,
    dirty: Vec<bool>,
    updates: Vec<(usize, Bearing)>,
}

impl Masonry {
    // Courses are bottom-up, bearings top-down. Once a section loses
    // all its supports the same impulse cannot shear it at every layer.
    pub(crate) fn step_simultaneous(&mut self, seconds: f64) {
        let mut detached = vec![false; self.stack.courses.len()];
        let mut bearings = self.bearings.iter_mut().rev();
        for (i, c) in self.stack.courses.iter().enumerate() {
            if c.faces.is_empty() {
                continue;
            }
            let b = bearings.next().unwrap();
            let free = c.footprint.supports.iter().all(|&s| detached[s]);
            if !free {
                b.accumulate(seconds);
            }
            detached[i] = free || b.damage() >= 1.;
        }
    }
}

impl Stack {
    fn bearing_course(&self, p: IVec3) -> Option<usize> {
        let id = self.indices.groups[self.indices.index.get(p)?];
        // Loose cells have a sentinel index. Foundations have no faces below.
        (!self.courses.get(id)?.faces.is_empty()).then_some(id)
    }

    fn collect_loads(
        &mut self,
        loads: impl IntoIterator<Item = (IVec3, DVec3)>,
    ) -> io::Result<f64> {
        self.pending.clear();
        let mut total = 0.;
        for (p, force) in loads {
            if !force.is_finite() || force.z < 0. {
                return Err(invalid("invalid downward force"));
            }
            if force != DVec3::ZERO
                && let Some(id) = self.bearing_course(p)
            {
                self.pending.push((id, p, force));
                total += force.z;
            }
        }
        if !total.is_finite() {
            return Err(invalid("nonfinite live load"));
        }
        Ok(total)
    }

    pub(super) fn loads(
        &mut self,
        loads: impl IntoIterator<Item = (IVec3, DVec3)>,
        bearings: &mut [Bearing],
    ) -> io::Result<()> {
        let total = self.collect_loads(loads)?;
        if self.pending == self.applied {
            return Ok(());
        }
        self.reset_paths();
        self.refresh(bearings)?;
        self.live_load_n = total;
        std::mem::swap(&mut self.pending, &mut self.applied);
        Ok(())
    }

    fn reset_paths(&mut self) {
        // Removing a force affects its old supports just as adding it affects
        // the new ones. Course IDs decrease strictly towards the foundation.
        for &(id, _, _) in self.applied.iter().chain(&self.pending) {
            self.dirty[id] = true;
        }
        for (i, course) in self.courses.iter_mut().enumerate().rev() {
            if self.dirty[i] {
                (course.weight, course.moment) = self.dead[i];
                course.lateral = lateral::Lateral::default();
                for &receiver in &course.footprint.supports {
                    self.dirty[receiver] = true;
                }
            }
        }
        for &(id, p, f) in &self.pending {
            let point = xy(p, self.origin);
            let lateral = f.truncate();
            self.courses[id].add(f.z, f.z * point + 0.5 * lateral);
            self.courses[id].lateral.apply_at(point, lateral, 0.);
        }
    }

    fn refresh(&mut self, bearings: &mut [Bearing]) -> io::Result<()> {
        // Keep the full solve's summation order. An unchanged beam may share
        // a pier with a loaded beam, so replay its field into reset supports.
        self.updates.clear();
        let mut slot = 0;
        for i in (0..self.courses.len()).rev() {
            let (lower, upper) = self.courses.split_at_mut(i);
            let course = &upper[0];
            if course.faces.is_empty() {
                continue;
            }
            if self.dirty[i] {
                let mut next = resolve(course, self.origin, lower)?;
                if next.utilization > 1. {
                    next.damage = bearings[slot].damage;
                }
                self.updates.push((slot, next));
            } else if course.footprint.supports.iter().any(|&s| self.dirty[s]) {
                bearings[slot]
                    .contacts
                    .field
                    .distribute(course, lower, |s| self.dirty[s]);
            }
            slot += 1;
        }
        // On overflow leave both published reactions and damage intact.
        // Dirty scratch courses will be reset before the next attempt.
        for (slot, next) in self.updates.drain(..) {
            bearings[slot] = next;
        }
        self.dirty.fill(false);
        Ok(())
    }

    fn reactions(&mut self) -> io::Result<Vec<Bearing>> {
        let mut bearings = Vec::new();
        for i in (0..self.courses.len()).rev() {
            let (lower, upper) = self.courses.split_at_mut(i);
            let course = &upper[0];
            if !course.faces.is_empty() {
                bearings.push(resolve(course, self.origin, lower)?);
            }
        }
        Ok(bearings)
    }
}

#[test]
fn only_uniform_joints_with_every_bounding_corner_can_skip_interior_stress_checks() {
    let mut faces = Vec::new();
    for x in 0..=2 {
        for y in 0..=2 {
            faces.push(Face {
                at: IVec3::new(x, y, 0),
                below: 0,
                compression: 40.,
                tension: 25.,
            });
        }
    }
    assert_eq!(corners(&faces), Some([0, 2, 6, 8]));
    faces[4].compression = 12.;
    assert_eq!(corners(&faces), None);
    faces[4].compression = 40.;
    faces[4].tension = 10.;
    assert_eq!(corners(&faces), None);
    faces.remove(4);
    assert_eq!(corners(&faces), Some([0, 2, 5, 7]));
    faces.pop();
    assert_eq!(corners(&faces), None);
}

#[test]
fn independent_columns_retain_their_ranked_contacts() {
    let stone = MasonryMaterial {
        mass_kg: 1.,
        compression_n: 25.,
        tension_n: 4.,
    };
    let mut m = Masonry::solve(
        [0, 5]
            .into_iter()
            .flat_map(|x| (0..=2).map(move |z| (IVec3::new(x, 0, z), stone))),
        |p| p.z == 2,
    )
    .unwrap();
    for joint in m.bearings() {
        let _ = joint.contacts();
    }
    m.set_loads([(IVec3::ZERO, 48.)]).unwrap();
    for joint in m.bearings() {
        assert_eq!(joint.contacts.order.get().is_some(), joint.peak.x == 5);
    }
}

#[test]
fn shared_supports_match_a_full_solve_after_moves_unloads_and_failed_updates() {
    // Two separate beams share the centre pier. The outer piers also share
    // a foundation slab. Moving the load must leave every load path balanced.
    let stone = MasonryMaterial {
        mass_kg: 1.,
        compression_n: 25.,
        tension_n: 4.,
    };
    let cells = (0..=3).flat_map(|z| {
        (0..=6).filter_map(move |x| {
            let solid = match z {
                0 => x != 3,
                1 => matches!(x, 0 | 2..=4 | 6),
                _ => true,
            };
            solid.then_some((IVec3::new(x, 0, z), stone))
        })
    });
    let mut m = Masonry::solve(cells.clone(), |p| p.z == 3).unwrap();
    let mut full = Masonry::solve(cells, |p| p.z == 3).unwrap();
    let left = IVec3::ZERO;
    let right = IVec3::new(6, 0, 0);
    for loads in [
        vec![(left, 60.)],
        vec![(right, 90.)],
        vec![(right, 24.), (left, 13.)],
        vec![(IVec3::new(3, 0, 1), 50.)],
        vec![],
    ] {
        m.set_loads(loads.clone()).unwrap();
        full.stack.dirty.fill(true);
        full.set_loads(loads.clone()).unwrap();
        m.step(0.5).unwrap();
        full.step(0.5).unwrap();
        let live = m.live_load_n();
        if loads.len() == 2 {
            assert!(m.set_loads([(right, f64::MAX)]).is_err());
        }
        assert_eq!(m.live_load_n(), live);
        for (one, other) in m.bearings().iter().zip(full.bearings()) {
            assert_eq!(one.force_n, other.force_n);
            assert_eq!(one.utilization, other.utilization);
            assert_eq!(one.tension, other.tension);
            assert_eq!(one.peak, other.peak);
            assert_eq!(one.damage(), other.damage());
            assert_eq!(one.contacts(), other.contacts());
        }
    }
}

#[test]
fn returning_to_rated_capacity_clears_previous_damage() {
    let stone = MasonryMaterial {
        mass_kg: 1.,
        compression_n: GRAVITY + 100.,
        tension_n: 25.,
    };
    let mut m = Masonry::solve([(IVec3::ZERO, stone), (IVec3::Z, stone)], |p| p.z == 1).unwrap();
    m.set_loads([(IVec3::ZERO, 200.)]).unwrap();
    m.step(0.5).unwrap();
    assert!(m.bearings()[0].damage() > 0.);
    m.set_loads([(IVec3::ZERO, 100.)]).unwrap();
    assert_eq!(m.bearings()[0].utilization, 1.);
    assert_eq!(m.bearings()[0].damage(), 0.);
}

#[test]
fn pulse_severs_independent_feet_without_powdering_the_posts_above_them() {
    let stone = MasonryMaterial {
        mass_kg: 0.01,
        compression_n: 500.,
        tension_n: 450.,
    };
    let cells = [0, 5, 10]
        .into_iter()
        .flat_map(|x| (0..5).map(move |z| (IVec3::new(x, 0, z), stone)));
    let mut m = Masonry::solve(cells, |p| p.z == 4).unwrap();
    m.set_forces([0, 5].map(|x| (IVec3::new(x, 0, 0), DVec3::X * 1e6)))
        .unwrap();
    m.step_simultaneous(0.3);
    let mut broken: Vec<_> = m
        .bearings()
        .iter()
        .filter(|b| b.damage() >= 1.)
        .map(|b| b.peak)
        .collect();
    broken.sort_by_key(|p| p.x);
    assert_eq!(broken, [IVec3::new(0, 0, 3), IVec3::new(5, 0, 3)]);
}
