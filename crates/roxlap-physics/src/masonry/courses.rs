use super::{Bearing, Masonry, MasonryMaterial, invalid, io};
use crate::GRAVITY;
use glam::{DVec2, IVec3, Vec2Swizzles};
use std::collections::HashMap;

type Solids = HashMap<IVec3, MasonryMaterial>;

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
    faces: Vec<Face>,
}

impl Course {
    fn add(&mut self, force: f64, moment: DVec2) {
        self.weight += force;
        self.moment += moment;
    }

    fn rest_on(&mut self, at: IVec3, index: usize, upper: MasonryMaterial, lower: MasonryMaterial) {
        self.faces.push(Face {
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
struct Pressure {
    center: DVec2,
    mean: f64,
    slope: DVec2,
}

impl Pressure {
    fn fit(course: &Course, origin: DVec2) -> Self {
        let n = course.faces.len() as f64;
        let points = course.faces.iter().map(|face| xy(face.at, origin));
        let center = points.clone().sum::<DVec2>() / n;
        let mut diagonal = DVec2::splat(n / 12.);
        let mut cross = 0.;
        for point in points {
            let d = point - center;
            diagonal += d * d;
            cross += d.x * d.y;
        }
        let m = course.moment - course.weight * center;
        let det = diagonal.x * diagonal.y - cross * cross;
        let slope = (diagonal.yx() * m - cross * m.yx()) / det;
        Self {
            center,
            mean: course.weight / n,
            slope,
        }
    }

    fn transfer(&self, face: &Face, origin: DVec2, lower: &mut Course) -> (f64, bool) {
        let point = xy(face.at, origin);
        let force = self.mean + self.slope.dot(point - self.center);
        lower.add(force, force * point + self.slope / 12.);
        // Compare both extrema of the pressure across the square face.
        let edge = self.slope.abs().element_sum() * 0.5;
        let push = (force + edge) / face.compression;
        let pull = (edge - force) / face.tension;
        (push.max(pull), pull > push)
    }
}

fn resolve(course: &Course, origin: DVec2, lower: &mut [Course]) -> io::Result<Bearing> {
    let field = Pressure::fit(course, origin);
    let mut ranked = Vec::with_capacity(course.faces.len());
    for face in &course.faces {
        let (ratio, tension) = field.transfer(face, origin, &mut lower[face.below]);
        if !ratio.is_finite() {
            return Err(invalid("nonfinite masonry reaction"));
        }
        ranked.push((ratio, tension, face.at));
    }
    ranked.sort_by(|a, b| b.0.total_cmp(&a.0));
    let (utilization, tension, peak) = ranked[0];
    Ok(Bearing {
        peak,
        damage: 0.,
        force_n: course.weight,
        utilization,
        tension,
        contacts: ranked.into_iter().map(|(_, _, p)| p).collect(),
    })
}

fn flood(
    start: IVec3,
    cells: &Solids,
    indices: &mut HashMap<IVec3, usize>,
    id: usize,
) -> Vec<IVec3> {
    let mut queue = vec![start];
    indices.insert(start, id);
    let mut cursor = 0;
    while cursor < queue.len() {
        for dir in [IVec3::X, IVec3::NEG_X, IVec3::Y, IVec3::NEG_Y] {
            if let Some(q) = queue[cursor].checked_add(dir)
                && cells.contains_key(&q)
                && let std::collections::hash_map::Entry::Vacant(slot) = indices.entry(q)
            {
                slot.insert(id);
                queue.push(q);
            }
        }
        cursor += 1;
    }
    queue
}

fn build_course(
    points: &[IVec3],
    cells: &Solids,
    indices: &HashMap<IVec3, usize>,
    origin: DVec2,
) -> Course {
    let mut course = Course::default();
    for &p in points {
        let m = cells[&p];
        let force = GRAVITY * m.mass_kg;
        course.add(force, force * xy(p, origin));
        if let Some(q) = p.checked_add(IVec3::Z)
            && let Some(&below) = indices.get(&q)
            && below != usize::MAX
        {
            course.rest_on(p, below, m, cells[&q]);
        }
    }
    course
}

fn collect(cells: impl IntoIterator<Item = (IVec3, MasonryMaterial)>) -> io::Result<Solids> {
    let mut map = HashMap::new();
    for (p, material) in cells {
        if !material.valid() || map.insert(p, material).is_some() {
            return Err(invalid(
                "expected distinct solid cells and valid masonry materials",
            ));
        }
    }
    Ok(map)
}

pub(super) fn solve(
    input: impl IntoIterator<Item = (IVec3, MasonryMaterial)>,
    fixed: impl Fn(IVec3) -> bool,
) -> io::Result<Masonry> {
    let cells = collect(input)?;
    let mut order: Vec<_> = cells.keys().copied().collect();
    order.sort_unstable_by_key(|p| (std::cmp::Reverse(p.z), p.x, p.y));
    let origin = order
        .first()
        .map_or(DVec2::ZERO, |p| p.as_dvec3().truncate());
    let mut indices = HashMap::with_capacity(cells.len());
    let mut courses = Vec::new();
    let mut result = Masonry::default();
    for p in order {
        if indices.contains_key(&p) {
            continue;
        }
        let group = flood(p, &cells, &mut indices, courses.len());
        let course = build_course(&group, &cells, &indices, origin);
        if group.iter().copied().any(&fixed) {
            courses.push(Course::default());
        } else if course.faces.is_empty() {
            for q in group {
                indices.insert(q, usize::MAX);
                result.loose.push(q);
            }
        } else {
            courses.push(course);
        }
    }
    let dead = courses.iter().map(|c| (c.weight, c.moment)).collect();
    result.stack = Stack {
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
    indices: HashMap<IVec3, usize>,
    origin: DVec2,
    dead: Vec<(f64, DVec2)>,
    applied: Vec<(usize, IVec3, f64)>,
    pending: Vec<(usize, IVec3, f64)>,
}

impl Stack {
    fn bearing_course(&self, p: IVec3) -> Option<usize> {
        let &id = self.indices.get(&p)?;
        // Loose cells have a sentinel index. Foundations have no faces below.
        (!self.courses.get(id)?.faces.is_empty()).then_some(id)
    }

    fn collect_loads(&mut self, loads: impl IntoIterator<Item = (IVec3, f64)>) -> io::Result<f64> {
        self.pending.clear();
        let mut total = 0.;
        for (p, force) in loads {
            if !force.is_finite() || force < 0. {
                return Err(invalid("invalid downward force"));
            }
            if force > 0.
                && let Some(id) = self.bearing_course(p)
            {
                self.pending.push((id, p, force));
                total += force;
            }
        }
        if !total.is_finite() {
            return Err(invalid("nonfinite live load"));
        }
        Ok(total)
    }

    pub(super) fn loads(
        &mut self,
        loads: impl IntoIterator<Item = (IVec3, f64)>,
    ) -> io::Result<Option<Vec<Bearing>>> {
        let total = self.collect_loads(loads)?;
        if self.pending == self.applied {
            return Ok(None);
        }
        for (c, &(weight, moment)) in self.courses.iter_mut().zip(&self.dead) {
            (c.weight, c.moment) = (weight, moment);
        }
        for &(id, p, f) in &self.pending {
            self.courses[id].add(f, f * xy(p, self.origin));
        }
        let bearings = self.reactions()?;
        self.live_load_n = total;
        std::mem::swap(&mut self.pending, &mut self.applied);
        Ok(Some(bearings))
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
