use super::{Cue, Effect, Pair, Size};
use glam::DVec3;

/// Acoustic families. Map your own object, terrain or voxel IDs to these
/// at the point of contact. The numeric IDs used by saves are game-specific.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Surface {
    /// Hard rock and paving.
    Granite,
    /// Friable rock.
    Sandstone,
    /// Soft earth.
    Soil,
    /// Boards and timber.
    Wood,
    /// Pottery and tiles.
    Ceramic,
    /// Glassware and glazing.
    Glass,
}

impl Surface {
    /// Symmetric response. Soil on soil is silent.
    #[must_use]
    pub fn pair(self, other: Self) -> Option<Pair> {
        // Rows follow the enum. The missing diagonal entry silences soft soil.
        const RESPONSES: [&[Pair]; 6] = [
            &[Pair::Granite],
            &[Pair::Sandstone, Pair::Sandstone],
            &[Pair::Soil, Pair::Soil],
            &[
                Pair::WoodStone,
                Pair::WoodStone,
                Pair::WoodSoil,
                Pair::WoodWood,
            ],
            &[
                Pair::CeramicStone,
                Pair::CeramicStone,
                Pair::CeramicSoil,
                Pair::CeramicWood,
                Pair::CeramicCeramic,
            ],
            &[
                Pair::GlassStone,
                Pair::GlassStone,
                Pair::GlassSoil,
                Pair::GlassWood,
                Pair::GlassCeramic,
                Pair::GlassGlass,
            ],
        ];
        let (a, b) = (self as usize, other as usize);
        RESPONSES[a.max(b)].get(a.min(b)).copied()
    }
}

fn masonry(pair: Pair) -> bool {
    matches!(pair, Pair::Granite | Pair::Sandstone | Pair::Soil)
}

/// A contact resolved only after its energy qualifies. A game can supply a
/// custom response or use [`Self::fixed`] / [`Self::between`].
#[derive(Clone, Copy, Debug)]
pub struct Contact {
    /// Synthesizer response to the two materials.
    pub pair: Pair,
    /// Moving mass against terrain, reduced mass between two moving bodies.
    pub mass_kg: f64,
    /// Contact point in world units.
    pub at: DVec3,
}

impl Contact {
    /// One moving body (surface, kg) against fixed terrain.
    #[must_use]
    pub fn fixed((surface, mass_kg): (Surface, f64), fixed: Surface, at: DVec3) -> Option<Self> {
        Some(Self {
            pair: surface.pair(fixed)?,
            mass_kg,
            at,
        })
    }

    /// Two moving bodies, each given as (surface, kg).
    #[must_use]
    pub fn between((a, ma): (Surface, f64), (b, mb): (Surface, f64), at: DVec3) -> Option<Self> {
        if ma <= 0. || mb <= 0. {
            return None;
        }
        Self::fixed((a, ma * mb / (ma + mb)), b, at)
    }
}

/// Selection thresholds in SI units. Use nonnegative finite values and
/// positive energy floors. The defaults suit a mix of masonry and small props.
#[derive(Clone, Copy, Debug)]
pub struct Thresholds {
    /// Minimum approach speed for projectiles and debris in m/s.
    pub min_speed: f64,
    /// Minimum work in joules for stone on stone or earth.
    pub stone_joules: f64,
    /// Minimum work in joules for wood, glass and ceramic.
    pub other_joules: f64,
    /// Effective mass in kg at which blocks replace chips.
    pub block_kg: f64,
}

impl Default for Thresholds {
    fn default() -> Self {
        Self {
            min_speed: 2.,
            stone_joules: 18.,
            other_joules: 1.,
            block_kg: 24.,
        }
    }
}

impl Thresholds {
    /// A hard projectile has its own voice. Unknown targets use the hard
    /// attack. Speed is in m/s, normal impulse in N·s.
    #[must_use]
    pub fn projectile(
        &self,
        speed: f64,
        impulse: f64,
        target: Option<Surface>,
        at: DVec3,
    ) -> Option<Cue> {
        if !speed.is_finite()
            || speed < self.min_speed
            || !impulse.is_finite()
            || impulse <= 0.
            || !at.is_finite()
        {
            return None;
        }
        let effect = target
            .and_then(|m| Surface::Granite.pair(m))
            .filter(|&p| !masonry(p))
            .map_or(Effect::Projectile, Effect::Strike);
        let gain = (0.14 + 0.075 * impulse.sqrt()).min(0.52) as f32;
        Some(Cue { effect, at, gain })
    }

    fn landing(&self, work: f64, hit: Contact) -> Option<Cue> {
        let Contact {
            pair,
            mass_kg: kg,
            at,
        } = hit;
        let threshold = if masonry(pair) {
            self.stone_joules
        } else {
            self.other_joules
        };
        if work < threshold || !at.is_finite() || !kg.is_finite() || kg <= 0. {
            return None;
        }
        let size = if kg >= self.block_kg {
            Size::Block
        } else {
            Size::Chip
        };
        // A fast chip has less radiating area than a whole column.
        let level = (work / threshold).log2().clamp(0., 10.);
        let weight = (kg / 45.).sqrt().min(1.);
        let gain = (0.12 + 0.036 * level + 0.11 * weight) as f32;
        Some(Cue {
            effect: Effect::Contact(pair, size),
            at,
            gain,
        })
    }
}

/// Strongest eligible landing for one solver tick. Equal work keeps
/// the first hit, including when both bodies report the same contact.
#[derive(Default)]
pub struct Strongest {
    thresholds: Thresholds,
    joules: f64,
    cue: Option<Cue>,
}

impl Strongest {
    /// Begin a fresh tick with custom thresholds.
    #[must_use]
    pub fn new(thresholds: Thresholds) -> Self {
        Self {
            thresholds,
            ..Self::default()
        }
    }

    /// Offer an approach speed (m/s) and normal impulse (N·s). The closure
    /// is called only if this hit can win. Return `None` for ignored bodies.
    pub fn consider(
        &mut self,
        speed: f64,
        impulse: f64,
        contact: impl FnOnce() -> Option<Contact>,
    ) {
        let work = 0.5 * impulse * speed;
        let floor = self
            .thresholds
            .stone_joules
            .min(self.thresholds.other_joules);
        if !work.is_finite()
            || speed < self.thresholds.min_speed
            || work < floor
            || work <= self.joules
        {
            return;
        }
        if let Some(cue) = contact().and_then(|hit| self.thresholds.landing(work, hit)) {
            self.joules = work;
            self.cue = Some(cue);
        }
    }

    /// Selected landing, if any.
    #[must_use]
    pub fn cue(&self) -> Option<Cue> {
        self.cue
    }
}
