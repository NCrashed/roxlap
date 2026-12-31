//! Low-pressure saturation data sampled from NISTIR 5078, table 1.
//! <https://www.nist.gov/system/files/documents/srd/NISTIR5078-Tab1.pdf>

/// Saturated liquid and vapour at a common water partial pressure.
#[derive(Clone, Copy, Debug)]
pub struct Saturation {
    /// Absolute temperature in K.
    pub kelvin: f64,
    /// Water partial pressure in Pa.
    pub pressure_pa: f64,
    /// Steam density in kg/m³.
    pub vapour_kg_m3: f64,
    /// Specific enthalpy of liquid in J/kg.
    pub liquid_j_kg: f64,
    /// Specific enthalpy of steam in J/kg.
    pub vapour_j_kg: f64,
}

const fn row(
    c: f64,
    pressure_pa: f64,
    vapour_kg_m3: f64,
    liquid_j_kg: f64,
    vapour_j_kg: f64,
) -> Saturation {
    Saturation {
        kelvin: c + 273.15,
        pressure_pa,
        vapour_kg_m3,
        liquid_j_kg,
        vapour_j_kg,
    }
}

const TABLE: [Saturation; 19] = [
    row(20., 2339.3, 0.017_314, 83_910., 2_537_400.),
    row(25., 3169.9, 0.023_075, 104_830., 2_546_500.),
    row(30., 4247., 0.030_415, 125_730., 2_555_500.),
    row(35., 5629., 0.039_674, 146_630., 2_564_500.),
    row(40., 7384.9, 0.051_242, 167_530., 2_573_500.),
    row(45., 9595., 0.065_565, 188_430., 2_582_400.),
    row(50., 12_352., 0.083_147, 209_340., 2_591_300.),
    row(55., 15_762., 0.10456, 230_260., 2_600_100.),
    row(60., 19_946., 0.13043, 251_180., 2_608_800.),
    row(65., 25_042., 0.16146, 272_120., 2_617_500.),
    row(70., 31_201., 0.19843, 293_070., 2_626_100.),
    row(75., 38_595., 0.24219, 314_030., 2_634_600.),
    row(80., 47_414., 0.29367, 335_010., 2_643_000.),
    row(85., 57_867., 0.35388, 356_010., 2_651_300.),
    row(90., 70_182., 0.42390, 377_040., 2_659_500.),
    row(95., 84_608., 0.50491, 398_090., 2_667_600.),
    row(100., 101_420., 0.59817, 419_170., 2_675_600.),
    row(105., 120_900., 0.70503, 440_270., 2_683_400.),
    row(110., 143_380., 0.82693, 461_420., 2_691_100.),
];

pub(crate) const FEED: Saturation = TABLE[0];
pub(crate) const HOT: Saturation = TABLE[16];
pub(crate) const BOIL: Saturation = TABLE[17];

/// Linearly interpolate at 5 K intervals. Returns None outside 20–110 °C.
/// Intended for gameplay near atmospheric pressure.
#[must_use]
pub fn saturated_water(kelvin: f64) -> Option<Saturation> {
    let last = TABLE.len() - 1;
    if !(FEED.kelvin..=TABLE[last].kelvin).contains(&kelvin) {
        return None;
    }
    let i = (((kelvin - FEED.kelvin) / 5.) as usize).min(last - 1);
    let a = TABLE[i];
    let b = TABLE[i + 1];
    let f = (kelvin - a.kelvin) / 5.;
    let lerp = |x: f64, y: f64| x + (y - x) * f;
    Some(Saturation {
        kelvin,
        pressure_pa: lerp(a.pressure_pa, b.pressure_pa),
        vapour_kg_m3: lerp(a.vapour_kg_m3, b.vapour_kg_m3),
        liquid_j_kg: lerp(a.liquid_j_kg, b.liquid_j_kg),
        vapour_j_kg: lerp(a.vapour_j_kg, b.vapour_j_kg),
    })
}

/// Solve for saturated water at a known energy on a monotone branch.
/// Both the drum and the beam cylinder stay within the tabulated range.
pub(crate) fn equilibrium(
    mut hi: f64,
    target: f64,
    energy: impl Fn(Saturation) -> f64,
) -> Saturation {
    let mut lo = FEED.kelvin;
    loop {
        let mid = lo.midpoint(hi);
        let state = saturated_water(mid).unwrap();
        if mid == lo || mid == hi {
            return state;
        }
        match energy(state).total_cmp(&target) {
            std::cmp::Ordering::Less => lo = mid,
            std::cmp::Ordering::Greater => hi = mid,
            std::cmp::Ordering::Equal => return state,
        }
    }
}
