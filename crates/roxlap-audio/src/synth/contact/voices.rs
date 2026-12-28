//! Direct impacts. Each object has one family of modes. The backing
//! changes the length of the contact and which modes are excited.
use super::{
    Pair::{
        self, CeramicCeramic, CeramicSoil, CeramicWood, GlassCeramic, GlassGlass, GlassSoil,
        GlassWood, WoodSoil, WoodWood,
    },
    Strike,
};

const WOOD: &[(f32, f32, f32)] = &[
    (189., 9., -0.162),
    (394., 6., -0.032),
    (670., 4., 0.24),
    (946., 2.9, 0.98),
    (1390., 2.5, 1.08),
    (1620., 2., 0.32),
    (2670., 1., 0.20),
];

const CLAY: &[(f32, f32, f32)] = &[
    (119., 20., -0.123),
    (216., 16., -0.218),
    (384., 11., 0.30),
    (477., 28., 0.59),
    (691., 8., 0.69),
    (942., 8., 0.39),
    (1240., 4., 0.27),
    (2070., 3., 0.115),
];

const GLASS: &[(f32, f32, f32)] = &[
    (762., 9., 0.13),
    (1362., 96., 0.56),
    (1598., 4., 0.39),
    (3105., 30., 0.53),
    (3164., 31., 0.48),
    (5340., 11., 0.115),
    (9120., 5., 0.09),
];

fn damping(pair: Pair) -> f32 {
    match pair {
        CeramicWood => 0.66,
        CeramicSoil => 0.31,
        GlassSoil => 0.24,
        GlassWood => 0.58,
        _ => 1.,
    }
}

impl Strike {
    pub(super) fn wood(&mut self, pair: Pair) {
        if pair == WoodSoil {
            self.modes(
                1.,
                1.,
                1.,
                1.,
                &[
                    (392., 5., -0.25),
                    (875., 4., 0.53),
                    (1220., 3., 1.),
                    (1420., 2., 0.45),
                    (3050., 2.8, 0.57),
                ],
            );
            self.grain(1., 4960., 3.8, 1.18);
            self.soil();
            return;
        }
        self.modes(1., 1., 1., 1., WOOD);
        self.grain(1., 2460., 1.8, 0.53);
        self.modes(5., 0.28, 1.13, 1.65, WOOD);
        for (ms, gain) in [(12., 0.33), (42., 0.29), (98., 0.172)] {
            let time = ms * self.rng.vary(0.18);
            self.grain(time, 1430., 13., gain);
        }
        if pair == WoodWood {
            self.board();
        }
    }

    fn board(&mut self) {
        // A broad plank flexing below the joint.
        self.modes(2.3, 0.85, 0.71, 2.2, WOOD);
        self.modes(3., 1., 1., 1., &[(236., 19., 0.38), (506., 13., 0.46)]);
        self.grain(2., 730., 12., 0.34);
    }

    fn soil(&mut self) {
        // Compression follows the snapping attack. Scattered grains settle
        // separately, well below the level of a second impact.
        self.modes(9., 1., 1., 1., &[(94., 30., 0.242), (158., 10., -0.052)]);
        self.grain(8., 198., 28., 0.19);
        for i in 0..28 {
            let t = 28. + (i as f32 + self.rng.unit()) * 24.;
            let gain = 0.225 * self.rng.unit() * (0.27 + t / 900.);
            self.grain(t, 2190., 6., gain);
        }
    }

    pub(super) fn clay(&mut self, pair: Pair) {
        let decay = damping(pair);
        self.modes(1., 1., 1., decay, CLAY);
        self.grain(1., 1580., 2.4, 0.96);
        self.grain(2., 488., 21. * decay, 0.69);
        self.modes(1., 1., 1., decay, &[(507., 1.8, 1.33), (822., 1.4, 0.79)]);
        if pair == CeramicSoil {
            self.soil();
            return;
        }
        if pair == CeramicWood {
            self.board();
        }
        if pair == CeramicCeramic {
            self.modes(1.7, 0.85, 1.42, 0.93, CLAY);
        }
        // Rim, foot, then irregular rolling contacts on the edge.
        let spacing = decay * self.rng.vary(0.12);
        for (ms, gain) in [
            (11., 0.31),
            (38., 0.29),
            (73., 0.68),
            (88., 0.26),
            (199., 0.453),
            (278., 0.38),
            (347., 0.256),
            (426., 0.197),
        ] {
            let time = ms * spacing * self.rng.vary(0.035);
            let pitch = self.rng.vary(0.03);
            self.modes(time, gain * decay, pitch, 0.76 * decay, CLAY);
            self.grain(time, 1120., 5., gain * 0.47);
        }
    }

    pub(super) fn glass(&mut self, pair: Pair) {
        let decay = damping(pair);
        self.modes(1., 1., 1., decay, GLASS);
        self.grain(1., 6530., 2.4, 1.03);
        match pair {
            GlassSoil => self.soil(),
            GlassWood => self.board(),
            GlassCeramic => self.modes(1.4, 1.13, 1., 0.95, CLAY),
            GlassGlass => self.modes(1.6, 0.82, 1.23, 0.8, GLASS),
            _ => {}
        }
        for (ms, gain) in [(68., 0.18), (137., 0.14), (210., 0.092), (307., 0.049)] {
            let time = ms * decay * self.rng.vary(0.15);
            let pitch = self.rng.vary(0.085);
            self.modes(time, gain * decay, pitch, 0.54 * decay, GLASS);
        }
    }
}
