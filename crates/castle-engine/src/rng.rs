//! External typed `BattleRng` trait (`K2`): zero PRNG bytes in `BattleState`.
//!
//! One `step()` implementation drives bit-exact `Gen5Rng` (matching frozen `nc2000-engine`
//! differential fuzzing), fast search rollouts (`FastRng`), and future chance branchers.

const GEN5_MULT: u64 = 0x5D58_8B65_6C07_8965;
const GEN5_ADD: u64 = 0x26_9EC3;

/// Typed battle RNG interface separating damage rolls, speed ties, and chance checks.
pub trait BattleRng {
    /// Uniform integer in `[0, n)`.
    fn random(&mut self, n: u32) -> u32;

    /// True with probability `num / den`.
    #[inline(always)]
    fn random_chance(&mut self, num: u32, den: u32) -> bool {
        self.random(den) < num
    }

    /// Gen 2 damage roll integer in `217..=255` (39 distinct outcomes: `217 + random(39)`).
    #[inline(always)]
    fn damage_roll(&mut self) -> u32 {
        217 + self.random(39)
    }

    /// Coin flip (`0` or `1`) for speed ties.
    #[inline(always)]
    fn speed_tie(&mut self) -> bool {
        self.random(2) != 0
    }

    /// Quick Claw 60/256 activation rolls for `[P1, P2]`.
    /// `FastRng` skips unused draws; `Gen5Rng` draws unconditionally for exact oracle LCG alignment.
    #[inline(always)]
    fn quick_claw_pair(&mut self, p1_has_qc: bool, p2_has_qc: bool) -> [bool; 2] {
        [
            p1_has_qc && self.random_chance(60, 256),
            p2_has_qc && self.random_chance(60, 256),
        ]
    }
}

/// Bit-exact Showdown / `nc2000-engine` Gen 5 LCG for 0-diff conformance fuzzing.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Gen5Rng {
    seed: u64,
}

impl Gen5Rng {
    #[inline(always)]
    pub const fn new(seed: u64) -> Self {
        Self { seed }
    }

    #[inline(always)]
    pub const fn seed(self) -> u64 {
        self.seed
    }

    #[inline(always)]
    fn next_u32(&mut self) -> u32 {
        self.seed = self.seed.wrapping_mul(GEN5_MULT).wrapping_add(GEN5_ADD);
        (self.seed >> 32) as u32
    }
}

impl BattleRng for Gen5Rng {
    #[inline(always)]
    fn random(&mut self, n: u32) -> u32 {
        ((self.next_u32() as u64 * n as u64) >> 32) as u32
    }

    #[inline(always)]
    fn quick_claw_pair(&mut self, p1_has_qc: bool, p2_has_qc: bool) -> [bool; 2] {
        let r0 = self.random_chance(60, 256);
        let r1 = self.random_chance(60, 256);
        [p1_has_qc && r0, p2_has_qc && r1]
    }
}

/// Fast 1-multiply 64-bit LCG/PCG-style PRNG for high-throughput search rollouts.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FastRng {
    state: u64,
}

impl FastRng {
    #[inline(always)]
    pub const fn new(seed: u64) -> Self {
        Self {
            state: seed.wrapping_mul(0x9E37_79B9_7F4A_7C15).wrapping_add(1),
        }
    }

    #[inline(always)]
    fn next_u32(&mut self) -> u32 {
        // 64-bit PCG-XSH-RR / LCG (1 mul + 1 add, zero extra cascade).
        self.state = self
            .state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((self.state ^ (self.state >> 18)) >> 27) as u32
    }
}

impl BattleRng for FastRng {
    #[inline(always)]
    fn random(&mut self, n: u32) -> u32 {
        ((self.next_u32() as u64 * n as u64) >> 32) as u32
    }
}
