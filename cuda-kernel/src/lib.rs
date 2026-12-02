//! CUDA kernel of the zero-sum solve, compiled to PTX with rustc's `nvptx64-nvidia-cuda` target.
//! The update is the same as `Solution::evaluate` in `solver.rs`. Build with `cargo build --release`
//! in this directory (needs the nightly toolchain with the target and `llvm-bitcode-linker`).

#![no_std]
#![feature(abi_ptx, stdarch_nvptx)]

use core::arch::nvptx::{_block_dim_x, _block_idx_x, _thread_idx_x};
use core::sync::atomic::{AtomicU32, Ordering::Relaxed};

#[panic_handler]
fn panic(_: &core::panic::PanicInfo) -> ! {
    loop {}
}

const MASK: u32 = (1 << 28) - 1;

/// Offsets of the lookup tables within `tables`: binomials first
const BLOCK_TABLE: usize = 29 * 5;
const LAYER_TABLE: usize = BLOCK_TABLE + 625;

struct Solver {
    values: *mut f32,
    tables: *const u32,
}

fn rotate(tiles: u32) -> u32 {
    ((tiles >> 14) | (tiles << 14)) & MASK
}

impl Solver {
    #[inline(always)]
    unsafe fn table(&self, i: usize) -> u32 {
        *self.tables.add(i)
    }

    /// Rank of a set of tiles among the tiles not in `removed` (combinatorial number system).
    #[inline(always)]
    unsafe fn rank(&self, mut tiles: u32, removed: u32) -> u32 {
        let mut rank = 0;
        let mut k = 1;
        while tiles != 0 {
            let p = tiles.trailing_zeros();
            let n = p - (removed & ((1 << p) - 1)).count_ones();
            rank += self.table(n as usize * 5 + k);
            k += 1;
            tiles &= tiles - 1;
        }
        rank
    }

    #[inline(always)]
    unsafe fn index(&self, m: u32, gm: u32, o: u32, go: u32) -> usize {
        let (bm, bo) = (m.count_ones() as usize, o.count_ones() as usize);
        let (nm, no) = (4 - gm.count_ones() as usize, 4 - go.count_ones() as usize);
        (self.table(LAYER_TABLE + (gm * 16 + go) as usize)
            + self.table(BLOCK_TABLE + ((nm * 5 + no) * 5 + bm) * 5 + bo)
            + self.rank(m, 0) * self.table((28 - bm) * 5 + bo)
            + self.rank(o, m)) as usize
    }

    /// Mover's win probability after a move to (m, gm, o); the mover rolls again after a 6.
    #[inline(always)]
    unsafe fn value_after(&self, m: u32, gm: u32, o: u32, go: u32, again: bool) -> f32 {
        if gm == 15 {
            1.0
        } else if again {
            *self.values.add(self.index(m, gm, o, go))
        } else {
            1.0 - *self.values.add(self.index(rotate(o), go, rotate(m), gm))
        }
    }

    #[inline(always)]
    unsafe fn evaluate(&self, m: u32, gm: u32, o: u32, go: u32) -> f32 {
        let mut sum = 0.0f32;
        let home = 4 - m.count_ones() - gm.count_ones();
        let mut roll = 1;
        while roll <= 6 {
            let mut best = -1.0f32;
            let again = roll == 6;
            if again && home > 0 && m & 1 == 0 {
                best = best.max(self.value_after(m | 1, gm, o & !1, go, true));
            }
            let mut pieces = m;
            while pieces != 0 {
                let t = pieces.trailing_zeros();
                pieces &= pieces - 1;
                let dest = t + roll;
                if dest < 28 {
                    let bit = 1 << dest;
                    if m & bit == 0 {
                        best = best.max(self.value_after((m ^ (1 << t)) | bit, gm, o & !bit, go, again));
                    }
                } else {
                    let slot = dest - 28;
                    if slot < 4 && gm & (1 << slot) == 0 {
                        best = best.max(self.value_after(m ^ (1 << t), gm | (1 << slot), o, go, again));
                    }
                }
            }
            let mut goal = gm;
            while goal != 0 {
                let i = goal.trailing_zeros();
                goal &= goal - 1;
                let j = i + roll;
                if j < 4 && gm & (1 << j) == 0 {
                    best = best.max(self.value_after(m, (gm ^ (1 << i)) | (1 << j), o, go, again));
                }
            }
            if best >= 0.0 {
                sum += best;
            } else if again {
                // A 6 without a legal move rolls again from the same state
                return sum / 5.0;
            } else {
                sum += self.value_after(m, gm, o, go, false);
            }
            roll += 1;
        }
        sum / 6.0
    }
}

/// Updates `count` states of the layer (gm, go) in place. Each entry holds the mover's tiles in
/// bits 0-27 and the other player's tiles in bits 28-55. `delta` receives the bits of the
/// largest change; bit patterns of non-negative floats are ordered like the floats.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn sweep(
    values: *mut f32,
    tables: *const u32,
    entries: *const u64,
    delta: *mut u32,
    count: u32,
    gm: u32,
    go: u32,
) {
    let i = (_block_idx_x() * _block_dim_x() + _thread_idx_x()) as u32;
    if i >= count {
        return;
    }
    let entry = *entries.add(i as usize);
    let m = entry as u32 & MASK;
    let o = (entry >> 28) as u32 & MASK;

    let solver = Solver { values, tables };
    let index = solver.index(m, gm, o, go);
    let v = solver.evaluate(m, gm, o, go);
    let old = *values.add(index);
    *values.add(index) = v;

    let d = (if v > old { v - old } else { old - v }).to_bits();
    let delta = AtomicU32::from_ptr(delta);
    if d > delta.load(Relaxed) {
        delta.fetch_max(d, Relaxed);
    }
}
