//! Guessing a block from the pixels around it.

/// A piece of the picture with its surroundings: a row above, which is four
/// pixels longer, and a column to the left.
pub(super) const STRIDE: usize = 32;

/// Where a pixel is in such a piece.
#[inline(always)]
pub(super) const fn at(x: usize, y: usize) -> usize {
    (y + 1) * STRIDE + x + 1
}

/// Ways to predict a whole macroblock. The numbers of the first ones for small
/// blocks mean the same, except for smoothing.
pub(super) const AVERAGE: usize = 0;
pub(super) const DOWN: usize = 1;
pub(super) const RIGHT: usize = 2;
pub(super) const GRADIENT: usize = 3;

/// Fills `out`, `N` pixels wide and high, from the surroundings in `area`.
#[inline(always)]
pub(super) fn predict<const N: usize>(
    area: &[u8],
    mode: usize,
    (has_left, has_above): (bool, bool),
    out: &mut [u8],
) {
    let above = &area[at(0, 0) - STRIDE..][..N];
    let left = |y: usize| area[at(0, y) - 1];
    let rows = out.chunks_exact_mut(N).take(N);
    match mode {
        AVERAGE => {
            let mut sum = 0u32;
            let mut count = 0;
            if has_above {
                sum += above.iter().map(|&v| u32::from(v)).sum::<u32>();
                count += N as u32;
            }
            if has_left {
                sum += (0..N).map(|y| u32::from(left(y))).sum::<u32>();
                count += N as u32;
            }
            let value = (sum + count / 2).checked_div(count).unwrap_or(128) as u8;
            rows.for_each(|row| row.fill(value));
        }
        DOWN => rows.for_each(|row| row.copy_from_slice(above)),
        RIGHT => rows.enumerate().for_each(|(y, row)| row.fill(left(y))),
        _ => {
            let corner = i16::from(area[at(0, 0) - STRIDE - 1]);
            for (y, row) in rows.enumerate() {
                let change = i16::from(left(y)) - corner;
                for (p, &a) in row.iter_mut().zip(above) {
                    *p = (i16::from(a) + change).clamp(0, 255) as u8;
                }
            }
        }
    }
}

/// The pixels around a 4x4 block at an index of `area`: from the bottom left,
/// around the corner, to the top right.
#[inline(always)]
fn around(area: &[u8], pos: usize) -> [i32; 13] {
    let mut e = [0; 13];
    for y in 0..4 {
        e[3 - y] = area[pos + y * STRIDE - 1].into();
    }
    for (e, &p) in e[4..].iter_mut().zip(&area[pos - STRIDE - 1..][..9]) {
        *e = p.into();
    }
    e
}

/// All ten predictions for the 4x4 block at an index of `area`.
#[inline(always)]
pub(super) fn predict_small(area: &[u8], pos: usize) -> [[u8; 16]; 10] {
    let e = around(area, pos);
    // Spelled out so that each is compiled for its own mode.
    [
        small(&e, 0),
        small(&e, 1),
        small(&e, 2),
        small(&e, 3),
        small(&e, 4),
        small(&e, 5),
        small(&e, 6),
        small(&e, 7),
        small(&e, 8),
        small(&e, 9),
    ]
}

/// Just one of them.
#[inline(always)]
pub(super) fn predict_one(area: &[u8], pos: usize, mode: u8) -> [u8; 16] {
    small(&around(area, pos), mode)
}

#[inline(always)]
fn small(e: &[i32; 13], mode: u8) -> [u8; 16] {
    let two = |i: usize| ((e[i] + e[i + 1] + 1) >> 1) as u8;
    let three = |i: usize| ((e[i - 1] + 2 * e[i] + e[i + 1] + 2) >> 2) as u8;
    // The same with the last pixel repeated.
    let ends = |a: usize, b: usize| ((e[a] + 3 * e[b] + 2) >> 2) as u8;
    let each = |f: &dyn Fn(usize, usize) -> u8| std::array::from_fn(|i| f(i % 4, i / 4));
    match mode {
        0 => [((e[..4].iter().sum::<i32>() + e[5..9].iter().sum::<i32>() + 4) >> 3) as u8; 16],
        1 => each(&|x, y| (e[3 - y] + e[5 + x] - e[4]).clamp(0, 255) as u8),
        2 => each(&|x, _| three(5 + x)),
        3 => each(&|_, y| if y == 3 { ends(1, 0) } else { three(3 - y) }),
        4 => each(&|x, y| three(4 + x - y)),
        // Steep to the right.
        5 => {
            let a = [two(4), two(5), two(6), two(7)];
            let b = [three(4), three(5), three(6), three(7)];
            [
                a[0],
                a[1],
                a[2],
                a[3], //
                b[0],
                b[1],
                b[2],
                b[3], //
                three(3),
                a[0],
                a[1],
                a[2], //
                three(2),
                b[0],
                b[1],
                b[2],
            ]
        }
        6 => each(&|x, y| {
            if x + y == 6 {
                ends(11, 12)
            } else {
                three(6 + x + y)
            }
        }),
        // Steep to the left.
        7 => {
            let a = [two(5), two(6), two(7), two(8)];
            let b = [three(6), three(7), three(8), three(9)];
            [
                a[0],
                a[1],
                a[2],
                a[3], //
                b[0],
                b[1],
                b[2],
                b[3], //
                a[1],
                a[2],
                a[3],
                three(10), //
                b[1],
                b[2],
                b[3],
                three(11),
            ]
        }
        // Slightly down.
        8 => [
            two(3),
            three(4),
            three(5),
            three(6), //
            two(2),
            three(3),
            two(3),
            three(4), //
            two(1),
            three(2),
            two(2),
            three(3), //
            two(0),
            three(1),
            two(1),
            three(2),
        ],
        // Slightly up, which has only the left side to go by.
        _ => {
            let last = e[0] as u8;
            [
                two(2),
                three(2),
                two(1),
                three(1), //
                two(1),
                three(1),
                two(0),
                ends(1, 0), //
                two(0),
                ends(1, 0),
                last,
                last, //
                last,
                last,
                last,
                last,
            ]
        }
    }
}

/// The three planes of a macroblock with their surroundings.
pub(super) type Areas = [[u8; STRIDE * 17]; 3];
pub(super) const SIDES: [usize; 3] = [16, 8, 8];

/// Carries the decoded pixels that later macroblocks are predicted from.
pub(super) struct Edges {
    /// The last row of each plane, with one pixel before and four after it.
    above: [Vec<u8>; 3],
    corners: [u8; 3],
    columns: usize,
}

impl Edges {
    pub(super) fn new(columns: usize) -> Self {
        Self {
            above: SIDES.map(|n| vec![127; columns * n + 5]),
            corners: [127; 3],
            columns,
        }
    }

    /// The surroundings to the left of a row of macroblocks.
    pub(super) fn start_row(&mut self, first: bool) -> Areas {
        let mut areas = [[0; STRIDE * 17]; 3];
        for area in &mut areas {
            for y in 0..16 {
                area[at(0, y) - 1] = 129;
            }
        }
        // The corner belongs to the row above.
        self.corners = [if first { 127 } else { 129 }; 3];
        areas
    }

    #[inline(always)]
    pub(super) fn enter(&self, column: usize, areas: &mut Areas) {
        for (i, n) in SIDES.into_iter().enumerate() {
            areas[i][..n + 5].copy_from_slice(&self.above[i][column * n..][..n + 5]);
            areas[i][0] = self.corners[i];
        }
        // Blocks further down in the last column see the same pixels.
        let ahead = at(16, 0) - STRIDE;
        for y in [3, 7, 11] {
            areas[0].copy_within(ahead..ahead + 4, at(16, y));
        }
    }

    #[inline(always)]
    pub(super) fn leave(&mut self, column: usize, areas: &mut Areas) {
        for (i, n) in SIDES.into_iter().enumerate() {
            let area = &mut areas[i];
            // This is about to be replaced in `above`.
            self.corners[i] = area[at(n - 1, 0) - STRIDE];
            self.above[i][column * n + 1..][..n].copy_from_slice(&area[at(0, n - 1)..][..n]);
            for y in 0..n {
                area[at(0, y) - 1] = area[at(n - 1, y)];
            }
        }
    }

    pub(super) fn end_row(&mut self) {
        for (above, n) in self.above.iter_mut().zip(SIDES) {
            let end = self.columns * n;
            let last = above[end];
            above[end + 1..].fill(last);
        }
    }
}
