use std::io::{self, BufRead, Read, Seek, SeekFrom};

const CAPACITY: usize = 64 * 1024;

/// A buffered reader that keeps its buffer when seeking inside it.
///
/// The JPEG decoder makes many short seeks. `BufReader` drops its buffer on
/// each one and reads the same data from the file again.
pub(crate) struct SeekBuffer<R> {
    inner: R,
    buffer: Box<[u8]>,
    pos: usize,
    filled: usize,
    /// Offset in `inner` just after the buffered bytes.
    inner_pos: u64,
}

impl<R: Read + Seek> SeekBuffer<R> {
    /// `inner` must be at its start.
    pub(crate) fn new(inner: R) -> Self {
        Self {
            inner,
            buffer: vec![0; CAPACITY].into(),
            pos: 0,
            filled: 0,
            inner_pos: 0,
        }
    }
}

impl<R: Read> BufRead for SeekBuffer<R> {
    fn fill_buf(&mut self) -> io::Result<&[u8]> {
        if self.pos == self.filled {
            // Empty the buffer first so a failed read leaves a valid state.
            self.pos = 0;
            self.filled = 0;
            self.filled = self.inner.read(&mut self.buffer)?;
            self.inner_pos += self.filled as u64;
        }
        Ok(&self.buffer[self.pos..self.filled])
    }

    fn consume(&mut self, n: usize) {
        self.pos = (self.pos + n).min(self.filled);
    }
}

impl<R: Read> Read for SeekBuffer<R> {
    fn read(&mut self, out: &mut [u8]) -> io::Result<usize> {
        let n = self.fill_buf()?.read(out)?;
        self.consume(n);
        Ok(n)
    }
}

impl<R: Read + Seek> Seek for SeekBuffer<R> {
    fn seek(&mut self, to: SeekFrom) -> io::Result<u64> {
        let start = self.inner_pos - self.filled as u64;
        let target = match to {
            SeekFrom::Start(n) => Some(n),
            SeekFrom::Current(n) => Some(
                (start + self.pos as u64)
                    .checked_add_signed(n)
                    .ok_or_else(|| io::Error::from(io::ErrorKind::InvalidInput))?,
            ),
            SeekFrom::End(_) => None,
        };
        if let Some(target) = target {
            if (start..=self.inner_pos).contains(&target) {
                self.pos = (target - start) as usize;
                return Ok(target);
            }
        }
        let new = self.inner.seek(target.map_or(to, SeekFrom::Start))?;
        self.pos = 0;
        self.filled = 0;
        self.inner_pos = new;
        Ok(new)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    #[test]
    fn behaves_like_a_cursor() {
        let data: Vec<u8> = (0..CAPACITY * 3 + 17)
            .map(|i| (i * 31 % 251) as u8)
            .collect();
        let len = data.len() as u64;
        let mut a = SeekBuffer::new(Cursor::new(&data));
        let mut b = Cursor::new(&data);
        let mut x = 1u64;
        for _ in 0..20_000 {
            x = x
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let r = x >> 33;
            let to = match r % 8 {
                0 => SeekFrom::Start(r % (len + 10)),
                1 => SeekFrom::End(-((r % len) as i64)),
                2..=4 => SeekFrom::Current((r % 200) as i64 - 100),
                _ => SeekFrom::Current(0),
            };
            assert_eq!(a.seek(to).ok(), b.seek(to).ok());
            let (mut p, mut q) = (vec![0; (r % 700) as usize], vec![0; (r % 700) as usize]);
            let ok = b.read_exact(&mut q).is_ok();
            assert_eq!(a.read_exact(&mut p).is_ok(), ok);
            // A failed read_exact leaves the data and position unspecified.
            if ok {
                assert_eq!(p, q);
            }
            let end = b.position().min(len);
            a.seek(SeekFrom::Start(end)).unwrap();
            b.set_position(end);
        }
    }
}
