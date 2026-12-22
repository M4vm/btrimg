use crate::{Error, Result};

/// Caps that protect against oversized or malicious images.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Limits {
    pub max_pixels: u64,
    pub max_memory: u64,
}

impl Default for Limits {
    fn default() -> Self {
        Self {
            max_pixels: 1 << 28,
            max_memory: 512 << 20,
        }
    }
}

/// Tracks memory against the limits. Every buffer that grows with the image
/// is claimed here before it is allocated.
#[derive(Clone)]
pub(crate) struct Budget {
    limits: Limits,
    used: u64,
}

impl Budget {
    pub(crate) fn new(limits: Limits) -> Self {
        Self { limits, used: 0 }
    }

    pub(crate) fn check_size(&self, width: usize, height: usize) -> Result<()> {
        if width == 0 || height == 0 {
            return Err(Error::Decode("image has a zero dimension".into()));
        }
        let max = self.limits.max_pixels;
        if (width as u64).saturating_mul(height as u64) > max {
            return Err(Error::LimitExceeded(format!(
                "{width}x{height} is over the limit of {max} pixels"
            )));
        }
        Ok(())
    }

    /// The same for a number of pixels in all, such as those of an animation.
    pub(crate) fn check_pixels(&self, pixels: u64) -> Result<()> {
        let max = self.limits.max_pixels;
        if pixels > max {
            return Err(Error::LimitExceeded(format!(
                "{pixels} pixels in all frames are over the limit of {max}"
            )));
        }
        Ok(())
    }

    /// Claims the product of `factors` bytes.
    pub(crate) fn claim(&mut self, factors: &[usize]) -> Result<()> {
        let bytes = factors
            .iter()
            .fold(1u64, |n, &f| n.saturating_mul(f as u64));
        self.used = self.used.saturating_add(bytes);
        if self.used > self.limits.max_memory {
            return Err(Error::LimitExceeded(format!(
                "needs at least {} bytes of memory, over the limit of {}",
                self.used, self.limits.max_memory
            )));
        }
        Ok(())
    }
}
