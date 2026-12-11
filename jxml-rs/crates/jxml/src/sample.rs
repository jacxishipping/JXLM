//! Token sampling: greedy, temperature, top-k and top-p (nucleus).

use crate::model::softmax;

#[derive(Debug, Clone)]
pub struct SampleParams {
    pub temperature: f32,
    pub top_k: usize,
    pub top_p: f32,
}

impl Default for SampleParams {
    fn default() -> Self {
        Self {
            temperature: 0.8,
            top_k: 40,
            top_p: 0.9,
        }
    }
}

/// xorshift64*: tiny, deterministic and good enough for token sampling.
pub struct Rng(u64);

impl Rng {
    pub fn new(seed: u64) -> Self {
        Self(seed.wrapping_mul(0x9E3779B97F4A7C15) | 1)
    }

    pub fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545F4914F6CDD1D)
    }

    /// Uniform in [0, 1).
    pub fn next_f32(&mut self) -> f32 {
        ((self.next_u64() >> 40) as f32) / (1u64 << 24) as f32
    }
}

pub fn sample(logits: &[f32], params: &SampleParams, rng: &mut Rng) -> u32 {
    if logits.is_empty() {
        return 0;
    }
    if params.temperature <= 0.0 {
        let mut best = 0;
        for i in 1..logits.len() {
            if logits[i] > logits[best] {
                best = i;
            }
        }
        return best as u32;
    }

    let mut idx: Vec<usize> = (0..logits.len()).collect();
    idx.sort_unstable_by(|&a, &b| logits[b].total_cmp(&logits[a]));
    if params.top_k > 0 {
        idx.truncate(params.top_k.min(idx.len()));
    }

    let mut probs: Vec<f32> = idx
        .iter()
        .map(|&i| logits[i] / params.temperature)
        .collect();
    softmax(&mut probs);

    if params.top_p < 1.0 {
        let mut cum = 0.0;
        let mut keep = probs.len();
        for (i, &p) in probs.iter().enumerate() {
            cum += p;
            if cum >= params.top_p {
                keep = i + 1;
                break;
            }
        }
        probs.truncate(keep);
        idx.truncate(keep);
    }

    let sum: f32 = probs.iter().sum();
    let mut r = rng.next_f32() * sum;
    for (i, &p) in probs.iter().enumerate() {
        r -= p;
        if r <= 0.0 {
            return idx[i] as u32;
        }
    }
    *idx.last().unwrap() as u32
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn greedy_picks_argmax() {
        let mut rng = Rng::new(1);
        let p = SampleParams {
            temperature: 0.0,
            ..Default::default()
        };
        assert_eq!(sample(&[0.1, 0.7, 0.2], &p, &mut rng), 1);
    }

    #[test]
    fn top_k_one_is_argmax() {
        let mut rng = Rng::new(1);
        let p = SampleParams {
            temperature: 1.0,
            top_k: 1,
            top_p: 1.0,
        };
        for _ in 0..10 {
            assert_eq!(sample(&[0.1, 0.7, 0.2], &p, &mut rng), 1);
        }
    }

    #[test]
    fn only_mass_above_top_p_is_sampled() {
        let mut rng = Rng::new(7);
        let p = SampleParams {
            temperature: 1.0,
            top_k: 0,
            top_p: 0.5,
        };
        let logits = [10.0, 0.0, 0.0, 0.0];
        for _ in 0..50 {
            assert_eq!(sample(&logits, &p, &mut rng), 0);
        }
    }

    #[test]
    fn rng_is_uniform_enough() {
        let mut rng = Rng::new(42);
        let mut buckets = [0usize; 4];
        for _ in 0..10_000 {
            let v = rng.next_f32();
            assert!((0.0..1.0).contains(&v));
            buckets[(v * 4.0) as usize] += 1;
        }
        for b in buckets {
            assert!(b > 2000 && b < 3000, "unbalanced buckets: {buckets:?}");
        }
    }
}
