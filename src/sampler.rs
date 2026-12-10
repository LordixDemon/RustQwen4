use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use std::collections::HashMap;

#[derive(Debug, Clone)]
pub struct SamplingParams {
    pub temperature: f32,
    pub top_k: usize,
    pub top_p: f32,
    pub min_p: f32,
    pub presence_penalty: f32,
    pub seed: u64,
}

impl SamplingParams {
    pub fn greedy() -> Self {
        Self {
            temperature: 0.0,
            top_k: 1,
            top_p: 1.0,
            min_p: 0.0,
            presence_penalty: 0.0,
            seed: 42,
        }
    }

    pub fn qwen4_thinking() -> Self {
        Self {
            temperature: 1.0,
            top_k: 20,
            top_p: 0.95,
            min_p: 0.0,
            presence_penalty: 0.5,
            seed: 42,
        }
    }

    pub fn qwen4_non_thinking() -> Self {
        Self {
            temperature: 0.7,
            top_k: 20,
            top_p: 0.8,
            min_p: 0.0,
            presence_penalty: 1.5,
            seed: 42,
        }
    }
}

pub struct Sampler {
    params: SamplingParams,
    rng: StdRng,
    seen: HashMap<i32, usize>,
}

impl Sampler {
    pub fn new(params: SamplingParams) -> Self {
        let rng = StdRng::seed_from_u64(params.seed);
        Self {
            params,
            rng,
            seen: HashMap::new(),
        }
    }

    pub fn reset(&mut self) {
        self.seen.clear();
    }

    pub fn record(&mut self, tok: i32) {
        *self.seen.entry(tok).or_insert(0) += 1;
    }

    pub fn is_greedy(&self) -> bool {
        self.params.temperature <= 0.0 || self.params.top_k == 1
    }

    pub fn rand_unit(&mut self) -> f32 {
        self.rng.r#gen::<f32>()
    }

    /// Build normalized probability distribution from pre-extracted GPU Top-K `(token_id, logit)` pairs.
    /// Applies presence penalty (for `self.seen` plus optional speculative `extra_seen`), top_k, temperature, min_p, and top_p.
    pub fn distribution_from_candidates(
        &self,
        raw_cands: &[(i32, f32)],
        extra_seen: &[i32],
    ) -> Vec<(i32, f32)> {
        if raw_cands.is_empty() {
            return Vec::new();
        }
        let mut cands: Vec<(i32, f32)> = Vec::with_capacity(raw_cands.len());
        for &(id, mut l) in raw_cands {
            if id < 0 {
                continue;
            }
            if self.params.presence_penalty != 0.0
                && (self.seen.contains_key(&id) || extra_seen.contains(&id))
            {
                l -= self.params.presence_penalty;
            }
            cands.push((id, l));
        }
        if cands.is_empty() {
            return Vec::new();
        }
        cands.sort_by(|a, b| {
            b.1.partial_cmp(&a.1)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| a.0.cmp(&b.0))
        });

        if self.is_greedy() {
            return vec![(cands[0].0, 1.0)];
        }

        let k = if self.params.top_k == 0 {
            cands.len()
        } else {
            self.params.top_k.min(cands.len())
        };
        cands.truncate(k.max(1));

        let inv_t = 1.0f32 / self.params.temperature;
        let max_l = cands[0].1;
        let mut probs: Vec<(i32, f32)> = cands
            .into_iter()
            .map(|(id, l)| (id, ((l - max_l) * inv_t).exp()))
            .collect();
        let sum: f32 = probs.iter().map(|&(_, p)| p).sum();
        if sum > 0.0 {
            for (_, p) in &mut probs {
                *p /= sum;
            }
        }

        if self.params.min_p > 0.0 && !probs.is_empty() {
            let thr = probs[0].1 * self.params.min_p;
            probs.retain(|&(_, p)| p >= thr);
        }

        if self.params.top_p < 1.0 && probs.len() > 1 {
            let mut cum = 0.0f32;
            let mut keep = 0usize;
            for &(_, p) in &probs {
                cum += p;
                keep += 1;
                if cum >= self.params.top_p {
                    break;
                }
            }
            probs.truncate(keep.max(1));
        }

        let norm: f32 = probs.iter().map(|&(_, p)| p).sum();
        if norm > 0.0 {
            for (_, p) in &mut probs {
                *p /= norm;
            }
        }
        probs
    }

    pub fn sample_from_dist(&mut self, dist: &[(i32, f32)]) -> i32 {
        if dist.is_empty() {
            return 0;
        }
        let mut r: f32 = self.rng.r#gen::<f32>();
        let mut chosen = dist[0].0;
        for &(id, p) in dist {
            r -= p;
            if r <= 0.0 {
                chosen = id;
                break;
            }
        }
        chosen
    }

    /// Sample a token from GPU Top-K candidates and record it in `seen`.
    pub fn sample_topk(&mut self, raw_cands: &[(i32, f32)]) -> i32 {
        let dist = self.distribution_from_candidates(raw_cands, &[]);
        let chosen = self.sample_from_dist(&dist);
        self.record(chosen);
        chosen
    }

    /// Exact residual sampling `norm(max(0, p - q))` for Speculative Rejection Sampling (Leviathan et al.).
    pub fn sample_residual(&mut self, target_dist: &[(i32, f32)], draft_dist: &[(i32, f32)]) -> i32 {
        let mut res: Vec<(i32, f32)> = Vec::with_capacity(target_dist.len());
        let mut sum = 0.0f32;
        for &(id, p) in target_dist {
            let q = draft_dist
                .iter()
                .find(|&&(qid, _)| qid == id)
                .map(|&(_, qp)| qp)
                .unwrap_or(0.0);
            let diff = (p - q).max(0.0);
            if diff > 0.0 {
                res.push((id, diff));
                sum += diff;
            }
        }
        if sum > 1e-12 {
            for (_, v) in &mut res {
                *v /= sum;
            }
            self.sample_from_dist(&res)
        } else {
            self.sample_from_dist(target_dist)
        }
    }

    pub fn prob_of(dist: &[(i32, f32)], tok: i32) -> f32 {
        dist.iter()
            .find(|&&(id, _)| id == tok)
            .map(|&(_, p)| p)
            .unwrap_or(0.0)
    }
}
