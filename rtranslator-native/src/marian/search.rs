//! `BeamSearch::search` specialised to beam size 1 (the configuration
//! RTranslator uses), including batch purging, the max-length rule that
//! stops the whole batch, UNK suppression and `std::partial_sort`
//! tie-breaking.

use super::model::{Model, OutputLayer};

pub struct SearchOptions {
    pub max_length_factor: f32,
    pub allow_unk: bool,
}

/// Translates one batch. `tokens[i]` are source ids including EOS.
/// Returns the output ids of each sentence (ending in EOS unless the
/// length limit was hit).
pub fn search(model: &Model, tokens: &[Vec<u32>], output: &OutputLayer, eos: u32, unk: Option<u32>, opts: &SearchOptions) -> Vec<Vec<u32>> {
    let batch = tokens.len();
    let enc = model.encode(tokens);
    let width = enc.width;
    let empty: Vec<bool> = tokens.iter().map(|t| t.first() == Some(&eos)).collect();
    let n = output.indices.len();
    let unk_col: Option<usize> = match unk {
        Some(u) if !opts.allow_unk => output.indices.binary_search(&u).ok(),
        _ => None,
    };

    let mut state = model.start_state(batch);
    let mut active: Vec<usize> = (0..batch).collect();
    let mut prev: Vec<Option<u32>> = vec![None; batch];
    let mut prev_score: Vec<f32> = vec![0.0; batch];
    let mut words: Vec<Vec<u32>> = vec![Vec::new(); batch];
    let mut history_size = vec![1usize; batch];
    let max_len = opts.max_length_factor * width as f32;

    for t in 0.. {
        if active.is_empty() {
            break;
        }
        let rows = active.clone();
        let prev_rows: Vec<Option<u32>> = rows.iter().map(|&o| prev[o]).collect();
        let mut scores = model.step(&enc, &mut state, &rows, &prev_rows, t, output);
        // expandedPathScores = prevPathScores + 1.0 * logProbs
        for (r, &orig) in rows.iter().enumerate() {
            let p = if t == 0 { 0.0 } else { prev_score[orig] };
            for v in &mut scores[r * n..(r + 1) * n] {
                *v = p + 1.0f32 * *v;
            }
            if let Some(c) = unk_col {
                scores[r * n + c] = f32::MIN;
            }
        }
        // getNBestList: one std::iota'd index vector, reused across rows.
        let mut idxs: Vec<usize> = (0..n).collect();
        let mut keep = Vec::new();
        let mut next_active = Vec::new();
        let mut max_length_reached = false;
        for (r, &orig) in rows.iter().enumerate() {
            let s = &scores[r * n..(r + 1) * n];
            for i in 1..n {
                if s[idxs[i]] > s[idxs[0]] {
                    idxs.swap(0, i);
                }
            }
            let (word, score) = if empty[orig] { (eos, 0.0) } else { (output.indices[idxs[0]], s[idxs[0]]) };
            words[orig].push(word);
            prev[orig] = Some(word);
            prev_score[orig] = score;
            let finished = word == eos;
            if (history_size[orig] as f32) >= max_len {
                max_length_reached = true;
            }
            history_size[orig] += 1;
            if !finished {
                keep.push(r);
                next_active.push(orig);
            }
        }
        if max_length_reached {
            break;
        }
        if keep.len() != rows.len() {
            state.select(&keep, model.dim);
        }
        active = next_active;
    }
    words
}
