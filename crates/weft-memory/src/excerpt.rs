//! Query-centered, stem-aware, sentence-snapped UTF-8 excerptor for Memoweft 3.2.
//! Preserves short conversational turns whole within a compact boundary slack and never
//! slices predicates mid-word (e.g. `"I see Dr. Smith every week."`).

use std::collections::{HashMap, HashSet};

use crate::lexical::{extract_query_terms, latin_stem};

fn is_sentence_end(c: char) -> bool {
    matches!(c, '.' | '!' | '?' | '\n' | ';' | '。' | '！' | '？' | '；')
}

fn snap_window_to_clean_boundaries(
    chars: &[char],
    raw_start: usize,
    raw_end: usize,
    slack: usize,
) -> (usize, usize) {
    let total = chars.len();
    let mut start = raw_start;
    if start > 0 {
        let min_s = start.saturating_sub(slack / 2);
        let mut cur = start;
        while cur > min_s && !chars[cur - 1].is_whitespace() && !is_sentence_end(chars[cur - 1]) {
            cur -= 1;
        }
        if cur > min_s || cur == 0 {
            start = cur;
        }
    }
    while start < raw_end && chars[start].is_whitespace() {
        start += 1;
    }

    let mut end = raw_end.min(total);
    if end < total {
        let max_e = (end + slack).min(total);
        if max_e == total {
            end = total;
        } else {
            let mut sent_pos = None;
            for (idx, &ch) in chars.iter().enumerate().take(max_e).skip(end) {
                if is_sentence_end(ch) {
                    sent_pos = Some(idx + 1);
                    break;
                }
            }
            if let Some(sp) = sent_pos {
                end = sp;
            } else {
                let mut cur = end;
                while cur < max_e
                    && !chars[cur].is_whitespace()
                    && !matches!(chars[cur], ',' | '，' | '、')
                {
                    cur += 1;
                }
                end = cur;
            }
        }
    }
    (start, end)
}

/// Extract a query-centered, stem-aware, sentence-snapped UTF-8 excerpt.
pub(crate) fn extract_query_excerpt(text: &str, query: &str, max_chars: usize) -> String {
    let chars: Vec<char> = text.chars().collect();
    let slack = if max_chars >= 240 { 48 } else { (max_chars / 7).min(32) };
    if chars.len() <= max_chars + slack || max_chars < 24 {
        return text.to_string();
    }
    let q_low = query.trim().to_lowercase();
    let (latin, cjk) = extract_query_terms(&q_low);
    let mut probes: Vec<(String, Option<String>, f64)> = Vec::new();
    let mut seen_probe = HashSet::new();
    for t in latin {
        let orig_len = t.chars().count();
        let st = latin_stem(&t).to_string();
        let stem_opt = (st.len() >= 4 && st != t).then_some(st);
        let w = (orig_len.min(12) as f64).powf(1.25);
        if seen_probe.insert(t.clone()) {
            probes.push((t, stem_opt, w));
        }
    }
    for t in cjk {
        let w = (t.chars().count().min(12) as f64).powf(1.25);
        if seen_probe.insert(t.clone()) {
            probes.push((t, None, w));
        }
    }
    if probes.is_empty() {
        let (_, end) = snap_window_to_clean_boundaries(&chars, 0, max_chars, slack);
        let body: String = chars[..end].iter().collect();
        return if end < chars.len() { format!("{body}…") } else { body };
    }

    let low_str: String = text.to_lowercase();
    let mut byte_to_char: Vec<(usize, usize)> = Vec::with_capacity(chars.len());
    for (ci, (bi, _)) in low_str.char_indices().enumerate() {
        byte_to_char.push((bi, ci));
    }
    let to_char_idx = |b: usize| -> usize {
        byte_to_char.binary_search_by_key(&b, |p| p.0).unwrap_or_else(|i| i)
    };

    let mut hits: Vec<(usize, usize, f64)> = Vec::new();
    for (ti, (exact, stem_opt, base_w)) in probes.iter().enumerate() {
        let mut pos_list: Vec<usize> = Vec::new();
        let mut eff_w = *base_w;
        for (bp, _) in low_str.match_indices(exact.as_str()) {
            pos_list.push(to_char_idx(bp));
            if pos_list.len() >= 24 {
                break;
            }
        }
        // Only fall back to stem matching when the exact query term has no literal match
        if pos_list.is_empty() {
            if let Some(st) = stem_opt {
                for (bp, _) in low_str.match_indices(st.as_str()) {
                    pos_list.push(to_char_idx(bp));
                    if pos_list.len() >= 24 {
                        break;
                    }
                }
                eff_w *= 0.85;
            }
        }
        if pos_list.is_empty() {
            continue;
        }
        // Mild within-passage rarity discount so specific terms outrank repeated boilerplate
        let w = eff_w / (pos_list.len() as f64).powf(0.15);
        for cpos in pos_list {
            hits.push((cpos, ti, w));
            if hits.len() >= 160 {
                break;
            }
        }
    }
    if hits.is_empty() {
        for marker in ["by the way", "speaking of", "actually,", "顺便", "对了，", "另外，"] {
            if let Some(bp) = low_str.rfind(marker) {
                let anchor = to_char_idx(bp);
                let raw_start = anchor
                    .saturating_sub(max_chars / 4)
                    .min(chars.len().saturating_sub(max_chars));
                let raw_end = (raw_start + max_chars).min(chars.len());
                let (s, e) = snap_window_to_clean_boundaries(&chars, raw_start, raw_end, slack);
                let body: String = chars[s..e].iter().collect();
                return match (s > 0, e < chars.len()) {
                    (true, true) => format!("…{body}…"),
                    (true, false) => format!("…{body}"),
                    (false, true) => format!("{body}…"),
                    (false, false) => body,
                };
            }
        }
        let (_, end) = snap_window_to_clean_boundaries(&chars, 0, max_chars, slack);
        let body: String = chars[..end].iter().collect();
        return if end < chars.len() { format!("{body}…") } else { body };
    }
    hits.sort_by_key(|h| h.0);

    // Anchor each candidate window at `max_chars / 3` before the hit so 2/3 of the window follows
    // the matched keyword (preserving trailing values, counts, and list items like `Mummies (4)`).
    let mut best_start = 0usize;
    let mut best_score = -1.0_f64;
    let mut candidates: HashMap<usize, ()> = HashMap::new();
    for &(anchor, _, _) in &hits {
        let s1 = anchor
            .saturating_sub(max_chars / 3)
            .min(chars.len().saturating_sub(max_chars));
        candidates.insert(s1, ());
    }
    let mut cand_starts: Vec<usize> = candidates.into_keys().collect();
    cand_starts.sort_unstable();

    for w_start in cand_starts {
        let w_end = (w_start + max_chars).min(chars.len());
        let mut seen_t = HashSet::new();
        let mut sc = 0.0_f64;
        for &(pos, ti, w) in &hits {
            if pos >= w_start && pos < w_end {
                if seen_t.insert(ti) {
                    sc += w;
                } else {
                    sc += w * 0.15;
                }
            }
        }
        if sc > best_score {
            best_score = sc;
            best_start = w_start;
        }
    }

    let raw_end = (best_start + max_chars).min(chars.len());
    let raw_start = raw_end.saturating_sub(max_chars);
    let (start, end) = snap_window_to_clean_boundaries(&chars, raw_start, raw_end, slack);
    let body: String = chars[start..end].iter().collect();
    match (start > 0, end < chars.len()) {
        (true, true) => format!("…{body}…"),
        (true, false) => format!("…{body}"),
        (false, true) => format!("{body}…"),
        (false, false) => body,
    }
}

pub(crate) fn date_prefix(iso: Option<&str>) -> String {
    iso.map(|s| s.chars().take(10).collect::<String>())
        .filter(|s| s.len() >= 10 && s.as_bytes()[4] == b'-')
        .unwrap_or_default()
}

#[cfg(test)]
mod tests {
    use super::extract_query_excerpt;

    #[test]
    fn excerpt_keeps_trailing_parenthetical_counts_and_final_asides_intact() {
        let dungeon = format!(
            "{} Encounter 2: Inner Sanctum - Mummies (4) guard the obsidian sarcophagus, backed by two sand elementals. {}",
            "Intro corridor notes and ambient lighting details. ".repeat(14),
            "Treasure chest details and epilogue hooks. ".repeat(12),
        );
        let ex = extract_query_excerpt(
            &dungeon,
            "How many mummies will the party face in the temple?",
            480,
        );
        assert!(ex.contains("Mummies (4)"), "must not clip trailing count: {ex}");

        let therapy = "I have been reading a lot about healthy work boundaries lately and trying to apply them in team meetings without feeling guilty about saying no when projects pile up beyond my bandwidth. It has been challenging to stick to those habits during sprint deadlines. And by the way, speaking of boundaries, I see Dr. Smith every week, and she's been helping me work on this stuff.";
        let ex2 = extract_query_excerpt(therapy, "How often do I see Dr. Smith?", 300);
        assert!(
            ex2.contains("Dr. Smith every week"),
            "must preserve trailing personal aside predicate: {ex2}"
        );
    }
}
