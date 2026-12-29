//! Multilingual stopword-filtered lexical relevance scorer, corpus-IDF weighting,
//! morphological stem matcher, and sentence-snapped query excerptor for Memoweft 3.2.

use std::collections::HashSet;

pub(crate) use crate::excerpt::{date_prefix, extract_query_excerpt};

const EN_STOPWORDS: &[&str] = &[
    "the", "and", "for", "was", "were", "did", "does", "done", "what", "when", "where", "who",
    "whom", "whose", "which", "how", "why", "with", "from", "that", "this", "these", "those",
    "have", "has", "had", "are", "you", "your", "yours", "her", "hers", "his", "him", "she",
    "they", "them", "their", "our", "ours", "about", "into", "onto", "will", "would", "could",
    "should", "can", "may", "might", "been", "being", "not", "but", "out", "all", "any", "some",
    "there", "here", "then", "than", "also", "just", "very", "more", "most", "much", "many",
    "going", "went", "come", "came", "said", "told", "asked", "know", "think", "want", "need",
    "like", "good", "great", "nice", "really", "actually", "previous", "before", "after", "remind",
    "remember", "mentioned", "talked", "chat", "conversation", "recent", "recently", "different",
    "types", "type", "kinds", "kind", "total", "currently", "including", "often", "usually",
    "times", "time", "still", "already", "since", "start", "started", "around", "things", "thing",
];

fn is_cjk(c: char) -> bool {
    matches!(c as u32, 0x4E00..=0x9FFF | 0x3400..=0x4DBF | 0xF900..=0xFAFF)
}

fn is_cjk_stop(c: char) -> bool {
    matches!(
        c,
        '的' | '了' | '吗' | '呢' | '啊' | '吧' | '呀' | '在' | '是' | '有' | '和' | '与' | '及'
            | '我' | '你' | '他' | '她' | '它' | '们' | '这' | '那' | '就' | '都' | '也' | '还'
            | '把' | '被' | '给' | '对' | '于' | '从' | '到' | '去' | '来' | '做' | '说' | '问'
            | '什' | '么' | '怎' | '样' | '哪' | '里' | '个' | '些' | '一' | '不' | '很' | '太'
    )
}

/// Deterministic O(1) English morphological stemmer (min 4-char stem) shared across
/// relevance scoring, corpus-IDF profiling, excerpt anchoring, and MMR novelty checks.
pub(crate) fn latin_stem(word: &str) -> &str {
    let len = word.len();
    if len >= 7 && word.ends_with("ies") {
        return &word[..len - 3];
    }
    if len >= 7 && word.ends_with("ing") {
        return &word[..len - 3];
    }
    if len >= 6
        && (word.ends_with("ches")
            || word.ends_with("shes")
            || word.ends_with("xes")
            || word.ends_with("zes")
            || word.ends_with("sses"))
    {
        return &word[..len - 2];
    }
    if len >= 6 && word.ends_with("ed") {
        return &word[..len - 2];
    }
    if len >= 5 && word.ends_with('s') && !word.ends_with("ss") && !word.ends_with("us") {
        return &word[..len - 1];
    }
    if len >= 6 && word.ends_with('y') {
        return &word[..len - 1];
    }
    word
}

/// Extract meaningful query terms (stopword-filtered ASCII/Latin words + CJK content bigrams).
pub(crate) fn extract_query_terms(q_lower: &str) -> (Vec<String>, Vec<String>) {
    let mut latin_terms = Vec::new();
    let mut latin_seen = HashSet::new();
    let mut cur_latin = String::new();
    let mut cjk_runs: Vec<Vec<char>> = Vec::new();
    let mut cur_cjk: Vec<char> = Vec::new();

    let flush_latin = |cur: &mut String, out: &mut Vec<String>, seen: &mut HashSet<String>| {
        if !cur.is_empty() {
            let tok = std::mem::take(cur);
            let clean = tok.trim_matches(|c| c == '-' || c == '_');
            if clean.len() >= 2
                && !EN_STOPWORDS.contains(&clean)
                && seen.insert(clean.to_string())
            {
                out.push(clean.to_string());
            }
        }
    };

    for ch in q_lower.chars() {
        if ch.is_ascii_alphanumeric() || ch == '_' || ch == '-' {
            cur_latin.push(ch);
            if !cur_cjk.is_empty() {
                cjk_runs.push(std::mem::take(&mut cur_cjk));
            }
        } else if is_cjk(ch) {
            flush_latin(&mut cur_latin, &mut latin_terms, &mut latin_seen);
            if !is_cjk_stop(ch) {
                cur_cjk.push(ch);
            } else if !cur_cjk.is_empty() {
                cjk_runs.push(std::mem::take(&mut cur_cjk));
            }
        } else {
            flush_latin(&mut cur_latin, &mut latin_terms, &mut latin_seen);
            if !cur_cjk.is_empty() {
                cjk_runs.push(std::mem::take(&mut cur_cjk));
            }
        }
    }
    flush_latin(&mut cur_latin, &mut latin_terms, &mut latin_seen);
    if !cur_cjk.is_empty() {
        cjk_runs.push(cur_cjk);
    }

    let mut cjk_terms = Vec::new();
    let mut cjk_seen = HashSet::new();
    for run in cjk_runs {
        if run.len() >= 2 {
            for win in run.windows(2) {
                let s: String = win.iter().collect();
                if cjk_seen.insert(s.clone()) {
                    cjk_terms.push(s);
                }
            }
            if run.len() >= 3 {
                let full: String = run.iter().take(6).collect();
                if cjk_seen.insert(full.clone()) {
                    cjk_terms.push(full);
                }
            }
        }
    }
    (latin_terms, cjk_terms)
}

/// Corpus-relative IDF profile for a query across candidate records (BM25-style specificity,
/// zero hardcoded domain wordlists). Neutral `1.0` when candidate count `< 6`.
pub(crate) struct QueryIdfProfile {
    q_trimmed: String,
    latin: Vec<(String, String, f64)>,
    cjk: Vec<(String, f64)>,
}

impl QueryIdfProfile {
    pub(crate) fn from_corpus<'a, I>(query_lower: &str, docs_lower: I) -> Self
    where
        I: IntoIterator<Item = &'a str>,
    {
        let q = query_lower.trim().to_string();
        let (latin_raw, cjk_raw) = extract_query_terms(&q);
        let docs: Vec<&str> = docs_lower.into_iter().collect();
        let n = docs.len();
        if n < 6 || (latin_raw.len() + cjk_raw.len() <= 1) {
            let latin = latin_raw
                .into_iter()
                .map(|t| {
                    let st = latin_stem(&t).to_string();
                    (t, st, 1.0)
                })
                .collect();
            let cjk = cjk_raw.into_iter().map(|t| (t, 1.0)).collect();
            return Self { q_trimmed: q, latin, cjk };
        }

        let nf = n as f64;
        let mut raw_latin_idf: Vec<(String, String, f64)> = latin_raw
            .into_iter()
            .map(|t| {
                let st = latin_stem(&t).to_string();
                let probe = if st.len() >= 4 { st.as_str() } else { t.as_str() };
                let df = docs.iter().filter(|d| d.contains(probe)).count() as f64;
                let idf = ((nf + 1.0) / (df + 1.0)).ln() + 0.6;
                (t, st, idf)
            })
            .collect();
        let mut raw_cjk_idf: Vec<(String, f64)> = cjk_raw
            .into_iter()
            .map(|t| {
                let df = docs.iter().filter(|d| d.contains(t.as_str())).count() as f64;
                let idf = ((nf + 1.0) / (df + 1.0)).ln() + 0.6;
                (t, idf)
            })
            .collect();

        let sum: f64 = raw_latin_idf.iter().map(|x| x.2).sum::<f64>()
            + raw_cjk_idf.iter().map(|x| x.1).sum::<f64>();
        let cnt = (raw_latin_idf.len() + raw_cjk_idf.len()) as f64;
        let mean = (sum / cnt).max(0.25);
        for item in &mut raw_latin_idf {
            item.2 = (item.2 / mean).clamp(0.42, 1.85);
        }
        for item in &mut raw_cjk_idf {
            item.1 = (item.1 / mean).clamp(0.42, 1.85);
        }
        Self {
            q_trimmed: q,
            latin: raw_latin_idf,
            cjk: raw_cjk_idf,
        }
    }

    pub(crate) fn score(&self, hay_lower: &str) -> f64 {
        score_with_weighted_terms(hay_lower, &self.q_trimmed, &self.latin, &self.cjk)
    }
}

fn contains_word_or_stem(
    hay_words: &HashSet<&str>,
    hay_stems: &HashSet<&str>,
    hay: &str,
    term: &str,
    term_stem: &str,
) -> f64 {
    if hay_words.contains(term) {
        return if term.len() >= 6 { 10.0 } else if term.len() >= 4 { 7.5 } else { 5.5 };
    }
    if term_stem.len() >= 4 && (hay_stems.contains(term_stem) || hay_words.contains(term_stem)) {
        return if term_stem.len() >= 6 { 8.5 } else { 6.5 };
    }
    if term.len() >= 4 {
        let prefix = &term[..term.len().saturating_sub(1).max(4)];
        if hay_words.iter().any(|w| w.starts_with(prefix) || (w.len() >= 4 && term.starts_with(*w))) {
            return 4.5;
        }
        if term_stem.len() >= 5 && hay.contains(term_stem) {
            return 4.0;
        }
    }
    0.0
}

fn score_with_weighted_terms(
    hay_lower: &str,
    q: &str,
    latin_terms: &[(String, String, f64)],
    cjk_terms: &[(String, f64)],
) -> f64 {
    if q.is_empty() || hay_lower.is_empty() {
        return 0.0;
    }
    let mut score = 0.0;
    if q.chars().count() >= 3 && hay_lower.contains(q) {
        score += 14.0;
    }
    if !latin_terms.is_empty() {
        let hay_words: HashSet<&str> = hay_lower
            .split(|c: char| !c.is_ascii_alphanumeric() && c != '_' && c != '-')
            .filter(|w| w.len() >= 2)
            .collect();
        let hay_stems: HashSet<&str> = hay_words.iter().map(|w| latin_stem(w)).collect();
        let mut matched_cnt = 0usize;
        let mut matched_idf_sum = 0.0_f64;
        for (term, stem, idf_w) in latin_terms {
            let s = contains_word_or_stem(&hay_words, &hay_stems, hay_lower, term, stem);
            if s > 0.0 {
                score += s * idf_w;
                matched_cnt += 1;
                matched_idf_sum += *idf_w;
            }
        }
        if latin_terms.len() >= 2 && matched_cnt >= 2 {
            score += matched_idf_sum * 3.0;
        }
    }
    if !cjk_terms.is_empty() {
        let mut matched_cjk = 0usize;
        let mut matched_idf_sum = 0.0_f64;
        for (term, idf_w) in cjk_terms {
            if hay_lower.contains(term.as_str()) {
                let base = if term.chars().count() >= 3 { 6.0 } else { 3.8 };
                score += base * idf_w;
                matched_cjk += 1;
                matched_idf_sum += *idf_w;
            }
        }
        if matched_cjk >= 2 {
            score += matched_idf_sum * 1.5;
        }
    }
    score
}

/// Token-aware multilingual lexical relevance score (zero 2-char Latin bigram noise).
pub(crate) fn lexical_relevance(hay_lower: &str, q_lower: &str) -> f64 {
    let q = q_lower.trim();
    if q.is_empty() || hay_lower.is_empty() {
        return 0.0;
    }
    let (latin_raw, cjk_raw) = extract_query_terms(q);
    let latin: Vec<(String, String, f64)> = latin_raw
        .into_iter()
        .map(|t| {
            let st = latin_stem(&t).to_string();
            (t, st, 1.0)
        })
        .collect();
    let cjk: Vec<(String, f64)> = cjk_raw.into_iter().map(|t| (t, 1.0)).collect();
    score_with_weighted_terms(hay_lower, q, &latin, &cjk)
}

/// Content-token Jaccard overlap in `[0.0, 1.0]` for MMR near-duplicate suppression.
pub(crate) fn content_overlap_ratio(a: &str, b: &str) -> f64 {
    let (la, ca) = extract_query_terms(&a.to_lowercase());
    let (lb, cb) = extract_query_terms(&b.to_lowercase());
    let set_a: HashSet<String> = la
        .into_iter()
        .map(|w| latin_stem(&w).to_string())
        .chain(ca)
        .collect();
    let set_b: HashSet<String> = lb
        .into_iter()
        .map(|w| latin_stem(&w).to_string())
        .chain(cb)
        .collect();
    if set_a.is_empty() || set_b.is_empty() {
        return 0.0;
    }
    let inter = set_a.intersection(&set_b).count() as f64;
    let union = set_a.union(&set_b).count() as f64;
    if union <= 0.0 { 0.0 } else { inter / union }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{MemoryService, ModelTier, RecordEpisodeInput, RecordEvidenceInput, UpsertCognitionInput};
    use weft_storage::WeftDb;

    #[test]
    fn multi_term_window_centers_on_dense_rare_matches_and_plural_stems() {
        let passage = format!(
            "Welcome to Orlando dessert guide! Item 1: Toothsome Chocolate Emporium offers desserts and cookies. {} Item 4: The Sugar Factory at Icon Park is famous for giant milkshakes and colorful goblets.",
            "Other fun downtown activities and theme park walks around central Florida. ".repeat(8)
        );
        let ex = extract_query_excerpt(&passage, "unique dessert shop with giant milkshakes in Orlando", 160);
        assert!(ex.contains("Sugar Factory") && ex.contains("giant milkshakes"), "got: {ex}");

        // Plural query ("festivals") MUST anchor on singular occurrence ("Seattle International Film Festival")
        let film_turn = format!(
            "{} By the way, I got to discuss the unique narrative structure with the director at a Q&A session after the screening at the Seattle International Film Festival, which was really enlightening!",
            "I'd like to know more about the cinematography and lighting techniques used by independent directors to convey mood and atmosphere. ".repeat(3)
        );
        let film_ex = extract_query_excerpt(&film_turn, "How many movie festivals that I attended?", 280);
        assert!(film_ex.contains("Seattle International Film Festival"), "plural stem must anchor excerpt, got: {film_ex}");

        // Sentence-boundary snapping MUST never slice "Dr. Smith every week." into "Dr. S…"
        let dr_turn = format!(
            "{} And by the way, speaking of boundaries, I see Dr. Smith every week, and she's been helping me work on this stuff.",
            "Setting healthy personal boundaries with family members takes consistent communication and patience over many months.".repeat(2)
        );
        let dr_ex = extract_query_excerpt(&dr_turn, "How often do I see my therapist, Dr. Smith?", 280);
        assert!(dr_ex.contains("Dr. Smith every week"), "must not slice predicate mid-word, got: {dr_ex}");
    }

    #[test]
    fn older_relevant_cognition_outranks_newer_unrelated_noise() {
        let db = WeftDb::open_in_memory().unwrap();
        let svc = MemoryService::new(db);
        let owner = "owner-rank-order";
        let ev_old = svc.record_world_evidence(owner, RecordEvidenceInput {
            source_kind: "chat".into(), raw_content: "Caroline attended an LGBTQ support group on May 7, 2023.".into(),
            occurred_at: Some("2023-05-08T12:00:00Z".into()), ..Default::default()
        }).unwrap();
        let _ = svc.upsert_world_cognition(owner, UpsertCognitionInput {
            content: "Caroline attended an LGBTQ support group yesterday".into(),
            valid_at: Some("2023-05-08T12:00:00Z".into()), evidence_ids: vec![ev_old.id], ..Default::default()
        }).unwrap();
        for i in 0..12 {
            let ev = svc.record_world_evidence(owner, RecordEvidenceInput {
                source_kind: "chat".into(), raw_content: format!("Caroline values being herself and living honestly in session {i}."),
                occurred_at: Some(format!("2023-06-{:02}T12:00:00Z", 10 + i)), ..Default::default()
            }).unwrap();
            let _ = svc.upsert_world_cognition(owner, UpsertCognitionInput {
                content: format!("Caroline finds living honestly freeing in session {i}"),
                valid_at: Some(format!("2023-06-{:02}T12:00:00Z", 10 + i)), evidence_ids: vec![ev.id], ..Default::default()
            }).unwrap();
        }
        let lines = svc.recall_prompt_lines_with_tier(owner, "When did Caroline go to the LGBTQ support group?", 12, ModelTier::Local).unwrap();
        assert!(lines.first().is_some_and(|l| l.contains("LGBTQ") && l.contains("2023-05-08")), "got: {:?}", lines);
    }

    #[test]
    fn assistant_long_reply_excerpt_and_adjacent_turn_survive_recall() {
        let db = WeftDb::open_in_memory().unwrap();
        let svc = MemoryService::new(db);
        let owner = "owner-asst-adj";
        let long_reply = format!(
            "{} For a fun family dessert in Orlando, check out The Sugar Factory at Icon Park which is famous for giant milkshakes and candy goblets.",
            "Here are several great options around International Drive and downtown Orlando for dinner and evening walks. ".repeat(10)
        );
        svc.record_episode(owner, RecordEpisodeInput {
            session_id: "s-orl".into(),
            user_text: "Can you recommend any fun dessert shops in Orlando for my family?".into(),
            assistant_text: Some(long_reply),
            occurred_at: Some("2023-05-21T12:00:00Z".into()),
            ..Default::default()
        }).unwrap();
        let lines = svc.recall_prompt_lines_with_tier(owner, "Remind me of that dessert shop with giant milkshakes in Orlando?", 12, ModelTier::Local).unwrap();
        assert!(lines.iter().any(|l| l.contains("Sugar Factory") && l.contains("2023-05-21")), "got: {:?}", lines);

        svc.record_world_evidence(owner, RecordEvidenceInput {
            source_kind: "chat".into(), session_id: Some("s-target".into()),
            raw_content: "I love using Target's Cartwheel savings app when shopping.".into(),
            occurred_at: Some("2023-05-29T10:00:00Z".into()), ..Default::default()
        }).unwrap();
        svc.record_world_evidence(owner, RecordEvidenceInput {
            source_kind: "chat".into(), session_id: Some("s-target".into()),
            raw_content: "I actually redeemed a $5 coupon on coffee creamer last Sunday from my email inbox.".into(),
            occurred_at: Some("2023-05-29T10:02:00Z".into()), ..Default::default()
        }).unwrap();
        let lines2 = svc.recall_prompt_lines_with_tier(owner, "Where did I redeem a $5 coupon on coffee creamer?", 12, ModelTier::Local).unwrap();
        assert!(lines2.iter().any(|l| l.contains("Target")), "adjacent same-session context MUST be pulled in, got: {:?}", lines2);
    }
}
