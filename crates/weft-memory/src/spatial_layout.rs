//! Semantic-Gravity 3D Spatial Layout Engine (`M-Weft 3.0`).
//!
//! Computes and caches real 3D coordinates `(x, y, z)` plus lifecycle trajectory waypoints
//! (`birth_x..z`, `peak_x..z`) in SQLite `memory_spatial_layout`:
//! - Preserves the user-approved asymmetric full-XYZ deep-space cosmos macro realms (`?v=u24`).
//! - Radial distance to center `"我"` `(0, 0, 0)` is driven by real epistemic owner, self-anchor,
//!   pinned status, cognitive maturity, Ebbinghaus strength, and recall frequency.
//! - Star-to-star 3D proximity is driven by real semantic vector projection (ONNX `semantic_vectors`
//!   with 256-dim `memory_vectors` fallback) + topic coherence + damped spring relaxation over
//!   `memory_associations` edges (including `evolution`, `self_anchor`, and Hebbian `co_recall`).

use crate::vectors::embed_text_256;
use rusqlite::{params, Connection};
use std::collections::HashMap;

pub const LAYOUT_ALGO_VERSION: i64 = 4;
pub const COORD_SCALE: f32 = 200.0;
const FORCE_RELAX_MAX_STARS: usize = 2_400;

#[derive(Debug, Clone, Copy)]
pub struct StarLayoutInput<'a> {
    pub kind: &'a str,
    pub id: &'a str,
    pub domain: &'a str,
    pub topic_key: &'a str,
    pub text: &'a str,
    pub epistemic_owner: u8, // 0=user, 1=shared, 2=agent, 3=world
    pub maturity: u8,        // 0=historical, 1=tentative, 2=observed, 3=established
    pub strength: f32,       // 0.0..1.0
    pub recall_count: u16,
    pub pinned: bool,
    pub self_anchored: bool,
    pub is_historical: bool,
}

#[derive(Debug, Clone, Copy, Default)]
pub struct StarCoord3D {
    pub x: f32,
    pub y: f32,
    pub z: f32,
}

impl StarCoord3D {
    pub fn quantized(self) -> (i16, i16, i16) {
        let q = |v: f32| -> i16 {
            (v * COORD_SCALE).round().clamp(i16::MIN as f32 + 1.0, i16::MAX as f32 - 1.0) as i16
        };
        (q(self.x), q(self.y), q(self.z))
    }

    pub fn dist(self, other: Self) -> f32 {
        let dx = self.x - other.x;
        let dy = self.y - other.y;
        let dz = self.z - other.z;
        (dx * dx + dy * dy + dz * dz).sqrt()
    }
}

/// Macro 3D realm anchors matching the approved asymmetric volumetric cosmos (`?v=u24`),
/// extended cleanly for dual-subject cognition (`世界观与洞察`) and world knowledge (`认知的世界`).
fn realm_anchor(domain: &str, epistemic_owner: u8) -> ([f32; 3], [f32; 3]) {
    // Returns (center [x,y,z], spread [sx,sy,sz])
    match domain {
        "称呼与风格" => ([0.25, 0.45, 0.60], [1.45, 1.30, 1.40]),
        "工作与项目" => ([-2.85, 1.35, -1.25], [2.45, 2.10, 2.25]),
        "个人与生活" => ([-1.45, -0.55, 1.70], [2.10, 1.85, 2.00]),
        "生活与习惯" => ([2.95, -0.95, 1.35], [2.25, 1.85, 2.05]),
        "设备与网络" => ([3.35, 1.45, -1.55], [2.20, 1.90, 2.10]),
        "重要人物" => ([1.55, 1.05, 2.15], [1.75, 1.60, 1.80]),
        "健康与作息" => ([0.20, 2.85, -1.65], [1.95, 1.75, 1.85]),
        "共同经历" => ([-0.65, -3.25, 0.85], [3.10, 1.45, 2.15]),
        "世界观与洞察" => ([-0.35, 2.30, 1.75], [2.15, 1.75, 1.95]),
        "认知的世界" => ([2.55, 2.65, 1.85], [2.40, 1.95, 2.15]),
        _ => match epistemic_owner {
            1 => ([-0.65, -3.10, 0.80], [2.80, 1.50, 2.00]),
            2 => ([-0.35, 2.25, 1.70], [2.10, 1.70, 1.90]),
            3 => ([2.50, 2.60, 1.80], [2.35, 1.90, 2.10]),
            _ => ([-1.10, -0.40, 1.40], [2.20, 1.90, 2.00]),
        },
    }
}

fn mix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

fn fnv1a(s: &str, seed: u64) -> u64 {
    let mut h = 0xcbf29ce484222325u64 ^ mix64(seed);
    for b in s.as_bytes() {
        h ^= *b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    mix64(h)
}

fn hash_unit(s: &str, seed: u64) -> f32 {
    let h = fnv1a(s, seed);
    ((h >> 40) as f32) / 16_777_215.0
}

fn hash_signed(s: &str, seed: u64) -> f32 {
    hash_unit(s, seed) * 2.0 - 1.0
}

fn hash_gauss(s: &str, s1: u64, s2: u64) -> f32 {
    let u1 = hash_unit(s, s1).clamp(1e-5, 0.99999);
    let u2 = hash_unit(s, s2);
    ((-2.0 * u1.ln()).sqrt() * (std::f32::consts::TAU * u2).cos()).clamp(-3.2, 3.2)
}

/// Deterministic 3D projection of an arbitrary L2-normalized semantic vector onto 3 orthogonal
/// landmark directions so semantically similar stars land close together in 3D space!
fn project_vec_3d(vec: &[f32]) -> [f32; 3] {
    if vec.is_empty() {
        return [0.0, 0.0, 0.0];
    }
    let mut px = 0.0f32;
    let mut py = 0.0f32;
    let mut pz = 0.0f32;
    for (i, &v) in vec.iter().enumerate() {
        let fi = (i as f32) * 0.618_034 + 0.37;
        px += v * (fi * 1.73).sin();
        py += v * (fi * 2.91 + 1.1).cos();
        pz += v * (fi * 4.17 + 2.3).sin();
    }
    let scale = (vec.len() as f32).sqrt().max(1.0) * 0.38;
    [
        (px / scale).clamp(-1.35, 1.35),
        (py / scale).clamp(-1.35, 1.35),
        (pz / scale).clamp(-1.35, 1.35),
    ]
}

/// Gentle 3D organic curl-like warp so macro star clouds never look boxy or symmetrical.
fn organic_warp_3d(x: f32, y: f32, z: f32) -> (f32, f32, f32) {
    let wx = (y * 0.42 + z * 0.31).sin() * 0.42 + (z * 0.88 - x * 0.25).cos() * 0.18;
    let wy = (z * 0.46 - x * 0.33).sin() * 0.38 + (x * 0.79 + y * 0.29).cos() * 0.16;
    let wz = (x * 0.39 + y * 0.35).cos() * 0.44 + (y * 0.83 - z * 0.27).sin() * 0.18;
    (x + wx, y + wy, z + wz)
}

fn decode_vec_blob(blob: &[u8]) -> Option<Vec<f32>> {
    if blob.len() < 16 || blob.len() % 4 != 0 {
        return None;
    }
    Some(
        blob.chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect(),
    )
}

/// Compute initial semantic-gravity 3D coordinates for one star (before spring relaxation).
fn initial_star_position(
    s: &StarLayoutInput<'_>,
    onnx_vec: Option<&[f32]>,
    use_text_embed: bool,
    total_stars: usize,
) -> (StarCoord3D, StarCoord3D, StarCoord3D) {
    let (anchor, spread) = realm_anchor(s.domain, s.epistemic_owner);
    let is_dense = total_stars > 2_000;

    // 1. Real radial gravity toward center "我" (0,0,0)
    let mut radial_pull = 1.0f32;
    if s.self_anchored && !is_dense {
        radial_pull *= 0.42;
    } else if s.pinned {
        radial_pull *= 0.60;
    } else if s.is_historical || s.maturity == 0 {
        radial_pull *= 1.24;
    } else {
        let strength_term = 1.18 - s.strength.clamp(0.05, 1.0) * 0.36;
        let recall_term = 1.0 - ((1.0 + s.recall_count as f32).ln() * 0.06).min(0.20);
        let mat_term = match s.maturity {
            3 => 0.88, 2 => 0.96, 1 => 1.08, _ => 1.0,
        };
        let owner_term = match s.epistemic_owner {
            0 => 0.95, 1 => 1.02, 2 => 0.98, _ => 1.14,
        };
        let sa_term = if s.self_anchored { 0.80 } else { 1.0 };
        radial_pull = (strength_term * recall_term * mat_term * owner_term * sa_term).clamp(0.52, 1.44);
    }

    // 2. Semantic offset (ONNX neural vector > 256d concept vector > topic coherence)
    let sem_proj = if let Some(v) = onnx_vec {
        project_vec_3d(v)
    } else if use_text_embed && !s.text.is_empty() {
        let v256 = embed_text_256(s.text);
        project_vec_3d(&v256)
    } else {
        let tk = if s.topic_key.is_empty() { s.domain } else { s.topic_key };
        [
            hash_signed(tk, 0xA1) * 0.78,
            hash_signed(tk, 0xB2) * 0.78,
            hash_signed(tk, 0xC3) * 0.78,
        ]
    };

    // 3. Topic sub-cluster centroid + smooth Gaussian 3D scatter (zero grid striping at 100K!)
    let topic_key = if s.topic_key.is_empty() { s.domain } else { s.topic_key };
    let topic_cx = hash_signed(topic_key, 0x11) * spread[0] * 0.56;
    let topic_cy = hash_signed(topic_key, 0x22) * spread[1] * 0.56;
    let topic_cz = hash_signed(topic_key, 0x33) * spread[2] * 0.56;

    // 20% interstellar field sprinkle on large galaxies so realms melt naturally into deep space
    let is_field = !s.pinned && (is_dense || !s.self_anchored) && hash_unit(s.id, 0x77) < 0.20;
    let field_boost = if is_field { 1.65 } else { 1.0 };
    let disp = if is_dense { 0.72 } else { 0.52 };

    let jx = hash_gauss(s.id, 0x41, 0x42) * spread[0] * disp * field_boost;
    let jy = hash_gauss(s.id, 0x51, 0x52) * spread[1] * disp * field_boost;
    let jz = hash_gauss(s.id, 0x61, 0x62) * spread[2] * disp * field_boost;

    let mut x = (anchor[0] + topic_cx + sem_proj[0] * spread[0] * 0.48 + jx) * radial_pull;
    let mut y = (anchor[1] + topic_cy + sem_proj[1] * spread[1] * 0.48 + jy) * radial_pull;
    let mut z = (anchor[2] + topic_cz + sem_proj[2] * spread[2] * 0.48 + jz) * radial_pull;

    // On small/real galaxies, keep core self-anchored stars in an intimate, readable 3D shell around "我"
    if s.self_anchored && !is_dense {
        let len = (x * x + y * y + z * z).sqrt().max(0.001);
        let target_r = (0.95 + hash_unit(s.id, 0x91) * 1.35).clamp(0.85, 2.35);
        x = (x / len) * target_r;
        y = (y / len) * target_r;
        z = (z / len) * target_r;
    } else {
        let (wx, wy, wz) = organic_warp_3d(x, y, z);
        x = wx; y = wy; z = wz;
        let len = (x * x + y * y + z * z).sqrt();
        if len < 0.68 {
            let s_up = 0.68 / len.max(0.01);
            x *= s_up; y *= s_up; z *= s_up;
        }
    }

    let cur = StarCoord3D {
        x: x.clamp(-11.5, 11.5),
        y: y.clamp(-9.5, 9.5),
        z: z.clamp(-10.5, 10.5),
    };
    let birth = StarCoord3D {
        x: (cur.x * 1.38).clamp(-12.5, 12.5),
        y: (cur.y * 1.32).clamp(-10.5, 10.5),
        z: (cur.z * 1.35).clamp(-11.5, 11.5),
    };
    let peak = StarCoord3D {
        x: cur.x * 0.84,
        y: cur.y * 0.84,
        z: cur.z * 0.84,
    };
    (cur, birth, peak)
}

/// Compute or load cached 3D semantic-gravity coordinates for `stars`, returning a `Vec<StarCoord3D>`
/// aligned 1:1 with `stars`. Uses cached `memory_spatial_layout` rows when `layout_rev` matches,
/// and runs real spring relaxation over `memory_associations` whenever computing fresh coordinates!
pub fn compute_or_load_spatial_layout(
    conn: &Connection,
    owner_id: &str,
    stars: &[StarLayoutInput<'_>],
    world_rev: u64,
    now_iso: &str,
) -> rusqlite::Result<Vec<StarCoord3D>> {
    if stars.is_empty() {
        return Ok(Vec::new());
    }
    let expected_rev = (world_rev as i64).saturating_mul(100) + LAYOUT_ALGO_VERSION;

    // 1. Fast path: load already-cached coordinates matching current revision
    let mut cached: HashMap<String, (StarCoord3D, i64)> = HashMap::with_capacity(stars.len().min(16_384));
    {
        let mut st = conn.prepare(
            "SELECT id, x, y, z, layout_rev FROM memory_spatial_layout WHERE owner_id=?1",
        )?;
        for row in st
            .query_map(params![owner_id], |r| {
                Ok((
                    r.get::<_, String>(0)?,
                    StarCoord3D {
                        x: r.get::<_, f64>(1)? as f32,
                        y: r.get::<_, f64>(2)? as f32,
                        z: r.get::<_, f64>(3)? as f32,
                    },
                    r.get::<_, i64>(4)?,
                ))
            })?
            .flatten()
        {
            cached.insert(row.0, (row.1, row.2));
        }
    }

    let missing_or_stale = stars
        .iter()
        .filter(|s| cached.get(s.id).is_none_or(|(_, rev)| *rev != expected_rev))
        .count();

    if missing_or_stale == 0 {
        return Ok(stars.iter().map(|s| cached[s.id].0).collect());
    }

    // 2. Load ONNX semantic vectors if present (fast single query)
    let mut onnx_map: HashMap<String, Vec<f32>> = HashMap::new();
    let _ = crate::semantic_index::ensure_semantic_vectors_table(conn);
    if let Ok(mut st) = conn.prepare(
        "SELECT id, vec_blob FROM semantic_vectors WHERE owner_id=?1",
    ) {
        for (id, blob) in st
            .query_map(params![owner_id], |r| Ok((r.get::<_, String>(0)?, r.get::<_, Vec<u8>>(1)?)))?
            .flatten()
        {
            if let Some(v) = decode_vec_blob(&blob) {
                onnx_map.insert(id, v);
            }
        }
    }

    let use_full_embed = stars.len() <= 5_000;
    let mut coords: Vec<StarCoord3D> = Vec::with_capacity(stars.len());
    let mut births: Vec<StarCoord3D> = Vec::with_capacity(stars.len());
    let mut peaks: Vec<StarCoord3D> = Vec::with_capacity(stars.len());
    let mut id_to_idx: HashMap<&str, usize> = HashMap::with_capacity(stars.len());

    for (i, s) in stars.iter().enumerate() {
        id_to_idx.insert(s.id, i);
        let (cur, birth, peak) =
            initial_star_position(s, onnx_map.get(s.id).map(Vec::as_slice), use_full_embed, stars.len());
        coords.push(cur);
        births.push(birth);
        peaks.push(peak);
    }

    // 3. Real association spring relaxation: pull strongly associated stars closer in 3D space!
    let mut springs: Vec<(usize, usize, f32)> = Vec::new();
    if let Ok(mut st) = conn.prepare(
        "SELECT src_id, dst_id, weight, reason_kind FROM memory_associations
         WHERE owner_id=?1 AND weight >= 0.38 AND dst_kind != 'center'
         ORDER BY weight DESC LIMIT 24000",
    ) {
        for (sid, did, w, rk) in st
            .query_map(params![owner_id], |r| {
                Ok((
                    r.get::<_, String>(0)?,
                    r.get::<_, String>(1)?,
                    r.get::<_, f64>(2)? as f32,
                    r.get::<_, String>(3)?,
                ))
            })?
            .flatten()
        {
            if let (Some(&ai), Some(&bi)) = (id_to_idx.get(sid.as_str()), id_to_idx.get(did.as_str())) {
                if ai < bi {
                    let boost = match rk.as_str() {
                        "evolution" => 1.35,
                        "co_recall" => 1.25,
                        "evidence" => 1.18,
                        _ => 1.0,
                    };
                    springs.push((ai, bi, (w * boost).min(1.0)));
                }
            }
        }
    }

    let relax_iters = if stars.len() <= FORCE_RELAX_MAX_STARS { 6 } else { 3 };
    for _ in 0..relax_iters {
        let mut dx = vec![0.0f32; stars.len()];
        let mut dy = vec![0.0f32; stars.len()];
        let mut dz = vec![0.0f32; stars.len()];

        // Spring attraction along real association edges (ideal separation ~0.75..1.45)
        for &(a, b, w) in &springs {
            let vx = coords[b].x - coords[a].x;
            let vy = coords[b].y - coords[a].y;
            let vz = coords[b].z - coords[a].z;
            let d = (vx * vx + vy * vy + vz * vz).sqrt().max(0.01);
            let ideal = (1.55 - w * 0.85).clamp(0.58, 1.45);
            if d > ideal {
                let pull = ((d - ideal) / d) * w * 0.18;
                dx[a] += vx * pull;
                dy[a] += vy * pull;
                dz[a] += vz * pull;
                dx[b] -= vx * pull;
                dy[b] -= vy * pull;
                dz[b] -= vz * pull;
            }
        }

        // Exact short-range soft repulsion on small/medium graphs so stars stay crisp & never overlap
        if stars.len() <= 800 {
            let min_sep = 0.44f32;
            let min_sep2 = min_sep * min_sep;
            for i in 0..stars.len() {
                for j in (i + 1)..stars.len() {
                    let vx = coords[j].x - coords[i].x;
                    let vy = coords[j].y - coords[i].y;
                    let vz = coords[j].z - coords[i].z;
                    let d2 = vx * vx + vy * vy + vz * vz;
                    if d2 < min_sep2 && d2 > 1e-6 {
                        let d = d2.sqrt();
                        let push = ((min_sep - d) / d) * 0.24;
                        dx[i] -= vx * push;
                        dy[i] -= vy * push;
                        dz[i] -= vz * push;
                        dx[j] += vx * push;
                        dy[j] += vy * push;
                        dz[j] += vz * push;
                    }
                }
            }
        }

        for i in 0..stars.len() {
            coords[i].x = (coords[i].x + dx[i].clamp(-0.65, 0.65)).clamp(-11.5, 11.5);
            coords[i].y = (coords[i].y + dy[i].clamp(-0.65, 0.65)).clamp(-9.5, 9.5);
            coords[i].z = (coords[i].z + dz[i].clamp(-0.65, 0.65)).clamp(-10.5, 10.5);
        }
    }

    // 4. Persist to SQLite `memory_spatial_layout` in a single atomic transaction
    if conn.execute_batch("BEGIN IMMEDIATE").is_ok() {
        let ok = (|| -> rusqlite::Result<()> {
            let mut ins = conn.prepare_cached(
                "INSERT OR REPLACE INTO memory_spatial_layout
                    (owner_id, kind, id, x, y, z, birth_x, birth_y, birth_z, peak_x, peak_y, peak_z, layout_rev, updated_at)
                 VALUES (?1,?2,?3,?4,?5,?6,?7,?8,?9,?10,?11,?12,?13,?14)",
            )?;
            for (i, s) in stars.iter().enumerate() {
                if cached.get(s.id).is_some_and(|(_, rev)| *rev == expected_rev) { continue; }
                let (c, b, p) = (coords[i], births[i], peaks[i]);
                ins.execute(params![
                    owner_id, s.kind, s.id,
                    c.x as f64, c.y as f64, c.z as f64,
                    b.x as f64, b.y as f64, b.z as f64,
                    p.x as f64, p.y as f64, p.z as f64,
                    expected_rev, now_iso
                ])?;
            }
            Ok(())
        })();
        let _ = conn.execute_batch(if ok.is_ok() { "COMMIT" } else { "ROLLBACK" });
    }

    Ok(coords)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{AddManualInput, MemoryService, RecordEvidenceInput, UpsertCognitionInput};
    use weft_storage::WeftDb;

    #[test]
    fn semantic_and_associated_stars_are_closer_in_3d_than_unrelated_stars() {
        let db = WeftDb::open_in_memory().unwrap();
        let svc = MemoryService::new(db);
        let owner = "owner-layout-test";

        let m_home = svc.add_manual(owner, AddManualInput { text: "本人在江苏无锡".into(), explicit: Some(true), ..Default::default() }).unwrap();
        let m_work = svc.add_manual(owner, AddManualInput { text: "目前在无锡大普公司工作".into(), explicit: Some(true), ..Default::default() }).unwrap();
        let ev_w = svc.record_world_evidence(owner, RecordEvidenceInput { source_kind: "web_research".into(), raw_content: "WebGPU WGSL 渲染管线规范".into(), ..Default::default() }).unwrap();
        let c_world = svc.upsert_world_cognition(owner, UpsertCognitionInput {
            target_kind: Some("world".into()), target_id: Some("world".into()),
            perspective_kind: Some("external_source".into()),
            content: "WebGPU WGSL 管线支持原生计算着色器".into(),
            content_type: Some("world_knowledge".into()),
            confidence: Some(0.55),
            evidence_ids: vec![ev_w.id], ..Default::default()
        }).unwrap();

        let _ = svc.rebuild_associations(owner).unwrap();
        let gal = svc.build_galaxy(owner, 1000, false).unwrap();

        let find_pos = |id: &str| -> StarCoord3D {
            let s = gal.stars.iter().find(|t| t.0 == id).expect("star in galaxy");
            StarCoord3D {
                x: (s.14 as f32) / COORD_SCALE,
                y: (s.15 as f32) / COORD_SCALE,
                z: (s.16 as f32) / COORD_SCALE,
            }
        };
        let p_home = find_pos(&m_home.id);
        let p_work = find_pos(&m_work.id);
        let p_world = find_pos(&c_world);
        let origin = StarCoord3D::default();

        assert!(
            p_home.dist(origin) < p_world.dist(origin),
            "Self-anchored home star ({:.2}) should sit closer to center 我 than outer world star ({:.2})",
            p_home.dist(origin), p_world.dist(origin)
        );
        assert!(
            p_home.dist(p_work) < p_home.dist(p_world),
            "Associated Wuxi home & workplace ({:.2}) should sit closer in 3D than unrelated world star ({:.2})",
            p_home.dist(p_work), p_home.dist(p_world)
        );
    }
}
