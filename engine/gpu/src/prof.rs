use std::fmt::Write as _;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::Mutex;

static ACTIVE: AtomicBool = AtomicBool::new(false);
static END_US: AtomicU64 = AtomicU64::new(0);
static LAST_POLL_US: AtomicU64 = AtomicU64::new(0);
// Probe builds only. Exactly one mode per capture. Split submissions
// intentionally perturb queueing and must never enter a performance A/B.
static MODE: AtomicU32 = AtomicU32::new(0);
// Live-toggleable Exp 17 bits: bit0=17A (upload_cmd), bit1=17B (async prog_build), bit2=17C (EDS3 dyn_blend).
// Value 0xFFFF_FFFF means "use env defaults".
static LM17_OVERRIDE: AtomicU32 = AtomicU32::new(u32::MAX);

fn lm17_env_bits() -> u32 {
    static BITS: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *BITS.get_or_init(|| {
        let a = (std::env::var("ZAKURO_LM17A").as_deref() == Ok("1")) as u32;
        let b = (std::env::var("ZAKURO_LM17B").as_deref() == Ok("1")) as u32;
        let c = (std::env::var("ZAKURO_LM17C").as_deref() == Ok("1")) as u32;
        let all = (std::env::var("ZAKURO_LM17").as_deref() == Ok("1")) as u32;
        if all != 0 { 7 } else { a | (b << 1) | (c << 2) }
    })
}

#[inline]
pub fn lm17_bits() -> u32 {
    let ov = LM17_OVERRIDE.load(Ordering::Acquire);
    if ov != u32::MAX { ov } else { lm17_env_bits() }
}
#[inline] pub fn lm17a() -> bool { (lm17_bits() & 1) != 0 }
#[inline] pub fn lm17b() -> bool { (lm17_bits() & 2) != 0 }
#[inline] pub fn lm17c() -> bool { (lm17_bits() & 4) != 0 }

// Live-toggleable Exp 19 bits: bit0=19A (fast 1-pass assemble_bottom), bit1=19B (posonly VS + no-FS depth pass).
static LM19_OVERRIDE: AtomicU32 = AtomicU32::new(u32::MAX);
fn lm19_env_bits() -> u32 {
    static BITS: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *BITS.get_or_init(|| {
        let a = (std::env::var("ZAKURO_LM19A").as_deref() == Ok("1")) as u32;
        let b = (std::env::var("ZAKURO_LM19B").as_deref() == Ok("1")) as u32;
        let all = (std::env::var("ZAKURO_LM19").as_deref() == Ok("1")) as u32;
        if all != 0 { 3 } else { a | (b << 1) }
    })
}
#[inline]
pub fn lm19_bits() -> u32 {
    let ov = LM19_OVERRIDE.load(Ordering::Acquire);
    if ov != u32::MAX { ov } else { lm19_env_bits() }
}
#[inline] pub fn lm19a() -> bool { (lm19_bits() & 1) != 0 }
#[inline] pub fn lm19b() -> bool { (lm19_bits() & 2) != 0 }
static LM12_RUNS: AtomicU64 = AtomicU64::new(0);
static LM12_DRAWS: AtomicU64 = AtomicU64::new(0);
static LM14_SH_DRAWS: AtomicU64 = AtomicU64::new(0);
static LM14_SH_RESOLVES_CLEAR: AtomicU64 = AtomicU64::new(0);
static LM14_SH_RESOLVES_MERGE: AtomicU64 = AtomicU64::new(0);
static LM14_SH_CAS: AtomicU64 = AtomicU64::new(0);

pub fn lm12() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("ZAKURO_LM12").as_deref() == Ok("1"))
}
pub fn lm12_always() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("ZAKURO_LM12_ALWAYS").as_deref() == Ok("1"))
}
pub fn lm12_candidate() -> bool {
    lm12_always() || (lm12() && active() && MODE.load(Ordering::Acquire) == 4)
}
pub fn note_lm12_run(draws: u64) {
    LM12_RUNS.fetch_add(1, Ordering::Relaxed);
    LM12_DRAWS.fetch_add(draws, Ordering::Relaxed);
}
pub fn split() -> bool { active() && MODE.load(Ordering::Relaxed) == 3 }
pub fn lm14_shadow_d32_always() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("ZAKURO_LM14_SHADOW_D32").as_deref() == Ok("1"))
}
pub fn lm14_shadow_d32() -> bool {
    lm14_shadow_d32_always() || (active() && MODE.load(Ordering::Acquire) == 8)
}
pub fn vop2_always() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("ZAKURO_VOP2_SCANOUT").as_deref() == Ok("1"))
}
pub fn vop2_scanout() -> bool {
    vop2_always() || (active() && MODE.load(Ordering::Acquire) == 9)
}
pub fn note_lm14_draw() { LM14_SH_DRAWS.fetch_add(1, Ordering::Relaxed); }
pub fn note_lm14_resolve(was_clear: bool) {
    if was_clear {
        LM14_SH_RESOLVES_CLEAR.fetch_add(1, Ordering::Relaxed);
    } else {
        LM14_SH_RESOLVES_MERGE.fetch_add(1, Ordering::Relaxed);
    }
}
pub fn note_lm14_cas() { LM14_SH_CAS.fetch_add(1, Ordering::Relaxed); }

static DRAW_BUDGET: AtomicU32 = AtomicU32::new(0);

#[inline]
pub fn take_draw_slot() -> bool {
    if !active() {
        return false;
    }
    let cur = DRAW_BUDGET.load(Ordering::Relaxed);
    if cur == 0 {
        return false;
    }
    DRAW_BUDGET.fetch_sub(1, Ordering::Relaxed) > 0
}

struct State {
    out_path: String,
    start_us: u64,
    lines: Vec<String>,
}

static STATE: Mutex<Option<State>> = Mutex::new(None);

#[inline]
pub fn active() -> bool {
    ACTIVE.load(Ordering::Relaxed)
}

pub fn now_us() -> u64 {
    #[cfg(unix)]
    {
        let mut ts = libc::timespec { tv_sec: 0, tv_nsec: 0 };
        // SAFETY: written to alone
        unsafe { libc::clock_gettime(libc::CLOCK_MONOTONIC, &mut ts) };
        (ts.tv_sec as u64) * 1_000_000 + (ts.tv_nsec as u64) / 1_000
    }
    #[cfg(not(unix))]
    {
        0
    }
}

/// Called once per panel present. Checks for `/tmp/pn_prof_trigger` at most every 250 ms
/// when idle, or finishes and flushes the capture when the 3 s window ends.
pub fn tick() {
    let now = now_us();
    if ACTIVE.load(Ordering::Relaxed) {
        if now >= END_US.load(Ordering::Relaxed) {
            finish(now);
        }
        return;
    }
    let last = LAST_POLL_US.load(Ordering::Relaxed);
    if now.saturating_sub(last) < 250_000 {
        return;
    }
    LAST_POLL_US.store(now, Ordering::Relaxed);
    let trigger = std::path::Path::new("/tmp/pn_prof_trigger");
    if !trigger.exists() {
        return;
    }
    let content = std::fs::read_to_string(trigger).unwrap_or_default();
    let _ = std::fs::remove_file(trigger);
    let mut parts = content.split_whitespace();
    let out_path = parts.next().unwrap_or("/tmp/pn_prof_out.txt").to_owned();
    let dur_ms: u64 = parts.next().and_then(|s| s.parse().ok()).unwrap_or(3000);
    let mode_tok = parts.next();
    let mode = match mode_tok {
        Some("candidate") | Some("lm12") if lm12() => 4,
        Some("split") => 3,
        Some("shadow_d32") => 8,
        Some("vop2") => 9,
        Some("lm17a") => { LM17_OVERRIDE.store(1, Ordering::Release); 17 }
        Some("lm17b") => { LM17_OVERRIDE.store(2, Ordering::Release); 18 }
        Some("lm17c") => { LM17_OVERRIDE.store(4, Ordering::Release); 19 }
        Some("lm17ab") => { LM17_OVERRIDE.store(3, Ordering::Release); 20 }
        Some("lm17ac") => { LM17_OVERRIDE.store(5, Ordering::Release); 21 }
        Some("lm17bc") => { LM17_OVERRIDE.store(6, Ordering::Release); 22 }
        Some("lm17all") => { LM17_OVERRIDE.store(7, Ordering::Release); 23 }
        Some("lm17off") => { LM17_OVERRIDE.store(0, Ordering::Release); 0 }
        Some("lm19off") => { LM19_OVERRIDE.store(0, Ordering::Release); 30 }
        Some("lm19a") => { LM19_OVERRIDE.store(1, Ordering::Release); 31 }
        Some("lm19b") => { LM19_OVERRIDE.store(2, Ordering::Release); 32 }
        Some("lm19all") => { LM19_OVERRIDE.store(3, Ordering::Release); 33 }
        _ => { LM17_OVERRIDE.store(u32::MAX, Ordering::Release); LM19_OVERRIDE.store(u32::MAX, Ordering::Release); 0 }
    };
    LM12_RUNS.store(0, Ordering::Relaxed);
    LM12_DRAWS.store(0, Ordering::Relaxed);
    LM14_SH_DRAWS.store(0, Ordering::Relaxed);
    LM14_SH_RESOLVES_CLEAR.store(0, Ordering::Relaxed);
    LM14_SH_RESOLVES_MERGE.store(0, Ordering::Relaxed);
    LM14_SH_CAS.store(0, Ordering::Relaxed);
    MODE.store(mode, Ordering::Release);
    let mut lines = Vec::with_capacity(8192);
    lines.push(format!("0 start t_us={now} dur_ms={dur_ms} mode={mode} lm17={} lm19={} quarters={}", lm17_bits(), lm19_bits(), crate::quarters()));
    append_fdinfo(&mut lines, 0);
    if let Ok(mut guard) = STATE.lock() {
        *guard = Some(State { out_path, start_us: now, lines });
        DRAW_BUDGET.store(if mode == 3 { 1200 } else { 0 }, Ordering::Release);
        END_US.store(now + dur_ms * 1000, Ordering::Release);
        ACTIVE.store(true, Ordering::Release);
    }
}

fn finish(now: u64) {
    ACTIVE.store(false, Ordering::Release);
    let taken = STATE.lock().ok().and_then(|mut g| g.take());
    if let Some(mut st) = taken {
        let rel = now.saturating_sub(st.start_us);
        append_fdinfo(&mut st.lines, rel);
        if lm12() || lm12_always() {
            st.lines.push(format!(
                "{rel} lm12 runs={} draws={}",
                LM12_RUNS.load(Ordering::Relaxed),
                LM12_DRAWS.load(Ordering::Relaxed),
            ));
        }
        let sh_d = LM14_SH_DRAWS.load(Ordering::Relaxed);
        let sh_rc = LM14_SH_RESOLVES_CLEAR.load(Ordering::Relaxed);
        let sh_rm = LM14_SH_RESOLVES_MERGE.load(Ordering::Relaxed);
        let sh_c = LM14_SH_CAS.load(Ordering::Relaxed);
        if sh_d > 0 || sh_rc > 0 || sh_rm > 0 || sh_c > 0 {
            st.lines.push(format!(
                "{rel} lm14 shadow_d32_draws={sh_d} resolves_clear={sh_rc} resolves_merge={sh_rm} cas={sh_c}"
            ));
        }
        st.lines.push(format!("{rel} end t_us={now} quarters={}", crate::quarters()));
        let mut buf = String::with_capacity(st.lines.len() * 80);
        for line in &st.lines {
            buf.push_str(line);
            buf.push('\n');
        }
        let tmp = format!("{}.tmp", st.out_path);
        if std::fs::write(&tmp, &buf).is_ok() {
            let _ = std::fs::rename(&tmp, &st.out_path);
        }
    }
}

pub fn event(line: impl FnOnce(&mut String)) {
    if !active() {
        return;
    }
    let now = now_us();
    if let Ok(mut guard) = STATE.lock() {
        if let Some(st) = guard.as_mut() {
            if st.lines.len() < 400_000 {
                let mut s = String::with_capacity(128);
                let _ = write!(s, "{} ", now.saturating_sub(st.start_us));
                line(&mut s);
                st.lines.push(s);
            }
        }
    }
}

pub fn snapshot_fdinfo() {
    if !active() {
        return;
    }
    let now = now_us();
    if let Ok(mut guard) = STATE.lock() {
        if let Some(st) = guard.as_mut() {
            let rel = now.saturating_sub(st.start_us);
            append_fdinfo(&mut st.lines, rel);
        }
    }
}

fn append_fdinfo(lines: &mut Vec<String>, rel_us: u64) {
    #[cfg(target_os = "linux")]
    {
        let Ok(entries) = std::fs::read_dir("/proc/self/fdinfo") else { return };
        let mut seen = Vec::new();
        for entry in entries.flatten() {
            let Ok(text) = std::fs::read_to_string(entry.path()) else { continue };
            let mut client: Option<&str> = None;
            let mut frag_ns = 0u64;
            let mut frag_cyc = 0u64;
            let mut vt_ns = 0u64;
            let mut vt_cyc = 0u64;
            let mut driver = "";
            for l in text.lines() {
                if let Some(v) = l.strip_prefix("drm-client-id:") {
                    client = Some(v.trim());
                } else if let Some(v) = l.strip_prefix("drm-driver:") {
                    driver = v.trim();
                } else if let Some(v) = l.strip_prefix("drm-engine-fragment:") {
                    frag_ns = v.split_whitespace().next().and_then(|n| n.parse().ok()).unwrap_or(0);
                } else if let Some(v) = l.strip_prefix("drm-cycles-fragment:") {
                    frag_cyc = v.split_whitespace().next().and_then(|n| n.parse().ok()).unwrap_or(0);
                } else if let Some(v) = l.strip_prefix("drm-engine-vertex-tiler:") {
                    vt_ns = v.split_whitespace().next().and_then(|n| n.parse().ok()).unwrap_or(0);
                } else if let Some(v) = l.strip_prefix("drm-cycles-vertex-tiler:") {
                    vt_cyc = v.split_whitespace().next().and_then(|n| n.parse().ok()).unwrap_or(0);
                }
            }
            if let Some(cid) = client {
                if !seen.iter().any(|c| c == cid) {
                    seen.push(cid.to_owned());
                    lines.push(format!(
                        "{rel_us} drm_fdinfo client={cid} driver={driver} frag_ns={frag_ns} frag_cyc={frag_cyc} vt_ns={vt_ns} vt_cyc={vt_cyc}"
                    ));
                }
            }
        }
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = (lines, rel_us);
    }
}

thread_local! {
    pub static PICTURE: std::cell::Cell<(u64, bool)> = const { std::cell::Cell::new((0, false)) };
}
