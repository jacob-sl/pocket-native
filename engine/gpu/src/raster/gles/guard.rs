// PC lab: zero-readback, hash-free, address-free dual-pass guard.
// Records Pass 1 ops live (including small scene, small transfer, lens retile,
// and main scene). On Pass 2, holds incoming ops and compares against Pass 1
// using static GLSL shader analysis + fast DrawJob equality.
// Any mismatch, extra op, or unguarded vk() call replays all held ops in
// exact original order so semantics are never altered.

const GUARD_MAX_OPS: usize = 1024;
const BONE_CACHE_MAX: usize = 4096;

#[derive(Debug, Clone, PartialEq, Eq)]
enum AddressSource {
    Direct { slot: usize },
    Linear { slot: usize, factor_word: usize },
    Squared { slot: usize, factor_word: usize },
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct IndirectUse {
    comp: char, // 'x', 'y', 'z', 'w'
    base_reg: usize,
    sources: Vec<AddressSource>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum IndirectGuard {
    None,
    Checked(Vec<IndirectUse>),
    Unsafe,
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum Word31Guard {
    Unused,
    ZeroWhen(Vec<usize>),
    Unsafe,
}

#[derive(Debug, Clone)]
struct ShaderGuard {
    direct_used: [bool; 96],
    indirect: IndirectGuard,
    word31: Word31Guard,
    signed_zero_456: bool,
    static_frag: bool,
}

impl Default for ShaderGuard {
    fn default() -> Self {
        Self {
            direct_used: [true; 96],
            indirect: IndirectGuard::Unsafe,
            word31: Word31Guard::Unsafe,
            signed_zero_456: false,
            static_frag: false,
        }
    }
}

fn parse_float_word(s: &str) -> Option<usize> {
    let rest = s.strip_prefix("floats[")?;
    let (num, tail) = rest.split_once(']')?;
    let reg: usize = num.parse().ok()?;
    if reg >= 96 {
        return None;
    }
    let comp = tail.strip_prefix('.')?.chars().next()?;
    let off = match comp {
        'x' => 0,
        'y' => 1,
        'z' => 2,
        'w' => 3,
        _ => return None,
    };
    if tail.len() != 5 || !tail[1..].chars().all(|c| c == comp) {
        return None;
    }
    Some(reg * 4 + off)
}

fn parse_input_slot(expr: &str, vmap: &rustc_hash::FxHashMap<String, usize>) -> Option<usize> {
    let name = expr.split('.').next()?.trim();
    vmap.get(name).copied()
}

fn parse_swizzle_words(reg: usize, swiz: &str) -> Vec<usize> {
    if swiz.is_empty() {
        return vec![reg * 4, reg * 4 + 1, reg * 4 + 2, reg * 4 + 3];
    }
    let mut out = Vec::new();
    for c in swiz.chars() {
        let off = match c {
            'x' => 0,
            'y' => 1,
            'z' => 2,
            'w' => 3,
            _ => return vec![],
        };
        let w = reg * 4 + off;
        if !out.contains(&w) {
            out.push(w);
        }
    }
    out
}

fn mentions_ident(text: &str, ident: &str) -> bool {
    let is_id = |b: u8| b.is_ascii_alphanumeric() || b == b'_';
    let bytes = text.as_bytes();
    let mut off = 0;
    while let Some(rel) = text[off..].find(ident) {
        let start = off + rel;
        let end = start + ident.len();
        let before_ok = start == 0 || !is_id(bytes[start - 1]);
        let after_ok = end == bytes.len() || !is_id(bytes[end]);
        if before_ok && after_ok {
            return true;
        }
        off = start + 1;
    }
    false
}

fn written_comps(lhs: &str, temp: &str) -> Option<(bool, Vec<char>)> {
    if lhs == temp {
        return Some((true, Vec::new()));
    }
    let comp = lhs.strip_prefix(temp)?.strip_prefix('.')?;
    if !comp.is_empty() && comp.len() <= 4 && comp.chars().all(|c| matches!(c, 'x' | 'y' | 'z' | 'w')) {
        let mut chars: Vec<char> = Vec::with_capacity(comp.len());
        for c in comp.chars() {
            if !chars.contains(&c) {
                chars.push(c);
            }
        }
        Some((chars.len() == 4, chars))
    } else {
        None
    }
}

fn split_run_blocks(vertex: &str) -> Option<(&str, Vec<Vec<&str>>)> {
    let (_, after) = vertex.split_once("void run()")?;
    let (_, body_start) = after.split_once('{')?;
    let mut depth = 1i32;
    let mut end = None;
    for (idx, ch) in body_start.char_indices() {
        match ch {
            '{' => depth += 1,
            '}' => {
                depth -= 1;
                if depth == 0 {
                    end = Some(idx);
                    break;
                }
            }
            _ => {}
        }
    }
    let body = &body_start[..end?];
    let mut blocks: Vec<Vec<&str>> = Vec::new();
    let mut in_op_block = false;
    let mut cur: Vec<&str> = Vec::new();
    for raw in body.lines() {
        let line = raw.trim();
        if line.is_empty() {
            continue;
        }
        if in_op_block {
            if line == "}" {
                if !cur.is_empty() {
                    blocks.push(std::mem::take(&mut cur));
                }
                in_op_block = false;
            } else {
                cur.push(line);
            }
            continue;
        }
        if line == "{" {
            in_op_block = true;
            cur.clear();
            continue;
        }
        if line.ends_with(';') && !line.starts_with("vec4 ") && !line.starts_with("ivec") && !line.starts_with("bvec") && !line.starts_with("int ") && !line.starts_with("return") {
            blocks.push(vec![line]);
        }
    }
    Some((body, blocks))
}

fn parse_assign(line: &str) -> Option<(&str, &str)> {
    let line = line.strip_suffix(';')?.trim();
    let (lhs, rhs) = line.split_once('=')?;
    Some((lhs.trim(), rhs.trim()))
}

/// Unwraps v0.7.5 inline GLSL RHS expressions such as:
///   `(expr).xyz` -> `expr`
///   `capped(expr)` -> `expr`
fn unwrap_inline_expr(mut expr: &str) -> &str {
    loop {
        expr = expr.trim();
        if let Some(rest) = expr.strip_prefix('(') {
            // Find matching closing ')' for this opening '('
            let mut depth = 1usize;
            let mut close = None;
            for (i, ch) in rest.char_indices() {
                match ch {
                    '(' => depth += 1,
                    ')' => {
                        depth -= 1;
                        if depth == 0 {
                            close = Some(i);
                            break;
                        }
                    }
                    _ => {}
                }
            }
            if let Some(c) = close {
                let tail = rest[c + 1..].trim();
                if tail.is_empty() || (tail.starts_with('.') && tail.len() <= 5 && tail[1..].chars().all(|ch| matches!(ch, 'x' | 'y' | 'z' | 'w'))) {
                    expr = &rest[..c];
                    continue;
                }
            }
        }
        if let Some(inner) = expr.strip_prefix("capped(").and_then(|r| r.strip_suffix(')')) {
            expr = inner;
            continue;
        }
        return expr;
    }
}

fn split_top_comma(s: &str) -> Option<(&str, &str)> {
    let mut depth = 0usize;
    for (i, ch) in s.char_indices() {
        match ch {
            '(' => depth += 1,
            ')' => depth = depth.saturating_sub(1),
            ',' if depth == 0 => return Some((s[..i].trim(), s[i + 1..].trim())),
            _ => {}
        }
    }
    None
}

fn split_top_op<'a>(s: &'a str, op: &str) -> Option<(&'a str, &'a str)> {
    let mut depth = 0usize;
    let bytes = s.as_bytes();
    let opb = op.as_bytes();
    for i in 0..bytes.len() {
        match bytes[i] {
            b'(' => depth += 1,
            b')' => depth = depth.saturating_sub(1),
            _ if depth == 0 && bytes[i..].starts_with(opb) => {
                return Some((s[..i].trim(), s[i + op.len()..].trim()));
            }
            _ => {}
        }
    }
    None
}

fn parse_inline_mul(line: &str) -> Option<(&str, &str, &str)> {
    let (lhs, rhs) = parse_assign(line)?;
    let inner = unwrap_inline_expr(rhs);
    if let Some(args) = inner.strip_prefix("multiply4(").and_then(|r| r.strip_suffix(')')) {
        let (a, b) = split_top_comma(args)?;
        return Some((lhs, a, b));
    }
    let (a, b) = split_top_op(inner, " * ")?;
    Some((lhs, a, b))
}

fn analyze_vertex_shader(vertex: &str) -> ShaderGuard {
    let Some((run_body, blocks)) = split_run_blocks(vertex) else {
        return ShaderGuard::default();
    };
    let mut direct_used = [false; 96];
    let mut scan = run_body;
    while let Some(at) = scan.find("floats[") {
        let after = &scan[at + 7..];
        let digits_len = after.bytes().take_while(|b| b.is_ascii_digit()).count();
        if let Some(end) = after.get(digits_len..).and_then(|s| s.strip_prefix(']')) {
            if let Ok(idx) = after[..digits_len].parse::<usize>() {
                if idx < 96 {
                    direct_used[idx] = true;
                }
            }
            scan = end;
        } else {
            return ShaderGuard::default();
        }
    }

    let mut vmap: rustc_hash::FxHashMap<String, usize> = Default::default();
    for line in run_body.lines().map(str::trim) {
        if let Some(rest) = line.strip_prefix("vec4 ") {
            if let Some((lhs, rhs)) = rest.strip_suffix(';').and_then(|s| s.split_once('=')) {
                let rhs = rhs.trim();
                let slot = rhs
                    .strip_prefix("in_")
                    .and_then(|t| t.trim().parse::<usize>().ok())
                    .or_else(|| {
                        rhs.strip_prefix("inputs[base + ")
                            .and_then(|t| t.strip_suffix("u]"))
                            .and_then(|t| t.trim().parse::<usize>().ok())
                    });
                if let Some(slot) = slot {
                    vmap.insert(lhs.trim().to_owned(), slot);
                }
            }
        }
    }

    let indirect = if !run_body.contains("uniform_at(") && !run_body.contains("address.") {
        IndirectGuard::None
    } else {
        let mut bases: Vec<(usize, char)> = Vec::new();
        let mut uniform_at_addr_count = 0usize;
        let mut addr_assign_count = 0usize;
        let mut u_ok = true;
        let mut s = run_body;
        while let Some(at) = s.find("uniform_at(") {
            let after = &s[at + 11..];
            let Some((arg, rest)) = after.split_once(')') else {
                u_ok = false;
                break;
            };
            let arg = arg.trim();
            let Some((k_str, addr_str)) = arg.split_once('+') else {
                u_ok = false;
                break;
            };
            let Ok(k) = k_str.trim().parse::<usize>() else {
                u_ok = false;
                break;
            };
            let Some(comp_str) = addr_str.trim().strip_prefix("address.") else {
                u_ok = false;
                break;
            };
            let mut chars = comp_str.chars();
            let (Some(comp), None) = (chars.next(), chars.next()) else {
                u_ok = false;
                break;
            };
            if k < 8 || !matches!(comp, 'x' | 'y' | 'z') {
                u_ok = false;
                break;
            }
            uniform_at_addr_count += 1;
            if !bases.contains(&(k, comp)) {
                bases.push((k, comp));
            }
            s = rest;
        }
        let mut sources_by_comp: rustc_hash::FxHashMap<char, Vec<AddressSource>> = Default::default();
        if u_ok && !bases.is_empty() {
            for (bi, block) in blocks.iter().enumerate() {
                if !block.iter().any(|l| l.starts_with("address.")) {
                    continue;
                }
                let Some((a_lhs, a_rhs)) = block.first().and_then(|l| parse_assign(l)) else {
                    u_ok = false;
                    break;
                };
                if a_lhs != "vec4 a" {
                    u_ok = false;
                    break;
                }
                let mut assigned = Vec::new();
                for line in &block[1..] {
                    let Some((lhs, rhs)) = parse_assign(line) else {
                        u_ok = false;
                        break;
                    };
                    let Some(comp_str) = lhs.strip_prefix("address.") else {
                        u_ok = false;
                        break;
                    };
                    let Some(inner) = rhs.strip_prefix("to_int(a.").and_then(|x| x.strip_suffix(')')) else {
                        u_ok = false;
                        break;
                    };
                    if comp_str.len() != 1 || inner.len() != 1 {
                        u_ok = false;
                        break;
                    }
                    addr_assign_count += 1;
                    assigned.push((comp_str.chars().next().unwrap(), inner.chars().next().unwrap()));
                }
                if !u_ok || assigned.is_empty() {
                    u_ok = false;
                    break;
                }
                if let Some(slot) = parse_input_slot(a_rhs, &vmap) {
                    for (comp, _) in assigned {
                        let entry = sources_by_comp.entry(comp).or_default();
                        let src = AddressSource::Direct { slot };
                        if !entry.contains(&src) {
                            entry.push(src);
                        }
                    }
                    continue;
                }
                let src_temp = a_rhs.split('.').next().unwrap_or("").trim();
                let Some(prev) = bi.checked_sub(1).and_then(|i| blocks.get(i)) else {
                    u_ok = false;
                    break;
                };
                let parse_mul_block = |blk: &[&str]| -> Option<(usize, String, String)> {
                    if blk.len() == 1 {
                        let (lhs, a, b) = parse_inline_mul(blk[0])?;
                        let factor_word = parse_float_word(a)?;
                        let src_var = b.split('.').next()?.trim().to_owned();
                        let dest_var = lhs.split('.').next()?.trim().to_owned();
                        return Some((factor_word, src_var, dest_var));
                    }
                    let (f_lhs, f_rhs) = parse_assign(blk.first()?)?;
                    if f_lhs != "vec4 a" {
                        return None;
                    }
                    let factor_word = parse_float_word(f_rhs)?;
                    let (b_lhs, b_rhs) = parse_assign(blk.get(1)?)?;
                    if b_lhs != "vec4 b" {
                        return None;
                    }
                    let src_var = b_rhs.split('.').next()?.trim().to_owned();
                    let mul_line = *blk.get(2)?;
                    if !mul_line.contains("multiply4(a, b)") {
                        return None;
                    }
                    let dest_var = if let Some((ml, _)) = parse_assign(mul_line) {
                        if ml == "vec4 result" {
                            parse_assign(*blk.get(3)?)?.0.split('.').next()?.trim().to_owned()
                        } else {
                            ml.trim().to_owned()
                        }
                    } else {
                        return None;
                    };
                    Some((factor_word, src_var, dest_var))
                };
                let Some((f1, s1, d1)) = parse_mul_block(prev) else {
                    u_ok = false;
                    break;
                };
                if d1 != src_temp {
                    u_ok = false;
                    break;
                }
                if let Some(slot) = parse_input_slot(&s1, &vmap) {
                    for (comp, _) in assigned {
                        let entry = sources_by_comp.entry(comp).or_default();
                        let src = AddressSource::Linear { slot, factor_word: f1 };
                        if !entry.contains(&src) {
                            entry.push(src);
                        }
                    }
                } else if let Some(prev2) = bi.checked_sub(2).and_then(|i| blocks.get(i)) {
                    let Some((f2, s2, d2)) = parse_mul_block(prev2) else {
                        u_ok = false;
                        break;
                    };
                    if d2 == s1 && f2 == f1 {
                        if let Some(slot) = parse_input_slot(&s2, &vmap) {
                            for (comp, _) in assigned {
                                let entry = sources_by_comp.entry(comp).or_default();
                                let src = AddressSource::Squared { slot, factor_word: f1 };
                                if !entry.contains(&src) {
                                    entry.push(src);
                                }
                            }
                        } else {
                            u_ok = false;
                            break;
                        }
                    } else {
                        u_ok = false;
                        break;
                    }
                } else {
                    u_ok = false;
                    break;
                }
            }
        }
        if !u_ok || bases.is_empty() || run_body.matches("address.").count() != uniform_at_addr_count + addr_assign_count {
            IndirectGuard::Unsafe
        } else {
            let mut uses = Vec::new();
            let mut all_have = true;
            for (base_reg, comp) in bases {
                if let Some(srcs) = sources_by_comp.get(&comp) {
                    uses.push(IndirectUse { comp, base_reg, sources: srcs.clone() });
                } else {
                    all_have = false;
                }
            }
            if all_have {
                IndirectGuard::Checked(uses)
            } else {
                IndirectGuard::Unsafe
            }
        }
    };

    let word31 = if matches!(indirect, IndirectGuard::Unsafe) {
        Word31Guard::Unsafe
    } else if !direct_used[7] {
        Word31Guard::Unused
    } else {
        let hits: Vec<usize> = blocks
            .iter()
            .enumerate()
            .filter(|(_, b)| b.iter().any(|l| l.contains("floats[7]")))
            .map(|(i, _)| i)
            .collect();
        if hits.len() != 1 {
            Word31Guard::Unsafe
        } else {
            let bi = hits[0];
            let b0 = &blocks[bi];
            let temp_info: Option<(String, bool, Vec<char>)> = if b0.len() == 1 {
                parse_assign(b0[0]).and_then(|(lhs, rhs)| {
                    if unwrap_inline_expr(rhs) != "floats[7].wwww" {
                        return None;
                    }
                    let base = lhs.split('.').next()?.trim();
                    if base.is_empty() {
                        return None;
                    }
                    let (all, comps) = written_comps(lhs, base)?;
                    Some((base.to_owned(), all, comps))
                })
            } else if b0.first().and_then(|l| parse_assign(l)) == Some(("vec4 a", "floats[7].wwww")) {
                if b0.len() == 2 {
                    parse_assign(b0[1]).and_then(|(lhs, rhs)| (rhs == "a").then(|| (lhs.to_owned(), true, Vec::new())))
                } else if b0.len() >= 3 && b0[1] == "vec4 result = a;" {
                    let mut name: Option<String> = None;
                    let mut all = false;
                    let mut comps = Vec::new();
                    let mut ok = true;
                    for line in &b0[2..] {
                        let Some((lhs, _)) = parse_assign(line) else { ok = false; break; };
                        let base = lhs.split('.').next().unwrap_or("").trim();
                        if base.is_empty() { ok = false; break; }
                        match &name {
                            None => name = Some(base.to_owned()),
                            Some(n) if n != base => { ok = false; break; }
                            _ => {}
                        }
                        match written_comps(lhs, base) {
                            Some((true, _)) => all = true,
                            Some((false, cs)) => {
                                for c in cs {
                                    if !comps.contains(&c) { comps.push(c); }
                                }
                            }
                            None => { ok = false; break; }
                        }
                    }
                    ok.then_some(name).flatten().map(|n| (n, all, comps))
                } else {
                    None
                }
            } else {
                None
            };
            let mut parsed = Word31Guard::Unsafe;
            if let Some((temp, b0_all, b0_comps)) = temp_info {
                let mut next_i = bi + 1;
                if let Some(boff) = blocks.get(next_i) {
                    let is_off_inline = boff.len() == 1
                        && parse_assign(boff[0]).is_some_and(|(lhs, rhs)| {
                            let inner = unwrap_inline_expr(rhs);
                            (lhs == temp || lhs.starts_with(&format!("{temp}.")))
                                && inner.starts_with("-floats[")
                                && inner.split_once(" + ").is_some_and(|(_, brhs)| brhs == temp || brhs.starts_with(&format!("{temp}.")))
                        });
                    let is_off_block = boff.len() >= 4
                        && boff[0].starts_with("vec4 a = -floats[")
                        && boff[1].starts_with(&format!("vec4 b = {temp}."))
                        && boff[2] == "vec4 result = a + b;"
                        && boff[3..].iter().all(|l| l.starts_with(&format!("{temp}.")));
                    if is_off_inline || is_off_block {
                        next_i += 1;
                    }
                }
                if let Some(bmul) = blocks.get(next_i) {
                    let mul_info: Option<(&str, &str, bool, Vec<char>)> = if bmul.len() == 1 {
                        parse_inline_mul(bmul[0]).map(|(lhs, arhs, brhs)| {
                            let (all, comps) = written_comps(lhs, &temp).unwrap_or((false, Vec::new()));
                            (arhs, brhs, all, comps)
                        })
                    } else if bmul.len() >= 3 {
                        if let (Some(("vec4 a", arhs)), Some(("vec4 b", brhs))) = (parse_assign(bmul[0]), parse_assign(bmul[1])) {
                            if bmul[2].contains("multiply4(a, b)") {
                                let mut mul_all = false;
                                let mut mul_comps = Vec::new();
                                if let Some((mlhs, _)) = parse_assign(bmul[2]) {
                                    if mlhs == "vec4 result" {
                                        for line in &bmul[3..] {
                                            if let Some((wlhs, _)) = parse_assign(line) {
                                                match written_comps(wlhs, &temp) {
                                                    Some((true, _)) => mul_all = true,
                                                    Some((false, cs)) => {
                                                        for c in cs {
                                                            if !mul_comps.contains(&c) { mul_comps.push(c); }
                                                        }
                                                    }
                                                    None => {}
                                                }
                                            }
                                        }
                                    } else if mlhs == temp {
                                        mul_all = true;
                                    }
                                }
                                Some((arhs, brhs, mul_all, mul_comps))
                            } else {
                                None
                            }
                        } else {
                            None
                        }
                    } else {
                        None
                    };
                    if let Some((arhs, brhs, mul_all, mul_comps)) = mul_info {
                        if (brhs == temp || brhs.starts_with(&format!("{temp}."))) && arhs.starts_with("floats[") {
                            let (idx_s, tail) = arhs[7..].split_once(']').unwrap_or(("", ""));
                            if let Ok(reg) = idx_s.parse::<usize>() {
                                let swiz = tail.strip_prefix('.').unwrap_or("");
                                let words = parse_swizzle_words(reg, swiz);
                                if !words.is_empty() && !words.iter().any(|&w| w == 31 || (16..28).contains(&w)) {
                                    let covers_b0 = mul_all || (!b0_all && !b0_comps.is_empty() && b0_comps.iter().all(|c| mul_comps.contains(c)));
                                    let next_overwrites = blocks.get(next_i + 1).is_some_and(|blk| {
                                        blk.iter().any(|l| parse_assign(l).is_some_and(|(lhs, _)| lhs == temp))
                                    });
                                    let dead_after = blocks[next_i + 1..].iter().all(|blk| {
                                        blk.iter().all(|l| !mentions_ident(l, &temp))
                                    });
                                    if covers_b0 || next_overwrites || dead_after {
                                        parsed = Word31Guard::ZeroWhen(words);
                                    }
                                }
                            }
                        }
                    }
                }
            }
            parsed
        }
    };

    let signed_zero_456 = !matches!(indirect, IndirectGuard::Unsafe)
        && blocks
            .iter()
            .filter(|b| b.iter().any(|l| l.contains("floats[4]") || l.contains("floats[5]") || l.contains("floats[6]")))
            .all(|b| {
                b.iter().any(|l| l.contains("dot4(") || l.contains("dot3(") || l.contains("multiply4(") || l.contains(" * "))
                    && !b.iter().any(|l| l.contains("to_int") || l.contains('/') || l.contains("floatBitsToInt"))
            });

    ShaderGuard {
        direct_used,
        indirect,
        word31,
        signed_zero_456,
        static_frag: false,
    }
}

fn analyze_shaders(vertex: &str, fragment: &str) -> ShaderGuard {
    let mut sg = analyze_vertex_shader(vertex);
    sg.static_frag = fragment.contains("#define WITH_DYNAMIC 0") || fragment.contains("const uint DYNAMIC = 0u;");
    sg
}

fn dead_light_word(ua: &[u32], ub: &[u32], n: usize, p: u32, q: u32, static_frag: bool) -> bool {
    if !static_frag || ua.len() < 396 || ub.len() < 396 || ua[65] != ub[65] || ua[65] == 0 {
        return false;
    }
    // Compacted OptLight tail appended in v0.7.5 (words 440..568, meta 568..572).
    if (440..568).contains(&n) {
        if ua.len() < 572 || ub.len() < 572 || ua[568] != ub[568] || ua[570] != ub[570] || ua[571] != ub[571] {
            return false;
        }
        let k = (n - 440) / 16;
        let off = (n - 440) % 16;
        if k >= ua[568] as usize {
            return true;
        }
        if off >= 3 {
            return false;
        }
        if !f32::from_bits(p).is_finite() || !f32::from_bits(q).is_finite() {
            return false;
        }
        if (ua[75] & 1) != 0 || (ub[75] & 1) != 0 {
            return false;
        }
        let opt_base = 440 + k * 16;
        let is_dir = ((ua[570] >> k) & 1) != 0;
        let no_spot = ((ua[571] >> (k * 4)) & 15) >= 8;
        let no_dist = f32::from_bits(ua[opt_base + 6]) < 0.0 && f32::from_bits(ub[opt_base + 6]) < 0.0;
        let diff_zero = (ua[opt_base + 12] & 0x3FFF_FFFF) == 0 && (ub[opt_base + 12] & 0x3FFF_FFFF) == 0;
        let clamp_zero = ua[74] == 0 && ub[74] == 0;
        let spec_zero = ua[opt_base + 14] == 0 && ub[opt_base + 14] == 0 && ua[opt_base + 15] == 0 && ub[opt_base + 15] == 0;
        if !is_dir || !no_spot || !no_dist || !diff_zero || (!clamp_zero && !spec_zero) {
            return false;
        }
        for i in 0..6 {
            let lb = 76 + i * 4;
            if ua[lb] != ub[lb] {
                return false;
            }
            if ua[lb] != 0 {
                if ua[lb + 1] != 2 || ub[lb + 1] != 2 {
                    return false;
                }
                if !f32::from_bits(ua[lb + 3]).is_finite() || !f32::from_bits(ub[lb + 3]).is_finite() {
                    return false;
                }
            }
        }
        return true;
    }
    if !(108..396).contains(&n) {
        return false;
    }
    let slot = (n - 108) / 36;
    let off = (n - 108) % 36;
    let count = ua[69] as usize;
    if slot >= count && ua[69] == ub[69] {
        return true;
    }
    if !(16..19).contains(&off) && !(20..23).contains(&off) {
        return false;
    }
    if !f32::from_bits(p).is_finite() || !f32::from_bits(q).is_finite() {
        return false;
    }
    if (ua[75] & 1) != 0 || (ub[75] & 1) != 0 {
        return false;
    }
    let base = 108 + slot * 36;
    let flags = ua[base + 32];
    if flags != ub[base + 32] || (flags & 1) == 0 || (flags & (4 | 8 | 16 | 32)) != 0 {
        return false;
    }
    for k in [8, 9, 10] {
        if (ua[base + k] << 1) != 0 || (ub[base + k] << 1) != 0 {
            return false;
        }
    }
    let clamp_zero = ua[74] == 0 && ub[74] == 0;
    let spec_zero = [0, 1, 2, 4, 5, 6].into_iter().all(|k| (ua[base + k] << 1) == 0 && (ub[base + k] << 1) == 0);
    if !clamp_zero && !spec_zero {
        return false;
    }
    for i in 0..6 {
        let lb = 76 + i * 4;
        if ua[lb] != ub[lb] {
            return false;
        }
        if ua[lb] != 0 {
            if ua[lb + 1] != 2 || ub[lb + 1] != 2 {
                return false;
            }
            if !f32::from_bits(ua[lb + 3]).is_finite() || !f32::from_bits(ub[lb + 3]).is_finite() {
                return false;
            }
        }
    }
    true
}

fn frag_uniforms_match(sg: &ShaderGuard, ua: &[u32], ub: &[u32]) -> Result<(), String> {
    if ua.len() != ub.len() {
        return Err(format!("len {}!={}", ua.len(), ub.len()));
    }
    if ua == ub {
        return Ok(());
    }
    let mut bad = Vec::new();
    let mut total = 0usize;
    for (n, (&p, &q)) in ua.iter().zip(ub.iter()).enumerate() {
        if p != q && !dead_light_word(ua, ub, n, p, q, sg.static_frag) {
            total += 1;
            if bad.len() < 8 {
                bad.push(format!("{n}:{p:#x}!={q:#x}"));
            }
        }
    }
    if total == 0 {
        Ok(())
    } else {
        Err(format!("n={total} [{}]", bad.join(",")))
    }
}

type BoneCacheKey = (usize, usize, usize, usize, u32, u32, u32, u32, u32);

fn slot_input_max(sub: &Submit, slot: usize, max_val: f32, bone_cache: &mut rustc_hash::FxHashMap<BoneCacheKey, (std::sync::Weak<[u8]>, Option<f32>)>) -> Option<f32> {
    let Submit::Shaded { attributes, range: (lo, hi), .. } = sub else { return None };
    if hi < lo || hi - lo > 65535 {
        return None;
    }
    let (arc_opt, data, attr, cache_key): (Option<&Arc<[u8]>>, &[u8], &Attribute, Option<BoneCacheKey>) = match attributes {
        Attributes::Resident { arrays, slots, streamed } => {
            let (ix, a) = slots.get(slot)?;
            let d = arrays.get(*ix)?;
            let is_streamed = *ix < 32 && (*streamed & (1u32 << *ix)) != 0;
            let key = match (a, is_streamed) {
                (&Attribute::Array { offset, ty, count, stride }, false) => {
                    Some((Arc::as_ptr(d) as *const u8 as usize, d.len(), slot, offset, ty, count, stride, *lo, *hi))
                }
                _ => None,
            };
            (Some(d), d, a, key)
        }
        Attributes::Fetched { bytes, slots } => {
            let a = slots.get(slot)?;
            (None, bytes, a, None)
        }
        _ => return None,
    };
    if let Attribute::Constant(v) = attr {
        let mut mx = 0.0f32;
        for &x in v {
            if !(0.0..=max_val).contains(&x) {
                return None;
            }
            if x > mx {
                mx = x;
            }
        }
        return Some(mx);
    }
    let &Attribute::Array { ty, count, offset, stride } = attr else { return None };
    if !(1..=4).contains(&count) {
        return None;
    }
    if ty != 1 && ty != 3 {
        return None;
    }
    if let Some(key) = cache_key {
        if let Some((weak, cached)) = bone_cache.get(&key) {
            if weak.upgrade().is_some() {
                return (*cached).filter(|&m| m <= max_val);
            }
        }
    }
    // Audit #17: count < 4 attributes default .w = 1.0 in GLSL/Vulkan.
    let mut mx = if count < 4 { 1.0f32 } else { 0.0f32 };
    let mut ok = true;
    for i in *lo..=*hi {
        let Some(start) = (i as usize).checked_mul(stride as usize).and_then(|x| x.checked_add(offset)) else {
            ok = false;
            break;
        };
        if ty == 1 {
            let Some(v) = data.get(start..).and_then(|s| s.get(..count as usize)) else {
                ok = false;
                break;
            };
            for &b in v {
                let x = b as f32;
                if x > mx {
                    mx = x;
                }
            }
        } else {
            let Some(v) = data.get(start..).and_then(|s| s.get(..4 * count as usize)) else {
                ok = false;
                break;
            };
            for c in v.chunks_exact(4) {
                let x = f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
                if !(0.0..=255.0).contains(&x) {
                    ok = false;
                    break;
                }
                if x > mx {
                    mx = x;
                }
            }
            if !ok {
                break;
            }
        }
    }
    let res = ok.then_some(mx);
    if let (Some(key), Some(arc_ref)) = (cache_key, arc_opt) {
        if bone_cache.len() >= BONE_CACHE_MAX {
            bone_cache.clear();
        }
        bone_cache.insert(key, (Arc::downgrade(arc_ref), res));
    }
    res.filter(|&m| m <= max_val)
}

/// Computes the exact set of float uniform registers (0..96) that indirect
/// `uniform_at(base_reg + address)` can possibly read for this draw.
/// Returns `None` if indirect indexing cannot be bounded safely.
fn indirect_used_regs(
    sg: &ShaderGuard,
    sub: &Submit,
    ua: &[u32],
    ub: &[u32],
    bone_cache: &mut rustc_hash::FxHashMap<BoneCacheKey, (std::sync::Weak<[u8]>, Option<f32>)>,
) -> Option<[bool; 96]> {
    match &sg.indirect {
        IndirectGuard::None => Some([false; 96]),
        IndirectGuard::Unsafe => None,
        IndirectGuard::Checked(uses) => {
            let mut used = [false; 96];
            for use_ in uses {
                let mut max_addr = 0usize;
                for src in &use_.sources {
                    let bound = match *src {
                        AddressSource::Direct { slot } => {
                            let m = slot_input_max(sub, slot, 255.0, bone_cache)?;
                            m.ceil() as usize
                        }
                        AddressSource::Linear { slot, factor_word } => {
                            let bits_a = *ua.get(factor_word)?;
                            let bits_b = *ub.get(factor_word)?;
                            if bits_a != bits_b {
                                return None;
                            }
                            let f = f32::from_bits(bits_a);
                            if !(0.0..=32.0).contains(&f) {
                                return None;
                            }
                            let m = slot_input_max(sub, slot, 255.0, bone_cache)?;
                            (m * f).ceil() as usize
                        }
                        AddressSource::Squared { slot, factor_word } => {
                            let bits_a = *ua.get(factor_word)?;
                            let bits_b = *ub.get(factor_word)?;
                            if bits_a != bits_b {
                                return None;
                            }
                            let f = f32::from_bits(bits_a);
                            if !(0.0..=32.0).contains(&f) {
                                return None;
                            }
                            let m = slot_input_max(sub, slot, 255.0, bone_cache)?;
                            (m * f * f).ceil() as usize
                        }
                    };
                    max_addr = max_addr.max(bound);
                }
                let hi = use_.base_reg.checked_add(max_addr)?;
                if hi >= 96 {
                    // Out-of-range indirect index could wrap/clamp; mark whole range conservative
                    return None;
                }
                for reg in use_.base_reg..=hi {
                    used[reg] = true;
                }
            }
            Some(used)
        }
    }
}

fn indirect_safe(sg: &ShaderGuard, sub: &Submit, u: &[u32], bone_cache: &mut rustc_hash::FxHashMap<BoneCacheKey, (std::sync::Weak<[u8]>, Option<f32>)>) -> bool {
    match &sg.indirect {
        IndirectGuard::None => true,
        IndirectGuard::Unsafe => false,
        IndirectGuard::Checked(uses) => uses.iter().all(|use_| {
            use_.sources.iter().all(|src| match *src {
                AddressSource::Direct { slot } => slot_input_max(sub, slot, 255.0, bone_cache).is_some(),
                AddressSource::Linear { slot, factor_word } | AddressSource::Squared { slot, factor_word } => {
                    u.get(factor_word).is_some_and(|&bits| (0.0..=32.0).contains(&f32::from_bits(bits)))
                        && slot_input_max(sub, slot, 255.0, bone_cache).is_some()
                }
            })
        }),
    }
}

fn arc_bytes_eq(a: &Arc<[u8]>, b: &Arc<[u8]>) -> bool {
    Arc::ptr_eq(a, b) || a.as_ref() == b.as_ref()
}

fn arc_words_eq(a: &Arc<[u32]>, b: &Arc<[u32]>) -> bool {
    Arc::ptr_eq(a, b) || a.as_ref() == b.as_ref()
}

fn attributes_eq(a: &Attributes, b: &Attributes) -> bool {
    match (a, b) {
        (Attributes::Packed { bytes: ba, stride: sa }, Attributes::Packed { bytes: bb, stride: sb }) => sa == sb && ba == bb,
        (Attributes::Fetched { bytes: ba, slots: sa }, Attributes::Fetched { bytes: bb, slots: sb }) => sa == sb && ba == bb,
        (Attributes::Resident { arrays: aa, slots: sa, streamed: sta }, Attributes::Resident { arrays: ab, slots: sb, streamed: stb }) => {
            sta == stb && sa == sb && aa.len() == ab.len() && aa.iter().zip(ab.iter()).all(|(x, y)| arc_bytes_eq(x, y))
        }
        _ => false,
    }
}

fn shading_uniforms_match(
    sg: &ShaderGuard,
    sub_a: &Submit,
    ua: &[u32],
    ub: &[u32],
    bone_cache: &mut rustc_hash::FxHashMap<BoneCacheKey, (std::sync::Weak<[u8]>, Option<f32>)>,
) -> Result<(), String> {
    if ua.len() != ub.len() {
        return Err(format!("ulen {}!={}", ua.len(), ub.len()));
    }
    let mut ind_checked: Option<bool> = None;
    let mut check_ind = |cache: &mut _| -> bool { *ind_checked.get_or_insert_with(|| indirect_safe(sg, sub_a, ua, cache)) };
    let mut ind_regs: Option<Option<[bool; 96]>> = None;
    let mut check_ind_regs = |cache: &mut _| -> Option<[bool; 96]> {
        *ind_regs.get_or_insert_with(|| indirect_used_regs(sg, sub_a, ua, ub, cache))
    };
    for (n, (&p, &q)) in ua.iter().zip(ub.iter()).enumerate() {
        if p == q {
            continue;
        }
        if n < 384 && !sg.direct_used[n / 4] {
            if matches!(sg.indirect, IndirectGuard::None) {
                continue;
            }
            if let Some(used) = check_ind_regs(bone_cache) {
                if !used[n / 4] {
                    continue;
                }
            }
        }
        if sg.signed_zero_456 && (16..28).contains(&n) && (p << 1 == 0) && (q << 1 == 0) && check_ind(bone_cache) {
            continue;
        }
        // Pass 1 (ub) has eye=0.0, Pass 2 (ua) has eye=1.0; also tolerate symmetric check.
        if n == 31 && ((p == 1.0f32.to_bits() && q == 0) || (p == 0 && q == 1.0f32.to_bits())) {
            let w31_ok = match &sg.word31 {
                Word31Guard::Unused => true,
                Word31Guard::ZeroWhen(words) => words.iter().all(|&w| ua.get(w).is_some_and(|&bits| bits << 1 == 0) && ub.get(w).is_some_and(|&bits| bits << 1 == 0)),
                Word31Guard::Unsafe => false,
            };
            if w31_ok && check_ind(bone_cache) {
                continue;
            }
        }
        return Err(format!("u[{n}] {p:#x}!={q:#x} w31={:?} ind={} sz456={}", sg.word31, matches!(sg.indirect, IndirectGuard::Checked(_)), sg.signed_zero_456));
    }
    Ok(())
}

fn draw_jobs_match(
    programs: &HashMap<NonZeroU32, Program>,
    a: &DrawJob,
    b: &DrawJob,
    bone_cache: &mut rustc_hash::FxHashMap<BoneCacheKey, (std::sync::Weak<[u8]>, Option<f32>)>,
) -> Result<(), String> {
    if a.framebuffer != b.framebuffer || a.program != b.program || a.fingerprint != b.fingerprint {
        return Err("target/program".into());
    }
    if a.depth_range.0.to_bits() != b.depth_range.0.to_bits() || a.depth_range.1.to_bits() != b.depth_range.1.to_bits() {
        return Err("depth_range".into());
    }
    if a.scissor != b.scissor
        || a.color_mask != b.color_mask
        || a.blend != b.blend
        || a.depth != b.depth
        || a.depth_mask != b.depth_mask
        || a.stencil != b.stencil
        || a.bound != b.bound
        || a.cube != b.cube
        || a.vertex_array != b.vertex_array
        || a.shaded_array != b.shaded_array
        || a.targets != b.targets
        || a.sources != b.sources
        || a.shadow != b.shadow
    {
        return Err("state".into());
    }
    if !arc_words_eq(&a.uniforms, &b.uniforms) {
        let sg = programs.get(&a.program.0).map(|p| &p.guard);
        let check = match sg {
            Some(sg) => frag_uniforms_match(sg, &a.uniforms, &b.uniforms),
            None => Err("no_prog".into()),
        };
        if let Err(detail) = check {
            let stage = programs.get(&a.program.0).map(|p| p.stages).unwrap_or([0, 0]);
            return Err(format!(
                "frag_uniforms t={:?} v={:016x} f={:016x} {detail}",
                a.targets[0].map(|t| t.0.get()), stage[0], stage[1]
            ));
        }
    }
    match (&a.tables, &b.tables) {
        (None, None) => {}
        (Some((ia, la, ta)), Some((ib, lb, tb))) if ia == ib && la == lb && arc_bytes_eq(ta, tb) => {}
        _ => return Err("tables".into()),
    }
    match (&a.geometry, &b.geometry) {
        (Submit::Triangles { viewport: va, vertices: vea, count: ca }, Submit::Triangles { viewport: vb, vertices: veb, count: cb }) => {
            if va == vb && ca == cb && vea == veb { Ok(()) } else { Err("triangles".into()) }
        }
        (
            Submit::Shaded { viewport: va, cull: cula, uniforms: ua, attributes: atta, indices: idxa, count: ca, range: ra, resident_indices: ria, .. },
            Submit::Shaded { viewport: vb, cull: culb, uniforms: ub, attributes: attb, indices: idxb, count: cb, range: rb, resident_indices: rib, .. },
        ) => {
            if va != vb || cula != culb || ca != cb || ra != rb || idxa != idxb {
                return Err("geo_meta".into());
            }
            match (ria, rib) {
                (None, None) => {}
                (Some(x), Some(y)) if arc_bytes_eq(x, y) => {}
                _ => return Err("res_idx".into()),
            }
            if !attributes_eq(atta, attb) {
                return Err("attrs".into());
            }
            if arc_words_eq(ua, ub) {
                return Ok(());
            }
            let Some(program) = programs.get(&a.program.0) else { return Err("no_prog".into()) };
            shading_uniforms_match(&program.guard, &a.geometry, ua, ub, bone_cache)
                .map_err(|e| format!("stage={:016x} {e}", program.stages[0]))
        }
        _ => Err("geo_kind".into()),
    }
}

#[derive(Clone)]
struct TransferSig {
    program: glow::Program,
    source: glow::Texture,
    values: Vec<(&'static str, Vec<i32>)>,
    groups: (u32, u32),
    area: [i32; 4],
}

impl PartialEq for TransferSig {
    fn eq(&self, other: &Self) -> bool {
        self.program == other.program
            && self.source == other.source
            && self.groups == other.groups
            && self.area == other.area
            && self.values == other.values
    }
}

#[derive(Clone)]
enum HeldOp {
    Clear { tex: glow::Texture, kind: Kind, pixel: Vec<u8> },
    Draw(DrawJob),
    SmallTransfer { program: glow::Program, images: [glow::Texture; 2], values: Vec<(&'static str, Vec<i32>)>, groups: (u32, u32), area: [i32; 4] },
    FlipRects { src: glow::Texture, dst: glow::Texture, rects: Vec<[i32; 6]> },
    UploadTo { dst: glow::Texture, level: u32, layer: u32, rect: (u32, u32, u32, u32), data: Vec<u8> },
}

fn held_op_match(
    programs: &HashMap<NonZeroU32, Program>,
    a: &HeldOp,
    b: &HeldOp,
    bone_cache: &mut rustc_hash::FxHashMap<BoneCacheKey, (std::sync::Weak<[u8]>, Option<f32>)>,
) -> Result<(), String> {
    match (a, b) {
        (HeldOp::Clear { tex: t1, kind: k1, pixel: p1 }, HeldOp::Clear { tex: t2, kind: k2, pixel: p2 }) => {
            if t1 == t2 && k1 == k2 && p1 == p2 { Ok(()) } else { Err("clear".into()) }
        }
        (HeldOp::Draw(ja), HeldOp::Draw(jb)) => draw_jobs_match(programs, ja, jb, bone_cache),
        (
            HeldOp::SmallTransfer { program: p1, images: i1, values: v1, groups: g1, area: a1 },
            HeldOp::SmallTransfer { program: p2, images: i2, values: v2, groups: g2, area: a2 },
        ) => {
            if p1 == p2 && i1 == i2 && v1 == v2 && g1 == g2 && a1 == a2 { Ok(()) } else { Err("small_xfer".into()) }
        }
        (
            HeldOp::FlipRects { src: s1, dst: d1, rects: r1 },
            HeldOp::FlipRects { src: s2, dst: d2, rects: r2 },
        ) => {
            if s1 == s2 && d1 == d2 && r1 == r2 { Ok(()) } else { Err("flip_rects".into()) }
        }
        (
            HeldOp::UploadTo { dst: d1, level: l1, layer: y1, rect: r1, data: b1 },
            HeldOp::UploadTo { dst: d2, level: l2, layer: y2, rect: r2, data: b2 },
        ) => {
            if d1 == d2 && l1 == l2 && y1 == y2 && r1 == r2 && b1 == b2 { Ok(()) } else { Err("upload_to".into()) }
        }
        _ => Err("op_kind".into()),
    }
}

struct PassSnapshot {
    ops: Vec<HeldOp>,
    main_sig: TransferSig,
    mentioned: Vec<glow::Texture>,
}

impl PassSnapshot {
    fn mentions_tex(&self, tex: glow::Texture) -> bool {
        self.mentioned.contains(&tex)
    }
}

#[derive(Default)]
struct Guard {
    effective_tables: Option<(u64, u64, std::sync::Arc<[u8]>)>,
    recording: bool,
    holding: bool,
    rec: Vec<HeldOp>,
    last: Option<PassSnapshot>,
    held: Vec<HeldOp>,
    serial: usize,
    skips: u64,
    mismatches: u64,
    drains: u64,
    bone_cache: rustc_hash::FxHashMap<BoneCacheKey, (std::sync::Weak<[u8]>, Option<f32>)>,
}

fn push_unique_tex(list: &mut Vec<glow::Texture>, tex: glow::Texture) {
    if !list.contains(&tex) {
        list.push(tex);
    }
}

impl Guard {
    fn reset_rec(&mut self) {
        self.rec.clear();
        self.recording = false;
    }

    fn touches_tex(job: &DrawJob, tex: glow::Texture) -> bool {
        job.bound.iter().any(|b| b.0 == tex) || job.cube.is_some_and(|b| b.0 == tex)
    }

    fn is_valid_pass1(ops: &[HeldOp], main_src: glow::Texture, visible_dst: glow::Texture) -> Option<Vec<glow::Texture>> {
        let mut initialized: Vec<glow::Texture> = Vec::new();
        let mut written: Vec<glow::Texture> = Vec::new();
        let mut read_before_init: Vec<glow::Texture> = Vec::new();
        let mut small_dsts: Vec<glow::Texture> = Vec::new();
        let mut all_tex: Vec<glow::Texture> = Vec::new();
        let mut has_lens = false;
        // Normalize inherited lookup tables before comparing draws. If a pass
        // changes tables, require a known binding on
        // its first draw. The second
        // pass must match every update (id and bytes) in draw_jobs_match.
        let mut jobs = ops.iter().filter_map(|op| match op {
            HeldOp::Draw(j) => Some(j),
            _ => None,
        });
        if jobs.next()?.tables.is_none() && jobs.any(|j| j.tables.is_some()) {
            return None;
        }
        let mut saw_main_draw = false;
        for op in ops {
            match op {
                HeldOp::Clear { tex, .. } => {
                    if read_before_init.contains(tex) || small_dsts.contains(tex) {
                        return None;
                    }
                    push_unique_tex(&mut initialized, *tex);
                    push_unique_tex(&mut written, *tex);
                    push_unique_tex(&mut all_tex, *tex);
                }
                HeldOp::Draw(j) => {
                    if j.targets[0].is_none() || j.shadow.is_some() {
                        return None;
                    }
                    for t in j.targets.into_iter().flatten() {
                        if !initialized.contains(&t) || read_before_init.contains(&t) || Self::touches_tex(j, t) {
                            return None;
                        }
                        push_unique_tex(&mut written, t);
                        push_unique_tex(&mut all_tex, t);
                    }
                    for s in j.bound.iter().map(|b| b.0).chain(j.cube.map(|b| b.0)) {
                        push_unique_tex(&mut all_tex, s);
                        if !initialized.contains(&s) && !small_dsts.contains(&s) {
                            push_unique_tex(&mut read_before_init, s);
                        }
                    }
                    if j.targets[0] == Some(main_src) {
                        saw_main_draw = true;
                    }
                }
                HeldOp::SmallTransfer { images: [src, dst], .. } => {
                    if src == dst || read_before_init.contains(dst) || written.contains(dst) {
                        return None;
                    }
                    push_unique_tex(&mut all_tex, *src);
                    push_unique_tex(&mut all_tex, *dst);
                    if !initialized.contains(src) && !small_dsts.contains(src) {
                        push_unique_tex(&mut read_before_init, *src);
                    }
                    push_unique_tex(&mut written, *dst);
                    push_unique_tex(&mut small_dsts, *dst);
                }
                HeldOp::FlipRects { src, dst, .. } => {
                    if src == dst || read_before_init.contains(dst) || small_dsts.contains(dst) {
                        return None;
                    }
                    push_unique_tex(&mut all_tex, *src);
                    push_unique_tex(&mut all_tex, *dst);
                    if !initialized.contains(src) && !small_dsts.contains(src) {
                        push_unique_tex(&mut read_before_init, *src);
                    }
                    push_unique_tex(&mut initialized, *dst);
                    push_unique_tex(&mut written, *dst);
                    has_lens = true;
                }
                HeldOp::UploadTo { dst, .. } => {
                    if read_before_init.contains(dst) || small_dsts.contains(dst) {
                        return None;
                    }
                    push_unique_tex(&mut all_tex, *dst);
                    push_unique_tex(&mut initialized, *dst);
                    push_unique_tex(&mut written, *dst);
                }
            }
        }
        let lens_shape = ops.iter().any(|op| matches!(op,
            HeldOp::SmallTransfer { area: [0, 0, w, h], .. } if *w > 0 && *w < 400 && *w * 5 == *h * 3
        ));
        if lens_shape && has_lens && saw_main_draw && !small_dsts.is_empty() && initialized.contains(&main_src) && !written.contains(&visible_dst) {
            push_unique_tex(&mut all_tex, visible_dst);
            Some(all_tex)
        } else {
            None
        }
    }
}


fn guard_quiet() -> bool {
    static Q: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *Q.get_or_init(|| std::env::var_os("YW_GUARD_QUIET").is_some())
}

fn guard_verbose() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var_os("YW_GUARD_VERBOSE").is_some())
}

impl VkExec {
    fn guard_active(&mut self) -> bool {
        self.guarding
    }
}

impl VkExec {
    fn replay_held_op(&mut self, op: HeldOp) -> Result<(), String> {
        match op {
            HeldOp::Clear { tex, kind, pixel } => {
                self.release()?;
                self.clear(tex, kind, &pixel);
                Ok(())
            }
            HeldOp::Draw(job) => self.draw(job),
            HeldOp::SmallTransfer { program, images, values, groups, area } => {
                self.release()?;
                let refs: Vec<(&str, &[i32])> = values.iter().map(|(k, v)| (*k, v.as_slice())).collect();
                self.dispatch(program, images, &refs, groups, area)
            }
            HeldOp::FlipRects { src, dst, rects } => {
                self.release()?;
                self.flip_rects(src, dst, &rects)
            }
            HeldOp::UploadTo { dst, level, layer, rect, data } => {
                self.release()?;
                self.upload_to(dst, level, layer, rect, &data)
            }
        }
    }

    fn drain_guard_ops(&mut self, reason: &str) {
        if self.guard.holding {
            let held = std::mem::take(&mut self.guard.held);
            if !held.is_empty() {
                self.guard.drains += 1;
                if (!guard_quiet() && self.guard.serial < 32) || (reason != "mismatch" && self.guard.drains <= 8) || guard_verbose() {
                    log::info!("GUARD2 drain#{} n={} reason={reason}", self.guard.drains, held.len());
                }
                for op in held {
                    if let Err(e) = self.replay_held_op(op) {
                        log::error!("GUARD2 replay error: {e}");
                    }
                }
            }
            self.guard.holding = false;
            self.guard.last = None;
        }
        self.guard.reset_rec();
    }

    fn cancel_guard(&mut self) {
        if guard_verbose() && (self.guard.holding || self.guard.recording) {
            log::info!("GUARD2 cancel_guard holding={} held={} rec={}", self.guard.holding, self.guard.held.len(), self.guard.rec.len());
        }
        self.drain_guard_ops("unguarded_vk");
    }

    fn cancel_guard_at(&mut self, loc: &std::panic::Location<'_>) {
        if guard_verbose() && (self.guard.holding || self.guard.recording) {
            log::info!("GUARD2 cancel_guard at {}:{} holding={} held={} rec={}", loc.file(), loc.line(), self.guard.holding, self.guard.held.len(), self.guard.rec.len());
        }
        self.drain_guard_ops("unguarded_vk");
    }

    fn cancel_guard_if_held(&mut self, reason: &str) {
        if self.guard.holding && !self.guard.held.is_empty() {
            self.drain_guard_ops(reason);
        } else if !self.guard.holding {
            if guard_verbose() && self.guard.recording && !self.guard.rec.is_empty() {
                log::info!("GUARD2 reset_rec reason={reason} rec={}", self.guard.rec.len());
            }
            self.guard.reset_rec();
        }
    }

    pub(super) fn guard_send(&mut self) -> Result<(), String> {
        if self.guard_active() {
            self.cancel_guard_if_held("send");
        }
        self.send()
    }

    pub(super) fn guard_apply_clears(&mut self, only: Option<glow::Texture>) {
        if self.guard_active() {
            let has_pending = match only {
                Some(o) => self.clears.iter().any(|(t, ..)| *t == o.0)
                    || (self.guard.holding && self.guard.held.iter().any(|op| matches!(op, HeldOp::Clear { tex, .. } if *tex == o))),
                None => !self.clears.is_empty()
                    || (self.guard.holding && self.guard.held.iter().any(|op| matches!(op, HeldOp::Clear { .. }))),
            };
            if has_pending {
                self.cancel_guard_if_held("apply_clears");
            }
        }
        self.apply_clears(only);
    }

    pub(super) fn guard_read_later(&mut self, texture: glow::Texture) -> Result<Read, String> {
        if self.guard_active() {
            self.cancel_guard_if_held("read_later");
        }
        self.read_later(texture)
    }

    pub(super) fn guard_draw_plane(&mut self, texture: glow::Texture, plane: glow::Texture) -> Result<Read, String> {
        if self.guard_active() {
            self.cancel_guard_if_held("draw_plane");
        }
        self.draw_plane(texture, plane)
    }

    #[cfg(target_os = "linux")]
    pub(super) fn guard_scanout_vop2(&mut self, screens: [glow::Texture; 2], dests: [glow::Texture; 2], exts: [(u32, u32); 2], rects: [[i32; 4]; 2], bgr: bool) -> Result<Option<Read>, String> {
        if self.guard_active() {
            self.cancel_guard_if_held("scanout_vop2");
        }
        self.scanout_vop2(screens, dests, exts, rects, bgr)
    }

    fn guard_push_op(&mut self, op: HeldOp) -> Result<bool, String> {
        if !self.guard_active() {
            return Ok(false);
        }
        if self.guard.holding {
            let idx = self.guard.held.len();
                        let check = match self.guard.last.as_ref().and_then(|snap| snap.ops.get(idx)) {
                Some(expected) => held_op_match(&self.programs, &op, expected, &mut self.guard.bone_cache),
                None => Err(format!("extra_op@{idx}")),
            };
            match check {
                Ok(()) => {
                    self.guard.held.push(op);
                    return Ok(true);
                }
                Err(why) => {
                    self.guard.mismatches += 1;
                    let mm = self.guard.mismatches;
                    let serial = self.guard.serial + 1;
                    if mm <= 8 || mm.is_multiple_of(150) || guard_verbose() {
                        log::info!("GUARD2 mismatch#{mm} pair={serial} op={idx} {why}");
                    }
                    self.guard.held.push(op);
                    self.drain_guard_ops("mismatch");
                    return Ok(true);
                }
            }
        }
        if self.guard.recording {
            if self.guard.rec.len() < GUARD_MAX_OPS {
                self.guard.rec.push(op);
            } else {
                self.guard.reset_rec();
            }
        }
        Ok(false)
    }

    pub(super) fn guard_clear(&mut self, tex: glow::Texture, kind: Kind, pixel: &[u8]) {
        if !self.guard_active() {
            self.clear(tex, kind, pixel);
            return;
        }
        if !self.guard.holding && !self.guard.recording {
            self.guard.recording = true;
            self.guard.rec.clear();
        }
        let op = HeldOp::Clear { tex, kind, pixel: pixel.to_vec() };
        match self.guard_push_op(op) {
            Ok(true) => {}
            _ => self.clear(tex, kind, pixel),
        }
    }

    pub(super) fn edge_guard(&mut self, src: glow::Texture, dst: glow::Texture, rect: [i32; 6]) -> Result<(), String> {
        if !self.guard_active() {
            return self.copy_rects(src, dst, &[rect]);
        }
        if self.guard.holding {
            let safe = self.guard.held.is_empty() && self.guard.last.as_ref().is_some_and(|s| !s.mentions_tex(dst));
            if !safe {
                self.cancel_guard();
            }
        } else if self.guard.recording {
            self.guard.reset_rec();
        }
        self.copy_rects(src, dst, &[rect])
    }

    fn guard_draw(&mut self, mut job: DrawJob) -> Result<(), String> {
        if !self.guard_active() {
            return self.draw(job);
        }
        if job.tables.is_some() {
            self.guard.effective_tables = job.tables.clone();
        } else if self.guard.holding || self.guard.recording {
            job.tables = self.guard.effective_tables.clone();
        }
        if !self.held.is_empty() {
            self.cancel_guard();
            return self.draw(job);
        }
        if self.guard.holding {
            let op = HeldOp::Draw(job);
            if self.guard_push_op(op)? {
                return Ok(());
            }
            unreachable!("guard_push_op always returns Ok(true) when holding");
        }
        if self.guard.recording {
            if self.guard.rec.len() < GUARD_MAX_OPS && job.shadow.is_none() {
                self.guard.rec.push(HeldOp::Draw(job.clone()));
            } else {
                self.guard.reset_rec();
            }
        }
        self.draw(job)
    }

    pub(super) fn guard_flip_rects(&mut self, src: glow::Texture, dst: glow::Texture, rects: &[[i32; 6]]) -> Result<(), String> {
        if !self.guard_active() {
            self.release()?;
            return self.flip_rects(src, dst, rects);
        }
        let op = HeldOp::FlipRects { src, dst, rects: rects.to_vec() };
        if self.guard.holding {
            if self.guard_push_op(op)? {
                return Ok(());
            }
            return Ok(());
        } else if self.guard.recording {
            if self.guard.rec.len() < GUARD_MAX_OPS {
                self.guard.rec.push(op);
            } else {
                self.guard.reset_rec();
            }
        }
        self.release()?;
        self.flip_rects(src, dst, rects)
    }

    pub(super) fn guard_upload_to(&mut self, dst: glow::Texture, level: u32, layer: u32, rect: (u32, u32, u32, u32), data: &[u8]) -> Result<(), String> {
        if !self.guard_active() {
            self.release()?;
            return self.upload_to(dst, level, layer, rect, data);
        }
        let op = HeldOp::UploadTo { dst, level, layer, rect, data: data.to_vec() };
        if self.guard.holding {
            if self.guard_push_op(op)? {
                return Ok(());
            }
            return Ok(());
        } else if self.guard.recording {
            if self.guard.rec.len() < GUARD_MAX_OPS {
                self.guard.rec.push(op);
            } else {
                self.guard.reset_rec();
            }
        }
        self.release()?;
        self.upload_to(dst, level, layer, rect, data)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn guard_transfer_op(
        &mut self,
        program: glow::Program,
        images: [glow::Texture; 2],
        values: &[(&'static str, Vec<i32>)],
        groups: (u32, u32),
        area: [i32; 4],
        screen: Option<usize>,
        single_part: bool,
        _out_addr: u32,
    ) -> Result<bool, String> {
        if !self.guard_active() {
            return Ok(false);
        }
        if !single_part {
            self.cancel_guard();
            return Ok(false);
        }
        let [source, dst] = images;
        if self.guard.holding {
            let snap_main = self.guard.last.as_ref().map(|s| s.main_sig.source);
            if screen.is_none() && snap_main == Some(source) {
                self.guard.serial += 1;
                let serial = self.guard.serial;
                let sig = TransferSig { program, source, values: values.to_vec(), groups, area };
                let (ok, reason) = {
                    let snap = self.guard.last.as_ref().unwrap();
                    if snap.mentions_tex(dst) {
                        (false, "aliased_dst")
                    } else if self.guard.held.len() != snap.ops.len() {
                        (false, "op_count")
                    } else if sig != snap.main_sig {
                        (false, "main_sig")
                    } else if !self.held.is_empty() {
                        (false, "pending_draws")
                    } else if self.fault && serial % 7 == 0 {
                        (false, "fault_inject")
                    } else {
                        (true, "ok")
                    }
                };
                if ok {
                    let mut small_draws = 0usize;
                    let mut main_draws = 0usize;
                    let mut lens_ops = 0usize;
                    let mut small_xfer = 0usize;
                    for op in self.guard.held.drain(..) {
                        match op {
                            HeldOp::Draw(j) if j.targets[0] == Some(source) => main_draws += 1,
                            HeldOp::Draw(_) => small_draws += 1,
                            HeldOp::FlipRects { .. } => lens_ops += 1,
                            HeldOp::UploadTo { .. } => {}
                            HeldOp::SmallTransfer { .. } => small_xfer += 1,
                            HeldOp::Clear { .. } => {}
                        }
                    }
                    self.guard.skips += 1;
                    self.guard.holding = false;
                    self.guard.last = None;
                    self.guard.reset_rec();
                    if !guard_quiet() || guard_verbose() {
                        log::info!("GUARD2 pair={serial} skip=true small_draws={small_draws} main_draws={main_draws} lens={lens_ops} small_xfer={small_xfer} inject=false");
                    } else if self.guard.skips == 1 || self.guard.skips.is_multiple_of(300) {
                        log::info!("GUARD2 stats skips={} mismatches={} drains={} (last: small={} main={})", self.guard.skips, self.guard.mismatches, self.guard.drains, small_draws, main_draws);
                    }
                    // Pass 2's MainTransfer targets an unshown right-eye buffer (screen == None)
                    // with identical source & sig to Pass 1; skip the redundant 480x800 dispatch
                    // unless ZAKURO_GUARD_KEEP_RIGHT_XFER is set.
                    let skip_right_xfer = std::env::var_os("ZAKURO_GUARD_KEEP_RIGHT_XFER").is_none();
                    return Ok(skip_right_xfer);
                } else {
                    let inject = reason == "fault_inject";
                    if !guard_quiet() || guard_verbose() {
                        log::info!("GUARD2 pair={serial} skip=false reason={reason} held={} inject={inject}", self.guard.held.len());
                    }
                    self.drain_guard_ops(reason);
                    return Ok(false);
                }
            } else {
                let op = HeldOp::SmallTransfer { program, images, values: values.to_vec(), groups, area };
                return self.guard_push_op(op);
            }
        }
        if screen == Some(0) {
            if self.guard.recording {
                if let Some(mentioned) = Guard::is_valid_pass1(&self.guard.rec, source, dst) {
                    let rec = std::mem::take(&mut self.guard.rec);
                    self.guard.recording = false;
                    self.guard.last = Some(PassSnapshot {
                        ops: rec,
                        main_sig: TransferSig { program, source, values: values.to_vec(), groups, area },
                        mentioned,
                    });
                    self.guard.holding = true;
                    self.guard.held.clear();
                } else {
                    if guard_verbose() {
                        let (mut n_clr, mut n_drw, mut n_st, mut n_fl) = (0, 0, 0, 0);
                        for op in &self.guard.rec {
                            match op {
                                HeldOp::Clear { .. } => n_clr += 1,
                                HeldOp::Draw(_) => n_drw += 1,
                                HeldOp::SmallTransfer { .. } => n_st += 1,
                                HeldOp::FlipRects { .. } => n_fl += 1,
                                HeldOp::UploadTo { .. } => {},
                            }
                        }
                        log::info!("GUARD2 invalid_pass1 ops={} (clr={n_clr} drw={n_drw} st={n_st} fl={n_fl}) main_src={} dst={}", self.guard.rec.len(), source.0.get(), dst.0.get());
                    }
                    self.guard.reset_rec();
                }
            }
            return Ok(false);
        }
        if screen == Some(1) {
            self.guard.reset_rec();
            return Ok(false);
        }
        if self.guard.recording {
            if self.guard.rec.len() < GUARD_MAX_OPS {
                self.guard.rec.push(HeldOp::SmallTransfer { program, images, values: values.to_vec(), groups, area });
            } else {
                self.guard.reset_rec();
            }
        }
        Ok(false)
    }
}

#[cfg(test)]
mod guard_v075_tests {
    use super::*;

    #[test]
    fn analyzes_v075_inline_vertex_glsl_for_w31_and_indirect() {
        let vs = r#"
void run() {
    vec4 v4 = inputs[base + 4u];
    vec4 v8 = inputs[base + 8u];
    vec4 temp5 = vec4(0.0);
    vec4 temp7 = vec4(0.0);
    {
        vec4 a = v8.xxxx;
        address.x = to_int(a.x);
    }
    vec4 at1 = uniform_at(19 + address.x);
    temp5 = floats[7].wwww;
    temp5.xz = (-floats[92].zzzz + temp5.xzzz).xz;
    temp7 = (floats[18] * temp5);
    temp5 = v4;
    output0 = temp7 + at1;
}
"#;
        let sg = analyze_shaders(vs, "layout(constant_id = 29) const uint DYNAMIC = 0u;\n");
        assert!(sg.static_frag, "expected static_frag=true for v0.7.5 fragment shader");
        assert!(matches!(sg.indirect, IndirectGuard::Checked(_)), "expected Checked indirect, got {:?}", sg.indirect);
        assert_eq!(sg.word31, Word31Guard::ZeroWhen(vec![72, 73, 74, 75]), "expected ZeroWhen([72..76]), got {:?}", sg.word31);
    }
}
