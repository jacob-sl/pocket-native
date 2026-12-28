// RK3568 VOP2 hardware-scaled direct scanout for RG DS Plus.
// Uses Esmart0 (plane 47) + Esmart1 (plane 53) with XB24 (RGBA8) buffers at
// native rendered resolution (e.g. 800x480 + 640x480 at 2x), letting VOP2
// scale 800x480 -> 1024x614 (top) and 640x480 -> 1024x768 (bottom) in hardware.
use super::*;
use std::os::fd::{FromRawFd, OwnedFd};
use std::sync::atomic::{AtomicU32, Ordering::Relaxed};

static TOP: AtomicU32 = AtomicU32::new(0);
static BOTTOM: AtomicU32 = AtomicU32::new(0);

const OVERLAY_PLANES: [u32; 2] = [47, 53]; // Esmart0, Esmart1
const PRIMARY_PLANES: [u32; 2] = [35, 41]; // Smart0, Smart1
const DRM_FORMAT_XBGR8888: u32 = u32::from_le_bytes(*b"XB24");
const DRM_FORMAT_XRGB8888: u32 = u32::from_le_bytes(*b"XR24");
const DRM_MODE_PAGE_FLIP_EVENT: u32 = 0x01;
const DRM_MODE_ATOMIC_TEST_ONLY: u32 = 0x0100;
const DRM_MODE_ATOMIC_NONBLOCK: u32 = 0x0200;

pub(super) extern "C" fn event(fd: i32, seq: u32, sec: u32, us: u32, crtc: u32, data: *mut c_void) {
    let tag = if data.addr() != 3 {
        data.addr()
    } else if crtc == TOP.load(Relaxed) {
        1
    } else if crtc == BOTTOM.load(Relaxed) {
        2
    } else {
        return;
    };
    flipped(fd, seq, sec, us, std::ptr::without_provenance_mut(tag));
}

#[derive(Clone, Copy)]
struct PlaneProps {
    id: u32,
    fb_id: u32,
    crtc_id: u32,
    src_x: u32,
    src_y: u32,
    src_w: u32,
    src_h: u32,
    crtc_x: u32,
    crtc_y: u32,
    crtc_w: u32,
    crtc_h: u32,
}

pub(in super::super) struct Slot {
    top_fb: u32,
    bot_fb: u32,
    top_tex: glow::Texture,
    bot_tex: glow::Texture,
    top_ext: (u32, u32),
    bot_ext: (u32, u32),
}

#[derive(Default)]
pub(super) struct Pool {
    slots: Vec<Arc<Slot>>,
    overlays: Option<[PlaneProps; 2]>,
    top_primary: Option<(u32, u32)>, // (plane_id, fb_id_prop)
    black_fb: u32,
    bar_hash: Option<u64>,
    bar_fb: u32,
    bar_bo: Option<*mut c_void>,
    retiring_bar_bo: Option<*mut c_void>,
    bgr_swizzle: bool,
    pub(super) overlay_active: bool,
    pub(super) disabled: bool,
}

fn release_retiring_bar(k: &mut Kms) {
    if let Some(bo) = k.scan.retiring_bar_bo.take() {
        let _: Result<(), String> = (|| unsafe {
            call!(k.gbm, "gbm_surface_release_buffer", fn(*mut c_void, *mut c_void) -> (), k.surface, bo);
            Ok(())
        })();
    }
}

fn overlay_fit_and_space(ov: &crate::Overlay, fit: Fit, layout: (i32, i32)) -> (Fit, (i32, i32)) {
    if ov.whole {
        (fit, layout)
    } else {
        let down = if stacked() || layout.1 > layout.0 { 0 } else { (layout.1 - 480) / 2 };
        (fit.inset((layout.0 - 640) / 2, down), (640, 480))
    }
}

fn is_letterbox_overlay(ov: &crate::Overlay, fit: Fit, layout: (i32, i32)) -> bool {
    if ov.bottom {
        return false;
    }
    let (ov_fit, _) = overlay_fit_and_space(ov, fit, layout);
    for mesh in &ov.meshes {
        for v in &mesh.vertices {
            let py = ov_fit.top + v.position[1] * ov_fit.scale;
            let in_top_strip = py >= -1.0 && py <= 77.5;
            let in_bot_strip = py >= 690.5 && py <= 768.5;
            if !in_top_strip && !in_bot_strip {
                return false;
            }
        }
    }
    true
}

fn overlay_hash(ov: &crate::Overlay) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    let mut mix = |bytes: &[u8]| {
        for &b in bytes {
            h ^= b as u64;
            h = h.wrapping_mul(0x100000001b3);
        }
    };
    mix(&(ov.meshes.len() as u64).to_le_bytes());
    for mesh in &ov.meshes {
        mix(&mesh.texture.to_le_bytes());
        for c in mesh.clip {
            mix(&c.to_le_bytes());
        }
        mix(&(mesh.vertices.len() as u64).to_le_bytes());
        let vbytes = unsafe {
            std::slice::from_raw_parts(
                mesh.vertices.as_ptr().cast::<u8>(),
                std::mem::size_of_val(mesh.vertices.as_slice()),
            )
        };
        mix(vbytes);
        let ibytes = unsafe {
            std::slice::from_raw_parts(
                mesh.indices.as_ptr().cast::<u8>(),
                std::mem::size_of_val(mesh.indices.as_slice()),
            )
        };
        mix(ibytes);
    }
    h
}

unsafe fn lock_bar_fb(k: &Kms) -> Result<(*mut c_void, u32), String> {
    let bo = call!(k.gbm, "gbm_surface_lock_front_buffer", fn(*mut c_void) -> *mut c_void, k.surface);
    if bo.is_null() {
        return Err("no front buffer for VOP2 status bar".into());
    }
    let mut fb = call!(k.gbm, "gbm_bo_get_user_data", fn(*mut c_void) -> *mut c_void, bo).addr() as u32;
    if fb == 0 {
        extern "C" fn gone(_bo: *mut c_void, _data: *mut c_void) {}
        let handle = call!(k.gbm, "gbm_bo_get_handle", fn(*mut c_void) -> u64, bo) as u32;
        let stride = call!(k.gbm, "gbm_bo_get_stride", fn(*mut c_void) -> u32, bo);
        let (width, height) = k.size();
        let added = call!(
            k.drm,
            "drmModeAddFB",
            fn(i32, u32, u32, u8, u8, u32, u32, *mut u32) -> i32,
            k.fd,
            width as u32,
            height as u32,
            24,
            32,
            stride,
            handle,
            &mut fb
        );
        if added != 0 {
            call!(k.gbm, "gbm_surface_release_buffer", fn(*mut c_void, *mut c_void) -> (), k.surface, bo);
            return Err("could not make VOP2 status bar framebuffer".into());
        }
        call!(
            k.gbm,
            "gbm_bo_set_user_data",
            fn(*mut c_void, *mut c_void, extern "C" fn(*mut c_void, *mut c_void)) -> (),
            bo,
            std::ptr::without_provenance_mut(fb as usize),
            gone
        );
    }
    Ok((bo, fb))
}

// SAFETY: DRM calls run on the display thread with the open Kms fd.
unsafe fn alloc_dumb_fb(k: &Kms, width: u32, height: u32, fourcc: u32, export_vk: bool) -> Result<(u32, Option<glow::Texture>), String> {
    #[repr(C)]
    #[derive(Default)]
    struct Create {
        height: u32,
        width: u32,
        bits: u32,
        flags: u32,
        handle: u32,
        pitch: u32,
        size: u64,
    }
    #[repr(C)]
    struct Prime {
        handle: u32,
        flags: u32,
        fd: i32,
    }
    let mut c = Create { width, height, bits: 32, ..Default::default() };
    if libc::ioctl(k.fd, 0xC020_64B2u32 as _, &mut c) != 0 {
        return Err(format!("dumb alloc {width}x{height} failed"));
    }
    let mut fb = 0u32;
    let res = (|| {
        let handles = [c.handle, 0, 0, 0];
        let pitches = [c.pitch, 0, 0, 0];
        let offsets = [0u32; 4];
        if call!(
            k.drm,
            "drmModeAddFB2",
            fn(i32, u32, u32, u32, *const u32, *const u32, *const u32, *mut u32, u32) -> i32,
            k.fd,
            c.width,
            c.height,
            fourcc,
            handles.as_ptr(),
            pitches.as_ptr(),
            offsets.as_ptr(),
            &mut fb,
            0
        ) != 0
        {
            return Err(format!("drmModeAddFB2 {width}x{height} fourcc={fourcc:#x} failed"));
        }
        let tex = if export_vk {
            let mut p = Prime {
                handle: c.handle,
                flags: (libc::O_CLOEXEC | libc::O_RDWR) as u32,
                fd: -1,
            };
            if libc::ioctl(k.fd, 0xC00C_642Du32 as _, &mut p) != 0 || p.fd < 0 {
                return Err("scanout prime export failed".into());
            }
            let file = OwnedFd::from_raw_fd(p.fd);
            Some(vk(|v| v.plane((c.width, c.height), file, c.pitch))?)
        } else {
            None
        };
        Ok((fb, tex))
    })();
    libc::ioctl(k.fd, 0xC004_64B4u32 as _, &mut c.handle);
    if res.is_err() && fb != 0 {
        call!(k.drm, "drmModeRmFB", fn(i32, u32) -> i32, k.fd, fb);
    }
    res
}

unsafe fn allocate_slot(k: &Kms, top_ext: (u32, u32), bot_ext: (u32, u32), fourcc: u32) -> Result<Slot, String> {
    let (top_fb, top_tex) = alloc_dumb_fb(k, top_ext.0, top_ext.1, fourcc, true)?;
    let (bot_fb, bot_tex) = match alloc_dumb_fb(k, bot_ext.0, bot_ext.1, fourcc, true) {
        Ok(ok) => ok,
        Err(e) => {
            call!(k.drm, "drmModeRmFB", fn(i32, u32) -> i32, k.fd, top_fb);
            return Err(e);
        }
    };
    Ok(Slot {
        top_fb,
        bot_fb,
        top_tex: top_tex.expect("exported"),
        bot_tex: bot_tex.expect("exported"),
        top_ext,
        bot_ext,
    })
}

unsafe fn query_plane_props(k: &Kms, id: u32) -> Result<(PlaneProps, u32, u64), String> {
    let obj = call!(
        k.drm,
        "drmModeObjectGetProperties",
        fn(i32, u32, u32) -> *mut DrmModeObjectProperties,
        k.fd,
        id,
        0xeeee_eeee
    );
    if obj.is_null() {
        return Err(format!("missing plane {id}"));
    }
    let mut p = PlaneProps {
        id,
        fb_id: 0,
        crtc_id: 0,
        src_x: 0,
        src_y: 0,
        src_w: 0,
        src_h: 0,
        crtc_x: 0,
        crtc_y: 0,
        crtc_w: 0,
        crtc_h: 0,
    };
    let mut cur_crtc = 0u32;
    let mut ptype = 0u64;
    for i in 0..(*obj).count_props as usize {
        let prop = call!(
            k.drm,
            "drmModeGetProperty",
            fn(i32, u32) -> *mut DrmModeProperty,
            k.fd,
            *(*obj).props.add(i)
        );
        if prop.is_null() {
            continue;
        }
        let val = *(*obj).prop_values.add(i);
        let pid = (*prop).prop_id;
        let name = &(*prop).name;
        if name.starts_with(b"FB_ID\0") { p.fb_id = pid; }
        else if name.starts_with(b"CRTC_ID\0") { p.crtc_id = pid; cur_crtc = val as u32; }
        else if name.starts_with(b"SRC_X\0") { p.src_x = pid; }
        else if name.starts_with(b"SRC_Y\0") { p.src_y = pid; }
        else if name.starts_with(b"SRC_W\0") { p.src_w = pid; }
        else if name.starts_with(b"SRC_H\0") { p.src_h = pid; }
        else if name.starts_with(b"CRTC_X\0") { p.crtc_x = pid; }
        else if name.starts_with(b"CRTC_Y\0") { p.crtc_y = pid; }
        else if name.starts_with(b"CRTC_W\0") { p.crtc_w = pid; }
        else if name.starts_with(b"CRTC_H\0") { p.crtc_h = pid; }
        else if name.starts_with(b"type\0") { ptype = val; }
        call!(k.drm, "drmModeFreeProperty", fn(*mut DrmModeProperty) -> (), prop);
    }
    call!(k.drm, "drmModeFreeObjectProperties", fn(*mut DrmModeObjectProperties) -> (), obj);
    Ok((p, cur_crtc, ptype))
}

unsafe fn add_overlay_props(
    k: &Kms,
    req: *mut c_void,
    p: PlaneProps,
    crtc: u32,
    fb: u32,
    src: (u32, u32),
    dst: [i32; 4],
) -> Result<(), String> {
    let pairs: [(u32, u64); 10] = [
        (p.fb_id, fb as u64),
        (p.crtc_id, crtc as u64),
        (p.src_x, 0),
        (p.src_y, 0),
        (p.src_w, (src.0 as u64) << 16),
        (p.src_h, (src.1 as u64) << 16),
        (p.crtc_x, dst[0] as u64),
        (p.crtc_y, dst[1] as u64),
        (p.crtc_w, dst[2] as u64),
        (p.crtc_h, dst[3] as u64),
    ];
    for (prop, val) in pairs {
        if call!(
            k.drm,
            "drmModeAtomicAddProperty",
            fn(*mut c_void, u32, u32, u64) -> i32,
            req,
            p.id,
            prop,
            val
        ) < 0
        {
            return Err("drmModeAtomicAddProperty overlay failed".into());
        }
    }
    Ok(())
}

unsafe fn commit_panel(
    k: &Kms,
    overlay: PlaneProps,
    crtc: u32,
    fb: u32,
    src: (u32, u32),
    dst: [i32; 4],
    primary_black: Option<(u32, u32, u32)>,
    flags: u32,
    tag: usize,
) -> Result<i32, String> {
    let req = call!(k.drm, "drmModeAtomicAlloc", fn() -> *mut c_void,);
    if req.is_null() {
        return Err("drmModeAtomicAlloc failed".into());
    }
    let res = (|| {
        if let Some((pid, fb_prop, black_fb)) = primary_black {
            if call!(
                k.drm,
                "drmModeAtomicAddProperty",
                fn(*mut c_void, u32, u32, u64) -> i32,
                req,
                pid,
                fb_prop,
                black_fb as u64
            ) < 0
            {
                return Err("atomic primary black FB_ID failed".into());
            }
        }
        add_overlay_props(k, req, overlay, crtc, fb, src, dst)?;
        let rc = call!(
            k.drm,
            "drmModeAtomicCommit",
            fn(i32, *mut c_void, u32, *mut c_void) -> i32,
            k.fd,
            req,
            flags,
            std::ptr::without_provenance_mut(tag)
        );
        Ok(rc)
    })();
    call!(k.drm, "drmModeAtomicFree", fn(*mut c_void) -> (), req);
    res
}

/// Disable Esmart0/1 overlays synchronously so GLES primary planes are visible cleanly.
pub(super) fn deactivate(k: &mut Kms) {
    release_retiring_bar(k);
    k.scan.bar_hash = None;
    k.scan.bar_fb = 0;
    if let Some(bo) = k.scan.bar_bo.take() {
        if matches!(k.shown, Some(Front::Gbm(_))) {
            let _: Result<(), String> = (|| unsafe {
                call!(k.gbm, "gbm_surface_release_buffer", fn(*mut c_void, *mut c_void) -> (), k.surface, bo);
                Ok(())
            })();
        } else {
            // Keep bar_bo pinned in k.shown until the next GLES flip retires it.
            k.shown = Some(Front::Gbm(bo));
        }
    }
    if !k.scan.overlay_active {
        return;
    }
    k.scan.overlay_active = false;
    let Some(overlays) = k.scan.overlays else { return };
    let _: Result<(), String> = (|| unsafe {
        let req = call!(k.drm, "drmModeAtomicAlloc", fn() -> *mut c_void,);
        if req.is_null() { return Ok(()); }
        for p in overlays {
            let _ = call!(k.drm, "drmModeAtomicAddProperty", fn(*mut c_void, u32, u32, u64) -> i32, req, p.id, p.fb_id, 0);
            let _ = call!(k.drm, "drmModeAtomicAddProperty", fn(*mut c_void, u32, u32, u64) -> i32, req, p.id, p.crtc_id, 0);
        }
        let _ = call!(k.drm, "drmModeAtomicCommit", fn(i32, *mut c_void, u32, *mut c_void) -> i32, k.fd, req, 0, std::ptr::null_mut());
        call!(k.drm, "drmModeAtomicFree", fn(*mut c_void) -> (), req);
        Ok(())
    })();
}

fn acquire(k: &mut Kms, top_ext: (u32, u32), bot_ext: (u32, u32)) -> Result<Option<(Arc<Slot>, bool)>, String> {
    if k.scan.disabled {
        return Ok(None);
    }
    // If resolution changed, retire existing slots and allocate for new size.
    if k.scan.slots.first().is_some_and(|s| s.top_ext != top_ext || s.bot_ext != bot_ext) {
        k.settle()?;
        deactivate(k);
        k.scan.slots.clear();
    }
    if let Some(slot) = k.scan.slots.iter().find(|s| Arc::strong_count(s) == 1) {
        return Ok(Some((slot.clone(), k.scan.bgr_swizzle)));
    }
    if k.scan.slots.len() >= 3 {
        k.settle()?;
        return Ok(k.scan.slots.iter().find(|s| Arc::strong_count(s) == 1).map(|s| (s.clone(), k.scan.bgr_swizzle)));
    }
    let avail = std::fs::read_to_string("/proc/meminfo")
        .ok()
        .and_then(|m| {
            m.lines().find_map(|l| {
                l.strip_prefix("MemAvailable:")?
                    .split_whitespace()
                    .next()?
                    .parse::<u64>()
                    .ok()
            })
        })
        .unwrap_or(0);
    if avail < 196 * 1024 {
        return Err(format!("only {avail} KiB available"));
    }
    unsafe {
        if k.scan.overlays.is_none() {
            k.settle()?;
            let bottom = k.second.ok_or("no bottom CRTC")?.0;
            if call!(k.drm, "drmSetClientCap", fn(i32, u64, u64) -> i32, k.fd, 2, 1) != 0 {
                return Err("UNIVERSAL_PLANES unavailable".into());
            }
            if call!(k.drm, "drmSetClientCap", fn(i32, u64, u64) -> i32, k.fd, 3, 1) != 0 {
                return Err("ATOMIC KMS unavailable".into());
            }
            let (ov0, _, t0) = query_plane_props(k, OVERLAY_PLANES[0])?;
            let (ov1, _, t1) = query_plane_props(k, OVERLAY_PLANES[1])?;
            if t0 != 0 || t1 != 0 || ov0.fb_id == 0 || ov1.fb_id == 0 || ov0.src_w == 0 || ov1.src_w == 0 {
                return Err("unexpected Esmart overlay properties".into());
            }
            let mut top_prim = None;
            for pid in PRIMARY_PLANES {
                if let Ok((pp, cur_crtc, ptype)) = query_plane_props(k, pid) {
                    if ptype == 1 && cur_crtc == k.crtc && pp.fb_id != 0 {
                        top_prim = Some((pid, pp.fb_id));
                    }
                }
            }
            let (black_fb, _) = alloc_dumb_fb(k, 1024, 768, DRM_FORMAT_XRGB8888, false)?;
            k.scan.overlays = Some([ov0, ov1]);
            k.scan.top_primary = top_prim;
            k.scan.black_fb = black_fb;
            TOP.store(k.crtc, Relaxed);
            BOTTOM.store(bottom, Relaxed);
        }
        let fourcc = if k.scan.bgr_swizzle { DRM_FORMAT_XRGB8888 } else { DRM_FORMAT_XBGR8888 };
        let slot = match allocate_slot(k, top_ext, bot_ext, fourcc) {
            Ok(s) => Arc::new(s),
            Err(_) if !k.scan.bgr_swizzle && k.scan.slots.is_empty() => {
                k.scan.bgr_swizzle = true;
                Arc::new(allocate_slot(k, top_ext, bot_ext, DRM_FORMAT_XRGB8888)?)
            }
            Err(e) => return Err(e),
        };
        if k.scan.slots.is_empty() {
            let overlays = k.scan.overlays.expect("initialized");
            let bottom = k.second.ok_or("no bottom CRTC")?.0;
            let pblack = k.scan.top_primary.map(|(pid, fbp)| (pid, fbp, k.scan.black_fb));
            let rc0 = commit_panel(k, overlays[0], k.crtc, slot.top_fb, slot.top_ext, [0, 77, 1024, 614], pblack, DRM_MODE_ATOMIC_TEST_ONLY, 0)?;
            let rc1 = commit_panel(k, overlays[1], bottom, slot.bot_fb, slot.bot_ext, [0, 0, 1024, 768], None, DRM_MODE_ATOMIC_TEST_ONLY, 0)?;
            if rc0 != 0 || rc1 != 0 {
                return Err(format!("VOP2 Esmart TEST_ONLY failed: top={rc0} bot={rc1}"));
            }
            log::info!("VOP2 Esmart0/1 hardware-scaled scanout verified ({}x{}->1024x614, {}x{}->1024x768, bgr={})", top_ext.0, top_ext.1, bot_ext.0, bot_ext.1, k.scan.bgr_swizzle);
        }
        k.scan.slots.push(slot.clone());
        Ok(Some((slot, k.scan.bgr_swizzle)))
    }
}

pub(in super::super) fn prepare(parts: &[Part]) -> Option<(Arc<Slot>, vk::Read, Option<Arc<crate::Overlay>>)> {
    if !(parts.len() == 2 || parts.len() == 3)
        || *LOOK.lock().unwrap() != Look::default()
        || TOP_CROP.load(Relaxed) != 0
        || FILTER.lock().unwrap().is_some()
    {
        let n = parts.len();
        crate::prof::event(|s| { use std::fmt::Write; let _ = write!(s, "vop2_skip parts={n}"); });
        return None;
    }
    let (w, h) = layout_size();
    let layout = (w as i32, h as i32);
    let fit = Fit::new(layout, (1024, 1536));
    let mut screens: [Option<(glow::Texture, (u32, u32))>; 2] = [None, None];
    let mut overlay: Option<Arc<crate::Overlay>> = None;
    for part in parts {
        match part {
            Part::Surface {
                texture,
                screen,
                area,
                smooth: true,
                top,
                picture: None,
                mid: None,
            } => {
                let n = !*top as usize;
                if fit.area(*area) != [[0, 77, 1024, 614], [0, 768, 1024, 768]][n]
                    || screen[0] <= 0 || screen[1] <= 0
                {
                    return None;
                }
                screens[n] = Some((*texture, (screen[0] as u32, screen[1] as u32)));
            }
            Part::Overlay(ov) if overlay.is_none() && is_letterbox_overlay(ov, fit, layout) => {
                overlay = Some(ov.clone());
            }
            _ => {
                let n = parts.len();
                crate::prof::event(|s| { use std::fmt::Write; let _ = write!(s, "vop2_skip parts={n} reason=part"); });
                return None;
            }
        }
    }
    let [Some((t, top_ext)), Some((b, bot_ext))] = screens else {
        return None;
    };
    PANEL.with_borrow_mut(|panel| {
        let panel = panel.as_mut()?;
        if panel_shape(&panel.output) != ((1024, 1536), None) {
            return None;
        }
        let Output::Kms(k) = &mut panel.output else {
            return None;
        };
        let result = acquire(k, top_ext, bot_ext).and_then(|opt| {
            let Some((slot, bgr)) = opt else { return Ok(None) };
            for tex in [t, b] {
                flush_clears(Some(tex));
            }
            super::super::vk::scoped(|v| v.guard_scanout_vop2([t, b], [slot.top_tex, slot.bot_tex], [slot.top_ext, slot.bot_ext], bgr))
                .map(|read| read.map(|r| (slot, r, overlay)))
        });
        match result {
            Ok(r) => r,
            Err(e) => {
                log::warn!("VOP2 scanout reverting to GLES: {e}");
                crate::prof::event(|s| { use std::fmt::Write; let _ = write!(s, "vop2_err msg={e}"); });
                deactivate(k);
                k.scan.disabled = true;
                None
            }
        }
    })
}

pub(in super::super) fn flip(gl: GlRef, slot: Arc<Slot>, overlay: Option<Arc<crate::Overlay>>, frames: u32) -> Result<(), String> {
    crate::prof::tick();
    let start = crate::prof::now_us();
    PANEL.with_borrow_mut(|panel| {
        let panel = panel.as_mut().ok_or("no panel")?;
        let (paced, need_bar_draw, bar_hash) = {
            let Output::Kms(k) = &mut panel.output else {
                return Err("no KMS".into());
            };
            let paced = k.pace(frames)?;
            release_retiring_bar(k);
            if k.scan.disabled {
                return Err("direct scanout disabled".into());
            }
            match overlay.as_deref() {
                Some(ov) => {
                    let h = overlay_hash(ov);
                    let dirty = !k.scan.overlay_active
                        || k.scan.bar_hash != Some(h)
                        || ov.textures.iter().any(|t| t.offset.is_some())
                        || !ov.free.is_empty();
                    (paced, dirty, Some(h))
                }
                None => (paced, false, None),
            }
        };
        if need_bar_draw {
            if let Some(ov) = overlay.as_deref() {
                let layout = layout_size();
                let layout = (layout.0 as i32, layout.1 as i32);
                let fit = Fit::new(layout, (1024, 1536));
                let (ov_fit, ov_space) = overlay_fit_and_space(ov, fit, layout);
                disturb();
                unsafe {
                    gl.bind_framebuffer(glow::FRAMEBUFFER, None);
                    gl.viewport(0, 0, 1024, 1536);
                    gl.disable(glow::SCISSOR_TEST);
                    gl.disable(glow::BLEND);
                    gl.disable(glow::DEPTH_TEST);
                    gl.disable(glow::STENCIL_TEST);
                    gl.disable(glow::CULL_FACE);
                    gl.color_mask(true, true, true, true);
                    gl.clear_color(0.0, 0.0, 0.0, 1.0);
                    gl.clear(glow::COLOR_BUFFER_BIT);
                    draw_overlay(&gl, panel, ov, 1536, ov_fit, ov_space)?;
                    if panel.egl.egl.SwapBuffers(panel.egl.display, panel.egl.surface()) == 0 {
                        return Err("could not swap VOP2 status bar buffer".into());
                    }
                }
            }
        }
        let Output::Kms(k) = &mut panel.output else {
            return Err("no KMS".into());
        };
        let overlays = k.scan.overlays.ok_or("no VOP2 overlays")?;
        let bottom = k.second.ok_or("no bottom CRTC")?.0;
        let primary_update = if need_bar_draw {
            let (bo, fb) = unsafe { lock_bar_fb(k)? };
            if let Some(old) = k.scan.bar_bo.replace(bo) {
                k.scan.retiring_bar_bo = Some(old);
            }
            k.scan.bar_fb = fb;
            k.scan.bar_hash = bar_hash;
            k.scan.top_primary.map(|(pid, fbp)| (pid, fbp, fb))
        } else if overlay.is_none() && (!k.scan.overlay_active || k.scan.bar_bo.is_some()) {
            if let Some(old) = k.scan.bar_bo.take() {
                k.scan.retiring_bar_bo = Some(old);
            }
            k.scan.bar_fb = 0;
            k.scan.bar_hash = None;
            k.scan.top_primary.map(|(pid, fbp)| (pid, fbp, k.scan.black_fb))
        } else {
            None
        };
        FLIPS_SEEN.store(0, Relaxed);
        let flags = DRM_MODE_PAGE_FLIP_EVENT | DRM_MODE_ATOMIC_NONBLOCK;
        // Independent per-CRTC non-blocking atomic commits (avoids dual-DSI lockstep 4-refresh tail)
        let rc_top = unsafe { commit_panel(k, overlays[0], k.crtc, slot.top_fb, slot.top_ext, [0, 77, 1024, 614], primary_update, flags, 1)? };
        if rc_top != 0 {
            deactivate(k);
            k.scan.disabled = true;
            return Err(format!("VOP2 top commit failed: {rc_top}"));
        }
        let rc_bot = unsafe { commit_panel(k, overlays[1], bottom, slot.bot_fb, slot.bot_ext, [0, 0, 1024, 768], None, flags, 2)? };
        if rc_bot != 0 {
            // Bottom DSI panel was still busy (same resilience as Kms::flip): don't stall!
            FLIPS_SEEN.fetch_or(2, Relaxed);
        }
        k.scan.overlay_active = true;
        k.asked = if paced { 0 } else { monotonic_micros() };
        k.pending = Some(Front::Direct { _slot: slot });
        let us = crate::prof::now_us().saturating_sub(start);
        crate::prof::event(|s| {
            use std::fmt::Write;
            let _ = write!(s, "panel_flip gl_us=0 swap_us=0 second_us=0 flip_us={us} total_us={us} frames={frames} q={} direct=1 vop2=1", crate::quarters());
        });
        crate::prof::snapshot_fdinfo();
        Ok(())
    })
}
