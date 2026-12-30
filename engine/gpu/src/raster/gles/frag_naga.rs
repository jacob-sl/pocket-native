//! Direct Naga IR builder for PICA200 fragment shaders (Vulkan fast path).
//!
//! Bypasses `naga::front::glsl::Frontend::parse` (~70% of cold shader compile
//! time on Cortex-A55) by constructing a validated `naga::Module` directly from
//! `(constants, writes_depth, lighting)` for all common non-dynamic fragment
//! shaders (unlit + compact `lm8`/`allin` lighting, 2D textures with BORDER/
//! APART/projected, 6 TEV combiner stages, alpha test, fog, NO_COLOR/NO_ALPHA).
//!
//! Rare or exotic paths (`dynamic`, `proctex`, `cube`, `shadow` read/write,
//! `writes_depth`, non-compact lighting, push constants) return `None` so the
//! caller seamlessly falls back to the GLSL frontend.

use std::num::NonZeroU32;

use naga::{
    AddressSpace, ArraySize, BinaryOperator, Binding, Block, BuiltIn, Expression, Function,
    FunctionArgument, FunctionResult, GlobalVariable, Handle, ImageClass, ImageDimension,
    Interpolation, Literal, LocalVariable, MathFunction, MemoryDecorations, Module, Range,
    ResourceBinding, SampleLevel, Sampling, Scalar, ShaderStage, Span, Statement, StorageAccess,
    StructMember, SwizzleComponent, Type, TypeInner, UnaryOperator, VectorSize,
};

use super::sources::{can_compact_loop, combiner_secondary_mask, SHADOW_D32_MARKER};
use super::{CUBE, FRAGMENT_CONSTANTS, SHADOW, SHADOW_WRITE};

/// Result of building a direct Naga IR fragment module.
pub(super) struct DirectFrag {
    pub(super) module: Module,
    pub(super) dont_unroll: bool,
    /// When `ZAKURO_FAST=1` (HALF) is active on an unlit shader, the input
    /// locations that must remain full-precision in `vulkan::relaxed()`.
    pub(super) half_full_locs: Option<Vec<u32>>,
}

/// Exact varying usage computed directly from the shader configuration, matching
/// `vk::trim_stage_pair` so vertex and fragment interfaces stay in lockstep.
#[derive(Clone, Copy, Default)]
struct VaryingUse {
    color: bool,
    tc01: bool,
    tc2: bool,
    quat: bool,
    view: bool,
    frag_coord: bool,
}

/// Helper for building a `naga::Module` + `main()` `Function` with automatic
/// `Statement::Emit` tracking.
struct Builder {
    module: Module,
    func: Function,
    // Cached common types
    t_f32: Handle<Type>,
    t_u32: Handle<Type>,
    t_vec2: Handle<Type>,
    t_vec3: Handle<Type>,
    t_vec4: Handle<Type>,
    t_ivec2: Handle<Type>,
    // Globals
    g_draw: Handle<GlobalVariable>,
    push_constants: bool,
    g_tables: Option<Handle<GlobalVariable>>,
    g_tables_tex: Option<(Handle<GlobalVariable>, Handle<GlobalVariable>)>,
    g_tex: [Option<(Handle<GlobalVariable>, Handle<GlobalVariable>)>; 3],
    g_alpha: [Option<(Handle<GlobalVariable>, Handle<GlobalVariable>)>; 3],
    // Entry-point input arguments (FunctionArgument expressions)
    arg_color: Option<Handle<Expression>>,
    arg_tc01: Option<Handle<Expression>>,
    arg_tc2: Option<Handle<Expression>>,
    arg_quat: Option<Handle<Expression>>,
    arg_view: Option<Handle<Expression>>,
    arg_frag_coord: Option<Handle<Expression>>,
}

impl Builder {
    fn new(
        vuse: VaryingUse,
        need_tables_ssbo: bool,
        need_tables_tex: bool,
        unit_on: [bool; 3],
        apart_on: [bool; 3],
        push_constants: bool,
    ) -> Self {
        let mut module = Module::default();
        let mut add_ty = |name: Option<&str>, inner: TypeInner| -> Handle<Type> {
            module.types.insert(
                Type {
                    name: name.map(str::to_owned),
                    inner,
                },
                Span::UNDEFINED,
            )
        };

        let t_f32 = add_ty(None, TypeInner::Scalar(Scalar::F32));
        let t_u32 = add_ty(None, TypeInner::Scalar(Scalar::U32));
        let t_vec2 = add_ty(None, TypeInner::Vector { size: VectorSize::Bi, scalar: Scalar::F32 });
        let t_vec3 = add_ty(None, TypeInner::Vector { size: VectorSize::Tri, scalar: Scalar::F32 });
        let t_vec4 = add_ty(None, TypeInner::Vector { size: VectorSize::Quad, scalar: Scalar::F32 });
        let t_ivec2 = add_ty(None, TypeInner::Vector { size: VectorSize::Bi, scalar: Scalar::I32 });
        let t_uvec4 = add_ty(None, TypeInner::Vector { size: VectorSize::Quad, scalar: Scalar::U32 });
        let t_tex2d = add_ty(
            None,
            TypeInner::Image {
                dim: ImageDimension::D2,
                arrayed: false,
                class: ImageClass::Sampled {
                    kind: naga::ScalarKind::Float,
                    multi: false,
                },
            },
        );
        let t_sampler = add_ty(None, TypeInner::Sampler { comparison: false });

        // Fixed-size array helper (std140)
        let arr = |types: &mut naga::UniqueArena<Type>, base: Handle<Type>, n: u32, stride: u32| -> Handle<Type> {
            types.insert(
                Type {
                    name: None,
                    inner: TypeInner::Array {
                        base,
                        size: ArraySize::Constant(NonZeroU32::new(n).unwrap()),
                        stride,
                    },
                },
                Span::UNDEFINED,
            )
        };

        let t_uvec4_12 = arr(&mut module.types, t_uvec4, 12, 16);
        let t_uvec4_3 = arr(&mut module.types, t_uvec4, 3, 16);
        let t_uvec4_7 = arr(&mut module.types, t_uvec4, 7, 16);
        let t_uvec4_2 = arr(&mut module.types, t_uvec4, 2, 16);
        let t_vec4_7 = arr(&mut module.types, t_vec4, 7, 16);

        let t_light = module.types.insert(
            Type {
                name: Some("Light".into()),
                inner: TypeInner::Struct {
                    members: vec![
                        StructMember { name: Some("specular0".into()), ty: t_vec4, binding: None, offset: 0 },
                        StructMember { name: Some("specular1".into()), ty: t_vec4, binding: None, offset: 16 },
                        StructMember { name: Some("diffuse".into()), ty: t_vec4, binding: None, offset: 32 },
                        StructMember { name: Some("ambient".into()), ty: t_vec4, binding: None, offset: 48 },
                        StructMember { name: Some("position".into()), ty: t_vec4, binding: None, offset: 64 },
                        StructMember { name: Some("direction".into()), ty: t_vec4, binding: None, offset: 80 },
                        StructMember { name: Some("spot".into()), ty: t_vec4, binding: None, offset: 96 },
                        StructMember { name: Some("distance".into()), ty: t_vec4, binding: None, offset: 112 },
                        StructMember { name: Some("flags".into()), ty: t_uvec4, binding: None, offset: 128 },
                    ],
                    span: 144,
                },
            },
            Span::UNDEFINED,
        );
        let t_lights_8 = arr(&mut module.types, t_light, 8, 144);

        let t_opt_light = module.types.insert(
            Type {
                name: Some("OptLight".into()),
                inner: TypeInner::Struct {
                    members: vec![
                        StructMember { name: Some("pb".into()), ty: t_vec4, binding: None, offset: 0 },
                        StructMember { name: Some("ds".into()), ty: t_vec4, binding: None, offset: 16 },
                        StructMember { name: Some("sp".into()), ty: t_vec4, binding: None, offset: 32 },
                        StructMember { name: Some("col".into()), ty: t_uvec4, binding: None, offset: 48 },
                    ],
                    span: 64,
                },
            },
            Span::UNDEFINED,
        );
        let t_opt_lights_8 = arr(&mut module.types, t_opt_light, 8, 64);

        // Draw UBO (std140, set = 0, binding = 8)
        // Member indices:
        // 0: tev[12]        (0)
        // 1: misc           (192)
        // 2: units[3]       (208)
        // 3: flags          (256)
        // 4: light_config   (272)
        // 5: light_flags    (288)
        // 6: lookups[7]     (304)
        // 7: global_ambient (416)
        // 8: lights[8]      (432)
        // 9: proctex[2]     (1584)
        // 10: colors[7]     (1616)
        // 11: reference     (1728)
        // 12: fog           (1744)
        // 13: opt_lights[8] (1760)
        // 14: light_opt_meta(2272)
        let base_off = if push_constants { crate::raster::vulkan::DRAW_AT } else { 0 };
        let mut draw_members = Vec::with_capacity(16);
        if push_constants {
            let t_vp = arr(&mut module.types, t_uvec4, crate::raster::vulkan::DRAW_AT / 16, 16);
            draw_members.push(StructMember {
                name: Some("vertex_program".into()),
                ty: t_vp,
                binding: None,
                offset: 0,
            });
        }
        draw_members.extend([
            StructMember { name: Some("tev".into()), ty: t_uvec4_12, binding: None, offset: base_off + 0 },
            StructMember { name: Some("misc".into()), ty: t_uvec4, binding: None, offset: base_off + 192 },
            StructMember { name: Some("units".into()), ty: t_uvec4_3, binding: None, offset: base_off + 208 },
            StructMember { name: Some("flags".into()), ty: t_uvec4, binding: None, offset: base_off + 256 },
            StructMember { name: Some("light_config".into()), ty: t_uvec4, binding: None, offset: base_off + 272 },
            StructMember { name: Some("light_flags".into()), ty: t_uvec4, binding: None, offset: base_off + 288 },
            StructMember { name: Some("lookups".into()), ty: t_uvec4_7, binding: None, offset: base_off + 304 },
            StructMember { name: Some("global_ambient".into()), ty: t_vec4, binding: None, offset: base_off + 416 },
            StructMember { name: Some("lights".into()), ty: t_lights_8, binding: None, offset: base_off + 432 },
            StructMember { name: Some("proctex".into()), ty: t_uvec4_2, binding: None, offset: base_off + 1584 },
            StructMember { name: Some("colors".into()), ty: t_vec4_7, binding: None, offset: base_off + 1616 },
            StructMember { name: Some("reference".into()), ty: t_vec4, binding: None, offset: base_off + 1728 },
            StructMember { name: Some("fog".into()), ty: t_uvec4, binding: None, offset: base_off + 1744 },
            StructMember { name: Some("opt_lights".into()), ty: t_opt_lights_8, binding: None, offset: base_off + 1760 },
            StructMember { name: Some("light_opt_meta".into()), ty: t_uvec4, binding: None, offset: base_off + 2272 },
        ]);
        let t_draw = module.types.insert(
            Type {
                name: Some("Draw".into()),
                inner: TypeInner::Struct {
                    members: draw_members,
                    span: base_off + 2288,
                },
            },
            Span::UNDEFINED,
        );

        let g_draw = module.global_variables.append(
            GlobalVariable {
                name: Some("draw".into()),
                space: if push_constants { AddressSpace::Immediate } else { AddressSpace::Uniform },
                binding: if push_constants { None } else { Some(ResourceBinding { group: 0, binding: 8 }) },
                ty: t_draw,
                init: None,
                memory_decorations: MemoryDecorations::empty(),
            },
            Span::UNDEFINED,
        );

        let g_tables = if need_tables_ssbo {
            let t_vec2_dyn = module.types.insert(
                Type {
                    name: None,
                    inner: TypeInner::Array {
                        base: t_vec2,
                        size: ArraySize::Dynamic,
                        stride: 8,
                    },
                },
                Span::UNDEFINED,
            );
            let t_tables = module.types.insert(
                Type {
                    name: Some("Tables".into()),
                    inner: TypeInner::Struct {
                        members: vec![StructMember {
                            name: Some("tables".into()),
                            ty: t_vec2_dyn,
                            binding: None,
                            offset: 0,
                        }],
                        span: 8,
                    },
                },
                Span::UNDEFINED,
            );
            Some(module.global_variables.append(
                GlobalVariable {
                    name: Some("tables_buf".into()),
                    space: AddressSpace::Storage { access: StorageAccess::LOAD },
                    binding: Some(ResourceBinding { group: 0, binding: 9 }),
                    ty: t_tables,
                    init: None,
                    memory_decorations: MemoryDecorations::empty(),
                },
                Span::UNDEFINED,
            ))
        } else {
            None
        };

        let mut add_tex_pair = |tex_bind: u32, samp_bind: u32| {
            let gt = module.global_variables.append(
                GlobalVariable {
                    name: None,
                    space: AddressSpace::Handle,
                    binding: Some(ResourceBinding { group: 0, binding: tex_bind }),
                    ty: t_tex2d,
                    init: None,
                    memory_decorations: MemoryDecorations::empty(),
                },
                Span::UNDEFINED,
            );
            let gs = module.global_variables.append(
                GlobalVariable {
                    name: None,
                    space: AddressSpace::Handle,
                    binding: Some(ResourceBinding { group: 0, binding: samp_bind }),
                    ty: t_sampler,
                    init: None,
                    memory_decorations: MemoryDecorations::empty(),
                },
                Span::UNDEFINED,
            );
            (gt, gs)
        };

        let g_tables_tex = if need_tables_tex { Some(add_tex_pair(11, 23)) } else { None };
        let mut g_tex = [None; 3];
        let mut g_alpha = [None; 3];
        for n in 0..3 {
            if unit_on[n] {
                g_tex[n] = Some(add_tex_pair(n as u32, n as u32 + 16));
                if apart_on[n] {
                    g_alpha[n] = Some(add_tex_pair(n as u32 + 3, n as u32 + 19));
                }
            }
        }

        let mut func = Function {
            name: Some("main".into()),
            result: Some(FunctionResult {
                ty: t_vec4,
                binding: Some(Binding::Location {
                    location: 0,
                    interpolation: None,
                    sampling: None,
                    blend_src: None,
                    per_primitive: false,
                }),
            }),
            ..Function::default()
        };

        let loc = |location: u32| {
            Some(Binding::Location {
                location,
                interpolation: Some(Interpolation::Perspective),
                sampling: Some(Sampling::Center),
                blend_src: None,
                per_primitive: false,
            })
        };

        let mut add_arg = |ty: Handle<Type>, binding: Option<Binding>| -> Handle<Expression> {
            let idx = func.arguments.len() as u32;
            func.arguments.push(FunctionArgument { name: None, ty, binding });
            func.expressions.append(Expression::FunctionArgument(idx), Span::UNDEFINED)
        };

        let arg_color = vuse.color.then(|| add_arg(t_vec4, loc(0)));
        let arg_tc01 = vuse.tc01.then(|| add_arg(t_vec4, loc(1)));
        let arg_tc2 = vuse.tc2.then(|| add_arg(t_vec2, loc(2)));
        let arg_quat = vuse.quat.then(|| add_arg(t_vec4, loc(4)));
        let arg_view = vuse.view.then(|| add_arg(t_vec4, loc(5)));
        let arg_frag_coord = vuse
            .frag_coord
            .then(|| add_arg(t_vec4, Some(Binding::BuiltIn(BuiltIn::Position { invariant: false }))));

        Self {
            module,
            func,
            t_f32,
            t_u32,
            t_vec2,
            t_vec3,
            t_vec4,
            t_ivec2,
            g_draw,
            push_constants,
            g_tables,
            g_tables_tex,
            g_tex,
            g_alpha,
            arg_color,
            arg_tc01,
            arg_tc2,
            arg_quat,
            arg_view,
            arg_frag_coord,
        }
    }

    // ---- Non-emitted expression constructors ----
    fn lit_f32(&mut self, v: f32) -> Handle<Expression> {
        self.func.expressions.append(Expression::Literal(Literal::F32(v)), Span::UNDEFINED)
    }
    fn lit_u32(&mut self, v: u32) -> Handle<Expression> {
        self.func.expressions.append(Expression::Literal(Literal::U32(v)), Span::UNDEFINED)
    }
    fn lit_i32(&mut self, v: i32) -> Handle<Expression> {
        self.func.expressions.append(Expression::Literal(Literal::I32(v)), Span::UNDEFINED)
    }
    fn zero(&mut self, ty: Handle<Type>) -> Handle<Expression> {
        self.func.expressions.append(Expression::ZeroValue(ty), Span::UNDEFINED)
    }
    fn global_expr(&mut self, gv: Handle<GlobalVariable>) -> Handle<Expression> {
        self.func.expressions.append(Expression::GlobalVariable(gv), Span::UNDEFINED)
    }
    fn local(&mut self, ty: Handle<Type>, init: Option<Handle<Expression>>) -> Handle<Expression> {
        let lv = self.func.local_variables.append(
            LocalVariable { name: None, ty, init },
            Span::UNDEFINED,
        );
        self.func.expressions.append(Expression::LocalVariable(lv), Span::UNDEFINED)
    }

    // ---- Emitted expression constructors ----
    fn emit(&mut self, block: &mut Block, expr: Expression) -> Handle<Expression> {
        let h = self.func.expressions.append(expr, Span::UNDEFINED);
        block.push(Statement::Emit(Range::new_from_bounds(h, h)), Span::UNDEFINED);
        h
    }
    fn load(&mut self, b: &mut Block, ptr: Handle<Expression>) -> Handle<Expression> {
        self.emit(b, Expression::Load { pointer: ptr })
    }
    fn store(&mut self, b: &mut Block, ptr: Handle<Expression>, value: Handle<Expression>) {
        b.push(Statement::Store { pointer: ptr, value }, Span::UNDEFINED);
    }
    fn access_idx(&mut self, b: &mut Block, base: Handle<Expression>, index: u32) -> Handle<Expression> {
        self.emit(b, Expression::AccessIndex { base, index })
    }
    fn access(&mut self, b: &mut Block, base: Handle<Expression>, index: Handle<Expression>) -> Handle<Expression> {
        self.emit(b, Expression::Access { base, index })
    }
    fn bin(&mut self, b: &mut Block, op: BinaryOperator, left: Handle<Expression>, right: Handle<Expression>) -> Handle<Expression> {
        self.emit(b, Expression::Binary { op, left, right })
    }
    fn unary(&mut self, b: &mut Block, op: UnaryOperator, expr: Handle<Expression>) -> Handle<Expression> {
        self.emit(b, Expression::Unary { op, expr })
    }
    fn select(&mut self, b: &mut Block, cond: Handle<Expression>, accept: Handle<Expression>, reject: Handle<Expression>) -> Handle<Expression> {
        self.emit(b, Expression::Select { condition: cond, accept, reject })
    }
    fn splat(&mut self, b: &mut Block, size: VectorSize, value: Handle<Expression>) -> Handle<Expression> {
        self.emit(b, Expression::Splat { size, value })
    }
    fn compose(&mut self, b: &mut Block, ty: Handle<Type>, components: Vec<Handle<Expression>>) -> Handle<Expression> {
        self.emit(b, Expression::Compose { ty, components })
    }
    fn swiz(&mut self, b: &mut Block, vec: Handle<Expression>, size: VectorSize, pattern: [SwizzleComponent; 4]) -> Handle<Expression> {
        self.emit(b, Expression::Swizzle { size, vector: vec, pattern })
    }
    fn rgb(&mut self, b: &mut Block, v: Handle<Expression>) -> Handle<Expression> {
        use SwizzleComponent::*;
        self.swiz(b, v, VectorSize::Tri, [X, Y, Z, X])
    }
    fn xy(&mut self, b: &mut Block, v: Handle<Expression>) -> Handle<Expression> {
        use SwizzleComponent::*;
        self.swiz(b, v, VectorSize::Bi, [X, Y, X, X])
    }
    fn comp(&mut self, b: &mut Block, v: Handle<Expression>, idx: u32) -> Handle<Expression> {
        self.access_idx(b, v, idx)
    }
    fn as_f32(&mut self, b: &mut Block, expr: Handle<Expression>) -> Handle<Expression> {
        self.emit(b, Expression::As { expr, kind: naga::ScalarKind::Float, convert: Some(4) })
    }
    fn as_u32(&mut self, b: &mut Block, expr: Handle<Expression>) -> Handle<Expression> {
        self.emit(b, Expression::As { expr, kind: naga::ScalarKind::Uint, convert: Some(4) })
    }
    fn as_i32(&mut self, b: &mut Block, expr: Handle<Expression>) -> Handle<Expression> {
        self.emit(b, Expression::As { expr, kind: naga::ScalarKind::Sint, convert: Some(4) })
    }
    fn math1(&mut self, b: &mut Block, fun: MathFunction, arg: Handle<Expression>) -> Handle<Expression> {
        self.emit(b, Expression::Math { fun, arg, arg1: None, arg2: None, arg3: None })
    }
    fn math2(&mut self, b: &mut Block, fun: MathFunction, arg: Handle<Expression>, arg1: Handle<Expression>) -> Handle<Expression> {
        self.emit(b, Expression::Math { fun, arg, arg1: Some(arg1), arg2: None, arg3: None })
    }
    fn math3(&mut self, b: &mut Block, fun: MathFunction, arg: Handle<Expression>, arg1: Handle<Expression>, arg2: Handle<Expression>) -> Handle<Expression> {
        self.emit(b, Expression::Math { fun, arg, arg1: Some(arg1), arg2: Some(arg2), arg3: None })
    }
    fn clamp01_scalar(&mut self, b: &mut Block, x: Handle<Expression>) -> Handle<Expression> {
        let z = self.lit_f32(0.0);
        let o = self.lit_f32(1.0);
        self.math3(b, MathFunction::Clamp, x, z, o)
    }
    fn clamp01_vec(&mut self, b: &mut Block, x: Handle<Expression>, size: VectorSize) -> Handle<Expression> {
        let zf = self.lit_f32(0.0);
        let of = self.lit_f32(1.0);
        let z = self.splat(b, size, zf);
        let o = self.splat(b, size, of);
        self.math3(b, MathFunction::Clamp, x, z, o)
    }
    fn vec3_f(&mut self, b: &mut Block, v: f32) -> Handle<Expression> {
        let s = self.lit_f32(v);
        self.splat(b, VectorSize::Tri, s)
    }
    fn vec2_f(&mut self, b: &mut Block, v: f32) -> Handle<Expression> {
        let s = self.lit_f32(v);
        self.splat(b, VectorSize::Bi, s)
    }
    fn draw_member_ptr(&mut self, b: &mut Block, member: u32) -> Handle<Expression> {
        let d = self.global_expr(self.g_draw);
        self.access_idx(b, d, member + u32::from(self.push_constants))
    }
    fn draw_member_load(&mut self, b: &mut Block, member: u32) -> Handle<Expression> {
        let p = self.draw_member_ptr(b, member);
        self.load(b, p)
    }

    // ---- Compact lighting helpers ----
    fn lm8_lut_u(&mut self, b: &mut Block, x: Handle<Expression>, row_v: Handle<Expression>) -> Handle<Expression> {
        let (gt, gs) = self.g_tables_tex.expect("tables_tex");
        let cx = self.clamp01_scalar(b, x);
        let s = self.lit_f32(256.0 / 257.0);
        let o = self.lit_f32(0.5 / 257.0);
        let ux = self.bin(b, BinaryOperator::Multiply, cx, s);
        let u = self.bin(b, BinaryOperator::Add, ux, o);
        let coord = self.compose(b, self.t_vec2, vec![u, row_v]);
        let img = self.global_expr(gt);
        let smp = self.global_expr(gs);
        let lod0 = self.lit_f32(0.0);
        let samp = self.emit(
            b,
            Expression::ImageSample {
                image: img,
                sampler: smp,
                gather: None,
                coordinate: coord,
                array_index: None,
                offset: None,
                level: SampleLevel::Exact(lod0),
                depth_ref: None,
                clamp_to_edge: false,
            },
        );
        self.comp(b, samp, 0)
    }

    fn lm8_lut_s(&mut self, b: &mut Block, x: Handle<Expression>, row_v: Handle<Expression>) -> Handle<Expression> {
        let (gt, gs) = self.g_tables_tex.expect("tables_tex");
        let m1 = self.lit_f32(-1.0);
        let p1 = self.lit_f32(1.0);
        let cx = self.math3(b, MathFunction::Clamp, x, m1, p1);
        let s = self.lit_f32(128.0 / 257.0);
        let o = self.lit_f32(128.5 / 257.0);
        let ux = self.bin(b, BinaryOperator::Multiply, cx, s);
        let u = self.bin(b, BinaryOperator::Add, ux, o);
        let coord = self.compose(b, self.t_vec2, vec![u, row_v]);
        let img = self.global_expr(gt);
        let smp = self.global_expr(gs);
        let lod0 = self.lit_f32(0.0);
        let samp = self.emit(
            b,
            Expression::ImageSample {
                image: img,
                sampler: smp,
                gather: None,
                coordinate: coord,
                array_index: None,
                offset: None,
                level: SampleLevel::Exact(lod0),
                depth_ref: None,
                clamp_to_edge: false,
            },
        );
        self.comp(b, samp, 0)
    }

    fn unpack_rgb(&mut self, b: &mut Block, u: Handle<Expression>, fast_c8: bool) -> Handle<Expression> {
        if fast_c8 {
            let v4 = self.math1(b, MathFunction::Unpack4x8unorm, u);
            self.rgb(b, v4)
        } else {
            let sh20 = self.lit_u32(20);
            let sh10 = self.lit_u32(10);
            let mask = self.lit_u32(1023);
            let r0 = self.bin(b, BinaryOperator::ShiftRight, u, sh20);
            let r1 = self.bin(b, BinaryOperator::And, r0, mask);
            let rf = self.as_f32(b, r1);
            let g0 = self.bin(b, BinaryOperator::ShiftRight, u, sh10);
            let g1 = self.bin(b, BinaryOperator::And, g0, mask);
            let gf = self.as_f32(b, g1);
            let b1 = self.bin(b, BinaryOperator::And, u, mask);
            let bf = self.as_f32(b, b1);
            let v3 = self.compose(b, self.t_vec3, vec![rf, gf, bf]);
            let inv = self.lit_f32(1.0 / 255.0);
            self.bin(b, BinaryOperator::Multiply, v3, inv)
        }
    }

    fn unpack_spec(&mut self, b: &mut Block, u: Handle<Expression>, spec_ch: u8, fast_c8: bool) -> Handle<Expression> {
        if fast_c8 {
            let v4 = self.math1(b, MathFunction::Unpack4x8unorm, u);
            match spec_ch {
                1 => self.comp(b, v4, 0),
                2 => self.comp(b, v4, 1),
                4 => self.comp(b, v4, 2),
                3 => self.xy(b, v4),
                _ => self.rgb(b, v4),
            }
        } else {
            let inv = self.lit_f32(1.0 / 255.0);
            let mask = self.lit_u32(1023);
            match spec_ch {
                1 => {
                    let sh = self.lit_u32(20);
                    let r0 = self.bin(b, BinaryOperator::ShiftRight, u, sh);
                    let r1 = self.bin(b, BinaryOperator::And, r0, mask);
                    let rf = self.as_f32(b, r1);
                    self.bin(b, BinaryOperator::Multiply, rf, inv)
                }
                2 => {
                    let sh = self.lit_u32(10);
                    let g0 = self.bin(b, BinaryOperator::ShiftRight, u, sh);
                    let g1 = self.bin(b, BinaryOperator::And, g0, mask);
                    let gf = self.as_f32(b, g1);
                    self.bin(b, BinaryOperator::Multiply, gf, inv)
                }
                4 => {
                    let b1 = self.bin(b, BinaryOperator::And, u, mask);
                    let bf = self.as_f32(b, b1);
                    self.bin(b, BinaryOperator::Multiply, bf, inv)
                }
                3 => {
                    let sh20 = self.lit_u32(20);
                    let sh10 = self.lit_u32(10);
                    let r0 = self.bin(b, BinaryOperator::ShiftRight, u, sh20);
                    let r1 = self.bin(b, BinaryOperator::And, r0, mask);
                    let rf = self.as_f32(b, r1);
                    let g0 = self.bin(b, BinaryOperator::ShiftRight, u, sh10);
                    let g1 = self.bin(b, BinaryOperator::And, g0, mask);
                    let gf = self.as_f32(b, g1);
                    let v2 = self.compose(b, self.t_vec2, vec![rf, gf]);
                    self.bin(b, BinaryOperator::Multiply, v2, inv)
                }
                _ => self.unpack_rgb(b, u, false),
            }
        }
    }

    fn spec_swiz(&mut self, b: &mut Block, v3: Handle<Expression>, spec_ch: u8) -> Handle<Expression> {
        match spec_ch {
            1 => self.comp(b, v3, 0),
            2 => self.comp(b, v3, 1),
            4 => self.comp(b, v3, 2),
            3 => self.xy(b, v3),
            _ => v3,
        }
    }

    fn spec_one(&mut self, b: &mut Block, spec_ch: u8) -> Handle<Expression> {
        match spec_ch {
            1 | 2 | 4 => self.lit_f32(1.0),
            3 => self.vec2_f(b, 1.0),
            _ => self.vec3_f(b, 1.0),
        }
    }

    fn spec_ty(&self, spec_ch: u8) -> Handle<Type> {
        match spec_ch {
            1 | 2 | 4 => self.t_f32,
            3 => self.t_vec2,
            _ => self.t_vec3,
        }
    }

    fn finish(mut self, body: Block) -> Module {
        self.func.body = body;
        self.module.entry_points.push(naga::EntryPoint {
            name: "main".into(),
            stage: ShaderStage::Fragment,
            early_depth_test: None,
            workgroup_size: [0, 0, 0],
            workgroup_size_overrides: None,
            function: self.func,
            mesh_info: None,
            task_payload: None,
            incoming_ray_payload: None,
        });
        self.module
    }
}

/// Analyze which TEV stages are live and which sources (textures 0..3,
/// fragment_primary, fragment_secondary, primary, held) are actually read.
struct CombinerPlan {
    ending: u32,
    wanted: [(u32, u32, u32); 6],
    need_held: bool,
    reads_tex: u32,
    reads_frag_pri: bool,
    reads_frag_sec: bool,
}

fn plan_combiner(constants: &[u32; FRAGMENT_CONSTANTS]) -> CombinerPlan {
    let inputs = |op: u32| match op {
        0 => 1,
        4 | 8 | 9 => 3,
        _ => 2,
    };
    let update = constants[24] & 0xFF00;
    let passes = |stage: usize| {
        constants[stage] & 0x000F_000F == 0x000F_000F
            && constants[6 + stage] & 0x700F == 0
            && constants[12 + stage] & 0x000F_000F == 0
            && constants[18 + stage] == 0
    };
    let ops = |stage: usize| ((constants[12 + stage] & 0xF).min(9), ((constants[12 + stage] >> 16) & 0xF).min(9));
    let ending = if constants[27] & SHADOW_WRITE != 0 { 3 } else { !constants[27] >> 8 & 3 };
    let (mut previous, mut held, mut next) = (ending, 0u32, 0u32);
    let mut wanted = [(0u32, 0u32, 0u32); 6];
    for stage in (0..6).rev() {
        let copied = if stage < 4 { next & (update >> (8 + stage) & 1 | (update >> (12 + stage) & 1) << 1) } else { 0 };
        previous |= copied;
        next = next & !copied | held;
        wanted[stage] = (previous, std::mem::take(&mut held), copied);
        if passes(stage) {
            continue;
        }
        let ((color_op, alpha_op), written) = (ops(stage), std::mem::take(&mut previous));
        let mut read = |source: u32, part: u32| match source {
            0..=6 | 0xE => {}
            0xD => held |= part,
            _ => previous |= part,
        };
        let (source, operand) = (constants[stage], constants[6 + stage]);
        if written & 1 != 0 || written != 0 && color_op == 7 {
            (0..inputs(color_op)).for_each(|i| {
                read((source >> (i * 4)) & 0xF, if matches!((operand >> (i * 4)) & 0xF, 2 | 3) { 2 } else { 1 })
            });
        }
        if written & 2 != 0 && color_op != 7 {
            (0..inputs(alpha_op)).for_each(|i| {
                read((source >> (16 + i * 4)) & 0xF, if (operand >> (12 + i * 4)) & 0x7 < 2 { 2 } else { 1 })
            });
        }
    }
    let need_held = held != 0 || wanted.iter().any(|&(_, h, _)| h != 0);
    let mut reads_tex = 0u32;
    let mut reads_frag_pri = false;
    let mut reads_frag_sec = false;
    for (stage, &(written, _, _)) in wanted.iter().enumerate() {
        if passes(stage) || written == 0 {
            continue;
        }
        let (color_op, alpha_op) = ops(stage);
        let source = constants[stage];
        let mut note = |src: u32| match src {
            1 => reads_frag_pri = true,
            2 => reads_frag_sec = true,
            3..=6 => reads_tex |= 1 << (src - 3),
            _ => {}
        };
        if written & 1 != 0 || color_op == 7 {
            for i in 0..inputs(color_op) {
                note((source >> (i * 4)) & 0xF);
            }
        }
        if written & 2 != 0 && color_op != 7 {
            for i in 0..inputs(alpha_op) {
                note((source >> (16 + i * 4)) & 0xF);
            }
        }
    }
    CombinerPlan {
        ending,
        wanted,
        need_held,
        reads_tex,
        reads_frag_pri,
        reads_frag_sec,
    }
}

/// Build a `naga::Module` directly for a PICA200 fragment shader.
/// Returns `None` for rare/unsupported paths so the caller falls back to GLSL.
pub(super) fn build_fragment_module(
    constants: &[u32; FRAGMENT_CONSTANTS],
    writes_depth: bool,
    lighting: &[u32],
    push_constants: bool,
) -> Option<DirectFrag> {
    let (dynamic, config) = (constants[29] != 0, constants[25]);
    if dynamic {
        return None;
    }
    // Shadow D32 marker or depth-writing shaders fall back to tiny GLSL (~5 lines).
    if (constants[27] & SHADOW_D32_MARKER) != 0 || writes_depth {
        return None;
    }
    let shadow_write = (constants[27] & SHADOW_WRITE) != 0;
    if shadow_write {
        return None;
    }

    let plan = plan_combiner(constants);
    let wants_lit = constants[26] != 0 && (plan.reads_frag_pri || plan.reads_frag_sec) && !lighting.is_empty();
    let (compact_lit, lit_mode) = if wants_lit {
        let mode = (if constants[26] & 4 != 0 { 2 } else if constants[26] & 2 != 0 { 1 } else { 0 })
            | (constants[26] & 120);
        if (mode & 3) >= 2 && can_compact_loop(lighting) {
            (true, mode)
        } else {
            return None; // non-compact lighting falls back to GLSL
        }
    } else {
        (false, 0)
    };

    // Determine compact lighting shadow texture reads (if any)
    let mut read = plan.reads_tex;
    let mut eff_shadow_rgb = false;
    let mut shadow_unit = 0u32;
    let mut late_shadow_a: Option<u32> = None;
    let mut eff_want_sp1 = false;
    let mut want_sp0 = false;
    let mut want_sp1 = false;
    let mut spec_ch = 0u8;
    let mut any_dir = false;
    let mut any_point = false;
    let mut any_dist = false;
    let mut all_dist = true;
    let mut any_spot = false;
    let mut any_shadow_rgb = false;
    let mut shadow_pri = false;
    let mut shadow_sec = false;
    let mut allin_spec: Option<(u32, u32, u32, u32, u32)> = None;
    let mut fast_c8 = false;

    if compact_lit {
        let sec_mask = combiner_secondary_mask(constants) & 7;
        let eff_sec = if (lit_mode & 32) != 0 { sec_mask & !1 } else { sec_mask };
        let no_spec0 = (lit_mode & 8) != 0;
        let no_spec1 = (lit_mode & 16) != 0;
        fast_c8 = (lit_mode & 64) != 0;

        let count = lighting[1] as usize;
        let shadow = lighting[3];
        let fresnel_primary = lighting[4] != 0;
        let has_shadow = shadow & 1 != 0;
        shadow_pri = has_shadow && (shadow & 0x200 != 0);
        shadow_sec = has_shadow && (shadow & 0x400 != 0);
        shadow_unit = (shadow >> 4) & 3;
        for slot in 0..count {
            let flags = lighting[29 + slot * 2];
            if flags & 1 != 0 {
                any_dir = true;
                all_dist = false;
            } else {
                any_point = true;
            }
            if flags & 16 != 0 { any_dist = true; } else { all_dist = false; }
            if flags & 32 != 0 && lighting[8 + 6 * 3] != 0 { any_spot = true; }
            if flags & 64 != 0 && (shadow_pri || shadow_sec) { any_shadow_rgb = true; }
        }
        let spec_tail = &lighting[29 + count * 2..];
        if let [w0, w1, spot_nibbles, dist_nibbles, flags] = *spec_tail {
            allin_spec = Some((w0, w1, spot_nibbles, dist_nibbles, flags));
        }
        want_sp0 = (eff_sec & 7) != 0 && !no_spec0;
        want_sp1 = (eff_sec & 7) != 0 && !no_spec1;
        eff_want_sp1 = match allin_spec {
            Some((_, w1, _, _, _)) => want_sp1 && ((w1 >> 24) & 0xFF) != 0,
            None => want_sp1,
        };
        eff_shadow_rgb = match allin_spec {
            Some((_, w1, _, _, _)) => any_shadow_rgb && (w1 & 0xFF) != 0,
            None => any_shadow_rgb,
        };
        spec_ch = if want_sp0 || eff_want_sp1 { eff_sec & 7 } else { 0 };
        if eff_shadow_rgb {
            read |= 1 << shadow_unit;
        }
        let shadow_alpha_unit = (has_shadow && (shadow & 0x800 != 0) && fresnel_primary && (shadow_pri || shadow_sec))
            .then_some(shadow_unit);
        if let Some(u) = shadow_alpha_unit {
            read |= 1 << u;
            if !eff_shadow_rgb {
                late_shadow_a = Some(u);
            }
        }
    }

    // Proctex, cube, or shadow unit0 fall back to GLSL
    let proctex = (config & 0x400 != 0) && (read & 8 != 0);
    if proctex {
        return None;
    }
    let unit_on = [
        (config & read & 1) != 0,
        (config & read & 2) != 0,
        (config & read & 4) != 0,
    ];
    if unit_on[0] && (config & CUBE) != 0 {
        return None;
    }
    let shadow_unit0 = unit_on[0] && (config & SHADOW) != 0;
    let apart_on = [
        unit_on[0] && !shadow_unit0 && (config & (0x100_0000 << 0)) != 0,
        unit_on[1] && (config & (0x100_0000 << 1)) != 0,
        unit_on[2] && (config & (0x100_0000 << 2)) != 0,
    ];
    let fog = (constants[24] & 7) == 5;
    let alpha_test = (constants[27] & 1) != 0;
    let no_color = (constants[27] & 0x100) != 0;
    let no_alpha = (constants[27] & 0x200) != 0;

    let projected0 = unit_on[0] && !shadow_unit0 && (config & 0x1000_0000) != 0;
    let unit2_uses_tc2 = unit_on[2] && (config & (1 << 13)) == 0;
    let unit2_uses_tc01 = unit_on[2] && (config & (1 << 13)) != 0;

    let vuse = VaryingUse {
        color: true, // matches raster.frag / trim_stage_pair (in_color is never trimmed)
        tc01: unit_on[0] || unit_on[1] || unit2_uses_tc01,
        tc2: unit2_uses_tc2,
        quat: compact_lit,
        view: compact_lit || projected0 || shadow_unit0,
        frag_coord: fog,
    };

    let mut b = Builder::new(vuse, fog, compact_lit, unit_on, apart_on, push_constants);
    let mut body = Block::new();

    // Locals for textures0..3, fragment_primary, fragment_secondary
    let mut tex_locals: [Option<Handle<Expression>>; 4] = [None; 4];
    for n in 0..4 {
        if (read & (1 << n)) != 0 {
            tex_locals[n] = Some(b.local(b.t_vec4, None));
        }
    }
    let need_fp = compact_lit || plan.reads_frag_pri;
    let need_fs = compact_lit || plan.reads_frag_sec;
    let fp_ptr = if need_fp {
        let z = b.zero(b.t_vec4);
        let p = b.local(b.t_vec4, None);
        b.store(&mut body, p, z);
        Some(p)
    } else {
        None
    };
    let fs_ptr = if need_fs {
        let z = b.zero(b.t_vec4);
        let p = b.local(b.t_vec4, None);
        b.store(&mut body, p, z);
        Some(p)
    } else {
        None
    };

    let emit_textures = |b: &mut Builder, body: &mut Block, tex_locals: &[Option<Handle<Expression>>; 4]| {
        for n in 0..3 {
            let Some(tex_ptr) = tex_locals[n] else { continue };
            if (config & (1 << n)) == 0 {
                let z = b.lit_f32(0.0);
                let o = b.lit_f32(1.0);
                let v = b.compose(body, b.t_vec4, vec![z, z, z, o]);
                b.store(body, tex_ptr, v);
                continue;
            }
            if n == 0 && shadow_unit0 {
                // shadow(in_texcoords01.xy, in_view.w)
                let (gt, _) = b.g_tex[0].unwrap();
                let img = b.global_expr(gt);
                let tc01 = b.arg_tc01.unwrap();
                let uv_init = b.xy(body, tc01);
                let w = b.comp(body, b.arg_view.unwrap(), 3);
                let fog_u = b.draw_member_load(body, 12);
                let scfg = b.comp(body, fog_u, 1);
                let u1 = b.lit_u32(1);
                let u0 = b.lit_u32(0);
                let bit0 = b.bin(body, BinaryOperator::And, scfg, u1);
                let div_w = b.bin(body, BinaryOperator::Equal, bit0, u0);
                let uv_ptr = b.local(b.t_vec2, None);
                b.store(body, uv_ptr, uv_init);
                {
                    let mut acc = Block::new();
                    let w2 = b.splat(&mut acc, VectorSize::Bi, w);
                    let d = b.bin(&mut acc, BinaryOperator::Divide, uv_init, w2);
                    b.store(&mut acc, uv_ptr, d);
                    body.push(Statement::If { condition: div_w, accept: acc, reject: Block::new() }, Span::UNDEFINED);
                }
                let uv = b.load(body, uv_ptr);
                let lod0 = b.lit_i32(0);
                let sz_u = b.emit(body, Expression::ImageQuery { image: img, query: naga::ImageQuery::Size { level: Some(lod0) } });
                let sz_i = b.as_i32(body, sz_u);
                let sz_f = b.as_f32(body, sz_u);
                let uvx = b.comp(body, uv, 0);
                let uvy_raw = b.comp(body, uv, 1);
                let uvy = if (config & 0x1_0000) != 0 {
                    uvy_raw
                } else {
                    let f1 = b.lit_f32(1.0);
                    b.bin(body, BinaryOperator::Subtract, f1, uvy_raw)
                };
                let st = b.compose(body, b.t_vec2, vec![uvx, uvy]);
                let scaled = b.bin(body, BinaryOperator::Multiply, sz_f, st);
                let half2 = b.vec2_f(body, 0.5);
                let at = b.bin(body, BinaryOperator::Subtract, scaled, half2);
                let low = b.math1(body, MathFunction::Floor, at);
                let i_v = b.as_i32(body, low);
                let ix = b.comp(body, i_v, 0);
                let iy = b.comp(body, i_v, 1);
                let szx = b.comp(body, sz_i, 0);
                let szy = b.comp(body, sz_i, 1);
                let im1 = b.lit_i32(-1);
                let c0 = b.bin(body, BinaryOperator::Less, ix, im1);
                let c1 = b.bin(body, BinaryOperator::Less, iy, im1);
                let c2 = b.bin(body, BinaryOperator::GreaterEqual, ix, szx);
                let c3 = b.bin(body, BinaryOperator::GreaterEqual, iy, szy);
                let oob0 = b.bin(body, BinaryOperator::LogicalOr, c0, c1);
                let oob1 = b.bin(body, BinaryOperator::LogicalOr, c2, c3);
                let oob = b.bin(body, BinaryOperator::LogicalOr, oob0, oob1);

                let res_ptr = b.local(b.t_f32, None);
                let mut acc_oob = Block::new();
                let f1 = b.lit_f32(1.0);
                b.store(&mut acc_oob, res_ptr, f1);

                let mut rej_in = Block::new();
                let aw = b.math1(&mut rej_in, MathFunction::Abs, w);
                let f1 = b.lit_f32(1.0);
                let mw = b.math2(&mut rej_in, MathFunction::Min, aw, f1);
                let f24 = b.lit_f32(16777215.0);
                let zf = b.bin(&mut rej_in, BinaryOperator::Multiply, mw, f24);
                let zi = b.as_i32(&mut rej_in, zf);
                let bias_m = b.lit_u32(0xFF_FFFE);
                let bias_u = b.bin(&mut rej_in, BinaryOperator::And, scfg, bias_m);
                let bias_i = b.as_i32(&mut rej_in, bias_u);
                let zd = b.bin(&mut rej_in, BinaryOperator::Subtract, zi, bias_i);
                let i0 = b.lit_i32(0);
                let zm = b.math2(&mut rej_in, MathFunction::Max, i0, zd);
                let z_u = b.as_u32(&mut rej_in, zm);

                let f_v = b.bin(&mut rej_in, BinaryOperator::Subtract, at, low);
                let fx = b.comp(&mut rej_in, f_v, 0);
                let fy = b.comp(&mut rej_in, f_v, 1);

                let szux = b.comp(&mut rej_in, sz_u, 0);
                let szuy = b.comp(&mut rej_in, sz_u, 1);

                let eval_stex = |b: &mut Builder, blk: &mut Block, dx: i32, dy: i32| -> Handle<Expression> {
                    let px = if dx == 0 {
                        ix
                    } else {
                        let d = b.lit_i32(dx);
                        b.bin(blk, BinaryOperator::Add, ix, d)
                    };
                    let py = if dy == 0 {
                        iy
                    } else {
                        let d = b.lit_i32(dy);
                        b.bin(blk, BinaryOperator::Add, iy, d)
                    };
                    let ux = b.as_u32(blk, px);
                    let uy = b.as_u32(blk, py);
                    let bx = b.bin(blk, BinaryOperator::GreaterEqual, ux, szux);
                    let by = b.bin(blk, BinaryOperator::GreaterEqual, uy, szuy);
                    let out_c = b.bin(blk, BinaryOperator::LogicalOr, bx, by);
                    let out_p = b.local(b.t_f32, None);
                    let mut a_blk = Block::new();
                    let f1 = b.lit_f32(1.0);
                    b.store(&mut a_blk, out_p, f1);
                    let mut r_blk = Block::new();
                    let coord = b.compose(&mut r_blk, b.t_ivec2, vec![px, py]);
                    let lod0 = b.lit_i32(0);
                    let t = b.emit(&mut r_blk, Expression::ImageLoad {
                        image: img,
                        coordinate: coord,
                        array_index: None,
                        sample: None,
                        level: Some(lod0),
                    });
                    let trgb = b.rgb(&mut r_blk, t);
                    let f255 = b.lit_f32(255.0);
                    let half3 = b.vec3_f(&mut r_blk, 0.5);
                    let s0 = b.bin(&mut r_blk, BinaryOperator::Multiply, trgb, f255);
                    let s1 = b.bin(&mut r_blk, BinaryOperator::Add, s0, half3);
                    let bytes = b.as_u32(&mut r_blk, s1);
                    let br = b.comp(&mut r_blk, bytes, 0);
                    let bg = b.comp(&mut r_blk, bytes, 1);
                    let bb = b.comp(&mut r_blk, bytes, 2);
                    let u16_ = b.lit_u32(16);
                    let u8_ = b.lit_u32(8);
                    let d0 = b.bin(&mut r_blk, BinaryOperator::ShiftLeft, br, u16_);
                    let d1 = b.bin(&mut r_blk, BinaryOperator::ShiftLeft, bg, u8_);
                    let d01 = b.bin(&mut r_blk, BinaryOperator::InclusiveOr, d0, d1);
                    let depth = b.bin(&mut r_blk, BinaryOperator::InclusiveOr, d01, bb);
                    let le = b.bin(&mut r_blk, BinaryOperator::LessEqual, depth, z_u);
                    let f0 = b.lit_f32(0.0);
                    let ta = b.comp(&mut r_blk, t, 3);
                    let sv = b.select(&mut r_blk, le, f0, ta);
                    b.store(&mut r_blk, out_p, sv);
                    blk.push(Statement::If { condition: out_c, accept: a_blk, reject: r_blk }, Span::UNDEFINED);
                    b.load(blk, out_p)
                };

                let t00 = eval_stex(b, &mut rej_in, 0, 0);
                let t10 = eval_stex(b, &mut rej_in, 1, 0);
                let t01 = eval_stex(b, &mut rej_in, 0, 1);
                let t11 = eval_stex(b, &mut rej_in, 1, 1);
                let m0 = b.math3(&mut rej_in, MathFunction::Mix, t00, t10, fx);
                let m1 = b.math3(&mut rej_in, MathFunction::Mix, t01, t11, fx);
                let m = b.math3(&mut rej_in, MathFunction::Mix, m0, m1, fy);
                b.store(&mut rej_in, res_ptr, m);

                body.push(Statement::If { condition: oob, accept: acc_oob, reject: rej_in }, Span::UNDEFINED);
                let sv = b.load(body, res_ptr);
                let s4 = b.splat(body, VectorSize::Quad, sv);
                b.store(body, tex_ptr, s4);
                continue;
            }
            let units_ptr = b.draw_member_ptr(body, 2);
            let unit_n_ptr = b.access_idx(body, units_ptr, n as u32);
            let unit_n = b.load(body, unit_n_ptr);
            // bias = float(int(units[n].z) >> 16) / 256.0
            let uz = b.comp(body, unit_n, 2);
            let uzi = b.as_i32(body, uz);
            let sh16 = b.lit_u32(16);
            let shifted = b.bin(body, BinaryOperator::ShiftRight, uzi, sh16);
            let sf = b.as_f32(body, shifted);
            let d256 = b.lit_f32(256.0);
            let bias = b.bin(body, BinaryOperator::Divide, sf, d256);

            // st coordinates
            let (sx, sy_raw) = match n {
                0 if projected0 => {
                    let tc01 = b.arg_tc01.unwrap();
                    let xy = b.xy(body, tc01);
                    let vw = b.comp(body, b.arg_view.unwrap(), 3);
                    let vw2 = b.splat(body, VectorSize::Bi, vw);
                    let uv = b.bin(body, BinaryOperator::Divide, xy, vw2);
                    (b.comp(body, uv, 0), b.comp(body, uv, 1))
                }
                0 => {
                    let tc01 = b.arg_tc01.unwrap();
                    (b.comp(body, tc01, 0), b.comp(body, tc01, 1))
                }
                2 if (config & (1 << 13)) == 0 => {
                    let tc2 = b.arg_tc2.unwrap();
                    (b.comp(body, tc2, 0), b.comp(body, tc2, 1))
                }
                _ => {
                    let tc01 = b.arg_tc01.unwrap();
                    (b.comp(body, tc01, 2), b.comp(body, tc01, 3))
                }
            };
            let sy = if (config & (0x1_0000 << n)) == 0 {
                let one = b.lit_f32(1.0);
                b.bin(body, BinaryOperator::Subtract, one, sy_raw)
            } else {
                sy_raw
            };
            let st = b.compose(body, b.t_vec2, vec![sx, sy]);

            let emit_sample = |b: &mut Builder, blk: &mut Block| -> Handle<Expression> {
                let (gt, gs) = b.g_tex[n].unwrap();
                let img = b.global_expr(gt);
                let smp = b.global_expr(gs);
                let s0 = b.emit(
                    blk,
                    Expression::ImageSample {
                        image: img,
                        sampler: smp,
                        gather: None,
                        coordinate: st,
                        array_index: None,
                        offset: None,
                        level: SampleLevel::Bias(bias),
                        depth_ref: None,
                        clamp_to_edge: false,
                    },
                );
                if apart_on[n] {
                    let (gat, gas) = b.g_alpha[n].unwrap();
                    let aimg = b.global_expr(gat);
                    let asmp = b.global_expr(gas);
                    let sa = b.emit(
                        blk,
                        Expression::ImageSample {
                            image: aimg,
                            sampler: asmp,
                            gather: None,
                            coordinate: st,
                            array_index: None,
                            offset: None,
                            level: SampleLevel::Bias(bias),
                            depth_ref: None,
                            clamp_to_edge: false,
                        },
                    );
                    let r = b.comp(blk, s0, 0);
                    let g = b.comp(blk, s0, 1);
                    let bl = b.comp(blk, s0, 2);
                    let a = b.comp(blk, sa, 0);
                    b.compose(blk, b.t_vec4, vec![r, g, bl, a])
                } else {
                    s0
                }
            };

            if (config & (0x10_0000 << n)) == 0 {
                // BORDER check: outside(n, st)
                let cfg_u = b.comp(body, unit_n, 0);
                let u12 = b.lit_u32(12);
                let u8_ = b.lit_u32(8);
                let u3 = b.lit_u32(3);
                let u1 = b.lit_u32(1);
                let f0 = b.lit_f32(0.0);
                let f1 = b.lit_f32(1.0);
                let ws0 = b.bin(body, BinaryOperator::ShiftRight, cfg_u, u12);
                let ws1 = b.bin(body, BinaryOperator::And, ws0, u3);
                let ws_eq = b.bin(body, BinaryOperator::Equal, ws1, u1);
                let sx_lt = b.bin(body, BinaryOperator::Less, sx, f0);
                let sx_ge = b.bin(body, BinaryOperator::GreaterEqual, sx, f1);
                let sx_out = b.bin(body, BinaryOperator::LogicalOr, sx_lt, sx_ge);
                let bs = b.bin(body, BinaryOperator::LogicalAnd, ws_eq, sx_out);

                let wt0 = b.bin(body, BinaryOperator::ShiftRight, cfg_u, u8_);
                let wt1 = b.bin(body, BinaryOperator::And, wt0, u3);
                let wt_eq = b.bin(body, BinaryOperator::Equal, wt1, u1);
                let sy_lt = b.bin(body, BinaryOperator::Less, sy, f0);
                let sy_ge = b.bin(body, BinaryOperator::GreaterEqual, sy, f1);
                let sy_out = b.bin(body, BinaryOperator::LogicalOr, sy_lt, sy_ge);
                let bt = b.bin(body, BinaryOperator::LogicalAnd, wt_eq, sy_out);

                let is_out = b.bin(body, BinaryOperator::LogicalOr, bs, bt);

                let mut accept = Block::new();
                let uy = b.comp(&mut accept, unit_n, 1);
                let unpacked = b.math1(&mut accept, MathFunction::Unpack4x8unorm, uy);
                b.store(&mut accept, tex_ptr, unpacked);

                let mut reject = Block::new();
                let sampled = emit_sample(b, &mut reject);
                b.store(&mut reject, tex_ptr, sampled);

                body.push(Statement::If { condition: is_out, accept, reject }, Span::UNDEFINED);
            } else {
                let sampled = emit_sample(b, body);
                b.store(body, tex_ptr, sampled);
            }
        }
        if let Some(tex3_ptr) = tex_locals[3] {
            let z = b.lit_f32(0.0);
            let o = b.lit_f32(1.0);
            let v = b.compose(body, b.t_vec4, vec![z, z, z, o]);
            b.store(body, tex3_ptr, v);
        }
    };

    let late_tex = compact_lit && !eff_shadow_rgb;
    if !late_tex {
        emit_textures(&mut b, &mut body, &tex_locals);
    }

    // ---- Compact lighting (allin unrolled OR runtime loop) ----
    if compact_lit {
        let q = b.arg_quat.unwrap();
        let q2 = b.math2(&mut body, MathFunction::Dot, q, q);
        let normal_ptr = b.local(b.t_vec3, None);
        let f0 = b.lit_f32(0.0);
        let q2_gt = b.bin(&mut body, BinaryOperator::Greater, q2, f0);
        {
            let mut accept = Block::new();
            let f2 = b.lit_f32(2.0);
            let iq2 = b.bin(&mut accept, BinaryOperator::Divide, f2, q2);
            let qx = b.comp(&mut accept, q, 0);
            let qy = b.comp(&mut accept, q, 1);
            let qz = b.comp(&mut accept, q, 2);
            let qw = b.comp(&mut accept, q, 3);
            let qxz = b.bin(&mut accept, BinaryOperator::Multiply, qx, qz);
            let qwy = b.bin(&mut accept, BinaryOperator::Multiply, qw, qy);
            let nx0 = b.bin(&mut accept, BinaryOperator::Add, qxz, qwy);
            let nx = b.bin(&mut accept, BinaryOperator::Multiply, nx0, iq2);

            let qyz = b.bin(&mut accept, BinaryOperator::Multiply, qy, qz);
            let qwx = b.bin(&mut accept, BinaryOperator::Multiply, qw, qx);
            let ny0 = b.bin(&mut accept, BinaryOperator::Subtract, qyz, qwx);
            let ny = b.bin(&mut accept, BinaryOperator::Multiply, ny0, iq2);

            let qxx = b.bin(&mut accept, BinaryOperator::Multiply, qx, qx);
            let qyy = b.bin(&mut accept, BinaryOperator::Multiply, qy, qy);
            let xy2 = b.bin(&mut accept, BinaryOperator::Add, qxx, qyy);
            let xy2s = b.bin(&mut accept, BinaryOperator::Multiply, xy2, iq2);
            let f1 = b.lit_f32(1.0);
            let nz = b.bin(&mut accept, BinaryOperator::Subtract, f1, xy2s);
            let nv = b.compose(&mut accept, b.t_vec3, vec![nx, ny, nz]);
            b.store(&mut accept, normal_ptr, nv);

            let mut reject = Block::new();
            let z0 = b.lit_f32(0.0);
            let o1 = b.lit_f32(1.0);
            let def_n = b.compose(&mut reject, b.t_vec3, vec![z0, z0, o1]);
            b.store(&mut reject, normal_ptr, def_n);

            body.push(Statement::If { condition: q2_gt, accept, reject }, Span::UNDEFINED);
        }
        let normal = b.load(&mut body, normal_ptr);
        let view = b.rgb(&mut body, b.arg_view.unwrap());

        let (inv_v, dot_nv, rr_thr_top) = if eff_want_sp1 {
            let v2 = b.math2(&mut body, MathFunction::Dot, view, view);
            let z0 = b.lit_f32(0.0);
            let v2_gt = b.bin(&mut body, BinaryOperator::Greater, v2, z0);
            let isq = b.math1(&mut body, MathFunction::InverseSqrt, v2);
            let iv = b.select(&mut body, v2_gt, isq, z0);
            let dnv0 = b.math2(&mut body, MathFunction::Dot, normal, view);
            let dnv = b.bin(&mut body, BinaryOperator::Multiply, dnv0, iv);
            let thr = if allin_spec.is_some() {
                let meta = b.draw_member_load(&mut body, 14);
                let my = b.comp(&mut body, meta, 1);
                let u16_ = b.lit_u32(16);
                let hi = b.bin(&mut body, BinaryOperator::ShiftRight, my, u16_);
                let hf = b.as_f32(&mut body, hi);
                let inv65535 = b.lit_f32(1.0 / 65535.0);
                Some(b.bin(&mut body, BinaryOperator::Multiply, hf, inv65535))
            } else {
                None
            };
            (Some(iv), Some(dnv), thr)
        } else {
            (None, None, None)
        };

        let sh_rgb = if eff_shadow_rgb {
            let st = b.load(&mut body, tex_locals[shadow_unit as usize].unwrap());
            Some(b.rgb(&mut body, st))
        } else {
            None
        };

        let diff_acc = b.local(b.t_vec3, None);
        let ga = b.draw_member_load(&mut body, 7);
        let ga_rgb = b.rgb(&mut body, ga);
        b.store(&mut body, diff_acc, ga_rgb);

        let spec_acc = if spec_ch != 0 {
            let ty = b.spec_ty(spec_ch);
            let z = b.zero(ty);
            let p = b.local(ty, None);
            b.store(&mut body, p, z);
            Some(p)
        } else {
            None
        };

        let opt_lights_ptr = b.draw_member_ptr(&mut body, 13);

        if let Some((w0, w1, spot_nibbles, dist_nibbles, flags)) = allin_spec {
            let active = w0 & 0xFF;
            let dir_mask = (w0 >> 8) & 0xFF;
            let dist_mask = (w0 >> 16) & 0xFF;
            let amb_mask = (w0 >> 24) & 0xFF;
            let shad_mask = w1 & 0xFF;
            let diff_mask = (w1 >> 8) & 0xFF;
            let sp0_mask = (w1 >> 16) & 0xFF;
            let sp1_mask = (w1 >> 24) & 0xFF;
            let early_cull = (flags & 1) != 0;

            for k in 0..active {
                let is_dir = ((dir_mask >> k) & 1) != 0;
                let sn = (spot_nibbles >> (k * 4)) & 15;
                let has_spot = any_spot && sn < 8;
                let dn = (dist_nibbles >> (k * 4)) & 15;
                let has_dist = any_dist && !is_dir && ((dist_mask >> k) & 1) != 0 && dn < 8;
                let has_diff = ((diff_mask >> k) & 1) != 0;
                let has_amb = ((amb_mask >> k) & 1) != 0;
                let has_sp0 = want_sp0 && ((sp0_mask >> k) & 1) != 0;
                let has_sp1 = eff_want_sp1 && ((sp1_mask >> k) & 1) != 0;
                let is_shad = eff_shadow_rgb && ((shad_mask >> k) & 1) != 0;
                if !has_diff && !has_amb && !has_sp0 && !has_sp1 {
                    continue;
                }
                let need_dot_ln = has_diff || has_sp0 || has_sp1;
                let do_early_cull = early_cull && has_diff && !has_amb && !has_sp0 && !has_sp1;

                // Build nested conditional blocks bottom-up via a stack of (cond, outer_block)
                let mut stack: Vec<(Handle<Expression>, Block)> = Vec::new();
                let mut cur = Block::new();

                let l_ptr = b.access_idx(&mut cur, opt_lights_ptr, k);
                let pb_ptr = b.access_idx(&mut cur, l_ptr, 0);
                let pb = b.load(&mut cur, pb_ptr);
                let pb_xyz = b.rgb(&mut cur, pb);

                let atten: Handle<Expression>;
                let mut dot_ln: Option<Handle<Expression>> = None;
                let mut dot_vl: Option<Handle<Expression>> = None;

                if is_dir {
                    let lv = pb_xyz;
                    if do_early_cull {
                        let dln = b.math2(&mut cur, MathFunction::Dot, lv, normal);
                        let z0 = b.lit_f32(0.0);
                        let cond = b.bin(&mut cur, BinaryOperator::Greater, dln, z0);
                        dot_ln = Some(dln);
                        stack.push((cond, std::mem::take(&mut cur)));
                    }
                    if has_spot {
                        let sp_ptr = b.access_idx(&mut cur, l_ptr, 2);
                        let sp = b.load(&mut cur, sp_ptr);
                        let sp_xyz = b.rgb(&mut cur, sp);
                        let sp_w = b.comp(&mut cur, sp, 3);
                        let sd = b.math2(&mut cur, MathFunction::Dot, lv, sp_xyz);
                        let z0 = b.lit_f32(0.0);
                        let spw_gt = b.bin(&mut cur, BinaryOperator::Greater, sp_w, z0);
                        let sd_le = b.bin(&mut cur, BinaryOperator::LessEqual, sd, z0);
                        let sd2 = b.bin(&mut cur, BinaryOperator::Multiply, sd, sd);
                        let sd2_lt = b.bin(&mut cur, BinaryOperator::Less, sd2, sp_w);
                        let fail_inner = b.bin(&mut cur, BinaryOperator::LogicalOr, sd_le, sd2_lt);
                        let fail = b.bin(&mut cur, BinaryOperator::LogicalAnd, spw_gt, fail_inner);
                        let pass = b.unary(&mut cur, UnaryOperator::LogicalNot, fail);
                        stack.push((pass, std::mem::take(&mut cur)));

                        let z0 = b.lit_f32(0.0);
                        let msd = b.math2(&mut cur, MathFunction::Max, sd, z0);
                        let rv = b.lit_f32((sn as f32 + 8.5) * (1.0 / 30.0));
                        let a = b.lm8_lut_u(&mut cur, msd, rv);
                        let cond = b.bin(&mut cur, BinaryOperator::NotEqual, a, z0);
                        atten = a;
                        stack.push((cond, std::mem::take(&mut cur)));
                    } else {
                        atten = b.lit_f32(1.0);
                    }
                    if need_dot_ln && !do_early_cull {
                        dot_ln = Some(b.math2(&mut cur, MathFunction::Dot, lv, normal));
                    }
                    if has_sp1 {
                        let dvl0 = b.math2(&mut cur, MathFunction::Dot, view, lv);
                        dot_vl = Some(b.bin(&mut cur, BinaryOperator::Multiply, dvl0, inv_v.unwrap()));
                    }
                } else {
                    let lv = b.bin(&mut cur, BinaryOperator::Add, pb_xyz, view);
                    let need_d2 = has_dist || has_spot || need_dot_ln || has_sp1;
                    let d2 = if need_d2 { Some(b.math2(&mut cur, MathFunction::Dot, lv, lv)) } else { None };
                    if has_dist {
                        let ds_ptr = b.access_idx(&mut cur, l_ptr, 1);
                        let ds_x_ptr = b.access_idx(&mut cur, ds_ptr, 0);
                        let ds_x = b.load(&mut cur, ds_x_ptr);
                        let ge = b.bin(&mut cur, BinaryOperator::GreaterEqual, d2.unwrap(), ds_x);
                        let pass = b.unary(&mut cur, UnaryOperator::LogicalNot, ge);
                        stack.push((pass, std::mem::take(&mut cur)));
                    }
                    let dl_raw = if do_early_cull {
                        let d = b.math2(&mut cur, MathFunction::Dot, lv, normal);
                        let z0 = b.lit_f32(0.0);
                        let cond = b.bin(&mut cur, BinaryOperator::Greater, d, z0);
                        stack.push((cond, std::mem::take(&mut cur)));
                        Some(d)
                    } else {
                        None
                    };
                    let need_inv_d = has_spot || has_dist || need_dot_ln || has_sp1;
                    let inv_d: Option<Handle<Expression>>;
                    let mut a_val: Handle<Expression>;
                    if has_spot {
                        let sp_ptr = b.access_idx(&mut cur, l_ptr, 2);
                        let sp = b.load(&mut cur, sp_ptr);
                        let sp_xyz = b.rgb(&mut cur, sp);
                        let sp_w = b.comp(&mut cur, sp, 3);
                        let sd_raw = b.math2(&mut cur, MathFunction::Dot, lv, sp_xyz);
                        let z0 = b.lit_f32(0.0);
                        let spw_gt = b.bin(&mut cur, BinaryOperator::Greater, sp_w, z0);
                        let sd_le = b.bin(&mut cur, BinaryOperator::LessEqual, sd_raw, z0);
                        let sd2 = b.bin(&mut cur, BinaryOperator::Multiply, sd_raw, sd_raw);
                        let d2_spw = b.bin(&mut cur, BinaryOperator::Multiply, d2.unwrap(), sp_w);
                        let sd2_lt = b.bin(&mut cur, BinaryOperator::Less, sd2, d2_spw);
                        let fail_in = b.bin(&mut cur, BinaryOperator::LogicalOr, sd_le, sd2_lt);
                        let fail = b.bin(&mut cur, BinaryOperator::LogicalAnd, spw_gt, fail_in);
                        let pass = b.unary(&mut cur, UnaryOperator::LogicalNot, fail);
                        stack.push((pass, std::mem::take(&mut cur)));

                        let z0 = b.lit_f32(0.0);
                        let d2_gt = b.bin(&mut cur, BinaryOperator::Greater, d2.unwrap(), z0);
                        let isq = b.math1(&mut cur, MathFunction::InverseSqrt, d2.unwrap());
                        let id = b.select(&mut cur, d2_gt, isq, z0);
                        inv_d = Some(id);
                        let sdn = b.bin(&mut cur, BinaryOperator::Multiply, sd_raw, id);
                        let msd = b.math2(&mut cur, MathFunction::Max, sdn, z0);
                        let rv = b.lit_f32((sn as f32 + 8.5) * (1.0 / 30.0));
                        a_val = b.lm8_lut_u(&mut cur, msd, rv);
                        let cond = b.bin(&mut cur, BinaryOperator::NotEqual, a_val, z0);
                        stack.push((cond, std::mem::take(&mut cur)));
                    } else {
                        inv_d = if need_inv_d {
                            let z0 = b.lit_f32(0.0);
                            let d2_gt = b.bin(&mut cur, BinaryOperator::Greater, d2.unwrap(), z0);
                            let isq = b.math1(&mut cur, MathFunction::InverseSqrt, d2.unwrap());
                            Some(b.select(&mut cur, d2_gt, isq, z0))
                        } else {
                            None
                        };
                        a_val = b.lit_f32(1.0);
                    }
                    if has_dist {
                        let dist = b.bin(&mut cur, BinaryOperator::Multiply, d2.unwrap(), inv_d.unwrap());
                        let ds_ptr = b.access_idx(&mut cur, l_ptr, 1);
                        let ds_y_ptr = b.access_idx(&mut cur, ds_ptr, 1);
                        let ds_y = b.load(&mut cur, ds_y_ptr);
                        let pb_w = b.comp(&mut cur, pb, 3);
                        let p0 = b.bin(&mut cur, BinaryOperator::Multiply, dist, ds_y);
                        let p1 = b.bin(&mut cur, BinaryOperator::Add, p0, pb_w);
                        let place = b.clamp01_scalar(&mut cur, p1);
                        let rv = b.lit_f32((dn as f32 + 16.5) * (1.0 / 30.0));
                        let da = b.lm8_lut_u(&mut cur, place, rv);
                        a_val = b.bin(&mut cur, BinaryOperator::Multiply, a_val, da);
                        let z0 = b.lit_f32(0.0);
                        let cond = b.bin(&mut cur, BinaryOperator::NotEqual, a_val, z0);
                        stack.push((cond, std::mem::take(&mut cur)));
                    }
                    atten = a_val;
                    if need_dot_ln {
                        let id = inv_d.unwrap();
                        dot_ln = Some(if let Some(dr) = dl_raw {
                            b.bin(&mut cur, BinaryOperator::Multiply, dr, id)
                        } else {
                            let d = b.math2(&mut cur, MathFunction::Dot, lv, normal);
                            b.bin(&mut cur, BinaryOperator::Multiply, d, id)
                        });
                    }
                    if has_sp1 {
                        let dvl0 = b.math2(&mut cur, MathFunction::Dot, view, lv);
                        let scale = b.bin(&mut cur, BinaryOperator::Multiply, inv_d.unwrap(), inv_v.unwrap());
                        dot_vl = Some(b.bin(&mut cur, BinaryOperator::Multiply, dvl0, scale));
                    }
                }

                // Accumulate primary
                let col_ptr = b.access_idx(&mut cur, l_ptr, 3);
                if has_diff || has_amb {
                    let pa = if is_shad && shadow_pri {
                        b.bin(&mut cur, BinaryOperator::Multiply, atten, sh_rgb.unwrap())
                    } else {
                        atten
                    };
                    if has_diff {
                        let cx_ptr = b.access_idx(&mut cur, col_ptr, 0);
                        let cx = b.load(&mut cur, cx_ptr);
                        let dc = b.unpack_rgb(&mut cur, cx, fast_c8);
                        let f_ln = if do_early_cull {
                            dot_ln.unwrap()
                        } else {
                            let z0 = b.lit_f32(0.0);
                            b.math2(&mut cur, MathFunction::Max, dot_ln.unwrap(), z0)
                        };
                        let w = b.bin(&mut cur, BinaryOperator::Multiply, f_ln, pa);
                        let term = b.bin(&mut cur, BinaryOperator::Multiply, dc, w);
                        let prev = b.load(&mut cur, diff_acc);
                        let next = b.bin(&mut cur, BinaryOperator::Add, prev, term);
                        b.store(&mut cur, diff_acc, next);
                    }
                    if has_amb {
                        let cy_ptr = b.access_idx(&mut cur, col_ptr, 1);
                        let cy = b.load(&mut cur, cy_ptr);
                        let ac = b.unpack_rgb(&mut cur, cy, fast_c8);
                        let term = b.bin(&mut cur, BinaryOperator::Multiply, ac, pa);
                        let prev = b.load(&mut cur, diff_acc);
                        let next = b.bin(&mut cur, BinaryOperator::Add, prev, term);
                        b.store(&mut cur, diff_acc, next);
                    }
                }

                // Accumulate secondary
                if has_sp0 || has_sp1 {
                    let sa = if is_shad && shadow_sec {
                        let ss = b.spec_swiz(&mut cur, sh_rgb.unwrap(), spec_ch);
                        b.bin(&mut cur, BinaryOperator::Multiply, atten, ss)
                    } else {
                        atten
                    };
                    let sp_ptr = spec_acc.unwrap();
                    if has_sp0 {
                        let cz_ptr = b.access_idx(&mut cur, col_ptr, 2);
                        let cz = b.load(&mut cur, cz_ptr);
                        let sc = b.unpack_spec(&mut cur, cz, spec_ch, fast_c8);
                        let rv = b.lit_f32(2.5 / 30.0);
                        let lut = b.lm8_lut_s(&mut cur, dot_ln.unwrap(), rv);
                        let w = b.bin(&mut cur, BinaryOperator::Multiply, lut, sa);
                        let term = b.bin(&mut cur, BinaryOperator::Multiply, sc, w);
                        let prev = b.load(&mut cur, sp_ptr);
                        let next = b.bin(&mut cur, BinaryOperator::Add, prev, term);
                        b.store(&mut cur, sp_ptr, next);
                    }
                    if has_sp1 {
                        let s_nh = b.bin(&mut cur, BinaryOperator::Add, dot_nv.unwrap(), dot_ln.unwrap());
                        let z0 = b.lit_f32(0.0);
                        let c1 = b.bin(&mut cur, BinaryOperator::Greater, s_nh, z0);
                        let c2 = b.bin(&mut cur, BinaryOperator::Equal, rr_thr_top.unwrap(), z0);
                        let cond_outer = b.bin(&mut cur, BinaryOperator::LogicalOr, c1, c2);
                        let mut blk_outer = Block::new();
                        let f2 = b.lit_f32(2.0);
                        let eps = b.lit_f32(1e-12);
                        let dvl2 = b.bin(&mut blk_outer, BinaryOperator::Multiply, f2, dot_vl.unwrap());
                        let h2_0 = b.bin(&mut blk_outer, BinaryOperator::Add, f2, dvl2);
                        let h2 = b.math2(&mut blk_outer, MathFunction::Max, h2_0, eps);
                        let s_nh2 = b.bin(&mut blk_outer, BinaryOperator::Multiply, s_nh, s_nh);
                        let h2_thr = b.bin(&mut blk_outer, BinaryOperator::Multiply, h2, rr_thr_top.unwrap());
                        let cond_inner = b.bin(&mut blk_outer, BinaryOperator::GreaterEqual, s_nh2, h2_thr);
                        let mut blk_inner = Block::new();
                        let z0 = b.lit_f32(0.0);
                        let msnh = b.math2(&mut blk_inner, MathFunction::Max, s_nh, z0);
                        let ih2 = b.math1(&mut blk_inner, MathFunction::InverseSqrt, h2);
                        let nh = b.bin(&mut blk_inner, BinaryOperator::Multiply, msnh, ih2);
                        let cw_ptr = b.access_idx(&mut blk_inner, col_ptr, 3);
                        let cw = b.load(&mut blk_inner, cw_ptr);
                        let sc = b.unpack_spec(&mut blk_inner, cw, spec_ch, fast_c8);
                        let rv = b.lit_f32(6.5 / 30.0);
                        let lut = b.lm8_lut_u(&mut blk_inner, nh, rv);
                        let w = b.bin(&mut blk_inner, BinaryOperator::Multiply, lut, sa);
                        let term = b.bin(&mut blk_inner, BinaryOperator::Multiply, sc, w);
                        let prev = b.load(&mut blk_inner, sp_ptr);
                        let next = b.bin(&mut blk_inner, BinaryOperator::Add, prev, term);
                        b.store(&mut blk_inner, sp_ptr, next);
                        blk_outer.push(
                            Statement::If { condition: cond_inner, accept: blk_inner, reject: Block::new() },
                            Span::UNDEFINED,
                        );
                        cur.push(
                            Statement::If { condition: cond_outer, accept: blk_outer, reject: Block::new() },
                            Span::UNDEFINED,
                        );
                    }
                }

                // Fold conditional stack back into `body`
                while let Some((cond, mut outer)) = stack.pop() {
                    outer.push(
                        Statement::If { condition: cond, accept: cur, reject: Block::new() },
                        Span::UNDEFINED,
                    );
                    cur = outer;
                }
                for (stmt, span) in cur.span_into_iter() {
                    body.push(stmt, span);
                }
            }
        } else {
            // Runtime loop: for (uint k = 0u; k < light_opt_meta.x; k++)
            let meta = b.draw_member_load(&mut body, 14);
            let n_lights = b.comp(&mut body, meta, 0);
            let meta_y = b.comp(&mut body, meta, 1);
            let meta_z = b.comp(&mut body, meta, 2);
            let meta_w = b.comp(&mut body, meta, 3);
            let k_ptr = b.local(b.t_u32, None);
            let u0 = b.lit_u32(0);
            b.store(&mut body, k_ptr, u0);

            let mut lbody = Block::new();
            let k_val = b.load(&mut lbody, k_ptr);
            let k_ge = b.bin(&mut lbody, BinaryOperator::GreaterEqual, k_val, n_lights);
            let mut brk_blk = Block::new();
            brk_blk.push(Statement::Break, Span::UNDEFINED);
            lbody.push(
                Statement::If { condition: k_ge, accept: brk_blk, reject: Block::new() },
                Span::UNDEFINED,
            );

            let atten_ptr = b.local(b.t_f32, None);
            let f1 = b.lit_f32(1.0);
            b.store(&mut lbody, atten_ptr, f1);
            let dot_ln_ptr = b.local(b.t_f32, None);
            let dot_vl_ptr = want_sp1.then(|| b.local(b.t_f32, None));

            let l_ptr = b.access(&mut lbody, opt_lights_ptr, k_val);
            let pb_ptr = b.access_idx(&mut lbody, l_ptr, 0);
            let pb = b.load(&mut lbody, pb_ptr);
            let pb_xyz = b.rgb(&mut lbody, pb);

            let emit_cont_if = |blk: &mut Block, cond: Handle<Expression>| {
                let mut cb = Block::new();
                cb.push(Statement::Continue, Span::UNDEFINED);
                blk.push(Statement::If { condition: cond, accept: cb, reject: Block::new() }, Span::UNDEFINED);
            };

            let emit_point = |b: &mut Builder, blk: &mut Block, allow_cont_atten: bool| {
                let lv = b.bin(blk, BinaryOperator::Add, pb_xyz, view);
                let d2 = b.math2(blk, MathFunction::Dot, lv, lv);
                if any_dist {
                    let ds_ptr = b.access_idx(blk, l_ptr, 1);
                    let ds_x_ptr = b.access_idx(blk, ds_ptr, 0);
                    let ds_x = b.load(blk, ds_x_ptr);
                    let ge = b.bin(blk, BinaryOperator::GreaterEqual, d2, ds_x);
                    emit_cont_if(blk, ge);
                }
                let inv_d = if any_spot {
                    let id_ptr = b.local(b.t_f32, None);
                    let u4 = b.lit_u32(4);
                    let u15 = b.lit_u32(15);
                    let u8_ = b.lit_u32(8);
                    let sh = b.bin(blk, BinaryOperator::Multiply, k_val, u4);
                    let sn0 = b.bin(blk, BinaryOperator::ShiftRight, meta_w, sh);
                    let sn = b.bin(blk, BinaryOperator::And, sn0, u15);
                    let sn_lt = b.bin(blk, BinaryOperator::Less, sn, u8_);

                    let mut acc = Block::new();
                    let sp_ptr = b.access_idx(&mut acc, l_ptr, 2);
                    let sp = b.load(&mut acc, sp_ptr);
                    let sp_xyz = b.rgb(&mut acc, sp);
                    let sp_w = b.comp(&mut acc, sp, 3);
                    let sd_raw = b.math2(&mut acc, MathFunction::Dot, lv, sp_xyz);
                    let z0 = b.lit_f32(0.0);
                    let spw_gt = b.bin(&mut acc, BinaryOperator::Greater, sp_w, z0);
                    let sd_le = b.bin(&mut acc, BinaryOperator::LessEqual, sd_raw, z0);
                    let sd2 = b.bin(&mut acc, BinaryOperator::Multiply, sd_raw, sd_raw);
                    let d2_spw = b.bin(&mut acc, BinaryOperator::Multiply, d2, sp_w);
                    let sd2_lt = b.bin(&mut acc, BinaryOperator::Less, sd2, d2_spw);
                    let fin = b.bin(&mut acc, BinaryOperator::LogicalOr, sd_le, sd2_lt);
                    let fail = b.bin(&mut acc, BinaryOperator::LogicalAnd, spw_gt, fin);
                    emit_cont_if(&mut acc, fail);
                    let d2_gt = b.bin(&mut acc, BinaryOperator::Greater, d2, z0);
                    let isq = b.math1(&mut acc, MathFunction::InverseSqrt, d2);
                    let idv = b.select(&mut acc, d2_gt, isq, z0);
                    b.store(&mut acc, id_ptr, idv);
                    let sdn = b.bin(&mut acc, BinaryOperator::Multiply, sd_raw, idv);
                    let msd = b.math2(&mut acc, MathFunction::Max, sdn, z0);
                    let snf = b.as_f32(&mut acc, sn);
                    let c85 = b.lit_f32(8.5);
                    let inv30 = b.lit_f32(1.0 / 30.0);
                    let rv0 = b.bin(&mut acc, BinaryOperator::Add, snf, c85);
                    let rv = b.bin(&mut acc, BinaryOperator::Multiply, rv0, inv30);
                    let av = b.lm8_lut_u(&mut acc, msd, rv);
                    b.store(&mut acc, atten_ptr, av);
                    let a_eq0 = b.bin(&mut acc, BinaryOperator::Equal, av, z0);
                    emit_cont_if(&mut acc, a_eq0);

                    let mut rej = Block::new();
                    let z0 = b.lit_f32(0.0);
                    let d2_gt = b.bin(&mut rej, BinaryOperator::Greater, d2, z0);
                    let isq = b.math1(&mut rej, MathFunction::InverseSqrt, d2);
                    let idv = b.select(&mut rej, d2_gt, isq, z0);
                    b.store(&mut rej, id_ptr, idv);

                    blk.push(Statement::If { condition: sn_lt, accept: acc, reject: rej }, Span::UNDEFINED);
                    b.load(blk, id_ptr)
                } else {
                    let z0 = b.lit_f32(0.0);
                    let d2_gt = b.bin(blk, BinaryOperator::Greater, d2, z0);
                    let isq = b.math1(blk, MathFunction::InverseSqrt, d2);
                    b.select(blk, d2_gt, isq, z0)
                };
                let d0 = b.math2(blk, MathFunction::Dot, lv, normal);
                let dln = b.bin(blk, BinaryOperator::Multiply, d0, inv_d);
                b.store(blk, dot_ln_ptr, dln);
                if let Some(dvl_p) = dot_vl_ptr {
                    let dv0 = b.math2(blk, MathFunction::Dot, view, lv);
                    let sc = b.bin(blk, BinaryOperator::Multiply, inv_d, inv_v.unwrap());
                    let dv = b.bin(blk, BinaryOperator::Multiply, dv0, sc);
                    b.store(blk, dvl_p, dv);
                }
                if any_dist {
                    let dist = b.bin(blk, BinaryOperator::Multiply, d2, inv_d);
                    let ds_ptr = b.access_idx(blk, l_ptr, 1);
                    let ds = b.load(blk, ds_ptr);
                    let ds_y = b.comp(blk, ds, 1);
                    let ds_z = b.comp(blk, ds, 2);
                    let pb_w = b.comp(blk, pb, 3);
                    if all_dist && allow_cont_atten {
                        let p0 = b.bin(blk, BinaryOperator::Multiply, dist, ds_y);
                        let p1 = b.bin(blk, BinaryOperator::Add, p0, pb_w);
                        let place = b.clamp01_scalar(blk, p1);
                        let da = b.lm8_lut_u(blk, place, ds_z);
                        let prev = b.load(blk, atten_ptr);
                        let next = b.bin(blk, BinaryOperator::Multiply, prev, da);
                        b.store(blk, atten_ptr, next);
                        let z0 = b.lit_f32(0.0);
                        let eq0 = b.bin(blk, BinaryOperator::Equal, next, z0);
                        emit_cont_if(blk, eq0);
                    } else {
                        let z0 = b.lit_f32(0.0);
                        let ge0 = b.bin(blk, BinaryOperator::GreaterEqual, ds_z, z0);
                        let mut acc = Block::new();
                        let p0 = b.bin(&mut acc, BinaryOperator::Multiply, dist, ds_y);
                        let p1 = b.bin(&mut acc, BinaryOperator::Add, p0, pb_w);
                        let place = b.clamp01_scalar(&mut acc, p1);
                        let da = b.lm8_lut_u(&mut acc, place, ds_z);
                        let prev = b.load(&mut acc, atten_ptr);
                        let next = b.bin(&mut acc, BinaryOperator::Multiply, prev, da);
                        b.store(&mut acc, atten_ptr, next);
                        blk.push(Statement::If { condition: ge0, accept: acc, reject: Block::new() }, Span::UNDEFINED);
                        if allow_cont_atten {
                            let cur_a = b.load(blk, atten_ptr);
                            let eq0 = b.bin(blk, BinaryOperator::Equal, cur_a, z0);
                            emit_cont_if(blk, eq0);
                        }
                    }
                }
            };

            let emit_dir = |b: &mut Builder, blk: &mut Block, cont_on_zero: bool| {
                let lv = pb_xyz;
                if any_spot {
                    let u4 = b.lit_u32(4);
                    let u15 = b.lit_u32(15);
                    let u8_ = b.lit_u32(8);
                    let sh = b.bin(blk, BinaryOperator::Multiply, k_val, u4);
                    let sn0 = b.bin(blk, BinaryOperator::ShiftRight, meta_w, sh);
                    let sn = b.bin(blk, BinaryOperator::And, sn0, u15);
                    let sn_lt = b.bin(blk, BinaryOperator::Less, sn, u8_);
                    let mut acc = Block::new();
                    let sp_ptr = b.access_idx(&mut acc, l_ptr, 2);
                    let sp = b.load(&mut acc, sp_ptr);
                    let sp_xyz = b.rgb(&mut acc, sp);
                    let sp_w = b.comp(&mut acc, sp, 3);
                    let sd = b.math2(&mut acc, MathFunction::Dot, lv, sp_xyz);
                    let z0 = b.lit_f32(0.0);
                    let spw_gt = b.bin(&mut acc, BinaryOperator::Greater, sp_w, z0);
                    let sd_le = b.bin(&mut acc, BinaryOperator::LessEqual, sd, z0);
                    let sd2 = b.bin(&mut acc, BinaryOperator::Multiply, sd, sd);
                    let sd2_lt = b.bin(&mut acc, BinaryOperator::Less, sd2, sp_w);
                    let fin = b.bin(&mut acc, BinaryOperator::LogicalOr, sd_le, sd2_lt);
                    let fail = b.bin(&mut acc, BinaryOperator::LogicalAnd, spw_gt, fin);
                    if cont_on_zero {
                        emit_cont_if(&mut acc, fail);
                        let msd = b.math2(&mut acc, MathFunction::Max, sd, z0);
                        let snf = b.as_f32(&mut acc, sn);
                        let c85 = b.lit_f32(8.5);
                        let inv30 = b.lit_f32(1.0 / 30.0);
                        let rv0 = b.bin(&mut acc, BinaryOperator::Add, snf, c85);
                        let rv = b.bin(&mut acc, BinaryOperator::Multiply, rv0, inv30);
                        let av = b.lm8_lut_u(&mut acc, msd, rv);
                        b.store(&mut acc, atten_ptr, av);
                        let eq0 = b.bin(&mut acc, BinaryOperator::Equal, av, z0);
                        emit_cont_if(&mut acc, eq0);
                    } else {
                        let mut fblk = Block::new();
                        b.store(&mut fblk, atten_ptr, z0);
                        let mut pblk = Block::new();
                        let msd = b.math2(&mut pblk, MathFunction::Max, sd, z0);
                        let snf = b.as_f32(&mut pblk, sn);
                        let c85 = b.lit_f32(8.5);
                        let inv30 = b.lit_f32(1.0 / 30.0);
                        let rv0 = b.bin(&mut pblk, BinaryOperator::Add, snf, c85);
                        let rv = b.bin(&mut pblk, BinaryOperator::Multiply, rv0, inv30);
                        let av = b.lm8_lut_u(&mut pblk, msd, rv);
                        b.store(&mut pblk, atten_ptr, av);
                        acc.push(Statement::If { condition: fail, accept: fblk, reject: pblk }, Span::UNDEFINED);
                    }
                    blk.push(Statement::If { condition: sn_lt, accept: acc, reject: Block::new() }, Span::UNDEFINED);
                }
                let dln = b.math2(blk, MathFunction::Dot, lv, normal);
                b.store(blk, dot_ln_ptr, dln);
                if let Some(dvl_p) = dot_vl_ptr {
                    let dv0 = b.math2(blk, MathFunction::Dot, view, lv);
                    let dv = b.bin(blk, BinaryOperator::Multiply, dv0, inv_v.unwrap());
                    b.store(blk, dvl_p, dv);
                }
            };

            if any_dir && any_point {
                let sh = b.bin(&mut lbody, BinaryOperator::ShiftRight, meta_z, k_val);
                let u1 = b.lit_u32(1);
                let u0 = b.lit_u32(0);
                let bit = b.bin(&mut lbody, BinaryOperator::And, sh, u1);
                let is_dir_cond = b.bin(&mut lbody, BinaryOperator::NotEqual, bit, u0);
                let mut acc = Block::new();
                emit_dir(&mut b, &mut acc, false);
                let mut rej = Block::new();
                emit_point(&mut b, &mut rej, false);
                lbody.push(Statement::If { condition: is_dir_cond, accept: acc, reject: rej }, Span::UNDEFINED);
                if any_dist || any_spot {
                    let a_now = b.load(&mut lbody, atten_ptr);
                    let z0 = b.lit_f32(0.0);
                    let eq0 = b.bin(&mut lbody, BinaryOperator::Equal, a_now, z0);
                    emit_cont_if(&mut lbody, eq0);
                }
            } else if any_dir {
                emit_dir(&mut b, &mut lbody, true);
            } else {
                emit_point(&mut b, &mut lbody, true);
            }

            // Runtime loop accumulation
            let atten = b.load(&mut lbody, atten_ptr);
            let dot_ln = b.load(&mut lbody, dot_ln_ptr);
            let col_ptr = b.access_idx(&mut lbody, l_ptr, 3);
            let cx_ptr = b.access_idx(&mut lbody, col_ptr, 0);
            let cx = b.load(&mut lbody, cx_ptr);
            let cy_ptr = b.access_idx(&mut lbody, col_ptr, 1);
            let cy = b.load(&mut lbody, cy_ptr);
            let dc = b.unpack_rgb(&mut lbody, cx, fast_c8);
            let ac = b.unpack_rgb(&mut lbody, cy, fast_c8);
            let z0 = b.lit_f32(0.0);
            let mdln = b.math2(&mut lbody, MathFunction::Max, dot_ln, z0);

            let (pa, sa_opt) = if any_shadow_rgb {
                let sbit_mask = b.lit_u32(0x8000_0000);
                let u0 = b.lit_u32(0);
                let masked = b.bin(&mut lbody, BinaryOperator::And, cy, sbit_mask);
                let is_sh = b.bin(&mut lbody, BinaryOperator::NotEqual, masked, u0);
                let pa = if shadow_pri {
                    let one3 = b.vec3_f(&mut lbody, 1.0);
                    let pmul = b.select(&mut lbody, is_sh, sh_rgb.unwrap(), one3);
                    b.bin(&mut lbody, BinaryOperator::Multiply, atten, pmul)
                } else {
                    let one3 = b.vec3_f(&mut lbody, 1.0);
                    b.bin(&mut lbody, BinaryOperator::Multiply, atten, one3)
                };
                let sa = if spec_ch != 0 {
                    if shadow_sec {
                        let ss = b.spec_swiz(&mut lbody, sh_rgb.unwrap(), spec_ch);
                        let sone = b.spec_one(&mut lbody, spec_ch);
                        let smul = b.select(&mut lbody, is_sh, ss, sone);
                        Some(b.bin(&mut lbody, BinaryOperator::Multiply, atten, smul))
                    } else {
                        let sone = b.spec_one(&mut lbody, spec_ch);
                        Some(b.bin(&mut lbody, BinaryOperator::Multiply, atten, sone))
                    }
                } else {
                    None
                };
                (pa, sa)
            } else {
                (atten, (spec_ch != 0).then_some(atten))
            };

            let w = b.bin(&mut lbody, BinaryOperator::Multiply, mdln, pa);
            let dterm = b.bin(&mut lbody, BinaryOperator::Multiply, dc, w);
            let aterm = b.bin(&mut lbody, BinaryOperator::Multiply, ac, pa);
            let prev = b.load(&mut lbody, diff_acc);
            let p1 = b.bin(&mut lbody, BinaryOperator::Add, prev, dterm);
            let p2 = b.bin(&mut lbody, BinaryOperator::Add, p1, aterm);
            b.store(&mut lbody, diff_acc, p2);

            if let Some(sp_ptr) = spec_acc {
                let sa = sa_opt.unwrap();
                if want_sp0 {
                    let cz_ptr = b.access_idx(&mut lbody, col_ptr, 2);
                    let cz = b.load(&mut lbody, cz_ptr);
                    let sc = b.unpack_spec(&mut lbody, cz, spec_ch, fast_c8);
                    let rv = b.lit_f32(2.5 / 30.0);
                    let lut = b.lm8_lut_s(&mut lbody, dot_ln, rv);
                    let sw = b.bin(&mut lbody, BinaryOperator::Multiply, lut, sa);
                    let sterm = b.bin(&mut lbody, BinaryOperator::Multiply, sc, sw);
                    let prev = b.load(&mut lbody, sp_ptr);
                    let next = b.bin(&mut lbody, BinaryOperator::Add, prev, sterm);
                    b.store(&mut lbody, sp_ptr, next);
                }
                if want_sp1 {
                    let dvl = b.load(&mut lbody, dot_vl_ptr.unwrap());
                    let s_nh = b.bin(&mut lbody, BinaryOperator::Add, dot_nv.unwrap(), dot_ln);
                    let u16_ = b.lit_u32(16);
                    let hi = b.bin(&mut lbody, BinaryOperator::ShiftRight, meta_y, u16_);
                    let hf = b.as_f32(&mut lbody, hi);
                    let inv65535 = b.lit_f32(1.0 / 65535.0);
                    let rr_thr = b.bin(&mut lbody, BinaryOperator::Multiply, hf, inv65535);
                    let z0 = b.lit_f32(0.0);
                    let c1 = b.bin(&mut lbody, BinaryOperator::Greater, s_nh, z0);
                    let c2 = b.bin(&mut lbody, BinaryOperator::Equal, rr_thr, z0);
                    let cond_outer = b.bin(&mut lbody, BinaryOperator::LogicalOr, c1, c2);
                    let mut blk_outer = Block::new();
                    let f2 = b.lit_f32(2.0);
                    let eps = b.lit_f32(1e-12);
                    let dvl2 = b.bin(&mut blk_outer, BinaryOperator::Multiply, f2, dvl);
                    let h2_0 = b.bin(&mut blk_outer, BinaryOperator::Add, f2, dvl2);
                    let h2 = b.math2(&mut blk_outer, MathFunction::Max, h2_0, eps);
                    let s_nh2 = b.bin(&mut blk_outer, BinaryOperator::Multiply, s_nh, s_nh);
                    let h2_thr = b.bin(&mut blk_outer, BinaryOperator::Multiply, h2, rr_thr);
                    let cond_inner = b.bin(&mut blk_outer, BinaryOperator::GreaterEqual, s_nh2, h2_thr);
                    let mut blk_inner = Block::new();
                    let z0 = b.lit_f32(0.0);
                    let msnh = b.math2(&mut blk_inner, MathFunction::Max, s_nh, z0);
                    let ih2 = b.math1(&mut blk_inner, MathFunction::InverseSqrt, h2);
                    let nh = b.bin(&mut blk_inner, BinaryOperator::Multiply, msnh, ih2);
                    let cw_ptr = b.access_idx(&mut blk_inner, col_ptr, 3);
                    let cw = b.load(&mut blk_inner, cw_ptr);
                    let sc = b.unpack_spec(&mut blk_inner, cw, spec_ch, fast_c8);
                    let rv = b.lit_f32(6.5 / 30.0);
                    let lut = b.lm8_lut_u(&mut blk_inner, nh, rv);
                    let sw = b.bin(&mut blk_inner, BinaryOperator::Multiply, lut, sa);
                    let sterm = b.bin(&mut blk_inner, BinaryOperator::Multiply, sc, sw);
                    let prev = b.load(&mut blk_inner, sp_ptr);
                    let next = b.bin(&mut blk_inner, BinaryOperator::Add, prev, sterm);
                    b.store(&mut blk_inner, sp_ptr, next);
                    blk_outer.push(
                        Statement::If { condition: cond_inner, accept: blk_inner, reject: Block::new() },
                        Span::UNDEFINED,
                    );
                    lbody.push(
                        Statement::If { condition: cond_outer, accept: blk_outer, reject: Block::new() },
                        Span::UNDEFINED,
                    );
                }
            }

            let mut cont = Block::new();
            let k_cur = b.load(&mut cont, k_ptr);
            let u1 = b.lit_u32(1);
            let k_next = b.bin(&mut cont, BinaryOperator::Add, k_cur, u1);
            b.store(&mut cont, k_ptr, k_next);

            body.push(
                Statement::Loop { body: lbody, continuing: cont, break_if: None },
                Span::UNDEFINED,
            );
        }

        // Write quantized fragment_primary & fragment_secondary
        let da_val = b.load(&mut body, diff_acc);
        let da_c = b.clamp01_vec(&mut body, da_val, VectorSize::Tri);
        let f255 = b.lit_f32(255.0);
        let inv255 = b.lit_f32(1.0 / 255.0);
        let da_s = b.bin(&mut body, BinaryOperator::Multiply, da_c, f255);
        let da_fl = b.math1(&mut body, MathFunction::Floor, da_s);
        let da_q = b.bin(&mut body, BinaryOperator::Multiply, da_fl, inv255);

        let diff_a = if eff_shadow_rgb && (lighting[3] & 0x800 != 0) && lighting[4] != 0 && (shadow_pri || shadow_sec) {
            let st = b.load(&mut body, tex_locals[shadow_unit as usize].unwrap());
            let sa = b.comp(&mut body, st, 3);
            let sac = b.clamp01_scalar(&mut body, sa);
            let sas = b.bin(&mut body, BinaryOperator::Multiply, sac, f255);
            let safl = b.math1(&mut body, MathFunction::Floor, sas);
            b.bin(&mut body, BinaryOperator::Divide, safl, f255)
        } else {
            b.lit_f32(1.0)
        };
        let dr = b.comp(&mut body, da_q, 0);
        let dg = b.comp(&mut body, da_q, 1);
        let db = b.comp(&mut body, da_q, 2);
        let fp_v = b.compose(&mut body, b.t_vec4, vec![dr, dg, db, diff_a]);
        b.store(&mut body, fp_ptr.unwrap(), fp_v);

        let fs_v = match spec_ch {
            0 => {
                let z = b.lit_f32(0.0);
                let o = b.lit_f32(1.0);
                b.compose(&mut body, b.t_vec4, vec![z, z, z, o])
            }
            1 | 2 | 4 => {
                let sv = b.load(&mut body, spec_acc.unwrap());
                let sc = b.clamp01_scalar(&mut body, sv);
                let ss = b.bin(&mut body, BinaryOperator::Multiply, sc, f255);
                let sfl = b.math1(&mut body, MathFunction::Floor, ss);
                let sq = b.bin(&mut body, BinaryOperator::Multiply, sfl, inv255);
                let z = b.lit_f32(0.0);
                let o = b.lit_f32(1.0);
                match spec_ch {
                    1 => b.compose(&mut body, b.t_vec4, vec![sq, z, z, o]),
                    2 => b.compose(&mut body, b.t_vec4, vec![z, sq, z, o]),
                    _ => b.compose(&mut body, b.t_vec4, vec![z, z, sq, o]),
                }
            }
            3 => {
                let sv = b.load(&mut body, spec_acc.unwrap());
                let sc = b.clamp01_vec(&mut body, sv, VectorSize::Bi);
                let ss = b.bin(&mut body, BinaryOperator::Multiply, sc, f255);
                let sfl = b.math1(&mut body, MathFunction::Floor, ss);
                let sq = b.bin(&mut body, BinaryOperator::Multiply, sfl, inv255);
                let sr = b.comp(&mut body, sq, 0);
                let sg = b.comp(&mut body, sq, 1);
                let z = b.lit_f32(0.0);
                let o = b.lit_f32(1.0);
                b.compose(&mut body, b.t_vec4, vec![sr, sg, z, o])
            }
            _ => {
                let sv = b.load(&mut body, spec_acc.unwrap());
                let sc = b.clamp01_vec(&mut body, sv, VectorSize::Tri);
                let ss = b.bin(&mut body, BinaryOperator::Multiply, sc, f255);
                let sfl = b.math1(&mut body, MathFunction::Floor, ss);
                let sq = b.bin(&mut body, BinaryOperator::Multiply, sfl, inv255);
                let sr = b.comp(&mut body, sq, 0);
                let sg = b.comp(&mut body, sq, 1);
                let sb = b.comp(&mut body, sq, 2);
                let o = b.lit_f32(1.0);
                b.compose(&mut body, b.t_vec4, vec![sr, sg, sb, o])
            }
        };
        b.store(&mut body, fs_ptr.unwrap(), fs_v);
    }

    if late_tex {
        emit_textures(&mut b, &mut body, &tex_locals);
        if let Some(u) = late_shadow_a {
            let st = b.load(&mut body, tex_locals[u as usize].unwrap());
            let sa = b.comp(&mut body, st, 3);
            let f255 = b.lit_f32(255.0);
            let sac = b.clamp01_scalar(&mut body, sa);
            let sas = b.bin(&mut body, BinaryOperator::Multiply, sac, f255);
            let safl = b.math1(&mut body, MathFunction::Floor, sas);
            let saq = b.bin(&mut body, BinaryOperator::Divide, safl, f255);
            let fp_a_ptr = b.access_idx(&mut body, fp_ptr.unwrap(), 3);
            b.store(&mut body, fp_a_ptr, saq);
        }
    }

    // ---- Primary & 6 TEV combiner stages ----
    let primary = b.clamp01_vec(&mut body, b.arg_color.unwrap(), VectorSize::Quad);
    let prev_ptr = b.local(b.t_vec4, None);
    if plan.ending == 0 {
        let z = b.zero(b.t_vec4);
        b.store(&mut body, prev_ptr, z);
    } else {
        b.store(&mut body, prev_ptr, primary);
    }

    let colors_ptr = b.draw_member_ptr(&mut body, 10);
    let (held_ptr, next_buf_ptr) = if plan.need_held {
        let hp = b.local(b.t_vec4, None);
        let z = b.zero(b.t_vec4);
        b.store(&mut body, hp, z);
        let np = b.local(b.t_vec4, None);
        let c6_ptr = b.access_idx(&mut body, colors_ptr, 6);
        let c6 = b.load(&mut body, c6_ptr);
        b.store(&mut body, np, c6);
        (Some(hp), Some(np))
    } else {
        (None, None)
    };

    let inputs_n = |op: u32| match op {
        0 => 1,
        4 | 8 | 9 => 3,
        _ => 2,
    };
    let passes = |stage: usize| {
        constants[stage] & 0x000F_000F == 0x000F_000F
            && constants[6 + stage] & 0x700F == 0
            && constants[12 + stage] & 0x000F_000F == 0
            && constants[18 + stage] == 0
    };
    let ops = |stage: usize| ((constants[12 + stage] & 0xF).min(9), ((constants[12 + stage] >> 16) & 0xF).min(9));

    for (stage, &(written, held_m, copied)) in plan.wanted.iter().enumerate() {
        let (source, operand, scale) = (constants[stage], constants[6 + stage], constants[18 + stage]);
        if !passes(stage) && written != 0 {
            let (color_op, alpha_op) = ops(stage);

            let load_src = |b: &mut Builder, blk: &mut Block, src: u32| -> Handle<Expression> {
                match src {
                    0 => primary,
                    1 => b.load(blk, fp_ptr.unwrap()),
                    2 => b.load(blk, fs_ptr.unwrap()),
                    3..=6 => b.load(blk, tex_locals[(src - 3) as usize].unwrap()),
                    0xD => b.load(blk, held_ptr.unwrap()),
                    0xE => {
                        let cp = b.access_idx(blk, colors_ptr, stage as u32);
                        b.load(blk, cp)
                    }
                    _ => b.load(blk, prev_ptr),
                }
            };

            let eval_color_op = |b: &mut Builder, blk: &mut Block, v: Handle<Expression>, opnd: u32| -> Handle<Expression> {
                let one_f = b.lit_f32(1.0);
                match opnd {
                    0x1 => {
                        let o3 = b.vec3_f(blk, 1.0);
                        let vr = b.rgb(blk, v);
                        b.bin(blk, BinaryOperator::Subtract, o3, vr)
                    }
                    0x2 => {
                        let a = b.comp(blk, v, 3);
                        b.splat(blk, VectorSize::Tri, a)
                    }
                    0x3 => {
                        let a = b.comp(blk, v, 3);
                        let d = b.bin(blk, BinaryOperator::Subtract, one_f, a);
                        b.splat(blk, VectorSize::Tri, d)
                    }
                    0x4 => {
                        let r = b.comp(blk, v, 0);
                        b.splat(blk, VectorSize::Tri, r)
                    }
                    0x5 => {
                        let r = b.comp(blk, v, 0);
                        let d = b.bin(blk, BinaryOperator::Subtract, one_f, r);
                        b.splat(blk, VectorSize::Tri, d)
                    }
                    0x8 => {
                        let g = b.comp(blk, v, 1);
                        b.splat(blk, VectorSize::Tri, g)
                    }
                    0x9 => {
                        let g = b.comp(blk, v, 1);
                        let d = b.bin(blk, BinaryOperator::Subtract, one_f, g);
                        b.splat(blk, VectorSize::Tri, d)
                    }
                    0xC => {
                        let bl = b.comp(blk, v, 2);
                        b.splat(blk, VectorSize::Tri, bl)
                    }
                    0xD => {
                        let bl = b.comp(blk, v, 2);
                        let d = b.bin(blk, BinaryOperator::Subtract, one_f, bl);
                        b.splat(blk, VectorSize::Tri, d)
                    }
                    _ => b.rgb(blk, v),
                }
            };

            let eval_alpha_op = |b: &mut Builder, blk: &mut Block, v: Handle<Expression>, opnd: u32| -> Handle<Expression> {
                let one_f = b.lit_f32(1.0);
                match opnd {
                    0 => b.comp(blk, v, 3),
                    1 => {
                        let a = b.comp(blk, v, 3);
                        b.bin(blk, BinaryOperator::Subtract, one_f, a)
                    }
                    2 => b.comp(blk, v, 0),
                    3 => {
                        let r = b.comp(blk, v, 0);
                        b.bin(blk, BinaryOperator::Subtract, one_f, r)
                    }
                    4 => b.comp(blk, v, 1),
                    5 => {
                        let g = b.comp(blk, v, 1);
                        b.bin(blk, BinaryOperator::Subtract, one_f, g)
                    }
                    6 => b.comp(blk, v, 2),
                    _ => {
                        let bl = b.comp(blk, v, 2);
                        b.bin(blk, BinaryOperator::Subtract, one_f, bl)
                    }
                }
            };

            let eval_combine = |b: &mut Builder, blk: &mut Block, op: u32, is_vec3: bool, args: &[Handle<Expression>]| -> Handle<Expression> {
                let (one, zero, half) = if is_vec3 {
                    (b.vec3_f(blk, 1.0), b.vec3_f(blk, 0.0), b.vec3_f(blk, 0.5))
                } else {
                    (b.lit_f32(1.0), b.lit_f32(0.0), b.lit_f32(0.5))
                };
                match op {
                    0 => args[0],
                    1 => b.bin(blk, BinaryOperator::Multiply, args[0], args[1]),
                    2 => {
                        let s = b.bin(blk, BinaryOperator::Add, args[0], args[1]);
                        b.math2(blk, MathFunction::Min, s, one)
                    }
                    3 => {
                        let s = b.bin(blk, BinaryOperator::Add, args[0], args[1]);
                        let d = b.bin(blk, BinaryOperator::Subtract, s, half);
                        b.math3(blk, MathFunction::Clamp, d, zero, one)
                    }
                    4 => {
                        let t0 = b.bin(blk, BinaryOperator::Multiply, args[0], args[2]);
                        let om = b.bin(blk, BinaryOperator::Subtract, one, args[2]);
                        let t1 = b.bin(blk, BinaryOperator::Multiply, args[1], om);
                        b.bin(blk, BinaryOperator::Add, t0, t1)
                    }
                    5 => {
                        let d = b.bin(blk, BinaryOperator::Subtract, args[0], args[1]);
                        b.math2(blk, MathFunction::Max, d, zero)
                    }
                    6 | 7 if !is_vec3 => args[0],
                    6 | 7 => {
                        let f2 = b.lit_f32(2.0);
                        let f1 = b.vec3_f(blk, 1.0);
                        let a0s = b.bin(blk, BinaryOperator::Multiply, args[0], f2);
                        let a0 = b.bin(blk, BinaryOperator::Subtract, a0s, f1);
                        let a1s = b.bin(blk, BinaryOperator::Multiply, args[1], f2);
                        let a1 = b.bin(blk, BinaryOperator::Subtract, a1s, f1);
                        let dp = b.math2(blk, MathFunction::Dot, a0, a1);
                        let cl = b.clamp01_scalar(blk, dp);
                        b.splat(blk, VectorSize::Tri, cl)
                    }
                    8 => {
                        let m = b.bin(blk, BinaryOperator::Multiply, args[0], args[1]);
                        let s = b.bin(blk, BinaryOperator::Add, m, args[2]);
                        b.math2(blk, MathFunction::Min, s, one)
                    }
                    _ => {
                        let s = b.bin(blk, BinaryOperator::Add, args[0], args[1]);
                        let m = b.math2(blk, MathFunction::Min, s, one);
                        b.bin(blk, BinaryOperator::Multiply, m, args[2])
                    }
                }
            };

            let rgb_val = if (written & 1) != 0 || color_op == 7 {
                let mut cargs = Vec::with_capacity(3);
                for i in 0..inputs_n(color_op) {
                    let s = load_src(&mut b, &mut body, (source >> (i * 4)) & 0xF);
                    cargs.push(eval_color_op(&mut b, &mut body, s, (operand >> (i * 4)) & 0xF));
                }
                Some(eval_combine(&mut b, &mut body, color_op, true, &cargs))
            } else {
                None
            };

            let alpha_val = if (written & 2) != 0 && color_op == 7 {
                Some(b.comp(&mut body, rgb_val.unwrap(), 0))
            } else if (written & 2) != 0 {
                let mut aargs = Vec::with_capacity(3);
                for i in 0..inputs_n(alpha_op) {
                    let s = load_src(&mut b, &mut body, (source >> (16 + i * 4)) & 0xF);
                    aargs.push(eval_alpha_op(&mut b, &mut body, s, (operand >> (12 + i * 4)) & 0x7));
                }
                Some(eval_combine(&mut b, &mut body, alpha_op, false, &aargs))
            } else {
                None
            };

            let apply_scale = |b: &mut Builder, blk: &mut Block, v: Handle<Expression>, raw: u32| -> Handle<Expression> {
                match raw & 3 {
                    1 => {
                        let f2 = b.lit_f32(2.0);
                        b.bin(blk, BinaryOperator::Multiply, v, f2)
                    }
                    2 => {
                        let f4 = b.lit_f32(4.0);
                        b.bin(blk, BinaryOperator::Multiply, v, f4)
                    }
                    _ => v,
                }
            };

            match written {
                1 => {
                    let r = apply_scale(&mut b, &mut body, rgb_val.unwrap(), scale);
                    let rc = b.clamp01_vec(&mut body, r, VectorSize::Tri);
                    let prev = b.load(&mut body, prev_ptr);
                    let rr = b.comp(&mut body, rc, 0);
                    let rg = b.comp(&mut body, rc, 1);
                    let rb = b.comp(&mut body, rc, 2);
                    let pa = b.comp(&mut body, prev, 3);
                    let next = b.compose(&mut body, b.t_vec4, vec![rr, rg, rb, pa]);
                    b.store(&mut body, prev_ptr, next);
                }
                2 => {
                    let a = apply_scale(&mut b, &mut body, alpha_val.unwrap(), scale >> 16);
                    let ac = b.clamp01_scalar(&mut body, a);
                    let pa_ptr = b.access_idx(&mut body, prev_ptr, 3);
                    b.store(&mut body, pa_ptr, ac);
                }
                _ => {
                    let r = apply_scale(&mut b, &mut body, rgb_val.unwrap(), scale);
                    let a = apply_scale(&mut b, &mut body, alpha_val.unwrap(), scale >> 16);
                    let rr = b.comp(&mut body, r, 0);
                    let rg = b.comp(&mut body, r, 1);
                    let rb = b.comp(&mut body, r, 2);
                    let v4 = b.compose(&mut body, b.t_vec4, vec![rr, rg, rb, a]);
                    let vc = b.clamp01_vec(&mut body, v4, VectorSize::Quad);
                    b.store(&mut body, prev_ptr, vc);
                }
            }
        }
        if held_m != 0 {
            let nb = b.load(&mut body, next_buf_ptr.unwrap());
            b.store(&mut body, held_ptr.unwrap(), nb);
        }
        if (copied & 1) != 0 && (copied & 2) != 0 {
            let pv = b.load(&mut body, prev_ptr);
            b.store(&mut body, next_buf_ptr.unwrap(), pv);
        } else if (copied & 1) != 0 {
            let pv = b.load(&mut body, prev_ptr);
            let nb = b.load(&mut body, next_buf_ptr.unwrap());
            let pr = b.comp(&mut body, pv, 0);
            let pg = b.comp(&mut body, pv, 1);
            let pb = b.comp(&mut body, pv, 2);
            let na = b.comp(&mut body, nb, 3);
            let v4 = b.compose(&mut body, b.t_vec4, vec![pr, pg, pb, na]);
            b.store(&mut body, next_buf_ptr.unwrap(), v4);
        } else if (copied & 2) != 0 {
            let pv = b.load(&mut body, prev_ptr);
            let pa = b.comp(&mut body, pv, 3);
            let na_ptr = b.access_idx(&mut body, next_buf_ptr.unwrap(), 3);
            b.store(&mut body, na_ptr, pa);
        }
    }

    // ---- Final byte truncation, alpha test, fog, NO_COLOR/NO_ALPHA ----
    let prev = b.load(&mut body, prev_ptr);
    let f255 = b.lit_f32(255.0);
    let scaled = b.bin(&mut body, BinaryOperator::Multiply, prev, f255);
    let color_init = b.math1(&mut body, MathFunction::Floor, scaled);
    let color_ptr = b.local(b.t_vec4, None);
    b.store(&mut body, color_ptr, color_init);

    if alpha_test {
        let func_id = (constants[27] >> 4) & 7;
        match func_id {
            0 => body.push(Statement::Kill, Span::UNDEFINED),
            1 => {}
            _ => {
                let op = match func_id {
                    2 => BinaryOperator::Equal,
                    3 => BinaryOperator::NotEqual,
                    4 => BinaryOperator::Less,
                    5 => BinaryOperator::LessEqual,
                    6 => BinaryOperator::Greater,
                    _ => BinaryOperator::GreaterEqual,
                };
                let ca = b.comp(&mut body, color_init, 3);
                let ref_v = b.draw_member_load(&mut body, 11);
                let ref_x = b.comp(&mut body, ref_v, 0);
                let ok = b.bin(&mut body, op, ca, ref_x);
                let fail = b.unary(&mut body, UnaryOperator::LogicalNot, ok);
                let mut kill_blk = Block::new();
                kill_blk.push(Statement::Kill, Span::UNDEFINED);
                body.push(
                    Statement::If { condition: fail, accept: kill_blk, reject: Block::new() },
                    Span::UNDEFINED,
                );
            }
        }
    }

    if fog {
        let depth = b.comp(&mut body, b.arg_frag_coord.unwrap(), 2);
        let d_adj = if (constants[24] & 0x1_0000) != 0 {
            let f1 = b.lit_f32(1.0);
            b.bin(&mut body, BinaryOperator::Subtract, f1, depth)
        } else {
            depth
        };
        let f128 = b.lit_f32(128.0);
        let idx = b.bin(&mut body, BinaryOperator::Multiply, d_adj, f128);
        let fl_idx = b.math1(&mut body, MathFunction::Floor, idx);
        let f0 = b.lit_f32(0.0);
        let f127 = b.lit_f32(127.0);
        let entry = b.math3(&mut body, MathFunction::Clamp, fl_idx, f0, f127);
        let entry_u = b.as_u32(&mut body, entry);
        let fog_base = b.lit_u32(24 * 256 + 3 * 128 + 2 * 256 + 2 * 256);
        let tbl_idx = b.bin(&mut body, BinaryOperator::Add, fog_base, entry_u);
        let tables_g = b.global_expr(b.g_tables.unwrap());
        let tables_arr = b.access_idx(&mut body, tables_g, 0);
        let lkp_ptr = b.access(&mut body, tables_arr, tbl_idx);
        let lkp = b.load(&mut body, lkp_ptr);
        let lx = b.comp(&mut body, lkp, 0);
        let ly = b.comp(&mut body, lkp, 1);
        let frac = b.bin(&mut body, BinaryOperator::Subtract, idx, entry);
        let lyf = b.bin(&mut body, BinaryOperator::Multiply, ly, frac);
        let fac0 = b.bin(&mut body, BinaryOperator::Add, lx, lyf);
        let factor = b.clamp01_scalar(&mut body, fac0);

        let fog_u = b.draw_member_load(&mut body, 12);
        let fx = b.comp(&mut body, fog_u, 0);
        let uff = b.lit_u32(0xFF);
        let u8_ = b.lit_u32(8);
        let u16_ = b.lit_u32(16);
        let fr0 = b.bin(&mut body, BinaryOperator::And, fx, uff);
        let fg0 = b.bin(&mut body, BinaryOperator::ShiftRight, fx, u8_);
        let fg1 = b.bin(&mut body, BinaryOperator::And, fg0, uff);
        let fb0 = b.bin(&mut body, BinaryOperator::ShiftRight, fx, u16_);
        let fb1 = b.bin(&mut body, BinaryOperator::And, fb0, uff);
        let fr = b.as_f32(&mut body, fr0);
        let fg = b.as_f32(&mut body, fg1);
        let fb = b.as_f32(&mut body, fb1);
        let fog_col = b.compose(&mut body, b.t_vec3, vec![fr, fg, fb]);

        let c_now = b.load(&mut body, color_ptr);
        let c_rgb = b.rgb(&mut body, c_now);
        let c_a = b.comp(&mut body, c_now, 3);
        let f1 = b.lit_f32(1.0);
        let omf = b.bin(&mut body, BinaryOperator::Subtract, f1, factor);
        let t0 = b.bin(&mut body, BinaryOperator::Multiply, factor, c_rgb);
        let t1 = b.bin(&mut body, BinaryOperator::Multiply, omf, fog_col);
        let mix_rgb = b.bin(&mut body, BinaryOperator::Add, t0, t1);
        let fl_rgb = b.math1(&mut body, MathFunction::Floor, mix_rgb);
        let nr = b.comp(&mut body, fl_rgb, 0);
        let ng = b.comp(&mut body, fl_rgb, 1);
        let nb = b.comp(&mut body, fl_rgb, 2);
        let c_new = b.compose(&mut body, b.t_vec4, vec![nr, ng, nb, c_a]);
        b.store(&mut body, color_ptr, c_new);
    }

    let c_final = b.load(&mut body, color_ptr);
    let f255_4 = b.splat(&mut body, VectorSize::Quad, f255);
    let written = b.bin(&mut body, BinaryOperator::Divide, c_final, f255_4);
    let out_val = match (no_color, no_alpha) {
        (false, false) => written,
        (true, true) => b.zero(b.t_vec4),
        (true, false) => {
            let z = b.lit_f32(0.0);
            let a = b.comp(&mut body, written, 3);
            b.compose(&mut body, b.t_vec4, vec![z, z, z, a])
        }
        (false, true) => {
            let r = b.comp(&mut body, written, 0);
            let g = b.comp(&mut body, written, 1);
            let bl = b.comp(&mut body, written, 2);
            let z = b.lit_f32(0.0);
            b.compose(&mut body, b.t_vec4, vec![r, g, bl, z])
        }
    };
    body.push(Statement::Return { value: Some(out_val) }, Span::UNDEFINED);

    let module = b.finish(body);

    // Match vulkan_glsl's `// half but for ...`: only unlit shaders when HALF is enabled.
    let half_full_locs = if !compact_lit && crate::fast_with(crate::speedup::HALF) {
        let mut locs = Vec::new();
        if vuse.tc01 { locs.push(1); }
        if vuse.tc2 { locs.push(2); }
        if vuse.view { locs.push(5); }
        Some(locs)
    } else {
        None
    };

    Some(DirectFrag {
        module,
        dont_unroll: compact_lit,
        half_full_locs,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::raster::vulkan;

    #[test]
    fn frag_naga_validates_unlit_and_compact_lit() {
        // 1. Unlit + 2 textures + BORDER + APART + alpha test + fog
        let mut c = [0u32; FRAGMENT_CONSTANTS];
        c[0] = 0x0003_0003; // stage 0: tex0
        c[1] = 0x0004_0004; // stage 1: tex1
        c[12] = 0x0001_0001; // multiply
        c[24] = 5; // fog on
        c[25] = 0x3 | (1 << 24); // unit0 + unit1, unit0 APART, both BORDER
        c[27] = 1 | (6 << 4); // alpha test >
        let push_modes: &[bool] = if cfg!(debug_assertions) { &[false] } else { &[false, true] };
        for &push_constants in push_modes {
            let df = build_fragment_module(&c, false, &[], push_constants).expect("unlit must build");
            let words = vulkan::spirv_from_module(ShaderStage::Fragment, &df.module, df.dont_unroll, df.half_full_locs.as_deref())
                .expect("unlit must validate and emit SPIR-V");
            assert!(words.len() > 20 && words[0] == 0x0723_0203);
        }

        // 2. Compact allin lighting (6 lights, dist + spot + shadow + spec0 + spec1)
        let mut shape = vec![0u32; 29];
        shape[1] = 8;
        shape[3] = 1 | 0x200 | 0x400 | 0x800; // shadow pri+sec+alpha
        shape[4] = 1; // fresnel primary
        shape[7] = 1 << 8;
        shape[8..11].copy_from_slice(&[1, 3, 0]);
        shape[17..20].copy_from_slice(&[1, 0, 1]);
        shape[26..29].copy_from_slice(&[1, 4, 1]);
        for i in 0..8 {
            let flags = if i == 1 { 1 } else { 16 | 32 | 64 };
            shape.extend([flags, i]);
        }
        let mut c_lit = [0u32; FRAGMENT_CONSTANTS];
        c_lit[0] = 0x0001_0001; // frag_pri
        c_lit[1] = 0x0002_0002; // frag_sec
        c_lit[12] = 0x0002_0002; // add
        c_lit[25] = 1 | (1 << 20); // unit0 no border
        c_lit[26] = 4 | 64; // compact + fast_c8

        // 2a. Runtime loop (no allin tail)
        let df_loop = build_fragment_module(&c_lit, false, &shape, false).expect("runtime loop must build");
        let w_loop = vulkan::spirv_from_module(ShaderStage::Fragment, &df_loop.module, df_loop.dont_unroll, None)
            .expect("runtime loop must validate");
        assert!(w_loop.len() > 20 && w_loop[0] == 0x0723_0203);

        // 2b. Allin unrolled
        let mut key = shape.clone();
        let layout = crate::lighting::OptLayout {
            active: 6,
            dir_mask: 0x02,
            dist_mask: 0x3d,
            amb_mask: 0x0f,
            diff_mask: 0x3f,
            shad_mask: 0x15,
            sp0_mask: 0x03,
            sp1_mask: 0x05,
            spot_nibbles: 0xff76_5ff2,
            dist_nibbles: 0xff76_5432,
        };
        assert!(super::super::sources::specialize_allin(&mut key, layout, true));
        let df_allin = build_fragment_module(&c_lit, false, &key, false).expect("allin must build");
        let w_allin = vulkan::spirv_from_module(ShaderStage::Fragment, &df_allin.module, df_allin.dont_unroll, None)
            .expect("allin must validate");
        assert!(w_allin.len() > 20 && w_allin[0] == 0x0723_0203);

        // 3. Unit 0 shadow lookup + compact allin lighting + held/next_buffer + NO_ALPHA
        let mut c_shad = c_lit;
        c_shad[24] = 0x1100; // copy stage 0 color+alpha to buffer
        c_shad[2] = 0x000D_000D; // stage 2 reads held buffer
        c_shad[14] = 0x0001_0001; // multiply
        c_shad[25] = 1 | SHADOW;
        c_shad[27] = 0x200; // NO_ALPHA
        let df_shad = build_fragment_module(&c_shad, false, &key, false).expect("shadow+held must build");
        let w_shad = vulkan::spirv_from_module(ShaderStage::Fragment, &df_shad.module, df_shad.dont_unroll, None)
            .expect("shadow+held must validate");
        assert!(w_shad.len() > 20 && w_shad[0] == 0x0723_0203);
    }
}
