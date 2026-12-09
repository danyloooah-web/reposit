import copy
import hashlib
import inspect
import os
from dataclasses import dataclass
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op
from sglang.kernels.ops.attention.flash_attn.cute import flash_fwd_sm90 as _sm90
from sglang.kernels.ops.attention.flash_attn.cute import mask as _mask
from sglang.kernels.ops.attention.flash_attn.cute.flash_fwd_sm90 import *
from sglang.kernels.ops.attention.flash_attn.cute.flash_fwd_sm90 import Float32, Int32, const_expr, cute, cutlass, pipeline, pipeline_custom, partial

EXTENT, TILE = 1024, 128
PROJ_LO, PROJ_ROWS = 256, 1792
GP = 152
G_BYTES = TILE * GP * 2
R_OFF = G_BYTES
WIN_OFF = R_OFF + TILE * 32
WIN_BYTES = 256 * 32
BIAS_WARPS = 3
BIAS_BARRIER = 14
FA4_SHA = "f96c6db521b08b07b681062363bc6102"
MASK_SHA = "e45d4f152ba58dbec06420809986a12b"


def _require(ok: bool, why: str) -> None:
    if not ok:
        raise RuntimeError(f"RIK kernel: {why}")


@dsl_user_op
def _mma16816(a0, a1, a2, a3, b0, b1, *, loc=None, ip=None):
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.f32(), T.f32(), T.f32(), T.f32()]),
        [Int32(x).ir_value(loc=loc, ip=ip) for x in (a0, a1, a2, a3, b0, b1)],
        "{\n\t.reg .f32 z0, z1, z2, z3;\n\t"
        "mov.f32 z0, 0f00000000;\n\tmov.f32 z1, 0f00000000;\n\tmov.f32 z2, 0f00000000;\n\tmov.f32 z3, 0f00000000;\n\t"
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {$0, $1, $2, $3}, {$4, $5, $6, $7}, {$8, $9}, "
        "{z0, z1, z2, z3};\n\t}\n",
        "=f,=f,=f,=f,r,r,r,r,r,r",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
    )
    return tuple(Float32(llvm.extractvalue(T.f32(), res, [i], loc=loc, ip=ip)) for i in range(4))


@dsl_user_op
def _pack_bf16(lo, hi, *, loc=None, ip=None):
    return Int32(llvm.inline_asm(
        T.i32(), [Float32(lo).ir_value(loc=loc, ip=ip), Float32(hi).ir_value(loc=loc, ip=ip)],
        "cvt.rn.bf16x2.f32 $0, $2, $1;", "=r,f,f", has_side_effects=False, is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT))


def _asm_words(n, text, args, loc, ip):
    res = llvm.inline_asm(llvm.StructType.get_literal([T.i32()] * n), [Int32(a).ir_value(loc=loc, ip=ip) for a in args],
                          text, ",".join(["=r"] * n + ["r"] * len(args)), has_side_effects=True, is_align_stack=False,
                          asm_dialect=llvm.AsmDialect.AD_ATT)
    return tuple(Int32(llvm.extractvalue(T.i32(), res, [i], loc=loc, ip=ip)) for i in range(n))


@dsl_user_op
def _ldmatrix_x4(addr, *, loc=None, ip=None):
    return _asm_words(4, "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {$0, $1, $2, $3}, [$4];", (addr,), loc, ip)


@dsl_user_op
def _lds64(addr, *, loc=None, ip=None):
    return _asm_words(2, "ld.shared.v2.u32 {$0, $1}, [$2];", (addr,), loc, ip)


@dsl_user_op
def _stmatrix_x4(addr, r0, r1, r2, r3, *, loc=None, ip=None):
    llvm.inline_asm(None, [Int32(x).ir_value(loc=loc, ip=ip) for x in (addr, r0, r1, r2, r3)],
                    "stmatrix.sync.aligned.m8n8.x4.shared.b16 [$0], {$1, $2, $3, $4};", "r,r,r,r,r",
                    has_side_effects=True, is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT)


@dsl_user_op
def _st_shared_v2(addr, x, y, *, loc=None, ip=None):
    llvm.inline_asm(None, [Int32(v).ir_value(loc=loc, ip=ip) for v in (addr, x, y)], "st.shared.v2.b32 [$0], {$1, $2};",
                    "r,r,r", has_side_effects=True, is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT)


@dsl_user_op
def _st_shared_u16(addr, x, *, loc=None, ip=None):
    llvm.inline_asm(None, [Int32(v).ir_value(loc=loc, ip=ip) for v in (addr, x)],
                    "{\n\t.reg .b16 h;\n\tcvt.u16.u32 h, $1;\n\tst.shared.b16 [$0], h;\n\t}\n", "r,r",
                    has_side_effects=True, is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT)


@dsl_user_op
def _cp_async16(dst, src, *, loc=None, ip=None):
    llvm.inline_asm(None, [Int32(dst).ir_value(loc=loc, ip=ip), cutlass.Int64(src).ir_value(loc=loc, ip=ip)],
                    "cp.async.cg.shared.global [$0], [$1], 16;", "r,l", has_side_effects=True, is_align_stack=False,
                    asm_dialect=llvm.AsmDialect.AD_ATT)


@dsl_user_op
def _cp_async_commit(*, loc=None, ip=None):
    llvm.inline_asm(None, [], "cp.async.commit_group;", "", has_side_effects=True, is_align_stack=False,
                    asm_dialect=llvm.AsmDialect.AD_ATT)


@dsl_user_op
def _cp_async_wait_all(*, loc=None, ip=None):
    llvm.inline_asm(None, [], "cp.async.wait_group 0;", "", has_side_effects=True, is_align_stack=False,
                    asm_dialect=llvm.AsmDialect.AD_ATT)


@dsl_user_op
def _cp_async16_zfill(dst, src, n, *, loc=None, ip=None):
    llvm.inline_asm(None, [Int32(dst).ir_value(loc=loc, ip=ip), cutlass.Int64(src).ir_value(loc=loc, ip=ip), Int32(n).ir_value(loc=loc, ip=ip)],
                    "cp.async.cg.shared.global [$0], [$1], 16, $2;", "r,l,r", has_side_effects=True, is_align_stack=False,
                    asm_dialect=llvm.AsmDialect.AD_ATT)


@dsl_user_op
def _lds128(addr, *, loc=None, ip=None):
    return _asm_words(4, "ld.shared.v4.b32 {$0, $1, $2, $3}, [$4];", (addr,), loc, ip)


@dsl_user_op
def _stg128(addr, a, b, c, d, *, loc=None, ip=None):
    llvm.inline_asm(None, [cutlass.Int64(addr).ir_value(loc=loc, ip=ip)] + [Int32(x).ir_value(loc=loc, ip=ip) for x in (a, b, c, d)],
                    "st.global.v4.b32 [$0], {$1, $2, $3, $4};", "l,r,r,r,r", has_side_effects=True, is_align_stack=False,
                    asm_dialect=llvm.AsmDialect.AD_ATT)


_SIGMOID = ("mul.rn.f32 {t}, {x}, 0fBFB8AA3B;\n\tex2.approx.f32 {e}, {t};\n\tadd.rn.f32 {s}, {e}, 0f3F800000;\n\t"
            "rcp.approx.f32 {r}, {s};\n\t")


@dsl_user_op
def _gate_scale(lse, sink_bits, *, loc=None, ip=None):
    asm = ("{\n\t.reg .b32 sb;\n\t.reg .f32 sf, d, t, e, s;\n\tshl.b32 sb, $2, 16;\n\tmov.b32 sf, sb;\n\t"
           "sub.rn.f32 d, $1, sf;\n\t" + _SIGMOID.format(t="t", x="d", e="e", s="s", r="$0") + "}\n")
    return Float32(llvm.inline_asm(T.f32(), [Float32(lse).ir_value(loc=loc, ip=ip), Int32(sink_bits).ir_value(loc=loc, ip=ip)],
                                   asm, "=f,f,r", has_side_effects=False, is_align_stack=False,
                                   asm_dialect=llvm.AsmDialect.AD_ATT))


@dsl_user_op
def _gate_pair(x0, x1, gate_word, scale, *, loc=None, ip=None):
    asm = ("{\n\t.reg .b32 g0, g1;\n\t.reg .f32 f0, f1, t0, e0, s0, r0, p0, q0, t1, e1, s1, r1, p1, q1;\n\t"
           "shl.b32 g0, $3, 16;\n\tand.b32 g1, $3, 0xFFFF0000;\n\tmov.b32 f0, g0;\n\tmov.b32 f1, g1;\n\t"
           + _SIGMOID.format(t="t0", x="f0", e="e0", s="s0", r="r0")
           + _SIGMOID.format(t="t1", x="f1", e="e1", s="s1", r="r1")
           + "mul.rn.f32 p0, $1, r0;\n\tmul.rn.f32 q0, p0, $4;\n\tmul.rn.f32 p1, $2, r1;\n\tmul.rn.f32 q1, p1, $4;\n\t"
           "cvt.rn.bf16x2.f32 $0, q1, q0;\n\t}\n")
    return Int32(llvm.inline_asm(T.i32(), [Float32(x0).ir_value(loc=loc, ip=ip), Float32(x1).ir_value(loc=loc, ip=ip),
                                           Int32(gate_word).ir_value(loc=loc, ip=ip), Float32(scale).ir_value(loc=loc, ip=ip)],
                                 asm, "=r,f,f,r,f", has_side_effects=False, is_align_stack=False,
                                 asm_dialect=llvm.AsmDialect.AD_ATT))


class Fa4Rik(_sm90.FlashAttentionForwardSm90):
    def _setup_attributes(self):
        if const_expr(self.num_wg_mma == 2):
            _require(self.num_threads == 384, f"{self.num_threads} threads, not 384")
            self.num_mma_regs, self.num_producer_regs = 208, 88
        super()._setup_attributes()

    def _bias_layout(self):
        bb, n, st = self.bias_block_size, self.tile_n, self.num_stages
        assert bb == n == self.tile_m == TILE and st == 2 and self.num_wg_mma == 2, \
            f"RIK serves 128 x 128 bias tiles in two stages for two consumer warpgroups, not {bb} x {n} x {st}"
        assert WIN_OFF + 2 * WIN_BYTES <= bb * n * st * 2
        return cute.make_layout(bb * n * st)

    @cute.kernel
    def kernel(
        self,
        mQ: cute.Tensor,
        mK: cute.Tensor,
        mV: cute.Tensor,
        mO: cute.Tensor,
        mLSE: Optional[cute.Tensor],
        mCuSeqlensQ: Optional[cute.Tensor],
        mCuSeqlensK: Optional[cute.Tensor],
        mSeqUsedQ: Optional[cute.Tensor],
        mSeqUsedK: Optional[cute.Tensor],
        mPageTable: Optional[cute.Tensor],
        tma_atom_Q: Optional[cute.CopyAtom],
        tma_atom_K: Optional[cute.CopyAtom],
        tma_atom_V: Optional[cute.CopyAtom],
        tma_atom_O: Optional[cute.CopyAtom],
        mBias: Optional[cute.Tensor],
        tma_atom_Bias: Optional[cute.CopyAtom],
        softmax_scale_log2: Float32,
        softmax_scale: Optional[Float32],
        base_softmax_scale: Optional[Float32],
        window_size_left: Optional[Int32],
        window_size_right: Optional[Int32],
        learnable_sink: Optional[cute.Tensor],
        blocksparse_tensors: Optional[BlockSparseTensors],
        sQ_layout: cute.ComposedLayout,
        sK_layout: cute.ComposedLayout,
        sV_layout: cute.ComposedLayout,
        sO_layout: cute.ComposedLayout,
        sP_layout: cute.ComposedLayout | None,
        sBias_layout: cute.ComposedLayout | None,
        sStage_layout: cute.ComposedLayout | None,
        gmem_tiled_copy_Q: cute.TiledCopy,
        gmem_tiled_copy_K: cute.TiledCopy,
        gmem_tiled_copy_V: cute.TiledCopy,
        gmem_tiled_copy_O: cute.TiledCopy,
        tiled_mma_qk: cute.TiledMma,
        tiled_mma_pv: cute.TiledMma,
        tile_sched_params: ParamsBase,
        TileScheduler: cutlass.Constexpr[Callable],
        SharedStorage: cutlass.Constexpr[Callable],
        num_splits: Int32 = 1,
        aux_data: AuxData = AuxData(),
        fastdiv_mods=None,
        descale_tensors=None,
    ):
        self._bv_aux = aux_data.tensors
        assert len(self._bv_aux) < 5 or self.is_split_kv, "the gated epilogue needs FA4's FP32 one-split epilogue"
        assert self.is_local or TileScheduler.__name__.startswith("SingleTile"), TileScheduler.__name__
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        if warp_idx == 0:
            for tma_atom in (
                tma_atom_Q,
                tma_atom_K,
                tma_atom_V,
                tma_atom_O,
                tma_atom_Bias,
            ):
                if const_expr(tma_atom is not None):
                    cpasync.prefetch_descriptor(tma_atom)
        smem = cutlass.utils.SmemAllocator()
        storage = smem.allocate(SharedStorage)
        mbar_ptr_Q = storage.mbar_ptr_Q.data_ptr()
        ThreadCooperativeGroup = partial(
            pipeline.CooperativeGroup, pipeline.Agent.Thread
        )
        tma_warp = ThreadCooperativeGroup(1)
        load_threads = ThreadCooperativeGroup(self.num_threads_per_warp_group)
        mma_warps = ThreadCooperativeGroup(self.num_mma_threads // cute.arch.WARP_SIZE)
        if const_expr(self.use_tma_Q):
            pipeline_q = pipeline_custom.PipelineTmaAsync.create(
                barrier_storage=mbar_ptr_Q,
                num_stages=1,
                producer_group=tma_warp,
                consumer_group=mma_warps,
                tx_count=self.tma_copy_bytes["Q"],
                defer_sync=True,
            )
        else:
            pipeline_q = pipeline_custom.PipelineCpAsync.create(
                barrier_storage=mbar_ptr_Q,
                num_stages=1,
                producer_group=load_threads,
                consumer_group=mma_warps,
                defer_sync=True,
                elect_one_release=True,
                syncwarp_before_release=False,
            )
        pipeline_stage = None
        if const_expr(self.fp8_kv_dequant):
            pipeline_k = pipeline_v = None
            pipeline_stage = self._make_pipeline_stage(
                storage.mbar_ptr_Stage.data_ptr(), tma_warp, load_threads, mma_warps
            )
        elif const_expr(self.use_tma_KV):
            pipeline_k = pipeline_custom.PipelineTmaAsync.create(
                barrier_storage=storage.mbar_ptr_K.data_ptr(),
                num_stages=self.num_stages,
                producer_group=tma_warp,
                consumer_group=mma_warps,
                tx_count=self.tma_copy_bytes["K"],
                defer_sync=True,
            )
            pipeline_v = pipeline_custom.PipelineTmaAsync.create(
                barrier_storage=storage.mbar_ptr_V.data_ptr(),
                num_stages=self.num_stages,
                producer_group=tma_warp,
                consumer_group=mma_warps,
                tx_count=self.tma_copy_bytes["V"],
                defer_sync=True,
            )
        else:
            pipeline_k = pipeline_custom.PipelineCpAsync.create(
                barrier_storage=storage.mbar_ptr_K.data_ptr(),
                num_stages=self.num_stages,
                producer_group=load_threads,
                consumer_group=mma_warps,
                defer_sync=True,
                elect_one_release=True,
                syncwarp_before_release=False,
            )
            pipeline_v = pipeline_custom.PipelineCpAsync.create(
                barrier_storage=storage.mbar_ptr_V.data_ptr(),
                num_stages=self.num_stages,
                producer_group=load_threads,
                consumer_group=mma_warps,
                defer_sync=True,
                elect_one_release=True,
                syncwarp_before_release=False,
            )
        if const_expr(self.has_bias):
            pipeline_bias = pipeline_custom.PipelineTmaAsync.create(
                barrier_storage=storage.mbar_ptr_Bias.data_ptr(),
                num_stages=self.num_stages,
                producer_group=ThreadCooperativeGroup(BIAS_WARPS),
                consumer_group=ThreadCooperativeGroup(self.num_mma_threads // cute.arch.WARP_SIZE // 2),
                tx_count=self.tma_copy_bytes["Bias"],
                defer_sync=True,
            )
        else:
            pipeline_bias = None
        pipeline_init_arrive(cluster_shape_mn=self.cluster_shape_mn, is_relaxed=True)
        sQ = storage.sQ.get_tensor(
            sQ_layout.outer, swizzle=sQ_layout.inner, dtype=self.q_dtype
        )
        sQ_mma = sQ
        if const_expr(self.q_dtype != self.dtype):
            sQ_mma = storage.sQ.get_tensor(
                sQ_layout.outer, swizzle=sQ_layout.inner, dtype=self.dtype
            )
        sK = storage.sK.get_tensor(sK_layout.outer, swizzle=sK_layout.inner)
        if const_expr(not self.Q_in_regs):
            sV = storage.sV.get_tensor(sV_layout.outer, swizzle=sV_layout.inner)
        else:
            sV = storage.sQ.get_tensor(
                sV_layout.outer, swizzle=sV_layout.inner, dtype=mV.element_type
            )
        sVt = layout_utils.transpose_view(sV)
        sP = None
        if const_expr(sP_layout is not None):
            sP = storage.sP.get_tensor(sP_layout.outer, swizzle=sP_layout.inner)
        if const_expr(self.has_bias):
            sBias = storage.sBias.get_tensor(self._bias_layout())
        else:
            sBias = None
        self._bv_sbias = sBias
        sStage = None
        if const_expr(self.fp8_kv_dequant):
            sStage = storage.sStage.get_tensor(
                sStage_layout.outer, swizzle=sStage_layout.inner
            )
        sO = storage.sQ.get_tensor(
            sO_layout.outer, swizzle=sO_layout.inner, dtype=self.o_dtype
        )
        block_info = BlockInfo(
            self.tile_m,
            self.tile_n,
            self.is_causal,
            self.is_local,
            self.is_split_kv,
            window_size_left,
            window_size_right,
            qhead_per_kvhead_packgqa=(
                self.qhead_per_kvhead if const_expr(self.pack_gqa) else 1
            ),
        )
        SeqlenInfoCls = partial(
            SeqlenInfoQK.create,
            seqlen_q_static=(
                mQ.shape[0] if const_expr(not self.pack_gqa) else mQ.shape[0][1]
            ),
            seqlen_k_static=(
                mK.shape[0]
                if const_expr(mPageTable is None)
                else mK.shape[0] * mPageTable.shape[1]
            ),
            mCuSeqlensQ=mCuSeqlensQ,
            mCuSeqlensK=mCuSeqlensK,
            mSeqUsedQ=mSeqUsedQ,
            mSeqUsedK=mSeqUsedK,
            mCuTotalMBlocks=(
                blocksparse_tensors.cu_total_m_blocks
                if blocksparse_tensors is not None
                else None
            ),
            mCuBlockIdxOffsets=(
                blocksparse_tensors.cu_block_idx_offsets
                if blocksparse_tensors is not None
                else None
            ),
        )
        AttentionMaskCls = partial(
            AttentionMask,
            self.tile_m,
            self.tile_n,
            window_size_left=window_size_left,
            window_size_right=window_size_right,
            qhead_per_kvhead_packgqa=(
                self.qhead_per_kvhead if const_expr(self.pack_gqa) else 1
            ),
        )
        TileSchedulerCls = partial(TileScheduler.create, tile_sched_params)
        pipeline_init_wait(cluster_shape_mn=self.cluster_shape_mn)
        if warp_idx < 4:
            cute.arch.setmaxregister_decrease(self.num_producer_regs)
            if const_expr(self.fp8_kv_dequant):
                self.load_fp8_kv(
                    mQ,
                    mK,
                    mV,
                    sQ,
                    sStage,
                    tma_atom_Q,
                    tma_atom_K,
                    tma_atom_V,
                    pipeline_q,
                    pipeline_stage,
                    gmem_tiled_copy_Q,
                    mPageTable,
                    block_info,
                    SeqlenInfoCls,
                    TileSchedulerCls,
                    num_splits,
                )
            else:
                self.load(
                    mQ,
                    mK,
                    mV,
                    sQ,
                    sK,
                    sV,
                    tma_atom_Q,
                    tma_atom_K,
                    tma_atom_V,
                    mBias,
                    sBias,
                    tma_atom_Bias,
                    pipeline_k,
                    pipeline_v,
                    pipeline_bias,
                    pipeline_q,
                    gmem_tiled_copy_Q,
                    mPageTable,
                    blocksparse_tensors,
                    block_info,
                    SeqlenInfoCls,
                    TileSchedulerCls,
                    num_splits,
                )
        else:
            cute.arch.setmaxregister_increase(self.num_mma_regs)
            tidx, _, _ = cute.arch.thread_idx()
            tidx = tidx - 128
            self.mma(
                tiled_mma_qk,
                tiled_mma_pv,
                mO,
                mLSE,
                sQ,
                sK,
                sVt,
                sP,
                sO,
                learnable_sink,
                pipeline_k,
                pipeline_v,
                pipeline_q,
                gmem_tiled_copy_O,
                tma_atom_O,
                tidx,
                softmax_scale_log2,
                softmax_scale,
                base_softmax_scale,
                block_info,
                SeqlenInfoCls,
                AttentionMaskCls,
                TileSchedulerCls,
                blocksparse_tensors,
                num_splits,
                aux_data,
                fastdiv_mods,
                sBias,
                pipeline_bias,
                sQ_mma,
                sV,
                sStage,
                pipeline_stage,
                descale_tensors,
            )

    @cute.jit
    def load(
        self,
        mQ, mK, mV, sQ, sK, sV, tma_atom_Q, tma_atom_K, tma_atom_V, mBias, sBias, tma_atom_Bias,
        pipeline_k, pipeline_v, pipeline_bias, pipeline_q, gmem_tiled_copy_Q, mPageTable, blocksparse_tensors,
        block_info, SeqlenInfoCls, TileSchedulerCls, num_splits: Int32 = 1,
    ):
        base = copy.copy(self)
        base.has_bias = False
        _sm90.FlashAttentionForwardSm90.load(
            base, mQ, mK, mV, sQ, sK, sV, tma_atom_Q, tma_atom_K, tma_atom_V, None, None, None,
            pipeline_k, pipeline_v, None, pipeline_q, gmem_tiled_copy_Q, mPageTable, blocksparse_tensors,
            block_info, SeqlenInfoCls, TileSchedulerCls, num_splits)
        if cute.arch.make_warp_uniform(cute.arch.warp_idx()) % 4 > 0:
            self._bias_tiles(self._bv_aux[0], self._bv_aux[1], sBias, pipeline_bias, block_info, SeqlenInfoCls,
                             TileSchedulerCls, num_splits)

    @cute.jit
    def _bias_tiles(self, mR, mProjP, sBias, pipeline_bias, block_info, SeqlenInfoCls, TileSchedulerCls,
                    num_splits: Int32):
        lane = cute.arch.lane_idx()
        w = cute.arch.make_warp_uniform(cute.arch.warp_idx()) % 4 - 1
        tid = w * 32 + lane
        total_q, heads = mR.shape[0], mR.shape[1]
        rbase = mR.iterator.toint()
        pbase = mProjP.iterator.toint()
        sb = sBias.iterator.toint()
        wlim = cutlass.min(block_info.window_size_left, EXTENT - 1) if const_expr(self.is_local) else Int32(EXTENT - 1)
        mrow = (lane // 8) % 2 * 8 + lane % 8
        st_lane = sb + (mrow * GP + (lane // 16) * 8) * 2 + w * 96
        ld_lane = sb + R_OFF + mrow * 32 + (lane // 16) * 16
        b_lane = sb + WIN_OFF + (lane // 4) * 32 + (lane % 4) * 8 + w * 6 * 256
        t = Int32(0)
        tile_scheduler = TileSchedulerCls()
        work_tile = tile_scheduler.initial_work_tile_info()
        while work_tile.is_valid_tile:
            m_block, head_idx, batch_idx, split_idx = work_tile.tile_idx
            seqlen = SeqlenInfoCls(batch_idx)
            n_block_min, n_block_max = block_info.get_n_block_min_max(seqlen, m_block, split_idx, num_splits)
            _, n_block_max_abs = block_info.get_n_block_min_max(
                seqlen, m_block, split_idx, num_splits, absolute=True)
            num_bias = cutlass.min(self.bias_n_max - (n_block_max_abs - n_block_max), n_block_max - n_block_min)
            row0 = seqlen.offset_q + m_block * self.tile_m
            dbase0 = (m_block - (n_block_max - 1)) * self.tile_n + seqlen.seqlen_k - seqlen.seqlen_q
            cute.arch.barrier(barrier_id=BIAS_BARRIER, number_of_threads=BIAS_WARPS * 32)
            for c in cutlass.range_constexpr(3):
                ch = tid + BIAS_WARPS * 32 * c
                if ch < 2 * TILE:
                    row = cutlass.min(row0 + ch // 2, total_q - 1)
                    _cp_async16(sb + R_OFF + ch * 16,
                                rbase + cutlass.Int64(row * heads + head_idx) * 32 + cutlass.Int64(ch % 2) * 16)
            self._window(sb + WIN_OFF + (t % 2) * WIN_BYTES, pbase, dbase0, tid)
            _cp_async_wait_all()
            cute.arch.barrier(barrier_id=BIAS_BARRIER, number_of_threads=BIAS_WARPS * 32)
            A = []
            for k in cutlass.range_constexpr(8):
                A.append(_ldmatrix_x4(ld_lane + k * 16 * 32))
            for i in cutlass.range(num_bias, unroll=1):
                dbase = dbase0 + i * self.tile_n
                if i + 1 < num_bias:
                    self._window(sb + WIN_OFF + ((t + 1) % 2) * WIN_BYTES, pbase, dbase + self.tile_n, tid)
                wb = (t % 2) * WIN_BYTES
                for h in cutlass.range_constexpr(2):
                    pipeline_bias.sync_object_empty.wait(h, (t % 2) ^ 1)
                    self._half(st_lane + h * (64 * GP * 2), b_lane + wb + h * (8 * 256), A[4 * h:4 * h + 4])
                    cute.arch.sync_warp()
                    lo = dbase - 127 + 64 * h
                    edge = i > 0 and (lo < 0 or lo + 190 > wlim)
                    if cute.arch.make_warp_uniform(Int32(edge)) != 0:
                        self._mask_half(sb + h * (64 * GP * 2), lo, wlim, w, lane)
                        cute.arch.sync_warp()
                    if lane == 0:
                        cute.arch.mbarrier_arrive(pipeline_bias.sync_object_full.get_barrier(h))
                _cp_async_wait_all()
                cute.arch.barrier(barrier_id=BIAS_BARRIER, number_of_threads=BIAS_WARPS * 32)
                t += 1
            tile_scheduler.advance_to_next_work()
            work_tile = tile_scheduler.get_current_work()

    @cute.jit
    def _window(self, dst: Int32, pbase, dbase: Int32, tid: Int32):
        src = pbase + cutlass.Int64(dbase - 127 + PROJ_LO) * 32
        for c in cutlass.range_constexpr(6):
            ch = tid + BIAS_WARPS * 32 * c
            if ch < WIN_BYTES // 16:
                _cp_async16(dst + ch * 16, src + cutlass.Int64(ch) * 16)
        _cp_async_commit()

    @cute.jit
    def _half(self, st: Int32, bb: Int32, A):
        nxt = (_lds64(bb), _lds64(bb + 256))
        for s in cutlass.range_constexpr(6):
            b = nxt
            if const_expr(s < 5):
                nxt = (_lds64(bb + (2 * s + 2) * 256), _lds64(bb + (2 * s + 3) * 256))
            for q in cutlass.range_constexpr(4):
                jj = 2 * s - 2 * q
                if const_expr(0 <= jj <= 4):
                    a0, a1, a2, a3 = A[q]
                    lo = _mma16816(a0, a1, a2, a3, b[0][0], b[0][1])
                    hi = _mma16816(a0, a1, a2, a3, b[1][0], b[1][1])
                    _stmatrix_x4(st + q * 16 * GP * 2 + jj * 16, _pack_bf16(lo[0], lo[1]), _pack_bf16(lo[2], lo[3]),
                                 _pack_bf16(hi[0], hi[1]), _pack_bf16(hi[2], hi[3]))

    @cute.jit
    def _mask_half(self, gh: Int32, lo: Int32, wlim: Int32, w: Int32, lane: Int32):
        ninf2 = Int32(-8323200)
        far2 = ninf2 if const_expr(self.is_local) else Int32(0)
        p4 = 4 * (lane % 2)
        for q in cutlass.range_constexpr(4):
            row = gh + ((16 * q + lane // 2) * GP + 48 * w + p4) * 2
            cl = cutlass.max(cutlass.min(-(lo + 16 * q) - 48 * w, 48), 0)
            cr = cutlass.max(cutlass.min(wlim - (lo + 16 * q) - 48 * w + 1, 48), 0)
            for j in cutlass.range(cl // 8, unroll=1):
                _st_shared_v2(row + 16 * j, ninf2, ninf2)
            if cl % 8 != 0:
                jb = cl // 8
                for e in cutlass.range_constexpr(4):
                    if 8 * jb + p4 + e < cl:
                        _st_shared_u16(row + 16 * jb + 2 * e, ninf2)
            for j in cutlass.range((cr + 7) // 8, 6, unroll=1):
                _st_shared_v2(row + 16 * j, far2, far2)
            if cr % 8 != 0:
                jb = cr // 8
                for e in cutlass.range_constexpr(4):
                    if 8 * jb + p4 + e >= cr:
                        _st_shared_u16(row + 16 * jb + 2 * e, far2)

    @cute.jit
    def epilogue_split(self, acc_O, lse, mO, mLSE, seqlen, tiled_mma, tidx, m_block, head_idx, batch_idx, split_idx):
        if const_expr(len(self._bv_aux) < 5):
            _sm90.FlashAttentionForwardSm90.epilogue_split(self, acc_O, lse, mO, mLSE, seqlen, tiled_mma, tidx, m_block,
                                                         head_idx, batch_idx, split_idx)
        else:
            assert not self.pack_gqa and self.tile_hdimv == 128, "the gated epilogue serves unpacked 128-wide heads"
            mGate, mSink, mY = self._bv_aux[2], self._bv_aux[3], self._bv_aux[4]
            thr_mma = tiled_mma.get_slice(tidx)
            cO = cute.make_identity_tensor((self.tile_m, self.tile_hdimv))
            taccOcO = layout_utils.reshape_acc_to_mn(thr_mma.partition_C(cO))
            acc_O_mn = layout_utils.reshape_acc_to_mn(acc_O)
            rows, pairs = cute.size(acc_O_mn, mode=[0]), cute.size(acc_O_mn, mode=[1]) // 2
            head_word = head_idx * (self.tile_hdimv // 2)
            rGate = cute.make_rmem_tensor((rows, pairs), Int32)
            rSink = cute.make_rmem_tensor(rows, Int32)
            for r in cutlass.range_constexpr(rows):
                row_in = m_block * self.tile_m + taccOcO[r, 0][0]
                if row_in < seqlen.seqlen_q:
                    row = seqlen.offset_q + row_in
                    rSink[r] = Int32(mSink[row, head_idx])
                    for c in cutlass.range_constexpr(pairs):
                        rGate[r, c] = mGate[row, head_word + taccOcO[r, 2 * c][1] // 2]
            if const_expr(mLSE is not None):
                mLSE_cur = seqlen.offset_batch_Q(mLSE, batch_idx, dim=2)[None, head_idx, split_idx]
                gLSE = cute.local_tile(mLSE_cur, (self.tile_m,), (m_block,))
                if taccOcO[0][1] == 0:
                    for r in cutlass.range(cute.size(taccOcO, mode=[0]), unroll_full=True):
                        row = taccOcO[r, 0][0]
                        if m_block * self.tile_m + row < seqlen.seqlen_q:
                            gLSE[row] = lse[r]
            for r in cutlass.range_constexpr(rows):
                row_in = m_block * self.tile_m + taccOcO[r, 0][0]
                if row_in < seqlen.seqlen_q:
                    row = seqlen.offset_q + row_in
                    scale = _gate_scale(lse[r], rSink[r])
                    for c in cutlass.range_constexpr(pairs):
                        mY[row, head_word + taccOcO[r, 2 * c][1] // 2] = _gate_pair(
                            acc_O_mn[r, 2 * c], acc_O_mn[r, 2 * c + 1], rGate[r, c], scale)

    @cute.jit
    def apply_bias(
        self,
        acc_S: cute.Tensor,
        thr_mma_qk: cute.ThrMma,
        sBias: cute.Tensor,
        pipeline_bias: pipeline.PipelineAsync,
        bias_softmax_scale: Float32,
        consumer_state: pipeline.PipelineState,
        apply_bias: bool,
    ):
        if apply_bias:
            half = cute.arch.make_warp_uniform(cute.arch.warp_idx()) // 4 - 1
            pipeline_bias.sync_object_full.wait(half, consumer_state.index)
            cS = cute.make_identity_tensor((self.tile_m, self.tile_n))
            tScS = thr_mma_qk.partition_C(cS)
            row0, col0 = tScS[0][0], tScS[0][1]
            base = row0 * GP + row0 % 16 + 127 - col0
            for i in cutlass.range_constexpr(cute.size(acc_S.shape)):
                off = base + (tScS[i][0] - row0) * (GP + 1) - (tScS[i][1] - col0)
                acc_S[i] = acc_S[i] * bias_softmax_scale
                acc_S[i] = acc_S[i] + sBias[off].to(self.qk_acc_dtype)
            cute.arch.sync_warp()
            if cute.arch.lane_idx() == 0:
                cute.arch.mbarrier_arrive(pipeline_bias.sync_object_empty.get_barrier(half))
        elif const_expr(self.has_bias):
            for i in cutlass.range_constexpr(cute.size(acc_S.shape)):
                acc_S[i] = acc_S[i] * bias_softmax_scale


@dataclass(frozen=True)
class _NearMask(_mask.AttentionMask):
    @cute.jit
    def apply_mask(
        self,
        acc_S: cute.Tensor,
        batch_idx: cutlass.Int32,
        head_idx: cutlass.Int32,
        m_block: cutlass.Int32,
        n_block: cutlass.Int32,
        thr_mma: cute.TiledMma,
        mask_seqlen: cutlass.Constexpr[bool],
        mask_causal: cutlass.Constexpr[bool],
        mask_local: cutlass.Constexpr[bool] = False,
        mask_mod: cutlass.Constexpr[Optional[Callable]] = None,
        aux_data: AuxData = AuxData(),
        fastdiv_mods=(None, None),
    ) -> None:
        if const_expr(not (mask_causal and not mask_seqlen and mask_mod is None)):
            _mask.AttentionMask.apply_mask(self, acc_S, batch_idx, head_idx, m_block, n_block, thr_mma, mask_seqlen,
                                           mask_causal, mask_local, mask_mod, aux_data, fastdiv_mods)


class NearSm90(_sm90.FlashAttentionForwardSm90):
    @cute.jit
    def mma(
        self, tiled_mma_qk, tiled_mma_pv, mO, mLSE, sQ, sK, sVt, sP, sO, learnable_sink, pipeline_k, pipeline_v,
        pipeline_q, gmem_tiled_copy_O, tma_atom_O, tidx, softmax_scale_log2, softmax_scale, base_softmax_scale,
        block_info, SeqlenInfoCls, AttentionMaskCls, TileSchedulerCls, blocksparse_tensors, num_splits: Int32 = 1,
        aux_data: AuxData = AuxData(), fastdiv_mods=None, sBias=None, pipeline_bias=None, sQ_mma=None, sV=None,
        sStage=None, pipeline_stage=None, descale_tensors=None,
    ):
        assert self.has_bias and self.is_causal and not self.is_local and self.mask_mod is None \
            and not self.use_block_sparsity and not self.fp8_kv_dequant, "the near class serves the biased causal near call"
        near_mask = partial(_NearMask, *AttentionMaskCls.args, **AttentionMaskCls.keywords)
        _sm90.FlashAttentionForwardSm90.mma(
            self, tiled_mma_qk, tiled_mma_pv, mO, mLSE, sQ, sK, sVt, sP, sO, learnable_sink, pipeline_k, pipeline_v,
            pipeline_q, gmem_tiled_copy_O, tma_atom_O, tidx, softmax_scale_log2, softmax_scale, base_softmax_scale,
            block_info, SeqlenInfoCls, near_mask, TileSchedulerCls, blocksparse_tensors, num_splits, aux_data,
            fastdiv_mods, sBias, pipeline_bias, sQ_mma, sV, sStage, pipeline_stage, descale_tensors)


class Fa4RikNear(NearSm90, Fa4Rik):
    pass


class Fa4RikStaged(Fa4Rik):
    @cute.jit
    def epilogue_split(self, acc_O, lse, mO, mLSE, seqlen, tiled_mma, tidx, m_block, head_idx, batch_idx, split_idx):
        if const_expr(len(self._bv_aux) < 5):
            Fa4Rik.epilogue_split(self, acc_O, lse, mO, mLSE, seqlen, tiled_mma, tidx, m_block, head_idx, batch_idx, split_idx)
        else:
            assert not self.pack_gqa and self.tile_hdimv == 128
            mGate, mSink, mY = self._bv_aux[2], self._bv_aux[3], self._bv_aux[4]
            thr_mma = tiled_mma.get_slice(tidx)
            cO = cute.make_identity_tensor((self.tile_m, self.tile_hdimv))
            taccOcO = layout_utils.reshape_acc_to_mn(thr_mma.partition_C(cO))
            acc_O_mn = layout_utils.reshape_acc_to_mn(acc_O)
            lane = cute.arch.lane_idx()
            wrow = taccOcO[0, 0][0] - lane // 4
            stage = self._bv_sbias.iterator.toint() + wrow * (GP * 2)
            grow = seqlen.offset_q + m_block * self.tile_m + wrow
            lrow = m_block * self.tile_m + wrow
            total = mGate.shape[0]
            gbase = mGate.iterator.toint() + cutlass.Int64(head_idx * 256 + (lane % 16) * 16)
            gstride = cutlass.Int64(mGate.stride[0]) * 4
            for k in cutlass.range_constexpr(8):
                r = lane // 16 + 2 * k
                nbytes = cutlass.min(cutlass.max((total - (grow + r)) * 16, 0), 16)
                src = gbase + cutlass.Int64(cutlass.min(grow + r, total - 1)) * gstride
                _cp_async16_zfill(stage + r * (GP * 2) + (lane % 16) * 16, src, nbytes)
            _cp_async_commit()
            rSink = cute.make_rmem_tensor(2, Int32)
            for r in cutlass.range_constexpr(2):
                rSink[r] = Int32(0)
                row_in = m_block * self.tile_m + taccOcO[r, 0][0]
                if row_in < seqlen.seqlen_q:
                    rSink[r] = Int32(mSink[seqlen.offset_q + row_in, head_idx])
            if const_expr(mLSE is not None):
                mLSE_cur = seqlen.offset_batch_Q(mLSE, batch_idx, dim=2)[None, head_idx, split_idx]
                gLSE = cute.local_tile(mLSE_cur, (self.tile_m,), (m_block,))
                if taccOcO[0][1] == 0:
                    for r in cutlass.range(cute.size(taccOcO, mode=[0]), unroll_full=True):
                        row = taccOcO[r, 0][0]
                        if m_block * self.tile_m + row < seqlen.seqlen_q:
                            gLSE[row] = lse[r]
            scale0 = _gate_scale(lse[0], rSink[0])
            scale1 = _gate_scale(lse[1], rSink[1])
            _cp_async_wait_all()
            cute.arch.sync_warp()
            mi = lane // 8
            ld = stage + (lane % 8 + 8 * (mi % 2)) * (GP * 2) + (mi // 2) * 16
            for u in cutlass.range_constexpr(8):
                k0, k1, k2, k3 = _ldmatrix_x4(ld + u * 32)
                y00 = _gate_pair(acc_O_mn[0, 4 * u], acc_O_mn[0, 4 * u + 1], k0, scale0)
                y10 = _gate_pair(acc_O_mn[1, 4 * u], acc_O_mn[1, 4 * u + 1], k1, scale1)
                y01 = _gate_pair(acc_O_mn[0, 4 * u + 2], acc_O_mn[0, 4 * u + 3], k2, scale0)
                y11 = _gate_pair(acc_O_mn[1, 4 * u + 2], acc_O_mn[1, 4 * u + 3], k3, scale1)
                _stmatrix_x4(ld + u * 32, y00, y10, y01, y11)
            cute.arch.sync_warp()
            ybase = mY.iterator.toint() + cutlass.Int64(head_idx * 256 + (lane % 16) * 16)
            ystride = cutlass.Int64(mY.stride[0]) * 4
            for k in cutlass.range_constexpr(8):
                r = lane // 16 + 2 * k
                w0, w1, w2, w3 = _lds128(stage + r * (GP * 2) + (lane % 16) * 16)
                if lrow + r < seqlen.seqlen_q:
                    _stg128(ybase + cutlass.Int64(grow + r) * ystride, w0, w1, w2, w3)


def source_ok() -> bool:
    return hashlib.md5(inspect.getsource(_sm90).encode()).hexdigest() == FA4_SHA and hashlib.md5(inspect.getsource(_mask).encode()).hexdigest() == MASK_SHA


_CACHE = {}


def cache(cls):
    if cls not in _CACHE:
        from sglang.kernels.jit.cute_aot_cache import get_jit_cache
        _CACHE[cls] = get_jit_cache({Fa4Rik: "bv_rik", Fa4RikStaged: "bv_rik_staged"}.get(cls, "bv_rik_near"), source_paths=(os.path.dirname(inspect.getsourcefile(_sm90)), __file__))
    return _CACHE[cls]
