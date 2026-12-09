def _count(d, ok=lambda v: bool(v)):
    return f"{sum(1 for v in d.values() if ok(v))}/{len(d)}"


def _g7k():
    from bv_core import g7k
    s = g7k._S
    return f"on {g7k.G7K_ON}, shapes ON {_count(s.verdict)}, checks {s.checks}, recorded / served calls {s.served}, stock calls {s.stock_calls}"


def _pbc():
    from bv_core import pbc
    s = pbc._S
    return f"on {pbc.PBC_ON}, self-test {s.ok} {s.why}, captured calls served {s.served}, fallback {s.fallback}, eager {s.eager}, warmed keys {len(s.warmed)}"


def _pro4():
    from bv_core import pro4
    return f"on {pro4.PRO4_ON}, (tokens, variant) own {_count(pro4._S.verdict)}"


def _scp():
    from bv_core import scp
    return f"on {scp.SCP_ON}, shapes paired {_count(scp._S.verdict)}"


def _ws1():
    from bv_core import ws1
    return f"on {ws1.WS1_ON}, verify batches with own splits {sorted({k[0] for k in ws1._S.table})}"


def _lcf():
    from bv_core import lcf
    return f"on {lcf.LCF_ON}, fused shapes {_count(lcf._S.verdict)}"


def _zca():
    from bv_core import zca
    return f"on {zca.ZCA_ON}, failed {zca._S.failed}, buffer {zca._S.buf is not None}, ZCA-2 shapes {_count(zca._S.v2)}"


def _epr():
    from bv_moe import epr
    return f"on {epr.EPR_ON}, modules {len(epr._S.proxies)} ({epr._S.bytes / 2 ** 30:.2f} GiB), kernel check {epr._S.checked!r}"


def _mxc():
    from bv_moe import mxc
    return f"on {mxc.MXC_ON}, cached tensors {len(mxc._S.cache)} ({mxc._S.bytes / 2 ** 30:.2f} GiB), closed {sorted(mxc._S.closed)}"


def _spx():
    from bv_moe import spx
    return f"on {spx.SPX_ON}, bands {dict(spx._S.choice)}"


def _fnv():
    from bv_moe import fnv
    return f"on {fnv.FNV_ON}, (kind, band) -> warps {dict(fnv._S.choice)}"


def _mdec():
    from bv_moe import mdec
    return f"bands {mdec.MDEC_BANDS}, modules gated {mdec._S.gated}, off {mdec._S.off!r}"


def _dg():
    from bv_dense import dg
    s = dg._S
    return f"on {dg.DG_ON}, attention {s.ok} {s.reason}, own at {len(s.choice)} (kind, rows), router rows {sorted(s.router)}"


def _cut():
    from bv_moe import cut
    s = cut._S
    return (f"on {cut.CUT_ON}, modules exchanged {len(s.mods)} ({s.bytes / 2 ** 30:.2f} GiB), dual run ok {sum(1 for e in s.mods.values() if e.ok)} of {s.tested} (worst err {s.worst:.2e}), "
            f"cut plans built {s.plans}, off reasons {s.off[:2]}, refused {s.refused!r}")


def _lpn():
    from bv_core import lpn
    s = lpn._S
    return f"mode {lpn.LPN_MODE}, self-test {s.ok} ({s.why}), controller calls own {s.served}, stock's from {lpn.MIN_TOKENS} rows {s.stock}"


def _ovl():
    from bv_core import ovl
    s = ovl._S
    return f"on {s.ok} ({s.why}); jobs used {dict(s.used)}, inline {dict(s.inline)}, lost {dict(s.lost)}, pending {len(s.armed)} / {len(s.fired)}"


def _w4():
    from bv_moe import w4
    s = w4._S
    return f"on {w4.W4_ON} {w4.W4_MIN}..{w4.W4_MAX}, (tokens, K) equal {_count(s.verdict)}, calls own {s.served}, stock's {s.stock}"


def _mb():
    from bv_core import mb
    s = mb._S
    return f"on {s.ok} up to {mb.MB_MAX} rows ({s.why}); batches {s.batches}, sides served {s.used}"


def _a6():
    from bv_core import a6
    s = a6._S
    return f"on {s.ok} ({s.why}); controller calls {s.served}, message side inline {s.inline}; AN {s.an_ok} ({s.an_why}), {s.an} mixes with fused norms"


def _push():
    from bv_core import pushar
    s = pushar._S
    return f"on {s.ok} up to {pushar.PUSH_MAX} rows ({s.why}); reductions {s.served}"


def _f8s():
    from bv_moe import f8s
    s = f8s._S
    return f"on {s.ok} ({s.why}), {s.warps} warps, w13 calls {s.served}"


def _scf():
    from bv_core import scf
    s = scf._S
    return f"on {scf.SCF_ON} from {scf.SCF_MIN_ROWS} rows, widths {[(k[0], v) for k, v in s.ok.items()]}, calls own {s.served}, stock's {s.passed}"


def _scn():
    from bv_core import scn
    return scn.status()


def _arx():
    from bv_core import arx
    return arx.status()


def _axc():
    from bv_core import axc
    return axc.status()


def _dn1():
    from bv_core import dn1
    return dn1.status()


def _spi():
    from bv_core import spi
    return spi.status()


def _arn():
    from bv_core import arn
    s = arn._S
    return f"on {s.ok} ({s.why}); layouts taken {len(s.take)}, calls {s.served}, declined {s.declined}, by (band, sources, queries, addend) {s.by}"


def _ard():
    from bv_core import ard
    s = ard._S
    return f"on {s.ok} ({s.why}); layouts taken {len(s.take)}, calls {s.served}, declined {s.declined}, by (band, sources, queries, addend, controllers) {s.by}"


def _a3s():
    from bv_core import lpn
    return f"on {lpn._S3.ok} ({lpn._S3.why}); calls {lpn._S3.served}"


def _mdg2():
    from bv_moe import mdg2
    s = mdg2._S
    return f"on {s.ok} ({s.why}); recorded / served calls {s.served}"


def _rfu():
    from bv_moe import rfu
    s = rfu._S
    return f"on {s.ok} ({s.why}); recorded / served calls {s.served}"


def _n50(s):
    return f"on {s.ok} ({s.why}); recorded / served calls {s.served}"


def _rtk():
    from bv_moe import rtk
    return _n50(rtk._S)


def _mrt():
    from bv_moe import mrt
    return _n50(mrt._S)


def _spc3():
    from bv_moe import spc3
    return _n50(spc3._S)


def _blk():
    from bv_moe import blk
    return _n50(blk._S)


def _sci():
    from bv_core import sci
    return _n50(sci._S)


def _mdg3():
    from bv_moe import mdg3
    return _n50(mdg3._S)


def _sst():
    from bv_core import sst
    return _n50(sst._S)


def _pad():
    from bv_moe import csr
    return f"on {csr._S.pad_ok}; recorded calls {csr._S.padded}"


def _csr():
    from bv_moe import csr
    return _n50(csr._S)


def _mxb():
    from bv_moe import mxb
    return _n50(mxb._S)


def _rfp():
    from bv_moe import rfp
    return _n50(rfp._S) + f", tables {rfp._S.tables}"


def _vcut():
    from bv_moe import vcut
    return _n50(vcut._S) + f", modules {len(vcut._S.mods)}, worst {vcut._S.worst:.1e}, off {vcut._S.off[:2]}"


def _scb():
    from bv_moe import scb
    return _n50(scb._S) + f", verify {scb._S.verify}, prefill {scb._S.prefill}, {scb._S.bytes / 2 ** 30:.2f} GiB"


def _pre():
    from bv_core import pre
    return _n50(pre._S)


def _pkv():
    from bv_core import pkv
    return pkv.status()


def _rik():
    from bv_core import rik
    return _n50(rik._S) + f", handed back {rik._S.stock_calls}; GSF {rik._S.gsf} ({rik._S.gsf_why}) {rik._S.gsf_served}; NB {rik._S.nb} ({rik._S.nb_why}) {rik._S.nb_served}"


def _swb():
    from bv_moe import swb
    return _n50(swb._S)


def _gfa():
    from bv_core import gfa
    s = gfa._S
    return f"FT {s.ft} ({s.ft_why}) {s.ft_served}; MG {s.mg} ({s.mg_why}) {s.mg_served}"


def _lhp():
    from bv_core import lhp
    return _n50(lhp._S)


def _pg():
    from bv_dense import pg
    return _n50(pg._S)


def _kvf():
    from bv_core import kvf
    return _n50(kvf._S)


def _fsp():
    from bv_core import fsp
    return _n50(fsp._S)


def _fso():
    from bv_core import fso
    return _n50(fso._S)


def _mgc():
    from bv_core import mgc
    return _n50(mgc._S)


def _msn3():
    from bv_moe import msn
    return f"on {msn._S.ok3} ({msn._S.why3}); recorded / served GEMMs {msn._S.served3}"


def _msnl():
    from bv_moe import msn
    return f"on {msn._S.okl} ({msn._S.whyl}); recorded / served GEMMs {msn._S.servedl}"


def _wv():
    from bv_core import wv
    return _n50(wv._S)


def _mfr():
    from bv_moe import mfr
    return _n50(mfr._S)


def _msn():
    from bv_moe import msn
    s = msn._S
    return f"{s.ok} ({s.why}), {len(s.mods)} module(s), w13 {s.served}, w2 {s.w2} launches recorded{', off: ' + s.off[0] if s.off else ''}"


def _kv8():
    from bv_core import kv8
    return kv8.status()


def _v2c():
    from bv_core import v2c
    return _n50(v2c._S)


def _pipe():
    from bv_moe import pipe
    return pipe.status()


def _arf():
    from bv_core import arf
    return arf.status()


def _mgx():
    from bv_moe import mgx
    return mgx.status()


def _cmc():
    from bv_core import cmc
    return cmc.status()


def _frc():
    from bv_moe import frc
    return frc.status()


def _mx8():
    from bv_moe import mx8
    return mx8.status()


def _msn8():
    from bv_moe import msn8
    return msn8.status()


def _f8m():
    from bv_moe import f8m
    return f8m.status()


def _ctm():
    from bv_core import ctm
    return _n50(ctm._S)


def _ufc():
    from bv_dense import ufc
    return ufc.status()


def _opf():
    from bv_dense import opf
    return opf.status()


LEVERS = (("G7K", _g7k), ("PBC", _pbc), ("PRO4", _pro4), ("SCP", _scp), ("WS1", _ws1), ("LCF", _lcf), ("ZCA", _zca), ("EPR", _epr), ("MXC", _mxc), ("SPX", _spx), ("FNV-C", _fnv), ("MDEC", _mdec), ("DG2", _dg), ("LPN", _lpn), ("OVL", _ovl), ("ARX", _arx), ("AXC", _axc), ("DN1", _dn1), ("SPI", _spi), ("ARN", _arn), ("MDG2", _mdg2), ("RFU", _rfu), ("RTK", _rtk), ("MRT", _mrt), ("SPC3", _spc3), ("CTM", _ctm), ("SCI", _sci), ("SST", _sst), ("BLK", _blk), ("MDG3", _mdg3), ("CSR", _csr), ("PAD", _pad), ("MXB", _mxb), ("RFP", _rfp), ("VCUT", _vcut), ("SCB", _scb), ("PRE", _pre), ("PKV", _pkv), ("RIK", _rik), ("SWB", _swb), ("LHP", _lhp), ("PG", _pg), ("KV8", _kv8), ("MGC", _mgc), ("V2C", _v2c), ("WV", _wv), ("FSP", _fsp), ("FSO", _fso), ("KVF", _kvf), ("MFR", _mfr), ("MSN", _msn), ("MSN3", _msn3), ("MSNL", _msnl), ("MSN8", _msn8), ("F8M", _f8m), ("CMC", _cmc), ("FRC", _frc), ("MX8", _mx8), ("MGX", _mgx), ("AR1/MP1", _arf), ("PIPE", _pipe), ("FT/MG", _gfa), ("A3S", _a3s), ("ARD", _ard), ("SCF", _scf), ("SCN", _scn), ("F8S", _f8s), ("PUSHAR", _push), ("A6", _a6), ("MB", _mb), ("W4", _w4), ("CUT", _cut), ("UFC", _ufc), ("OPF", _opf))


def report(extra=()):
    for name, fn in (*LEVERS, *extra):
        try:
            line = fn()
        except Exception as e:
            line = f"? {type(e).__name__}: {str(e)[:80]}"
        print(f"[bv_status] {name}: {line}", flush=True)
    from bv_core import levlog
    levlog.report()
