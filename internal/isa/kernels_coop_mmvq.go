package isa

import "github.com/sasasin/sinference/internal/rdna4"

// MatVecCoopPushConst is the 64-byte kernarg block for Wave32 batched MMVQ kernels (T=1..16).
type MatVecCoopPushConst struct {
	WAddr    uint64  // off 0
	XAddr    uint64  // off 8  ([BatchT, Cols] F32)
	YAddr    uint64  // off 16 ([BatchT, Rows] F32)
	LutAddr  uint64  // off 24
	Lut2Addr uint64  // off 32
	Rows     uint32  // off 40
	Cols     uint32  // off 44
	Scale    float32 // off 48
	Accum    uint32  // off 52
	BatchT   uint32  // off 56 (1..16)
	Pad      uint32  // off 60
}

// MatVecQ6_K_CoopFP16V2Spec computes Y[0..BatchT-1, 0..Rows-1] = scale * (W_q6k @ X^T) for T=1..16
// using hand-scheduled pure-Go RDNA4 ISA with 128-bit coalesced software-pipelined Q6_K loads.
// Grid = (ceil(Rows/64), 1, 1), localX = 128 (4 waves x 16 rows/wave).
func MatVecQ6_K_CoopFP16V2Spec() rdna4.KernelSpec {
	return BuildMatVecQ6KCoopV2RawSpec(4, 16)
}

// MatVecQ6_K_CoopFP16V2_32RSpec is the high-occupancy 4-wave x 2-row/wave (8 rows/WG) variant
// for medium-row Q6_K matrices (rows <= 4096, e.g. QSA q_proj/o_proj).
// Grid = (ceil(Rows/8), 1, 1), localX = 128.
func MatVecQ6_K_CoopFP16V2_32RSpec() rdna4.KernelSpec {
	return BuildMatVecQ6KCoopV2RawSpec(4, 2)
}

// MatVecQ8_0_SoA_CoopFP16V3Spec computes Y[0..BatchT-1, 0..Rows-1] = scale * (W_q8_soa @ X^T) for T=1..16
// using hand-scheduled pure-Go RDNA4 ISA with 128-bit coalesced software-pipelined loads.
// Grid = (ceil(Rows/16), 1, 1), localX = 128.
func MatVecQ8_0_SoA_CoopFP16V3Spec() rdna4.KernelSpec {
	return BuildMatVecQ8SoACoopRawSpec("MatVecQ8SoA_CoopV3")
}

// MatVecQ8_0_SoA_CoopFP16V4Spec computes Y[0..BatchT-1, 0..Rows-1] = scale * (W_q8_soa @ X^T) for T=1..16
// using hand-scheduled pure-Go RDNA4 4-way Split-K FP16 WMMA with 128-bit software-pipelined loads.
// Requires cols % 256 == 0. Grid = (ceil(Rows/16), 1, 1), localX = 128.
func MatVecQ8_0_SoA_CoopFP16V4Spec() rdna4.KernelSpec {
	return BuildMatVecQ8SoACoopV4WMMARawSpec()
}
