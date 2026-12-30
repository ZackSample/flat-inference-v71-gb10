"""Flat Inference v7.1 mathematical reference & verification library."""

from flat_v71.sketch_pca import (
    V71SketchAndPages,
    build_whitened_sketch_and_pages,
)
from flat_v71.page_open import (
    MODE_FLAGS,
    PageOpenResult,
    compute_byte_budget,
    greedy_open_pages,
)
from flat_v71.pps_sampler import (
    PPSSampleResult,
    philox4x32_10_u64,
    quantize_priorities,
    systematic_pps_sample,
)
from flat_v71.h32_planes import (
    H32_MATRIX,
    H32PlaneCodec,
    fwht32,
    pack_h32_planes,
    unpack_h32_planes,
    pack_h32_q3,
    unpack_h32_q3,
    pack_signed_planes,
    unpack_signed_planes,
)
from flat_v71.reader import (
    FlatV71Index,
    FlatV71Output,
    build_v71_index,
    exact_attention,
    v71_attend,
)

__all__ = [
    "V71SketchAndPages",
    "build_whitened_sketch_and_pages",
    "MODE_FLAGS",
    "PageOpenResult",
    "compute_byte_budget",
    "greedy_open_pages",
    "PPSSampleResult",
    "philox4x32_10_u64",
    "quantize_priorities",
    "systematic_pps_sample",
    "H32_MATRIX",
    "H32PlaneCodec",
    "fwht32",
    "pack_h32_planes",
    "unpack_h32_planes",
    "pack_h32_q3",
    "unpack_h32_q3",
    "pack_signed_planes",
    "unpack_signed_planes",
    "FlatV71Index",
    "FlatV71Output",
    "build_v71_index",
    "exact_attention",
    "v71_attend",
]
