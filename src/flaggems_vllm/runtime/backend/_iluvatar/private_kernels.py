# Copyright 2026 FlagOS Contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# FP64 implementation of _pack_logprobs_kernel for BI-V150 / COREX.

# Work around FP64 load and narrowing issues observed in the validated stack:
# load int64 bit patterns, perform integer-only RNE conversion, then bitcast
# the resulting bits to FP32. Preserve special-value semantics (NaN payloads
# are not guaranteed) and fill padding with -inf.
# Expose the factory through PRIVATE_KERNELS for backend registration.


import torch
import triton
import triton.language as tl

from flaggems_vllm import runtime
from flaggems_vllm.utils import has_triton_tle_attrs, libentry, libtuner

# FP32 -inf bits (0xFF800000) as signed int32, for Python checks only.
# Keep this in sync with the inline literal in JIT kernels.
NEG_INF_F32_BITS = -8388608

# Match the layout gate used by batch_shard.
_HAS_LAYOUT = runtime.device.vendor_name == "nvidia" and has_triton_tle_attrs(
    ("gpu.set_layout", "gpu.BlockEncoding", "gpu.SlicedEncoding")
)
if _HAS_LAYOUT:
    import triton.experimental.tle.language as tle


# Match batch_shard._request_tile.
@triton.jit
def _request_tile(
    BLOCK_ROWS: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    WARPS: tl.constexpr,
    USE_LAYOUT: tl.constexpr,
):
    rows = tl.arange(0, BLOCK_ROWS)
    cols = tl.arange(0, BLOCK_SIZE)
    if USE_LAYOUT:
        lane_cols: tl.constexpr = min(BLOCK_SIZE, 32)
        warp_cols: tl.constexpr = min(WARPS, max(1, BLOCK_SIZE // 32))
        layout: tl.constexpr = tle.gpu.BlockEncoding(
            [1, 1],
            [32 // lane_cols, lane_cols],
            [WARPS // warp_cols, warp_cols],
            [1, 0],
        )
        rows = tle.gpu.set_layout(rows, tle.gpu.SlicedEncoding(1, layout))
        cols = tle.gpu.set_layout(cols, tle.gpu.SlicedEncoding(0, layout))
    return rows, cols


# Keep pruning in sync with batch_shard; copy it to avoid an import cycle.
def _prune_request_tiles(configs, named_args, **kwargs):
    width = named_args.get("BLOCK_SIZE", kwargs.get("BLOCK_SIZE"))
    min_warps = min(4, max(1, width // 32))
    return [
        config
        for config in configs
        if config.num_warps >= min_warps
        and config.num_warps * 32 <= max(32, config.kwargs["BLOCK_ROWS"] * width)
        and (
            config.kwargs["BLOCK_ROWS"] == 1
            or config.kwargs["BLOCK_ROWS"] * width <= 8 * 32 * config.num_warps
        )
    ]


@libentry()
@libtuner(
    # Match the original tuning configs, key fields, and pruning rules.
    configs=runtime.get_tuned_config("pack_logprobs"),
    prune_configs_by={"early_config_prune": _prune_request_tiles},
    key=["NUM_REQS", "max_num_logits_per_req", "num_logprob_cols"],
    warmup=5,
    rep=30,
    use_cuda_graph=runtime.device.name == "cuda",
)
@triton.jit(
    do_not_specialize=[
        "max_num_logits_per_req",
        "num_logprob_cols",
        "num_src_cols",
        "send_ids_stride",
        "send_logprobs_stride",
        "src_ids_stride",
        "src_logprobs_stride",
    ]
)
def _pack_logprobs_kernel(
    send_ids_ptr,
    send_ids_stride,
    send_logprobs_ptr,
    send_logprobs_stride,
    src_ids_ptr,
    src_ids_stride,
    src_logprobs_ptr,
    src_logprobs_stride,
    selected_token_ranks_ptr,
    local_cu_num_logits_ptr,
    max_num_logits_per_req,
    num_logprob_cols,
    num_src_cols,
    BLOCK_SIZE: tl.constexpr,
    NUM_REQS,
    BLOCK_ROWS: tl.constexpr,
    WARPS: tl.constexpr,
    USE_LAYOUT: tl.constexpr,
    PACK_RANK: tl.constexpr = False,
):
    # Pack logprobs from an int64 view of FP64 data.

    # The view must preserve the 8-byte element width and element strides.


    if BLOCK_ROWS == 1:
        req_idx = tl.program_id(0)
        pos = tl.program_id(1)
        start = tl.load(local_cu_num_logits_ptr + req_idx)
        if pos < tl.load(local_cu_num_logits_ptr + req_idx + 1) - start:
            src = start + pos
            dst = req_idx * max_num_logits_per_req + pos
            _, cols = _request_tile(1, BLOCK_SIZE, WARPS, USE_LAYOUT)
            src_mask = cols < num_src_cols
            dst_mask = cols < num_logprob_cols
            ids = tl.load(
                src_ids_ptr + src * src_ids_stride + cols, mask=src_mask, other=0
            )
            raw = tl.load(
                src_logprobs_ptr + src * src_logprobs_stride + cols,
                mask=src_mask,
                other=0,
            )
            bits32 = _narrow_f64_bits(raw, src_mask)
            ids_row = send_ids_ptr + dst * send_ids_stride
            if PACK_RANK:
                rank = tl.load(selected_token_ranks_ptr + src)
                combined = tl.where(
                    cols == num_logprob_cols, rank.to(tl.int64), ids.to(tl.int64)
                )
                tl.store(ids_row + cols, combined, mask=cols <= num_logprob_cols)
            else:
                tl.store(ids_row + cols, ids.to(tl.int64), mask=dst_mask)
                rank = tl.load(selected_token_ranks_ptr + src)
                tl.store(ids_row + num_logprob_cols, rank.to(tl.int64))
            tl.store(
                send_logprobs_ptr + dst * send_logprobs_stride + cols,
                bits32.to(tl.float32, bitcast=True),
                mask=dst_mask,
            )
    else:
        req, cols = _request_tile(BLOCK_ROWS, BLOCK_SIZE, WARPS, USE_LAYOUT)
        req = tl.program_id(0) * BLOCK_ROWS + req
        pos = tl.program_id(1)
        start = tl.load(local_cu_num_logits_ptr + req, mask=req < NUM_REQS, other=0)
        end = tl.load(local_cu_num_logits_ptr + req + 1, mask=req < NUM_REQS, other=0)
        valid = (req < NUM_REQS) & (pos < end - start)
        src = start + pos
        dst = req * max_num_logits_per_req + pos
        src_mask = valid[:, None] & (cols[None, :] < num_src_cols)
        dst_mask = valid[:, None] & (cols[None, :] < num_logprob_cols)
        ids = tl.load(
            src_ids_ptr + src[:, None] * src_ids_stride + cols[None, :],
            mask=src_mask,
            other=0,
        )
        raw = tl.load(
            src_logprobs_ptr + src[:, None] * src_logprobs_stride + cols[None, :],
            mask=src_mask,
            other=0,
        )
        bits32 = _narrow_f64_bits(raw, src_mask)
        ids_row = send_ids_ptr + dst * send_ids_stride
        if PACK_RANK:
            rank = tl.load(selected_token_ranks_ptr + src, mask=valid, other=0)
            combined = tl.where(
                cols[None, :] == num_logprob_cols,
                rank[:, None].to(tl.int64),
                ids.to(tl.int64),
            )
            tl.store(
                ids_row[:, None] + cols[None, :],
                combined,
                mask=valid[:, None] & (cols[None, :] <= num_logprob_cols),
            )
        else:
            tl.store(ids_row[:, None] + cols[None, :], ids.to(tl.int64), mask=dst_mask)
            rank = tl.load(selected_token_ranks_ptr + src, mask=valid, other=0)
            tl.store(ids_row + num_logprob_cols, rank.to(tl.int64), mask=valid)
        tl.store(
            send_logprobs_ptr + dst[:, None] * send_logprobs_stride + cols[None, :],
            bits32.to(tl.float32, bitcast=True),
            mask=dst_mask,
        )


@triton.jit
def _narrow_f64_bits(raw, src_mask):
    # Convert int64-encoded FP64 to FP32 bits using integer-only RNE.

    # Preserve signed zeros and infinities; emit signed quiet NaNs without
    # preserving payloads. FP64 subnormals round to signed zero.
    # Use a 29-bit shift for the normal range and 926-e64 for subnormals.
    # Clamp shift counts to [29, 63]; tl.where evaluates both branches.
    # Handle rounding carry and overflow; fill masked lanes with FP32 -inf.
    sign32 = ((raw >> 63) & 1).to(tl.int32)  # Extract the sign bit.
    sign_bit = sign32 << 31
    e64 = (raw >> 52) & 0x7FF  # FP64 biased exponent.
    mant64 = raw & 0xFFFFFFFFFFFFF

    is_inf = (e64 == 0x7FF) & (mant64 == 0)
    is_nan = (e64 == 0x7FF) & (mant64 != 0)
    is_zero_or_sub = e64 == 0

    sig = mant64 | 0x10000000000000  # Restore the implicit leading bit.
    # Clamp shift counts; tl.where does not short-circuit.
    cnt = tl.where(
        e64 >= 897, 29, tl.minimum(tl.maximum(926 - e64, 30), 63)
    )
    q = sig >> cnt
    rem = sig - (q << cnt)
    one64 = tl.zeros_like(sig) + 1  # Use an int64 shift operand.
    half = one64 << (cnt - 1)
    round_up = (rem > half) | ((rem == half) & ((q & 1) == 1))
    qr = q + round_up.to(tl.int64)

    carry = qr >> 24
    qn = tl.where(carry != 0, qr >> 1, qr)  # Renormalize rounding carry.
    expf = e64 - 896 + carry  # Signed FP32 biased exponent.
    expc = tl.minimum(tl.maximum(expf, 0), 255)  # Clamp before packing the exponent.
    norm_bits = (
        (sign32 << 31)
        | (expc.to(tl.int32) << 23)
        | (qn.to(tl.int32) & 0x7FFFFF)
    )
    norm_bits = tl.where(expf >= 255, sign_bit | 0x7F800000, norm_bits)

    sub_bits = sign_bit | qr.to(tl.int32)  # 2**23 encodes the smallest FP32 normal.
    finite_bits = tl.where(e64 >= 897, norm_bits, sub_bits)
    finite_bits = tl.where(is_zero_or_sub, sign_bit, finite_bits)

    bits32 = tl.where(
        is_inf,
        sign_bit | 0x7F800000,
        tl.where(is_nan, sign_bit | 0x7FC00000, finite_bits),
    )
    neg_inf_bits = tl.zeros_like(bits32) - 8388608   # 0xFF800000
    return tl.where(src_mask, bits32, neg_inf_bits)


class _JitDispatch:
    """Dispatch jit_function[grid] calls without changing launch arguments."""

    __slots__ = ("_owner",)

    def __init__(self, owner):
        self._owner = owner

    def __getitem__(self, grid):
        def run(*args, **kwargs):
            new_args, new_kwargs, is_fp64 = self._owner.rewrite(args, kwargs)
            target = (
                self._owner.fp64_jit
                if is_fp64
                else self._owner.default.jit_function
            )
            return target[grid](*new_args, **new_kwargs)

        return run

    def __getattr__(self, name):
        return getattr(self._owner.fp64_jit, name)


class _PackLogprobsFp64Dispatch:
    # Dispatch FP64 inputs to the private kernel; delegate other dtypes.

    # Preserve kernel[grid], jit_function[grid], and tuning entry points.
    # Forward caller arguments without injecting launch configurations.
    #

    __slots__ = ("default", "fp64", "fp64_jit", "_names", "_index")

    def __init__(self, default):
        self.default = default
        self.fp64 = _pack_logprobs_kernel
        self.fp64_jit = _pack_logprobs_kernel.jit_function
        names = list(getattr(self.fp64, "arg_names", ()) or ())
        if "src_logprobs_ptr" not in names:
            raise RuntimeError(
                "Private _pack_logprobs_kernel signature is missing src_logprobs_ptr; "
                "refusing to dispatch without a known payload position"
            )
        self._names = names
        self._index = names.index("src_logprobs_ptr")

    def _locate(self, args, kwargs):
        """Locate the FP64 payload by name or position, or return None.

        Reject duplicate payload arguments and FP64 tensors in other slots.
        """
        name = "src_logprobs_ptr"
        index = self._index
        in_kwargs = name in kwargs
        in_positional = len(args) > index
        if in_kwargs and in_positional:
            raise TypeError(
                "_pack_logprobs_kernel: %r was provided both positionally and by keyword; "
                "cannot determine a unique payload" % name
            )
        for i, value in enumerate(args):
            if (
                isinstance(value, torch.Tensor)
                and value.dtype == torch.float64
                and not (in_positional and i == index)
            ):
                raise ValueError(
                    "_pack_logprobs_kernel: positional argument %d is a float64 tensor, "
                    "but the payload is expected at position %d (%r); refusing to guess" % (i, index, name)
                )
        for key, value in kwargs.items():
            if (
                key != name
                and isinstance(value, torch.Tensor)
                and value.dtype == torch.float64
            ):
                raise ValueError(
                    "_pack_logprobs_kernel: keyword argument %r is a float64 tensor, "
                    "but the payload parameter is %r; refusing to guess" % (key, name)
                )
        if in_kwargs:
            target = kwargs[name]
            where = name
        elif in_positional:
            target = args[index]
            where = index
        else:
            return None
        if not isinstance(target, torch.Tensor) or target.dtype != torch.float64:
            return None
        return where, target

    def rewrite(self, args, kwargs):
        """View FP64 payloads as int64 without changing element strides or offsets."""
        hit = self._locate(args, kwargs)
        if hit is None:
            return args, kwargs, False
        where, tensor = hit
        raw = tensor.view(torch.int64)
        if isinstance(where, str):
            new_kwargs = dict(kwargs)
            new_kwargs[where] = raw
            return args, new_kwargs, True
        new_args = list(args)
        new_args[where] = raw
        return tuple(new_args), kwargs, True

    def __getitem__(self, grid):
        def run(*args, **kwargs):
            new_args, new_kwargs, is_fp64 = self.rewrite(args, kwargs)
            if not is_fp64:
                return self.default[grid](*new_args, **new_kwargs)
            # Forward tuning and explicit JIT arguments unchanged.
            return self.fp64[grid](*new_args, **new_kwargs)

        return run

    @property
    def jit_function(self):
        return _JitDispatch(self)

    def __getattr__(self, name):
        return getattr(self.default, name)


def pack_logprobs_kernel_override(default):
    """Wrap the original kernel with the Iluvatar FP64 dispatcher."""
    return _PackLogprobsFp64Dispatch(default)


# Register only the reviewed target.
PRIVATE_KERNELS = {
    ("flaggems_vllm.ops.batch_shard", "_pack_logprobs_kernel"): (
        pack_logprobs_kernel_override
    ),
}
