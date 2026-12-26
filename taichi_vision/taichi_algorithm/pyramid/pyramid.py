"""Image Pyramid - Taichi GPU"""

import numpy as np
import os

import os
import importlib

def _resolve_output(source, dst=None):
    """True when the result should stay resident (device-owned)."""
    from taichi.aot_engine import is_resident

    if dst is not None and is_resident(dst):
        return True
    if isinstance(source, dict):
        return any(is_resident(value) for value in source.values())
    if isinstance(source, (list, tuple)):
        return any(is_resident(value) for value in source)
    return is_resident(source)



TAICHI_AVAILABLE = False
ti = None
tm = None

if os.environ.get("AOT_MODE", "1") == "0":
    try:
        ti = importlib.import_module("taichi")
        tm = importlib.import_module("taichi.math")
        TAICHI_AVAILABLE = True
    except ImportError:
        pass

try:
    from .. import common
    from ..taichi_worker import ti_thread
except ImportError:
    pass

MIN_PYRAMID_SIZE = 32


def _graph_present(module, graph_name):
    """True when a loaded module actually exposes `graph_name`.

    TCM v3 artifacts are not ZIP containers and carry no `graphs.tcb` index, so
    `aot_graph_available()` cannot see their graphs.  Ask the loaded module
    instead; anything unexpected degrades to "absent" so callers fall back to a
    graph they know exists.
    """
    if module is None:
        return False
    rust = getattr(module, "_rust", None)
    lister = getattr(rust, "graph_names", None)
    try:
        if callable(lister):
            return str(graph_name) in set(lister())
    except (RuntimeError, OSError, TypeError, ValueError):
        return False
    return False

if TAICHI_AVAILABLE:
    class _AotKernelProvider:
        """Helper to switch between JIT and AOT kernels."""
        _kernels = {}

        @classmethod
        def get(cls, name, fallback):
            return cls._kernels.get(name, fallback)

        @classmethod
        def register(cls, name, kernel):
            cls._kernels[name] = kernel


    @ti.kernel
    def _downsample_2x_kernel(
        src: ti.types.ndarray(dtype=ti.f32, ndim=2),
        dst: ti.types.ndarray(dtype=ti.f32, ndim=2),
    ):
        """Standard 2x downsampling (Gaussian filter). AOT-compatible.
        Uses REFLECT_101 boundary to match OpenCV pyrDown.
        """
        h_src, w_src = src.shape[0], src.shape[1]
        h_dst, w_dst = dst.shape[0], dst.shape[1]
        # Gaussian weights [1, 4, 6, 4, 1] / 16
        weights = ti.static([1.0, 4.0, 6.0, 4.0, 1.0])
        total_weight = 256.0  # (1+4+6+4+1)^2

        for r, c in ti.ndrange(h_dst, w_dst):
            y_src = r * 2
            x_src = c * 2

            val = 0.0
            for j in ti.static(range(-2, 3)):
                for i in ti.static(range(-2, 3)):
                    # Use REFLECT_101 boundary to match OpenCV pyrDown
                    sy = common.reflect_idx(y_src + j, h_src)
                    sx = common.reflect_idx(x_src + i, w_src)
                    val += src[sy, sx] * weights[j + 2] * weights[i + 2]

            dst[r, c] = val / total_weight

    @ti.func
    def _gauss5_w(idx: int) -> ti.f32:
        """Binomial [1,4,6,4,1] weight for a kernel offset index 0..4."""
        w = 6.0
        if idx == 0 or idx == 4:
            w = 1.0
        elif idx == 1 or idx == 3:
            w = 4.0
        return w

    @ti.kernel
    def _downsample_2x_h_kernel(
        src: ti.types.ndarray(dtype=ti.f32, ndim=2),
        tmp: ti.types.ndarray(dtype=ti.f32, ndim=2),
    ):
        """Separable pass 1/2: horizontal 5-tap Gaussian, decimate x2.

        `tmp` holds the full-height intermediate at half width, so pass 2 reads
        the rows it expects. Output equals the fused 25-tap kernel bit-for-bit
        within float32 epsilon, using the same REFLECT_101 border.
        """
        w_src = src.shape[1]
        for r, c in ti.ndrange(tmp.shape[0], tmp.shape[1]):
            x_src = c * 2
            acc = 0.0
            for i in ti.static(range(-2, 3)):
                acc += src[r, common.reflect_idx(x_src + i, w_src)] * _gauss5_w(i + 2)
            tmp[r, c] = acc * 0.0625

    @ti.kernel
    def _downsample_2x_v_kernel(
        tmp: ti.types.ndarray(dtype=ti.f32, ndim=2),
        dst: ti.types.ndarray(dtype=ti.f32, ndim=2),
    ):
        """Separable pass 2/2: vertical 5-tap Gaussian, decimate x2."""
        h_tmp = tmp.shape[0]
        for r, c in ti.ndrange(dst.shape[0], dst.shape[1]):
            y_src = r * 2
            acc = 0.0
            for j in ti.static(range(-2, 3)):
                acc += tmp[common.reflect_idx(y_src + j, h_tmp), c] * _gauss5_w(j + 2)
            dst[r, c] = acc * 0.0625

    @ti.kernel
    def _downsample_2x_h_kernel_3ch(
        src: ti.types.ndarray(dtype=ti.f32, ndim=3),
        tmp: ti.types.ndarray(dtype=ti.f32, ndim=3),
    ):
        """Separable pass 1/2 for 3-channel color, decimate x2.

        One thread owns an output pixel and accumulates all three channels as a
        vec3 so the horizontal taps stay one vector load each. A per-channel
        index loop is measurably slower here than the fused 25-tap kernel.
        """
        w_src = src.shape[1]
        for r, c in ti.ndrange(tmp.shape[0], tmp.shape[1]):
            x_src = c * 2
            acc = tm.vec3(0.0)
            for i in ti.static(range(-2, 3)):
                sx = common.reflect_idx(x_src + i, w_src)
                acc += (
                    tm.vec3(src[r, sx, 0], src[r, sx, 1], src[r, sx, 2])
                    * _gauss5_w(i + 2)
                )
            tmp[r, c, 0] = acc[0] * 0.0625
            tmp[r, c, 1] = acc[1] * 0.0625
            tmp[r, c, 2] = acc[2] * 0.0625

    @ti.kernel
    def _downsample_2x_v_kernel_3ch(
        tmp: ti.types.ndarray(dtype=ti.f32, ndim=3),
        dst: ti.types.ndarray(dtype=ti.f32, ndim=3),
    ):
        """Separable pass 2/2 for 3-channel color, decimate x2."""
        h_tmp = tmp.shape[0]
        for r, c in ti.ndrange(dst.shape[0], dst.shape[1]):
            y_src = r * 2
            acc = tm.vec3(0.0)
            for j in ti.static(range(-2, 3)):
                sy = common.reflect_idx(y_src + j, h_tmp)
                acc += (
                    tm.vec3(tmp[sy, c, 0], tmp[sy, c, 1], tmp[sy, c, 2])
                    * _gauss5_w(j + 2)
                )
            dst[r, c, 0] = acc[0] * 0.0625
            dst[r, c, 1] = acc[1] * 0.0625
            dst[r, c, 2] = acc[2] * 0.0625

    @ti.kernel
    def _downsample_2x_kernel_3ch(
        src: ti.types.ndarray(dtype=ti.f32, ndim=3),
        dst: ti.types.ndarray(dtype=ti.f32, ndim=3),
    ):
        """Standard 2x downsampling (Gaussian filter) for 3-channel color images.
        Uses REFLECT_101 boundary to match OpenCV pyrDown.
        """
        h_src, w_src = src.shape[0], src.shape[1]
        h_dst, w_dst = dst.shape[0], dst.shape[1]
        weights = ti.static([1.0, 4.0, 6.0, 4.0, 1.0])
        total_weight = 256.0

        for r, c in ti.ndrange(h_dst, w_dst):
            y_src = r * 2
            x_src = c * 2

            val = tm.vec3(0.0)
            for j in ti.static(range(-2, 3)):
                for i in ti.static(range(-2, 3)):
                    # Use REFLECT_101 boundary to match OpenCV pyrDown
                    sy = common.reflect_idx(y_src + j, h_src)
                    sx = common.reflect_idx(x_src + i, w_src)
                    w = weights[j + 2] * weights[i + 2]
                    val += tm.vec3(src[sy, sx, 0], src[sy, sx, 1], src[sy, sx, 2]) * w

            res = val / total_weight
            dst[r, c, 0] = res[0]
            dst[r, c, 1] = res[1]
            dst[r, c, 2] = res[2]

    @ti.kernel
    def _downsample_2x_offset_kernel(
        src: ti.types.ndarray(dtype=ti.f32, ndim=2),
        dst: ti.types.ndarray(dtype=ti.f32, ndim=2),
        offset_y: int, offset_x: int,
    ):
        weights = ti.static([1.0, 4.0, 6.0, 4.0, 1.0])
        for r, c in ti.ndrange(dst.shape[0], dst.shape[1]):
            sy0, sx0 = (r + offset_y) * 2, (c + offset_x) * 2
            val = 0.0
            for j in ti.static(range(-2, 3)):
                for i in ti.static(range(-2, 3)):
                    sy = common.reflect_idx(sy0 + j, src.shape[0])
                    sx = common.reflect_idx(sx0 + i, src.shape[1])
                    val += src[sy, sx] * weights[j + 2] * weights[i + 2]
            dst[r, c] = val / 256.0

    @ti.kernel
    def _downsample_2x_offset_kernel_3ch(
        src: ti.types.ndarray(dtype=ti.f32, ndim=3),
        dst: ti.types.ndarray(dtype=ti.f32, ndim=3),
        offset_y: int, offset_x: int,
    ):
        weights = ti.static([1.0, 4.0, 6.0, 4.0, 1.0])
        for r, c, ch in ti.ndrange(dst.shape[0], dst.shape[1], 3):
            sy0, sx0 = (r + offset_y) * 2, (c + offset_x) * 2
            val = 0.0
            for j in ti.static(range(-2, 3)):
                for i in ti.static(range(-2, 3)):
                    sy = common.reflect_idx(sy0 + j, src.shape[0])
                    sx = common.reflect_idx(sx0 + i, src.shape[1])
                    val += src[sy, sx, ch] * weights[j + 2] * weights[i + 2]
            dst[r, c, ch] = val / 256.0

    @ti.kernel
    def _upsample_flow_kernel(
        src: ti.types.ndarray(dtype=ti.f32, ndim=3),
        dst: ti.types.ndarray(dtype=ti.f32, ndim=3),
        scale: ti.f32,
    ):
        """Bicubic upsampling for flow fields. AOT-compatible.

        Both flow channels share the same source coordinates, so the Hermite
        weights are built once per pixel and reused across channels.  The
        previous version called ``common.bicubic_at_channel`` per channel,
        which rebuilt those weights twice and duplicated every coordinate
        computation.  Scalar accumulators are kept deliberately: on the CPU
        backend a ``ti.Vector`` accumulator measurably regressed this kernel
        (47 ms vs 35 ms at 256->512), so the win comes from removing the
        duplicated work, not from vectorizing the sums.
        """
        h_src, w_src = src.shape[0], src.shape[1]
        h_dst, w_dst = dst.shape[0], dst.shape[1]
        rat_x = float(w_src) / float(w_dst)
        rat_y = float(h_src) / float(h_dst)
        for r, c in ti.ndrange(h_dst, w_dst):
            # Coordinates in source domain
            v = float(c) * rat_x
            u = float(r) * rat_y

            ix = int(ti.floor(v))
            iy = int(ti.floor(u))
            wx = common.cubic_hermite_weights(v - float(ix))
            wy = common.cubic_hermite_weights(u - float(iy))

            acc0 = 0.0
            acc1 = 0.0
            for j in ti.static(range(4)):
                row_iy = common.reflect_idx(iy - 1 + j, h_src)
                row0 = 0.0
                row1 = 0.0
                for i in ti.static(range(4)):
                    col = common.reflect_idx(ix - 1 + i, w_src)
                    wxi = wx[i]
                    row0 += src[row_iy, col, 0] * wxi
                    row1 += src[row_iy, col, 1] * wxi
                wyj = wy[j]
                acc0 += row0 * wyj
                acc1 += row1 * wyj

            dst[r, c, 0] = acc0 * scale
            dst[r, c, 1] = acc1 * scale





@ti_thread
def build_image_pyramid(
    image: np.ndarray, n_levels: int = 4, min_size: int = MIN_PYRAMID_SIZE
) -> list:
    """CPU interface: Build image pyramid and return list of NumPy arrays."""
    if os.environ.get("AOT_MODE", "1") == "1":
        from taichi.aot_engine import get_engine
        from taichi.aot_engine import TaichiGPUBuffer
        engine = get_engine()
        is_gpu = isinstance(image, TaichiGPUBuffer)
        img_gpu = image if is_gpu else engine.upload(image)
        pyr_gpu = build_image_pyramid_gpu(img_gpu, n_levels=n_levels, min_size=min_size)
        res = [lvl.to_numpy() for lvl in pyr_gpu]
        for lvl in pyr_gpu[1:]:
            lvl.release()
        if not is_gpu:
            img_gpu.release()
        return res

    if not TAICHI_AVAILABLE:
        raise ImportError("Taichi not available")

    # Upload once using common
    image_gpu, _ = common.ensure_taichi_field(image, dtype=ti.f32)

    # Build on GPU
    pyramid_gpu = build_image_pyramid_gpu(image_gpu, n_levels, min_size)

    # Download all (for backward compatibility)
    return [level.to_numpy() for level in pyramid_gpu]


@ti_thread
def build_image_pyramid_gpu(
    image_gpu,
    n_levels: int = 4,
    min_size: int = MIN_PYRAMID_SIZE,
    downscale_factor: float = 2.0,
    buffer_provider="pool",
    session=None,
    buffer_tag_prefix=None,
) -> list:
    """
    GPU native interface: Build image pyramid with dynamic downsampling.

    Args:
        image_gpu: Source image ti.ndarray.
        n_levels: Total number of levels (including full res).
        min_size: Minimum width or height to stop downsampling.
        downscale_factor: Scale factor between levels (e.g., 2, 4, 1.5).
            - Powers of 2: Uses high-quality cascaded 5x5 Gaussian downsampling.
            - Others: Uses Bilinear interpolation.
        buffer_provider: "pool" or "new".
    """
    if os.environ.get("AOT_MODE", "1") == "1":
        # ``taichi_aot.image_pyramid`` exposes the deepest level for its
        # single-output API.  Optical-flow callers need every resident level,
        # so dispatch the same native pyramid TCM graph while retaining L0,
        # L1, ... as owned GPU buffers.
        from taichi.aot_engine import get_engine
        from taichi_vision.taichi_algorithm.aot_api import (
            aot_graph_available,
            _resolve_pyramid_graph_module,
            _run_auto_graph_sequence,
        )

        engine = get_engine()
        pyramid = [image_gpu]
        is_3d = len(image_gpu.shape) == 3
        graph = "downsample_2x_3ch_f32" if is_3d else "downsample_2x_f32"
        pyramid_module, module_key = _resolve_pyramid_graph_module(graph)

        # The separable 5+5 graph reads 10 taps per output instead of 25 with the
        # same REFLECT_101 border and the same binomial weights, so it matches the
        # fused kernel within float32 epsilon.  Fall back to the fused graph when
        # the installed artifact predates it, or when the caller asked for the
        # OFB bundle (whose graphs are compiled from the fused kernel).
        separable_graph = (
            "downsample_2x_sep_3ch_f32" if is_3d else "downsample_2x_sep_f32"
        )
        use_separable = (
            os.environ.get("PIXEL_REFINE_PYRAMID_SEPARABLE", "1") != "0"
            and module_key == "pyramid"
            and _graph_present(pyramid_module, separable_graph)
        )
        dispatch_graph = separable_graph if use_separable else graph

        vector_dim = int(image_gpu.shape[2]) if is_3d else 1
        dispatches = []

        for level_index in range(max(0, int(n_levels) - 1)):
            prev = pyramid[-1]
            h_prev, w_prev = prev.shape[:2]
            h_next, w_next = h_prev // 2, w_prev // 2
            if h_next < min_size or w_next < min_size:
                break

            dst_shape = (
                (h_next, w_next, vector_dim) if is_3d else (h_next, w_next)
            )
            if session is not None:
                buffer_tag = (
                    f"{buffer_tag_prefix}:level:{level_index + 1}"
                    if buffer_tag_prefix is not None
                    else None
                )
                dst = session.view(
                    dst_shape,
                    dtype=prev.dtype,
                    is_vector=is_3d,
                    vector_dim=vector_dim,
                    tag=buffer_tag,
                )
            else:
                dst = engine.allocate(
                    dst_shape,
                    dtype=prev.dtype,
                    is_vector=is_3d,
                    vector_dim=vector_dim,
                )
            prev_view = (
                prev.view_as_vector(False)
                if is_3d and getattr(prev, "is_vector", False)
                else prev
            )
            dst_view = (
                dst.view_as_vector(False)
                if is_3d and getattr(dst, "is_vector", False)
                else dst
            )
            if use_separable:
                # Full-height intermediate at half width: pass 1 decimates x only,
                # so pass 2 still finds every row it needs.
                tmp_shape = (
                    (h_prev, w_next, vector_dim) if is_3d else (h_prev, w_next)
                )
                tmp = engine.allocate(
                    tmp_shape,
                    dtype=prev.dtype,
                    is_vector=is_3d,
                    vector_dim=vector_dim,
                )
                tmp_view = (
                    tmp.view_as_vector(False)
                    if is_3d and getattr(tmp, "is_vector", False)
                    else tmp
                )
            else:
                tmp, tmp_view = None, None
            dispatches.append((prev_view, dst_view, tmp_view, tmp))
            pyramid.append(dst)

        if dispatches:
            # The separable pass-1 buffers are scratch: every exit path below
            # drops them so a 4-level pyramid never keeps three full-height
            # intermediates resident.
            scratch = [tmp for _s, _d, _tv, tmp in dispatches if tmp is not None]

            def _release_scratch():
                if scratch:
                    engine.sync()
                    for tmp in scratch:
                        tmp.release()
                    scratch.clear()

            # OFB contains fixed-length native chain graphs for the common
            # 3- and 4-level pyramids.  Submit the whole chain directly when
            # available; unlike the generic recorder this creates no
            # per-call graph and preserves the exact dispatch ordering.
            chain_graph = None
            # CUDA benefits materially from a precompiled chain because the
            # driver launch/recorder overhead is visible on small pyramid
            # levels.  Vulkan/OpenGL/CPU measurements show that their direct
            # dispatch path is already cheaper than a multi-argument chain,
            # so keep those backends on the normal per-level submission.
            use_chain = str(getattr(engine, "arch", "")).lower() == "cuda"
            if use_chain and module_key == "ofb" and len(dispatches) in (2, 3):
                suffix = "3ch_f32" if is_3d else "f32"
                candidate = f"pyramid_chain_{len(dispatches)}_{suffix}"
                if aot_graph_available("ofb", candidate):
                    chain_graph = candidate

            if chain_graph is not None:
                chain_kwargs = {"src": dispatches[0][0]}
                for level_index in range(1, len(dispatches)):
                    intermediate = dispatches[level_index - 1][1]
                    # The chain graph exposes separate producer/consumer
                    # arguments for each intermediate to avoid compile-time
                    # shape unification.  Both names intentionally bind to
                    # the same resident buffer.
                    chain_kwargs[f"level_{level_index}_out"] = intermediate
                    chain_kwargs[f"level_{level_index}_in"] = intermediate
                chain_kwargs["dst"] = dispatches[-1][1]
                pyramid_module.run(chain_graph, **chain_kwargs)
                _release_scratch()
                return pyramid

            def _dispatch_one(src_view, dst, tmp_view):
                if tmp_view is not None:
                    pyramid_module.run(
                        dispatch_graph, src=src_view, tmp=tmp_view, dst=dst
                    )
                else:
                    pyramid_module.run(dispatch_graph, src=src_view, dst=dst)

            def _dispatch_pyramid_levels():
                for src_view, dst, tmp_view, _tmp in dispatches:
                    _dispatch_one(src_view, dst, tmp_view)

            if module_key == "ofb" and not use_chain:
                for src_view, dst, tmp_view, _tmp in dispatches:
                    _dispatch_one(src_view, dst, tmp_view)
                _release_scratch()
                return pyramid

            # All graphs live in the same bundle when available.  The
            # automatic recorder keeps the ordered sequence device-resident,
            # reducing Python/bridge launches while retaining a direct
            # same-backend fallback when the driver or memory governor rejects
            # recording.  ``shape_policy=transform`` is required because each
            # level intentionally changes dimensions.
            _run_auto_graph_sequence(
                (graph,) * len(dispatches),
                tuple(int(value) for value in image_gpu.shape),
                _dispatch_pyramid_levels,
                operation="ofb_pyramid" if module_key == "ofb" else "image_pyramid",
                source=f"{module_key}_pyramid_levels",
                resident_multiplier=2,
                reads=("pyramid_input",),
                writes=("pyramid_levels",),
                metadata={
                    "sequence_kind": "deterministic_local_prefix",
                    "hazard_policy": "ordered",
                    "shape_policy": "transform",
                    "allow_shape_change": True,
                },
                module_keys=(module_key,) * len(dispatches),
                retain_buffers=tuple(pyramid),
            )

        # The separable pass-1 buffers are scratch: drop them once every level
        # has been submitted so a 4-level pyramid does not keep three
        # full-height intermediates resident.  A single-level pyramid has no
        # dispatches, so the scratch release must be guarded: building it
        # unconditionally referenced a helper that only exists inside the
        # dispatch branch and raised UnboundLocalError.
        if dispatches:
            _release_scratch()

        return pyramid

    if not TAICHI_AVAILABLE:
        raise ImportError("Taichi not available")

    pyramid = [image_gpu]

    # Check if downscale_factor is a power of 2
    is_power_of_2 = False
    steps_per_level = 0
    if downscale_factor > 0:
        log2_val = np.log2(downscale_factor)
        if np.isclose(log2_val, np.round(log2_val)):
            is_power_of_2 = True
            steps_per_level = int(np.round(log2_val))

    for _ in range(n_levels - 1):
        prev = pyramid[-1]
        h_src_prev, w_src_prev = prev.shape

        # Calculate target size
        h_dst_curr = int(np.round(h_src_prev / downscale_factor))
        w_dst_curr = int(np.round(w_src_prev / downscale_factor))

        if h_dst_curr < min_size or w_dst_curr < min_size:
            break

        if is_power_of_2 and steps_per_level > 0:
            # High-quality Gaussian cascaded downsampling
            current_lvl_input = prev
            h_s_curr, w_s_curr = h_src_prev, w_src_prev
            for step in range(steps_per_level):
                h_d_step, w_d_step = h_s_curr // 2, w_s_curr // 2

                # Should not reach here if h_dst/w_dst check above is correct,
                # but adding safety for internal steps
                if h_d_step < 1 or w_d_step < 1:
                    break

                dst = common.get_temp_buffer(
                    (h_d_step, w_d_step), ti.f32, buffer_provider
                )
                # Full-height intermediate at half width: the horizontal pass
                # decimates x only, so the vertical pass still sees every row.
                tmp = common.get_temp_buffer(
                    (h_s_curr, w_d_step), ti.f32, buffer_provider
                )
                _AotKernelProvider.get(
                    "_downsample_2x_h_kernel", _downsample_2x_h_kernel
                )(current_lvl_input, tmp)
                _AotKernelProvider.get(
                    "_downsample_2x_v_kernel", _downsample_2x_v_kernel
                )(tmp, dst)
                common.release_temp_buffer(tmp)

                if step < steps_per_level - 1:
                    if current_lvl_input is not prev:
                        common.release_temp_buffer(current_lvl_input)
                    current_lvl_input = dst
                    h_s_curr, w_s_curr = h_d_step, w_d_step
                else:
                    pyramid.append(dst)
                    if current_lvl_input is not prev:
                        common.release_temp_buffer(current_lvl_input)
        else:
            # Fallback to Bilinear Resize for arbitrary scales
            from ..interpolation.bilinear_interpolation import bilinear_resize

            dst = bilinear_resize(
                prev, h_dst_curr, w_dst_curr, buffer_provider=buffer_provider
            )
            pyramid.append(dst)

    return pyramid


@ti_thread
def build_image_pyramid_gpu_4x(
    image_gpu,
    n_levels: int = 4,
    min_size: int = MIN_PYRAMID_SIZE,
    buffer_provider="pool",
) -> list:
    """
    Backward compatibility wrapper for 4x downsampling pyramid.
    """
    return build_image_pyramid_gpu(
        image_gpu,
        n_levels,
        min_size,
        downscale_factor=4,
        buffer_provider=buffer_provider,
    )


@ti_thread
def upsample_flow(
    flow,
    target_h: int,
    target_w: int,
    scale: float = 2.0,
    buffer_provider="pool",
    
    dst=None,
    session=None,
) -> np.ndarray:
    """Upsample flow using NumPy or GPU buffer with zero-allocation pooling."""
    _resident_output = _resolve_output(flow, dst=dst)
    if os.environ.get("AOT_MODE", "1") == "1":
        from taichi.aot_engine import get_engine
        from taichi.aot_engine import TaichiGPUBuffer
        engine = get_engine()
        if session is not None:
            src_gpu = session.view(flow)
            if dst is not None and isinstance(dst, TaichiGPUBuffer):
                dst_gpu = dst
            else:
                dst_gpu = session.view((target_h, target_w, 2), dtype=np.float32)
            upsample_flow_gpu(src_gpu, dst_gpu, scale)
            return dst_gpu
        is_gpu = isinstance(flow, TaichiGPUBuffer)
        src_gpu = flow if is_gpu else engine.upload(flow)
        if dst is not None and isinstance(dst, TaichiGPUBuffer):
            dst_gpu = dst
        else:
            dst_gpu = engine.allocate((target_h, target_w, 2), dtype=np.float32)
        upsample_flow_gpu(src_gpu, dst_gpu, scale)
        if not is_gpu:
            src_gpu.release()
        if _resident_output:
            return dst_gpu
        else:
            res = dst_gpu.to_numpy()
            if dst is not None and not isinstance(dst, TaichiGPUBuffer):
                dst[...] = res
                dst_gpu.release()
                return dst
            dst_gpu.release()
            return res

    if not TAICHI_AVAILABLE:
        raise ImportError("Taichi not available")

    src_gpu, src_is_temp = common.ensure_taichi_field(
        flow, dtype=ti.f32, buffer_provider=buffer_provider
    )
    dst_gpu = common.get_temp_buffer((target_h, target_w, 2), ti.f32, buffer_provider)
    upsample_flow_gpu(src_gpu, dst_gpu, scale)

    res = dst_gpu.to_numpy()

    if src_is_temp:
        common.release_temp_buffer(src_gpu)
    common.release_temp_buffer(dst_gpu)

    return res


@ti_thread
def upsample_flow_gpu(
    src_gpu,
    dst_gpu,
    scale: float | tuple[float, float] = 2.0,
):
    """GPU native interface: Upsample flow from one ti.ndarray to another."""
    if os.environ.get("AOT_MODE", "1") == "1":
        from taichi_vision.taichi_algorithm import aot_api as taichi_aot
        pyramid_mod = taichi_aot._mod("pyramid")
        if isinstance(scale, (tuple, list)):
            sx = scale[0]
        else:
            sx = scale
        src_v = src_gpu.view_as_vector(False) if getattr(src_gpu, "is_vector", False) else src_gpu
        dst_v = dst_gpu.view_as_vector(False) if getattr(dst_gpu, "is_vector", False) else dst_gpu
        pyramid_mod.run("upsample_flow_f32", src=src_v, dst=dst_v, scale=float(sx))
        return

    if not TAICHI_AVAILABLE:
        raise ImportError("Taichi not available")

    h_src, w_src = src_gpu.shape[:2]
    h_dst, w_dst = dst_gpu.shape[:2]

    if isinstance(scale, (tuple, list)):
        sx, sy = scale
    else:
        sx, sy = scale, scale

    _upsample_flow_kernel(
        src_gpu, dst_gpu,
        float(sx),
    )
