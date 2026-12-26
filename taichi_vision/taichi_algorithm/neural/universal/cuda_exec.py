"""CUDA graph executor: one Python call replays the whole neural graph in Rust.

Adaptation of vk_exec.py for the CUDA AOT path. The Python runtime stays the
lowering oracle: on the first call of an input signature it runs the normal
Python path once while recording every module.run kernel call, buffer
allocation and one-time upload. That recording becomes a static execution plan
handed to the Rust CudaGraphExecutor (aot_cuda.rs). Later calls of the same
signature call the executor once: Rust uploads the inputs, launches every
kernel on the recorded resident device buffers, and copies outputs back.

Only pure device graphs replay. Anything that reads device data back to the
host mid-run (NonZero lengths, dynamic-conv status, borrowed outputs, ...)
yields no plan and the caller keeps using the Python path unchanged.
"""

from __future__ import annotations

import os
import struct
from typing import Any, Dict, List, Optional, Tuple

import numpy as np


def _profile_on() -> bool:
    return bool(
        os.environ.get("PIXEL_REFINE_CUDA_PROFILE")
        or os.environ.get("PIXEL_REFINE_CUDA_EXEC_PROFILE")
    )


def _encode_scalar(value: Any) -> Tuple[int, int]:
    """Match the Rust write_scalar rules: int -> i32 (or i64 if wide), float -> f32."""
    if isinstance(value, (bool, int, np.integer)):
        v = int(value)
        if -(2 ** 31) <= v < 2 ** 31:
            return (0, v)
        return (1, v)
    return (2, struct.unpack("<i", struct.pack("<f", float(value)))[0])


def _buffer_meta(buf):
    """Return (nbytes, itemsize, shape) for a CUDA session buffer, or None.

    CUDA uploads/allocation return GraphBuffer views whose ``_device_array`` is
    a Rust ``DeviceArray`` (nbytes/itemsize/shape), the same metadata surface
    the Vulkan path uses. If a build hands back the DeviceArray itself (or any
    wrapper exposing those three attributes directly), read them from the
    buffer instead of rejecting the graph.
    """
    dev = getattr(buf, "_device_array", None)
    if dev is None:
        dev = buf
    try:
        return (int(dev.nbytes), int(dev.itemsize), tuple(int(d) for d in dev.shape))
    except AttributeError:
        return None


class _Capture:
    """Instrument one reference run and turn it into a replayable plan."""

    def __init__(self, session: Any) -> None:
        self.session = session
        self.input_names = list(session.plan.input_names)
        self.buffers: List[Tuple[int, int, Tuple[int, ...]]] = []
        self.obj_to_idx: Dict[int, int] = {}
        self.keep: List[Any] = []
        self.initial: List[Tuple[int, bytes]] = []
        self.ops: List[Tuple[str, List[int], List[Tuple[int, int]]]] = []
        self.inputs: Dict[str, int] = {}
        self.tainted = False
        self.unproven = False
        self._orig: Dict[str, Any] = {}
        self._contract_cache: Dict[str, Optional[Tuple[str, Tuple[str, ...]]]] = {}
        self._meta = None

    # -- buffer bookkeeping ------------------------------------------------
    def _register(self, buf, initial_bytes=None, is_input=False, name=None, known=True):
        key = id(buf)
        idx = self.obj_to_idx.get(key)
        if idx is None:
            meta = _buffer_meta(buf)
            if meta is None:
                self.tainted = True
                return -1
            self.keep.append(buf)
            idx = len(self.buffers)
            self.buffers.append(meta)
            self.obj_to_idx[key] = idx
            if initial_bytes is not None:
                self.initial.append((idx, initial_bytes))
            if not known and initial_bytes is None:
                self.unproven = True
        if is_input and name is not None:
            self.inputs[name] = idx
        return idx

    def _contract(self, graph_name: str):
        if graph_name in self._contract_cache:
            return self._contract_cache[graph_name]
        result = None
        try:
            if self._meta is None:
                from taichi import taichi_python as tp

                self._meta = tp.load_tcm(
                    str(self.session.pool_path), arch="cuda", prewarm=False
                )
            nodes = self._meta.graph_nodes(graph_name)
            if len(nodes) == 1:
                node = nodes[0]
                args = node.get("args") or ()
                names = tuple(str(a[0]) for a in args)
                result = (str(node.get("kernel")), names)
        except Exception:
            result = None
        self._contract_cache[graph_name] = result
        return result

    def _run(self, name, **kwargs):
        orig = self._orig["module_run"]
        contract = self._contract(name)
        if contract is None:
            self.tainted = True
            return orig(name, **kwargs)
        kernel, names = contract
        if set(kwargs) != set(names):
            self.tainted = True
            return orig(name, **kwargs)
        arrays: List[int] = []
        scalars: List[Tuple[int, int]] = []
        dummy = getattr(self.session, "dummy", None)
        for key in names:
            value = kwargs[key]
            if isinstance(value, (bool, int, float, np.integer, np.floating)):
                scalars.append(_encode_scalar(value))
                continue
            if value is dummy and id(value) not in self.obj_to_idx:
                self._register(value, known=True)
                dummy_idx = self.obj_to_idx.get(id(value))
                if dummy_idx is not None and dummy_idx >= 0:
                    self.initial.append(
                        (dummy_idx, b"\x00" * self.buffers[dummy_idx][0])
                    )
            idx = self.obj_to_idx.get(id(value))
            if idx is None:
                idx = self._register(value, known=False)
                if idx < 0:
                    return orig(name, **kwargs)
            arrays.append(idx)
        self.ops.append((kernel, arrays, scalars))
        return orig(name, **kwargs)

    def _upload(self, name, array, readonly: bool = False):
        result = self._orig["upload"](name, array, readonly=readonly)
        arr = np.ascontiguousarray(array)
        if name in self.input_names:
            self._register(result, is_input=True, name=name)
        else:
            self._register(result, initial_bytes=arr.tobytes(), known=True)
        return result

    def _alloc_slot(self, name, shape, dtype, ctx, *, borrowed: bool = False):
        result = self._orig["alloc_slot"](name, shape, dtype, ctx, borrowed=borrowed)
        self._register(result, known=True)
        return result

    def _sync(self):
        self.tainted = True
        return self._orig["sync"]()

    def _nonzero(self, name):
        self.tainted = True
        return self._orig["nonzero"](name)

    # -- install / uninstall ----------------------------------------------
    def install(self) -> None:
        s = self.session
        self._orig = {
            "module_run": s.module.run,
            "upload": s.upload,
            "alloc_slot": s.alloc_slot,
            "sync": s._sync_if_device,
            "nonzero": s.nonzero_length,
        }
        s.module.run = self._run
        s.upload = self._upload
        s.alloc_slot = self._alloc_slot
        s._sync_if_device = self._sync
        s.nonzero_length = self._nonzero

    def uninstall(self) -> None:
        s = self.session
        if "module_run" not in self._orig:
            return
        s.module.run = self._orig["module_run"]
        s.upload = self._orig["upload"]
        s.alloc_slot = self._orig["alloc_slot"]
        s._sync_if_device = self._orig["sync"]
        s.nonzero_length = self._orig["nonzero"]

    # -- plan -------------------------------------------------------------
    def finish(self, session, requested, results):
        if self.tainted or self.unproven:
            if _profile_on():
                print(
                    "[cuda_exec] plan rejected: tainted=%s unproven=%s"
                    % (self.tainted, self.unproven)
                )
            return None
        if getattr(session, "_nz", None):
            return None
        plan = session.plan
        if not self.ops or len(results) != len(requested):
            return None
        outputs = []
        out_shapes = []
        out_dtypes = []
        for name, arr in zip(requested, results):
            if not isinstance(arr, np.ndarray) or arr.dtype != np.float32:
                return None
            buf = session.buffers.get(name)
            if buf is None:
                return None
            idx = self.obj_to_idx.get(id(buf))
            if idx is None:
                return None
            numel = int(arr.size)
            if self.buffers[idx][0] != numel * 4:
                return None
            outputs.append((idx, numel))
            out_shapes.append(tuple(int(d) for d in arr.shape))
            out_dtypes.append(arr.dtype.str)
        inp_idx = []
        for name in plan.input_names:
            if name not in self.inputs:
                return None
            inp_idx.append(self.inputs[name])
        return {
            "buffers": self.buffers,
            "initial": self.initial,
            "inputs": inp_idx,
            "ops": self.ops,
            "outputs": outputs,
            "output_shapes": out_shapes,
            "output_dtypes": out_dtypes,
            "n_ops": len(self.ops),
            "n_buffers": len(self.buffers),
        }


class _CudaRunner:
    """Owns one Rust CudaGraphExecutor for one input signature."""

    def __init__(self, session, data):
        from taichi import taichi_python as tp

        self._native = tp.CudaGraphExecutor(
            str(session.pool_path),
            data["buffers"],
            data["initial"],
            data["inputs"],
            data["ops"],
            data["outputs"],
        )
        self.data = data
        self.output_shapes = data["output_shapes"]
        self.output_dtypes = [np.dtype(d) for d in data["output_dtypes"]]
        self.n_ops = data["n_ops"]

    def run(self, input_arrays):
        payload = [np.ascontiguousarray(a).tobytes() for a in input_arrays]
        raw = self._native.run(payload)
        out = []
        for b, shape, dt in zip(raw, self.output_shapes, self.output_dtypes):
            out.append(np.frombuffer(b, dtype=dt).reshape(shape).copy())
        return out

    def close(self) -> None:
        native = getattr(self, "_native", None)
        if native is not None:
            try:
                native.close()
            except Exception:
                pass
            self._native = None


def try_cuda_exec_run(session, output_names, input_feed):
    """Return (handled, results). handled=False -> caller uses the Python path."""
    if session.backend != "cuda":
        return False, None
    try:
        from .runtime import NUMPY_DTYPE, _resolve_output

        plan = session.plan
        resident_output = _resolve_output(input_feed)
    except Exception:
        return False, None
    if resident_output:
        return False, None
    feed = dict(input_feed or {})
    if set(feed) != set(plan.input_names):
        alt = [f"input_{i}" for i in range(len(plan.input_names))]
        if set(feed) == set(alt):
            feed = {plan.input_names[i]: feed[alt[i]] for i in range(len(alt))}
        else:
            return False, None
    requested = list(output_names) if output_names else list(plan.output_names)
    if requested != list(plan.output_names):
        return False, None
    arrays = {}
    for name in plan.input_names:
        value = feed[name]
        try:
            if hasattr(value, "detach"):
                arr = value.detach().cpu().numpy()
            elif isinstance(value, np.ndarray):
                arr = value
            elif hasattr(value, "to_numpy") and not hasattr(value, "__array__"):
                arr = value.to_numpy()
            else:
                arr = np.asarray(value)
        except Exception:
            return False, None
        if arr.ndim != plan.input_ranks[name]:
            return False, None
        np_dtype = NUMPY_DTYPE[plan.dtypes[name]]
        arr = np.ascontiguousarray(arr, dtype=np_dtype)
        arrays[name] = arr
    signature = tuple(
        (name, tuple(int(d) for d in a.shape), a.dtype.str) for name, a in arrays.items()
    )
    runners = getattr(session, "_cuda_exec_runners", None)
    if runners is None:
        runners = {}
        session._cuda_exec_runners = runners
    if signature in runners:
        runner = runners[signature]
        if runner is None:
            return False, None
        return True, runner.run([arrays[n] for n in plan.input_names])
    # First call of this signature: Python reference run under the recorder.
    capture = _Capture(session)
    capture.install()
    try:
        results = session._run_python(output_names, input_feed)
    finally:
        capture.uninstall()
    data = capture.finish(session, requested, results)
    if data is None:
        runners[signature] = None
        return True, results
    try:
        runner = _CudaRunner(session, data)
    except Exception:
        if _profile_on():
            import traceback

            traceback.print_exc()
        runners[signature] = None
        return True, results
    runners[signature] = runner
    if _profile_on():
        print(
            "[cuda_exec] captured plan: %d ops, %d buffers, %d initial uploads"
            % (data["n_ops"], data["n_buffers"], len(data["initial"]))
        )
    return True, results
