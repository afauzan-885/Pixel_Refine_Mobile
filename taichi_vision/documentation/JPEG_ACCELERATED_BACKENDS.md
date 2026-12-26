# JPEG acceleration backends

`taichi_vision.taichi_algorithm.compression.jpeg_aot` is unchanged. The
opt-in `jpeg_accelerated` facade adds an automatic route:

1. Intel native JPEG adapter, when a qualified `taichi_vision._intel_jpeg`
   extension is packaged.
2. NVIDIA nvImageCodec first tries `HW_GPU_ONLY` (the dedicated JPEG engine),
   then retries with nvJPEG's `HYBRID_CPU_GPU` backend when unsupported.
3. Taichi AOT for encode, using the AOT backend already configured by the
   application. It does not silently reinitialize/switch the AOT runtime.
   General lossy-JPEG decode currently falls back to Pillow CPU.

The Intel Media SDK runtime can initialize on the observed UHD 620 system, but
that alone does not prove JPEG encode/decode support. The codec query through
the current ctypes probe did not pass, so no Intel adapter is included or
reported as qualified. `auto` skips Intel unless a native adapter is installed.

The NVIDIA adapter uses an optional extra:

```powershell
pip install -e ".[jpeg-nvidia]"
```

For CPU-only JPEG decode fallback, install `pip install -e ".[jpeg-cpu]"`.

Example:

```python
from taichi_vision.taichi_algorithm.compression import (
    decode_jpeg_accelerated,
    encode_jpeg_accelerated,
    jpeg_acceleration_status,
)

payload, encoder = encode_jpeg_accelerated(
    rgb_uint8, quality=85, subsampling="420", return_backend=True
)
decoded, decoder = decode_jpeg_accelerated(
    payload, output="device", return_backend=True
)
```

The NVIDIA mode available on the tested MX150 is hybrid GPU execution, not a
dedicated JPEG fixed-function engine. The hardware-only route was unavailable
on that device. Current comparison on one seeded random host image:

```text
backend/device: NVIDIA nvImageCodec nvJPEG HYBRID_CPU_GPU / GeForce MX150 (CUDA 6.1)
shape/dtype:    3000x4000x3 / uint8
quality/sampling: 85 / 4:2:0
command:        project venv Python; one warmup + four measured iterations
NVIDIA encode:  66.39 ms mean; 9,073,367 bytes
NVIDIA decode:  79.63 ms mean; GPU-resident output
CPU baseline:   OpenCV 5.0.0 libjpeg-turbo on Intel Core i7-8565U
CPU encode:     375.18 ms mean; 9,073,785 bytes
CPU decode:     564.76 ms mean
```

The measured hybrid route is about 5.65x faster for encode and 7.09x for
decode on this fixture. It does not meet the 20 ms target. The encode timing
includes host-to-device input handling and copying the compressed stream into
Python bytes; decode includes compressed host input and finishes with a GPU
image, without a device-to-host readback. A previous device-resident probe
measured 23.3 ms encode and 89.6 ms decode on a different image; that result is
not directly comparable to the host-input benchmark above.

Use `jpeg_acceleration_status()` for installation-level visibility. Set
`return_backend=True` on each operation to learn which route actually handled
that call (`nvidia-hardware` or `nvidia-hybrid` distinguishes the NVIDIA path).
Explicit backend selection (`intel`, `nvidia`, `taichi`, or `cpu`
where applicable) raises an actionable error instead of silently changing
backend.
