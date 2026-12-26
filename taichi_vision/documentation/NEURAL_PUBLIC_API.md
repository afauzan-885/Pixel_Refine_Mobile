# API Publik Neural: Primitif, Operator, dan Sesi

- **Tanggal**: 2026-11-15
- **Status**: aktif; `plan_ready` berisi 44 operator, WeightNet berjalan lewat jalur native
- **Barrier**: `taichi_aot/engine.py` tidak disentuh sesi ini

Dokumen ini menjelaskan tiga permukaan API yang sekarang tersedia, apa yang
dijaminnya, dan apa yang **tidak** dijamin.

---

## 1. Tiga permukaan, tiga kegunaan

| Permukaan | Untuk apa | Contoh |
|---|---|---|
| `neural.InferenceSession` | menjalankan model ONNX utuh | `session.run(None, {"x": arr})` |
| `neural.ops` | memanggil **satu** operator | `ops.relu(x)`, `ops.add(a, b)` |
| `neural.capabilities()` | melihat apa yang bisa dijalankan build ini | `"Conv" in caps["plan_ready"]` |

Aturannya: **model** masuk ke sesi, **aritmetika satuan** masuk ke `ops`. `ops`
bukan graph dan bukan sesi — ia tidak melakukan alokasi cerdas, tidak menggabung
operator, dan tidak menyimpan state.

---

## 2. `ops` — operator satuan

```python
import taichi_vision.neural as neural
ops = neural.ops

y = ops.relu(x)
z = ops.add(a, b)                 # broadcasting ONNX
g = ops.gelu(x, approximate="tanh")
c = ops.clip(x, min=-1.0)         # satu batas boleh kosong
w = ops.where(x > 0, x, 0)        # kondisi bool atau int32
```

### Jaminan

- **dtype tidak ditebak.** Input `float64` dipersempit ke `float32`; input integer
  **ditolak**, karena aturan promosi yang dikarang di sini akan menyimpang dari ONNX.
- **broadcasting mengikuti ONNX**, jadi skalar, `(1, C, 1, 1)`, dan rank lebih rendah
  bekerja seperti di dalam model.
- **hasil adalah array baru**; input tidak pernah ditulis.

### Yang tersedia

Unary: `identity relu sigmoid tanh gelu sqrt abs neg erf softplus floor ceil exp log
sin cos square reciprocal sign leaky_relu clip`

Binary: `add sub mul div pow minimum maximum mod`

Struktural: `where`

`ops.available()` mengembalikan daftar ini; `ops.capabilities()` mengembalikan
laporan dari extension.

---

## 3. `InferenceSession` — model utuh

Strategi `native` sekarang diarahkan ke eksekutor Rust (`neural/native_session.py`),
bukan lagi loop Python per-node.

```python
import taichi_vision.neural as neural

session = neural.InferenceSession("weightnet_512_cpu_fp32.onnx")
weight_map, alpha = session.run(None, {"ref_img": img, "support_img": sup,
                                       "ghost_sensitivity": np.asarray([1.0], np.float32)})
```

### Bagaimana ia bekerja

1. `Plan.from_model_bytes` memvalidasi graph (registry, arity, atribut).
2. Shape inference dijalankan **sekali per signature input**, menghasilkan bentuk final.
3. Plan diserialisasi ke format `NPLN` v2 (dengan atribut bertipe) dan dikirim ke Rust.
4. `NeuralSession` mengalokasikan buffer, mengunggah konstanta, lalu menjalankan seluruh
   graph dalam **satu** panggilan.

### Fail-closed

Operator tanpa lowering dilaporkan `session.missing_ops` **sebelum** buffer apa pun
ditulis. Pesannya menyebut nama operator, karena "model tidak bisa dijalankan" tidak
bisa ditindaklanjuti.

---

## 4. Kontrak kapabilitas

`neural_capabilities()` mengembalikan empat kunci yang **berbeda arti**:

- `ops` — primitif yang matematikanya ada.
- `plan_ready` — operator yang bisa di-*lowering* dan dijalankan dari plan.
- `backends` — backend yang bisa **membuat sesi**.
- `execution_backends` — backend yang bisa **menjalankan graph**.

`backends` ≠ `execution_backends` disengaja: menggabungkannya akan mengiklankan
inferensi yang belum bisa diberikan. Test
`test_neural_capability_truth.py` memastikan setiap nama di `plan_ready` benar-benar
dapat dieksekusi dan termasuk operator yang diterima registry perencana.

---

## 5. Format plan (`NPLN` v2)

```
magic "NPLN" | versi u32 | jumlah slot u32 | jumlah node u32
slot:  id u32 | role u8 | dtype | rank u32 | dims [u32] | nama
node:  op | in_count u32 | in [u32] | out_count u32 | out [u32]
       attr_count u32 | [key | tag u8 | nilai]
```

Tag atribut: `0` int, `1` float, `2` ints, `3` floats, `4` string. Tag ditulis
eksplisit supaya sebuah axis tidak tiba-tiba menjadi float.

**Versi 1 ditolak**, bukan dibaca dengan nilai default: plan v1 tidak punya tempat
untuk atribut, sehingga membacanya sebagai "tanpa atribut" akan menjalankan graph
yang berbeda dari yang tertulis.

---

## 6. Bug nyata yang ditemukan gate akurasi

Ini bukan daftar prestasi, melainkan catatan supaya tidak terulang.

| Bug | Bagaimana ditemukan | Dampak |
|---|---|---|
| `unary` kode 3 = `(2*v).tanh()`, bukan `tanh(v)` | diagnosis node-per-node vs ONNX Runtime | seluruh graph `Tanh` salah ~15%; `max_abs` WeightNet 2.53e-06 → 1.97e-08 |
| `Mod` ditulis `a % b` (truncated) | paritas NumPy | tanda salah untuk operand negatif |
| `pad_f32` mengurai indeks maju | paritas NumPy | hasil salah tapi tetap dalam batas |
| `pads` dibaca `[top,bottom,left,right]` | model nyata | lolos semua test padding simetris |
| `Gelu` dipetakan ke aproksimasi tanh | model nyata | ONNX default adalah bentuk exact |
| `Split` hanya mengisi output pertama | model nyata | "Sub: first input shape is unknown" |
| rank map dibatasi 4 | model nyata | reshape pixel-unshuffle rank 6 ditolak |

**Pelajaran metode:** paritas per-primitif tidak cukup. `tanh` lulus 24/24 karena
test-nya membandingkan ke ekspresi yang salah. Yang menemukannya adalah perbandingan
node-per-node terhadap referensi independen pada model nyata.

---

## 7. Yang belum ada

- `Resize`, `MaxPool`, `TopK`, `NonZero`, `Attention`, `MatMul`, `Gather`, `Expand` —
  dibutuhkan LightGlue/RAFT, belum di-lowering.
- Optimasi performa: baseline terukur ada (lihat `NEURAL_PRIMITIVES_HANDOFF`),
  pekerjaan optimasi belum dimulai sesuai keputusan pengguna.
- Level 2 (device): eksekutor masih di host. `DeviceBackend` sudah ada dan terbukti,
  tetapi `lowering` belum memanggilnya.
