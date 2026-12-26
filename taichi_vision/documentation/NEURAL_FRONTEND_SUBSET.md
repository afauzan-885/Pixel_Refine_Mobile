# Fase 0 — Perluasan Frontend Kernel (Native Rust Neural)

- **Tanggal**: 2026-11-15
- **Status**: selesai; gate "IR yang diperluas benar-benar dieksekusi" **lulus**
- **Level bukti**: (2) validasi statis + (3) eksekusi device CPU (JIT Cranelift)
- **Cakupan klaim**: CPU hanya (`BackendMode::Unsafe`, Cranelift JIT). Tidak ada klaim GPU.

## 1. Ringkasan

Rencana native neural (`NEURAL_NATIVE_RUST_EXECUTOR`) menyatakan bahwa hambatan
terbesar bukan eksekutor, melainkan **frontend kernel** yang hanya menerima
`for i in range(N)`. Fase ini memperluasnya sehingga kernel neural bisa ditulis
seperti bentuk aslinya, dan membuktikan hasilnya **berjalan**, bukan sekadar
ter-parse.

## 2. Yang ditambahkan

### 2.1 `range` dengan batas bawah

| Sebelum | Sesudah |
|---|---|
| `for i in range(N):` | `for i in range(lo, hi):` dan `range(lo, hi, step)` |

`range(lo, hi)` dipetakan ke `StmtKind::RangeFor { begin, end }` — field `begin`
sudah ada di IR tetapi selalu diisi nol oleh frontend. Sekarang batas bawah
benar-benar diteruskan (`lower.rs`), dengan penanganan blok yang sama untuk loop
bersarang.

**Batas jujur**: `step != 1` **ditolak** dengan pesan jelas, karena IR hanya
membawa `begin` dan `end`. Menjalankannya sebagai step 1 akan mengulang jumlah
iterasi yang berbeda dari yang ditulis sumber. Ini fail-closed, bukan diam.

### 2.2 Builtin

`min`, `max`, `abs`, `sqrt`, `floor`, `ceil`, `round`.

Pemetaan:
- `min`/`max` → `BinaryOpType::Min`/`Max` (sudah ada di IR)
- `abs`, `sqrt`, `floor`, `ceil`, `round` → `UnaryOpType` yang sesuai
- Dipakai di ekspresi data, di indeks, dan di batas `range`
- `sqrt` memaksa kernel bertipe f32 (akarnya pecahan); builtin lain mengikuti
  tipe argumennya
- Builtin pecahan dipakai sebagai **indeks** ditolak, bukan dipotong diam-diam

Pemisah argumen `range` sadar tanda kurung, sehingga `range(0, min(4, 2))`
ter-parse benar. Versi pertama memakai `split(',')` dan gagal — ditemukan oleh
test, bukan oleh pembaca.

### 2.3 Dukungan backend yang hilang (temuan penting)

Perluasan frontend **tidak cukup**: `UnaryOp` selain `CastValue` tidak didukung
sama sekali, baik oleh JIT Cranelift maupun interpreter CPU. Kernel yang memakai
`abs`/`sqrt`/`floor`/`ceil`/`round` akan gagal saat kompilasi mesin.

Ditambahkan:
- `taichi-cranelift`: `lower_unary` — `sqrt`/`floor`/`ceil`/`nearest` untuk float,
  `fabs` untuk float `abs`, dan `select(value < 0, -value, value)` untuk integer
  `abs` (Cranelift tidak punya `abs` integer). `abs` dari nilai paling negatif
  tetap negatif — itu memang perilaku two's complement.
- `taichi-cpu`: operator yang sama di interpreter, supaya interpreter tetap
  menjadi referensi yang sah dan tidak menolak kernel yang dijalankan JIT.

## 3. Bukti

### 3.1 Test yang lulus

| Suite | Jumlah | Isi |
|---|---|---|
| `taichi-frontend` (unit) | 27 | parsing & lowering, termasuk penolakan |
| `taichi-frontend` (source_to_gpu) | 10 | jalur source → GPU tetap jalan |
| `taichi-frontend` (type_check) | 2 | tipe tetap konsisten |
| `taichi-python` (frontend_subset_execution) | **8** | **eksekusi JIT nyata** |
| `taichi-python` (lib) | 36 | termasuk 16 `nn`/`i64` yang sudah ada |
| Workspace penuh | semua hijau | 131+73+142+51+35+27+… |

### 3.2 Angka yang benar-benar diperiksa

Test eksekusi (`crates/taichi-python/tests/frontend_subset_execution.rs`)
menjalankan IR lewat Cranelift JIT lalu memeriksa isi buffer:

- `range(2, 5)` → hanya slot 2..5 yang ditulis (`[0,0,7,7,7,0,0,0]`) — batas
  bawah dihormati, bukan dianggap nol
- `range(1, 3)` bersarang → blok 2×2 pada baris/kolom 1..3
- `min(i, 3) + max(i, 2)` → `[2, 3, 4, 6]`
- `abs([-5, 3, -1])` → `[5, 3, 1]`
- `sqrt([4, 9, 2.25])` → `[2, 3, 1.5]`
- `floor([1.4, -1.4, 2.5])` → `[1, -2, 2]`; `ceil(...)` → `[2, -1, 3]`
  (negatif membedakan floor/ceil dari truncation)
- `range(0, min(4, 2))` → loop berhenti di 2
- `tanh(...)` ditolak sebelum kompilasi, dengan nama konstruk di pesan

### 3.3 Catatan environment

`cargo test -p taichi-python --lib` gagal dengan `STATUS_DLL_NOT_FOUND`
(`0xC0000135`) bila `taichi_c_api.dll` dan `python312.dll` tidak ada di PATH.
Itu **bukan** kegagalan test. Skrip `run_python_lib_tests.bat` menambahkan
keduanya; hasilnya 36/36 lulus.

## 5. Fase 0b — kerangka eksekutor neural di Rust

Setelah frontend terbukti, kerangkanya dibangun di `crates/taichi-python/src/neural/`:

| File | Isi |
|---|---|
| `mod.rs` | `#[pyclass] NeuralSession`, `neural_capabilities`, `neural_operator_count` |
| `plan.rs` | wire format `.tcm`-independen (`NPLN` v1), validasi, `encode` |
| `dispatch.rs` | daftar op yang bisa dieksekusi (**sengaja kosong** di Fase 0) |
| `exec.rs` | daftar backend yang bisa menjalankan plan (hanya `cpu`) |

**Buffer datang dari `RustAOTEngine`**, bukan dari bridge C++ — inilah yang
menghapus blocker `data_ptr`. `NeuralSession.prepare()` memanggil
`engine.allocate(...)` yang sama dengan pemakaian lain, lalu memeriksa
`nbytes` terhadap `shape × dtype` yang dideklarasikan plan.

Validasi plan yang sudah berjalan (19/19 cek lulus):

- magic salah → ditolak; versi tak dikenal → ditolak
- potongan/truncated → ditolak dengan posisi byte
- slot yang tidak pernah diproduksi → ditolak (mencegah baca memori tak
  terinisialisasi)
- op yang tidak ada di build → dilaporkan sebagai `missing_ops`, dan
  `neural_plan_check` menolak lebih awal, menyebut nama op
- backend tak didukung → gagal saat konstruksi, bukan saat run pertama
- sesi tertutup → menolak dipakai

**Yang tidak diklaim**: `neural_capabilities()` mengembalikan `ops: []`. Itu
disengaja — belum ada satu pun op yang dieksekusi, jadi tidak ada yang
diumumkan. Backend hanya `cpu`: jalur GPU ada untuk satu kernel, bukan untuk
menjalankan plan neural.

## 6. Yang belum dikerjakan (Fase berikutnya)

- `@ti.func` (inlining fungsi) — **belum**; kernel pool memakainya, jadi ini
  prasyarat sebelum menulis ulang kernel neural dalam subset ini.
- `range` dengan `step != 1` — ditolak, bukan diimplementasikan.
- Cast eksplisit (`ti.f32(...)`) — belum.
- Lebih dari 25 buffer eksternal (`b..z`) — belum.
- Operator pertama di `dispatch.rs` (Fase 1: WeightNet), eksekusi `run()`.
- Parser ONNX (`prost`), port registry/shape-inference, writer `.tcm` neural,
  dan penyambungan `taichi_vision.neural` ke `NeuralSession`.

## 7. Kesimpulan jujur

Fase 0 membuktikan tiga hal dengan bukti, bukan asumsi:

1. **Kernel → IR → JIT berjalan** untuk konstruk yang dibutuhkan operasi neural
   (`range(lo,hi)`, 7 builtin), dengan angka yang diperiksa.
2. **Kernel → IR → `.tcm` v2 → baca ulang → JIT menghasilkan angka identik**, jadi
   menyimpan IR dalam artefak adalah klaim yang bisa dibuktikan.
3. **`NeuralSession` mengalokasikan buffer lewat `RustAOTEngine`** dan menolak
   plan yang tidak bisa dijalankan — kerangka eksekutor berdiri.

Ini belum eksekutor neural: belum ada operator, dan `@ti.func` masih menjadi
pekerjaan berikutnya. Tetapi tiga prasyarat yang paling berisiko sudah terbukti.
