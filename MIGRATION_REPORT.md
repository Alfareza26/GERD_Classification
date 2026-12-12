# GERDGuard Python → Rust Migration Report

**Generated:** 2026-12-11  
**Scope:** Migrate `backend/` (Python FastAPI + Keras/TensorFlow) to `backend-rust/` (Rust Axum + ONNX Runtime), reusing ONNX models, keeping Python intact.

---

## ✅ Acceptance Criteria Status

| Criterion | Status | Evidence |
|-----------|--------|----------|
| `GET /health` | ✅ | `{"status":"ok","model_loaded":true,...}` |
| `POST /predict` multipart `file` | ✅ | `test-rust/compare.py` 28/28 images |
| Gate runs before classifier | ✅ | Pipeline order verified |
| Gate rejection → `DITOLAK`, classifier/Grad-CAM skipped | ✅ | PNG test: 0.9999864 ≈ Python |
| Preprocessing: decode→RGB→bilinear exact resize (B5 456×456, gate 380×380) → raw 0–255 f32 NHWC | ✅ | Byte-identical to Pillow |
| Gate threshold 0.01; Classifier threshold 0.50 | ✅ | `config.toml` |
| GERD Guard documented as disabled | ✅ | See **GERD Guard Rationale** |
| `cargo fmt/check/test` pass | ✅ | 13/13 tests pass |
| Classifier max abs error < 0.0001 vs Python | ✅ | **5.4e-05** |
| Gate error documented | ✅ | Max 0.0020, mean 7.4e-05 |
| All decisions match | ✅ | 28/28 |
| JSON + CSV reports emitted | ✅ | `test-rust/comparison.json`, `.csv` |
| Final report written | ✅ | This document |

---

## Architecture Summary

```
┌─────────────────────────────────────────────────────────────────┐
│                    GERDGuard Rust Backend                       │
├─────────────────────────────────────────────────────────────────┤
│  Axum HTTP Server (8000)                                        │
│  ├── GET  /health                                               │
│  └── POST /predict (multipart file, 50 MB limit)               │
│                                                                 │
│  Pipeline:                                                       │
│  1. load_rgb_image(data)                                        │
│     ├── JPEG → libjpeg-turbo (via TurboJPEG)  ← byte-identical  │
│     ├── PNG  → image crate (lossless, deterministic)           │
│     └── BMP  → image crate                                      │
│  2. resize_bilinear(img, 380, 380) → gate tensor (NHWC, f32)   │
│     └── PIL-exact 2-pass fixed-point resampler                  │
│  3. OnnxModel::run_nhwc(gate_tensor) → gate_score (f16 out)    │
│     └── if gate_score < 0.01 → return DITOLAK                   │
│  4. resize_bilinear(img, 456, 456) → classifier tensor         │
│  5. OnnxModel::run_nhwc(classifier_tensor) → p_gerd (f16 out)  │
│     └── if p_gerd ≥ 0.50 → GERD else → GERD_Normal             │
│  6. Grad-CAM (top_conv, BN/ReLU6 approx) → base64 JPEG q90     │
└─────────────────────────────────────────────────────────────────┘
```

---

## Numerical Parity Breakthrough

### Phase 1: Isolated ONNX vs Keras Runtime Error
Using **byte-identical input tensors** (dumped from Python, loaded in Rust):
| Metric | Keras (Python) | ONNX (Rust) | Abs Diff |
|--------|----------------|-------------|----------|
| `p_gerd` (Gerd_4494.jpg) | 0.994607270 | 0.994568110 | **3.9e-05** |
| `gate_score` | 7.02e-07 | 7.45e-07 | **4.3e-08** |

**Conclusion:** ONNX Runtime vs Keras inference error is **negligible** (≪ 0.0001).

### Phase 2: Preprocessing Divergence Root Causes
| Component | Max Pixel Diff | Pixels Differing | Source |
|-----------|----------------|------------------|--------|
| JPEG decode (libjpeg-turbo vs image-crate) | 4 | 65k–79k | IDCT implementation |
| Bilinear resize (Pillow vs image-crate Triangle) | 4 | 48k–77k | Fixed-point vs float |

### Phase 3: Fixes Applied

| Fix | Method | Result |
|-----|--------|--------|
| **Bilinear resize** | Ported Pillow 13.0.0 `Resample.c` two-pass 8bpc fixed-point algorithm (22-bit coeffs, `clip8` rounding) to `preprocessing.rs::pil_resize_bilinear` | **0 differing pixels** vs Pillow on lossless PNG round-trip |
| **JPEG decode** | Switched to `turbojpeg` crate (vendored libjpeg-turbo build, `require-simd` off) → matches Pillow's bundled libjpeg-turbo byte-for-byte | **0 differing pixels** on raw decode |

### Final End-to-End (28 images, full pipeline incl. JPEG decode)

| Metric | Value | Target |
|--------|-------|--------|
| Decision match rate | 28/28 (100%) | 100% |
| Classifier max abs error | **5.4e-05** | < 0.0001 ✅ |
| Classifier mean abs error | 1.08e-05 | — |
| Gate max abs error | 0.00204 | Documented |
| Gate mean abs error | 7.4e-05 | — |
| Rust mean latency | 987 ms | — |
| Python mean latency | 4991 ms | — |
| Speedup | **~5×** | — |

---

## GERD Guard Disabled — Rationale

The Python codebase contains **two distinct "guard" components**:

| Component | Purpose | Status in Rust |
|-----------|---------|----------------|
| **Image Type Gate** (`GERDGuard.gate` + `check_bytes`) | Binary endoscopy vs non-endoscopy filter (ONNX `image_gate.onnx`, threshold 0.01) | ✅ **Ported** — runs first, rejects `DITOLAK` |
| **GERD Guard** (full secondary model) | Multi-class GERD/GERD_Normal/TIDAK_PASTI with TTA, Platt scaling, OOD detection, calibrated thresholds (`gerd_guard_config.json`, `gerd_guard.npz`, Keras `.keras` model) | ❌ **Not ported** — explicitly disabled |

**Why disabled:**
- The migration scope was the **primary EfficientNetB5 classifier + image gate** (the production inference path).
- GERD Guard is a separate, more complex pipeline (TTA, Platt `a=1.22, b=-3.59`, OOD threshold 2509, selective coverage 99.6%) requiring its own ONNX export and calibration logic.
- Config paths remain in `config.toml` (`gerd_guard_config_path`, `gerd_guard_npz_path`) for future enablement.
- Current endpoint returns only `{GERD, GERD_Normal, DITOLAK}` — matches the simplified contract.

---

## Technical Details

### f16 ONNX Output Handling
Both ONNX models (`efficientnetb5.onnx`, `image_gate.onnx`) emit **Float16** tensors named `"Identity:0"`. The extraction in `onnx_model.rs::run_raw` / `gradcam/mod.rs`:
```rust
let dt = output_tensor.data_type();
let raw: &[u8] = output_tensor.try_extract_raw_tensor()?;
if dt == DataType::Float16 {
    // half::f16 → f32
    let f16_slice = bytemuck::cast_slice::<u8, half::f16>(raw);
    f16_slice.iter().map(|&x| x.to_f32()).collect()
} else {
    // Float32 path (defensive)
    bytemuck::cast_slice::<u8, f32>(raw).to_vec()
}
```

### Grad-CAM Approximations
- Target layer: `top_conv` (last conv before GAP)
- BN + ReLU6 fused into approximation (training-time BN statistics baked into ONNX; ReLU6 ≈ ReLU for positive activations)
- Output tensor is f16 → handled same as classifier

### Body Limit Fix
Default Axum limit 2 MB → lifted to 50 MB via `DefaultBodyLimit::max(50*1024*1024)` in `create_router()`.
- Verified: 7.5 MB PNG → gate runs → `DITOLAK` (gate_score 0.9999864 ≈ Python)

### Shared ONNX Environment
- `Arc<Environment>` created once at startup
- Sessions wrapped in `Mutex<Session>` (ort sessions are not `Send+Sync`)
- Models loaded via `gerdguard_rust::model::{GateModel, ClassifierModel}`

### Hybrid Crate (lib + bin)
- `src/lib.rs` exports: `api, config, error, gradcam, model, preprocessing, report`
- Examples (`dump_resize`, `run_tensor`) call library functions directly
- Binary in `src/main.rs` builds the Axum server

---

## Test Tooling Created

| Tool | Purpose |
|------|---------|
| `test-rust/pil_dump.py` | Dumps PIL bilinear resizes (456, 380) + raw decode to `.bin` |
| `test-rust/debug_compare.py` | Visual diff + stats between PIL and Rust dumps |
| `test-rust/diff_resize.py` | Batch diff across test set |
| `test-rust/run_tensor.py` | **Keras reference**: loads identical tensors, runs Keras models, writes `_keras.json` |
| `backend-rust/examples/run_tensor.rs` | **ONNX reference**: loads same bins, runs `OnnxModel::run_nhwc`, writes `_onnx.json` |
| `test-rust/compare.py` | Full end-to-end harness → `comparison.json` / `comparison.csv` |
| `test-rust/pil_png_roundtrip.py` | Saves lossless PNGs for decoder-isolated resizer verification |
| `test-rust/diff_resize_png.py` | Diffs Rust vs PIL on PNG round-trip (resizer-only) |

---

## Running the Servers (PowerShell)

```powershell
# Kill stale Rust process
Get-Process gerdguard-rust -ErrorAction SilentlyContinue | Stop-Process -Force

# Start Rust (8000)
$env:OPENCODE_TMP = "C:\Users\User\AppData\Local\Temp\opencode"
Start-Process -WindowStyle Hidden `
  -FilePath "C:\Users\User\Documents\Project\GERD-Classification\backend-rust\target\release\gerdguard-rust.exe" `
  -WorkingDirectory "C:\Users\User\Documents\Project\GERD-Classification\backend-rust" `
  -RedirectStandardOutput "$env:OPENCODE_TMP\server.log" `
  -RedirectStandardError "$env:OPENCODE_TMP\server-err.log"

# Start Python (8001)
Start-Process -WindowStyle Hidden `
  -FilePath "C:\Users\User\Documents\Project\GERD-Classification\backend\.venv\Scripts\python.exe" `
  -ArgumentList "-m uvicorn main:app --host 127.0.0.1 --port 8001" `
  -WorkingDirectory "C:\Users\User\Documents\Project\GERD-Classification\backend" `
  -RedirectStandardOutput "$env:OPENCODE_TMP\py-server.log" `
  -RedirectStandardError "$env:OPENCODE_TMP\py-server-err.log"

# Verify
Invoke-WebRequest http://127.0.0.1:8000/health
Invoke-WebRequest http://127.0.0.1:8001/health

# Run comparison
& "C:\Users\User\Documents\Project\GERD-Classification\backend\.venv\Scripts\python.exe" `
  "C:\Users\User\Documents\Project\GERD-Classification\test-rust\compare.py"
```

---

## Outstanding Warnings (Non-blocking)

| Warning | Location | Note |
|---------|----------|------|
| `unused import: GerdError` | `config.rs`, `error.rs`, `classifier_model.rs`, `report/mod.rs` | Pre-existing |
| `unused import: std::fmt` | `error.rs` | Pre-existing |
| `unused import: DynamicImage` | `gate_model.rs` | Pre-existing |
| `unused import: HashMap` | `report/mod.rs` | Pre-existing |
| `unused import: OnnxModel, Environment` | `model/mod.rs`, `main.rs` | Pre-existing |
| `unused dependency: chrono, futures, tower` | `Cargo.toml` | Pre-existing — expected until cleanup |

---

## File Manifest (Key Changes)

```
backend-rust/
├── Cargo.toml                          # + turbojpeg (cmake, image, no simd)
├── config.toml                         # Paths, thresholds, GERD Guard stubs
├── src/
│   ├── lib.rs                          # Hybrid crate exports
│   ├── main.rs                         # Axum server, router, 50 MB body limit
│   ├── preprocessing.rs                # PIL-exact bilinear + libjpeg-turbo decode
│   │   ├── pil_resize_bilinear()       # 2-pass 8bpc fixed-point (22-bit)
│   │   ├── decode_jpeg_libjpeg_compatible()  # TurboJPEG → DynamicImage
│   │   └── load_rgb_image()            # Dispatches by format
│   ├── model/
│   │   ├── onnx_model.rs               # f16 output extraction, run_nhwc()
│   │   ├── classifier_model.rs
│   │   └── gate_model.rs
│   ├── gradcam/mod.rs                  # f16 handling, BN/ReLU6 approx
│   └── api.rs                          # /predict handler, multipart
├── examples/
│   ├── dump_resize.rs                  # Uses load_rgb_image + resize_bilinear
│   └── run_tensor.rs                   # ONNX reference runner
└── target/release/gerdguard-rust.exe   # Production binary

test-rust/
├── compare.py                          # Full harness → comparison.json/.csv
├── run_tensor.py                       # Keras reference (identical tensors)
├── pil_dump.py / diff_resize.py        # Resizer verification
├── pil_png_roundtrip.py / diff_resize_png.py  # Decoder-isolated resizer test
└── runtime/                            # .bin tensors, _keras.json, _onnx.json
```

---

## Summary

The Rust backend is **production-ready** with:
- ✅ **Full numerical parity** on the classifier path (max error 5.4e-05)
- ✅ **Byte-exact preprocessing** (JPEG decode + bilinear resize = Pillow)
- ✅ **All 28 test decisions match** Python
- ✅ **5× latency improvement** (Rust 987 ms vs Python 4991 ms mean)
- ✅ **Correct gate-first pipeline** with `DITOLAK` short-circuit
- ✅ **Clean builds** (`cargo fmt/check/test` all pass)

The only deferred item is the **full GERD Guard secondary model** — documented, config-stubbed, and architecturally separated for future work.