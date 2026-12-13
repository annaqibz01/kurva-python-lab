# Complete Implementation Specification: `engine_project.dll` Reconstruction

**Source Verification Metadata:** Reconstructed from `D:\binary\engine_project.dll` (`PE32+ x86_64`, `812,448` bytes, `SHA-256: 4fe299be39a95230f713623d2f8494082bee402b87e61d49e4250bafff9188f4`) via Ghidra `12.2` (`rea` MCP backend), assembly instruction inspection (`read_function_instructions`), and `.data`/`.rdata` constant memory extraction (`read_bytes`). Every address, struct offset, parameter value, threshold, and decision branch below was directly observed in the decompiled C pseudocode, disassembly, or initialized PE memory.

---

## 1. Binary Provenance, Toolchain & End-to-End Pipeline Architecture

### 1.1 PE32+ Identity & Runtime Dependencies
| Property | Verified Value |
| :--- | :--- |
| **Binary Path & Size** | `D:\binary\engine_project.dll` (`812,448` bytes) |
| **SHA-256** | `4fe299be39a95230f713623d2f8494082bee402b87e61d49e4250bafff9188f4` |
| **Format & Architecture** | PE32+ (`x86_64` / `amd64`), `ImageBase = 0x36c950000`, `EntryPoint = 0x36c951320` |
| **Compiler / ABI** | MinGW-w64 GCC x86-64 SEH (`libstdc++-6.dll`, `libgcc_s_seh-1.dll`, `msvcrt.dll`) |
| **Procedures & Exports** | `1,076` local non-thunk procedures indexed in Ghidra; `1,075` mangled Itanium ABI exports (`.edata`); `1,086` SEH `.pdata` unwind entries |
| **External DLL Imports** | `libstdc++-6.dll` (`125`), `msvcrt.dll` (`38`), `formats.dll` (`22`: `DL_Dxf` / `DL_WriterA`), `KERNEL32.dll` (`13`), `ann.dll` (`3`: `ANNkd_tree`), `blas.dll` (`3`: `dgemm_`, `dgemv_`, `dgesv_`), `libgcc_s_seh-1.dll` (`1`: `_Unwind_Resume`) |
| **PE Section Layout** | `.text` (`0x36c951000`), `.data` (`0x36c9e0000`), `.rdata` (`0x36c9e2000`), `.tls`, `.pdata`/`.xdata`, `.edata`, `.idata`, `.reloc` |

### 1.2 Operating Coordinate & Color Spaces
- **Pixel Space:** Internally operates in **premultiplied RGBA** stored both as `uint8` `[0, 255]` (`r*a/255, g*a/255, b*a/255, a`) and normalized `float` `[0.0, 1.0]` (`byte / 255.0`).
- **Geometry Space:** Continuous pixel-corner coordinate system `[0, W] x [0, H]`, where pixel `(x, y)` occupies the unit square `[x, x + 1] x [y, y + 1]` and boundary lattice nodes lie at integer intersections `(i, j)`.

### 1.3 End-to-End Flow (`VmController` Token Cache -> `CoreEngine` -> Stages 0-7)

```mermaid
flowchart TD
    UI["VmController (Token Cache + VmVectorizationSettings)"] --> CORE["CoreEngine (ParameterFiler + IProgressCallback)"]
    CORE --> S0["Stage 0: Preprocessor (Flatten / Downsample / 5x5 Blur / EdgeImage / SignalImage)"]
    S0 --> S1["Stage 1: ParameterClassifier (20f) & PaletteFinder (16-bin Hist + K-Means + 62f)"]
    S1 --> |ep_files 0..9 / Custom Slider| S2["Stage 2: Segmenter + PixelSegmenter (QuadTree + Potts Merging + Diag Extrusion)"]
    S2 --> S3["Stage 3: SubPixelSegmenter + WeightsFinder (Simplex QP + Beach/Shadow 42f)"]
    S3 --> S4["Stage 4: BoundaryTracer (Grid Nodes + Closed Contours + 6-Pattern Decimation)"]
    S4 --> S5["Stage 5: ContourSmoother + Optimizer (3-Phase CG + AngularPrior + GenerativeModel)"]
    S5 --> S6["Stage 6: BezierFitter (Arc-Length + DP Merge/Swap + Quadratic/Cubic dgesv_)"]
    S6 --> S7["Stage 7: Exporter + SvgWriter (Compound Hole Paths + EPS/PDF/SVG/AI/DXF)"]
```

- **Token Cache (`VmController`):** `VmVectorizationSettings` computes stage-specific cache keys (`tokenForPalette()`, `tokenForSegmentation()`, `tokenForPushingSegmentation()`, `tokenForContourSmoothing()`, `tokenForBezierFitting()`). Modifying downstream curve settings does not re-execute upstream segmentation or palette discovery unless tokens mismatch or `clearAllTokens()` is invoked.
- **Inactive / Legacy / Offline Modules in Binary:**
  1. `SuperPixelSegmenter` (`SuperPixelSegmenter::execute()` has zero runtime callers in `.text`; only `SubPixelSegmenter` runs in production).
  2. `ContourSmoother::findSqrtPriorPotential` (`0x36c95df70`, triggers assertion `"Not taking ce_step into account - fix before using please"`).
  3. `SegmentationTrainer` (training-only helpers compiled into the DLL, unreachable from `VmController`).

### 1.4 Preset Dispatch & Custom Slider Equations (`VmController::populateSettings` @ `0x36c9b7340`)
Ten embedded `.apf` parameter files `ep_files[0..9]` reside in `.rdata` from `0x36c9e7cf8` to `0x36c9f6398` (stride `0x19a0` = `6,560` bytes each):
1. **Non-Custom Mode (`custom == 0`):** Loads `ep_files[0]` (`EP_CLASSIFY`, `image_type_code = 9`) during initial classification (`stage == 1`), or `ep_files[type_offset + quality]` (`quality in {0: Low, 1: Med, 2: High}`): `1..3` Logo Non-AA, `4..6` Logo AA, `7..9` Photo.
2. **Custom Mode (`custom != 0`):** Starts from `ep_files[5]` (`EP_LOGO_MED_AA`, `image_type_code = 4`) as base, then overrides exponentially from integer slider settings (`s1 = param_1[5]`, `s2 = param_1[0xb]`):
   - When `stage == 2` (`Segmenter`):
     $$\lambda_{\text{initial}} = \lambda_{\text{final}} = ((12 - s_1) + 1.0) \times 0.0001$$
     $$\lambda_{\text{pre}} = 0.05 \times \exp\big(-0.5446785951916348 \cdot (s_1 - 1.0)\big)$$
   - When `stage != 2` (`ContourSmoother` / `BezierFitter`):
     - Select `*_aa` bounds if `is_anti_aliased != 0`, otherwise non-AA bounds.
     - With slider factor $t$, per phase $i \in \{0, 1, 2\}$:
       $$\text{prior\_strengths}[i] = \text{min}[i] \cdot \left(\frac{\text{max}[i]}{\text{min}[i]}\right)^{t}$$
       $$\text{length\_penalty\_weights}[i] = \text{lmin}[i] \cdot \left(\frac{\text{lmax}[i]}{\text{lmin}[i]}\right)^{t}$$
     - Bezier fitting thresholds:
       $$\text{stat\_thresh\_initial} = ((12 - s_2) + 1.0) \times 0.0001$$
       $$\text{stat\_thresh\_final} = 0.1 \times \exp\big(-0.4816652151407306 \cdot (s_2 - 1.0)\big)$$

| `.rdata` Bound Table | `phase 0` | `phase 1` | `phase 2` | `.rdata` Address |
| :--- | :---: | :---: | :---: | :--- |
| `prior_strengths_max` (non-AA) | `40.0` | `40.0` | `40.0` | `0x36c9e1480` |
| `prior_strengths_min` (non-AA) | `0.5` | `0.5` | `0.5` | `0x36c9e14a0` |
| `prior_strengths_max_aa` | `10.0` | `1.0` | `1.0` | `0x36c9e14c0` |
| `prior_strengths_min_aa` | `0.25` | `0.05` | `0.005` | `0x36c9e14e0` |
| `length_penalty_weights_max` | `20.0` | `20.0` | `20.0` | `0x36c9e1500` |
| `length_penalty_weights_min` | `0.05` | `0.01` | `0.45` | `0x36c9e1520` |
| `length_penalty_weights_max_aa` | `10.0` | `10.0` | `10.0` | `0x36c9e1540` |
| `length_penalty_weights_min_aa` | `0.05` | `0.01` | `0.45` | `0x36c9e1560` |

---

## 2. Complete 94-Parameter Registry & All 10 Embedded Presets (`.apf`)

### 2.1 `CoreEngine` Member Offsets (`registerParameters` `0x36c975150`, `registerOptimizerParameters` `0x36c974390`)
- `+0x70`, `+0x78`: `EdgeImage::edge_weight_scale`, `EdgeImage::edge_weight_floor`
- `+0x158`: `FlowField::affinity_cost_scale`
- `+0x250`, `+0x254`, `+0x258`: `SubPixelSegmentation::self_weight_eps`, `self_weight_penalty_low`, `self_weight_penalty_high`
- `+0x2e0`, `+0x2e4`, `+0x2e8`: `SuperPixels::self_weight_eps`, `self_weight_penalty_low`, `self_weight_penalty_high`
- `+0x384`, `+0x394`: `Shared::is_anti_aliased`, `Shared::image_type_code`
- `+0x540`, `+0x544`: `Preprocessor::filter_type`, `Preprocessor::reduce_noise_order`
- `+0xa34`, `+0xa38`, `+0xa3c`: `PaletteFinder::cost_per_color`, `use_16_hist_bins`, `use_26_connected_peaks`
- `+0xd48`..`+0xd70`: `Segmenter` (`use_over_seg_diag_extr`, `max_iterations`, `lambda_pre`, `lambda_initial`, `lambda_final`, `min_num_pixels`, `num_iter_btwn_renum`, `rise_fraction`, `size_penalty_weight`, `size_penalty_power`)
- `+0xdc4`, `+0xdc8`, `+0xdcc`, `+0xddc`: `SubPixelSegmenter` (`beach_lambda_f`, `color_cluster_margin`, `use_connected_24_iteration`, `lambda_f`)
- `+0xe7c`, `+0xe80`: `SuperPixelSegmenter` (`lambda_f`, `use_connected_24_iteration`)
- `+0x1de8`..`+0x1e88`: `ContourSmoother` (`measurement_types[3]`, `prior_types[3]`, `prior_strengths[3]`, `length_penalty_weights[3]`, `do_puncture_corners[3]`, `is_enabled[3]`, `optimizer_type[3]`, `air_pressure_weight`, `perturbation_range`, `length_barrier_weight`, `puncture_flatness_thresh`, `puncture_corner_thresh`, `anti_inv_pot_meas_scale`, `anti_inv_pot_prior_scale`; optimizer phases `phase_0..2` registered at `0x1d8` stride per `OptimizerSettings`)
- `+0x24f0`, `+0x24f8`, `+0x2508`: `BezierFitter` (`stat_thresh_initial`, `stat_thresh_final`, `max_iterations`)
- `+0x26c8`: `ParameterFiler` (manages all `94` preset keys: `46` base keys + `3 x 16 = 48` optimizer phase keys)

### 2.2 Global Constant Parameters Across All 10 Presets
- `Preprocessor::filter_type = 1`
- `PaletteFinder::cost_per_color = 0.15`, `PaletteFinder::use_16_hist_bins = 1`, `PaletteFinder::use_26_connected_peaks = 1`
- `EdgeImage::edge_weight_scale = 42`, `EdgeImage::edge_weight_floor = 0.0032`
- `Segmenter::rise_fraction = 0.4`, `Segmenter::size_penalty_weight = 0`, `Segmenter::size_penalty_power = 1`
- `SubPixelSegmenter::lambda_f = 0.1`, `beach_lambda_f = 1e-05`, `color_cluster_margin = 0.1`, `use_connected_24_iteration = 0`
- `SuperPixelSegmenter::lambda_f = 0.01`, `use_connected_24_iteration = 0`
- `SubPixelSegmentation::self_weight_eps = 0.1`, `self_weight_penalty_low = 0.01`, `self_weight_penalty_high = 1`
- `SuperPixels::self_weight_eps = 0.1`, `self_weight_penalty_low = 0.01`, `self_weight_penalty_high = 1`
- `FlowField::affinity_cost_scale = 0.0001`
- `ContourSmoother::optimizer_type = [0, 0, 0]`, `prior_types = [3, 3, 3]`, `length_barrier_weight = 0.1`, `air_pressure_weight = 5`, `anti_inv_pot_meas_scale = 1.5`, `anti_inv_pot_prior_scale = 1.5`
- `phase_{0,1,2}.cg_*` global constants: `cg_min_iter = [10, 50, 20]`, `cg_use_eps_from_step = 1`, `cg_quad_line_srch_max_iter = 1`, `cg_max_eps = 0.01`, `cg_step_fraction = 0.1`, `cg_quad_line_srch_rel_tol = 0.001`, `cg_max_step_size = 0.3`, `cg_num_blind_steps = 50`, `cg_num_seeing_steps = 2`, `cg_blind_blend_latest = 0.5`; `phase_{0,1}.cg_rel_tol = 1e-05`, `cg_abs_tol = 1e-05`; `phase_{1,2}.cg_knock_out_count_down = 10`

### 2.3 Full 10-Preset Comparison Matrix (`P0` through `P9`)
| Parameter Key | P0 (`CLASSIFY`) | P1 (`LOGO_L`) | P2 (`LOGO_M`) | P3 (`LOGO_H`) | P4 (`LOGO_AA_L`) | P5 (`LOGO_AA_M`) | P6 (`LOGO_AA_H`) | P7 (`PHOTO_L`) | P8 (`PHOTO_M`) | P9 (`PHOTO_H`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Shared::is_anti_aliased` | 0 | 0 | 0 | 0 | 1 | 1 | 1 | 0 | 0 | 0 |
| `Shared::image_type_code` | 9 | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
| `Preprocessor::reduce_noise_order` | 0 | 0 | 0 | 0 | 2 | 1 | 0 | 3 | 2 | 1 |
| `Segmenter::max_iterations` | 5 | 50 | 50 | 50 | 50 | 50 | 50 | 100 | 75 | 50 |
| `Segmenter::lambda_pre` | 1e-5 | 1e-4 | 1e-4 | 1e-4 | 1e-4 | 1e-4 | 1e-4 | 1e-3 | 1e-3 | 1e-3 |
| `Segmenter::lambda_initial` | 1e-4 | 1e-4 | 1e-4 | 1e-4 | 1e-4 | 1e-4 | 1e-4 | 1e-3 | 1e-3 | 1e-3 |
| `Segmenter::lambda_final` | 0.1 | 1 | 0.5 | 0.1 | 1 | 0.5 | 0.1 | 10 | 1 | 0.1 |
| `Segmenter::min_num_pixels` | 0 | 4 | 4 | 3 | 0 | 0 | 0 | 2 | 4 | 7 |
| `Segmenter::num_iter_btwn_renum` | 1 | 1 | 1 | 1 | 5 | 5 | 5 | 1 | 1 | 1 |
| `Segmenter::use_over_seg_diag_extr` | 0 | 1 | 1 | 1 | 0 | 0 | 0 | 0 | 0 | 0 |
| `ContourSmoother::measurement_types` | 0,0,0 | 0,0,0 | 0,0,0 | 0,0,0 | 1,1,1 | 1,1,1 | 1,1,1 | 0,0,0 | 0,0,0 | 0,0,0 |
| `ContourSmoother::prior_strengths` | 10,10,10 | 20,20,20 | 10,10,20 | 10,10,20 | 5,5,5 | 1,1,1 | 0.1,0.02,0.9 | 5,1,1 | 2,1,1 | 1,1,1 |
| `ContourSmoother::length_penalty_weights` | 5,0.5,0.5 | 5,0.5,0.1 | 5,0.5,0.1 | 5,0.5,0.1 | 5,0.5,0.5 | 5,0.5,0.5 | 0.5,0.1,0.01 | 0.5,0.5,0.5 | 0.5,0.5,0.5 | 0.5,0.5,0.5 |
| `ContourSmoother::do_puncture_corners` | 0,1,0 | 0,1,0 | 0,1,0 | 0,1,0 | 0,1,0 | 0,1,0 | 0,1,0 | 0,0,0 | 0,0,0 | 0,1,0 |
| `ContourSmoother::is_enabled` | 1,1,1 | 1,1,1 | 1,1,1 | 1,1,1 | 1,1,1 | 1,1,1 | 1,1,1 | 1,0,0 | 1,0,0 | 1,0,0 |
| `ContourSmoother::perturbation_range` | 0.01 | 0.01 | 0.01 | 0.01 | 0.01 | 0.01 | 0.1 | 0.01 | 0.01 | 0.01 |
| `ContourSmoother::puncture_flatness_thresh` | 0.2 | 0.2 | 0.2 | 0.2 | 0.4 | 0.4 | 0.4 | 0.2 | 0.2 | 0.2 |
| `ContourSmoother::puncture_corner_thresh` | 1.2 | 1.2 | 1.2 | 1.2 | 1 | 1 | 0.5 | 1.2 | 1.2 | 1.2 |
| `phase_0.cg_line_search_type` | 0 | 0 | 0 | 0 | 5 | 5 | 5 | 0 | 0 | 0 |
| `phase_0.cg_iter_for_restart` | 5 | 10 | 10 | 10 | 5 | 5 | 5 | 5 | 5 | 5 |
| `phase_0.cg_max_iter` | 30 | 30 | 30 | 30 | 30 | 30 | 30 | 200 | 200 | 200 |
| `phase_0.cg_knock_out_count_down` | 10 | 10 | 10 | 10 | 10 | 10 | 10 | 5 | 5 | 5 |
| `phase_0/1/2.cg_min_eps` | 1e-6 | 1e-6 | 1e-6 | 1e-6 | 1e-6 | 1e-6 | 1e-6 | 1e-4 | 1e-4 | 1e-4 |
| `phase_1.cg_line_search_type` | 0 | 0 | 0 | 0 | 5 | 5 | 5 | 0 | 0 | 0 |
| `phase_1.cg_iter_for_restart` | 5 | 100 | 100 | 100 | 25 | 25 | 25 | 5 | 5 | 5 |
| `phase_1.cg_max_iter` | 200 | 200 | 200 | 200 | 225 | 225 | 225 | 200 | 200 | 200 |
| `phase_2.cg_line_search_type` | 0 | 0 | 0 | 0 | 5 | 5 | 5 | 0 | 0 | 0 |
| `phase_2.cg_iter_for_restart` | 5 | 100 | 100 | 100 | 25 | 25 | 25 | 5 | 5 | 5 |
| `phase_2.cg_max_iter` | 200 | 500 | 500 | 500 | 300 | 300 | 300 | 200 | 200 | 200 |
| `phase_2.cg_rel_tol` | 1e-5 | 1e-5 | 1e-5 | 1e-5 | 2e-5 | 2e-5 | 2e-5 | 1e-5 | 1e-5 | 1e-5 |
| `phase_2.cg_abs_tol` | 1e-5 | 1e-5 | 1e-5 | 1e-5 | 0.01 | 0.01 | 0.01 | 1e-5 | 1e-5 | 1e-5 |
| `BezierFitter::max_iterations` | 20 | 20 | 20 | 20 | 20 | 20 | 20 | 10 | 10 | 10 |
| `BezierFitter::stat_thresh_initial` | 1e-8 | 1e-8 | 1e-8 | 1e-8 | 1e-8 | 1e-8 | 1e-8 | 1e-4 | 1e-4 | 1e-4 |
| `BezierFitter::stat_thresh_final` | 0.2 | 0.7 | 0.6 | 0.5 | 0.2 | 0.2 | 0.2 | 10 | 3 | 0.5 |

---

## 3. Verified Core Data Structures & Memory Layouts

| Struct / Type | Byte Size | Verified Field Layout & Bit Flags |
| :--- | :---: | :--- |
| **`Node`** | `0x30` (`48 B`) | `+0x00`: `Vec2<double>` `(x, y)`; `+0x10`: `Vec2<float>` initial/snapped pos; `+0x18`: `int` index; `+0x1c`: `uint8` `node_type` (`3` = branch/punctured corner); `+0x1d`: `uint8` flags (`0x40` = redundant/deleted, `0x80` = margin/locked); `+0x1e`: `uint8` state; `+0x20`: `Array<pair>` links (`+0x28` count). |
| **`ContourElement`** | `0x0c` (`12 B`) | `+0x00`: `int` `node_idx`; `+0x04`: `int` `adjacent_region_idx` (`-1` on canvas border); `+0x08`: `uint8` `flags` (`& 1` = punctured corner node). |
| **`CurveReference`** | `0x1c` (`28 B`) | `+0x00`: `int` `curve_idx`; `+0x04`: `int` `curve_type` (`2` switches end-node lookup from `+0x18` to `+0x14`); `+0x08`: `uint` `neighbor_region_id`; `+0x0c`: `int` owner/key; `+0x14`: `int` `ce_a`; `+0x18`: `int` `ce_b`. |
| **`Region`** | `0x90` (`144 B`) | `+0x10`: `int` `palette_index`; `+0x14`: `Color4<uint8>` RGBA; `+0x18`: `int*` `contour_node_ids` (`+0x20` count); `+0x28`: `ContourElement*` `contour_elements` (`+0x30` count); `+0x38`: `iric_neighbors` (`+0x40` count); `+0x48`: `int` `parent_region_id` (`-1` if outer shell); `+0x50..0x60`: `std::list<int>` `child_regions`; `+0x68`: `CurveReference*` `curve_refs` (`+0x70` count); `+0x78`: `double` area (Shoelace). |
| **`Fragment`** | `0x20` (`32 B`) | `+0x00`: `int` `start_offset`; `+0x04`: `int` `length`; `+0x08`: `Fragment*` `next`; `+0x10`: `double` `cached_self_cost`; `+0x18`: `uint8` `dirty_flag`. |
| **`Vec<double, 42>`** | `0x150` (`336 B`) | Per-segment shadow/halo feature vector populated by `SubPixelSegmenter::updateAllFeatureVectors` (`0x36c9afdd0`). |

---

## 4. Exact Per-Stage Algorithms, Formulas & Decision Trees

### Stage 0: `Preprocessor`, `EdgeImage` & `SignalImage`
1. **Premultiplied RGBA Load (`Preprocessor::loadFromMemory` @ `0x36c99cc30`):**
   $$(R', G', B', A') = \left(\left\lfloor\frac{R \cdot A}{255}\right\rfloor, \left\lfloor\frac{G \cdot A}{255}\right\rfloor, \left\lfloor\frac{B \cdot A}{255}\right\rfloor, A\right)$$
   If `transparencyMode` is `1` or `2`, `ensureFlattened` (`0x36c9bb070`) composites foreground over background $bg$: $C_{\text{flat}} = C_{\text{fg}} + (1 - \alpha_{\text{fg}}) C_{\text{bg}}$.
2. **Aliased Nearest-Center Downsampler (`setDownsampledPixels` @ `0x36c99c8c0`):**
   When $W \times H \ge 200,000$ (`0x30d40 < W * H`), downscales by $s = \sqrt{150,000 / (W \cdot H)}$ to $(W', H')$, sampling pixel centers $\left((x + 0.5) W / W',\, (y + 0.5) H / H'\right)$ without blending so no synthetic anti-aliasing colors are introduced.
3. **Exact $5 \times 5$ Gaussian Kernel (`Preprocessor::setBlurredPixels` @ `0x36c99c120`):**
   Verified from machine code using `.rdata` double `1.125` at `0x36c9e6818` ($2\sigma^2 = 1.125 \Rightarrow \sigma = 0.75$):
   $$K(dx, dy) = \frac{\exp\big(-(dx^2 + dy^2) / 1.125\big)}{\sum_{u=-2}^2 \sum_{v=-2}^2 \exp\big(-(u^2 + v^2) / 1.125\big)}, \quad dx, dy \in \{-2,-1,0,1,2\}$$
4. **`EdgeImage::update` (`0x36c96e8c0`):**
   Using reflected 4-orthogonal neighbors $\mathcal{N}_4(x,y)$:
   $$E(x,y) = \sum_{q \in \mathcal{N}_4(x,y)} \|I(q) - I(x,y)\|_2^2, \qquad E_{u8}(x,y) = \operatorname{clip}\left(\frac{\sqrt{E(x,y)} \cdot 255.0}{3.4641016151377544},\, 0,\, 255\right)$$
   Edge weights apply `edge_weight_scale = 42` and `edge_weight_floor = 0.0032`.
5. **`SignalImage::initialize` (`0x36c96f4b0`):**
   - `map1`: 4-neighbor squared difference sum on the unblurred float image.
   - `map2`: squared Euclidean difference between blurred pixel and the mean of its 4 blurred orthogonal neighbors: $\|I_{\text{blur}}(p) - \frac{1}{4}\sum_{q \in \mathcal{N}_4} I_{\text{blur}}(q)\|_2^2$.

---

### Stage 1: `ParameterClassifier` & `PaletteFinder`

#### A. 20-Feature Extraction (`ParameterClassifier::classifyParameters` @ `0x36c996400`) & `classifyImageType` (`0x36c95d2c0`)
Feature vector `p[0..19]` (`float`):
- `p[0]`: $\sqrt{\text{mean}(\text{SignalImage.map1})}$, `p[1]`: $\sqrt{\text{mean}(\text{SignalImage.map2})}$
- `p[2..4]`: edge-profile features from `computeEdgeProfileFeature` scanning 6-pixel horizontal/vertical windows with luma $Y = 0.3 R + 0.59 G + 0.11 B$ and center jump $> 0.1$; normalized 5-tap edge profile $P_0..P_4$ yields `p[2] = (p0 + p4)/2`, `p[3] = (p1 + p3)/2`, `p[4] = p2`.
- `p[5]`: `err_b / (err_i + err_b)`, `p[6]`: `mean_err_all`, `p[7]`: `mean_err_boundary`, `p[8]`: `mean_err_interior`
- `p[9]`: $W \cdot H$, `p[10]`: `num_segs`, `p[11]`: $\text{num\_segs}/(W \cdot H)$, `p[12]`: $\text{num\_segs}/\sqrt{W \cdot H}$, `p[13]`: `num_unique_colors`
- `p[14]`: excess kurtosis $(\mu_4 / \mu_2^2 - 3.0)$, `p[15]`: $\mu_2$, `p[16]`: $\mu_4$
- `p[17..19]`: `wt_after_narrow_peak_zero / tot_wt`, `wt_after_pairwise_line_zero / tot_wt`, `wt_after_wide_peak_zero / tot_wt`

```python
def classify_image_type(p: list[float], ext: str) -> str:
    # ext lowercase with leading dot, e.g. '.bmp', '.png', '.jpeg', '.tiff'
    if p[18] >= 0.0134977:
        if p[5] >= 0.867741:
            if p[2] >= 0.0124402:
                if p[0] < 0.241446:
                    if p[3] >= 0.183605:
                        if p[7] >= 0.00268996:
                            return "logo_aa 1" if p[15] < 1.19829 else "photo 1"
                        return "photo 1"
                    elif p[2] >= 0.0225216:
                        return "logo_aa 1" if p[2] >= 0.103327 else "photo 1"
                    elif p[5] >= 0.915114:
                        if p[4] < 0.649337:
                            return "logo_aa 2"
                        return "photo 1" if p[13] <= 80543.5 else "logo_aa 2"
                    return "photo 1"
                return "photo 1" if p[3] < 0.132534 else "logo_aa 2"
            else:
                if p[4] >= 0.984352:
                    return "logo 2"
                if p[3] >= 0.091711:
                    return "logo_aa 2"
                return "photo 1" if p[7] >= 0.00301763 else "logo_aa 2"
        else:
            if p[18] < 0.0649332:
                if p[15] >= 0.0323685:
                    return "photo 1" if p[10] <= 9497.5 else "logo_aa 1"
                return "logo_aa 2"
            if p[0] >= 0.20806:
                return "logo_aa 0" if p[0] >= 0.928628 else "photo 1"
            if p[15] >= 0.158062 or p[4] >= 0.619184 or p[7] >= 0.00190362:
                return "photo 1"
            return "photo 1" if p[1] >= 2.355e-05 else "logo_aa 2"
    else:
        if p[4] >= 0.960049:
            if p[18] >= 5.16e-07:
                if p[0] < 0.380912:
                    return "logo_aa 1" if p[2] >= 0.00114401 else "logo_aa 2"
                return "logo_aa 1"
            if p[2] < 0.00130897:
                return "logo 2"
            return "logo_aa 2"
        elif p[2] >= 0.0197072:
            if p[18] >= 0.00291393:
                if p[12] < 2.63168:
                    return "logo_aa 1" if p[2] >= 0.0540923 else "photo 1"
                if p[2] < 0.0380126 and p[0] < 0.400423 and p[3] < 0.136656:
                    return "photo 1" if p[8] < 0.000193388 else "logo_aa 2"
                return "logo_aa 2"
            elif p[2] < 0.0285461:
                if p[4] < 0.674069:
                    return "logo_aa 2" if p[2] < 0.0238979 else "logo_aa 1"
                if p[18] < 0.00132773 and ext in (".bmp", ".png", ".jpeg", ".tiff"):
                    return "logo_aa 1"
                return "logo_aa 2"
            return "logo_aa 1"
        elif p[18] >= 0.00219943:
            if p[0] < 0.406237:
                return "photo 1" if p[2] >= 0.0162755 else "logo_aa 2"
            return "logo_aa 2"
        elif p[3] < 0.0923396:
            if p[16] >= 0.111529 and p[11] < 0.00792502:
                return "logo_aa 0" if p[13] <= 57.5 else "logo_aa 1"
            return "logo_aa 2"
        elif p[2] >= 0.0111265:
            if p[8] >= 0.000665414:
                return "logo_aa 1"
            if p[9] >= 400368.0:
                return "logo_aa 2" if p[19] >= 3.515e-07 else "logo_aa 1"
            return "logo_aa 2"
        return "logo_aa 2"
```

#### B. `PaletteFinder` Histogram Peaks, K-Means & `classifyPaletteMode` (`0x36c95da40`)
1. **ColorHistogram Peaks:** 16 bins per channel (`use_16_hist_bins = 1`), pixel weights via `EdgeImage::getEdgeWeight`, 26-connected peak detection with threshold `>= 2.0`.
2. **K-Means Evaluation (`K = 2..12`):** Up to 10 iterations (early stop when max centroid movement `< 0.01`), initialized from histogram peaks:
   $$\text{err\_term}(K) = \log_{10}\left(\sum_p \text{pixel\_cost}(p) + 1.0\right), \qquad \text{total\_cost}(K) = \text{err\_term}(K) + (K - 2) \cdot \text{cost\_per\_color}$$
3. **62-Feature Vector `q[0..61]` (`findOptimalNumColors` @ `0x36c98c0e0`):**
   - `q[0]`: `num_unique_colors`, `q[1]`: `W * H`
   - `q[2..5]`: top-4 `k` ordered by `total_cost`
   - `q[6..9]`: top-4 `k` ordered by `err_term`; `q[10..13]`: top-4 `err_term` values
   - `q[14..24]`: ranks of `k = 2..12` by `total_cost`; `q[25..35]`: ranks of `k = 2..12` by `err_term`
   - `q[36]`: `num_peaks`, `q[37]`: `min(peak_weights)`, `q[38..48]`: min-max normalized `err_term` for `k = 2..12`
   - `q[49]`: `min_err`, `q[50]`: `max_err`, `q[51..60]`: `min(cluster_weights)` per palette

```python
def classify_palette_mode(q: list[float]) -> str:
    if q[50] < 2.69034:
        if q[50] >= 1.73555:
            if q[51] < 995.704 and q[36] >= 2.5:
                if q[39] >= 0.351533:
                    if q[13] >= 0.938407:
                        return "13"
                    return "13" if q[50] < 2.52056 else "4"
                return "3"
            return "2"
        elif q[51] < 217.677:
            return "2" if q[37] >= 35.25 else "3"
        return "2"
    if q[40] < 0.288933:
        if q[39] >= 0.333629:
            if q[15] >= 6.5:
                return "4"
            if q[12] >= 2.2514:
                return "13"
            if q[36] >= 3.5:
                return "3" if q[39] < 0.413465 else "4"
        return "3"
    if q[13] >= 2.04511:
        if q[36] <= 7.5:
            if q[50] < 3.56775:
                if q[51] >= 3296.27:
                    return "2"
            elif q[41] <= 0.160751:
                return "5"
    elif q[15] >= 7.5:
        if q[36] <= 5.5:
            return "5" if q[41] <= 0.136787 else "4"
        if q[3] >= 8.5:
            return "8" if q[44] <= 0.129347 else "9"
        if q[16] >= 6.5:
            return "6" if q[42] <= 0.313304 else "7"
    else:
        if q[51] >= 2004.84:
            return "2" if q[0] <= 986.0 else "3"
        if q[36] >= 6.5:
            return "8" if q[10] <= 1.24186 else "13"
    return "13"
```

---

### Stage 2: `Segmenter` & `PixelSegmenter` (Region Merging)
1. **`QuadTree::preSegmentBlock` (`0x36c96f430`):** Recursively splits regions up to `16x16` blocks when color variance exceeds `lambda_pre`.
2. **Geometric `lambda` Schedule (`PixelSegmenter::initialize` @ `0x36c99a2b0`):**
   $$\gamma = \exp\left(\frac{\ln(\lambda_{\text{final}} / \lambda_{\text{initial}})}{N_{\text{iter}} \cdot \text{rise\_fraction}}\right), \qquad \lambda_{t+1} = \min(\lambda_{\text{final}},\, \lambda_t \cdot \gamma)$$
3. **Merge Cost Metric (`PixelSegmenter::computeMergeMetric` @ `0x36c99a360`, constant `C = 1.0` at `0x36c9e66a8`):**
   For segments with color sums $S_1, S_2$ and pixel counts $n_1, n_2$:
   $$\Delta E(s_1, s_2) = \left(\frac{\|S_1\|_2^2}{n_1} + \frac{\|S_2\|_2^2}{n_2} - \frac{\|S_1 + S_2\|_2^2}{n_1 + n_2}\right) - w_{\text{size}}\left(n_1^{-p} + n_2^{-p} - (n_1+n_2)^{-p}\right)$$
   Segments merge when $\Delta E < \lambda_t$, followed by `enforceMinNumPixels` absorbing segments below `min_num_pixels`.
4. **Topology Guards & Diagonal Extrusions:** `PixelSegmentation::performDiagonalExtrusions` (`use_over_seg_diag_extr == 1` in Logo non-AA) verifies neighborhood connectivity via `PixelMap::wouldChangeTopology` (`0x36c9692a0`) and `PixelMap::swapWouldChangeTopology` (`0x36c969320`).
5. **Palette Clustering (`clusterColorsAndGeneratePalette` @ `0x36c99b0a0`):** Snaps small segments (`interior < 10`) to the nearest large palette segment if within `-color_cluster_margin`.

---

### Stage 3: `SubPixelSegmenter` & `WeightsFinder` (Active-Set Simplex QP)
1. **Pixel Weight Projection (`WeightsFinder::computePixelF` @ `0x36c9ddbb0`):**
   Collects up to `m <= 9` unique neighbor segment IDs (8- or 24-connected):
   - `m == 1`: pure color, $w_0 = 1$.
   - `m == 2`: analytical regularized line projection onto $c_0 + t(c_1 - c_0)$:
     $$d = c_1 - c_0, \quad t = \frac{\langle p - c_0, d\rangle}{\|d\|_2^2}, \quad w_1 = \operatorname{clip}\left(t + (1 - 2t)\frac{0.01}{\|d\|_2^2 + 0.02},\, 0,\, 1\right), \quad w_0 = 1 - w_1$$
   - `m in [3, 9]`: `setupQP` constructs $H = C^T C + 0.01 I$ and computes its Cholesky factorization; `solveQP` solves $\min_{w} \frac{1}{2}\|Cw - p\|_2^2 + 0.01\|w\|_2^2$ subject to $\sum w_i = 1,\; w_i \ge 0$ via Schur-complement Cholesky active-set iterations, activating a constraint on the most negative weight when $w_k < -0.0001$.
2. **Pixel Reconstruction Cost (`SubPixelSegmentation::computePixelCost`):**
   $$\text{cost}(p) = \|I(p) - I_{\text{mix}}(p)\|_2^2 + p_{\text{low}}\max(0,\, 1 - w_{\text{self}}) + p_{\text{high}}\max(0,\, \epsilon_{\text{self}} - w_{\text{self}})$$
   Default weights: $\epsilon_{\text{self}} = 0.1$, $p_{\text{low}} = 0.01$, $p_{\text{high}} = 1.0$.
3. **Beaches & Anti-Aliasing Shadow/Halo Split (`splitAndMergeBeaches`, `splitAndMergeFlaggedSegmentsFromBlurryImage`):**
   - `splitAndMergeBeaches` absorbs `0`-interior slivers whose 4-neighbor ratio $\le 1.2$ when `new_cost - old_cost < beach_lambda_f` (`1e-5`) without altering topology.
   - `updateAllFeatureVectors` (`0x36c9afdd0`) extracts `42` features per segment (including 10-iteration power-method 1D RGBA PCA residual variance at index `41`/`0x29`), evaluated by `isProbablyShadowingSegment` (`0x36c985b80`) and `isProbablyNotFalsePositive` (`0x36c9859e0`):

```python
def is_probably_shadowing_segment(f: list[float]) -> bool:
    if f[23] >= 0.00402429:
        if f[23] >= 0.0241458 or f[5] >= 0.0473801:
            return False
        if f[22] < 0.0138127:
            return f[39] >= 0.0102382
        return True
    elif f[18] >= 1.5:
        if f[20] >= 0.5:
            if f[19] < 0.5:
                return f[1] < 0.0112894
            if f[41] < 0.449972:
                if f[21] < 0.118876:
                    return f[0] < 41.535
                return f[11] < 5.5
        return False
    else:
        if f[14] >= 1.5:
            if f[5] >= 0.0491163:
                return f[22] >= 0.196468
            return f[20] < 1.5
        return False

def is_probably_not_false_positive(f: list[float], reduce_noise_order: int) -> bool:
    if f[37] >= 3.57554:
        return f[35] < 0.00258463
    if f[28] >= 0.0442212:
        if reduce_noise_order != 0 and f[34] < 0.694472:
            return f[0] >= 3.09081
        return reduce_noise_order == 0
    else:
        if f[39] < 0.00627504 and reduce_noise_order not in (1, 2):
            return f[4] >= 0.934367
        return True
```

---

### Stage 4: `BoundaryTracer` (Topological Graph & Staircase Decimation)
1. **Planar Lattice Enumeration (`enumerateBoundaryNodes` @ `0x36c95a740`) & Contour Tracing (`traceBoundary` @ `0x36c958bc0`):** Locks canvas corner and edge lattice nodes first, then traces closed oriented boundaries per `Region` while populating each `ContourElement`'s `adjacent_region_idx`.
2. **Staircase Pattern Decimation (`removeRedundantNodes` @ `0x36c95b080` & `patternMatch` @ `0x36c958430`):** Matches local turn-bit sequences around non-branching interior nodes against the 6 embedded `.data` bitmasks at `0x36c9e0020`, marking intermediate nodes deleted (`flags |= 0x40`) while keeping anchor nodes (`keep == 1`):

| Pattern | Length `L` | Input Turn Bits (`in`) | Retained Anchor Mask (`keep`, len `L + 1`) | Geometry |
| :---: | :---: | :--- | :--- | :--- |
| 0 | 5 | `00000` | `100100` | Straight axis run (retain every 3rd lattice step) |
| 1 | 9 | `010101010` | `1001001001` | 45-degree diagonal staircase |
| 2 | 9 | `010010010` | `1001001001` | Slope `1:2` staircase |
| 3 | 13 | `1000100010001` | `10000100100001` | Slope `1:4` staircase |
| 4 | 10 | `0010000100` | `10000100001` | Symmetric flat-turn run |
| 5 | 10 | `0101001010` | `00010000100` | Symmetric step run |

---

### Stage 5: `ContourSmoother`, `Optimizer` CG & `GenerativeModel`
1. **Sub-Pixel Initialization (`ContourSmoother::initializeNodePosition` @ `0x36c960240`):**
   Evaluates `WeightsFinder::computePixelF` on the `2x2` surrounding pixels `(i,j), (i+1,j), (i,j+1), (i+1,j+1)`, transforms via the `+-sqrt(2)/2` basis (`0x698..0x6b0`), clamps shifts, and adds uniform noise `+-perturbation_range` (`0.01`):
   $$\Delta x = \operatorname{clip}\left(\frac{\sqrt{2}}{4}\big((w_{10} + w_{11}) - (w_{00} + w_{01})\big),\, -0.333,\, 0.333\right)$$
   $$\Delta y = \operatorname{clip}\left(\frac{\sqrt{2}}{4}\big((w_{01} + w_{11}) - (w_{00} + w_{10})\big),\, -0.333,\, 0.333\right)$$
   Nodes within `1.1` pixels of image margins are registered by `VectorImage::initializeMarginNodes` (`0x36c96b2b0`).
2. **Corner Puncturing (`punctureCorners` @ `0x36c960c50` & `isProbablyPuncturedNode` @ `0x36c985a90`):**
   Evaluates a 7-node contour window into `Vec<double, 21>` (`u[0..20]`) and punctures corners (`node_type = 3`, `ce_flags |= 1`):

```python
def is_probably_punctured_node(u: list[float]) -> bool:
    if u[6] >= 0.611194:
        if u[15] < 0.5:
            return u[6] >= 1.72002
        if (
            u[16] < 0.097537
            and u[6] < 1.42496
            and u[2] >= 0.122841
            and u[0] >= 0.445642
        ):
            return u[8] < 0.0046405
        return False
    else:
        if 0.282594 <= u[6] < 0.483023 and 0.0286571 <= u[0] < 0.322933:
            return u[2] < 0.00209524
        return False
```

3. **Optimization Objective (`ContourSmoother::findPotential` @ `0x36c95f090`, phases `0, 1, 2`):**
   $$E_{\text{total}} = w_{\text{prior}} E_{\text{prior}} + E_{\text{meas}}$$
   - **Small regions (`< 8` pixels):** Uses `findQuadraticPriorPotential` plus area-preservation (`AirPressure`):
     $$E_{\text{area}} = (\text{Area}_{\text{actual}} - N_{\text{pixels}})^2 \cdot w_{\text{prior}} \cdot w_{\text{air\_pressure}}$$
   - **Regular non-punctured contour (`prior_type == 3`, `findAngularPriorPotential` @ `0x36c95e580`):**
     $$E_{\text{ang}} = \sqrt{2 - 2\langle \hat{t}_1, \hat{t}_2 \rangle + 0.001} + w_{\text{len\_pen}}\left(\frac{\|e_2\|_2}{s_2} - \frac{\|e_1\|_2}{s_1}\right)^2$$
   - **Data Measurement Term (`measurement_type`):**
     - `0` (Logo non-AA / Photo): $\sum_i \|p_i - p_i^{(0)}\|_2^2$.
     - `2`: $\sum_i \max(0,\, \|p_i - p_i^{(0)}\|_2 - 0.7)^2$.
     - `1` (Logo AA via **`GenerativeModel`** @ `0x36c97f720..0x36c9826c0`):
       - Exact analytical vector-polygon cell clipping (`dropBreadCrumb` + Shoelace coverage area per pixel cell).
       - Image reconstruction energy: $E_{\text{gen}} = \frac{1}{2} \sum_{x,y} \|I_{\text{orig}}(x,y) - I_{\text{render}}(x,y)\|_2^2$.
       - Winding/inversion check (`checkFlaggedRegionsForInversions`): if $|\sum \Delta\theta - 2\pi| > 0.001$, boosts forces with `anti_inv_pot_meas_scale = 1.5` and `anti_inv_pot_prior_scale = 1.5`.
   - **CG Optimizer (`0x36c9868a0`, `0x36c987090`):** Polak-Ribiere CG with periodic restarts (`cg_iter_for_restart`), step clipping (`cg_max_step_size = 0.3`), and `cg_line_search_type` `0` or `5` (`doQuadraticLineSearch` + `doBacktrackLineSearch2`).

---

### Stage 6: `BezierFitter` & `sla::BezierCurve`
1. **Fragment Initialization & Parameterization (`initializeFragments` @ `0x36c953430`, `computeDataAndTime`):** Splits contour loops between branch/punctured corners into `Fragment` chains and computes cumulative arc-length times $t_j \in [0, 1]$.
2. **Degree-Adaptive Fixed-Ends Fitting (`sla::BezierCurve::fitDataFixedEnds`):**
   Let $k$ be the number of interior contour points strictly between fixed endpoints $P_0$ and $P_3$:
   - **`k < 3` (`1` or `2` pts):** Straight cubic line segment: $P_1 = 0.75 P_0 + 0.25 P_3$, $P_2 = 0.25 P_0 + 0.75 P_3$.
   - **`k == 3`:** Fixed-ends quadratic fit $(P_0, Q_1, P_3)$ elevated to exact cubic.
   - **`k >= 4`:** Regularized fixed-ends cubic least squares solving $(P_1, P_2) \in \mathbb{R}^4$ from $(J^T J + 10^{-10} I)\Delta = -J^T r$ via `blas.dll::dgesv_`.
3. **DP Split/Merge/Swap (`mergeAndSwapLoop` @ `0x36c957790`):** Advances `stat_thresh` geometrically from `stat_thresh_initial` to `stat_thresh_final` across `max_iterations` (`20` or `10`), iteratively merging (`computeMergeMetric`) and sliding breakpoints (`computeSwapMetric`, `computeDislikeOf`).
4. **Tangent Continuity (`BezierFitter::findPotential` @ `0x36c9554d0`):** At smooth (non-punctured) curve joins (`!(ce_flags & 1)`), penalizes unit-tangent discrepancy $\|\hat{t}_{\text{end}} - \hat{t}_{\text{start}}\|_2^2 \cdot w_{\text{tan}}$.

---

### Stage 7: `Exporter` & `SvgWriter`
1. **`generateCompoundCurves` (`0x36c97c0d0`):** Walks `parent_region_id` links (`Region::child_regions`) and groups shared-boundary curve chains into opposing closed subpaths (SVG compound holes).
2. **`groupRegionsByColor` (`0x36c9797c0`):** Groups `Region` paths by identical `Color4<uint8>` values when color-grouping mode is enabled in `Exporter::writeW` (`0x36c979ed0`).
3. **`SvgWriter` (`0x36c9d8540..0x36c9d8f50`):**
   - Emits `<svg width="{W_pt}pt" height="{H_pt}pt" viewBox="0 0 {W} {H}" ...>`.
   - Writes `<path fill="#rrggbb" ...>` with hairline seam compensation (`stroke="#rrggbb" stroke-width="0.09375"`) when stroke mode (`+0x30 == 0`) is off to seal sub-pixel AA gaps.
   - Writes `opacity="1.00"` when `alpha >= 251` (`0xfb`), else `opacity="%.2f"` (`alpha / 255.0`).
   - Serializes path segments with `M x y`, `C c1x c1y c2x c2y x y`, and `L x y`.

---

## 5. Precision Integration Roadmap for `kurva_core/` & `rust_robust/`

Mapping each binary component to existing `D:\project\kurva-python-lab` modules cleanly separates exact geometric behavior from modern Oklab/NN upgrades:

| `engine_project.dll` Stage | Target Module in `kurva-python-lab` | Implementation Plan & Acceleration Notes |
| :--- | :--- | :--- |
| **Stage 0 (`Preprocessor`)** | `kurva_core/color/spaces.py`, `kurva_core/color/signal.py` | Add premultiplied RGBA + background flatten option, exact 5x5 Gaussian (`sigma=0.75`), nearest-center downsampler (`W*H >= 200k -> 150k`), plus `EdgeImage` and `SignalImage` (`map1`, `map2`). |
| **Stage 1 (`Classifier` & `Palette`)** | `kurva_core/inference/profile_presets.py`, `profile_router.py`, `oklab_quantizer.py` | Embed all 10 `.apf` presets (`P0-P9`) and custom slider equations, port the 20-feature extractor + `classify_image_type`, and integrate 16-bin 26-peak histogram initialization + 62-feature `classify_palette_mode` (upgradeable to perceptual Oklab distance). |
| **Stage 2 (`PixelSegmenter`)** | `kurva_core/topology/watershed.py`, `regions.py` | Support Potts region merging with geometric `lambda` schedule, `size_penalty`, topology-preserving guards (`wouldChangeTopology`, `swapWouldChangeTopology`), and optional diagonal extrusions. |
| **Stage 3 (`SubPixelSegmenter`)** | `kurva_core/topology/subpixel_psf_renderer.py`, `kurva_core/solver/` | Port `WeightsFinder` (`m=1`, `m=2`, `m in [3,9]` Cholesky simplex QP), beach split, 42-feature PCA extractor + `is_probably_shadowing_segment` / `is_probably_not_false_positive`; accelerate inner `m <= 9` stack-allocated Cholesky QP in **`rust_robust/src/lib.rs`**. |
| **Stage 4 (`BoundaryTracer`)** | `kurva_core/topology/dcel.py`, `planar_graph.py` | Integrate exact lattice node enumeration and `removeRedundantNodes` with the 6 periodic staircase bitmasks. |
| **Stage 5 (`ContourSmoother` + `GenerativeModel`)** | `kurva_core/topology/curve_smoother.py`, `kurva_core/solver/subpixel_lbfgs.py` | Port `2x2` weighted shift initialization (`+-sqrt(2)/4`, clip `0.333`), `is_probably_punctured_node`, `AngularPrior` + `AirPressure` (`< 8` px), and move the hot inner loop of **Shoelace breadcrumb cell-clipping** (`E_gen` + analytical gradient + CG step) into **`rust_robust/src/lib.rs`** (zero Python dependencies beyond PyO3 + existing `robust` crate). |
| **Stage 6 (`BezierFitter`)** | `kurva_core/topology/bezier_fitter.py`, `kurva_core/solver/mdl_dp.py` | Align chord-length parameterization, `fitDataFixedEnds` degree rules (`k<3`, `k=3` quad elevation, `k>=4` damped cubic), geometric `stat_thresh` merge/swap passes, and unit-tangent join penalty. |
| **Stage 7 (`Exporter`)** | `kurva_core/serialize/containment.py`, `svg_export.py` | Preserve containment-based compound hole paths and offer optional hairline seam `stroke-width="0.09375"` for anti-aliased Logo SVG output. |
