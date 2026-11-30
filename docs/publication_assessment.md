# AxMAC: publication-readiness assessment

Written 28 Nov 2026 from a literature and venue search done in one session, and
updated the same day after the team uploaded 12 full texts (Section 9) (web search,
arXiv full texts, publisher and conference pages). Every source below was found and
checked in that session. The **Access** column says how much of each source was actually
read: *full text* (read or text-extracted), *partial* (some sections), *abstract/record*
(abstract, index record or official page only). Conclusions that rest only on abstracts
are marked as such. Sources not in `docs/REFERENCES.md` must be read in full before they
are cited in a paper (project rule).

---

## 1. Verdict in one paragraph

The work is a **solid, honest, fully reproducible engineering study**, but in its current
form it is **not sufficient for a reputed journal** (IEEE TCAS-I/II, TVLSI, TCAD, Elsevier
Integration) and would be a **weak, high-risk submission to a mainstream conference**.
The search found prior work for each of the three claimed contributions:

- **The single truncation knob:** it was already published in 2010 (the broken-array
  multiplier's vertical break level).
- **Truncated-multiplier sweeps in a systolic DNN array:** these were published in 2025,
  with a much larger evaluation.
- **The headline analysis finding** (error weighted by the workload's input distribution
  predicts quality, including on a Gaussian filter): this was published in 2019.
- **The open-flow characterization:** a useful reproducibility contribution, but on its
  own it is not research novelty.

There is a **publishable paper inside this project**, but it needs a sharper question
and a larger experiment (Section 6). **Update (same day):** Phase 3 has started that
programme. The 527-design results in **Section 10** make a conference paper realistic;
a journal still needs CIFAR-10, power and timing-driven synthesis. The realistic near-term outputs are:
- an arXiv preprint plus the open repo (free, now);
- a 4-page conference paper (NEWCAS 2027, deadline 8 Feb 2027; or AICAS 2027,
  13 Apr 2027) after the improvements in Section 6.

---

## 2. What we claim vs. what already exists

### 2.1 "One parameter N covers the whole truncation range"

| Prior work | What it does | Access |
|---|---|---|
| Mahdiani, Ahmadi, Fakhraie, Lucas, "Bio-inspired imprecise computational blocks for efficient VLSI implementation of soft-computing applications," *IEEE TCAS-I* 57(4), 2010 | Broken-Array Multiplier (BAM). Described by the same first author in arXiv:1812.08430: "the number and position of the omitted hatched cells depend on two imprecision parameters: Horizontal Break Level (HBL) and Vertical Break Level (VBL) … all cells which fall above/right-side of the dashed line are omitted." VBL with HBL = 0 is a one-parameter low-column truncation, swept as a design knob since 2010. | arXiv:1812.08430 full text; the TCAS-I original **not read** |
| Zervakis, Frustaci, Spantidi, Anagnostopoulos, Amrouch, Henkel, "Leveraging highly approximated multipliers in DNN inference," *IEEE Access* 13, 47897–47911 (2025), doi:10.1109/ACCESS.2025.3550520 (our REFERENCES [8]) | "The Truncated Approximate Multiplier is composed by pruning the hardware resources that form the m least significant columns." Sweeps m. They report: a TPU-like systolic array (16 to 64 wide) with a control-variate correction column; Synopsys DC, 14 nm, PrimeTime power; 6 CNNs on CIFAR-10/100; up to about 42% power and 31% average area saving for truncation. | Sections I–III full; the rest only as a summary |
| Du, Ni, Liu, Peng, Li, Mao, Yu, "A low-power DNN accelerator with mean-error-minimized approximate signed multiplier," *IEEE OJCAS* (2024), doi:10.1109/OJCAS.2023.3279251 | Truncates the lower columns of a signed 8-bit multiplier, adds error compensation, and uses it as the PE of a systolic accelerator (VGG-16). | abstract/record |
| Gu, Lin, Lin, "A low-power and high-accuracy approximate multiplier with reconfigurable truncation," *IEEE Access* (2022), IEEE Xplore 9785598 | Run-time reconfigurable truncation, selected with a configuration word. | abstract/record |
| Afzali-Kusha et al., X-Dadda, *IEEE TVLSI* 28(5), 2020 (our [2]); TPU-Gen (our [3]) | Accuracy-configurable Dadda multipliers and parameterized approximate PEs. | already cited |
| Schulte and Swartzlander 1993 (our [7]) | Truncation with a correction constant. Our "N = 4 + 12" reconstruction of Rather Design 1 is exactly this idea. | already cited |

**Assessment:**
- A compile-time sweep of a single truncation depth is **not new**. The BAM did it in
  2010.
- Zervakis et al. 2025 runs the same knob inside a systolic DNN array, with a stronger
  evaluation: more networks, harder datasets, a commercial flow and a correction scheme.
- Our "full sweep where related work reports a few points" framing would not survive
  review. Reviewers in this area know BAM and EvoApproxLib.

### 2.2 "Fully open, reproducible sky130 flow"

| Prior work | What it does | Access |
|---|---|---|
| MulApprox (github.com/RatkoFri/MulApprox) | A library of about 13 published approximate multipliers with an OpenROAD flow. `utils/OpenROAD/config.mk` sets `PLATFORM = nangate45` (not sky130). | repo README and config read |
| axc-simulator, CSER-UFT (Zenodo doi:10.5281/zenodo.23427697, 2026) | Software only, no paper found. Yosys + ABC → sky130_fd_sc_hd (tt) + OpenSTA. Sweeps truncated and LOA designs at every k (756 configurations). Evaluates LeNet-5/MNIST, ResNet-8/CIFAR-10, a Gaussian 3×3 filter, Sobel and sharpening with PSNR/SSIM. **This is the closest match to our toolchain and workloads.** No metric-vs-quality predictor study was found in its README. | README (truncated at about 40k characters) |
| Praneel-1G/dadda-approx-multiplier (GitHub, no paper) | Approximate Dadda on ORFS sky130hd, 65,536-vector exhaustive stimulus, OpenSTA power, "application-level evaluation". | README |
| manish23345/approx-sobel-vlsi (GitHub, student project) | OpenLane + sky130 for exact vs OSA/ETAI multipliers in Sobel. It makes the same "operand characteristics decide the error" observation for one image. | README |
| OpenACM, arXiv:2601.11292 (2026) | Open-source approximate CiM compiler on OpenROAD + FreePDK45. | search record |

**Assessment:**
- The search found **no peer-reviewed paper** doing exactly our sky130 + Yosys + OpenSTA
  characterization of a truncation sweep plus baselines plus application metrics.
- Several open repositories already do most of it, one of them (axc-simulator) with a
  larger design space.
- "Every number is regenerated by `make all`" is good practice and a real strength for
  an artifact-evaluation badge or a tools/workshop paper. It is **not a research
  contribution** for a journal.
- Do not claim the open-PDK space is unoccupied (the project rules already forbid this).

### 2.3 "Which error metric predicts application quality?"

This is the project's actual research question, and the one most anticipated by prior
work.

| Prior work | Finding | Access |
|---|---|---|
| Vasicek, Mrazek, Sekanina, "Automated circuit approximation method driven by data distribution," *DATE* 2019, 96–101, doi:10.23919/DATE.2019.8714977 (arXiv:1903.04188) | Defines **WMED**, MED weighted by the application's input distribution, which is essentially our wMED. Includes a **Gaussian filter** case study and explains why: "Gaussian filters employ a k × k-pixel filtering window with many close-to-zero coefficients … If results of approximate multiplication by these coefficients are almost exact … then the quality of filtering is higher." Compared against truncated and broken-array multipliers. MNIST MLP / SVHN LeNet-5. Synopsys DC 45 nm. | **full text** |
| Liu, Han, Wang, Mao, Jiang, "An architectural error metric for CNN-oriented approximate multipliers," arXiv:2408.12836 (2024) | **1,481** 8×8 multipliers (500 from EvoApprox8b). Pearson correlation of 13 metrics (ER, ME, MRE, MED, MRED, VarE, …, WCE, WCRE) with CNN accuracy (VGG/ResNet, CIFAR and ImageNet). ME (bias) correlates best. Proposes a distribution-aware metric (AME) that predicts accuracy within about 3%. | partial (Sections I–IV verbatim, tables extracted) |
| Mo, Wu, Jiang, Ma, Lombardi, Han, Liu, "Learning the error features of approximate multipliers for neural network applications," *IEEE Trans. Computers* 73(3), 842–856 (2024), doi:10.1109/TC.2023.3345163 | Dropout feature ranking; names ME, MED and ER as the most informative features for NN accuracy. | abstract/record |
| Ansari, Mrazek, Cockburn, Sekanina, Vasicek, Han, "Improving the accuracy and hardware efficiency of neural networks using approximate multipliers," *IEEE TVLSI* 28(2), 317–328 (2020) | Approximate multipliers can *improve* MNIST accuracy (noise as regularizer); variance-type metrics matter. | abstract/record |
| Alahakoon, Saadat, Jayasinghe, Parameswaran, arXiv:2512.06537 (Dec 2025) | Analytical model: GEMM distortion is "dominated by the multiplier's mean error (bias)". | abstract |
| Masadeh, Hasan, Tahar, "Error analysis of approximate array multipliers," arXiv:1908.01343 (2019 technical report) | Error is strongly input-dependent; the average metric hides input clusters with PSNR below 25 dB. | full text (HTML) |
| Sun, Yu, Halak, Kazmierski, "A method for swift selection of appropriate approximate multipliers for CNN hardware accelerators," *ISCAS* 2024, doi:10.1109/ISCAS58744.2024.10558159 | Multiplier selection guidance for CNN accelerators. | record only (manuscript restricted) |

**Assessment of our analysis against this literature:**
- **"Workload-weighted error ranks designs best" (wMED ρ ≥ 0.99):** this confirms
  Vasicek et al. 2019, which studied the same mechanism on the same kind of filter. It
  is a **replication, not a discovery**, and the paper must say so.
- **"ER ranks image smoothing best among uniform metrics":** this is interesting but
  **likely confounded**.
  - 12 of the 17 designs come from one family whose metrics all rise together with N.
  - The baseline designs whose errors sit outside the workload's operands produce ties
    at "identical output".
  - At n = 17 with this structure, a different pool could reorder the metrics. Liu et
    al. (n = 1,481) and Mo et al. both find **ME (bias)** strongest for CNNs. Our CNN
    correlations (ρ ≤ 0.65, most designs within noise) can neither support nor refute
    that.
- **"EDmax-and-frequency correlates negatively":** this follows from how truncation
  works (the count falls 4× per step of N). It is an artifact of the pool, not evidence
  about the metric in general. It also does **not** test Rather et al.'s claim: their
  claim concerns *sharpening and edge detection*, which we did not run.
- **Novelty of the analysis as it stands:** low. Its value is as an independent
  replication on an open flow.

### 2.4 Terminology problem: "precision-scalable"

- In this literature, "precision-scalable MAC" means **run-time selectable operand
  bit-width** (2–8 bit). See Camus, Mei, Enz, Verhelst, "Review and benchmarking of
  precision-scalable multiply-accumulate unit architectures for embedded neural-network
  processing," *IEEE JETCAS* 2019 (abstract/record), and the follow-up taxonomy
  arXiv:2108.04773.
- Our N is a **compile-time** truncation, so the current title would mislead reviewers.
- Use "accuracy-configurable" or "parameterized truncated" instead.

### 2.5 Patents

- **US 11662981 B2**, "Low-power programmable truncated multiplication circuitry"
  - Alibaba Group Holding; inventors Wei Han, Fei Sun, Shuangchen Li.
  - Filed 28 Sep 2020, granted 30 May 2023; Google Patents lists it as active.
  - Claim 1 covers programmable **MSB** truncation of partial products, with a
    control register and modes; LSB truncation is in dependent claims. It names NN
    accelerators in the description.
  - Read: description partly verbatim; claims from a summary only.
- Fixed LSB-column truncation dates back at least to 1993 (Schulte & Swartzlander), so
  plain compile-time truncation is long in the public domain. **This is not legal
  advice**; no freedom-to-operate search was done. Patent risk matters only for
  commercial use, not publication.

---

## 3. What is genuinely ours (and defensible)

1. **A bit-exact, exhaustively verified, fully open characterization chain**, checked at
   every level:
   - RTL against the model on 65,536 pairs × 13 N;
   - the MAC PE and the 4×4 systolic array;
   - 35 gate-level netlists against their LUTs;
   - 8 baselines against their authors' own models;
   - `make all` reproduces 259 files byte-identically.

   Most published approximate-multiplier papers verify much less than this.
2. **The same identical flow applied to published baselines** (EvoApproxLib, TruMD). It
   shows that EvoApproxLib designs optimized for 45 nm lose most of their area advantage
   after re-synthesis to sky130 (evo_1446 +9.0% area, evo_JQQ −6.3%). This is a
   **useful and under-reported caution about portability across libraries** and is
   worth a focused study (Section 6).
3. **The Rather et al. Design 1 reconstruction**: plain N = 4 truncation plus a constant
   +12 reproduces their EDmax = 37 for 256 pairs.
   - **Update (full text read, Section 9):** their Table 5 gives MED = 7.85 and
     NMED = 0.00012 for Design 1. Our reconstruction gives MED = 7.8516 and
     NMED = 0.000121 (`results/error_metrics_baselines.csv`). Their text says Design 1
     removes the hardware of the four least significant product bits P0–P3. So
     **three statistics plus the stated structure agree**.
   - That is strong circumstantial evidence. It is still not proof: their paper
     prints no LUT, and their circuit is an FPGA LUT/Carry4 netlist. Do not claim
     equivalence without their RTL or LUT; ask the authors.
   - Design 2 (MED 15.44; EDmax 62 for 64 pairs; P0–P4 removed plus a "carry
     propagation" for P4) is **not** reproduced by any simple variant we tried
     (`N = 5` with some column-4 terms kept, plus a constant 0–129).

---

## 4. Is the current work enough? Critical gaps

| Gap | Why a reviewer will object |
|---|---|
| Novelty (Section 2) | Truncation sweep: BAM 2010, Zervakis 2025. Workload-weighted metric: Vasicek 2019. |
| Small, unbalanced design pool (17, 12 from one family) | Spearman ρ on n = 17 with one dominant family is not convincing; the closest prior work uses n = 1,481. |
| Rather et al.'s claim not actually tested | Their claim is about sharpening/edge detection; we tested smoothing only. |
| Easy CNN workload (LeNet/MNIST) | Reviewers expect at least CIFAR-10 with ResNet; most designs sit within noise on MNIST. |
| Unsigned-only multiplier with sign handled outside | Real int8 accelerators use signed weights; the CNN uses a sign-magnitude workaround. |
| Pre-layout, single corner, area-oriented mapping, delay non-monotonic in N | Delay and power claims are weak; the timing curves are dominated by ABC mapping noise. |
| Unit-delay gate simulation for power (no glitches) | Power differences between designs may be biased. |
| No error compensation | Truncation without bias correction is a known straw man. Constant correction is free and changes the ranking (our own reconstruction gains about 5 dB). |
| No comparison with a commercial flow | "Open-flow numbers are trustworthy" is asserted, not shown. |

---

## 5. Venues (checked 28 Nov 2026)

**About "without publication charges":**
- IEEE and Elsevier **hybrid** journals cost nothing if you do **not** choose open access.
  Elsevier's pricing page states: "Authors publishing in hybrid journals can publish
  under the subscription model at no cost."
- IEEE's author centre says "there is no cost for publishing with IEEE", **but**
  "Overlength page charges are mandatory and separate from the Open Access fees". Stay
  within the page limit.
- Conferences charge **author registration**, which is effectively mandatory.
- ACM moved to full open access on 1 Jan 2026. Authors from non-participating
  institutions pay an APC; reduced 2026 rates are $250 (members) and $350 (non-members),
  and waivers are limited. Check whether IIIT Dharwad is an ACM Open participant before
  choosing an ACM venue.

### Journals (IEEE 2026 APC list, dated 2026-07-30, read from the official PDF)

| Journal | Model | OA fee (optional) | Pages before overlength | Overlength charge | Fit |
|---|---|---|---|---|---|
| IEEE TCAS-II (Express Briefs) | Hybrid | $2,800 | not given in the extracted row; the TCAS-II guide targets 5 pages | not given in the extracted row; check the TCAS-II guide | Good fit for a sharpened 5-page brief |
| IEEE Embedded Systems Letters (LES) | Hybrid | $2,800 | 4 | $125/page (also stated on the ESL author page; 8 pages maximum; video abstract required) | Good fit for a short letter |
| IEEE TVLSI | Hybrid | $2,800 | 9 (regular), 4 (brief) | amount unclear in the extracted text; check the TVLSI author page | Needs the full Section 6 programme |
| IEEE TCAS-I | Hybrid | $2,800 | 11 | $125/page | Needs the full programme |
| IEEE TCAD | Hybrid | $2,800 | 9 | $175/$110 | Tools/methodology angle |
| IEEE JETCAS | Hybrid | $2,800 | 11 | $125/page | Special issues only |
| IEEE Trans. Computers | Hybrid | $2,800 | 12 | $220/page | Metric-analysis angle (where Mo et al. published) |
| IEEE Access, IEEE OJCAS | **Fully OA** | $2,160 (mandatory) | – | – | **Not free** |
| Scientific Reports (where Rather et al. published) | Fully OA | mandatory APC (amount not checked) | – | – | **Not free** |
| Elsevier *Integration, the VLSI Journal*; *Microelectronics Journal* | Reported as hybrid by third-party listings | – | – | – | **Not verified**: ScienceDirect blocked automated access (HTTP 403). Check the journal's "Publishing options" page in a browser. |

Indexing: IEEE Transactions and Letters are in IEEE Xplore and are generally indexed in
Scopus and Web of Science, but Clarivate and Scopus were **not checked in this session**.
Confirm in the Scopus source list and the Clarivate Master Journal List before
submitting.

### Conferences (official calls read)

| Venue | Deadline | Format | Status |
|---|---|---|---|
| ISCAS 2027 (Bordeaux, 6–9 Jun 2027) | 13 Oct 2026 | – | **missed** |
| **NEWCAS 2027** (Cork, 20–23 Jun 2027) | **8 Feb 2027** (site opens 1 Dec 2026) | 4 pages + 1 page of references, IEEE format; tracks include "Digital & Embedded Circuits & Systems" and "EDA, CAD & Design Tools" | **Best near-term target** |
| **AICAS 2027** (Hangzhou, 20–22 Sep 2027) | **13 Apr 2027** (EasyChair page; one third-party site says 20 Apr) | 5 pages (5th for references), double-blind; IEEE Xplore | Good target for the CNN-accelerator framing |
| VLSID 2027 (Bengaluru, 2–6 Jan 2027) | main-paper deadline not found; the tape-out contest closed 30 Sep 2026 | – | Almost certainly missed; aim for VLSID 2028 (typically mid-year) |
| ISVLSI 2027 | not announced (the 2026 deadline was 15 Apr 2026) | – | Watch ieee-isvlsi.github.io |
| WOSET (open-source EDA workshop) | no 2025 or 2026 edition is listed on woset-workshop.github.io | – | Not currently available |
| arXiv (cs.AR) | any time | – | Free; first-time submitters may need an endorsement |

---

## 6. What would make it publishable (prioritized)

1. **Reframe the contribution.** Drop "novel sweep" and "precision-scalable". Two
   defensible framings:
   - **(a) Portability study:** "Do approximate-multiplier PPA and error-to-quality
     rankings survive a change of cell library and flow?" Re-characterize a large
     EvoApproxLib set (hundreds of 8-bit unsigned designs, plus BAM HBL×VBL grid,
     compensated truncation, DRUM, Mitchell) on sky130 with the open flow. Compare the
     rankings with EvoApproxLib's published 45 nm numbers (Kendall τ). Our evo_1446 and
     evo_JQQ result is the motivating example. **No peer-reviewed study of exactly this
     was found**, but search more (Scopus/IEEE Xplore) before claiming it.
   - **(b) Replication / matters-arising:** test Rather et al.'s EDmax-frequency claim
     on *their* workloads (sharpening, edge detection), with their designs (request RTL
     or LUTs) and a large pool. Report whether it holds.
2. **Scale the design pool** from 17 to at least 200, spanning families, so rank
   correlations mean something. Use bootstrap confidence intervals and leave-one-family-out
   validation.
3. **Add the metrics prior work found important**: ME (bias), VarE, RMSE, WMED (cite
   Vasicek 2019), AME (cite Liu 2024). Report Pearson and Spearman.
4. **Workloads**: signed-kernel sharpening and edge detection; a standard image set (e.g.
   Kodak or BSDS) instead of 2 images; ResNet-20 on CIFAR-10 at minimum; signed int8.
5. **Hardware rigor**:
   - timing-driven synthesis, or iso-delay comparison;
   - OpenROAD place-and-route with parasitics for a subset of designs;
   - at least two corners;
   - glitch-aware power (SDF-annotated simulation).
6. **Add bias compensation per N** (one constant): a cheap and expected baseline.
7. **Optional but valuable**: run a subset through Synopsys DC/PrimeTime (college lab)
   to show whether open-flow rankings match commercial ones. That directly supports
   framing (a).

Estimated effort for a NEWCAS-level 4-page paper: items 1(a), 2, 3 and 6 (the flow and
LUT machinery already exist, so this is mostly compute time and analysis).
A journal (TCAS-II brief or ESL letter) needs items 1–6.

---

## 7. Research summary (for an abstract, after the improvements)

> Approximate multipliers are usually characterized with commercial tools on one cell
> library and ranked by uniform-input error metrics. We present an open, bit-exact,
> fully reproducible characterization flow (Yosys, OpenSTA, SkyWater 130 nm) that
> verifies every design from RTL to gate level. We apply it to a parameterized truncated
> Dadda family and published EvoApproxLib and TruMD multipliers inside a MAC unit and a
> 4×4 systolic array. Re-synthesized on sky130, two EvoApproxLib multipliers lose their
> area advantage (+9.0% and −6.3% vs. exact). Consistent with Vasicek et al. (DATE
> 2019), uniform-input error metrics rank the designs' image-filter quality less well
> than error weighted by the workload's operand distribution (Spearman ρ ≥ 0.99, 17
> designs). [Claims to extend after Section 6: pool size, CIFAR-10, sharpening/edge,
> cross-library ranking stability.]

Only the numbers already in `results/` appear above. Everything in brackets is future
work.

---

## 8. Papers that could not be read in full (please download and upload)

> **Status 28 Nov 2026:** rows 1–5, 7, 8 and 10–13 were uploaded to `reference_papers/` and
> read (Section 9). **Still needed:** row 6 (Du et al., OJCAS 2024) and row 9 (Sun et al.,
> ISCAS 2024).

| # | Title | Authors | DOI / link | Why it matters |
|---|---|---|---|---|
| 1 | Design of high-performance, accurate, and approximate Dadda-tree multipliers for image processing applications | A. A. Rather, B. Khurshid, S. A. Banday, A. A. Algarni (*Sci. Rep.* 15, 41338, 2025) | doi:10.1038/s41598-025-25239-2 · https://www.nature.com/articles/s41598-025-25239-2 | Key reference. nature.com redirected to a login page in this session, so their exact claim and workloads could not be re-checked. |
| 2 | Bio-inspired imprecise computational blocks for efficient VLSI implementation of soft-computing applications | H. R. Mahdiani, A. Ahmadi, S. M. Fakhraie, C. Lucas (*IEEE TCAS-I* 57(4), 2010) | search the title on IEEE Xplore (DOI not verified in this session) | Original BAM: the earliest one-knob column truncation found. |
| 3 | Learning the error features of approximate multipliers for neural network applications | H. Mo, Y. Wu, H. Jiang, Z. Ma, F. Lombardi, J. Han, L. Liu (*IEEE TC* 73(3), 2024) | doi:10.1109/TC.2023.3345163 | Feature ranking of error metrics vs NN accuracy: direct prior art for our analysis. |
| 4 | An architectural error metric for CNN-oriented approximate multipliers | A. Liu, J. Han, Q. Wang, Z. Mao, H. Jiang (2024) | https://arxiv.org/abs/2408.12836 | 1,481-multiplier metric correlation study; Sections V–VIII not fully read. |
| 5 | A low-power and high-accuracy approximate multiplier with reconfigurable truncation | F.-Y. Gu, I.-C. Lin, J.-W. Lin (*IEEE Access*, 2022) | https://ieeexplore.ieee.org/document/9785598 | Run-time truncation knob. |
| 6 | A low-power DNN accelerator with mean-error-minimized approximate signed multiplier | L. Du, L. Ni, X. Liu, G. Peng, K. Li, W. Mao, H. Yu (*IEEE OJCAS*, 2024) | doi:10.1109/OJCAS.2023.3279251 | Column truncation plus compensation in a systolic PE. |
| 7 | Leveraging highly approximated multipliers in DNN inference | G. Zervakis et al. (*IEEE Access* 13, 2025) | doi:10.1109/ACCESS.2025.3550520 · https://arxiv.org/abs/2412.16757 | Same knob (m columns) in a systolic array; results sections only summarized. |
| 8 | Improving the accuracy and hardware efficiency of neural networks using approximate multipliers | M. Ansari et al. (*IEEE TVLSI* 28(2), 2020) | https://www.fit.vut.cz/research/publication-file/c161464/280222/08863138.pdf | Which error features matter for NN accuracy. |
| 9 | A method for swift selection of appropriate approximate multipliers for CNN hardware accelerators | P. Sun, H. Yu, B. Halak, T. Kazmierski (*ISCAS* 2024) | doi:10.1109/ISCAS58744.2024.10558159 · https://eprints.soton.ac.uk/488054 | Multiplier selection guidance (manuscript restricted). |
| 10 | AxSA: on the design of high-performance and power-efficient approximate systolic arrays | H. Waris, C. Wang, W. Liu, F. Lombardi (*J. Signal Process. Syst.*, 2020/21) | doi:10.1007/s11265-020-01582-7 | Approximate systolic arrays. |
| 11 | A comparative evaluation of approximate multipliers | H. Jiang, C. Liu, N. Maheshwari, F. Lombardi, J. Han (NANOARCH 2016; venue not confirmed in this session) | http://www.ece.ualberta.ca/~jhan8/publications/Multiplier%206.10%20CameraReady.pdf | Truncated/BAM evaluation with image applications. |
| 12 | Approximate multiplier induced error propagation in deep neural networks | A. M. H. H. Alahakoon, H. Saadat, D. Jayasinghe, S. Parameswaran (arXiv, 2025) | https://arxiv.org/abs/2512.06537 | Bias dominates accuracy loss; abstract only. |
| 13 | Review and benchmarking of precision-scalable multiply-accumulate unit architectures for embedded neural-network processing | V. Camus, L. Mei, C. Enz, M. Verhelst (*IEEE JETCAS*, 2019) | https://infoscience.epfl.ch/record/273529 | Defines "precision-scalable" (terminology conflict). |

Read in full this session (no upload needed): Vasicek et al. DATE 2019 (arXiv:1903.04188);
Masadeh et al. (arXiv:1908.01343); Mahdiani et al. "Soft Realization" (arXiv:1812.08430).

---

## 9. Update: the 12 uploaded full texts (read 28 Nov 2026)

The team uploaded 12 papers to `reference_papers/`. Their text was extracted with
`pdftotext` and the relevant sections were read. These were not uploaded:
- Du et al. (OJCAS 2024) and Sun et al. (ISCAS 2024) are still abstract/record only.
- Krishna et al. is new: it was not on the list, but was uploaded.

| Paper | What the full text says that matters for us | Changes the verdict? |
|---|---|---|
| **Rather et al., Sci. Rep. 2025** (our key reference) | FPGA only (Artix-7, Vivado 2022.2), with VHDL using LUT6_2/Carry4 primitives. "Precision scaling" = "removal of hardware corresponding to the LSBs": Design 1 drops P0–P3, Design 2 drops P0–P4 plus a carry fix for P4. Their Table 5 gives MED 7.85 and 15.44. The EDmax-frequency claim rests on **three designs**: Design 1, Design 2 and AXM-8_1. It comes from one sentence comparing PSNR on smoothing (cameraman), sharpening (one MR image, "Meningioma") and edge detection (one MR image, "Glioma"; Gaussian then horizontal/vertical filters). It is an observation, not a tested hypothesis. | **Strengthens** framing 1(b): the claim is anecdotal (n = 3), so a large-pool test is a genuine contribution. Their MR images are not public. |
| **Mahdiani et al., TCAS-I 2010** | BAM on a **carry-save array** multiplier with HBL and VBL break levels. Synthesized at 0.13 µm with Leonardo Spectrum. Error and area are studied as functions of HBL/VBL. | Confirms Section 2.1: the one-knob column truncation is 2010 prior art. |
| **Zervakis et al., IEEE Access 2025** | Truncated multiplier with m ∈ [5, 7] dropped columns, plus perforated and recursive multipliers. Unsigned 8×8 MACs in 16×16 to 64×64 systolic arrays, with an extra "MAC+" column for control-variate correction. Synopsys DC (compile_ultra, DesignWare), 14 nm, **iso-delay** comparison, PrimeTime power from back-annotated Questasim simulation. Six CNNs on CIFAR-10/100. Truncated array: area saving up to 39% (31% on average) and power saving up to 41.9%. | Confirms Section 2.1. It also shows what a strong evaluation looks like: iso-delay, back-annotated power, CIFAR. |
| **Mo et al., IEEE TC 2024** | Library of **over 1,200** multipliers (500 EvoApprox8b plus about 700 others). Dropout feature ranking. The three most informative features are **bias (μE), MED and ER**. They use them to classify and predict NN accuracy loss. | Confirms Section 2.3. Our "ER ranks best" (Milestone 2) is consistent with them, so it is not new. |
| **Liu et al., arXiv 2024** | **1,481** 8×8 unsigned multipliers. Pearson correlation with VGG/ResNet accuracy (CIFAR-10/100, ImageNet). Among the metrics, "ME shows the strongest correlation". The proposed AME is a data-distribution-weighted error expectation, and they note that the uniform-input assumption does not hold for CNN layers. | Confirms that distribution-weighted error is known (as is Vasicek 2019). |
| **Alahakoon et al., arXiv 2025** | Analytical: GEMM distortion is "predominantly governed by the multiplier's mean error (bias)", with ImageNet error injection and an FPGA case study. | Same direction: bias matters most for DNNs. |
| **Ansari et al., TVLSI 2020** | Approximate multipliers can improve MNIST/SVHN accuracy (by up to 0.63%). Identifies the error features that predict NN accuracy and trains a predictor. | Prior art for "which features matter"; cite it. |
| **Gu et al., IEEE Access 2022** | Run-time adjustable truncation plus an error-compensation circuit. Design Compiler, UMC 0.18 µm, PrimeTime PX. Per-layer configuration in CNNs. | Run-time truncation exists; our compile-time N is a subset. |
| **Krishna et al., arXiv:2510.22674 (2025)** | **Signed** Baugh-Wooley 8-bit multiplier with sign-focused compressors. "The lower N − 1 columns of the partial product matrix is truncated, followed by an error compensation mechanism". Edge detection. Synopsys DC, UMC 90 nm. | Further prior art for truncation plus compensation in edge detection, and a model for a signed extension. |
| **Jiang et al., comparative evaluation** | Reviews and compares approximate multipliers, including truncation and BAM. Synopsys DC with STM 28 nm and PrimeTime-PX. Image sharpening with PSNR. | Standard reference for the sharpening workload; cite it for the method. |
| **Waris et al., JSPS 2021 (AxSA)** | Approximate systolic arrays for matrix multiplication. Synopsys VCS/DC on the 45 nm NanGate open cell library. DCT case study. | Prior art for approximate systolic arrays. |
| **Camus et al., JETCAS 2019** | "Precision-scalable MAC" = run-time-selectable 2–8-bit precision, benchmarked in a commercial 28 nm process. | Confirms the terminology problem (Section 2.4). |

**Net effect on the verdict:** unchanged. The papers confirm every prior-art statement in
Sections 2.1–2.4. They add one important nuance:
- Rather et al.'s EDmax-frequency claim rests on three designs and two non-public MR
  images.
- Testing it on hundreds of designs and several images is a legitimate replication
  contribution.
- That is framing 1(b), and Phase 3 (Section 10) now does it.

---

## 10. Phase 3 results: the improvements, started (28 Nov 2026)

Code is in `study/` (see `study/README.md`); every number below comes from
`results/study/*.csv`, regenerated by `make -f study/Makefile all`. Flow and corner are
the same as Milestone 2: Yosys 0.33 + OpenSTA 3.1.0, sky130_fd_sc_hd tt 25 °C 1.80 V,
`mul_wrap` with input/output flops, pre-layout, 10 ns clock.

### 10.1 Done (items 2, 3, 6 and part of 1, 4 of Section 6)

| Item | Status |
|---|---|
| Pool ≥ 200 designs | **632 designs, 527 unique functions, 7 families** (`pool.csv`) |
| Verification | RTL vs LUT **637/637 PASS** (65,536 pairs each, incl. 5 exact EvoApprox8b seeds); EvoApprox LUTs vs the library's published MAE/WCE **536/536** (`verification.csv`) |
| Extra metrics | ME, VarE, RMSE, WCRE, and workload-weighted wMED / wME / wMSE per workload |
| Workloads | smoothing, Rather-style sharpening, **signed Laplacian sharpening**, Sobel **edge detection** on 11 images; Rather's denoise case; MNIST LeNet int8 (all 10,000 test images) |
| Statistics | Spearman + Kendall, 2,000-resample bootstrap CI, leave-one-family-out, partial Spearman given MED, matched pairs (MED within 5 %) |
| Bias compensation | `comp_N*` family: truncation N plus C = round(mean dropped value) |
| sky130 area/delay for the whole pool | `ppa.csv` (633 designs); our N=0, N=4, N=8, evo_1446 and evo_JQQ reproduce the Milestone 2 numbers exactly |
| Portability vs published 45 nm | `portability.csv` |

Problems found and handled:
- **EvoApprox8b's plain `.v` files are corrupted upstream.** In 408 of 500 files the
  cell names are undefined because a text replacement was applied twice. We used the
  clean `_pdk45.v` netlists with behavioural cell models, and checked every one
  against the C model.
- **One EvoApproxLib design is degenerate.** mul8u_E9R has an almost constant
  output; it synthesizes to tie cells only, so it has no delay value.
- **The Rather-style sharpening is not an independent workload.** It is computed as
  2I − smooth(I), and only the smoothing multiplies, so its error is the negated
  smoothing error and it ranks designs exactly like smoothing. The signed Laplacian
  workload was added for that reason.

### 10.2 Findings

**F1. Rather et al.'s EDmax-frequency claim is not supported at scale**
(`rather_test.csv`, `metric_correlation.csv`; 527 designs, 11 images):
- **EDmax_count correlates *negatively* with quality loss on every image workload.**
  Spearman ρ ranges from −0.54 to −0.64, and the sign is the same inside every
  family.
- **It stays negative after controlling for MED.** The partial ρ given MED is −0.22
  to −0.39.
- **EDmax × count (EDmax_freq) is close to zero.** |ρ| ≤ 0.22 on the image
  workloads.
- **Matched pairs come out at chance.** For designs with MED within 5 % of each
  other, the one with fewer EDmax occurrences has the better quality in 41–58 % of
  pairs, depending on the workload. Several of those intervals fall on the "wrong"
  side of 50 %.
- **The claim rested on three designs.** Rather et al. compared their two designs
  with AXM-8_1 on two MR images that are not public; with hundreds of designs the
  pattern does not generalize. Our workloads are open substitutes for theirs, not
  the same images.

**F2. Workload-weighted error ranks designs best on every filter**
(this replicates Vasicek et al. 2019, it does not discover anything):

| Workload | Best metric | Spearman ρ |
|---|---|---|
| smoothing | wMED / \|wME\| | 0.96 |
| Laplacian sharpening | wMED / wMSE | 0.98 |
| denoise | wMED / wMSE | 0.98–0.99 |
| (any of these) | best uniform metric (MED / MRED / ER) | 0.82–0.89 |

**Edge detection is the exception:**
- ER is the best metric (ρ = 0.78), ahead of wMED (0.66).
- A plausible reason is that a uniform bias cancels in Sobel's differences. This is
  our interpretation; it has not been tested separately.

**F3. Uniform bias correction is a trap for real workloads:**
- **It looks free on uniform inputs.** Adding the constant C costs no area (within
  ±1.4 % at N = 2–10). It halves MED, and 73 % of the comp designs lie on the
  pool-wide sky130 MED-vs-area Pareto front. On smoothing it gains up to +10.6 dB
  PSNR (at N = 5).
- **But it hurts wherever operands are often zero:**
  - **MNIST:** 48 % of products have a zero activation (after ReLU), yet the
    multiplier still adds C. The workload-weighted error rises 1.5–2.6×, and the
    top-1 drop goes from 0.22 to 1.40 pp at N = 8 and from 1.14 to 12.3 pp at N = 9.
  - **Sobel:** the zero-weight taps add 3C to each gradient, so edge PSNR collapses
    (0.2 dB at N ≥ 8).
- **Only the workload-weighted metric sees this.** Uniform MED cannot. This is a
  concrete, easily explained reason for using workload-weighted error, and a design
  rule: gate the constant when an operand is zero. That gating is not yet tested.
- Note: comp_N4 (C = 12) is exactly the Rather Design 1 reconstruction (MED 7.85).

**F4. Portability: rankings survive, Pareto labels do not:**
- **Rankings are stable across technologies.** Our sky130 area vs the published
  45 nm area gives Spearman 0.95 for EvoApprox8b (500 designs) and 0.985 for Lite
  (36); delay gives 0.95 and 0.86.
- **Savings rarely change sign.** Compared with each library's **own** exact
  circuits in both technologies, a design that saves area at 45 nm costs area on
  sky130 for only 1/500 (8b) and 2/36 (Lite).
- **Pareto-front membership does not carry over** (MED vs area, 423 unique 8b
  designs):
  - only 15 of 37 published-Pareto designs remain Pareto on sky130 (Jaccard 0.21);
  - within a 5 % area tolerance the overlap is 0.56;
  - a null model that adds only the observed re-synthesis scatter (σ ≈ 0.11 in
    log-area) gives Jaccard 0.14 (90 % range 0.04–0.17).
- **What that means:** the reshuffle is what ordinary cross-library scatter
  produces. "Pareto-optimal in library X" should not be reused in library Y without
  re-characterization.
- **Correction to Milestone 2.**
  - The earlier "evo_1446 +9.0 % area" compared against *our* exact Dadda
    (1,774 µm²). Against EvoApproxLib's own exact circuit re-synthesized on sky130
    (mul8u_1JFF, 1,952 µm²), evo_1446 still saves 0.9 %, against 3.7 % at 45 nm.
  - The size of a saving depends on the reference circuit. Section 3 item 2 and
    the report should say "+9.0 % vs our exact Dadda".

**F5. MNIST is too easy to rank designs:**
- 407 of 527 designs are within ±0.1 pp of exact int8.
- Every metric reaches ρ ≤ 0.49.
- \|ME\| has ρ = 0.005, unlike Liu et al. and Mo et al., who found the bias
  strongest.
- A likely reason is that our sign-magnitude MAC makes the bias of positive- and
  negative-weight products cancel. Liu et al. used unsigned weights, and so does
  their AME.
- This needs CIFAR-10 / ResNet before any claim.

### 10.3 Updated verdict

- **The work has moved from "not publishable" to "a defensible 4–5-page conference
  paper is now within reach".** The most defensible framing is a large-pool
  **replication and stress test**:
  - (i) Rather et al.'s EDmax-frequency claim is not supported (F1);
  - (ii) workload-weighted error predicts filter quality (F2, replicating Vasicek
    2019 with ~30× more designs);
  - (iii) uniform bias correction is harmful when operands are often zero (F3);
  - (iv) Pareto labels do not port across libraries (F4).
- **It is still not journal-ready.** That still needs:
  - CIFAR-10 / ResNet-20 with signed int8;
  - timing-driven or iso-delay synthesis, power for the pool (`make -f study/Makefile
    power`, slow) and at least one more corner;
  - a zero-gated bias-correction variant;
  - ideally Rather et al.'s actual Design 1/2 LUTs.
- **Remaining risks:**
  - EvoApprox8b is 80 % of the pool. Leave-one-family-out ranges are reported for
    every ρ, and the sign of F1 holds inside every family.
  - The image set is 11 skimage images, not a standard benchmark set.

### 10.4 Next steps (in order)

1. Zero-gated bias correction (`C` only when a ≠ 0 and b ≠ 0): a small change to
   `rtl/approx_mul_mask.sv` and `study/pool.py`.
2. Power for the pool (`make -f study/Makefile power JOBS=14`; several hours).
3. CIFAR-10 ResNet-20, signed int8; re-run F1, F2 and F5.
4. Timing-driven synthesis or an iso-delay comparison; ss/ff corners.
5. Email Rather et al. for the Design 1/2 RTL or LUTs.
6. Draft the NEWCAS 2027 paper (deadline 8 Feb 2027): title along the lines of
   "Does the worst-case error frequency predict image quality? A 527-multiplier
   open-flow study".

### 10.5 Draft abstract (numbers from `results/study/`; replaces Section 7)

> Approximate multipliers are usually ranked by uniform-input error metrics, and a recent
> study suggested that image quality tracks the maximum error distance and how often it
> occurs. We test these practices on 527 distinct 8×8 unsigned multipliers from seven
> families. The families are EvoApprox8b, EvoApproxLib, column truncation with and
> without a bias constant, BAM-style masks, perforation and operand truncation.
> Every design is verified exhaustively from RTL and re-synthesized with an open
> sky130 flow. On smoothing, signed sharpening, edge detection and denoising across
> 11 images, the frequency of the maximum error is negatively correlated with quality
> loss (Spearman ρ −0.54 to −0.64), including after controlling for mean error. Error
> weighted by the workload's operand distribution ranks designs best on filters
> (ρ 0.96–0.99, versus 0.82–0.89 for the best uniform metric). A constant bias
> correction halves the uniform mean error at no area cost, yet degrades CNN accuracy
> because 48 % of the products have a zero operand. Compared with the published 45 nm
> data, area rankings survive the change of library (ρ = 0.95), but Pareto-front
> membership does not (Jaccard 0.21).

Wording rule: the abstract contains no "first" or "novel"; F2 must be presented as a
replication of Vasicek et al. 2019.

---

## 11. Next steps carried out (28 Nov 2026, second session)

All numbers below are from `results/study/*.csv`. The flow is unchanged unless stated.

### 11.1 Zero-gated bias correction (`compz` family)

`rtl/approx_mul_mask.sv` gained a parameter `ZG`: the constant is added only when
a ≠ 0 and b ≠ 0. The 12 new designs pass the exhaustive RTL check
(**649/649 PASS** overall); the pool is now 644 designs, 538 unique.

| N | design | area µm² | MED | smooth dB | edge dB | MNIST drop pp |
|---|---|---|---|---|---|---|
| 6 | trunc | 1277 | 80.2 | 31.5 | 32.6 | 0.00 |
| 6 | +C | 1270 | 41.8 | 41.6 | 13.3 | 0.00 |
| 6 | +C zero-gated | 1305 | 41.1 | 43.1 | 32.3 | 0.01 |
| 8 | trunc | 802 | 448 | 19.6 | 27.3 | 0.22 |
| 8 | +C | 801 | 200 | 23.1 | 0.2 | 1.40 |
| 8 | +C zero-gated | 841 | 197 | 24.1 | 25.7 | 0.38 |
| 9 | trunc | 584 | 896 | 15.4 | 28.2 | 1.14 |
| 9 | +C | 591 | 398 | 14.8 | 0.2 | 12.29 |
| 9 | +C zero-gated | 621 | 391 | 15.6 | 26.7 | 2.44 |

**What zero gating changes:**
- **Edge detection recovers** to the plain-truncation level, for +2–7 % area.
- **MNIST still prefers plain truncation at N = 8–9.**
- **Signed Laplacian (weights 16 and 128):** plain truncation at N ≤ 4 is *exact*
  on this workload, because those weights have no low bits; any constant only adds
  error there.
- **Lesson:** the right correction depends on the operand distribution. This is
  F3 strengthened.

### 11.2 Power and corners for the whole pool

`make -f study/Makefile power` gives:
- **power for all 649 timeable circuits:** gate-level simulation with image
  stimulus, every output checked against the LUT;
- **delay at the ss_100C_1v60 and ff_n40C_1v95 corners**, re-timing the
  tt-mapped netlist.

Results:
- **Matches Milestone 2:** our N = 4 and N = 8 power is identical to Milestone 2
  (202.189 and 116.99 µW).
- **Delay ranking across corners:** tt vs ss gives Spearman ρ = 0.999, and tt vs ff
  gives 0.998. Corners change absolute delay, not the ranking.
- **Power ranking vs published 45 nm:** ρ = 0.98 for EvoApprox8b (500 designs) and
  0.97 for Lite (35).

### 11.3 Timing-driven / iso-delay synthesis

**Getting it to work:**
- Yosys 0.33 ignores `abc -D` when a liberty file is given (confirmed: identical
  netlist).
- An explicit ABC script works: `map -D`, `upsize`, `dnsize`.
- ABC cannot read a liberty path that contains a space, so the run uses a temp
  copy.
- `flow/synth.tcl` now takes an optional `ABC_SCRIPT`; the default flow is
  unchanged (`results/ppa_n0.csv` is byte-identical).

**Results at a 2.5 ns target:**
- **The exact Dadda closes at 3.07 ns**, against 4.19 ns default, for 1,858 vs
  1,774 µm².
- **Only 270 of 538 approximate designs reach that period.** By family:
  - truncation 75 %, BAM-style 68 %, operand truncation 100 %;
  - EvoApprox8b 49 % (median area +7.8 %);
  - EvoApproxLib 31 % (median area +23 %).
- **Truncation keeps its savings at equal speed:** N = 8 saves 56.7 % area at
  iso-delay, against 54.8 % default.
- **Saving rankings, default vs iso-delay:** Spearman 0.87 for area and 0.96 for
  power.

**What it means:** evolved circuits optimized for power and area pay more to meet a
timing target. This strengthens F4: *hardware rankings are robust to library and
corner, less so to the timing constraint.*

### 11.4 Other items
- **Email to Rather et al.:** drafted in `docs/email_rather_et_al.md`, not sent.
- **Paper draft:** `paper/main.tex` (IEEEtran, NEWCAS format, 4 pages plus
  references; compile on Overleaf, since there is no LaTeX on this machine).
- **REFERENCES.md:** refs 23–33 added, all read in full.

### 11.5 CIFAR-10 (ResNet-8, int8)

**Setup** (`study/cifar.py`):
- ResNet-8 (16/32/64 channels), trained in float for 30 epochs on CPU:
  **85.28 %** top-1.
- Post-training int8 with BN folded: **84.25 %** on the first 2,000 test images.
- Evaluated designs: 215 in total — every non-EvoApprox8b unique design plus 100
  EvoApprox8b designs stratified by MED.
- The same 2,000 images for every design, so comparisons are paired. The full test
  set would take about 2 h of CPU time.

**Results:**
- **The designs separate well:** only 43 of 215 are within ±0.5 pp of exact,
  against 413 of 538 within ±0.1 pp on MNIST.
- **Metric ranking:**
  - wMSE ranks best: ρ = **0.973** (CI 0.960–0.981; leave-one-family-out
    0.949–0.978);
  - then MRED 0.944, wMED 0.932, MED 0.891;
  - |ME| reaches only 0.61; ER 0.64.
- **EDmax_count is again negative** (ρ = −0.59). EDmax×count is about 0 (0.14).
- **Bias-correction trap on CIFAR-10:**

| N | trunc | +C | +C zero-gated |
|---|---|---|---|
| 6 | 1.3 pp | **30.2 pp** | 0.8 pp |
| 8 | 58.8 pp | 74.4 pp | 64.8 pp |

**What it means:**
- The CIFAR results confirm F1 (no EDmax-frequency effect), F2 (workload weighting
  ranks best, now also for a CNN) and F3 (constant correction harmful, zero gating
  fixes most of it).
- F5 is resolved: the CNN rankings are informative once the task is harder than
  MNIST.
- The weak |ME| (against Liu et al.) remains to be explained. Our hypothesis is
  that the sign-magnitude MAC cancels the bias, which could be tested with an
  unsigned/offset weight encoding.

### 11.6 Updated verdict

- **The NEWCAS 2027 paper is now complete in substance.** `paper/main.tex` contains
  all the results. Remaining before submission:
  - add the guide/instructor as co-author if appropriate;
  - compile on Overleaf and trim to 4 pages;
  - confirm the two standard references (CIFAR, ResNet);
  - add the repository link.
- **For a journal (TCAS-II brief), still needed:**
  - place-and-route for a subset of designs;
  - SDF-annotated (glitch-aware) power;
  - the unsigned-weight CNN variant (to settle the |ME| question);
  - the full 10,000-image CIFAR test set;
  - ideally Rather et al.'s Design 1/2 LUTs.

## 12. Phase 3 follow-up (30 Nov 2026)

### 12.1 CIFAR-10 weight encoding

The offset run finished for the same 215 designs and first 2,000 CIFAR-10 test
images as the sign-magnitude run. Both encodings give an exact int8 baseline
of 84.25%. Offset encoding sends `w + 128` to the unsigned multiplier and
subtracts `128 × a` exactly for activation `a`. The two paths agree with exact
arithmetic but accumulate approximation errors differently.

| N = 6 variant | Sign-magnitude loss (pp) | Offset loss (pp) |
|---|---:|---:|
| Plain truncation | 1.30 | 74.50 |
| Fixed correction | 30.25 | 70.25 |
| Zero-gated correction | 0.75 | 3.70 |

In the offset run, 179 of 215 designs lose more than five points. The largest
positive observed metric correlation is for absolute workload-weighted bias
(`abs_wME`, Spearman 0.646, 95% bootstrap interval 0.526–0.746). Workload-weighted
MSE falls from 0.973 with sign-magnitude to 0.605 with offset (interval
0.486–0.706). The intervals for the two offset metrics overlap. This shows
that encoding matters for both accuracy and the observed metric ranking.
Uniform absolute bias reaches 0.578 in the offset run.

See `results/study/cifar_offset_accuracy.csv` and
`results/study/metric_correlation.csv`. The accuracy comparison uses a fixed
subset from one model checkpoint. The weighted metrics use operand histograms
from the exact model on the first 500 test images.

### 12.2 Sky130 place-and-route subset

OpenROAD routed 24 registered multiplier designs at the typical corner with a
10 ns clock constraint. The flow built the clock tree, repaired hold timing,
and extracted routed parasitics with OpenRCX. Each design had zero violations
in the detailed router and positive setup and hold slack. The worst setup and
hold margins across the subset were 2.635 ns and 0.279 ns. On every routed
netlist, all 5,008 simulated products matched the reference LUT and every pin
was annotated for power estimation.

| Post-route metric | Exact | N = 8 truncation | Reduction |
|---|---:|---:|---:|
| Standard-cell area (µm²) | 2,810.2 | 1,492.7 | 46.88% |
| Minimum clock period (ns) | 4.510 | 3.540 | 21.50% |
| Estimated power at 100 MHz (µW) | 435.34 | 203.50 | 53.25% |

The pre- to post-route Spearman correlations were 0.993 for cell area, 0.997
for minimum period, and 0.922 for estimated power. See `results/study/pnr.csv`.
The unit-delay power baseline uses routed-netlist activity and extracted wire
capacitance.

### 12.3 SDF-timed switching and power

The same 24 routed designs were simulated at 100 MHz for 5,000 measured
cycles using the same image stimulus. OpenSTA produced typical SDF delays
from the routed netlist and OpenRCX SPEF. Icarus Verilog 13 back-annotated the
propagation and interconnect delays. When the SDF exporter emitted several
unconditional records for one pin pair, we averaged the typical rise and
fall delays separately. Tied branches settle before measurement. Dynamic
output aliases retain each extracted branch delay in the simulation netlist.

All 24 simulations matched the reference LUT for all 5,008 checked outputs,
and OpenSTA accounted for activity on every pin. An exact-design control
with all propagation delays set to zero had no off-clock combinational
transitions or pulse edges. SDF-timed total power was
0.12–11.37% higher than the unit-delay estimate (median 3.68%). The exact
design rose from 435.34 to 460.58 µW. At N = 8 it rose from 203.50 to
204.95 µW, keeping a 55.5% power reduction versus the exact design. This is a
typical-corner estimate with post-route timing and extracted loads. Physical
sign-off remains open. See `results/study/glitch_power.csv`.

### 12.4 Full CIFAR-10 test set

Both encodings were evaluated on all 10,000 test images with the same 215
multiplier designs and ResNet-8 checkpoint. The exact int8 result was 85.03%
for both encodings, against 85.28% for float. Every design reproduced its
previous accuracy on the first 2,000 images.

| N = 6 variant | Sign-magnitude loss (pp) | Offset loss (pp) |
|---|---:|---:|
| Plain truncation | 2.90 | 75.03 |
| Fixed correction | 30.32 | 71.56 |
| Zero-gated correction | 1.07 | 3.50 |

The median loss was 10.27 points with sign-magnitude and 74.97 with offset.
132 designs lost more than 5 points with sign-magnitude, compared with 180
with offset. The workload-weighted MSE correlation was 0.98 in sign-magnitude
and 0.684 in offset. Absolute workload-weighted bias reached 0.724 in offset.
See `results/study/cifar_full_accuracy.csv`,
`results/study/cifar_offset_full_accuracy.csv`, and
`results/study/metric_correlation.csv`.
