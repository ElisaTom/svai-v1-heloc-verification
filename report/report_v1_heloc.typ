#let accent = rgb("#1d3557")
#let subtle = luma(110)

#set document(
  title: "Empirical falsification and formal verification of neural networks on the FICO HELOC dataset",
  author: "Elisa Tomasi",
)

#set page(
  paper: "a4",
  margin: (x: 1.35cm, y: 1.30cm),
  columns: 2,
  numbering: "1",
  number-align: right,
  footer: context [
    #set text(size: 7.5pt, fill: subtle)
    #h(1fr)
    #counter(page).display("1 / 1", both: true)
  ],
)

#set columns(gutter: 12pt)

#set text(
  font: "New Computer Modern",
  size: 9.25pt,
  lang: "en",
  hyphenate: true,
)

#set par(
  justify: true,
  leading: 0.64em,
  spacing: 0.76em,
)

#show table: set par(justify: false)

#show heading.where(level: 1): it => block(
  above: 1.35em,
  below: 0.90em,
  sticky: true,
  text(size: 10.5pt, weight: "bold", fill: accent, it.body),
)

#show heading.where(level: 2): it => block(
  above: 1.10em,
  below: 0.80em,
  sticky: true,
  text(size: 9.4pt, weight: "bold", fill: accent.darken(10%), it.body),
)

#show figure.caption: it => block(
  width: 98%,
  text(size: 7.4pt, fill: luma(50))[#it],
)

#let booktable(columns: auto, align: left, ..args) = {
  set text(size: 7.2pt)
  table(
    columns: columns,
    align: align,
    stroke: (x, y) => (
      top: if y == 0 { 0.85pt + accent } else if y == 1 { 0.5pt + accent } else { none },
      bottom: 0.85pt + accent,
    ),
    inset: (x: 3.5pt, y: 3.2pt),
    ..args
  )
}

// Title and Abstract spanning both columns
#place(
  top + center,
  scope: "parent",
  float: true,
  [
    #align(center)[
      #text(size: 12.6pt, weight: "bold", fill: accent)[
        Empirical falsification and formal verification of neural networks on the FICO HELOC dataset
      ]
      #v(0.18em)
      #text(size: 8.4pt, fill: luma(65))[
        Elisa Tomasi #h(0.55em) | #h(0.55em) Safe and Verified AI, Track V1 (Level A)
      ]
      #v(0.22em)
      #line(length: 100%, stroke: 0.65pt + accent.lighten(45%))
    ]
    #v(0.14em)
    #block(
      fill: luma(248),
      stroke: (left: 1.5pt + accent),
      inset: (x: 8pt, y: 5pt),
      width: 100%,
    )[
      #set text(size: 8.0pt)
      *Abstract.* This report studies adversarial falsification and formal verification of two ReLU credit-scoring networks on the FICO HELOC dataset under a fixed budget of 128 activation units: `MLP-Shallow` (`[64, 64]`, 72.09% test accuracy) and `MLP-Deep` (`[32, 32, 32, 32]`, 71.28% test accuracy). Across a stratified 100-profile benchmark, five property families (`P1a`, `P1b`, `P2a`, `P2b` and `P3a/b/c`) and both per-feature financial steps and isotropic boxes, $alpha,beta$-CROWN resolves 75/76 incomplete unknowns and reduces the certified-to-PGD radius gap to grid-tight spacing on 98/98 Shallow and 97/98 Deep falsified instances. Layer-wise ReLU diagnostics reveal a depth crossover: interval methods (`IBP`, `CROWN-IBP`) suffer exponential wrapping across four layers on `MLP-Deep`, whereas linear back-substitution (`CROWN`, $alpha$-CROWN) benefits from the narrower 32-neuron first layer of `MLP-Deep` to obtain tighter bounds, though at a higher per-call root and branching cost. An audit of real delinquency labels and high-risk boxes shows why `P3a/b` verify while `P3c` fails only on unrealistic out-of-distribution corners.
    ]
    #v(0.35em)
  ],
)

= 1. Data preparation, models and label audit

== 1.1 Dataset preprocessing and architectures

The FICO HELOC dataset (`heloc_dataset_v1.csv`) contains 10,459 home-equity credit applications described by 23 numerical and ordinal bureau features and a binary 24-month target `RiskPerformance` (`Bad` $= 0$, `Good` $= 1$). Following domain semantics, 598 rows containing code `-9` (no credit bureau record) are dropped, leaving 9,861 valid records (4,733 `Good`, 48.0%; 5,128 `Bad`, 52.0%). A stratified 70/15/15 split (`seed = 0`) gives 6,902 training (3,313 `Good`, 3,589 `Bad`), 1,479 validation (710 `Good`, 769 `Bad`) and 1,480 test records (710 `Good`, 770 `Bad`).

Special codes `-7`, `-8` and `9` are imputed strictly from training statistics so no test information leaks into preprocessing: `MSinceMostRecentDelq` maps `-7` (never delinquent) to the training maximum (`83.0`) and `-8` to the median (`14.0`); `MSinceMostRecentInqexcl7days` maps `-8` (no usable inquiries) to the training maximum (`24.0`) and `-7` (inquiry within 7 days) to the median (`0.0`); `NumInstallTradesWBalance` maps `-8` to `0.0`; `NetFractionInstallBurden` maps `-8` to `0.0` when `NumInstallTradesWBalance` $= -8$ and to `74.0` otherwise; remaining `-8` entries take valid-value training medians; and `MaxDelq2PublicRecLast12M` maps code `9` (two never-delinquent rows) to `7.0` so the ordinal scale spans $[0, 7]$. A min-max scaler fit on training inputs maps all features to $[0, 1]^23$, with validation and test splits clipped to $[0, 1]$.

Under a fixed budget of 128 ReLU units, `MLP-Shallow` ($23 -> 64 -> 64 -> 2$, 5,826 parameters) and `MLP-Deep` ($23 -> 32 -> 32 -> 32 -> 32 -> 2$, 4,002 parameters) are trained using Adam (`lr` $= 10^(-3)$, weight decay $10^(-3)$, batch size 128, cross-entropy loss, early stopping patience 20, `seed = 0`). Both networks reach nearly the same test accuracy (72.09% vs 71.28%) and agree on 97.43% of test predictions (70.41% both correct), with ONNX export discrepancies below $4.2 times 10^(-7)$ logits (Table 1a).

#figure(
  placement: top,
  scope: "parent",
  grid(
    columns: (1.03fr, 0.97fr),
    gutter: 8pt,
    [
      #booktable(
        columns: (1.42fr, auto, auto, auto),
        align: (left, right, right, right),
        [*Metric (`n = 1,480` test)*], [*Shallow*], [*Deep*], [*Unit*],
        [Hidden widths], [`[64, 64]`], [$[32] times 4$], [128 ReLUs],
        [Trainable parameters], [5,826], [4,002], [weights],
        [Best epoch / run], [35 / 55], [29 / 49], [epochs],
        [Test accuracy], [72.09%], [71.28%], [1,067 vs 1,055],
        [ROC-AUC / F1 (`Good`)], [0.786 / 0.701], [0.783 / 0.698], [score],
        [Mean test margin], [0.675], [0.649], [logit diff],
        [ONNX max logit diff], [$3.58 times 10^(-7)$], [$4.17 times 10^(-7)$], [abs error],
      )
    ],
    [
      #booktable(
        columns: (1.62fr, auto, auto, auto),
        align: (left, right, right, right),
        [*Delinquency condition*], [*Clean n*], [*Good (n)*], [*Good rate*],
        [`MaxDelq12M` $= 0$ (derog.)], [334], [91], [27.25%],
        [`MaxDelq12M` $<= 2$ (90+d)], [440], [126], [28.64%],
        [`NumTrades90Ever` $>= 3$], [305], [88], [28.85%],
        [`PctTradesNeverDelq` $<= 50$], [166], [26], [15.66%],
        [Test `MaxDelq12M` $<= 2$], [74], [25], [33.78%],
        [`P3` core pool (all splits)], [68], [9], [13.24%],
        [`P3` core pool (train / test)], [52 / 10], [7 / 2], [13.5% / 20.0%],
      )
    ],
  ),
  caption: [(a) Architecture and test performance of the two 128-ReLU networks. (b) Observed `Good` ground-truth labels among applicants with severe historical delinquency.],
)

== 1.2 Delinquency label audit

Because `RiskPerformance` records whether an applicant stays current over the 24 months after the bureau snapshot, severe past delinquency does not always produce a `Bad` label (Table 1b). Across the clean dataset, 27.25% of derogatory records (`MaxDelq2PublicRecLast12M` $= 0$) and 28.85% of records with at least three 90+ days past-due trades carry `Good` labels.

Inside the `P3` core high-risk pool (`ExternalRiskEstimate` $<= 55$, `PercentTradesNeverDelq` $<= 75$, `MaxDelq2PublicRecLast12M` $<= 4$, `NetFractionRevolvingBurden` $>= 60$), 9 out of 68 real profiles (13.24%: 7/52 train, 0/6 validation, 2/10 test) are labeled `Good`, including training record `#2007` (`ExternalRiskEstimate = 34`, 33% never-delinquent, code `0`, 100% revolving burden, 7 trades 90+ days past due). Yet both networks predict `Bad` on all 68/68 real profiles in this pool (100%). Thus, the verification failure on `P3c` in Section 4 is not caused by real delinquent applicants, but by out-of-distribution (OOD) corners inside the 23D box.

= 2. Formal properties and financial scaling

For an input $x_0 in [0, 1]^23$ with reference class $c = hat(y)(x_0) in {0, 1}$ and logit vector $f(x) in RR^2$, the linear margin is $m_c (x) = f_c (x) - f_(1-c) (x) = C_c f(x)$, where $C_1 = [-1, 1]$ and $C_0 = [1, -1]$. Each specification is a Hoare triple ${phi.alt(x)} thin y <- f(x) thin {psi(y)}$, checked via unsatisfiability of $phi.alt(x) and y = f(x) and not psi(y)$. In binary classification, targeted and untargeted robustness coincide mathematically, so the credit-risk distinction is preserved by separating `Good` $->$ `Bad` flips (denial) from `Bad` $->$ `Good` flips (unwarranted approval).

Because an isotropic $ell_infinity$ radius $epsilon$ shifts features unevenly in real units ($epsilon = 0.05$ moves `ExternalRiskEstimate` by 3.05 points vs `MSinceOldestTradeOpen` by 40.05 months), a normalized per-feature step vector is defined and scaled by an integer factor $s >= 0$:
$ epsilon_i (s) = (s dot Delta_i^("raw")) / (x_(i, max)^("train") - x_(i, min)^("train")) $
yielding $B(x_0; epsilon(s)) = [x_0 - epsilon(s), x_0 + epsilon(s)] inter [0, 1]^23$. Continuous boxes soundly over-approximate integer counts, while the two ordinal delinquency codes (`MaxDelq2PublicRecLast12M`, `MaxDelqEver`) are frozen ($Delta_i^("raw") = 0$) in `P1` per-feature sweeps, leaving 21 active coordinates vs 23 in isotropic boxes (Table 2).

Five property families are tested on $[0, 1]^23$:
- *`P1a` (local stability):* $forall x in B(x_0; epsilon), m_c (x) > 0$, swept across per-feature $s in {1..5}$ and isotropic $epsilon in {0.005, 0.01, 0.015, 0.02, 0.03, 0.04, 0.05, 0.075, 0.10, 0.15}$.
- *`P1b` (margin preservation):* $forall x in B(x_0; epsilon), m_c (x) > delta$ with $delta = 0.5$ (probability $>= 62.25\%$) at $s = 1$ and $epsilon = 0.02$. At $epsilon = 0$, 66/100 profiles pass on `MLP-Shallow` and 65/100 on `MLP-Deep` (50/100 at $delta = 1.0$).
- *`P2a` (mutable-only):* perturbs only the 9 short-term mutable features while fixing all 14 historical, aging and score features, at $s = 1$ and $epsilon = 0.05$.
- *`P2b` (one-sided directional):* on the 40 `good_correct` profiles, increases `ExternalRiskEstimate` up to $+0.30$ ($+18.3$ pts) and decreases `NetFractionRevolvingBurden` up to $-0.30$ ($-39.3$ pp) with the other 21 features fixed, checking $m_("Good") (x) > 0$ (single-input directional preservation rather than two-input monotonicity).
- *`P3a/b/c` (high-risk safety):* enforces $f_("Bad") (x) - f_("Good") (x) > 0$ on the four core high-risk constraints, with the remaining 19 coordinates spanning the training high-risk pool ($n = 52$) interquartile range (`P3a`, mean width 0.200), 10th–90th percentile box (`P3b`, width 0.274) or full $[0, 1]$ bounds (`P3c`, width 0.923).

#figure(
  placement: top,
  scope: "parent",
  booktable(
    columns: (1.76fr, auto, auto, auto, auto, auto, auto),
    align: (left, right, right, right, right, right, right),
    [*Feature (representative subset)*], [*Train range*], [*$Delta_i^("raw")$*], [*$epsilon_i (1)$*], [*Iso $0.05$*], [*PGD `G` $->$ `B`*], [*PGD `B` $->$ `G`*],
    [`ExternalRiskEstimate` (score pts)], [$[33, 94]$], [1.0], [0.0164], [3.05], [-2.69], [+2.47],
    [`MSinceOldestTradeOpen` (months)], [$[2, 803]$], [12.0], [0.0150], [40.05], [-32.18], [+29.68],
    [`AverageMInFile` (months)], [$[4, 322]$], [6.0], [0.0189], [15.90], [-16.15], [+14.84],
    [`NumSatisfactoryTrades` (count)], [$[0, 78]$], [1.0], [0.0128], [3.90], [-2.69], [+2.47],
    [`PercentTradesNeverDelq` (%)], [$[0, 100]$], [2.0], [0.0200], [5.00], [-5.38], [+2.89],
    [`MSinceMostRecentDelq` (months)], [$[0, 83]$], [3.0], [0.0361], [4.15], [-8.08], [+4.74],
    [`MaxDelq2PublicRecLast12M` (code)], [$[0, 7]$], [0.0 (frozen)], [0.0000], [0.35], [+0.00], [+0.00],
    [`MaxDelqEver` (code)], [$[2, 8]$], [0.0 (frozen)], [0.0000], [0.30], [+0.00], [+0.00],
    [`NumInqLast6M` (count)], [$[0, 29]$], [1.0], [0.0345], [1.45], [+2.69], [-1.45],
    [`NetFractionRevolvingBurden` (%)], [$[0, 131]$], [3.0], [0.0229], [6.55], [+8.08], [-6.95],
    [`NetFractionInstallBurden` (%)], [$[0, 471]$], [5.0], [0.0106], [23.55], [-5.05], [-1.94],
    [`NumBank2NatlTradesWHighUtil` (cnt)], [$[0, 18]$], [1.0], [0.0556], [0.90], [+2.69], [-1.50],
  ),
  caption: [Per-feature normalized steps $epsilon_i (1)$, isotropic $epsilon = 0.05$ raw equivalents and mean signed PGD shifts in real units at the first falsifying step (`MLP-Shallow`, per-feature sweep; full 23-feature table in `output/results/per_feature_eps_table.csv`).],
)

= 3. Benchmark and empirical falsification

== 3.1 Benchmark design and gradient masking

A stratified sample of 100 concordant test profiles is selected: 40 `good_correct` (20 near, 20 far), 40 `bad_correct` (20 near, 20 far), 10 false positives (5 near, 5 far) and 10 false negatives (5 near, 5 far), stratified by consensus-margin quartiles (correct `Q25` near `0.73–0.74`, error `Q75` near `-0.40`). By construction, this benchmark has an 80% clean accuracy ceiling, distinct from the 72.09% and 71.28% full test accuracies.

The attack suite (`FGSM`, `PGD-20`, `PGD-50` with 50 restarts, cross-model `Transfer PGD-50` and 500-sample `Random` search) is validated on a 2D toy linear box (PGD hits `-0.200`, FGSM stops at `+0.100`) and via three gradient-masking checks across all 7 main budgets: (1) PGD-50 matches or beats FGSM everywhere (at $epsilon = 0.10$: 79 vs 77 Shallow, 75 vs 72 Deep); (2) white-box PGD always beats transfer PGD-50 and random search (49–50/100 at $epsilon = 0.10$); and (3) unbounded PGD at $epsilon = 1.0$ falsifies 100/100 profiles. Falsification counts rise monotonically across all $s$ and $epsilon$.

== 3.2 Moderate accuracy and boundary proximity

Because good and bad borrowers overlap heavily across features, both models reach moderate clean accuracy (71–72%) and place many applicants near the decision boundary with small clean margins. Certified and empirical radii are therefore small near the boundary, reflecting genuine model sensitivity rather than verifier looseness alone. Spearman correlation between clean margin and first falsifying radius reaches $rho = 0.964$ (Shallow) and $rho = 0.957$ (Deep, $p < 10^(-53)$) on isotropic boxes, and $rho = 0.909$ (Shallow) and $rho = 0.910$ (Deep) on per-feature scales.

All 50/50 `near50` profiles flip by $s = 2$ (isotropic median $epsilon^* = 0.015$ Shallow, $0.020$ Deep), whereas `far50` profiles resist up to median $s^* = 4.0$ and $epsilon^* = 0.10$. In real units, near-boundary flips are tiny: at $s = 1$, `good_correct_near` profile `#0` (margin `0.309`) flips `Good` $->$ `Bad` via `-1` score point (`77` $->$ `76`), `+3` pp revolving burden (`57` $->$ `60`), `-2` pp never-delinquent and `+1` inquiry; `bad_correct_near` `#40` (margin `0.108`) flips `Bad` $->$ `Good` via `+1` score point (`73` $->$ `74`), `-3` pp revolving burden (`33` $->$ `30`), `+2` pp never-delinquent and `-1` inquiry ($epsilon^* = 0.005$). Across `correct80`, `Bad` $->$ `Good` flips occur at slightly smaller mean isotropic radii (`0.0624` vs `0.0750` Shallow; `0.0663` vs `0.0777` Deep), matching larger `good_correct_far` margins (`2.43` vs `2.11`).

Conversely, the 10 far-from-boundary errors (`wrong_far`, margins `1.34` to `2.82`) remain 10/10 certified wrong up to $s = 1$ and $epsilon = 0.05$, 9/10 at $s = 2$, 3/10 (Shallow) and 4/10 (Deep) at $s = 3$, 2/10 at $epsilon = 0.10$ and 1/10 (`id=99`, `fn_far`, margin `2.82`) even at $s = 5$. Local verification certifies confident model errors just as strongly as correct decisions.

#figure(
  placement: top,
  scope: "parent",
  image("/output/figures/incomplete_verification.png", width: 88%),
  caption: [Incomplete verification on `P1a` (`IBP`, `CROWN-IBP`, `CROWN`, $alpha$-CROWN) against the PGD upper bound (top) and mean UB–LB margin gap on a log scale (bottom) across per-feature scale $s$ and isotropic radius $epsilon$.],
)

= 4. Incomplete and complete verification

Incomplete bound propagation (`IBP`, `CROWN-IBP`, `CROWN` and $alpha$-CROWN with 50 iterations, `lr_alpha = 0.25`; 100 iterations with `fix_interm_bounds = False` on global `P3` boxes) is run in `auto_LiRPA`, followed by complete branch-and-bound ($alpha,beta$-CROWN 0.8.0, `relu_split` with `kfsb`, 45 s timeout) on all remaining `unknown` instances on CUDA. All 184 soundness checks pass (`max(LB - PGD UB)` $= 9.76 times 10^(-7)$); the verifier counterexample sanity check (`P3c`) matches PyTorch and ONNX Runtime within $6.0 times 10^(-8)$ and all PGD counterexamples have zero box violations. Median batch runtimes across 100 profiles are 8–11 ms (`IBP`), 20–23 ms (`CROWN-IBP`), 24–52 ms (`CROWN`) and 1.79 s (Shallow) / 5.78 s (Deep) for $alpha$-CROWN.

#figure(
  placement: bottom,
  scope: "parent",
  image("/output/figures/verification_phase_diagram.png", width: 88%),
  caption: [Complete `P1a` phase diagram (`safe-incomplete`, `safe-BaB`, `unsafe-PGD` and the single timeout on `MLP-Deep` at $epsilon = 0.10$) overlaid with certified accuracy (`correct80 / 100`).],
)

== 4.1 Closing incomplete unknowns and the radius gap

As Figure 1 shows, `IBP` degrades rapidly: at $s = 3$ it leaves 33 unknowns on `MLP-Shallow` and 40 on `MLP-Deep` (38 and 42 at $epsilon = 0.075$). `CROWN-IBP` cuts these to 12/29 and 19/31, while `CROWN` leaves 5 and 5 unknowns at $s = 3$ (12 and 11 at $epsilon = 0.10$), and $alpha$-CROWN reduces these to 5/3 and 11/8.

Invoking $alpha,beta$-CROWN on the 76 remaining `P1a` unknowns (45 Shallow, 31 Deep) proves 75/76 `safe` with zero `unsafe-bab` findings (Figure 2), confirming that 50-restart PGD already found every falsifiable instance on the grid. Only 1/76 instance times out: `benchmark_id=20` (`good_correct_far`, clean margin `2.167`, PGD margin `+0.0363`, $alpha$-CROWN LB `-0.5010`) on `MLP-Deep` at $epsilon = 0.10$, where Deep spent 140.27 s across 8 BaB calls (up to 222 domains).

On the falsified subsets ($n = 98$ isotropic, with 2 profiles certified above $epsilon = 0.15$; $n = 96$ per-feature, with 4 certified above $s = 5$), tighter verifiers steadily shrink the gap to the PGD falsification radius (Figure 3). On isotropic boxes, `MLP-Shallow` mean certified radius rises from `0.0229` (`IBP`) to `0.0349` (`CROWN-IBP`), `0.0387` (`CROWN`), `0.0398` ($alpha$-CROWN) and `0.0452` ($alpha,beta$-CROWN) against PGD `0.0657`, cutting the gap from `0.0428` to `0.0205`. On `MLP-Deep`, it rises from `0.0182` (`IBP`) to `0.0315` (`CROWN-IBP`), `0.0418` (`CROWN`), `0.0434` ($alpha$-CROWN) and `0.0469` ($alpha,beta$-CROWN) against `0.0687`, shrinking the gap from `0.0505` to `0.0218`. Complete verification reaches grid-tight certification on 98/98 Shallow and 97/98 Deep isotropic profiles (leaving `0.0067` near-boundary and `0.0349–0.0375` far-boundary gaps solely from discrete grid spacing, plus timeout `#20`), and 96/96 grid-tight profiles on both models along $s$ (exact unit step gap `1.00`: `1.48` vs `2.48` Shallow, `1.56` vs `2.56` Deep).

#figure(
  placement: top,
  scope: "parent",
  image("/output/figures/certified_vs_pgd_radii.png", width: 88%),
  caption: [Certified isotropic radius progression from `IBP` to $alpha,beta$-CROWN vs PGD upper bound ($n = 98$ falsified profiles; 2 certified beyond $epsilon = 0.15$).],
)

== 4.2 Multi-property results and input vs ReLU splitting

Table 3a reports `P1b`, `P2a`, `P2b` and `P3a/b/c`. On `P1b` ($delta = 0.5$), `CROWN` and $alpha$-CROWN resolve all 100/100 profiles. Freezing the 14 historical features in `P2a` raises certified stability from 54/56 (`P1a` $s = 1$) to 76/79 (`P2a` $s = 1$) and from 50/50 ($epsilon = 0.05$) to 67/67 (`P2a` $0.05$). Directional preservation `P2b` verifies 40/40 under `CROWN` on both models (`IBP` misses 4 Shallow, 11 Deep). Global safety `P3a` passes under `CROWN` and $alpha$-CROWN ($alpha$-LB `+0.493` Shallow, `+0.880` Deep), whereas `P3b` fails all incomplete verifiers (`-0.412` / `-0.159` vs PGD `+0.346` / `+0.403`) and is proved only by $alpha,beta$-CROWN BaB. `P3c` is falsified by PGD (`-4.473` Shallow, `-3.422` Deep).

Table 3b compares `relu_split` (`kfsb`) with `input_split` (`sb`). Because `s/dom*` divides total wall-clock time by visited domains, it amortizes fixed per-call solver setup and root $alpha$-CROWN overhead (higher on `MLP-Deep`), so small trees (`4–12` domains) show larger `s/dom*` (`0.43–0.45`) than deeper trees (`0.11` on `P1_pf_s3` at `103.3` domains). Directly comparing modes, `relu_split` explores 1.6–5.3$times$ fewer domains on local boxes and wins on 9D `P2a` (despite $< 20$ perturbed inputs, narrow boxes leave few unstable ReLUs so `relu_split` closes in 4 domains), whereas `input_split` skips per-node $beta$-dual passes and wins in wall-clock time on 21D–23D `P1` boxes and wide `P3b` (up to 78 `CROWN` unstable ReLUs on Shallow: `1.93 s`, `33` domains vs `6.15 s`, `84` domains).

#figure(
  placement: top,
  scope: "parent",
  grid(
    columns: (1.06fr, 0.94fr),
    gutter: 6pt,
    [
      #set text(size: 7.45pt)
      #booktable(
        columns: (1.68fr, auto, auto, auto, auto, auto),
        align: (left, right, right, right, right, right),
        [*Property (`n`)*], [*Model*], [*IBP*], [*CROWN*], [*$alpha$-CR*], [*BaB / PGD*],
        [`P1b_pf_s1` (100)], [Sh/Dp], [45 / 35], [50 / 50], [50 / 50], [50 / 50 (50F)],
        [`P1b_iso002` (100)], [Sh/Dp], [49 / 46], [50 / 50], [50 / 50], [50 / 50 (50F)],
        [`P2a_pf_s1` (100)], [Sh/Dp], [62 / 54], [75 / 78], [75 / 78], [76 / 79 V],
        [`P2a_iso005` (100)], [Sh/Dp], [50 / 50], [66 / 66], [66 / 66], [67 / 67 V],
        [`P2b_dir` (40)], [Sh/Dp], [36 / 29], [40 / 40], [40 / 40], [40 / 40 V],
        [`P3a_iqr` (1)], [Sh/Dp], [0 / 0], [1 / 1], [1 / 1], [1 / 1 V],
        [`P3b_q10_q90` (1)], [Sh/Dp], [0 / 0], [0 / 0], [0 / 0], [1 / 1 BaB],
        [`P3c_uncon` (1)], [Sh/Dp], [0 / 0 F], [0 / 0 F], [0 / 0 F], [PGD F],
      )
    ],
    [
      #set text(size: 7.45pt)
      #booktable(
        columns: (1.76fr, auto, auto, auto, auto),
        align: (left, left, right, right, right),
        [*Target (BaB)*], [*Mode*], [*Dom (Sh/Dp)*], [*Time s*], [*s/dom\**],
        [`P2a_pf_s1` (1/1, 9D)], [`relu`], [4.0 / 4.0], [0.95 / 1.82], [0.24 / 0.45],
        [], [`input`], [21.0 / 17.0], [1.23 / 2.54], [0.06 / 0.15],
        table.hline(stroke: 0.35pt + luma(195)),
        [`P1_pf_s3` (5/3, 21D)], [`relu`], [54.4 / 103.3], [26.0 / 33.3], [0.10 / 0.11],
        [], [`input`], [119.8 / 161.0], [19.0 / 27.6], [0.03 / 0.06],
        table.hline(stroke: 0.35pt + luma(195)),
        [`P1_iso0075` (8/5, 23D)], [`relu`], [27.5 / 11.2], [32.4 / 24.1], [0.15 / 0.43],
        [], [`input`], [126.0 / 27.4], [30.8 / 18.9], [0.03 / 0.14],
        table.hline(stroke: 0.35pt + luma(195)),
        [`P3b_q10_q90` (1/1, 23D)], [`relu`], [84.0 / 12.0], [6.15 / 5.13], [0.07 / 0.43],
        [], [`input`], [33.0 / 13.0], [1.93 / 4.10], [0.06 / 0.32],
      )
    ],
  ),
  caption: [(a) Multi-property verified counts across `MLP-Shallow` (Sh) and `MLP-Deep` (Dp); V = all unknowns verified, 50F = 50 falsified, F = falsified. (b) `relu_split` vs `input_split` mean domains, total wall-clock time and amortized wall-clock time per visited domain (`s/dom*`, including per-call setup and root $alpha$-CROWN).],
)

= 5. Mechanistic explanations and limits

== 5.1 Explaining the depth crossover via unstable ReLUs

Across Figure 1 and Table 3a, `MLP-Deep` underperforms `MLP-Shallow` under `IBP` and `CROWN-IBP`, yet outperforms `MLP-Shallow` under `CROWN`, $alpha$-CROWN and BaB calls. Layer-wise ReLU diagnostics (Figure 4) explain both sides:

1. *Interval blow-up in `IBP`:* Interval arithmetic drops correlations at every layer, so wrapping error compounds across four layers. At $s = 3$, the unstable ReLU fraction in `MLP-Deep` climbs from 26.97% (L1, 8.63/32) to 40.28% (L2), 53.00% (L3) and 67.72% (L4), yielding 60.15 total unstable ReLUs and a relaxation-gap sum of 4.54 (vs 57.89 and 2.99 on Shallow). At $epsilon = 0.05$, Deep reaches 56.97% in L4 (48.11 vs 44.36 total), verifying only 11 vs 21 profiles.
2. *First-layer width advantage under `CROWN`:* Layer-1 bounds are exact and identical for `IBP` and `CROWN` (`max diff = 0.0`). Because `MLP-Deep` has 32 neurons in L1 instead of 64, it starts with fewer than half as many unstable ReLUs in L1 (8.63 vs 22.59 at $s = 3$; 6.36 vs 17.33 at $epsilon = 0.05$; 23 vs 49 on `P3b`). Linear back-substitution preserves weight cancellations across layers, keeping Deep at 36.61 total unstable ReLUs vs 43.98 (Shallow) at $s = 3$ and 48.43 vs 60.20 at $epsilon = 0.10$, cutting `P1a` BaB calls from 45 to 31.
3. *Profile hardness and BaB cost:* Within each model, `CROWN` unstable ReLUs correlate with per-profile UB–LB gap (Spearman $rho = 0.52$ Shallow, $0.46$ Deep at $s = 3$; $0.57$ and $0.66$ at $epsilon = 0.10$), and `unknown` profiles cross more ReLUs than verified ones (46.4 vs 40.1 Shallow, 40.4 vs 34.6 Deep at $s = 3$). Even so, four layers raise root $alpha$-CROWN and per-call BaB overhead (216.6 s across 20 isotropic calls on Deep vs 106.7 s across 28 on Shallow; 297.4 s / 31 vs 166.2 s / 45 across both grids), explaining why the sole timeout occurs on `MLP-Deep`.

#figure(
  placement: top,
  scope: "parent",
  image("/output/figures/unstable_relus_depth.png", width: 88%),
  caption: [Layer-wise ReLU diagnostics: total unstable ReLUs vs scale $s$ (top left), per-layer unstable fraction at $s = 3$ (top right), triangle relaxation-gap sum (bottom left) and profile-level correlation with UB–LB gap (bottom right).],
)

== 5.2 Specification fusion ablation and continuous-box limits

Fusing the binary margin $C_c f(x) = f_c (x) - f_(1-c) (x)$ inside `auto_LiRPA` instead of bounding logits separately gives zero verified-count gain (0/100) on `P1a` ($s = 1$ and $epsilon = 0.02$) and negligible mean lower-bound improvement ($<= 4.2 times 10^(-3)$ on `IBP` Deep, $<= 2.4 times 10^(-5)$ on `CROWN`; max per-profile gain $6.7 times 10^(-3)$ and $3.6 times 10^(-4)$), because binary cross-entropy output heads learn nearly opposite weight rows.

Axis-aligned continuous boxes in $[0, 1]^23$ ignore feature correlations and integer or logical constraints. `P3a` covers only 1 training sample (0 test) and `P3b` covers 8 training and 2 validation samples (0 test), yet both verify `Bad` everywhere. Opening all 19 non-core features in `P3c` creates impossible OOD corners: the PGD counterexamples on both models combine `ExternalRiskEstimate = 55` and `MaxDelq2PublicRecLast12M = 4` with `NumSatisfactoryTrades = 78`, `MSinceOldestTradeOpen = 803` months, `MSinceMostRecentDelq = 83` months, `MaxDelqEver = 8` (never delinquent), `NumInqLast6M = 0 < NumInqLast6Mexcl7days = 29` and `NetFractionInstallBurden = 471%` with `PercentInstallTrades = 0%`.

== 5.3 Conclusions

Formal verification identifies two operational risks for tabular credit models: near-boundary applicants flip under single-point score and utilization shifts, while confident far-from-boundary errors (`wrong_far`) verify just as strongly as correct decisions. At a fixed budget of 128 ReLUs, the deeper narrow network ($[32] times 4$) is slightly more robust despite a -0.81 pp lower clean accuracy and tightens linear-relaxation bounds over `[64, 64]` under `CROWN` and $alpha$-CROWN (reducing BaB calls from 45 to 31), whereas `[64, 64]` is easier to verify with `IBP` and incurs lower per-call BaB runtime overhead; meaningful global certification requires data-grounded boxes (`P3a/b`) or relational constraints instead of unconstrained hyperrectangles.

#v(0.35em)
#line(length: 100%, stroke: 0.4pt + luma(180))
#block(inset: (top: 2pt))[
  #set text(size: 7.8pt, fill: luma(65))
  *Use of LLMs.* An AI coding assistant was used during development for code scaffolding, plotting, debugging and language editing. All experimental choices, verification runs, numerical checks and interpretations were designed, audited and verified by the author.
]
