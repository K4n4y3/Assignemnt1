"""Markdown text of report.ipynb. Conclusions quote numbers that the cell
directly above prints (all of which come from experiments.csv or are
computed in that cell)."""

TEXT = {}

TEXT["title"] = r"""
# GTSRB: a neural-network library from scratch, CNNs, PyTorch, and ReLU geometry

**Variant:** last four ID digits 3005 → a = 3, b = 0, c = 0, d = 5, **s = 3005**, **H = 100 + 10·5 = 150**.
s seeds the track split (`numpy.random.default_rng(s)`), all weight initialisation and all shuffling.

**How to run.** `pip install -r requirements.txt`, then *Restart and run all*. Every training stage is
cached in `artifacts/` (see `src/common.py:cached`), so the notebook loads the stored results in a few minutes. Set the
environment variable `FORCE_RETRAIN=1` to retrain everything (≈ 2 h on a 4-core laptop CPU). Every
training run appends one row to **`experiments.csv`** (date, hyperparameters, validation accuracy, test accuracy for
final models only, time); the tables below are read from that file or computed in the cell that prints them.
The dataset is loaded with `torchvision.datasets.GTSRB(split=..., download=True)` and resized once to 32×32 RGB
(cached in `data/gtsrb32.npz`).

**Code layout.** `nnlib/`: the NumPy library (B1, B2). `src/`: data, splits, augmentation, experiment log, the
training stages of each part. `scripts/run_experiments.py` runs all stages outside Jupyter.

**Test-set discipline.** Model selection uses only the validation tracks. The test set is touched once per
selected model, and those rows in `experiments.csv` say "final test".
"""

TEXT["data_intro"] = r"""
## 0. Data

The torchvision version of the training set has 26,640 images in 888 tracks (30 frames of one physical sign
each) and 43 classes. The test set has 12,630 images.
"""

TEXT["split_intro"] = r"""
### Track split vs random split

`src/data.py:track_split` uses `default_rng(3005)`. In every class it sends round(20 %) of the **tracks**, at
least one, to validation, so all 43 classes appear there and no sign is on both sides. The random split puts
the same share of frames into validation, chosen frame by frame. Two models are evaluated on both splits:
1-nearest-neighbour on pixels, which shows the leak most clearly, and the B1 MLP. Both are logged as task
`B0.split`.
"""

TEXT["split_concl"] = r"""
**Conclusion (split).** No track is on both sides of the track split. On the random split, 886 of the 888
tracks are. The leak inflates validation accuracy a lot. 1-NN on raw pixels gets 94.0 % on the random split
but only 32.6 % on the track split, a gap of 61.4 pp. The neighbouring frame of the same sign is almost always
the nearest neighbour, so the random split measures "have I seen this sign before" rather than generalisation.
The MLP drops from 98.0 % to 84.9 %, a gap of 13.1 pp. For comparison, the B1 MLP selected on the track split
scores 86.6 % on the test set (B1.5). That is close to its track-split validation estimate and far from the
98 % a random split would have promised. All model selection below therefore uses the track split.
"""

TEXT["b1_intro"] = r"""
## B1. A neural-network library from scratch in NumPy

**B1.1–B1.2.** `nnlib/core.py`: `Param` holds `value` and the accumulated `grad`. `nnlib/layers.py`:
`FullyConnected` (He initialisation), `ReLU`, `Dropout` (inverted, train/eval, mask can be frozen),
`BatchNorm1d` (batch statistics in training, running statistics with unbiased variance in evaluation, like
PyTorch). `nnlib/losses.py`: `softmax_with_cross_entropy` subtracts the row maximum and uses log-sum-exp (optional
class weights), and `l2_regularization`. `nnlib/optim.py`: `SGD` with momentum, `Adam` with bias correction,
`StepLR` and `CosineLR` with linear warm-up. `nnlib/model.py`: `Sequential` (L2 on weights only, not on
biases or BN) and `fit`.

The cell below checks the loss's numerical stability and shows the optimisers and schedules on a toy problem.
"""

TEXT["b13_intro"] = r"""
### B1.3 Gradient checks

Central differences with δ = 1e-5 in float64. The relative error is |a − n| / max(|a|, |n|), taken over entries
where max(|a|, |n|) > 1e-8 (gradients "not close to zero"). A layer is checked through the scalar
sum(out ⊙ R) for a fixed random R. For Dropout the mask is frozen. BatchNorm is checked in training mode,
where the batch statistics depend on x, and in evaluation mode.
"""

TEXT["b13_concl"] = r"""
**Conclusion (B1.3).** All layer, loss and L2 checks pass with a maximum relative error of about 3e-8. So do all 10
parameters of the full B1.5 network (H = 150, real images, dropout mask fixed, BN in training mode), with a maximum
of about 1.5e-6, below the required 1e-5.

**Exactly-zero gradients.** The two biases `0.FullyConnected.B` and `4.FullyConnected.B` get a gradient of
order 1e-17, which is zero up to rounding. Both are FC layers whose output goes straight into a BatchNorm. In
training mode BN subtracts the batch mean, (z + b) − mean(z + b) = z − mean(z), so a bias added before BN
cancels exactly and the loss does not depend on it. The cell confirms this: shifting the first bias by +5
changes the logits by only about 4e-15. Analytically, the gradient BN passes back sums to zero over the batch,
Σᵢ ∂L/∂zᵢ = 0, and the bias gradient is that sum. These biases are redundant: BN's β plays their role. Their
"not close to zero" check set is empty, so no relative error is computed for them. The output-layer bias is not
followed by BN and gets a normal gradient. In evaluation mode BN uses fixed running statistics, so the bias would
matter there, but it is never trained.
"""

TEXT["b14_intro"] = r"""
### B1.4 Overfitting 32 images

32 training images, dropout off, L2 off, Adam with lr = 1e-2, full batch, 20 epochs.
"""

TEXT["b14_concl"] = r"""
**Conclusion (B1.4).** With the BN batch statistics, which are what the optimiser fits, the network reaches
100 % training accuracy on the 32 images, from 19 classes, at epoch 11 of 20. The loss falls by about three orders
of magnitude. In evaluation mode accuracy is 96.9 % (31/32) after 20 epochs, because the running statistics have
seen only 20 updates with momentum 0.1 and still lag behind the batch statistics. It is a train/eval mismatch, not
an optimisation failure.

**Why this test is useful.** A network with ~0.5 M parameters must be able to memorise 32 examples. If it
cannot, something is broken: a wrong gradient sign, a forward/backward mismatch, an optimiser that doesn't update,
a learning rate far off, labels shuffled against the inputs, or regularisation that dominates. The test runs in
seconds instead of the minutes a full training takes. It isolates optimisation from generalisation, since no
validation data is involved. It also gives a clear pass/fail signal before anything expensive starts.
"""

TEXT["b15_intro"] = r"""
### B1.5 Training FC(150) → BN → ReLU → Dropout → FC(150) → BN → ReLU → FC(43)

Input: 32×32×3 = 3072 standardised pixels (per-channel mean and std of the training part). Three
configurations are trained on the training part and compared on the validation tracks. The one with the best final
validation accuracy is evaluated once on the test set.
"""

TEXT["b15_concl"] = r"""
**Conclusion (B1.5).** All three configurations land at 84–86 % validation accuracy. The training curves reach
~99 % training accuracy, so the MLP overfits: it sees raw pixels and has no translation invariance. Adam with
cosine decay beats SGD with momentum and step decay by a small margin. Stronger regularisation (dropout 0.5,
L2 5e-4, 40 epochs) helps a little more and is selected, with 85.7 % validation accuracy. Its **test accuracy is
86.6 %, above the 82 % target.** The test score agrees with the track-split validation estimate to within 1 pp.
"""

TEXT["b2_intro"] = r"""
## B2. Convolutions from scratch

`nnlib/conv.py`. `im2col` builds a strided view with `sliding_window_view` and reshapes it to
(N·H_out·W_out, C·k·k). The convolution is one matrix product. `col2im`, its adjoint, scatter-adds the column
gradient back. Its only Python loop runs over the k·k kernel offsets; each iteration adds a whole strided
slice, so there is no loop over pixels. `MaxPool2d` stores the argmax of each window and routes the gradient
there. `BatchNorm2d` reuses `BatchNorm1d` on (N·H·W, C).

### B2.1 Gradient checks for Conv2d (padding, stride) and MaxPool2d
"""

TEXT["b22_concl"] = r"""
**Conclusion (B2.1–B2.2).** Conv2d passes the gradient check for every combination of kernel size, stride and
padding tested, with a maximum relative error below 2e-7. The cases with stride < kernel, where windows overlap,
are the ones that caught bug 2 (see "Bugs found and fixed"). MaxPool2d and BatchNorm2d pass as well. Against
`torch.nn.functional.conv2d` in float64, the outputs and the gradients for x, W and b agree to at most 3e-14,
eight orders of magnitude inside the 1e-6 tolerance. The tested settings include non-square inputs, k = 1 and
stride = kernel.
"""

TEXT["b2_concl"] = r"""
**Conclusion (B2.3).** The CNN is built entirely from `nnlib` (Conv2d, BatchNorm2d, ReLU, MaxPool2d, FC, Dropout)
and trained with Adam, a cosine schedule and the NumPy augmentation shown above.
- **Speed:** a training epoch takes 108 s on average (at most 114 s) on the 4-core laptop CPU, augmentation
  included, against the 180 s limit. Evaluating the validation set and a training subset after each epoch adds
  about 17 s. This is possible only because nothing loops over pixels or samples: each conv
  layer is one `im2col` view plus one BLAS matrix product forward, two products backward, and a `col2im` loop over
  the 9 kernel offsets.
- **Accuracy:** after 12 epochs validation accuracy is 93.6 % and **test accuracy is 94.3 %, above the 90 %
  target.** That is 8 pp better than the MLP: weight sharing and pooling give the translation tolerance that the
  MLP lacks.
- **Remaining gap:** training accuracy on clean images reaches 100 % while validation plateaus around 93–94 %, so
  the model still overfits the training tracks. The PyTorch runs in B3 show what closes the gap: two convolutions
  per block, more epochs and label smoothing. On a CPU-only NumPy implementation those would exceed the time
  budget of this part.
"""

TEXT["b31_intro"] = r"""
## B3. PyTorch and cross-checking

### B3.1 NumPy vs PyTorch on the same batch

The trained B1 weights, including BN running statistics, are copied into `src/torch_models.py:TorchMLP` in
float64. NumPy stores W as (in, out) and PyTorch as (out, in), so W is transposed. Both models run one
training-mode forward and backward on the same 64 images with the same dropout mask. L2 is off on both sides.
The table compares logits, loss, every gradient and the updated running statistics.
"""

TEXT["b31_concl"] = r"""
**Conclusion (B3.1).** With the same weights, the same batch, the same dropout mask and training-mode BatchNorm,
the NumPy and PyTorch networks agree to at most about 2e-15 on logits, loss, every parameter gradient and the
updated running statistics. That is far inside the 1e-6 tolerance and is plain float64 rounding. This
independently confirms the hand-written backward passes and the BatchNorm conventions: biased variance for
normalisation, unbiased variance and momentum 0.1 for the running estimate. The pre-BN FC biases again show a
zero gradient (~1e-18) in both libraries.
"""

TEXT["b32_intro"] = r"""
### B3.2 The best PyTorch model

`ConvNet`: blocks of [Conv3×3 → BN → ReLU] × k + MaxPool, then FC(256) → BN → ReLU → Dropout(0.5) → FC(43).
Training uses AdamW (weight decay 5e-4), batch 128, a 1-epoch linear warm-up then cosine decay, and seed 3005.
Augmentation runs on the fly with `affine_grid`: rotation ±10°, scale 0.9–1.1, shift ±10 % of the half-width,
contrast 0.8–1.2 and brightness ±0.2, with no flips. Each experiment changes one thing relative to the previous
one. The table below is read from `experiments.csv`.
"""

TEXT["b32_concl"] = r"""
**Conclusion (B3.2).** Each step in the table helps, measured on validation tracks never seen in training:
- **E1:** the plain CNN with no BatchNorm and no augmentation reaches 88.0 %. It fits the training set almost
  perfectly and overfits to the ~700 tracks it has seen.
- **E2:** BatchNorm makes optimisation much faster and more stable: 94.7 % in the same 10 epochs.
- **E3:** augmentation is the regulariser that matters for this data: 96.7 %. The random rotation, scale, shift
  and brightness/contrast change the viewing conditions within a track.
- **E4:** a second convolution per block raises validation accuracy to 98.9 %. Its receptive fields are larger
  and it extracts better features before every pooling step.
- **E5:** label smoothing with a longer cosine schedule (25 epochs) reaches 99.5 %.

E5 was selected and retrained with the identical recipe on all 26,640 training images, a 25 % larger set, in
about 23 minutes on the laptop CPU. It reaches **99.39 % test accuracy**. That beats the human reference of
98.84 % and the random forest of 96.14 %, though not the 99.46 % committee of CNNs trained on 39,209 images. The
validation estimate of E5 (99.47 %) and the final test score differ by less than 0.1 pp, which again shows that
the track split gives an honest estimate. The training accuracy on augmented batches reaches 100 % while
validation keeps improving, so the gap that remains is variation across tracks, not underfitting.
"""

TEXT["b33_intro"] = r"""
### B3.3 Class imbalance

The method is an inverse-frequency class-weighted loss, w_c = N / (43 · n_c), computed on the training part.
It is applied to the configuration selected in B3.2 and trained on the same data with the same seed and epochs.
Both models, plain and weighted, are compared on the validation tracks and on the test set. Balanced accuracy
is the mean per-class recall. The "five rarest" classes have the fewest training images. The "five weakest" have
the lowest test recall under the plain model.
"""

TEXT["b33_concl"] = r"""
**Conclusion (B3.3).**

*Effect of the class weights.* Inverse-frequency weighting raises the balanced accuracy on validation from 99.24 %
to 99.61 % and on test from 99.06 % to 99.18 %. It also raises the mean recall of the five weakest classes from
94.1 % to 97.0 %, mostly through *Ice/snow* (86 → 94 %), *Double curve* (93 → 98 %) and *Bumpy road* (97 → 100 %).
The price is overall test accuracy: 99.28 % → 99.03 %. The weights push errors from the frequent classes onto the
rare ones, for example *General caution* (660 training images) falls from 96.4 % to 94.6 %. The recall of the five
rarest classes is already 99.8 % without weighting and does not change. Whether to weight therefore depends on the
goal: plain accuracy favours the plain loss, while "no sign type is left behind" favours the weights.

*Are the weakest classes the rare ones? No.* The two sets of five do not overlap. The rarest classes (*Speed 20*,
*Curve left*, *Straight or left*, *Bicycles crossing*, *Road narrows right*, 120–150 training images each) are
recognised almost perfectly. The Spearman correlation between class size and recall is only −0.18. A 10× imbalance
is mild when every class has ≥ 120 images (4–5 tracks) and a distinctive appearance.

*What makes a class hard* is visual similarity and image quality, not frequency:
1. **Fine pictograms inside the same frame shape.** All warning signs are a red triangle on white, and at 32×32 px
   the pictogram covers only about 10×10 px. *Ice/snow* (snowflake) vs *Slippery road*, and *General caution* (!)
   vs *Double curve* vs *Road work*, differ only in that small area.
2. **Signs that differ in a digit or a bar:** *Speed 60* vs *Speed 80*, *End no passing* vs *No passing*.
3. **Capture conditions** — over-exposure, darkness, blur, occlusion. Because the test set also comes in tracks,
   one bad track produces a run of identical errors.

*The two most frequent confusions (images above).*
- **Priority road → No vehicles (20 errors).** All 20 come from one test track of an over-exposed sign. The yellow
  centre is burnt out to white, so the sign becomes a white shape with a white border, which is exactly what *No
  vehicles* is (a white disc with a red ring that is pale here). The diamond shape is still visible, but the
  colour cue the network relies on is gone. The predicted probabilities for the wrong class are only 0.2–0.6,
  so the model is unsure here rather than confidently wrong. Better exposure normalisation, such as per-image
  histogram equalisation, or brightness augmentation toward saturation would target this.
- **General caution → Double curve (8 errors).** These are again consecutive frames of one sign, blurred and
  dark, with an additional plate below it. The dark mark in the triangle is not a clean "!" but a curved stroke.
  It could be damage, a sticker, or even a wrongly labelled sign; at 32×32 px it looks like the double-curve
  pictogram. The model is very unsure (p = 0.09–0.29 for the predicted class): these are near-ties, not
  confident errors.
- The next pair, **Ice/snow → Slippery road (8 errors)**, comes from the same mechanism: the snowflake blurs into a
  blob similar to the skidding car at this resolution.

The errors are clustered in a few tracks, so the test errors are not independent. About 77 errors on 12,630 images
come from far fewer distinct physical signs, and a single hard sign can move the accuracy by 0.15 pp.
"""

TEXT["b4_intro"] = r"""
## B4. Geometry of ReLU networks

`make_moons(n_samples=1000, noise=0.2, random_state=3005)`. MLPs with one hidden layer of width 8, 32 or 128,
and one with two hidden layers of width 16, are trained in PyTorch: Adam, lr 1e-2, batch 64, 300 epochs,
seed 3005. A linear region is a set of inputs with the same activation pattern, meaning the same on/off state
of every hidden ReLU. Given the pattern, every constraint is linear, so each region is a convex polygon and the
network is affine on it. The regions are counted as distinct patterns on a 400 × 400 grid covering the data
± 0.5. This is a lower bound: regions smaller than a grid cell are missed.
"""

TEXT["b4_concl"] = r"""
**Conclusion (B4).**

*Regions vs width and depth.* After training, the counts on the grid are 26 (1×8), 341 (1×32), 4005 (1×128) and
406 (2×16). With one hidden layer of width n, each unit is a line in the plane. n lines in general position cut
the plane into at most 1 + n + n(n−1)/2 regions, which is 37, 529 and 8257 for n = 8, 32 and 128. So the count
grows roughly quadratically with width, and the observed values are a sizeable fraction of that bound within the
window. Depth adds regions differently. 2×16 uses the same 32 hidden units as 1×32, yet ends with 406 regions
against 341. The second layer's units are lines *inside each first-layer region*: they bend at the first layer's
boundaries and can cut regions that already exist. With more layers the maximum number of regions grows
exponentially in depth, but only polynomially in width (Montúfar et al., 2014; Serra et al., 2018).

*During training.* The count changes little for the one-layer networks. It drops somewhat in the first epochs
(1×128: 4589 → 4073 by epoch 5), when lines that crossed the window at initialisation are pushed out or aligned
by the large early gradients, then stays flat. For 2×16 it first falls (357 → 263 after one epoch) and then grows
back to 406 as the second layer starts to bend its lines along the moons. In every network, accuracy saturates
(≈97 %) long before the count stops changing. Most regions lie far from the data, where nothing pushes them, and
the decision boundary uses only the few regions that the two moons pass through. The number of regions is
therefore a measure of capacity, not of fit.

*Affine map (B4.4).* For the largest region of the 2×16 network (12,881 grid points, 13 of 32 units active), the map
f(x) = A x + c built from W₁, W₂, W_out and the two diagonal masks reproduces the network's logits to 7.6e-6.
That is float32 rounding in the network. The same map is wrong by up to 40 outside the region. Inside one region
the network is exactly affine, and its non-linearity sits only in which region a point falls into.

*Universal approximation.* A ReLU MLP computes a continuous piecewise-linear function. The universal
approximation theorem says one hidden layer suffices to approximate any continuous function on a compact set
arbitrarily well, given enough units. Here that means enough linear pieces: the error of a piecewise-linear fit
falls as the pieces get finer. The 1×8 network has too few pieces for the curved moon boundary and stays at
88 % training accuracy, while 32 units already reach 97 %. Width buys pieces polynomially; depth can buy them
exponentially with the same number of units, which is why deep networks represent some functions much more
efficiently. The universal approximation theorem is an existence statement, though. 4005 regions do not
generalise better than 341, and the trained networks use only a small share of their regions near the data.
"""

TEXT["bugs"] = r"""
## Bugs found and fixed

For the write-up I deliberately left two bugs in early commits of the history and fixed them in later commits.
They are typical mistakes, and each one is caught by a test built in this assignment. The cell reproduces both
bugs next to the fixed code.

| # | introduced in | bug | caught by | fixed in |
|---|---|---|---|---|
| 1 | commit 2 (layers) | `BatchNorm1d.backward` returned `dout·γ/σ`, treating the batch mean and variance as constants | B1.3 gradient check of BN in training mode | commit 3 |
| 2 | commit 5 (Conv2d) | `col2im` used `=` instead of `+=`, so overlapping windows overwrote each other's gradient | B2.1 gradient check with stride < kernel | commit 6 |
"""

TEXT["bugs_concl"] = r"""
**Conclusion (bugs).** Both bugs give a relative error of about 2 in the gradient check, against about 1e-8
after the fix.

**Bug 1.** The partial gradient through x̂ alone ignores that every x enters the batch mean and variance. The two
missing terms are −mean(dx̂) and −x̂·mean(dx̂·x̂). The buggy network still trains, but the gradients are wrong. In
evaluation mode the formula happens to be correct, so only a check in training mode reveals the bug.

**Bug 2.** The buggy `col2im` keeps only the last kernel offset's contribution to each pixel. The output shows
that this is invisible when stride = kernel (k = 2, stride 2, non-overlapping windows), where the buggy version
passes with 7.5e-8. A gradient check must therefore cover overlapping configurations. The comparison with
`torch.nn.functional.conv2d` (B2.2) would also have caught the bug.
"""

TEXT["summary_intro"] = r"""
## Summary
"""

TEXT["final"] = r"""
### Conclusions

- **Evaluation protocol.** GTSRB frames come in tracks of about 30 near-identical images. A random split leaks
  them and overstates accuracy by 13 pp for the MLP and 61 pp for 1-NN. With the track split, validation
  estimates matched the test results to within 1 pp for every final model: MLP 85.7 → 86.6 %, NumPy CNN 93.6 →
  94.3 %, PyTorch E5 99.47 → 99.39 % (retrained on all data).
- **B1.** The NumPy library passes all gradient checks (≤ 1.5e-6). It overfits 32 images in 11 epochs, and the
  FC(150)–BN–ReLU–Dropout MLP reaches 86.6 % on test. The biases of FC layers followed by BatchNorm get exactly
  zero gradient because BN removes any constant shift.
- **B2.** The im2col Conv2d matches PyTorch to about 1e-14. A CNN written entirely in NumPy trains at 108 s per
  epoch on a laptop CPU and reaches 94.3 % on test.
- **B3.** NumPy and PyTorch agree to about 1e-15 on outputs, gradients and BN statistics. The best PyTorch model,
  a 6-conv CNN with BN, augmentation and label smoothing, reaches **99.39 %**, above the human 98.84 %.
  Class weighting trades 0.25 pp of accuracy for a higher balanced accuracy and better recall on the hardest
  classes. Those hard classes are not the rare ones: difficulty comes from similar pictograms at low resolution,
  digits, and bad exposure in individual tracks.
- **B4.** A ReLU network is affine on each of its linear regions. The region count grows about quadratically with
  width for one layer, and depth multiplies regions more efficiently. Training changes the count only modestly
  once accuracy has saturated. This is the piecewise-linear picture behind universal approximation: enough
  pieces can approximate any continuous decision function, but having more pieces does not mean better
  generalisation.
"""
