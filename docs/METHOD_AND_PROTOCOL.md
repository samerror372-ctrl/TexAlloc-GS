# Current method and execution

1. Initialize all SfM points and1,536 deterministic bbox points; use SH degree0 initially, increasing at1k/2k/3k to degree3.
2. Render every image in the batch, sum its parameter gradients, and union visibility for sparse SH updates. Unweighted ordinary RGB gradients in **all four screen-space channels** supply density statistics, including during RGB reweighting.
3. Apply the complete batch optimizer update before any topology mutation. Skip the optimizer update at the final30k iteration, as in the executed reference.
4. At1k:500:14.5k, score the same10 training views with inherited normalized RGB high-error pixel counts. The original gradient/size/VCD rules admit native clones and split parents.
5. On these views, compare four-scale RGB structure tensors from ground truth and complete renders. The positive spectral part of their normalized residual uses tau0.02. Five deterministic footprint samples, opacity/transmittance gates0.2 and reliability/orientation checks produce valid evidence. Per-view weight is total compositing mass `sum(T*alpha)/image_area`.
6. Within admitted split parents with positive valid mass and finite deficit, rank by contribution-weighted texture deficit. Select at most the frozen event quota. Zero scores are allowed, exact ties use a separate seeded RNG, and shortfalls are recorded.
7. Choose an existing3D principal axis from projected texture evidence, with longest-axis fallback. Ordinary parents receive two moment-initialized children; selected extra parents receive four via one additional binary generation. Only the chosen axis shrinks, by0.5 or0.25. Rotation, opacity and SH are inherited. Preserve the original ordinary-split RNG consumption before the native stochastic growth-pruning rule.
8. Retain the executed native growth pruning, opacity cap0.8 and resets at3k/6k/9k/12k. Prune-only native events occur at18k/21k/24k/27k. The original growth-pruning score indexing is preserved in this extraction; it is not silently replaced by another research variant.
9. After growth events, normalized detached RGB weights refresh on the first following iteration and every10 steps, decaying quadratically across400 steps. Other iterations, the next event's100-step clean window, and all steps at or after15k use unit weights. RGB L1/L2 are weighted; SSIM is not.

The loss is `0.8*L1 + 2*L2 + 0.2*(1-SSIM)`, with detached normalized weights applied only to its RGB terms. Raw downweight/boost coefficients are0.1/1.0, color gate center/half-width0.02/0.005 and response reliability range0.001–0.004. These RGB masks are distinct from the allocation observation gates.

## Executed optimizer preset

| Setting | Value |
|---|---|
| Iterations / batch |30,000 /2|
| Training / evaluation mult |0.5 /0.5|
| Position LR |1.6e-4→1.6e-6, multiplied by scene extent|
| SH DC / higher-order LR |0.0025 /0.00025|
| Opacity LR |0.05 throughout|
| Scale LR schedule |0.03→0.005|
| Rotation LR schedule |0.006→0.001|
| Optimizer |Adam AMSGrad for main attributes; native sparse Adam for higher-order SH|
| Adam epsilon |1e-10|
| Native signed / absolute gradient threshold |2e-4 /2e-4|
| Native dense fraction |0.001|
| Dynamic3D filter recomputation |disabled; zero filter rows retained|
| Population recording |every100 steps|

## Explicitly absent research branches

No auxiliary AbsGS topology entry, original SAD eta-based split controller, Gaussian merging, lifetime pruning, additional geometric texture objective, independent observation windows, alternative score rankings, population hard cap, opacity freezing or fixed-topology20k transition is included. Absolute gradients remain part of the inherited native split **signal**; they are not an extra auxiliary algorithm.

The native rasterizer retains its shared ABI and low-level optional entry points. No removed high-level controller is imported or invoked. Reference-budget preparation is retained because it is necessary for the current frozen-quota method on a new scene.
