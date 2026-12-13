# Dryland Restoration Dynamics, Pollinator Extinction Cascades, and Ecological Resilience
Simon Frost

- [Plain-Language Overview: Why Continuous Realizations Matter in
  Ecology](#plain-language-overview-why-continuous-realizations-matter-in-ecology)
- [Dryland Vegetation–Soil–Water
  Model](#dryland-vegetationsoilwater-model)
- [Mutualistic Pollinator Cascades and Closed Protist
  Disassembly](#mutualistic-pollinator-cascades-and-closed-protist-disassembly)
- [Separating Disturbance, Kinetic Uncertainty, and Converter
  Choice](#separating-disturbance-kinetic-uncertainty-and-converter-choice)
- [Summary](#summary)
- [References](#references)

## Plain-Language Overview: Why Continuous Realizations Matter in Ecology

In ecological management, qualitative diagrams and on/off rules are
often the starting point for reasoning about ecosystem collapse and
recovery. A degraded dryland, for example, can get stuck in a bare-soil
state even when rainfall returns, because without vegetation cover the
soil cannot retain water, and without soil water new plants cannot
establish. When a Boolean network represents such an ecosystem, its
binary states ($0$ or $1$) stand for **functional thresholds**—adequate
vegetation cover, effective soil retention, or thresholded guild
occupancy—rather than literal all-or-nothing presence (Campbell et al.
2011; Gaucherel et al. 2021; Paulevé and Gaucherel 2025).

Converting those Boolean rules into continuous ODEs lets us answer
practical management questions that discrete fixed points alone cannot
answer (Holling 1973; Menck et al. 2013; Arnoldi et al. 2018; Ingrisch
and Bahn 2018): *How fast does vegetation recover after a drought? How
large a shock will tip the system into bare soil? How much ecosystem
function is lost during recovery? And does the best restoration action
depend on which mathematical converter we chose?*

In this walkthrough we combine `LogicalEcologicalNetworks.jl` with
`ResilienceCore.jl`, `DynamicalResilience.jl`, `DecisionAnalysis.jl`,
`EcologicalSensitivity.jl`, and `ModelProvenance.jl` across three
ecological case studies: a dryland vegetation–soil–water restoration
model, a mutualistic plant–pollinator network (Fatemi Nasrollahi et al.
2023), and a closed protist community disassembly experiment (Paulevé
and Gaucherel 2025).

## Dryland Vegetation–Soil–Water Model

In `dryland_vsw_network()`, three state variables—vegetation cover $V$,
plant-available soil water $W$, and soil retention structure $S$—follow
the logical feedback rules
$$V^+ = W \land (V \lor P), \qquad W^+ = R \land S, \qquad S^+ = V \lor A,$$
driven by three external inputs: propagule (seed) availability $P$,
rainfall $R$, and active soil restoration $A$. In plain terms:
vegetation persists or establishes only when soil water is available
*and* either existing plants or incoming seeds are present; soil water
accumulates only when rain falls onto intact soil; and soil structure is
maintained either by vegetation or by active soil repair.

We convert these rules into an endpoint-normalized HillCube ODE with
realistic ecological timescales: fast soil moisture ($\tau_W = 0.5$),
intermediate vegetation growth ($\tau_V = 1.0$), and slow soil structure
($\tau_S = 4.0$). We then measure four complementary resilience
diagnostics:

- **Local recovery rate ($r_\infty$)** (`resilience`): the asymptotic
  rate at which the vegetated state returns after a tiny disturbance
  ($r_\infty = -\max \operatorname{Re}(\lambda)$ of the Jacobian).
- **Initial reactivity ($\nu_0$)** (`reactivity`): whether a tiny
  disturbance briefly grows ($\nu_0 > 0$) or shrinks immediately
  ($\nu_0 \le 0$).
- **Pulse basin stability**: the fraction of large random pulse shocks
  from which the ecosystem still returns to the vegetated attractor
  rather than collapsing to bare ground.
- **Cumulative functional deficit ($L_H$)**: the integrated loss of
  vegetation cover $\int (H_{\text{base}} - H(t))\,dt$ during a
  recoverable disturbance, together with the time until cover returns
  within $5\%$ of baseline.

``` julia
include("../_common.jl")
using DecisionAnalysis
using DynamicalResilience
using EcologicalSensitivity
using LinearAlgebra
using LogicalEcologicalNetworks
using ModelProvenance
using Plots
using Random
using ResilienceCore
using Statistics

bn_dry = dryland_vsw_network()
inp_rain = (; P = false, R = true, A = false)
fps_dry = fixed_points(bn_dry; inputs = inp_rain)
motifs_dry = stable_motifs(bn_dry; inputs = inp_rain)

hc_dry = hill_cube(bn_dry; n = 4.0, k = 0.4, tau = [1.0, 0.5, 4.0], normalized = true)
cj_veg = ResilienceCore.linearise(hc_dry, [1.0, 1.0, 1.0]; inputs = inp_rain)

# Compare four management strategies from a degraded bare state
u_deg = [0.02, 0.05, 0.08]
t_none = simulate_realization(hc_dry, u_deg, (0.0, 20.0); inputs = (; P = 0.0, R = 0.9, A = 0.0), dt = 0.05)
t_seed = simulate_realization(hc_dry, u_deg, (0.0, 20.0); inputs = (; P = 0.8, R = 0.9, A = 0.0), dt = 0.05)
t_soil = simulate_realization(hc_dry, u_deg, (0.0, 20.0); inputs = (; P = 0.0, R = 0.9, A = 0.8), dt = 0.05)
t_both = simulate_realization(hc_dry, u_deg, (0.0, 20.0); inputs = (; P = 0.8, R = 0.9, A = 0.8), dt = 0.05)

# Compare pulse basin stability under vegetation-only vs joint soil+vegetation shocks
rng_bs = Xoshiro(42)
veg_shock = (x0, rng) -> [clamp(x0[1] - 0.15 - 0.75 * rand(rng), 0.0, 1.0), x0[2], x0[3]]
joint_shock = (x0, rng) -> [
    clamp(x0[1] - 0.15 - 0.75 * rand(rng), 0.0, 1.0),
    x0[2],
    clamp(x0[3] - 0.15 - 0.75 * rand(rng), 0.0, 1.0),
]
bs_veg = pulse_basin_stability(
    hc_dry, [1.0, 1.0, 1.0], [1.0, 1.0, 1.0], veg_shock;
    n_samples = 120, tspan = (0.0, 35.0), dt = 0.1, inputs = inp_rain, rng = rng_bs
)
bs_joint = pulse_basin_stability(
    hc_dry, [1.0, 1.0, 1.0], [1.0, 1.0, 1.0], joint_shock;
    n_samples = 120, tspan = (0.0, 35.0), dt = 0.1, inputs = inp_rain, rng = Xoshiro(43)
)

# Functional deficit after a strong (yet recoverable) vegetation-only pulse
def_veg = functional_deficit(
    hc_dry, [0.42, 0.95, 0.95], (0.0, 20.0), u -> u[1], 1.0;
    inputs = inp_rain, recovery_tol = 0.05, dt = 0.05
)

md_table(
    ["Diagnostic", "Value", "Ecological Interpretation"],
    [
        ["Local recovery rate r_∞", ResilienceCore.resilience(cj_veg), "Fast asymptotic return near vegetated corner"],
        ["Initial reactivity ν_0", ResilienceCore.reactivity(cj_veg), "No small-pulse initial amplification at corner"],
        ["Basin stability: veg-only pulse", bs_veg.basin_stability, "Intact slow soil buffers severe vegetation loss"],
        ["Basin stability: joint veg+soil pulse", bs_joint.basin_stability, "Damaging slow soil sharply shrinks return basin"],
        ["Cumulative functional loss L_H", def_veg.cumulative_loss, "Integrated vegetation deficit before recovery"],
        ["Functional recovery time (5% tol)", def_veg.recovery_time, "Time until V returns within 5% of baseline"],
    ]
)
```

| Diagnostic | Value | Ecological Interpretation |
|:---|---:|---:|
| Local recovery rate r\_∞ | 0.25 | Fast asymptotic return near vegetated corner |
| Initial reactivity ν_0 | -0.244 | No small-pulse initial amplification at corner |
| Basin stability: veg-only pulse | 0.725 | Intact slow soil buffers severe vegetation loss |
| Basin stability: joint veg+soil pulse | 0.542 | Damaging slow soil sharply shrinks return basin |
| Cumulative functional loss L_H | 0.926 | Integrated vegetation deficit before recovery |
| Functional recovery time (5% tol) | 3.4 | Time until V returns within 5% of baseline |

``` julia
p1 = plot(
    t_none.t, t_none[:V];
    label = "No action (P=0, A=0)", xlabel = "Time", ylabel = "Vegetation cover V(t)",
    title = "Dryland Restoration from Degraded State", legend = :right, legendfontsize = 6,
    linestyle = :dot, color = :gray
)
plot!(p1, t_seed.t, t_seed[:V]; label = "Propagules only (P=0.8)", linestyle = :dash)
plot!(p1, t_soil.t, t_soil[:V]; label = "Soil repair only (A=0.8)", linestyle = :dashdot)
plot!(p1, t_both.t, t_both[:V]; label = "Joint soil + propagules", linewidth = 3)

p2 = plot(
    def_veg.t, def_veg.outcome;
    label = "Vegetation H(t) after pulse", xlabel = "Time", ylabel = "Functional level",
    title = "Transient Functional Deficit", ylims = (0.0, 1.08),
    legend = :right, legendfontsize = 6
)
plot!(p2, def_veg.t, def_veg.deficit; label = "Relative deficit D_H(t)", linestyle = :dash, fillrange = 0, fillalpha = 0.2)
hline!(p2, [0.95]; label = "Recovery tolerance (0.95)", linestyle = :dot, color = :black)

png_figure(plot(p1, p2; layout = (1, 2), size = (860, 360)))
```

![](02_dryland_restoration_and_pollinator_cascades_files/figure-commonmark/cell-3-output-1.png)

Neither propagule addition alone (soil water remains limiting) nor soil
repair alone (propagule bank is absent) restores vegetation from the
degraded attractor; combining soil restoration with propagule
introduction crosses the threshold and unlocks the reinforcing
$V \to S \to W \to V$ loop.

## Mutualistic Pollinator Cascades and Closed Protist Disassembly

In `pollinator_assembly_network()`, removing the hub plant `P1` destroys
the core self-reinforcing mutualistic loop (**stable motif**—a closed
feedback set of states that locks in once active) and triggers a
community-wide extinction cascade, whereas removing specialist
pollinator `A3` remains localised. Meanwhile, in
`protist_disassembly_network()` (`boundary_mode = :closed_survival`,
meaning once a species goes extinct in a closed microcosm it cannot
re-colonise), the order in which species are lost asynchronously splits
the intact four-species community `(1, 1, 1, 1)` into either
three-species coexistence `(1, 0, 1, 1)` or total extinction
`(0, 0, 0, 0)`.

``` julia
bn_pol = pollinator_assembly_network()
hc_pol = hill_cube(bn_pol; n = 4.0, k = 0.45, tau = [2.0, 2.0, 1.0, 1.0, 1.0], normalized = true)
traj_hub = simulate_realization(
    hc_pol, [0.0, 0.95, 0.95, 0.95, 0.95], (0.0, 18.0);
    inputs = (; Imm = 0.0), dt = 0.05
)
traj_spec = simulate_realization(
    hc_pol, [0.95, 0.95, 0.95, 0.95, 0.0], (0.0, 18.0);
    inputs = (; Imm = 0.0), dt = 0.05
)

bn_prot = protist_disassembly_network()
prot_fps = fixed_points(bn_prot)
```

    5-element Vector{Vector{Bool}}:
     [0, 0, 0, 0]
     [1, 0, 0, 0]
     [1, 1, 0, 0]
     [1, 0, 1, 0]
     [1, 0, 1, 1]

## Separating Disturbance, Kinetic Uncertainty, and Converter Choice

Because continuous converters add modelling assumptions beyond the
Boolean rules, a responsible ecological forecast should check whether
management conclusions depend on those assumptions. Below we run three
complementary audits:

1.  **Conception audit** (`realization_conception_set` +
    `DecisionAnalysis.conception_audit`): tests whether the preferred
    dryland restoration action (`:no_action`, `:seed_only`, or
    `:soil_and_seed`) agrees across four rival ODE converters.
2.  **Three-axis $(V, U, C)$ variance decomposition**
    (`realization_vuc_decomposition`): partitions outcome variance into
    **aleatory disturbance variability** ($V$, random pulse intensity),
    **epistemic parameter uncertainty** ($U$, uncertain rainfall), and
    **modelling / converter choice** ($C$, which Boolean-to-ODE formula
    was selected) using Shapley shares.
3.  **Provenance commitment ledger** (`realization_commitment_ledger`):
    records the explicit modelling commitments embedded in the chosen
    realization via `ModelProvenance.CommitmentLedger` (Newman and
    Peres-Neto 2026).

``` julia
reals = (
    boole_cube = boole_cube(bn_dry; tau = [1.0, 0.5, 4.0]),
    hill_cube = hill_cube(bn_dry; n = 4.0, k = 0.4, tau = [1.0, 0.5, 4.0], normalized = true),
    netflux = netflux_hill(bn_dry; n = 1.8, ec50 = 0.45, tau = [1.0, 0.5, 4.0], transform_inputs = false),
    logistic = recursive_logistic(
        bn_dry; lambda = 10.0, theta = 0.45, gamma = [1.0, 2.0, 0.25],
        kappa = [1.0, 2.0, 0.25], transform_inputs = false
    ),
)

actions = [:no_action, :seed_only, :soil_and_seed]
states = [:drought, :moderate_rain, :wet]
eval_action = (real, act, st) -> begin
    r_val = st === :drought ? 0.35 : (st === :moderate_rain ? 0.70 : 1.0)
    p_val = (act === :seed_only || act === :soil_and_seed) ? 0.75 : 0.0
    a_val = act === :soil_and_seed ? 0.75 : 0.0
    traj = simulate_realization(
        real, [0.05, 0.05, 0.05], (0.0, 15.0);
        inputs = (; P = p_val, R = r_val, A = a_val), dt = 0.1
    )
    cost = act === :no_action ? 0.0 : (act === :seed_only ? 0.12 : 0.28)
    return traj.u[end, 1] - cost
end

cs = realization_conception_set(reals, actions, states, eval_action)
bel = FiniteBelief(states, [0.25, 0.45, 0.30])
audit = conception_audit(cs, bel)

v_draws = collect(range(0.15, 0.85; length = 6))     # pulse disturbance intensity
u_draws = collect(range(0.55, 1.0; length = 6))      # rainfall parameter uncertainty
vuc = realization_vuc_decomposition(
    reals, v_draws, u_draws,
    (real, v0, r_in) -> simulate_realization(
        real, [v0, 0.7, 0.7], (0.0, 15.0);
        inputs = (; P = 0.0, R = r_in, A = 0.0), dt = 0.15
    ).u[end, 1]
)

ledger = realization_commitment_ledger(
    hc_dry; citations = ["Wittmann2009TransformingBoolean", "PauleveGaucherel2025EcologicalBooleanInference"]
)

md_table(
    ["Axis / Audit Item", "Result"],
    [
        ["Conception audit regime (4 ODE converters)", audit.contestation_regime],
        ["Aleatory disturbance Shapley share φ_V", vuc.aleatory_share],
        ["Epistemic rainfall Shapley share φ_U", vuc.data_reducible_share],
        ["Converter-choice Shapley share φ_C", vuc.normative_share],
        ["Dominant variance axis", vuc.dominant_axis],
        ["Verified ModelProvenance commitments", length(ledger)],
    ]
)
```

| Axis / Audit Item                          |                    Result |
|:-------------------------------------------|--------------------------:|
| Conception audit regime (4 ODE converters) | `:empirically_resolvable` |
| Aleatory disturbance Shapley share φ_V     |                     0.363 |
| Epistemic rainfall Shapley share φ_U       |                     0.087 |
| Converter-choice Shapley share φ_C         |                     0.549 |
| Dominant variance axis                     |                      `:C` |
| Verified ModelProvenance commitments       |                         5 |

``` julia
p3 = plot(
    traj_hub.t, vec(mean(traj_hub.u; dims = 2));
    label = "Hub P1 removed (cascade)", xlabel = "Time", ylabel = "Mean guild activity",
    title = "Pollinator Cascading Extinction", legend = :right, legendfontsize = 6,
    color = :crimson
)
plot!(p3, traj_spec.t, vec(mean(traj_spec.u; dims = 2)); label = "Specialist A3 removed (localised)", color = :steelblue, linestyle = :dash)

p4 = bar(
    ["Disturbance (V)", "Rainfall (U)", "Converter (C)"],
    [vuc.aleatory_share, vuc.data_reducible_share, vuc.normative_share];
    legend = false, ylabel = "Shapley variance share", ylims = (0.0, 1.0),
    title = "Three-Axis (V, U, C) Variance Attribution",
    color = [:steelblue, :darkorange, :purple]
)

png_figure(plot(p3, p4; layout = (1, 2), size = (860, 360)))
```

![](02_dryland_restoration_and_pollinator_cascades_files/figure-commonmark/cell-6-output-1.png)

## Summary

- **Coupled interventions break dryland traps**: in the
  vegetation–soil–water model, neither seeding alone nor soil repair
  alone overcomes the degraded attractor, whereas joint intervention
  activates the self-reinforcing $V \to S \to W \to V$ feedback loop.
- **Slow soil structure buffers shocks**: vegetation-only disturbances
  show high basin stability even when transient vegetation cover dips
  substantially, whereas shocks that also damage slow soil retention
  sharply shrink the recovery basin.
- **Audit converter sensitivity before recommending management
  actions**: conception audits and $(V, U, C)$ variance decomposition
  make it transparent when ecological conclusions are robust to the
  choice of continuous converter and when modelling assumptions dominate
  uncertainty.
- **Next step**: see [Vignette
  3](03_cld_signed_ranked_and_multilevel_ensembles.md)
  to work directly from signed causal loop diagrams, expert-elicited
  link rankings, and multilevel discrete networks.

## References

```@raw html
<div id="refs" class="references csl-bib-body hanging-indent">
```

```@raw html
<div id="ref-Arnoldi2018Recovery" class="csl-entry">
```

Arnoldi, J.-F., A. Bideault, M. Loreau, and B. Haegeman. 2018. “How
Ecosystems Recover from Pulse Perturbations: A Theory of Short- to
Long-Term Responses.” *Journal of Theoretical Biology* 436: 79–92.
<https://doi.org/10.1016/j.jtbi.2017.10.003>.

```@raw html
</div>
```

```@raw html
<div id="ref-Campbell2011PlantPollinatorAssembly" class="csl-entry">
```

Campbell, Colin, Suann Yang, Réka Albert, and Katriona Shea. 2011. “A
Network Model for Plant–Pollinator Community Assembly.” *Proceedings of
the National Academy of Sciences* 108 (1): 197–202.
<https://doi.org/10.1073/pnas.1008204108>.

```@raw html
</div>
```

```@raw html
<div id="ref-FatemiNasrollahi2023CascadingExtinctions"
class="csl-entry">
```

Fatemi Nasrollahi, Fatemeh Sadat, Colin Campbell, and Réka Albert. 2023.
“Predicting Cascading Extinctions and Efficient Restoration Strategies
in Plant–Pollinator Networks via Generalized Positive Feedback Loops.”
*Scientific Reports* 13 (1): 902.
<https://doi.org/10.1038/s41598-023-27525-3>.

```@raw html
</div>
```

```@raw html
<div id="ref-Gaucherel2021ConservationDiscreteEvents" class="csl-entry">
```

Gaucherel, C., C. Carpentier, I. R. Geijzendorffer, C. Noûs, and F.
Pommereau. 2021. “Discrete-Event Models for Conservation Assessment of
Integrated Ecosystems.” *Ecological Informatics* 61: 101205.
<https://doi.org/10.1016/j.ecoinf.2020.101205>.

```@raw html
</div>
```

```@raw html
<div id="ref-Holling1973Resilience" class="csl-entry">
```

Holling, C. S. 1973. “Resilience and Stability of Ecological Systems.”
*Annual Review of Ecology and Systematics* 4 (1): 1–23.
<https://doi.org/10.1146/annurev.es.04.110173.000245>.

```@raw html
</div>
```

```@raw html
<div id="ref-IngrischBahn2018Resilience" class="csl-entry">
```

Ingrisch, Johannes, and Michael Bahn. 2018. “Towards a Comparable
Quantification of Resilience.” *Trends in Ecology & Evolution* 33 (4):
251–59. <https://doi.org/10.1016/j.tree.2018.01.013>.

```@raw html
</div>
```

```@raw html
<div id="ref-Menck2013BasinStability" class="csl-entry">
```

Menck, Peter J., Jobst Heitzig, Norbert Marwan, and Jürgen Kurths. 2013.
“How Basin Stability Complements the Linear-Stability Paradigm.” *Nature
Physics* 9 (2): 89–92. <https://doi.org/10.1038/nphys2516>.

```@raw html
</div>
```

```@raw html
<div id="ref-NewmanPeresNeto2026" class="csl-entry">
```

Newman, Erica A., and Pedro R. Peres-Neto. 2026. “Essentially Contested
Concepts in Ecology.” *Ecological Monographs*, ahead of print.
<https://doi.org/10.1002/ecm.70098>.

```@raw html
</div>
```

```@raw html
<div id="ref-PauleveGaucherel2025EcologicalBooleanInference"
class="csl-entry">
```

Paulevé, Loïc, and Cédric Gaucherel. 2025. “Inference of Ecological
Networks and Possibilistic Dynamics Based on Boolean Networks from
Observations and Prior Knowledge.” *Methods in Ecology and Evolution* 16
(8): 1851–67. <https://doi.org/10.1111/2041-210X.70090>.

```@raw html
</div>
```

```@raw html
</div>
```
