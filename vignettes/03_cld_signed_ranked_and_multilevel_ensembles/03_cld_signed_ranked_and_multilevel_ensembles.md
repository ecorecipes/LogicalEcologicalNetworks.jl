# Causal Loop Diagrams, Signed and Ranked Ensembles, and Multilevel Ecological Networks
Simon Frost

- [From Signed Graphs and Ordinal Ranks to Ensembles of
  ODEs](#from-signed-graphs-and-ordinal-ranks-to-ensembles-of-odes)
- [Forgetful Projection and Inverse Boolean
  Enumeration](#forgetful-projection-and-inverse-boolean-enumeration)
- [Expert Elicitation, Ranked Ensembles, and Absorbing Extinction
  Boundaries](#expert-elicitation-ranked-ensembles-and-absorbing-extinction-boundaries)
- [Discrete FCM vs Continuous Relaxation
  Stability](#discrete-fcm-vs-continuous-relaxation-stability)
- [References](#references)

## From Signed Graphs and Ordinal Ranks to Ensembles of ODEs

A signed interaction graph specifies direct influence directions
$s_{ij} = \operatorname{sgn}(\partial f_i / \partial x_j)$, not a unique
gate or kinetic rate law (Levins 1974; Özesmi and Özesmi 2004). Ordinal
edge-strength rankings such as $-3, \ldots, +3$ likewise impose strict
partial-order inequalities $0 < a_e < a_f$ whenever $0 < |r_e| < |r_f|$
(Eq. 57) rather than cardinal multipliers, and unknown links must remain
explicitly indeterminate rather than silently zeroed.

This tutorial demonstrates the complete pipeline bridging
`LogicalEcologicalNetworks.jl`, `CausalLoopDiagrams.jl`, and
`ExpertElicitation.jl`:

1.  Forgetful projection from Boolean networks into
    `CausalLoopDiagrams`’s six-element `Polarity` rig
    (`to_causal_loop_diagram`) and inverse enumeration of compatible
    Boolean networks (`compatible_boolean_networks`).
2.  Structured expert elicitation (`ExpertElicitation.IDEAEstimate`)
    mapped into a `SignedRankedNetwork`
    (`ranked_network_from_elicitation`) and `RankedCausalLoopDiagram`,
    then sampled uniformly over the order polytope into
    additive-sigmoid, generalized Lotka–Volterra (Eq. 59), and
    Gross–Feudel generalized-model ensembles (Gross and Feudel 2006).
3.  Exact local stability divergence between discrete-time Fuzzy
    Cognitive Maps $x^{k+1} = T(x^k)$ and continuous relaxation ODEs
    $\tau \dot x = T(x) - x$ (Knight et al. 2014).
4.  Thomas (1991) multilevel ecological networks interpolated via
    piecewise-multilinear tensor products (Eq. 58) versus switching
    domains (Thomas 1991).

## Forgetful Projection and Inverse Boolean Enumeration

Projecting a Boolean network onto a `CausalLoopDiagram` forgets gate
structure: two positive activators map identically whether combined by
`AND` or `OR`, while non-unate gates such as `XOR` map to
`INDETERMINATE`. Conversely, `compatible_boolean_networks` recovers the
family of Boolean rules compatible with a diagram’s polarities.

``` julia
include("../_common.jl")
using CausalLoopDiagrams
using ExpertElicitation
using LinearAlgebra
using LogicalEcologicalNetworks
using Plots
using Random
using Statistics

bn_dry = dryland_vsw_network()
cld_dry = to_causal_loop_diagram(bn_dry; include_inputs = false)

cld_pos = causal_loop_diagram([
    link(:A, :Y, POSITIVE),
    link(:B, :Y, POSITIVE),
])
cld_ind = causal_loop_diagram([
    link(:A, :Y, INDETERMINATE),
    link(:B, :Y, INDETERMINATE),
])
bns_pos = compatible_boolean_networks(cld_pos; max_networks = 32)
bns_ind = compatible_boolean_networks(cld_ind; max_networks = 32)
n_nonunate_pos = count(
    bn -> is_unate(bn.rules[findfirst(==(:Y), bn.variables)], :A) === :indeterminate,
    bns_pos
)
n_nonunate_ind = count(
    bn -> is_unate(bn.rules[findfirst(==(:Y), bn.variables)], :A) === :indeterminate,
    bns_ind
)

md_table(
    ["Diagram Topology", "Compatible Boolean Networks", "Non-Unate (e.g. XOR) Rules"],
    [
        ["Two POSITIVE links (A+, B+ -> Y)", length(bns_pos), n_nonunate_pos],
        ["Two INDETERMINATE links (A?, B? -> Y)", length(bns_ind), n_nonunate_ind],
    ]
)
```

| Diagram Topology | Compatible Boolean Networks | Non-Unate (e.g. XOR) Rules |
|:---|---:|---:|
| Two POSITIVE links (A+, B+ -\> Y) | 8 | 0 |
| Two INDETERMINATE links (A?, B? -\> Y) | 32 | 4 |

## Expert Elicitation, Ranked Ensembles, and Absorbing Extinction Boundaries

We elicit five directed ecological interactions using Hemming et al.’s
(2018) four-step IDEA protocol (Hemming et al. 2018): strong positive
water-to-vegetation, weak positive soil-to-vegetation, moderate negative
grazing-to-vegetation, moderate positive vegetation-to-soil, and an
uncertain fire-to-soil interval straddling zero.
`ranked_network_from_elicitation` keeps the zero-straddling link
explicitly `indeterminate`.

``` julia
edges = [:Water => :Veg, :Soil => :Veg, :Grazing => :Veg, :Veg => :Soil, :Fire => :Soil]
judgements = [
    IDEAEstimate(0.60, 0.95, 0.80, 0.80; variable = :w_wv),
    IDEAEstimate(0.10, 0.35, 0.22, 0.80; variable = :w_sv),
    IDEAEstimate(-0.65, -0.30, -0.48, 0.80; variable = :w_gv),
    IDEAEstimate(0.35, 0.70, 0.55, 0.80; variable = :w_vs),
    IDEAEstimate(-0.45, 0.40, -0.05, 0.80; variable = :w_fs),
]

srn = ranked_network_from_elicitation(
    edges, judgements; max_rank = 3, scope = :target, zero_tol = 0.05, name = "Dryland Ranked"
)

# Also build matching RankedCausalLoopDiagram and realize all three ODE families
rcld = ranked_causal_loop_diagram([
    ranked_link(:Water => :Veg, 3),
    ranked_link(:Soil => :Veg, 1),
    ranked_link(:Grazing => :Veg, -2),
    ranked_link(:Veg => :Soil, 2),
    ranked_link(:Fire => :Soil, nothing),
])

ens_sig = realize_ode_ensemble(rcld; family = :sigmoid_additive, n_samples = 40, rng = Xoshiro(11))
ens_glv = realize_ode_ensemble(rcld; family = :glv, n_samples = 40, rng = Xoshiro(11))
ens_gm = realize_ode_ensemble(rcld; family = :generalized_model, n_samples = 200, rng = Xoshiro(11))

# Demonstrate absorbing zero boundary in Lotka-Volterra (I = 0) vs target regeneration in sigmoid
traj_sig_zero = simulate_realization(ens_sig[1], [0.8, 0.0, 0.6, 0.2, 0.3], (0.0, 12.0); dt = 0.05)
traj_glv_zero = simulate_realization(ens_glv[1], [0.8, 0.0, 0.6, 0.2, 0.3], (0.0, 12.0); dt = 0.05)

md_table(
    ["Ensemble / Diagnostic", "Result"],
    [
        ["Order-polytope constraints preserved across all draws", all(W -> verify_rank_order(rcld, W), ens_sig.weight_matrices)],
        ["Sigmoid Veg(T) from Veg(0) = 0 (target regeneration)", traj_sig_zero[:Veg][end]],
        ["gLV Veg(T) from Veg(0) = 0, I = 0 (absorbing extinction)", traj_glv_zero[:Veg][end]],
        ["Generalized-model locally stable fraction", ens_gm.stable_fraction],
        ["Generalized-model reactive fraction (ν_0 > 0)", ens_gm.reactive_fraction],
    ]
)
```

| Ensemble / Diagnostic                                    | Result |
|:---------------------------------------------------------|-------:|
| Order-polytope constraints preserved across all draws    |    yes |
| Sigmoid Veg(T) from Veg(0) = 0 (target regeneration)     |  0.591 |
| gLV Veg(T) from Veg(0) = 0, I = 0 (absorbing extinction) |    0.0 |
| Generalized-model locally stable fraction                |   0.99 |
| Generalized-model reactive fraction (ν_0 \> 0)           |  0.375 |

``` julia
p1 = plot(;
    xlabel = "Time", ylabel = "Vegetation state",
    title = "Ranked Sigmoid Ensemble vs gLV Absorbing Zero",
    legend = :bottomright, legendfontsize = 6
)
for k in 1:15
    tr = simulate_realization(ens_sig[k], [0.8, 0.25, 0.6, 0.2, 0.3], (0.0, 12.0); dt = 0.1)
    plot!(p1, tr.t, tr[:Veg]; color = :steelblue, alpha = 0.28, label = k == 1 ? "Sigmoid ensemble (Veg₀=0.25)" : "")
end
plot!(p1, traj_sig_zero.t, traj_sig_zero[:Veg]; color = :darkorange, linewidth = 2, linestyle = :dash, label = "Sigmoid from Veg₀=0")
plot!(p1, traj_glv_zero.t, traj_glv_zero[:Veg]; color = :crimson, linewidth = 2, label = "gLV from Veg₀=0 (I=0)")

p2 = scatter(
    ens_gm.spectral_abscissas, ens_gm.reactivities;
    xlabel = "Spectral abscissa max Re(λ)", ylabel = "Initial reactivity ν_0",
    title = "Generalized-Model Ensemble (n = 200)",
    alpha = 0.6, markersize = 3, color = :teal, label = "Sampled Jacobian",
    legend = :topleft, legendfontsize = 6, right_margin = 6Plots.mm
)
vline!(p2, [0.0]; linestyle = :dash, color = :black, label = "Stability boundary")
hline!(p2, [0.0]; linestyle = :dot, color = :gray, label = "Reactivity boundary")

png_figure(plot(p1, p2; layout = (1, 2), size = (860, 360)))
```

![](03_cld_signed_ranked_and_multilevel_ensembles_files/figure-commonmark/cell-4-output-1.png)

## Discrete FCM vs Continuous Relaxation Stability

Even when a discrete-time Fuzzy Cognitive Map $x^{k+1} = T(x^k)$ and its
continuous relaxation ODE $\tau \dot x = T(x) - x$ share the exact same
equilibrium $x^*$, their local stability criteria diverge because each
eigenvalue $\mu$ of $DT(x^*)$ shifts to $\lambda = (\mu - 1)/\tau$ in
the ODE. When $\mu < -1$, the discrete map oscillates or diverges while
the continuous ODE remains asymptotically stable.

``` julia
srn_fcm = SignedRankedNetwork([:Consumer], reshape([-1], 1, 1); semantics = :edge_sign)
ss_fcm = signed_sigmoid_ode(
    srn_fcm; W = reshape([-6.0], 1, 1), b = [3.0], tau = [2.0], steepness = [1.0]
)
fcm = fcm_stability_comparison(ss_fcm, [0.5])

# Simulate discrete FCM iterations vs continuous ODE from x0 = 0.55
n_iter = 20
x_disc = Vector{Float64}(undef, n_iter + 1)
x_disc[1] = 0.55
for k in 1:n_iter
    x_disc[k + 1] = evaluate_target(ss_fcm, [x_disc[k]])[1]
end
traj_cont = simulate_realization(ss_fcm, [0.55], (0.0, 20.0); dt = 0.05)

# Thomas (1991) 3-level ecological network (Eq. 58): Canopy & Herbivore with non-uniform reps
tbl_canopy = [2, 1, 0]     # high herbivory suppresses canopy
tbl_herb = [0, 1, 2]       # canopy supports herbivores
mn = MultilevelNetwork(
    [:Canopy, :Herbivore], [2, 2], [[:Herbivore], [:Canopy]], [tbl_canopy, tbl_herb];
    representatives = [[0.0, 0.35, 1.0], [0.0, 0.25, 1.0]],
    name = "Multilevel Canopy-Herbivore"
)
mr_lin = multilevel_interpolation(mn; tau = [2.0, 1.0], mode = :multilinear)
mr_sw = multilevel_interpolation(mn; tau = [2.0, 1.0], mode = :switching)
tr_lin = simulate_realization(mr_lin, [0.9, 0.05], (0.0, 18.0); dt = 0.05)
tr_sw = simulate_realization(mr_sw, [0.9, 0.05], (0.0, 18.0); dt = 0.05, method = :rk4)

p3 = plot(
    0:n_iter, x_disc;
    marker = :circle, markersize = 3, label = "Discrete FCM x^{k+1}=T(x^k) (μ=-1.5)",
    xlabel = "Step / Time", ylabel = "State", ylims = (0.0, 1.22),
    title = "Discrete FCM Instability vs Continuous Stability",
    legend = :topright, legendfontsize = 6
)
plot!(p3, traj_cont.t, traj_cont[:Consumer]; label = "Continuous ODE (λ=-1.25)", linewidth = 2)

p4 = plot(
    tr_lin.t, tr_lin[:Canopy];
    label = "Canopy (multilinear Eq. 58)", xlabel = "Time", ylabel = "Ecological level",
    title = "Multilevel Piecewise-Multilinear vs Switching",
    legend = :topright, legendfontsize = 6
)
plot!(p4, tr_lin.t, tr_lin[:Herbivore]; label = "Herbivore (multilinear)")
plot!(p4, tr_sw.t, tr_sw[:Canopy]; label = "Canopy (switching)", linestyle = :dash)
plot!(p4, tr_sw.t, tr_sw[:Herbivore]; label = "Herbivore (switching)", linestyle = :dot)

png_figure(plot(p3, p4; layout = (1, 2), size = (860, 360)))
```

![](03_cld_signed_ranked_and_multilevel_ensembles_files/figure-commonmark/cell-5-output-1.png)

## References

<div id="refs" class="references csl-bib-body hanging-indent">

<div id="ref-GrossFeudel2006GeneralizedModels" class="csl-entry">

Gross, Thilo, and Ulrike Feudel. 2006. “Generalized Models as a
Universal Approach to the Analysis of Nonlinear Dynamical Systems.”
*Physical Review E* 73 (1): 016205.
<https://doi.org/10.1103/PhysRevE.73.016205>.

</div>

<div id="ref-Hemming2018IDEA" class="csl-entry">

Hemming, Victoria, Mark A. Burgman, Anca M. Hanea, Marissa F. McBride,
and Bonnie C. Wintle. 2018. “A Practical Guide to Structured Expert
Elicitation Using the IDEA Protocol.” *Methods in Ecology and Evolution*
9 (1): 169–80. <https://doi.org/10.1111/2041-210X.12857>.

</div>

<div id="ref-KnightLloydPenn2014FCMFixedPoints" class="csl-entry">

Knight, Christopher J. K., David J. B. Lloyd, and Alexandra S. Penn.
2014. “Linear and Sigmoidal Fuzzy Cognitive Maps: An Analysis of Fixed
Points.” *Applied Soft Computing* 15: 193–202.
<https://doi.org/10.1016/j.asoc.2013.10.030>.

</div>

<div id="ref-Levins1974QualitativeAnalysis" class="csl-entry">

Levins, Richard. 1974. “Discussion Paper: The Qualitative Analysis of
Partially Specified Systems.” *Annals of the New York Academy of
Sciences* 231 (1): 123–38.
<https://doi.org/10.1111/j.1749-6632.1974.tb20562.x>.

</div>

<div id="ref-OzesmiOzesmi2004EcologicalFCM" class="csl-entry">

Özesmi, Uygar, and Stacy L. Özesmi. 2004. “Ecological Models Based on
People’s Knowledge: A Multi-Step Fuzzy Cognitive Mapping Approach.”
*Ecological Modelling* 176 (1–2): 43–64.
<https://doi.org/10.1016/j.ecolmodel.2003.10.027>.

</div>

<div id="ref-Thomas1991AsynchronousAutomata" class="csl-entry">

Thomas, René. 1991. “Regulatory Networks Seen as Asynchronous Automata:
A Logical Description.” *Journal of Theoretical Biology* 153 (1): 1–23.
<https://doi.org/10.1016/S0022-5193(05)80350-9>.

</div>

</div>
