// Lateral tyre force F_y / F_z = μ tanh(c_s α) for three road surfaces.
#import "../lib.typ": lq

#let tyre-plot = {
  let c-s = 20.89
  let alphas = lq.linspace(-0.3, 0.3, num: 121)
  let curve(mu) = alphas.map(a => mu * calc.tanh(c-s * a))
  lq.diagram(
    width: 9cm,
    height: 5cm,
    xlabel: $alpha$ + [, rad],
    ylabel: $F_y slash F_z$,
    legend: (position: right + bottom),
    lq.plot(alphas, alphas.map(a => c-s * a), mark: none, stroke: (dash: "dashed", paint: gray), label: [linear, $mu = 1$]),
    lq.plot(alphas, curve(1.0), mark: none, label: [$mu = 1$, dry]),
    lq.plot(alphas, curve(0.5), mark: none, label: [$mu = 0.5$, wet]),
    lq.plot(alphas, curve(0.1), mark: none, label: [$mu = 0.1$, ice]),
    ylim: (-1.2, 1.2),
  )
}
