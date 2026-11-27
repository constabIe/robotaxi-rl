// Learning curves: mean over seeds (line) and min–max over seeds (band).
#import "../lib.typ": lq

#let mode-style = (
  bc_ppo: (label: [BC → PPO], color: rgb("#1f77b4")),
  ppo: (label: [PPO from scratch], color: rgb("#d62728")),
  bc_ppo_gamma099: (label: [BC → PPO, $gamma = 0.99$], color: rgb("#999999")),
)

// Moving average over `w` iterations (training metrics are noisy).
#let smooth(ys, w: 5) = range(ys.len()).map(i => {
  let lo = calc.max(0, i - w + 1)
  let win = ys.slice(lo, i + 1)
  win.sum() / win.len()
})

#let learning-curve(curves, metric, ylabel, ylim: auto, width: 12cm, height: 4.2cm, legend: true) = {
  let plots = ()
  for (mode, style) in mode-style {
    if mode not in curves { continue }
    let runs = curves.at(mode)
    let xs = runs.at(0).iteration
    let series = runs.map(r => smooth(r.at(metric)))
    let n = calc.min(..series.map(s => s.len()))
    let xs = xs.slice(0, n)
    let mean = range(n).map(i => series.map(s => s.at(i)).sum() / series.len())
    let lo = range(n).map(i => calc.min(..series.map(s => s.at(i))))
    let hi = range(n).map(i => calc.max(..series.map(s => s.at(i))))
    plots.push(lq.fill-between(xs, lo, y2: hi, fill: style.color.transparentize(80%)))
    plots.push(lq.plot(xs, mean, mark: none, stroke: 1pt + style.color, label: if legend { style.label } else { none }))
  }
  lq.diagram(
    width: width,
    height: height,
    xlabel: [PPO iteration],
    ylabel: ylabel,
    ylim: ylim,
    legend: (position: right + bottom),
    ..plots,
  )
}
