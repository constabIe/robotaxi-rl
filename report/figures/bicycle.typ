// Single-track (bicycle) model: geometry, velocities, slip angles, forces.
#import "../lib.typ": cetz

#let bicycle = cetz.canvas(length: 1.3cm, {
  import cetz.draw: *

  let yaw = 20deg // heading
  let steer = 25deg // steering angle
  let lf = 2.2
  let lr = 2.6

  // World axes.
  line((-4.2, -2.2), (-3.2, -2.2), mark: (end: ">"), stroke: 0.5pt)
  line((-4.2, -2.2), (-4.2, -1.2), mark: (end: ">"), stroke: 0.5pt)
  content((-3.2, -2.2), $X$, anchor: "west", padding: 2pt)
  content((-4.2, -1.2), $Y$, anchor: "south", padding: 2pt)

  group({
    rotate(yaw)

    // Body and body-frame axes.
    line((-lr, 0), (lf, 0), stroke: 1.2pt)
    line((lf, 0), (lf + 2.4, 0), stroke: (dash: "dashed", thickness: 0.5pt), mark: (end: ">"))
    content((lf + 2.4, 0), $x$, anchor: "west", padding: 2pt)
    line((0, 0), (0, 1.6), stroke: (dash: "dashed", thickness: 0.5pt), mark: (end: ">"))
    content((0, 1.6), $y$, anchor: "south", padding: 2pt)

    // Centre of mass.
    circle((0, 0), radius: 0.12, fill: black)
    content((0.1, -0.15), [CoM], anchor: "north-west")

    // Rear wheel.
    rect((-lr - 0.45, -0.13), (-lr + 0.45, 0.13), fill: luma(80%))
    // Front wheel, turned by δ.
    group({
      translate((lf, 0))
      rotate(steer)
      rect((-0.45, -0.13), (0.45, 0.13), fill: luma(80%))
      line((0, 0), (1.5, 0), stroke: (dash: "dotted", thickness: 0.5pt))
      // Front lateral tyre force, perpendicular to the wheel.
      line((0, 0), (0, 1.3), stroke: 0.9pt + red, mark: (end: ">"))
      content((0, 1.3), text(fill: red, $F_(y f)$), anchor: "south", padding: 2pt)
    })
    // Rear lateral tyre force.
    line((-lr, 0), (-lr, 1.1), stroke: 0.9pt + red, mark: (end: ">"))
    content((-lr, 1.1), text(fill: red, $F_(y r)$), anchor: "south", padding: 2pt)

    // Front axle velocity and slip angle α_f.
    let vf-ang = steer - 10deg
    line((lf, 0), (lf + 1.5 * calc.cos(vf-ang), 1.5 * calc.sin(vf-ang)), stroke: 0.9pt + blue, mark: (end: ">"))
    content((lf + 1.5 * calc.cos(vf-ang), 1.5 * calc.sin(vf-ang)), text(fill: blue, $v_f$), anchor: "west", padding: 2pt)
    arc((lf + 1.1 * calc.cos(vf-ang), 1.1 * calc.sin(vf-ang)), start: vf-ang, stop: steer, radius: 1.1, stroke: 0.5pt)
    content((lf + 1.25 * calc.cos(steer + 4deg), 1.25 * calc.sin(steer + 4deg) + 0.05), text(0.8em, $alpha_f$), anchor: "south-west")
    // Steering angle δ.
    arc((lf + 0.75, 0), start: 0deg, stop: steer, radius: 0.75, stroke: 0.5pt)
    content((lf + 0.9, 0.15), text(0.8em, $delta$), anchor: "west")

    // Rear axle velocity.
    let vr-ang = -8deg
    line((-lr, 0), (-lr + 1.5 * calc.cos(vr-ang), 1.5 * calc.sin(vr-ang)), stroke: 0.9pt + blue, mark: (end: ">"))
    content((-lr + 1.5 * calc.cos(vr-ang), 1.5 * calc.sin(vr-ang)), text(fill: blue, $v_r$), anchor: "north", padding: 3pt)

    // CoM velocity.
    line((0, 0), (1.4, 0.45), stroke: 0.9pt + blue, mark: (end: ">"))
    content((1.4, 0.45), text(fill: blue, $v$), anchor: "south-west", padding: 1pt)

    // Dimensions l_f, l_r.
    line((-lr, -0.7), (0, -0.7), mark: (start: "|", end: "|"), stroke: 0.5pt)
    content((-lr / 2, -0.7), $l_r$, anchor: "north", padding: 3pt)
    line((0, -0.7), (lf, -0.7), mark: (start: "|", end: "|"), stroke: 0.5pt)
    content((lf / 2, -0.7), $l_f$, anchor: "north", padding: 3pt)
  })

  // Heading ψ relative to the X axis.
  line((0, 0), (1.6, 0), stroke: (dash: "dotted", thickness: 0.5pt))
  arc((1.3, 0), start: 0deg, stop: yaw, radius: 1.3, stroke: 0.5pt)
  content((1.45, 0.2), text(0.8em, $psi$), anchor: "west")
})
