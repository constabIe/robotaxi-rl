#import "lib.typ": *
#import "figures/bicycle.typ": bicycle
#import "figures/tyre.typ": tyre-plot
#import "figures/action-chain.typ": action-chain
#import "figures/curves.typ": learning-curve

#let env-eval = json("data/env_eval.json")

#show: setup.with(
  title: "Robotaxi: Environment and RL Agent",
  author: "Almir Avhadiev",
  email: "a.avkhadiev@innopolis.university",
  repo: "https://github.com/constabIe/robotaxi-rl",
  summary: [
    A JAX driving environment with single-track vehicle dynamics and a PPO agent that learns to
    drive in it (IAEML, Innopolis University).
  ],
)

= Environment <ch:env>

== Overview <sec:overview>

A car has to drive from the start S to the goal G on a grid map of $20 times 10$ cells without
hitting walls or moving obstacles. One cell is $8 med "m"$, so the map is $160 times 80 med "m"$. A path
planner provides a route; the agent controls throttle, brake and steering. The three maps (0, 1, 2),
the planner and the obstacle motion are given with the base environment; @fig:world shows map 1.

#figure(
  image("figures/map1.png", width: 100%),
  caption: [Map 1 in the pygame front-end during an autopilot episode.],
) <fig:world>

Formally, the environment is a partially observable Markov decision process (POMDP)
$
  (cal(S), cal(A), P, r, Omega, O).
$
At step $t$ the environment is in a state $s_t in cal(S)$, which the agent does not see. The agent
receives an observation $o_t = O(s_t) in Omega$ and chooses an action $a_t in cal(A)$. The
environment moves to the next state with the transition $P$, which here is deterministic,
$s_(t+1) = F(s_t, a_t)$, and pays the reward $r_t = r(s_t, a_t, s_(t+1))$. A flag $d_t$ marks the
end of the episode. One step lasts $1 slash 15 med "s"$:
$
  o_t stretch(->, size: #4em)^"policy" a_t stretch(->, size: #6em)^"environment" (o_(t+1), thin r_t, thin d_t).
$
The discount factor $gamma$ belongs to the learning problem (@sec:objective).

== State <sec:state>

The state holds everything needed to compute the next step:
$
  s_t = (underbrace(#[$X, Y, psi, v_x, v_y, r, delta$], "car"), thick
         underbrace(#[$bold(g), bold(O)^"stat", bold(O)^"mov", bold(V)^"mov", bold(P)$], "world"), thick
         t, thick a_(t-1)).
$
Two parameters are fixed for a whole episode and are not part of $s_t$: the map and the road grip
$mu$ (@sec:dynamics).

#figure(
  table(
    columns: (auto, 1fr, auto),
    align: (left, left, left),
    stroke: 0.4pt,
    table.header([*Component*], [*Meaning*], [*Changed by*]),
    [$X, Y, psi$], [position and heading of the car], [action, through the dynamics (@sec:dynamics)],
    [$v_x, v_y, r$], [forward speed, sideways speed, rotation speed (yaw rate)], [action, through the dynamics],
    [$delta$], [actual angle of the front wheels], [action, through the steering],
    [$a_(t-1)$], [previous action], [action (copied every step)],
    [$bold(g)$], [goal position], [fixed],
    [$bold(O)^"stat"$], [walls], [fixed],
    [$bold(O)^"mov"$, $bold(V)^"mov"$], [moving obstacles and their velocities], [world, independent of the agent],
    [$bold(P)$], [planned path to the goal, 100 grid cells], [world, re-planned from the current car position],
    [$t$], [step counter], [time],
  ),
  caption: [State components.],
) <tab:state>

The agent changes only the car directly. The path depends on the agent indirectly: every second
(15 steps) it is re-planned from the car's current position, so a car that drifts away gets a new
path from where it is. The obstacles move on their own, as given in the base environment.

The planner and the obstacles live on the grid, so the state stores positions in cells. The car
physics in @sec:dynamics works in metres and converts with the scale of $8 med "m"$ per cell
(@sec:episode-end).

At reset the car stands at the start cell at rest ($v_x = v_y = r = delta = 0$), heading along the
first segment of the planned path. For a fixed map and $mu$ the initial state is the same in
every episode.

== Action <sec:action>

The action is two continuous numbers:
$
  a_t = (u_a, u_delta) in [-1, 1]^2 .
$
They are converted to physical commands:
$
  a_"cmd" = cases(u_a thin a_max & "if" u_a >= 0 "(throttle)", u_a thin a_"brake" & "if" u_a < 0 "(brake)"),
  quad
  delta_"cmd" = u_delta thin delta_max .
$

#figure(
  table(
    columns: (auto, auto, 1fr),
    align: (left, right, left),
    stroke: 0.4pt,
    table.header([*Input*], [*Value*], [*Meaning*]),
    [$u_a = 1$], [$+3 med "m/s"^2$], [full throttle],
    [$u_a = -1$], [$-6 med "m/s"^2$], [full brake],
    [$u_delta = plus.minus 1$], [$plus.minus 0.6 med "rad"$ ($approx 34 degree$)], [full lock left / right],
    [$u_a = u_delta = 0$], [—], [coast; the wheels return to centre],
  ),
  caption: [Meaning of the action.],
) <tab:action>

The policy outputs a Gaussian (@sec:policy), and a symmetric range $[-1, 1]$ keeps physical units
out of the network; values outside the range are clipped. Braking is stronger than throttle, as in
real cars. The action is held constant for one step, $Delta t = 1 slash 15 med "s"$.

The action sets commands, and the car follows them only within physical limits:

- the wheels turn towards $delta_"cmd"$ with a delay and at most $1 med "rad/s"$ (@sec:dynamics);
- the real acceleration is limited by grip and reduced by rolling and air resistance;
- braking at rest does nothing, because there is no reverse gear.

So the same action has different effects depending on speed and road. On ice ($mu = 0.1$) full
lock turns the car very little: the tyre force reaches its grip limit and stops growing.

== Dynamics <sec:dynamics>

The transition $s_(t+1) = F(s_t, a_t)$ moves the car deterministically under the action; the world
(obstacles, path) is updated on its own (@sec:state). Positions here are in metres. The car part of the state,
$s^"car" = (X, Y, psi, v_x, v_y, r, delta)$, changes under the action through a chain of forces:

#figure(
  action-chain,
  caption: [How the action propagates through the model. Dashed arrows: feedback from the current
  velocities (slip angles, resistance).],
) <fig:chain>

=== Single-track model

The two wheels of each axle are merged into one, so the car becomes a "bicycle" with a front wheel
at distance $l_f$ and a rear wheel at distance $l_r$ from the centre of mass, $L = l_f + l_r$.
This is the standard single-track model for driving on a flat road @rajamani2012 @kong2015: it keeps
steering, sliding and rotation, and drops only roll and pitch.

#figure(bicycle, caption: [Single-track model. The rear slip angle $alpha_r$ is defined like
$alpha_f$, between the rear wheel and $v_r$.]) <fig:bicycle>

Newton's second law for the car, written in its own frame (x forward, y left), which turns with
the car:
$
  dot(v)_x &= (F_x - F_(y f) sin delta) / m + v_y r, \
  dot(v)_y &= (F_(y r) + F_(y f) cos delta) / m - v_x r, \
  dot(r) &= (l_f F_(y f) cos delta - l_r F_(y r)) / I_z .
$ <eq:dyn>

- $F_x$ pushes the car forward along its axis; $F_(y f)$ and $F_(y r)$ are the sideways forces of
  the front and rear tyres.
- The terms $v_y r$ and $-v_x r$ appear because the frame turns with the car: a velocity that is
  constant on the map changes when it is measured in a turning frame.
- Front and rear tyre forces act at different distances from the centre of mass, so together they
  rotate the car. $I_z$ is the moment of inertia about the vertical axis, the rotational analogue
  of mass.

The pose follows from the velocities: $dot(X) = v_x cos psi - v_y sin psi$,
$dot(Y) = v_x sin psi + v_y cos psi$, $dot(psi) = r$.

=== Tyres: why the car turns

A tyre produces a sideways force only when the wheel rolls in a direction different from the one it
points in. The angle between the two is the slip angle:
$
  alpha_f = delta - op("atan2")(v_y + l_f r, v_x), quad
  alpha_r = - op("atan2")(v_y - l_r r, v_x).
$ <eq:slip>
The force grows with the slip angle and levels off at the grip limit:
$
  F_(y i) = mu F_(z i) tanh(c_s alpha_i), quad F_(z f) = m g l_r / L, quad F_(z r) = m g l_f / L,
$ <eq:tyre>
where $F_z$ is the weight on the axle and $c_s$ the cornering stiffness, the initial slope of
$F_y slash (mu F_z)$ over $alpha$.

- Small $alpha$: the force is proportional to the angle (the linear tyre from the lecture).
- Large $alpha$: the force cannot exceed $mu F_z$, and the car slides.
- $mu$ is the road grip: $1.0$ dry, $0.5$ wet, $0.1$ ice.

The sideways and forward forces are limited separately, each by the full grip. A real tyre shares
one limit between them (the friction circle); I ignore this.

#figure(tyre-plot, caption: [Sideways tyre force relative to the axle load.]) <fig:tyre>

=== Forward force

The forward force is the engine or brake force minus rolling and air resistance, limited by grip:
$
  F_x = op("clip")(m a_"cmd" - C_(r r) m g tanh(v_x / v_0) - 1/2 rho C_d A v_x^2, thick -mu m g, thick mu m g),
$ <eq:fx>
with rolling resistance coefficient $C_(r r)$, air density $rho$, drag area $C_d A$ and gravity
$g$. The factor $tanh(v_x slash v_0)$, $v_0 = 0.5 med "m/s"$, is a smooth version of
$op("sign")(v_x)$, so rolling resistance vanishes when the car stands still. The car has no
reverse gear: the speed never goes below zero.

=== Steering

The wheels follow the steering command with a delay (time constant $tau_delta$) and turn at most
$dot(delta)_max = 1 med "rad/s"$:
$
  dot(delta) = op("clip")((delta_"cmd" - delta) / tau_delta, thick -dot(delta)_max, thick dot(delta)_max).
$ <eq:steer>
Turning from centre to full lock ($0.6 med "rad"$) takes at least $0.6 med "s"$, so the policy cannot turn the
wheel abruptly.

=== Low speed

When $v_x$ is close to zero, the slip angles @eq:slip become the angle of a vector with two tiny
components and change abruptly, and @eq:dyn becomes numerically unstable. At low speed the tyres
barely slide, so a simpler kinematic model is accurate @polack2017. It assumes zero slip angles, i.e. the
wheels roll exactly where they point, which gives
$
  r_k = (v_x tan delta) / L, quad v_(y,k) = l_r r_k .
$
In the kinematic model $r$ and $v_y$ are pulled towards these values with a time constant of
$0.05 med "s"$. The two models are blended by speed, as in @kabzan2019: for the velocities $bold(x) = (v_x, v_y, r)$,
$
  dot(bold(x)) = lambda dot(bold(x))_"dyn" + (1 - lambda) dot(bold(x))_"kin", quad
  lambda = op("clip")((v_x - 3) / (5 - 3), thin 0, thin 1),
$
so below $3 med "m/s"$ only the kinematic model works, above $5 med "m/s"$ only the full model, with a smooth
transition in between. In the full model the second argument of atan2 is $max(v_x, 1)$, so it stays
finite where its weight is zero.

=== Time step

One agent decision lasts $Delta t = 1 slash 15 med "s"$, and the action is held constant during it. The
physics inside is integrated in 16 sub-steps of $h = 1 slash 240 med "s"$ with the semi-implicit Euler
method: first the velocities are updated from the forces, then the position from the new
velocities. Explicit methods diverge when the step is too large compared with how fast the system
reacts. Linearising the sideways motion gives decay rates of about $205 slash v_x med "s"^(-1)$, and Euler
is stable when $h$ times this rate is below 2, i.e. above $0.43 med "m/s"$. The full model is only used
above $3 med "m/s"$.

=== Parameters

#figure(
  table(
    columns: (auto, auto, auto),
    align: (left, right, left),
    stroke: 0.4pt,
    table.header([*Parameter*], [*Value*], [*Meaning*]),
    [$m$, $I_z$], [$1093.3 med "kg"$, $1791.6 med "kg" dot "m"^2$], [mass, moment of inertia (CommonRoad vehicle model 2, a BMW 320i @althoff2020)],
    [$l_f$, $l_r$], [$1.156 med "m"$, $1.423 med "m"$], [centre of mass to front / rear axle],
    [$c_s$], [$20.89 med "rad"^(-1)$], [cornering stiffness],
    [$mu$], [1.0 / 0.5 / 0.1], [grip: dry / wet / ice],
    [$delta_max$, $dot(delta)_max$, $tau_delta$], [$0.6 med "rad"$, $1 med "rad/s"$, $0.1 med "s"$], [steering limit, steering speed, steering delay],
    [$a_max$, $a_"brake"$], [$3 med "m/s"^2$, $6 med "m/s"^2$], [maximum acceleration and braking],
    [$C_(r r)$, $C_d A$, $v_0$], [0.015, $0.6 med "m"^2$, $0.5 med "m/s"$], [rolling and air resistance],
    [$rho$, $g$], [$1.2 med "kg/m"^3$, $9.81 med "m/s"^2$], [air density, gravity],
    [$Delta t$, $h$], [$1 slash 15 med "s"$, $1 slash 240 med "s"$], [decision step, physics sub-step],
  ),
  caption: [Vehicle model parameters.],
) <tab:vehicle>

== Observation <sec:observation>

The agent does not see the state directly. It receives 39 numbers computed from the state,
$
  o_t = O(s_t) in RR^39 .
$
Two rules apply to every feature. Directions are measured relative to the car (x forward, y
left), not on the map, so a situation such as "wall $10 med "m"$ ahead" looks the same anywhere on the map
and the policy can reuse what it learned. Each feature is divided by a typical value, so that all
inputs of the network are roughly between $-1$ and $1$.

The car position is projected onto the closest segment of the planned path. This gives the signed
lateral offset $e_"lat"$ (distance to the path in cells, positive to the left) and the heading
error $e_psi$ (angle between the car and the path direction).

#figure(
  table(
    columns: (auto, auto, 1fr, 1fr),
    align: (left, center, left, left),
    stroke: 0.4pt,
    table.header([*Feature*], [*Dim*], [*Definition*], [*Why*]),
    [own motion], [4], [$v_x slash v_"lim"$, $v_y slash v_"lim"$, $r$ (rad/s, already small), $delta slash delta_max$], [position alone does not show speed or sliding],
    [previous action], [2], [$a_(t-1)$], [needed to judge the smoothness penalty of the reward],
    [path error], [3], [$e_"lat" slash 2$ cells, $cos e_psi$, $sin e_psi$], [how far and how crooked the car is relative to the path],
    [path preview], [10], [5 path points, every 2nd one, up to about 9 cells ($72 med "m"$) ahead, car frame, divided by $rho_p$], [shows upcoming turns],
    [goal], [3], [distance divided by the map diagonal (22.4 cells), unit vector to the goal in the car frame], [direction to the goal even if the path is poor],
    [rays], [16], [distance to the first obstacle along 16 rays over 360°, capped and divided by $rho_p$], [sees walls and moving obstacles],
    [time], [1], [$1 - t slash T$], [makes the time limit predictable],
  ),
  caption: [Observation vector. $v_"lim" = 10 med "m/s"$, $rho_p = 5$ cells ($40 med "m"$), $T$ is the episode length.],
) <tab:obs>

The rays are given by the base environment; I cap them at $rho_p = 40 med "m"$.

The action shows up in the next observation as follows:

- throttle or brake changes $v_x$, and then the rays and path points get closer faster;
- steering changes $delta$ and $r$; the heading then turns, so $e_psi$, the path preview, the goal
  direction and the rays all rotate;
- the action itself is visible one step later as $a_(t-1)$.

The agent cannot see everything, so the task is partially observable. Hidden from it are:

- the road grip $mu$, which it can only guess from how the car responds;
- the velocities of moving obstacles: one snapshot of the rays shows where they are, not where they
  go;
- anything farther than $40 med "m"$ or behind a closer obstacle;
- the map as a whole, apart from the planned path and the rays.

== Reward <sec:reward>

After every step the agent gets one number $r_t = r(s_t, a_t, s_(t+1))$. It is a sum of a progress
term, small penalties and two one-time terms at the end of the episode:
$
  r_t = & underbrace(w_p op("clip")(D_t - D_(t+1), plus.minus Delta_max), "progress")
        - underbrace(w_"lat" e_"lat"^2, "off path")
        - underbrace(w_v [v_x - v_"lim"]_+^2, "speeding")
        - underbrace(w_u norm(a_t - a_(t-1))^2, "jerky control") \
        & - underbrace(w_(a y) [ |a_y| - a_"comf" ]_+^2, "discomfort")
        - underbrace(w_t, "time")
        + underbrace(R_g bb(1)_"goal", "goal")
        - underbrace(R_c (1 + v_x / v_"lim") bb(1)_"crash", "crash").
$ <eq:reward>

- $D$ is the distance to go in metres: the distance from the car to the planned path plus the
  remaining path length from that point to the goal.
- $Delta_max = 2 med "m"$ limits the progress per step.
- $a_y = v_x r$ is the sideways acceleration a passenger feels.
- $[x]_+ = max(x, 0)$; $bb(1)$ is 1 if the event happened and 0 otherwise.

#figure(
  table(
    columns: (auto, auto, 1fr, 1fr),
    align: (left, left, left, left),
    stroke: 0.4pt,
    table.header([*Term*], [*Weight*], [*What it asks for*], [*How the action affects it*]),
    [progress], [$w_p = 1 med "m"^(-1)$], [drive along the path towards the goal], [throttle increases it, steering keeps the car on the path],
    [off path], [$w_"lat" = 0.002 med "m"^(-2)$], [stay near the planned path], [steering],
    [speeding], [$w_v = 0.01 med "s"^2"/m"^2$, $v_"lim" = 10 med "m/s"$], [do not exceed $36 med "km/h"$], [throttle and brake],
    [jerky control], [$w_u = 0.02$], [change the controls smoothly], [directly: the change of the action],
    [discomfort], [$w_(a y) = 0.01 med "s"^4"/m"^2$, $a_"comf" = 3 med "m/s"^2$], [no hard cornering], [steering at high speed],
    [time], [$w_t = 0.01$], [do not wait], [—],
    [goal], [$R_g = 10$], [reach the goal], [the whole trajectory],
    [crash], [$R_c = 5$], [no collisions, stay on the map], [the whole trajectory; worse at higher speed],
  ),
  caption: [Reward terms.],
) <tab:reward>

Progress is the main signal. The agent earns 1 per metre driven along the path towards the goal and
loses 1 per metre driven back. Without the clip, the progress terms of an episode add up exactly to
the net distance driven towards the goal, $sum_t (D_t - D_(t+1)) = D_0 - D_T$, so driving in
circles or back and forth earns nothing. The clip and path re-planning make this sum approximate.
Both $D_t$ and $D_(t+1)$ are measured on the same path, and the clip at $2 med "m"$ stops a jump of the
path after re-planning from creating spurious progress. The term is a potential-based shaping
reward with potential $-D$ @ng1999.

The penalties describe the rest of a good taxi ride: stay on the route, keep the speed limit, drive
smoothly, avoid hard cornering. They are small. At $5 med "m/s"$ the progress is about $0.33$ per step and
the penalties are a fraction of it, so driving towards the goal always pays more than standing
still. The time cost $w_t$ makes waiting slightly negative.

The episode ends with $+10$ for reaching the goal. A collision or leaving the map costs
$-5 (1 + v_x slash v_"lim")$: a crash at the speed limit costs twice as much as a crash at
standstill, so the penalty depends on the speed that caused it. A timeout gives no end term.

These weights have a weak spot. Standing still until the time limit costs
$900 times w_t = 9$, more than a slow crash ($approx 5$), so crashing early is cheaper than waiting.
Driving to the goal pays far more than both, and the autopilot results in @sec:env-results show
the intended order, but a learning agent could find this shortcut; @sec:env-difficulties lists it.

== Episode end <sec:episode-end>

An episode ends in one of four ways. Three of them are terminations, where the task is over. The
fourth is a truncation: the time limit cuts the episode short.

#figure(
  table(
    columns: (auto, 1fr, auto, auto),
    align: (left, left, left, left),
    stroke: 0.4pt,
    table.header([*Event*], [*Condition*], [*Type*], [*Reward*]),
    [goal], [car centre within 1 cell ($8 med "m"$) of the goal], [termination], [$+R_g$],
    [collision], [car centre closer than 0.625 cell ($5 med "m"$) to an obstacle centre], [termination], [$-R_c (1 + v_x slash v_"lim")$],
    [off map], [car centre outside the map (possible on map 2, which has an opening)], [termination], [$-R_c (1 + v_x slash v_"lim")$],
    [time limit], [$t >= T$, $T = 900$ steps ($60 med "s"$)], [truncation], [none],
  ),
  caption: [Episode end conditions.],
) <tab:episode-end>

All conditions are checked on the state after the step. The base environment checks the state before the
step, which would report a crash one step late.

The map grid is scaled to $8 med "m"$ per cell. Obstacles are discs of radius 0.5 cell ($4 med "m"$) inscribed in
their cells, and the car is a disc of radius $1 med "m"$, i.e. $1 slash 8$ cell. They touch when the
distance between centres is
$
  0.5 + 1 slash 8 = 0.625 "cell".
$
The base environment uses 1 cell instead, which does not work with its own planner. Diagonal path segments pass
wall corners at $1 slash sqrt(2) approx 0.71$ cell from the wall centre, so with a threshold of
1 cell the planned path itself would collide. With 0.625 cell the planned path is drivable, with
about 0.09 cell ($0.7 med "m"$) to spare at such corners.

The actions that end an episode early are:

- collision: entering a turn too fast, braking too late, sliding on a low-grip road, or not
  giving way to a moving obstacle;
- off map: driving out through the opening on map 2;
- time limit: driving too slowly or stopping.

After a termination nothing more happens, so the value of the final state is zero. After a
truncation the car could have continued, so its value is not zero @pardo2018; in training the
critic estimates it (@sec:objective). The remaining time is part of the observation, so the agent can see
the time limit coming.

== Autopilot <sec:autopilot>

The autopilot is a hand-written driver. It checks that the reward ranks good driving above bad
driving, records the videos and serves as the expert for pre-training in Chapter 2 (@sec:bc).

For steering it uses pure pursuit @coulter1992. It picks a target point on the path at distance
$l_d = op("clip")(0.8 v_x, 3, 8) med "m"$ ahead and steers along the circle through that point:
$
  delta = arctan((2 L sin eta) / l_d),
$
where $eta$ is the angle to the target point in the car frame.

Its target speed is the smallest of three limits:
$
  v_"ref" = min(underbrace(5 "m/s", "cruise"), thin
                underbrace(sqrt(a_(y,max) R_"turn"), "curve"), thin
                underbrace(sqrt(a_"brake" thin d_"free"), "obstacle ahead")),
$
where $R_"turn" = l_d slash (2 sin eta)$ is the radius of the pursuit circle and $d_"free"$ the
distance to the nearest obstacle along the ray pointing straight ahead, minus a margin of 0.2 cell.
The curve limit uses $a_(y,max) = 2 med "m/s"^2$, below the comfort threshold of the reward ($3 med "m/s"^2$). The
obstacle limit is the speed from which the car stops in $d_"free"$ using half of its braking
capacity (the full-braking formula would be $sqrt(2 a_"brake" d_"free")$). A proportional
controller tracks the target speed, $a_"cmd" = op("clip")(1.5 (v_"ref" - v_x), -a_"brake", a_max)$,
and the commands are converted back to an action: $u_delta = delta slash delta_max$ and
$u_a = a_"cmd" slash a_max$ (or $slash a_"brake"$ when braking).

The autopilot is tuned for a dry road and does not know $mu$.

== Results <sec:env-results>

The videos and the steps to reproduce these results are in the README of the repository.

=== Braking test

Full braking from $10 med "m/s"$, compared with the formula $v_0^2 slash (2 min(a_"brake", mu g))$:

#figure(
  table(
    columns: 3,
    align: (center, right, right),
    stroke: 0.4pt,
    table.header([*$mu$*], [*Simulated, m*], [*Formula, m*]),
    ..env-eval.braking.map(r => (
      [#r.mu], [#calc.round(r.simulated, digits: 2)], [#calc.round(r.closed_form, digits: 2)],
    )).flatten(),
  ),
  caption: [Braking distance from $10 med "m/s"$. On a dry road braking is limited by the brakes, and
  rolling and air resistance add to it, so the car stops earlier than the formula says. On wet and
  icy roads the grip limit $mu m g$ caps the total force, and the resistance no longer helps.],
) <tab:braking>

=== Autopilot and random policy

The autopilot and a uniformly random policy, at most 900 steps each:

#let fmt-ep(r) = (
  [#calc.round(r.at("return"), digits: 1)], [#r.steps], [#r.outcome],
)
#figure(
  table(
    columns: 8,
    align: (center, center, right, right, left, right, right, left),
    stroke: 0.4pt,
    table.header(
      table.cell(rowspan: 2)[*Map*], table.cell(rowspan: 2)[*$mu$*],
      table.cell(colspan: 3, align: center)[*Autopilot*], table.cell(colspan: 3, align: center)[*Random*],
      [*Return*], [*Steps*], [*End*], [*Return*], [*Steps*], [*End*],
    ),
    ..{
      let auto-rows = env-eval.episodes.filter(r => r.policy == "autopilot")
      let rand-rows = env-eval.episodes.filter(r => r.policy == "random")
      auto-rows.zip(rand-rows).map(((a, b)) => (
        [#a.map], [#a.mu], ..fmt-ep(a), ..fmt-ep(b),
      )).flatten()
    },
  ),
  caption: [Episode returns.],
) <tab:episodes>

- The reward ranks the policies as intended: about $+125$ for the autopilot reaching the goal and
  about $-70$ for random driving.
- The random car barely leaves the start, and maps 0 and 1 have the same start area, so its returns
  on these maps are identical. They consist almost entirely of penalties, mostly for jerky control
  and time.
- On ice ($mu = 0.1$) the autopilot, tuned for dry roads, slides into a wall: the tyres reach their
  grip limit and the car does not follow the steering.
- On map 2 the autopilot hits a moving obstacle, because it brakes only for what its forward ray
  sees and does not predict motion. A learned policy should do better here.


== Difficulties <sec:env-difficulties>

The base environment could not be extended by overriding single methods: its step calls its own
observation function directly and checks the episode end before the car moves. I re-implemented
step and reset and check the end conditions on the new state. Its re-planning condition also
re-planned the path almost every frame; once per second (15 steps) is enough.

The car model produced NaN at standstill, even in a branch with zero weight, because the slip
angles divide by $v_x$. The kinematic model at low speed, the blending and $max(v_x, 1)$ inside
atan2 remove it (@sec:dynamics).

With the base collision radius every planned path touched a wall, and the car crashed at the first
corner. The scale of $8 med "m"$ per cell and a collision radius of the car's size fix this
(@sec:episode-end). The planned path starts one cell ahead of the car, so the remaining length did
not change until the car passed the first path point, and there was no progress reward at the
start; the distance from the car to the path is therefore part of $D$ (@sec:reward).

The reset always returns the same initial state, so an agent could memorise one trajectory;
Chapter 2 trains from random starts on all maps with two road grips (@sec:setup). Waiting until the
time limit ($-9$) costs more than a slow crash ($approx -5$). No trained policy waits or crashes on
purpose; a related effect, riskier driving late in training, was fixed on the learning side
(@sec:rl-difficulties).

= RL agent <ch:rl>

#let rl = json("data/rl.json")
#let pct(x) = [#calc.round(100 * x, digits: 0)%]
#let fmt(x, d: 1) = [#calc.round(x, digits: d)]
#let mean-of(xs) = xs.sum() / xs.len()

// Mean ± std over seeds, in percent; no ± for single runs (random, autopilot).
#let pm(r, key) = {
  let m = calc.round(100 * r.at(key), digits: 0)
  let s = calc.round(100 * r.at(key + "_std"), digits: 0)
  if r.at(key + "_std") > 0 [#m ± #s] else [#m]
}

I chose PPO with a Gaussian policy and a separate critic, advantages from GAE, and pre-training by
behaviour cloning of the autopilot with DAgger. Two variants are compared: PPO from scratch and
BC → PPO, which starts PPO from the pre-trained policy (@alg:ppo). Training uses all three maps on
dry and wet roads; ice is kept for testing.

== Learning problem <sec:mdp>

The agent sees observations, not states, so it solves the POMDP of @sec:overview with a memoryless
policy $a_t tilde pi_theta (dot | o_t)$. For the car this loses little: its velocities, wheel angle
and previous action are part of $o_t$. Two quantities stay hidden, the grip $mu$ and the velocities
of the moving obstacles (@sec:observation); without memory the policy can react to them but cannot
estimate them.

#figure(
  table(
    columns: (auto, 1fr, auto),
    align: (left, left, left),
    stroke: 0.4pt,
    table.header([*Symbol*], [*Here*], [*Defined in*]),
    [$s_t$], [car, obstacles, path, time], [@sec:state],
    [$o_t in RR^39$], [body-frame features, path, goal, 16 rays], [@sec:observation],
    [$a_t in [-1, 1]^2$], [throttle/brake and steering], [@sec:action],
    [$s_(t+1) = F(s_t, a_t)$], [vehicle model and world update, deterministic], [@sec:dynamics],
    [$r_t$], [progress minus penalties, goal and crash terms], [@sec:reward],
    [$d_t$], [goal, crash, off map (termination); $T = 900$ steps (truncation)], [@sec:episode-end],
    [$gamma$], [$0.995$], [@sec:objective],
  ),
  caption: [The learning problem in terms of Chapter 1.],
) <tab:mdp>

== Policy and value <sec:policy>

=== Policy

The policy turns an observation into a probability distribution over actions. For continuous
actions the usual choice is a Gaussian. A neural network, the actor, computes the mean
$mu_theta (o)$; the two action components (throttle and steering) are sampled independently, each
with its own standard deviation $sigma_i$, which is learned but does not depend on the observation:
$
  pi_theta (a | o) = cal(N)(a; thin mu_theta (o), thin "diag"(sigma_1^2, sigma_2^2)).
$
The mean is the action the policy currently prefers, and $sigma_i$ sets how far it explores around
it. During training the action is sampled from this distribution; at test time the policy simply
takes the mean, $a = mu_theta (o)$.

Both learning methods work with the log-probability of an action: behaviour cloning makes the
autopilot's actions likely (@sec:bc), and PPO compares the probability of the same action under the
old and the new policy (@sec:ppo). For a Gaussian it is explicit:
$
  log pi_theta (a | o) = - sum_(i=1)^2 [ (a_i - mu_i)^2 / (2 sigma_i^2) + log sigma_i ] + "const".
$ <eq:gauss>
It is high for actions close to the mean and falls with the squared distance from it. The entropy
$cal(H)[pi_theta] = sum_i log sigma_i + "const"$ measures how random the policy is; PPO can reward
it to keep exploring, but here its weight is zero (@sec:hyperparameters).

A sample can fall outside $[-1, 1]$. The environment clips it, and the policy itself stays a plain
Gaussian: $log pi$ is computed for the sample before clipping. The common alternative squashes the
sample, $a = tanh z$ with Gaussian $z$, so that it always lies in $(-1, 1)$. Then an action of
exactly $plus.minus 1$ needs $z = plus.minus infinity$, and its log-probability is $-infinity$. The autopilot often
outputs exactly $plus.minus 1$ (full brake, full lock), so behaviour cloning of its actions would
not work with $tanh$.

=== Value

The critic $V_phi (o)$ predicts the expected return from an observation, that is, how good the
current situation is for the policy. It is needed only during training, to compute advantages
(@sec:objective). Actor and critic are two separate networks with the same body: two hidden layers
of 256 units with $tanh$ activations ($39 -> 256 -> 256 -> 2$ for the actor, $-> 1$ for the
critic), initialised orthogonally. The last actor layer is scaled by $0.01$, so an untrained policy
outputs actions close to zero: it starts by rolling straight, and its exploration comes from
$sigma$ alone.

=== Input normalisation

The features are scaled by hand (@sec:observation), but their means and spreads still differ. Both
networks therefore see standardised inputs: each feature minus its running mean $m$, divided by its
running standard deviation $sqrt(v)$, and clipped to guard against rare outliers,
$
  tilde(o) = op("clip")((o - m) / sqrt(v + 10^(-8)), -10, 10).
$
The statistics cover all $n$ observations seen so far. After a new batch of $k$ observations with
mean $overline(x)$ and variance $v_B$ they are updated without storing old observations
@chan1979:
$
  Delta = overline(x) - m, quad n' = n + k, quad
  m' = m + Delta k / n', quad
  v' = (n v + k v_B + Delta^2 n k slash n') / n'.
$
The trained networks expect inputs standardised with exactly these statistics, so they are saved in
the checkpoint.

== Objective <sec:objective>

=== Return and advantage

With discount $gamma in [0, 1)$ the return and the training objective are
$
  G_t = sum_(k=0)^(T-t-1) gamma^k r_(t+k), quad J(theta) = EE_(tau tilde pi_theta) [G_0],
$
and the value, action value and advantage are
$
  V^pi (s) = EE_pi [G_t | s_t = s], quad
  Q^pi (s, a) = EE_pi [G_t | s_t = s, a_t = a], quad
  A^pi (s, a) = Q^pi (s, a) - V^pi (s).
$
With $gamma = 0.995$ rewards count over about $1 slash (1 - gamma) = 200$ steps ($13 med "s"$),
which covers the time between a braking decision and the crash it prevents.

=== Policy gradient

Using $nabla_theta p_theta (tau) = p_theta (tau) nabla_theta log p_theta (tau)$, where only the
policy terms of $log p_theta (tau)$ depend on $theta$, and dropping rewards before $t$, which do
not depend on $a_t$:
$
  nabla_theta J
  = EE_tau [ nabla_theta log p_theta (tau) thin G_0 ]
  = EE_tau [ sum_t nabla_theta log pi_theta (a_t | o_t) thin G_t ].
$
A baseline $b(s_t)$ can be subtracted from $G_t$ without bias, since
$
  EE_(a tilde pi) [nabla_theta log pi_theta (a | s) thin b(s)]
  = b(s) nabla_theta integral pi_theta (a | s) d a
  = b(s) nabla_theta 1 = 0.
$
With $b = V^pi$ the weight becomes the advantage, which has lower variance than $G_t$:
$
  nabla_theta J = EE [ sum_t nabla_theta log pi_theta (a_t | o_t) thin A^pi (s_t, a_t) ].
$ <eq:pg>

=== Advantage estimation

The critic gives the one-step estimate
$
  delta_t = r_t + gamma (1 - d_t) V_phi (o_(t+1)) - V_phi (o_t),
$
where $d_t = 1$ only for terminations. A truncation ends the episode because of the time limit,
so the value after it is not zero @pardo2018. After an auto-reset $o_(t+1)$ already belongs to the
next episode; the environment therefore also returns the last observation $o^"final"_(t+1)$, and a
truncated step gets the reward $r_t + gamma V_phi (o^"final"_(t+1))$ and is treated as the end of
the trajectory.

Generalised advantage estimation @schulman2016 weights $n$-step estimates by
$(1 - lambda) lambda^(n-1)$:
$
  hat(A)_t = sum_(l=0)^infinity (gamma lambda)^l delta_(t+l)
  quad => quad
  hat(A)_t = delta_t + gamma lambda (1 - "done"_t) hat(A)_(t+1).
$ <eq:gae>
$lambda = 0$ gives $delta_t$ (low variance, biased by errors of $V_phi$), $lambda = 1$ gives
$G_t - V_phi (o_t)$ (unbiased, high variance); I use $lambda = 0.95$. The critic regresses on
$hat(R)_t = hat(A)_t + V_phi (o_t)$ with $L^V (phi) = 1/2 EE_t [ (V_phi (o_t) - hat(R)_t)^2 ]$.
Rewards are scaled by $0.1$, so value targets stay of order 1 to 10.

== PPO <sec:ppo>

=== Surrogate objective

@eq:pg holds only at the current $theta$: after a large step the state distribution changes and the
estimate no longer describes the new policy, so plain policy gradient uses each batch for one small
step. For an old policy $pi$ and a new one $pi'$ the performance difference lemma @kakade2002 gives
$
  J(pi') - J(pi) = EE_(tau tilde pi') [ sum_t gamma^t A^pi (s_t, a_t) ].
$
Replacing the states of $pi'$ by those of $pi$ and reweighting the actions by importance sampling,
$
  EE_(a tilde pi') [A^pi (s, a)] = EE_(a tilde pi) [ (pi'(a | s)) / (pi(a | s)) A^pi (s, a) ],
$
gives the surrogate
$
  L(theta) = EE_(t) [ rho_t (theta) hat(A)_t ], quad
  rho_t (theta) = (pi_theta (a_t | o_t)) / (pi_(theta_"old") (a_t | o_t)),
$
which matches $J$ to first order at $theta_"old"$ and is accurate only near it. TRPO
@schulman2015 maximises $L$ under the constraint
$EE[op("KL")(pi_(theta_"old") || pi_theta)] <= delta$, which needs second-order optimisation.

=== Clipped objective

PPO @schulman2017 replaces the constraint by clipping:
$
  L^"CLIP" (theta) = EE_t [ min( rho_t hat(A)_t, thin op("clip")(rho_t, 1 - epsilon, 1 + epsilon) hat(A)_t ) ],
  quad epsilon = 0.2 .
$ <eq:clip>
For $hat(A)_t > 0$ increasing $rho_t$ helps up to $1 + epsilon$, and the gradient is zero beyond;
for $hat(A)_t < 0$ decreasing it helps down to $1 - epsilon$. The $min$ makes $L^"CLIP"$ a lower
bound of the unclipped objective, so a change that makes the objective worse is never clipped
away. The same batch can therefore be used for several epochs of minibatch updates.

=== Loss

Actor and critic are trained together on
$
  cal(L)(theta, phi) = -L^"CLIP" (theta) + c_V L^V (phi) - c_H EE_t cal(H)[pi_theta].
$
Advantages are standardised in each minibatch. During training I log the approximate KL between
old and new policy, $EE[(rho_t - 1) - log rho_t]$, the clipped fraction and the explained variance
of the critic.

== Pre-training <sec:bc>

=== Behaviour cloning

The autopilot (@sec:autopilot) already drives well on dry and wet roads, so the policy is first
trained to imitate it. With expert data $cal(D) = {(o, a^E)}$ the actor maximises the likelihood
of the expert actions:
$
  L_"BC" (theta) = EE_((o, a^E) tilde cal(D)) [ -log pi_theta (a^E | o) ]
  = EE [ sum_i ((a_i^E - mu_(theta,i)(o))^2) / (2 sigma_i^2) + log sigma_i ] + "const".
$
For a fixed mean, $partial L_"BC" slash partial sigma_i = 0$ gives
$sigma_i^2 = EE[(a_i^E - mu_i)^2]$, the imitation error. The autopilot is deterministic, so BC
ends with $sigma approx 0.01$, a policy that does not explore.

=== DAgger

BC learns on the states the expert visits; the learned policy makes small errors and drifts into
states the expert never visited. If it errs with probability $epsilon$ per step on expert states,
the cost over $T$ steps can grow as $O(epsilon T^2)$ @ross2010. DAgger @ross2011 collects data with
the learner and labels it with the expert, which reduces this to $O(epsilon T)$. In iteration
$i = 0, dots, 4$ I

+ run the mixture "expert with probability $beta_i$, else the current policy", $beta_i = 0.5^i$;
+ label every visited state with the autopilot action $a^E = pi^E (s)$;
+ add the pairs to $cal(D)$ and train the actor on all of $cal(D)$.

The autopilot is a JAX function, so the labels are computed inside the same compiled rollout as the
environment steps.

=== Starting PPO from BC

Starting PPO from the BC policy needs three changes:

- $sigma$ is raised to at least $sigma_min = 0.2$, so the policy explores;
- a BC actor comes with a random critic whose advantages are noise, so the first 20 iterations
  update only the critic;
- the loss of @sec:ppo gets the term
  $alpha_k EE_t [ op("KL")(pi_theta (dot | o_t) || pi_"ref" (dot | o_t)) ]$, which keeps the policy
  near the BC policy $pi_"ref"$, similar to the demonstration term of DAPG @rajeswaran2018;
  $alpha_k = 0.98^k$ fades within about 200 iterations. For diagonal Gaussians
  $op("KL")(cal(N)_1 || cal(N)_2) = sum_i [ log sigma_(2,i) slash sigma_(1,i)
  + (sigma_(1,i)^2 + (mu_(1,i) - mu_(2,i))^2) slash (2 sigma_(2,i)^2) - 1 slash 2 ]$.

#figure(
  kind: "algorithm",
  supplement: [Algorithm],
  pseudocode-list(booktabs: true, title: [*BC → PPO*])[
    + collect autopilot data, DAgger iterations $i = 0..4$, fit $pi_theta$ by $L_"BC"$
    + $sigma <- max(sigma, sigma_min)$, $pi_"ref" <- pi_theta$
    + *for* $k = 0, 1, dots, K - 1$ *do*
      + run $pi_theta$ for $T$ steps in $N$ environments (auto-reset, keep $o^"final"$)
      + compute $delta_t$, $hat(A)_t$, $hat(R)_t$ by @eq:gae
      + *for* $E$ epochs, *for* $M$ shuffled minibatches *do*
        + gradient step on $cal(L) + alpha_k op("KL")$; skip the actor step while $k < 20$
      + update the observation statistics
    + *end*
  ],
) <alg:ppo>

== Experimental setup <sec:setup>

=== Training distribution

Training runs six groups of 128 environments, one per pair (map $in {0, 1, 2}$, $mu in {1.0, 0.5}$).
Each group has a pool of 64 start states: the canonical start and 63 random free cells at least
3 cells from the goal, each with a random phase of the moving obstacles (a shift of 0 to 900 steps
of their motion). After an episode ends, the next start is the canonical one with probability $0.5$
and a random pool entry otherwise, so the policy cannot memorise a single trajectory.

=== Compared policies and evaluation

Two methods are trained: BC → PPO (@alg:ppo) and PPO from scratch, which uses $alpha_k = 0$, no
critic warm-up and $sigma = e^(-0.5) approx 0.61$ at the start. Each is trained with three seeds,
and the checkpoint of every run is the one of the 10-iteration block with the highest training
success. The random policy, the autopilot and BC alone serve as baselines.

Learned policies are evaluated deterministically, $a = mu_theta (o)$, on all nine pairs
(map, $mu$), including ice ($mu = 0.1$), which is not part of training. Each pair gets 64 episodes
from random starts of a pool generated with another seed and one episode from the canonical start;
the dry and wet pairs are also evaluated on the training mixture of starts. Numbers are mean ±
standard deviation over the seeds.

=== Hyperparameters <sec:hyperparameters>

#figure(
  table(
    columns: (auto, auto, 1fr),
    align: (left, right, left),
    stroke: 0.4pt,
    table.header([*Parameter*], [*Value*], [*Note*]),
    [environments $N$], [$6 times 128 = 768$], [6 groups (map, $mu$)],
    [rollout length $T$], [128], [batch $N T = 98 thin 304$ transitions],
    [epochs $E$, minibatches $M$], [4, 8], [minibatch $12 thin 288$],
    [iterations $K$], [300], [$29.5$ million environment steps],
    [$gamma$, $lambda$], [0.995, 0.95], [@sec:objective],
    [clip $epsilon$], [0.2], [@eq:clip],
    [learning rate], [$3 dot 10^(-4)$ → 0], [Adam, linear decay],
    [$c_V$, $c_H$], [0.5, 0], [value-loss weight, entropy bonus],
    [gradient-norm clip], [0.5], [],
    [reward scale], [0.1], [],
    [initial $sigma$], [$e^(-0.5) approx 0.61$ (scratch), $>= 0.2$ (after BC)], [],
    [critic warm-up], [20 iterations], [BC → PPO only],
    [KL weight $alpha_k$], [$0.98^k$], [BC → PPO only],
    [BC iterations], [5], [DAgger, $beta_i = 0.5^i$, $98 thin 304$ new samples each],
    [BC training], [2000 steps], [per iteration; Adam, lr $10^(-3)$, batch 2048],
    [seeds], [#rl.curves.at("bc_ppo", default: ()).len() per method], [],
  ),
  caption: [Hyperparameters.],
) <tab:hyper>

== Computation <sec:computation>

As in PureJaxRL @lu2022, a training iteration is one compiled XLA program: the environment, the
autopilot, the networks and the optimiser are JAX functions, so nothing returns to Python between
steps. `vmap` batches the environments of a group, and `scan` replaces the loops over time steps,
epochs and minibatches, so they are compiled once instead of unrolled:

```python
def iteration(ts, _):
    traj = lax.scan(env_and_policy_step, ts, None, length=T)  # rollout
    adv = lax.scan(gae_step, last_value, traj, reverse=True)  # GAE
    ts = lax.scan(epoch, ts, keys)                            # E x M updates
    return ts, metrics

ts, metrics = jax.jit(lambda ts: lax.scan(iteration, ts, None, length=10))(ts)
```

=== Environment in JAX <sec:jax>

The environment itself is written in JAX, so that training can run thousands of episodes in parallel.

- `step(key, state, action, params) -> (obs, state', reward, done, info)` is a pure function on
  `equinox` modules, which JAX treats as trees of arrays. The parameters contain only Python
  numbers, so they are hashable static arguments of `jax.jit`, and `step` is compiled once per
  configuration.
- The 16 physics sub-steps run in `lax.fori_loop`, whole episodes in `lax.scan`, and many
  environments in `jax.vmap`.
- Conditions on traced values use `jnp.where` and `jnp.clip` (no reverse gear, stop at rest, model
  blending) and `lax.cond` (path re-planning). `jnp.where` evaluates both branches, which is why the
  full model uses $max(v_x, 1)$ inside atan2 and $tanh$ instead of $op("sign")$: it must stay
  finite, with finite gradients, even where its weight is zero.

With 1024 parallel environments and random actions the environment runs at about
#calc.round(env-eval.throughput.steps_per_second / 1000, digits: 1) thousand steps per second.

=== Re-planning under `vmap`

`RobotaxiEnv.step` re-plans the path inside `lax.cond` when $t mod 15 = 0$. Under `vmap` the
condition differs between environments, and JAX turns `cond` into `select`, which runs both
branches everywhere: the grid planner, the most expensive part of a step, ran 15 times more often
than needed. With step cost $C_"car" + C_"plan"$ and re-planning every $K = 15$ steps the possible
speed-up is
$
  (C_"car" + C_"plan") / (C_"car" + C_"plan" slash K) -> K "as" C_"plan" >> C_"car".
$
`RobotaxiEnv.step_replan` takes the flag as an argument, and the training environment passes one
scalar flag for all environments, so `vmap` keeps a real branch. Each environment still re-plans
once per second; only the phase is shared.

=== Auto-reset

The core `AutoResetWrapper` resets inside `lax.cond` as well. This costs little, because
`RobotaxiEnv.reset` only rebuilds the observation of a stored state, but the wrapper prints on every
reset, always returns the same start and drops the last observation of an episode. The training
environment draws starts from the precomputed pool instead: a reset is one gather and one
`jnp.where`, and the path of every pool entry is planned once at start-up.

=== Speed

#figure(
  table(
    columns: (1fr, auto, auto),
    align: (left, right, right),
    stroke: 0.4pt,
    table.header([*Step variant, 768 environments*], [*Steps/s*], [*Speed-up*]),
    ..{
      let base = rl.speed.at(0).sps
      rl.speed.map(r => ([#r.variant], [#calc.round(r.sps / 1000, digits: 0) k], [#calc.round(r.sps / base, digits: 1)×])).flatten()
    },
  ),
  caption: [Environment throughput, 150 steps with zero actions on CPU. Shared
  re-planning alone comes close to the bound $K = 15$; the last row also pays for the six groups
  and the pooled reset.],
) <tab:speed>

#let tr = rl.training

One training run of #calc.round(mean-of(tr.map(r => r.env_steps)) / 1e6, digits: 1) million
environment steps, including network updates, takes
#calc.round(mean-of(tr.map(r => r.seconds)) / 60, digits: 1) minutes on the same CPU
(#calc.round(mean-of(tr.map(r => r.sps)) / 1000, digits: 0) thousand steps per second).

== Results <sec:rl-results>

#let summary = rl.summary
#let families = ("random", "autopilot", "bc", "ppo", "bc_ppo")
#let family-name = (random: [random], autopilot: [autopilot], bc: [BC], ppo: [PPO from scratch], bc_ppo: [BC → PPO])
#let row(f, mu) = summary.filter(r => r.family == f and r.mu == mu).at(0)
#let sv(f, mu, key) = row(f, mu).at(key)
#let bm(f, m) = rl.by_map.filter(r => r.family == f and r.map == m).at(0)
#let mixed(f) = rl.mixed.filter(r => r.family == f).at(0).success
#let canon = rl.eval.filter(r => r.setting == "canonical")
#let canon-len(f, m) = mean-of(canon.filter(r => r.policy.starts-with(f + "_seed") and r.map == m and r.mu == 1.0).map(r => r.length))
#let auto-len(m) = canon.filter(r => r.policy == "autopilot" and r.map == m and r.mu == 1.0).at(0).length

The videos, the checkpoints and the steps to reproduce the results are in the README of the
repository.

=== Evaluation

#figure(
  table(
    columns: 7,
    align: (left, right, right, right, right, right, right),
    stroke: 0.4pt,
    table.header(
      table.cell(rowspan: 2)[*Policy*],
      table.cell(colspan: 3, align: center)[*Success, %*],
      table.cell(colspan: 3, align: center)[*Crash, %*],
      [$mu = 1$], [$0.5$], [$0.1$ (unseen)], [$mu = 1$], [$0.5$], [$0.1$ (unseen)],
    ),
    ..families.map(f => (
      family-name.at(f),
      ..(1.0, 0.5, 0.1).map(mu => pm(row(f, mu), "success")),
      ..(1.0, 0.5, 0.1).map(mu => pm(row(f, mu), "crash")),
    )).flatten(),
  ),
  caption: [Evaluation from random starts, averaged over the three maps. The remaining episodes end
  by the time limit.],
) <tab:rl-eval>

#figure(
  table(
    columns: 5,
    align: (left, right, right, right, right),
    stroke: 0.4pt,
    table.header([*Policy*], [*Map 0*], [*Map 1*], [*Map 2*], [*Return*]),
    ..families.map(f => (
      family-name.at(f),
      ..(0, 1, 2).map(m => pm(bm(f, m), "success")),
      fmt(sv(f, 1.0, "return")),
    )).flatten(),
  ),
  caption: [Success rate in % per map on a dry road ($mu = 1$), random starts, and mean return over
  the three maps.],
) <tab:rl-maps>

On a dry road BC reaches the goal as often as the autopilot it imitates
(#pct(sv("bc", 1.0, "success")) against #pct(sv("autopilot", 1.0, "success"))). PPO improves on
both: BC → PPO reaches #pct(sv("bc_ppo", 1.0, "success")) and PPO from scratch
#pct(sv("ppo", 1.0, "success")). The gain is largest on map 2, where the autopilot drives into the
vertical obstacles (@sec:env-results): #pct(bm("autopilot", 2).success) for the autopilot against
#pct(bm("ppo", 2).success) for PPO from scratch. From the canonical start every PPO policy of both
methods and all seeds reaches the goal on all three maps on dry and wet roads, while BC, like the
autopilot, crashes on map 2. Wet roads are handled as well as dry ones.

Training success reaches about 0.9, while evaluation from random starts gives less. Most of the gap
comes from the start distribution: from the training mixture of canonical and random starts the
deterministic policies reach #pct(mixed("ppo")) (PPO) and #pct(mixed("bc_ppo")) (BC → PPO), the
autopilot #pct(mixed("autopilot")). Random starts alone are harder because some face a wall or a
moving obstacle at once.

=== Pre-training against PPO from scratch

#figure(
  grid(
    columns: 1,
    gutter: 0.8em,
    learning-curve(rl.curves, "return", [episode return]),
    learning-curve(rl.curves, "success", [success rate], ylim: (0, 1), legend: false),
  ),
  caption: [Training curves (line: mean over seeds, band: min–max; moving average over 5
  iterations). Training episodes are stochastic and start from the mixed start distribution. Grey:
  the first BC → PPO run with $gamma = 0.99$, one seed (@sec:rl-difficulties).],
) <fig:curves>

PPO from scratch ends higher than BC → PPO and also drives faster: on map 1 from the canonical start
it needs #calc.round(canon-len("ppo", 1)) steps, BC → PPO #calc.round(canon-len("bc_ppo", 1)) and
the autopilot #auto-len(1). Pre-training gives a safer start (training success about 0.3 instead of
0 in the first iteration, @fig:curves) but not a better result. I did not separate the possible
causes; the most likely ones are that BC copies the slow speed profile and the mistakes of the
autopilot, and that the KL term, the critic warm-up and the smaller exploration noise keep the
policy near it for the first 100–200 iterations.

=== Ice

Ice was never used in training and is not solved. From the canonical start no policy reaches the
goal, and from random starts the success drops to #pct(sv("ppo", 0.1, "success")) for PPO and
#pct(sv("bc_ppo", 0.1, "success")) for BC → PPO. The policy cannot observe $mu$ and steers as on a
dry road.

== Difficulties <sec:rl-difficulties>

#let g99 = rl.curves.at("bc_ppo_gamma099", default: ()).at(0, default: none)

Under `vmap` the conditional re-planning turned into a select, and the planner ran in every
environment on every step; one shared re-planning flag fixes this (@sec:computation). The core
auto-reset wrapper prints on every reset, always returns the same start and loses the last
observation of an episode, so the training environment has its own pooled reset that also returns
this observation. The map and $mu$ are static parameters and cannot be mixed in one `vmap`, so each
pair (map, $mu$) is a group, and all groups run inside one compiled step. Starts come from pools of
random cells and obstacle phases, so the policy cannot memorise one trajectory, and evaluation uses
a pool from another seed.

The autopilot often outputs exactly $plus.minus 1$, where a $tanh$-squashed Gaussian has infinite
$-log pi$, so the policy is a Gaussian clipped in the environment (@sec:policy). After BC the policy
has $sigma approx 0.01$ and does not explore; $sigma$ is raised to at least $0.2$ before PPO. With a
random critic the first PPO updates moved the policy away from the BC solution, which the critic
warm-up and the fading KL penalty prevent. After an auto-reset, time-limit cuts looked like
terminations and biased the value towards zero; truncated steps are bootstrapped with
$V_phi (o^"final")$ (@sec:objective).

With $gamma = 0.99$ the training success of BC → PPO rose to
#if g99 != none [#pct(calc.max(..g99.success))] else [0.88] and then fell to
#if g99 != none [#pct(g99.success.at(-1))] else [0.60] in the last iterations: episodes became
shorter and faster, with more crashes, at almost the same return. With $gamma = 0.995$ the progress
still ahead counts more and a crash costs more; in addition, the best 10-iteration block is kept as
the checkpoint (@fig:curves).

= Conclusion <ch:conclusion>

The Robotaxi environment adds a single-track vehicle model with tyre saturation, a 39-dimensional
body-frame observation and a progress-based reward to the given base environment, and runs at
#calc.round(rl.speed.at(-1).sps / 1000, digits: 0) thousand steps per second on CPU after
the re-planning fix. On it, PPO from scratch learned to drive to the goal from
#pct(sv("ppo", 1.0, "success")) of unseen random starts on a dry road, against
#pct(sv("autopilot", 1.0, "success")) for the scripted driver, and solved map 2, where the
autopilot fails. Pre-training by behaviour cloning made the start of training safer but gave a
worse final policy.

Limitations:

- the policy has no memory and does not observe the road grip, and it fails on ice, which was
  not in training;
- moving obstacles are seen only as positions; their velocities would need frame stacking or a
  recurrent policy;
- the reasons why BC → PPO ends below PPO from scratch were not tested with ablations (KL term,
  warm-up and exploration noise one at a time);
- results come from three seeds and 64 starts per (map, $mu$).

Training with randomised $mu$ including ice, together with a recurrent policy, is the natural next
step.

#heading(numbering: none)[Use of AI]

I used an AI assistant only to search for information, to build the vehicle physics model and to
write code following a strict plan.

#bibliography("refs.yml", style: "ieee", title: [References])

