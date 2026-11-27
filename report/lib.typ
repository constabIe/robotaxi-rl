// Shared styles and packages for the report.

#import "@preview/lilaq:0.6.0" as lq
#import "@preview/cetz:0.5.3"
#import "@preview/fletcher:0.6.0": diagram, node, edge
#import "@preview/lovelace:0.3.1": pseudocode-list
#import "@preview/equate:0.3.3": equate
#import "@preview/unify:0.8.1": num, qty, unit
#import "@preview/ilm:3.0.0" as ilm-pkg

// Placeholder for unwritten sections.
#let todo(body) = block(
  width: 100%,
  inset: 0.6em,
  stroke: (left: 2pt + orange),
  fill: orange.lighten(90%),
)[#text(fill: orange.darken(30%))[#body]]

// Page layout, cover with abstract and table of contents from the ilm template;
// chapters (`=`) are the two parts of the report.
#let setup(title: "", author: "", email: "", repo: "", summary: none, abstract: none, body) = {
  set text(lang: "en")
  show: ilm-pkg.ilm.with(
    title: title,
    authors: author,
    abstract: [
      #link("mailto:" + email)[#email] \
      #link(repo)[#repo.replace("https://", "")]
      #v(0.6em)
      #summary
    ],
    date-format: "[month repr:long] [year]",
  )
  // Body text 1pt smaller than the template default (12pt); captions below tables as well.
  set text(size: 11pt)
  show figure.where(kind: table): set figure.caption(position: bottom)
  // Keep every table on one page together with its caption (ilm lets them break).
  show figure.where(kind: table): set block(breakable: false)
  set math.equation(numbering: "(1a)", supplement: none)
  show: equate.with(breakable: true, sub-numbering: true)
  show table: set par(justify: false)
  // Equation references print as "(12)".
  show ref: it => {
    let el = it.element
    if el != none and el.func() == math.equation { [(#it)] } else { it }
  }
  ilm-pkg.cover-page()
  // Abstract on its own page, in the usual paper style: centred small-caps label,
  // narrower text, placed in the upper third of the page.
  if abstract != none {
    v(18%)
    align(center, text(size: 0.95em, weight: "bold", ilm-pkg.smallcaps(all: true)[Abstract]))
    v(0.6em)
    pad(x: 3.5em, abstract)
    pagebreak()
  }
  outline(depth: 2)
  body
}
