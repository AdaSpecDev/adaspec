#import "@preview/peace-of-posters:0.6.0": column-box, layout-a0, set-poster-layout, set-theme

// Adjust this to fit revised content on the fixed 36 × 48 in page.
#let layout-scale = 0.94
#let scaled(length) = length * layout-scale

#let page-size = (width: 36in, height: 48in)
#let margins = (x: 88pt, y: 77pt)
#let columns-gap = scaled(96pt)
#let logo-width = scaled(164pt)
#let logo-gap = scaled(85pt)

#let type-size = (
  title: scaled(96pt),
  section: scaled(58pt),
  subhead: scaled(41pt),
  body: scaled(39pt),
  detail: scaled(32pt),
  source: scaled(24pt),
)
#let gap = (
  tight: scaled(7pt),
  small: scaled(14pt),
  paragraph: scaled(23pt),
  group: scaled(43pt),
  section: scaled(25pt),
)

#let display = "STIX Two Text"
#let sans = "PT Sans"
#let ink = rgb("#272624")
#let muted = rgb("#55514d")
#let red = rgb("#932839")
#let rule = rgb("#c7c3bf")
#let title = "AdaSpec: Traffic-Aware Speculative Decoding"
#let authors = ("Varun Donde", "Justin Yo", "Rafi Zaman")
#let data = json("source-values.json")
#let ablation = data.fourth_position_ablation

#set document(title: title, author: authors)
#set page(..page-size, margin: margins)
#set text(font: sans, size: type-size.body, fill: ink, lang: "en")
#set par(leading: 0.48em, spacing: gap.paragraph, justify: false)
#set block(spacing: 0pt)
#set-poster-layout(layout-a0 + (body-size: type-size.body, heading-size: type-size.section))
#set-theme((
  heading-box-args: (width: 100%, inset: (bottom: gap.paragraph), stroke: none),
  heading-text-args: (font: display, fill: red, weight: "semibold"),
  body-box-args: (width: 100%, inset: 0pt, stroke: none),
))

#let section(title, body) = column-box(heading: title, body)
#let subhead(body) = text(size: type-size.subhead, weight: "bold", body)
#let caption(body) = text(size: type-size.detail, fill: muted, body)
#let hairline = line(length: 100%, stroke: 1.2pt + rule)
#let results-divider = [#v(gap.small)#hairline#v(gap.small)]
#let poster-figure(name, alt, note: none) = [
  #image("figures/" + name + ".svg", width: 100%, alt: alt)
  #if note != none { [#v(gap.small)#caption(note)] }
]
#let format2(n) = {
  let hundredths = int(calc.round(n * 100))
  str(calc.quo(hundredths, 100)) + "." + str(100 + calc.rem(hundredths, 100)).slice(1)
}

#grid(
  columns: (1fr, logo-width),
  gutter: logo-gap,
  align: top + left,
  [
    #text(font: display, size: type-size.title, weight: "semibold", tracking: scaled(-0.7pt), title)
    #v(gap.paragraph)
    #subhead(authors.join("   ·   "))
    #v(gap.tight)
    #caption[Carnegie Mellon University]
    #v(gap.small)
    #caption[*Experimental setup* · GPUs: NVIDIA A100 & H100 · Target: Qwen3-8B · Drafter: RedHatAI EAGLE-3]
  ],
  image("figures/cmu-logo.svg", width: logo-width, alt: "Carnegie Mellon University logo"),
)
#v(gap.group)
#line(length: 100%, stroke: 2.5pt + ink)
#v(gap.group)

#grid(
  columns: (1fr, 1fr),
  gutter: columns-gap,
  [
    #section([Abstract], [
      Speculative decoding is an inference technique in which a drafter proposes
      $K$ tokens per request and a target model verifies them together. vLLM and
      SGLang use methods such as *EAGLE-3* to improve draft quality. When longer
      series of tokens are accepted by the target model, it can lead to large
      savings of autoregressive decoding steps. However, drafting extra tokens
      adds latency, and leads to poor performance if the quality of drafted
      tokens is deemed poor by the verifier. As a result, serving systems in
      production must choose *$K$*, the draft length as traffic changes.

      The *vLLM* policy studied here looks up $K$ by batch size. *SGLang* adapts
      $K$ using recent draft acceptance within batch-size ranges. Our solution,
      *AdaSpec* considers additional variables, like the incoming request rate
      and traffic burstiness to dictate the selection of $K$.
    ])
    #v(gap.section)

    #section([Initial Approach and Ablations], [
      Initially, we were actually interested in a different idea, namely,
      *does the mix of prompts in a batch affect which draft length works best?*
      For example, would a batch composed of four 1k-token and four 7k-token
      contexts behave differently from eight 4k-token contexts with the same
      total length? To test this, we trained a decision tree on hand-crafted
      batch features to see which properties influenced *$K$*.

      We used *coding tasks only*, with SWE-bench issue descriptions as prompts.
      #v(gap.paragraph)
      #image(
        "figures/initial-controller.png",
        width: 100%,
        alt: "AdaSpec v0.1 architecture. A decision tree implements the controller protocol and returns an integer draft length K. The vLLM CPU scheduler checks K against the configured bounds and sends the batch and K to the GPU draft and target models.",
      )
      #v(gap.paragraph)
      Inputs included batch size, context-length statistics, prefill, recent
      acceptance, and estimated verification cost. Unfortunately, the tree
      learned a single $K=2$ leaf, giving us the same draft length for every batch.
      We treated the initial approach as infeasible for this workload and pivoted
      to see whether higher-level properties of the inference system, such as QPS,
      could influence draft length.
    ])
    #v(gap.section)

    #section([Controller Design and Implementation], [
      The vLLM fork passes `ControllerSignals` to the draft-length controller.
      The sweep-based `QPSController` divides the SD of arrival gaps by their mean
      to choose the steady or bursty table. It proposes the $K$ with the highest
      median throughput at the nearest measured QPS.
      #v(gap.small)
      #caption[Pass `scheduler_cls=qps_controller.make_scheduler()` to `vllm.LLM`.]
      #v(gap.paragraph)
      #image(
        "figures/controller-design.png",
        width: 100%,
        alt: "QPSController chooses among K=1, 2, and 3 based on traffic and measured throughput. It switches after enough drafts are verified, with sufficient predicted gain, three consecutive recommendations for the new K, and at least one second in the current state. The vLLM scheduler applies K and feeds GPU verification counts back into the next decision.",
      )
    ])
  ],
  [
    #block[
      #subhead[Why cap $K$ at 3?]
      #v(gap.small)
      #caption[
        H100 · 192 steady QPS · decode batch size 100
      ]
      #v(gap.tight)
      #block[
        #set text(size: type-size.detail)
        #table(
          columns: (1.65fr, 0.6fr, 1fr),
          align: (left, right, right),
          inset: (x: gap.tight, y: gap.tight),
          stroke: (x: none, y: 0.8pt + rule),
          table.header([*Metric*], [*$K=3$*], [*$K=4$*]),
          [Fourth-position acceptance], [—], [#ablation.fourth_position_accepted / 2,300 (7.3%)],
          [Output tokens per step],
          format2(ablation.k3.output_tokens_per_step),
          format2(ablation.k4.output_tokens_per_step),

          [Draft proposal time], [#format2(ablation.k3.draft_ms) ms], [#format2(ablation.k4.draft_ms) ms],
          [Target forward time], [#format2(ablation.k3.target_ms) ms], [#format2(ablation.k4.target_ms) ms],
          [Total step time], [#format2(ablation.k3.step_ms) ms], [#format2(ablation.k4.step_ms) ms],
        )
      ]
      #v(gap.small)
      #caption[
        The fourth token was accepted *7.3% of the time*. It gave *4.4% more
        output per step* while total step time increased *14.0%*.
      ]
    ]
    #v(gap.paragraph)

    #section([Results], [
      #let results-divider = [#v(scaled(30pt))#hairline#v(scaled(30pt))]
      #subhead[Draft length changes with traffic]
      #v(gap.small)
      #poster-figure(
        "state-example",
        "Request rates of 64, 128, and 192 per second with K=3, K=2, and K=1",
        note: [Traffic changes at 60 s and 120 s; the controller waits for evidence before switching.],
      )
      #results-divider

      #subhead[Same request rate, different best draft length]
      #v(gap.small)
      #caption[H100 · Median output tokens/sec · Red cells mark the best $K$]
      #v(gap.tight)
      #block[
        #set text(size: scaled(38pt))
        #let cells = ()
        #for (group, qps) in (64, 128, 192).enumerate() {
          let background = if calc.rem(group, 2) == 0 { rgb("#f5f2ef") } else { white }
          for (key, label) in (("steady", "Evenly spaced"), ("bursts", "Bursts of 16")) {
            let rates = data.h100.at(key).find(row => row.at(0) == qps).slice(1)
            cells.push(table.cell(fill: background, text(weight: "bold", str(qps))))
            cells.push(table.cell(fill: background, label))
            for rate in rates {
              let winner = rate == calc.max(..rates)
              let digits = str(int(calc.round(rate)))
              let formatted = digits.slice(0, -3) + "," + digits.slice(-3)
              cells.push(table.cell(
                fill: if winner { rgb("#f1dfe3") } else { background },
                text(fill: if winner { red } else { ink }, weight: if winner { "bold" } else { "regular" }, formatted),
              ))
            }
          }
        }
        #table(
          columns: (0.95fr, 1.5fr, 0.85fr, 0.85fr, 0.85fr),
          align: (left, left, right, right, right),
          inset: (x: scaled(14pt), y: scaled(34pt)),
          stroke: (x: none, y: 0.8pt + rule),
          table.hline(y: 0, stroke: none),
          table.header(
            text(size: scaled(32pt), weight: "bold", "Requests/sec"),
            [*Arrival pattern*],
            [*$K=1$*],
            [*$K=2$*],
            [*$K=3$*],
          ),
          ..cells,
        )
      ]
      #v(gap.paragraph)
      Arrival pattern changes the best $K$ at 64 and 192 QPS;
      at 128 QPS, both patterns favor $K=3$.
      #results-divider

      #subhead[Mixed-traffic evaluation (A100)]
      #v(gap.small)
      #poster-figure(
        "mixed-traffic-throughput",
        "Median throughput is 1030.00, 1076.67, and 1063.33 for fixed K=1, 2, and 3, and 1117.20 for adaptive K",
      )
      #v(gap.small)
      #caption[Three replays of one 180-second mixed-traffic workload;
        bars show median output throughput.]
      #v(gap.paragraph)
      Adaptive $K$ improves throughput by *#data.mixed_traffic.reported_gain_percent%*
      over the best fixed draft length ($K=2$).
    ])
    #v(gap.section)

    #section([Conclusion], [
      The best draft length can change with the arrival pattern even at the
      same request rate. In the reported mixed trace, choosing $K$ from traffic
      and recent verification evidence beat the best single draft length.
    ])
  ],
)
#v(gap.paragraph)
