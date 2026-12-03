#import "@preview/peace-of-posters:0.6.0": column-box, layout-a0, set-poster-layout, set-theme

// Adjust this to fit revised content on the fixed 36 × 48 in page.
#let layout-scale = 0.965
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
  section: scaled(74pt),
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
#let detail(body) = text(size: type-size.detail, weight: "bold", body)
#let caption(body) = text(size: type-size.detail, fill: muted, body)
#let hairline = line(length: 100%, stroke: 1.2pt + rule)
#let results-divider = [#v(gap.section)#hairline#v(gap.group)]
#let poster-figure(name, alt, note: none) = [
  #image("figures/" + name + ".svg", width: 100%, alt: alt)
  #if note != none { [#v(gap.small)#caption(note)] }
]
#let format2(n) = {
  let hundredths = int(calc.round(n * 100))
  str(calc.quo(hundredths, 100)) + "." + str(100 + calc.rem(hundredths, 100)).slice(1)
}

#grid(
  columns: (1fr, logo-width), gutter: logo-gap, align: top + left,
  [
    #text(font: display, size: type-size.title, weight: "semibold", tracking: scaled(-0.7pt), title)
    #v(gap.paragraph)
    #subhead(authors.join("   ·   "))
    #v(gap.tight)
    #caption[Carnegie Mellon University]
  ],
  image("figures/cmu-logo.svg", width: logo-width, alt: "Carnegie Mellon University logo"),
)
#v(gap.group)
#line(length: 100%, stroke: 2.5pt + ink)
#v(gap.group)

#grid(
  columns: (1fr, 1fr), gutter: columns-gap,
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
      *Does the mix of prompts in a batch affect which draft length works best?*
      Would four 1k-token and four 7k-token contexts behave differently from
      eight 4k-token contexts with the same total length? Would next tokens
      be easier to predict for bug fixes than for feature requests? We used
      *coding tasks only*, with SWE-bench issue descriptions as prompts.
      #v(gap.paragraph)
      #hairline
      #v(gap.small)
      #detail[
        Batch of prompts #h(gap.tight) → #h(gap.tight) Hand-built features #h(gap.tight) →
        #h(gap.tight) Decision tree #h(gap.tight) → #h(gap.tight) Draft length
      ]
      #v(gap.small)
      #hairline
      #v(gap.paragraph)
      Inputs included batch size, context-length statistics, prefill, recent
      acceptance, and estimated verification cost. The six-batch pilot
      learned a single $K=2$ leaf. After the pilot and fixed-$K$ sweeps, we tested
      a QPS-aware controller restricted to $K=1$–$3$ for this model pair.
      #v(gap.paragraph)
      #detail[H100, 192 steady QPS, decode batches of 100]
      #v(gap.tight)
      #block[
        #set text(size: type-size.detail)
        #table(
          columns: (1.65fr, 0.6fr, 1fr), align: (left, right, right),
          inset: (x: gap.tight, y: gap.tight),
          stroke: (x: none, y: 0.8pt + rule),
          table.header([*Metric*], [*$K=3$*], [*$K=4$*]),
          [Fourth-position acceptance], [—],
          [#ablation.fourth_position_accepted / 2,300 (7.3%)],
          [Output tokens per step], format2(ablation.k3.output_tokens_per_step), format2(ablation.k4.output_tokens_per_step),
          [Draft proposal time], [#format2(ablation.k3.draft_ms) ms], [#format2(ablation.k4.draft_ms) ms],
          [Target forward time], [#format2(ablation.k3.target_ms) ms], [#format2(ablation.k4.target_ms) ms],
          [Total step time], [#format2(ablation.k3.step_ms) ms], [#format2(ablation.k4.step_ms) ms],
        )
      ]
      #v(gap.small)
      #caption[The fourth token gave *4.4% more output per step* at a *14.0% increase in step time*.]
    ])
    #v(gap.section)

    #section([Controller Design and Implementation], [
      AdaSpec uses request rate and the variability of interarrival times
      to look up the best draft length for the closest measured traffic setting.
      #v(gap.paragraph)
      #poster-figure(
        "controller",
        "Request rate and burstiness feed the AdaSpec state machine. The vLLM CPU scheduler uses its chosen K to control drafting. Recent verification results feed the evidence check.",
        note: [
          *Transition checks.* Switch when predicted gain exceeds 0.5%, recent
          acceptance is available for at least 32 verified draft tokens, the same
          candidate wins three consecutive decisions, and the current state has
          lasted at least 1 s. Otherwise, hold the current $K$.
        ],
      )
    ])
  ],
  [
    #section([Results], [
      #subhead[How the controller responds to traffic]
      #v(gap.small)
      #poster-figure(
        "arrivals",
        "Schematic of equal request rates with steady arrivals and three groups of 16",
        note: [Schematic. Steady arrivals and bursts of 16 at the same offered QPS.],
      )
      #v(gap.group)
      #poster-figure(
        "state-example",
        "Report example of K moving from 1 to 3 to 2 to 1 against fixed baselines",
        note: [Report example. The trace changes regime at 60 s and 120 s.],
      )
      #results-divider

      #subhead[H100 80GB sweep]
      #v(gap.small)
      #poster-figure("h100-sweep", "Median H100 output tokens per second for fixed draft lengths from 64 to 192 offered QPS")
      #v(gap.small)
      At *192 QPS*, median throughput was highest at *$K=3$ for steady arrivals*
      and *$K=2$ for bursts*.
      #v(gap.small)
      #caption[
        RunPod H100 80GB · Qwen3-8B target · RedHatAI Qwen3-8B EAGLE-3 drafter ·
        patched vLLM 0.32.0 · batch cap of 100 · 256 paired SWE-bench prompts
      ]
      #results-divider

      #subhead[Mixed-traffic evaluation]
      #v(gap.small)
      #poster-figure("mixed-traffic-throughput", "Median throughput is 1030.00, 1076.67, and 1063.33 for fixed K=1, 2, and 3, and 1117.20 for adaptive K")
      #v(gap.small)
      Adaptive $K$ gave a reported *#data.mixed_traffic.reported_gain_percent% throughput
      gain* over fixed $K=2$ (*1,117.20 vs. 1,076.67 output tok/s*) across three
      replays of one 180-second mixed-traffic workload.
    ])
    #v(gap.section)

    #section([Conclusion], [
      The best draft length can change with the arrival pattern even at the
      same request rate. In the reported mixed trace, choosing $K$ from traffic
      and recent verification evidence beat the best single draft length.
    ])
  ],
)
#v(gap.group)

#hairline
#v(gap.tight)
#let source-link(url, label) = link(url, text(fill: red, label))
#text(size: type-size.source, fill: muted)[
  #strong[Sources] #h(gap.tight)
  #source-link("https://arxiv.org/abs/2503.01840", [EAGLE-3]) ·
  #source-link("https://docs.vllm.ai/en/latest/api/vllm/v1/spec_decode/dynamic/utils/", [vLLM policy]) ·
  #source-link("https://github.com/sgl-project/sglang/blob/main/docs/docs/advanced_features/adaptive_speculative_decoding.mdx", [SGLang policy]) ·
  #source-link("https://github.com/AdaSpecDev/adaspec/blob/cd44c8b/experiments/decision_tree_controller.py", [Tree pilot]) ·
  #source-link("https://github.com/AdaSpecDev/adaspec/blob/d060770/experiments/qps_controller.py", [AdaSpec controller]) ·
  #source-link("https://github.com/AdaSpecDev/adaspec/blob/d060770/experiments/eagle3_qps_grid_results.md", [H100 sweep]) ·
  #source-link("https://github.com/AdaSpecDev/vllm/blob/faca095dad/experimental_results.md", [Mixed-traffic report])
]
