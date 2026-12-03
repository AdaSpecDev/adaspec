# AdaSpec poster

`AdaSpec-poster.pdf` is the one-page 36″ × 48″ portrait poster proof. Build from this directory with Typst, Python 3, and the STIX Two Text and PT Sans fonts. Typst uses Peace of Posters 0.6.0. The charts use only the Python standard library.

Edit the copy in `poster.typ`. Adjust `layout-scale` at the top to change the overall fit. Lower it to make the type, gaps, and header more compact. The page and print margins are fixed, and figures follow the column width. The `type-size` and `gap` settings control individual sizes and spacing across the poster.

```sh
python3 make_charts.py
typst compile poster.typ AdaSpec-poster.pdf
pdfinfo -box AdaSpec-poster.pdf
pdfimages -list AdaSpec-poster.pdf
```

The PDF should have one 2,592 × 3,456 pt page. The poster uses the supplied Excalidraw PNGs for the initial architecture and the controller design.

The chart inputs and their provenance are in [source-values.json](source-values.json). The pilot leaf is recorded in `../results/eagle3-tree-training/trained-tree.json`. The author byline follows the project proposal in `../AdaSpec.pdf`.

The header uses the red square Carnegie Mellon University logo. [CMU Brand Standards](https://brand.cmu.edu/visual-identity/carnegie-mellon-trademarks/university-logo) · [SVG source](https://github.com/r0ckwav3/r0ckwav3.github.io/blob/main/public/cmu-wordmark-square-w-on-r.svg)
