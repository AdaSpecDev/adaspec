"""Render the poster's charts as SVG using only the Python standard library."""

import json
from html import escape
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent
INK = "#272624"
MUTED = "#55514d"
GRID = "#d9d5d0"
COLORS = ("#2d6692", "#376c60", "#a64034")
ADAPTIVE = "#932839"
WHITE = "#ffffff"


class Svg:
    def __init__(self, width, height, label):
        self.parts = [
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" '
            f'height="{height}" viewBox="0 0 {width} {height}" role="img">',
            f"<title>{escape(label)}</title>",
        ]

    def add(self, tag, body=None, **attrs):
        attributes = " ".join(
            f'{key.replace("_", "-")}="{escape(str(value), quote=True)}"'
            for key, value in attrs.items()
        )
        element = f"<{tag} {attributes}"
        self.parts.append(
            f"{element}/>" if body is None else f"{element}>{escape(body)}</{tag}>"
        )

    def text(self, x, y, value, *, size=23, fill=INK, anchor="start", bold=False):
        self.add(
            "text", value, x=x, y=y, fill=fill, text_anchor=anchor,
            font_family="PT Sans", font_size=size, font_weight="bold" if bold else "normal",
        )

    def line(self, x1, y1, x2, y2, *, stroke=GRID, width=1.5, dash="none"):
        self.add(
            "line", x1=x1, y1=y1, x2=x2, y2=y2, stroke=stroke, stroke_width=width,
            stroke_dasharray=dash, stroke_linecap="round",
        )

    def path(self, points, *, stroke, width, dash="none"):
        coords = " ".join(f"{x:.3f},{y:.3f}" for x, y in points)
        self.add(
            "polyline", points=coords, fill="none", stroke=stroke,
            stroke_width=width, stroke_linejoin="round", stroke_linecap="round",
            stroke_dasharray=dash,
        )

    def circle(self, x, y, radius, fill, *, stroke="none", width=0):
        self.add("circle", cx=x, cy=y, r=radius, fill=fill, stroke=stroke, stroke_width=width)

    def diamond(self, x, y, color, size=6):
        points = [(x, y - size), (x + size, y), (x, y + size), (x - size, y)]
        coords = " ".join(f"{px:.3f},{py:.3f}" for px, py in points)
        self.add("polygon", points=coords, fill=WHITE, stroke=color, stroke_width=3)

    def save(self, name):
        (HERE / "figures" / f"{name}.svg").write_text(
            "\n".join([*self.parts, "</svg>", ""]), encoding="utf-8"
        )


def h100_sweep(values):
    svg = Svg(940, 680, "H100 throughput at 64, 128, and 192 requests per second for steady and bursty arrivals")
    svg.text(0, 25, "Median output tok/s · red marks the best K", size=24, bold=True)
    groups = (("Evenly spaced arrivals", "steady", (290, 405, 520)),
              ("Arrivals in bursts of 16", "bursts", (650, 765, 880)))
    for name, _, centers in groups:
        svg.text(centers[1], 65, name, size=25, bold=True, anchor="middle")
    for row_index, qps in enumerate((64, 128, 192)):
        top = 90 + row_index * 195
        bottom = top + 130
        def y(rate):
            return bottom - 112 * rate / 3400
        svg.text(0, top+63, str(qps), size=32, bold=True)
        svg.text(0, top+91, "requests/sec", size=21, fill=MUTED)
        for rate in (0, 3000):
            svg.line(220, y(rate), 928, y(rate))
            svg.text(207, y(rate)+7, f"{rate:,}", size=20, anchor="end", fill=MUTED)
        for _, key, centers in groups:
            rates = next(row[1:] for row in values[key] if row[0] == qps)
            best = rates.index(max(rates))
            for i, (center, rate) in enumerate(zip(centers, rates)):
                color = ADAPTIVE if i == best else "#bcb8b3"
                svg.add("rect", x=center-36, y=y(rate), width=72,
                        height=bottom-y(rate), fill=color)
                svg.text(center, y(rate)-10, f"{rate:,.0f}", size=24,
                         anchor="middle", bold=True,
                         fill=ADAPTIVE if i == best else INK)
                svg.text(center, bottom+28, f"K={i+1}", size=24,
                         anchor="middle", bold=i == best,
                         fill=ADAPTIVE if i == best else INK)
            svg.text(centers[1], bottom+59, f"Best: K={best+1}", size=24,
                     anchor="middle", bold=True, fill=ADAPTIVE)
    svg.save("h100-sweep")


def mixed_traffic_throughput(values):
    svg = Svg(740, 378, "Mixed-traffic median throughput for three fixed policies and the adaptive controller")
    left, right, top, bottom = 77, 724, 57, 332

    def y(rate):
        return bottom - (bottom - top) * rate / 1230

    svg.text(0, 26, "Median output tok/s", bold=True)
    for rate in (0, 400, 800):
        svg.line(left, y(rate), right, y(rate), stroke=MUTED if rate == 0 else GRID)
        svg.text(left - 13, y(rate) + 7, f"{rate:,}", size=21, anchor="end", fill=MUTED)
    bars = (
        ("static_1", "Fixed K=1", COLORS[0]),
        ("static_2", "Fixed K=2", COLORS[1]),
        ("static_3", "Fixed K=3", COLORS[2]),
        ("dynamic", "Adaptive K", ADAPTIVE),
    )
    width = (right - left) / len(bars)
    counts = values["output_tokens_by_replay"]
    for index, (policy, label, color) in enumerate(bars):
        rate = median(counts[policy]) / values["measurement_seconds"]
        center = left + width * (index + 0.5)
        adaptive = policy == "dynamic"
        svg.add(
            "rect", x=center - 51, y=y(rate), width=102, height=bottom - y(rate),
            fill=color, fill_opacity=1 if adaptive else 0.17, stroke=color, stroke_width=2,
        )
        svg.text(center, y(rate) - 9, f"{rate:,.2f}", size=22, anchor="middle", bold=True)
        svg.text(center, 366, label, size=22, anchor="middle", bold=adaptive)
    svg.save("mixed-traffic-throughput")


def arrival_schematic():
    svg = Svg(950, 231, "Schematic comparing equally spaced arrivals with bursts of 16 at equal average request rate")
    left, right = 237, 909
    count = 48

    svg.text(2, 55, "Steady", size=25, bold=True)
    svg.text(2, 124, "Bursts of 16", size=25, bold=True)
    for baseline in (66, 135):
        svg.line(left, baseline, right, baseline)
    for index in range(count):
        x = left + (right - left) * (index + 0.5) / count
        svg.line(x, 65, x, 37, stroke=COLORS[0], width=3)
    for burst in range(count // 16):
        center = left + (right - left) * (burst + 0.5) / (count // 16)
        for offset in range(16):
            x = center + (offset - 7.5) * 4
            svg.line(x, 134, x, 106, stroke=COLORS[1], width=2)

    svg.line(left, 179, right, 179, stroke=MUTED)
    svg.path([(right - 9, 173), (right, 179), (right - 9, 185)], stroke=MUTED, width=1.5)
    svg.text((left + right) / 2, 216, "Time", anchor="middle", fill=MUTED)
    svg.save("arrivals")


def state_example(values):
    svg = Svg(950, 231, "Request rates of 64, 128, and 192 per second with K=3, K=2, and K=1")
    left, right, bottom = 180, 925, 176
    duration = values["measurement_seconds"]
    def x(seconds):
        return left + (right-left) * seconds / duration
    def y(k):
        return 189 - 36*k
    boundaries = (0, *values["phase_boundaries_seconds"], duration)
    # Draft scenario rates; not a measured mapping from experimental_results.md.
    for i, (label, k) in enumerate((("64 requests/sec", 3), ("128 requests/sec", 2), ("192 requests/sec", 1))):
        start, end = x(boundaries[i]), x(boundaries[i+1])
        svg.add("rect", x=start, y=3, width=end-start, height=bottom-3,
                fill=("#f5efec", "#eee8e3", "#e5ddd7")[i])
        svg.text((start+end)/2, 30, label, size=27, anchor="middle", bold=True)
        svg.text((start+end)/2, y(k)-12, f"K={k}", size=28,
                 anchor="middle", bold=True, fill=ADAPTIVE)
    svg.text(4, 91, "Draft length", size=23, bold=True)
    svg.text(4, 119, "K (tokens)", size=23, bold=True)
    svg.line(left, 49, left, bottom, stroke=MUTED)
    svg.line(left, bottom, right, bottom, stroke=MUTED)
    for k in (1, 2, 3):
        svg.line(left-6, y(k), left, y(k), stroke=MUTED)
        svg.text(left-14, y(k)+7, str(k), size=23, anchor="end", fill=MUTED)
    events = values["report_example_seconds_and_k"]
    points = [(x(events[0][0]), y(events[0][1]))]
    for seconds, k in events[1:]:
        points.extend([(x(seconds), points[-1][1]), (x(seconds), y(k))])
    points.append((right, points[-1][1]))
    svg.path(points, stroke=ADAPTIVE, width=6)
    for seconds in boundaries:
        svg.text(x(seconds), 201, str(seconds), size=21, anchor="middle", fill=MUTED)
    svg.text((left+right)/2, 228, "Time (seconds)", size=22, anchor="middle", fill=MUTED)
    svg.save("state-example")


if __name__ == "__main__":
    source = json.loads((HERE / "source-values.json").read_text(encoding="utf-8"))
    (HERE / "figures").mkdir(exist_ok=True)
    h100_sweep(source["h100"])
    mixed_traffic_throughput(source["mixed_traffic"])
    arrival_schematic()
    state_example(source["mixed_traffic"])
