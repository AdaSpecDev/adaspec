"""Load the measured throughput tables used by the QPS controller."""

from pathlib import Path


def load_results(path=None):
    """Return the steady and bursty K=1–3 throughputs keyed by offered QPS."""
    path = path or Path(__file__).with_name("eagle3_qps_grid_results.md")
    tables = {"steady": {}, "bursty": {}}
    traffic = "steady"
    for line in path.read_text().splitlines():
        if line.startswith("## Bursts"):
            traffic = "bursty"
        if not line.startswith("|"):
            continue
        cells = [
            cell.strip().replace("**", "").replace(",", "")
            for cell in line.strip("|").split("|")
        ]
        if cells[0].isdigit():
            tables[traffic][int(cells[0])] = tuple(map(float, cells[1:4]))
    if any(not table for table in tables.values()):
        raise ValueError("Missing steady or bursty measurements")
    return tables
