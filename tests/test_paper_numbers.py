"""The tables rebuilt from results/ must equal the printed ones."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "paper"))
import tables  # noqa: E402

two = lambda values: [f"{v:.2f}" for v in values]


def test_main_table():
    left, right = tables.main_table()
    assert two(left["ddim_full"]) == ["5.71", "6.97", "17.95", "27.39", "1.61", "2.22", "6.42"]
    assert two(left["unipc_20"]) == ["5.48", "7.02", "17.38", "26.07", "1.60", "2.25", "6.31"]
    assert two(left["FMC 20"]) == ["2.28", "2.03", "6.04", "7.03", "1.60", "2.00", "2.93"]
    assert two(left["unipc_8"]) == ["5.10", "9.30", "19.31", "21.19", "2.89", "2.93", "7.40"]
    assert two(left["FMC 8"]) == ["2.44", "2.26", "6.96", "6.65", "2.01", "2.14", "3.21"]
    assert two(left["ancestral"]) == ["5.35", "9.62", "26.19", "49.95", "1.78", "2.07", "7.93"]
    assert two(left["dpmpp_20"]) == ["5.18", "7.54", "18.53", "24.70", "2.00", "2.26", "6.57"]
    assert two(right["FMC"]) == ["0.41", "0.27", "0.38", "0.29", "1.00", "0.94", "0.47"]
    assert two(right["FMC+"]) == ["0.40", "0.26", "0.28", "0.19", "1.00", "0.94", "0.41"]
    assert two(right["final map"]) == ["0.69", "0.50", "0.35", "0.30", "1.00", "0.98", "0.57"]


def test_corrections_table():
    rows = {r[0]: r[1:] for r in tables.corrections_table()}
    printed = {
        "Epsilon scaling": (0.66, 0.54, 0.65, 34, 37), "Time shift": (0.75, 0.65, 0.73, 37, 39),
        "Manifold constraint": (0.91, 0.87, 0.91, 38, 38), "Frequency regulation": (0.70, 0.59, 0.69, 37, 38),
        "Spectral correction": (0.81, 0.73, 0.80, 36, 37), "Spectral alignment": (0.85, 0.79, 0.85, 39, 39)}
    for name, row in printed.items():
        assert tuple(round(v, 2) for v in rows[name]) == row, name
    assert two(rows["FMC"][:2]) == ["0.46", "0.33"] and two(rows["FMC+"][:2]) == ["0.40", "0.26"]


def test_ablation_table():
    rows = {r[0]: (round(r[1], 2), *r[2:]) for r in tables.ablation_table()}
    printed = {
        "bands 1": (0.72, 0, 12), "bands 2": (0.60, 2, 12), "reference 20": (0.59, 1, 12), "bands 8": (0.59, 1, 12),
        "bands all": (0.57, 0, 14), "only mean": (0.77, 0, 10), "only power": (0.74, 1, 13), "only final sample": (0.71, 1, 11),
        "only before network": (0.58, 1, 13), "only after corrector": (0.61, 2, 12), "pilot 1024": (0.77, 7, 8),
        "pilot 4096": (0.63, 2, 11), "pilot 65536": (0.58, 1, 13), "ddim 20 calibrated": (0.61, 2, 10),
        "dpmpp 20 calibrated": (0.58, 1, 13), "ddim full calibrated": (0.63, 2, 11), "reference 8": (0.60, 2, 11),
        "reference 50": (0.60, 2, 12)}
    assert {k: rows[k] for k in printed} == printed


def test_readme_table():
    left, _ = tables.main_table()
    text = (tables.ROOT / "README.md").read_text()
    rows = [line.replace("*", "").replace("−", "-").strip("| ").split(" | ") for line in text.splitlines() if line.count("|") == 6]
    rows = [[c.strip() for c in r] for r in rows[2:]]
    assert len(rows) == 7
    for i, row in enumerate(rows):
        full, unipc, fmc = left["ddim_full"][i], left["unipc_20"][i], left["FMC 20"][i]
        assert row[1:4] == two([full, unipc, fmc]) and row[4] in (f"{100 * (fmc / unipc - 1):.0f}%", "0%")
