"""Extract PNG figures from the executed Boltzmann Machine demo notebook.

Reads the .ipynb JSON, finds every code cell with an image/png output,
and saves each image to  figures/<nn>_<slug>.png  with a descriptive name.
"""

import json, base64, pathlib, sys

NOTEBOOK = pathlib.Path(__file__).resolve().parent.parent / "notebooks" / "boltzmann_demo.ipynb"
OUT_DIR  = pathlib.Path(__file__).resolve().parent.parent / "figures"

# Map code-cell execution order → descriptive filename slug
SLUG_MAP = {
    3:  "01_digit_data",
    4:  "02_training_curves",
    5:  "03_weight_matrix",
    6:  "04_receptive_fields",
    7:  "05_reconstruction",
    8:  "06_generated_samples",
    9:  "07_gibbs_chain",
    10: "08_free_energy_histogram",
    11: "09_hidden_activations",
    12: "10_cd_k_comparison",
    13: "11_per_class_free_energy",
    14: "12_noisy_reconstruction",
    15: "13_hidden_unit_scaling",
    16: "14_learning_rate_comparison",
    17: "15_class_conditional_chains",
    18: "16_class_seeded_generation",
    19: "17_hidden_representation_geometry",
    20: "18_autocorrelation",
    21: "19_fantasy_particles",
    22: "20_temperature_sampling",
}


def extract():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    if not NOTEBOOK.exists():
        print(f"Notebook not found: {NOTEBOOK}")
        sys.exit(1)

    nb = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    code_idx = 0
    saved = 0

    for cell in nb["cells"]:
        if cell["cell_type"] != "code":
            continue
        code_idx += 1
        exec_count = cell.get("execution_count")

        slug = SLUG_MAP.get(exec_count) or SLUG_MAP.get(code_idx)
        if slug is None:
            slug = f"cell_{code_idx:02d}"

        img_idx = 0
        for output in cell.get("outputs", []):
            data = output.get("data", {})
            png_b64 = data.get("image/png")
            if png_b64 is None:
                continue
            if isinstance(png_b64, list):
                png_b64 = "".join(png_b64)
            img_bytes = base64.b64decode(png_b64)
            suffix = "" if img_idx == 0 else f"_{img_idx}"
            fname = OUT_DIR / f"{slug}{suffix}.png"
            fname.write_bytes(img_bytes)
            print(f"  ✓ {fname.name}  ({len(img_bytes) // 1024} KB)")
            saved += 1
            img_idx += 1

    print(f"\nDone — saved {saved} figure(s) to {OUT_DIR}")


if __name__ == "__main__":
    extract()
