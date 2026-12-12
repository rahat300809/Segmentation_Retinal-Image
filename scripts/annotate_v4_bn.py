"""Insert Bengali markdown explainers after every code cell in V4 notebook."""
from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(r"f:\OneDrive\Desktop\Segmentation")
NB_PATH = ROOT / "Retinal_Vessel_V4_Accepted_Pipeline.ipynb"

# Keyed by CELL N header or section heading heuristics
BN = {
    "CELL 1": (
        "### বাংলা ব্যাখ্যা — সেটআপ সেল\n"
        "**কী করে:** লাইব্রেরি ইমপোর্ট, পাথ/GPU সেট, DRIVE–FIVES ডেটা ও V4 `Unified_Retinal_V4` পাথ লোড করে।\n"
        "**আউটপুট মানে কী:** ডিভাইস (`cuda`/`cpu`), ডেটাসেট কাউন্ট, `V4_RESULTS_DIR` — পরের সব সেল এই সেটআপ ব্যবহার করে।"
    ),
    "CELL 2": (
        "### বাংলা ব্যাখ্যা — অফিসিয়াল স্প্লিট ডেটা\n"
        "**কী করে:** প্রতিটি ডেটাসেটের অফিসিয়াল train/test স্প্লিট নেটিভ রেজোলিউশনে লোড করে।\n"
        "**আউটপুট:** ইমেজ সংখ্যা/সাইজ টেবিল — নিশ্চিত করে টেস্ট ডেটা ট্রেইনে মিশেনি (leakage-free)।"
    ),
    "CELL 3": (
        "### বাংলা ব্যাখ্যা — ব্যাকবোন ট্রেইনিং\n"
        "**কী করে:** ৩টি সিডে Dropout U-Net + soft-clDice ট্রেইন/ক্যাশ করে।\n"
        "**আউটপুট:** চেকপয়েন্ট পাথ ও ভ্যাল ডাইস — সিগমেন্টেশন মডেল রেডি।"
    ),
    "CELL 4": (
        "### বাংলা ব্যাখ্যা — MC-Dropout প্রেডিকশন\n"
        "**কী করে:** টেস্ট ইমেজে এনসেম্বল MC-Dropout চালিয়ে mean/uncertainty ম্যাপ বানায়।\n"
        "**আউটপুট:** প্রতি ইমেজের প্রবাবিলিটি/এনট্রপি ম্যাপ — পরে গ্যাপ স্কোরার ও রিপেয়ার এগুলো ব্যবহার করে।"
    ),
    "CELL 5": (
        "### বাংলা ব্যাখ্যা — আনসার্টেনিটি চেক\n"
        "**কী করে:** এনট্রপি/MI দিয়ে ভুল পিক্সেল আলাদা করা যায় কিনা মাপে।\n"
        "**আউটপুট:** AUROC/কার্ভ — উচ্চ মান মানে আনসার্টেনিটি সত্যিই এরর সিগন্যাল দেয়।"
    ),
    "CELL 6": (
        "### বাংলা ব্যাখ্যা — গ্যাপ স্কোরার ট্রেইন\n"
        "**কী করে:** শুধু ট্রেইন ইমেজে true/false ব্রিজ লেবেল দিয়ে LogReg/HGB স্কোরার ফিট করে।\n"
        "**আউটপুট:** স্কোরার ফাইল — কোন ক্যান্ডিডেট ব্রিজ রাখা যাবে তা শেখে।"
    ),
    "CELL 7": (
        "### বাংলা ব্যাখ্যা — Conformal Risk Control\n"
        "**কী করে:** ভ্যাল সেটে CRC থ্রেশহোল্ড `λ` ক্যালিব্রেট করে যাতে false bridge বাঁধা থাকে।\n"
        "**আউটপুট:** `λ` মান — নিরাপদ অ্যাকসেপ্টেন্স থ্রেশহোল্ড (Q1 সেফটি)।"
    ),
    "CELL 8": (
        "### বাংলা ব্যাখ্যা — DRIVE সব মেথড তুলনা\n"
        "**কী করে:** base/closing/naive/rules/geodesic/learned/competitors একই মেট্রিকে চালায়।\n"
        "**আউটপুট:** Dice, clDice, Betti-0, path_correct টেবিল — কোন মেথড টপোলজি/পিক্সেল ভালো করে।"
    ),
    "CELL 9": (
        "### বাংলা ব্যাখ্যা — পেয়ারড স্ট্যাটস\n"
        "**কী করে:** learned vs base ইমেজ-ওয়াইজ Wilcoxon/effect size।\n"
        "**আউটপুট:** p-value ও effect — উন্নতি স্ট্যাটিস্টিক্যালি সিগনিফিক্যান্ট কিনা।"
    ),
    "CELL 10": (
        "### বাংলা ব্যাখ্যা — PR / অপারেটিং পয়েন্ট\n"
        "**কী করে:** ব্রিজ precision–recall কার্ভ তুলনা।\n"
        "**আউটপুট:** কার্ভ/টেবিল — একই FP বাজেটে কার recall বেশি।"
    ),
    "CELL 11": (
        "### বাংলা ব্যাখ্যা — কোয়ালিটেটিভ গ্যালারি\n"
        "**কী করে:** ফান্ডাস/বেস/আওয়ারস/GT সাইড-বাই-সাইড দেখায়।\n"
        "**আউটপুট:** ছবি — সবুজ = যোগ করা ব্রিজ; ভিজ্যুয়ালি ফেইল/সাকসেস বোঝা যায়।"
    ),
    "CELL 12": (
        "### বাংলা ব্যাখ্যা — DRIVE 5-fold CV (সাপ্লিমেন্ট)\n"
        "**কী করে:** ট্রেইন সেটে ৫-fold CV পুনরায় রিপোর্ট।\n"
        "**আউটপুট:** fold-ওয়াইজ মেট্রিক — অফিসিয়াল টেস্টের সাথে ক্রস-চেক।"
    ),
    "CELL 13": (
        "### বাংলা ব্যাখ্যা — CHASE_DB1\n"
        "**কী করে:** ইন-ডোমেইন/ক্রস-ডোমেইন CHASE ইভ্যাল।\n"
        "**আউটপুট:** CHASE টেবিল — অন্য স্ক্যানারে জেনারেলাইজেশন।"
    ),
    "CELL 14": (
        "### বাংলা ব্যাখ্যা — ক্লিনিকাল বায়োমার্কার\n"
        "**কী করে:** tortuosity/fractal ইত্যাদিতে ICC ও Bland–Altman।\n"
        "**আউটপুট:** ICC/r — রিপেয়ার ক্লিনিকাল মাপ নষ্ট করে কিনা।"
    ),
    "CELL 15": (
        "### বাংলা ব্যাখ্যা — ক্রস-ডেটাসেট স্ট্যাটস\n"
        "**কী করে:** একাধিক ডেটাসেটে সংক্ষিপ্ত তুলনা/ফরেস্ট।\n"
        "**আউটপুট:** সামারি প্লট — কোন ডোমেইনে লাভ বেশি।"
    ),
    "CELL 16": (
        "### বাংলা ব্যাখ্যা — মাল্টি-সিড স্ট্যাবিলিটি / হেল্পার\n"
        "**কী করে:** ৩ সিডের mean±SD বা নতুন ইমেজ হেল্পার রান।\n"
        "**আউটপুট:** স্ট্যাবিলিটি টেবিল বা একক ইমেজ প্রেডিকশন।"
    ),
    "CELL 17": (
        "### বাংলা ব্যাখ্যা — আনসার্টেনিটি সোর্স ও ক্যালিব্রেশন\n"
        "**কী করে:** ensemble vs MC, ECE/Brier তুলনা।\n"
        "**আউটপুট:** ক্যালিব্রেশন নম্বর — প্রবাবিলিটি কতটা বিশ্বাসযোগ্য।"
    ),
    "CELL 18": (
        "### বাংলা ব্যাখ্যা — সেনসিটিভিটি ও কম্পিউট\n"
        "**কী করে:** `max_dist`/`α` সেনসিটিভিটি ও রানটাইম প্রোফাইল।\n"
        "**আউটপুট:** সেনসিটিভিটি টেবিল — হাইপারপ্যারামিটার রোবাস্টনেস।"
    ),
    "CELL 19": (
        "### বাংলা ব্যাখ্যা — V3 মাল্টি-ব্যাকবোন DRIVE\n"
        "**কী করে:** DropoutUNet/MiT/nnU-Net/FR-UNet + প্রতিযোগী মেথড।\n"
        "**আউটপুট:** মাল্টি-ব্যাকবোন টেবিল — learned কি সব ব্যাকবোনে কাজ করে।"
    ),
    "CELL 20": (
        "### বাংলা ব্যাখ্যা — V3 পাঁচ ডেটাসেট\n"
        "**কী করে:** DRIVE/CHASE/STARE/HRF/FIVES একসাথে সামারি।\n"
        "**আউটপুট:** মাল্টি-ডেটাসেট টেবিল/প্লট।"
    ),
    "CELL 21": (
        "### বাংলা ব্যাখ্যা — FIVES CRC ও ডিজিজ AUC\n"
        "**কী করে:** বড় FIVES ক্যালিব্রেশন ও ডিজিজ সেপারেবিলিটি।\n"
        "**আউটপুট:** AUC টেবিল — ভাস্কুলার ফিচার দিয়ে AMD/DR/Glaucoma আলাদা হয় কিনা।"
    ),
    "CELL 22": (
        "### বাংলা ব্যাখ্যা — মিক্সড-এফেক্টস মডেল (V3)\n"
        "**কী করে:** ৫ ডেটাসেটে learned−base mixed model।\n"
        "**আউটপুট:** estimate/CI/p — ক্রস-ডোমেইন গেইন সিগনিফিক্যান্ট কিনা।"
    ),
    "CELL 23": (
        "### বাংলা ব্যাখ্যা — V4 ইউনিফাইড ডেটাসেট অডিট\n"
        "**কী করে:** `Unified_Retinal_V4` ম্যানিফেস্ট, স্প্লিট কাউন্ট, patient leakage চেক।\n"
        "**আউটপুট:** `PASS (0 shared patient_ids...)` ও ডেটাসেট×স্প্লিট টেবিল — প্রকাশযোগ্য মার্জড ডেটা ঠিক আছে।"
    ),
    "CELL 24": (
        "### বাংলা ব্যাখ্যা — V4 অ্যাকুরেসি নোট (held-out n=263)\n"
        "**কী করে:** Unified MiT-B2/DropoutUNet-এর accuracy/Dice/clDice/Betti-0 রিপোর্ট দেখায়।\n"
        "**আউটপুট:** base vs learned টেবিল + সামারি প্লট — মূল V4 টেস্ট অ্যাকুরেসি এখানে নোট করা।"
    ),
    "CELL 25": (
        "### বাংলা ব্যাখ্যা — V4 মিক্সড মডেল / FR-UNet / LODO\n"
        "**কী করে:** ৫-ডেটাসেট mixed-effects, ক্যালিব্রেটেড FR-UNet, DRIVE/HRF hold-out LODO।\n"
        "**আউটপুট:** p-value টেবিল ও প্লট — টপোলজি গেইন ও জিরো-শট জেনারেলাইজেশন।"
    ),
    "CELL 26": (
        "### বাংলা ব্যাখ্যা — V4 বায়োমার্কার ও FIVES AUC\n"
        "**কী করে:** DRIVE-এ ICC এবং FIVES ডিজিজ logistic AUC।\n"
        "**আউটপুট:** ICC/AUC টেবিল — ক্লিনিকাল ইউটিলিটি এভিডেন্স।"
    ),
    "CELL 27": (
        "### বাংলা ব্যাখ্যা — V4 কোয়ালিটেটিভ গ্যালারি\n"
        "**কী করে:** DRIVE ও HRF টেস্টে Base vs Ours(+bridges) vs GT।\n"
        "**আউটপুট:** গ্যালারি PNG — সবুজ ব্রিজ = মডেল যে গ্যাপ জোড়া দিয়েছে।"
    ),
    "CELL 28": (
        "### বাংলা ব্যাখ্যা — VNR FP/FN টিউনিং\n"
        "**কী করে:** VNR-এর gap দূরত্ব/`min_pix`/ডিলিট অপশন অ্যাবলেট করে false positive (মিথ্যা ভেসেল) ও false negative (মিসড ভেসেল) কমানোর বেস্ট সেটিং বেছে নেয়।\n"
        "**আউটপুট:** টিউনিং টেবিল — `fp_proxy`↓ ও `fn_proxy`↓ ভালো; বেস্ট কনফিগ এখন V4 ডিফল্ট (`gap=12`, `min_pix=12`, নো ম্যাস-ডিলিট)।"
    ),
}


def _cell_key(src: str) -> str | None:
    m = re.search(r"CELL\s+(\d+)", src)
    if m:
        return f"CELL {m.group(1)}"
    return None


def md_cell(text: str):
    return {
        "cell_type": "markdown",
        "metadata": {"tags": ["bn-explain"]},
        "source": [line + "\n" for line in text.splitlines()],
    }


def main():
    nb = json.loads(NB_PATH.read_text(encoding="utf-8"))
    # Drop previous bn-explain cells to allow re-run
    cells = [c for c in nb["cells"] if not (c.get("cell_type") == "markdown" and "bn-explain" in c.get("metadata", {}).get("tags", []))]

    # Enrich title with Bangla overview
    if cells and cells[0]["cell_type"] == "markdown":
        title = "".join(cells[0].get("source", []))
        if "বাংলা সারাংশ" not in title:
            cells[0] = md_cell(
                title.rstrip()
                + "\n\n---\n"
                + "### বাংলা সারাংশ (V4)\n"
                + "এই নোটবুক রেটিনাল ভেসেল সিগমেন্টেশন + **নিরাপদ টপোলজিক্যাল জোড়া** (false bridge কমিয়ে) দেখায়। "
                + "V4-তে নতুন মার্জড ডেটাসেট `Unified_Retinal_V4` (৯৩৩ ইমেজ) দিয়ে leakage-free ট্রেইন/টেস্ট করা হয়েছে। "
                + "**প্রতিটি কোড সেলের নিচে** বাংলায় লেখা আছে: সেল কী করে এবং আউটপুট কী বোঝায়।"
            )

    new_cells = []
    for c in cells:
        new_cells.append(c)
        if c.get("cell_type") != "code":
            continue
        src = "".join(c.get("source", []))
        key = _cell_key(src)
        text = BN.get(key)
        if text is None:
            # generic fallback
            text = (
                "### বাংলা ব্যাখ্যা\n"
                "**কী করে:** উপরের কোড সেল পাইপলাইনের একটি ধাপ চালায় (ট্রেইন/ইভ্যাল/প্লট)।\n"
                "**আউটপুট:** প্রিন্ট/টেবিল/ছবি — সংশ্লিষ্ট মেট্রিক বা ভিজুয়ালাইজেশন; "
                "উচ্চ Dice/clDice/accuracy ভালো পিক্সেল কোয়ালিটি, নিম্ন Betti-0 ভালো কানেক্টিভিটি।"
            )
        new_cells.append(md_cell(text))

    nb["cells"] = new_cells
    NB_PATH.write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8")
    n_bn = sum(1 for c in new_cells if c.get("metadata", {}).get("tags") == ["bn-explain"] or "bn-explain" in c.get("metadata", {}).get("tags", []))
    print(f"Annotated {NB_PATH.name}: {len(new_cells)} cells total, {n_bn} Bangla explainers")


if __name__ == "__main__":
    main()
