"""汇总两条指令的配对试验和单因素交换试验。"""

from itertools import product

import numpy as np

from sim.mujoco.tasks.pick_place.attribute_grasp import DESCRIPTORS
from sim.mujoco.tasks.pick_place.instruction import DESTINATIONS

from .visuals import save_comparison


METHODS = {"frozen": "Frozen", "retrained": "Retrained", "rule": "Geometry", "constant_text": "Fixed text"}
LAYOUT_TYPES = ("shared_winner", "different_winners")
INTERVENTIONS = ("irrelevant_swap", "relevant_swap")


def counterfactuals(families, rows):
    """沿四格的边比较开局，每条边分别检查两种描述。"""
    by_key = {(row["layout"], row["method"], row["description"], row["zone"]): row for row in rows}
    pairs = []
    for family in families:
        for axis, fixed in product(range(2), repeat=2):
            winners = ((0, fixed), (1, fixed)) if axis == 0 else ((fixed, 0), (fixed, 1))
            layouts = [f"{family.name}_{longer}{taller}" for longer, taller in winners]
            for method, description in product(METHODS, range(len(DESCRIPTORS))):
                by_zone = [[by_key[layout, method, description, zone] for layout in layouts]
                           for zone in range(len(DESTINATIONS))]
                first, second = by_zone[0]
                selected = [first["selected_object"], second["selected_object"]]
                should_flip = axis == description
                # 记录变化方向，同时单独核对两端是否都选中了真值。
                relation = (None not in selected and (selected[0] != selected[1]) == should_flip)
                pairs.append({"family": family.name, "layouts": layouts,
                              "layout_types": [first["layout_type"], second["layout_type"]],
                              "method": method, "swapped_attribute": axis, "description": description,
                              "intervention": INTERVENTIONS[int(should_flip)],
                              "target_objects": [first["target_object"], second["target_object"]],
                              "selected_objects": selected, "matches_change": relation,
                              "both_selected": first["selected"] and second["selected"],
                              "both_success_by_zone": [all(row["success"] for row in pair) for pair in by_zone]})
    return pairs


def layout_counts(rows):
    grouped = {}
    for row in rows:
        grouped.setdefault((row["layout"], row["zone"]), []).append(row)
    return {"trials": len(rows), "pairs": len(grouped),
            **{key: sum(row[key] for row in rows) for key in ("selected", "picked", "picked_other", "success")},
            "both_selected": sum(all(row["selected"] for row in pair) for pair in grouped.values()),
            "both_success": sum(all(row["success"] for row in pair) for pair in grouped.values())}


def intervention_counts(pairs):
    return {"pairs": len(pairs), "execution_pairs": sum(len(pair["both_success_by_zone"]) for pair in pairs),
            "matches_change": sum(pair["matches_change"] for pair in pairs),
            "both_selected": sum(pair["both_selected"] for pair in pairs),
            "both_success": sum(sum(pair["both_success_by_zone"]) for pair in pairs)}


def summarize(rows, pairs):
    summary = {}
    for method in METHODS:
        trials = [row for row in rows if row["method"] == method]
        interventions = {kind: [pair for pair in pairs if pair["method"] == method and pair["intervention"] == kind]
                         for kind in INTERVENTIONS}
        summary[method] = {
            "layouts": {"all": layout_counts(trials), **{kind: layout_counts([row for row in trials if row["layout_type"] == kind])
                                                         for kind in LAYOUT_TYPES}},
            "counterfactuals": {kind: {"all": intervention_counts(records), **{
                text: intervention_counts([pair for pair in records if pair["description"] == description])
                for description, text in enumerate(DESCRIPTORS)}} for kind, records in interventions.items()},
        }
    return summary


def plot_results(path, summary):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    figure, axes = plt.subplots(2, 2, figsize=(11, 7.2), sharey=True, layout="constrained")
    figure.suptitle("PiPER X | Length and height varied independently", fontweight="bold")

    def plot(axis, title, series):
        for index, (label, values) in enumerate(series.items()):
            bars = axis.bar(np.arange(len(METHODS)) + (index - .5) * .42,
                            [count / total for count, total in values], .30,
                            label=label, color=("#256a76", "#af5c3a")[index])
            axis.bar_label(bars, labels=[f"{count}/{total}" for count, total in values], padding=3, fontsize=8)
        axis.set_title(title, loc="left", fontweight="semibold")
        axis.set_xticks(range(len(METHODS)), METHODS.values())
        axis.set_ylim(0, 1.2)
        axis.set_yticks(np.arange(0, 1.01, .25))
        axis.yaxis.set_major_formatter(PercentFormatter(1))
        axis.grid(axis="y", alpha=.2)
        axis.set_axisbelow(True)
        axis.spines[["top", "right"]].set_visible(False)
        axis.legend(loc="upper center", frameon=False, ncols=2, fontsize=9)

    overall = [entry["layouts"]["all"] for entry in summary.values()]
    plot(axes[0, 0], "Single instruction", {"Select target": [(row["selected"], row["trials"]) for row in overall],
                                            "Grasp and place": [(row["success"], row["trials"]) for row in overall]})
    plot(axes[0, 1], "Both instructions succeed", {
        label: [(entry["layouts"][kind]["both_success"], entry["layouts"][kind]["pairs"]) for entry in summary.values()]
        for kind, label in zip(LAYOUT_TYPES, ("Same winner", "Different winners"), strict=True)})
    for axis, title, metric, denominator in ((axes[1, 0], "Both counterfactual targets correct", "both_selected", "pairs"),
                                               (axes[1, 1], "Both counterfactual grasps succeed", "both_success", "execution_pairs")):
        plot(axis, title, {
            label: [(entry["counterfactuals"][kind]["all"][metric], entry["counterfactuals"][kind]["all"][denominator])
                    for entry in summary.values()]
            for kind, label in zip(INTERVENTIONS, ("Should stay", "Should flip"), strict=True)})
    figure.savefig(path, dpi=160)
    plt.close(figure)


def replay_caption(scene, row):
    sizes = "  ".join(f"{slot} {spec.length * 1000:.0f}x{spec.height * 1000:.0f}"
                      for slot, spec in zip("AB", scene.objects, strict=True))
    chosen = "-" if row["selected_object"] is None else "AB"[row["selected_object"]]
    return f"{METHODS[row['method']]} | {sizes} mm | Pick {chosen}, need {'AB'[row['target_object']]}"


def save_replays(output, rows, pairs, scenes):
    by_key = {(row["layout"], row["method"], row["description"], row["zone"]): row for row in rows}
    example = max((pair for pair in pairs if pair["method"] == "retrained" and pair["intervention"] == "irrelevant_swap"),
                  key=lambda pair: (pair["both_selected"] and pair["both_success_by_zone"][0],
                                    sum(not by_key[layout, "frozen", pair["description"], 0]["selected"]
                                        for layout in pair["layouts"])))
    description, zone = example["description"], 0
    comparison = [(scenes[layout], by_key[layout, method, description, zone])
                  for layout, method in product(example["layouts"], ("frozen", "retrained"))]
    paired_layout = max((row["layout"] for row in rows if row["layout_type"] == "different_winners"),
                        key=lambda layout: sum(by_key[layout, "retrained", word, zone]["success"] for word in range(len(DESCRIPTORS))))
    paired = [(scenes[paired_layout], by_key[paired_layout, "retrained", word, zone]) for word in range(len(DESCRIPTORS))]
    for name, clips in (("counterfactual", comparison), ("paired_instructions", paired)):
        folder = output / name
        folder.mkdir()
        save_comparison(folder, clips, replay_caption)
    return {"counterfactual": {"layouts": example["layouts"], "zone": zone, "description": description,
                               "methods": [row["method"] for _, row in comparison]},
            "paired_instructions": {"layout": paired_layout, "zone": zone, "method": "retrained"}}
