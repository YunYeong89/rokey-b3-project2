"""Draw segmentation benchmark comparisons from saved JSON; never run inference.

  python benchmark/draw_graph.py --input benchmark/results/<experiment>
  python benchmark/draw_graph.py --input benchmark/results
  python benchmark/draw_graph.py --input <experiment1> <experiment2> --output benchmark/graphs

Directories are searched recursively for step_*.json / result.json / results.json. Explicit JSON
files are also accepted. Per-item JSON takes precedence over its matching model
summary, and per-step JSON takes highest precedence. Each step is counted once.
Different experiment/model folders
are separate series, even when they use the same model. Older model results.json
files from this benchmark are supported too. Settings/manifests/errors are ignored.

Quality averages include missing masks as zero and exclude invisible GT objects.
Latency is measured per item request, not averaged over duplicated instance rows.
Error bars are standard deviation of repeated request timings, not confidence
intervals or scene variability. Multi-scene inputs pool the request samples.
Needs matplotlib (python -m pip install matplotlib); NumPy is already a project dependency.
"""

import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
MODEL_ORDER = ("sam2.1-tiny", "sam2.1-small", "sam3.1", "sam3", "fastsam")


def load_records(inputs):
    files = set()
    for source in inputs:
        source = source.resolve()
        if source.is_file():
            files.add(source)
        elif source.is_dir():
            files.update(path for path in source.rglob("*.json")
                         if path.name in ("result.json", "results.json") or path.name.startswith("step_"))
        else:
            raise FileNotFoundError(f"Input does not exist: {source}")
    documents = []
    for path in sorted(files):
        try:
            doc = json.loads(path.read_text())
        except (ValueError, OSError) as error:
            raise ValueError(f"Cannot read {path}: {error}") from error
        if not isinstance(doc, dict) or not all(key in doc for key in ("model", "objects", "requests", "timings")):
            continue
        record_type = doc.get("record_type")
        leaf = record_type in ("item_result", "step_result")
        model_root = path.parents[2] if leaf else path.parent
        priority = 2 if record_type == "step_result" else int(leaf)
        documents.append((priority, path, model_root, doc))
    records = {}
    # Aggregate files first, then overwrite only matching requests with their leaf files.
    for _, path, model_root, doc in sorted(documents, key=lambda entry: (entry[0], str(entry[1]))):
        for request in doc["requests"]:
            frame, item = request["frame"], request["item"]
            step = request.get("step", 0)
            key = (str(model_root), frame, item, step)
            records[key] = {
                "series": str(model_root), "model": doc["model"],
                "experiment": doc.get("experiment", model_root.parent.name),
                "device": request.get("device", doc.get("device", "unknown")),
                "frame": frame, "item": item, "step": step, "source": str(path), "request": request,
                "objects": [row for row in doc["objects"] if row["frame"] == frame and row["item"] == item
                            and row.get("step", 0) == step],
                "timings": [row for row in doc["timings"] if row["frame"] == frame and row["item"] == item
                            and row.get("step", 0) == step],
            }
    if not records:
        raise ValueError("No benchmark result records found. Run segmentation.py first or check --input.")
    return list(records.values())


def mean(values):
    values = [float(value) for value in values if value is not None]
    return float(np.mean(values)) if values else None


def aggregate(records):
    objects = [obj for record in records for obj in record["objects"] if obj["evaluable"]]
    requests = [record["request"] for record in records]
    samples = [float(row["request_ms"]) for record in records for row in record["timings"]]
    if not samples:
        samples = [float(row["request_ms_mean"]) for row in requests]
    tp50 = sum(row["tp50"] for row in requests)
    tp75 = sum(row["tp75"] for row in requests)
    fp50 = sum(row["fp50"] for row in requests)
    stages = sorted({key for record in records for row in record["timings"]
                     for key in row if key.endswith("_ms") and key != "request_ms"})
    stage_values = {stage: mean([row.get(stage) for record in records for row in record["timings"]])
                    for stage in stages}
    result = {
        "visible_objects": len(objects), "requests": len(requests),
        "unique_visible_instances": len({(row["frame"], row["instance"]) for row in objects}),
        "raw_iou": mean([row["raw_best_iou"] for row in objects]),
        "selected_iou": mean([row["selected_best_iou"] for row in objects]),
        "selected_dice": mean([row["selected_best_dice"] for row in objects]),
        "recall50": tp50 / len(objects) if objects else None,
        "recall75": tp75 / len(objects) if objects else None,
        "precision50": tp50 / (tp50 + fp50) if tp50 + fp50 else None,
        "raw_overlap_rate": mean([int(row["has_raw_overlap"]) for row in objects]),
        "selected_overlap_rate": mean([int(row["has_selected_overlap"]) for row in objects]),
        "request_ms": mean([row["request_ms_mean"] for row in requests]),
        "request_std_ms": float(np.std(samples)),
        "request_p95_ms": float(np.percentile(samples, 95)),
        "stages_ms": stage_values,
    }
    analyzed = [row for row in requests if row.get('error_analyzed')]
    if analyzed:
        keys = {key for row in analyzed for key in row if key.startswith('error_') and key != 'error_analyzed'}
        counts = {key: sum(row.get(key, 0) for row in analyzed) for key in keys}
        result.update(counts)
        n = counts['error_masks']
        result['error_false_discovery_rate'] = counts['error_fp50'] / n if n else None
        tp, wrong, bg, fn = (counts[key] for key in ('error_pixel_tp', 'error_pixel_wrong_item',
                                                  'error_pixel_background', 'error_pixel_fn'))
        for key, numerator, denominator in (
                ('precision', tp, tp + wrong + bg), ('recall', tp, tp + fn),
                ('f1', 2 * tp, 2 * tp + wrong + bg + fn), ('iou', tp, tp + wrong + bg + fn)):
            result['error_pixel_' + key] = numerator / denominator if denominator else None
    return result


def prepare(records):
    grouped = defaultdict(list)
    for record in records:
        grouped[record["series"]].append(record)
    series = sorted(grouped, key=lambda key: (
        grouped[key][0]["experiment"],
        MODEL_ORDER.index(grouped[key][0]["model"]) if grouped[key][0]["model"] in MODEL_ORDER else len(MODEL_ORDER), key))
    single_experiment = len({str(Path(key).parent) for key in series}) == 1
    labels = {key: (grouped[key][0]["model"] if single_experiment else
                    grouped[key][0]["experiment"] + " / " + grouped[key][0]["model"]) for key in series}
    if len(set(labels.values())) != len(labels):
        labels = {key: key for key in series}
    items = list(dict.fromkeys(record["item"] for record in records))
    summaries = {key: aggregate(grouped[key]) for key in series}
    by_item = {key: {item: aggregate([r for r in grouped[key] if r["item"] == item])
                    for item in items if any(r["item"] == item for r in grouped[key])} for key in series}
    return series, labels, items, summaries, by_item


def draw(records, output, image_format="png", dpi=180, log_time=False):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    series, labels, items, summaries, by_item = prepare(records)
    output.mkdir(parents=True, exist_ok=True)
    paths = []
    color_map = plt.get_cmap("tab20")
    colors = {key: color_map(i % 20) for i, key in enumerate(series)}

    def save(fig, name):
        fig.tight_layout()
        path = output / f"{name}.{image_format}"
        fig.savefig(path, dpi=dpi, bbox_inches="tight")
        plt.close(fig)
        paths.append(str(path))

    def heatmap(matrix, columns, title, name, *, unit_max=1.):
        fig, ax = plt.subplots(figsize=(max(8, .85 * len(columns)), max(3.4, .65 * len(series) + 1.8)))
        palette = plt.get_cmap("viridis").with_extremes(bad="#dddddd")
        image = ax.imshow(np.ma.masked_invalid(matrix), cmap=palette, vmin=0, vmax=unit_max, aspect="auto")
        ax.set_xticks(range(len(columns)), columns, rotation=35, ha="right")
        ax.set_yticks(range(len(series)), [labels[key] for key in series])
        ax.set_title(title + " (gray = not evaluated)")
        for row, col in np.ndindex(matrix.shape):
            value = matrix[row, col]
            if np.isfinite(value):
                ax.text(col, row, f"{value:.2f}", ha="center", va="center",
                        color="white" if value < .65 * unit_max else "black", fontsize=8)
        fig.colorbar(image, ax=ax, shrink=.8)
        save(fig, name)

    def item_matrix(metric):
        return np.array([[by_item[key].get(item, {}).get(metric)
                          if by_item[key].get(item, {}).get(metric) is not None else np.nan
                          for item in items] for key in series], float)

    fig, axes = plt.subplots(1, 2, figsize=(max(12, len(series) * 2.2), 5))
    x = np.arange(len(series))
    for ax, metrics, title in (
            (axes[0], (("raw_iou", "Raw best IoU"), ("selected_iou", "Selected best IoU"),
                       ("selected_dice", "Selected best Dice")), "Mask quality (visible GT; misses = 0)"),
            (axes[1], (("recall50", "Recall @ IoU .50"), ("recall75", "Recall @ IoU .75"),
                       ("precision50", "Precision @ IoU .50")), "One-to-one instance detection")):
        width = .8 / len(metrics)
        for j, (metric, label) in enumerate(metrics):
            values = [summaries[key][metric] if summaries[key][metric] is not None else np.nan for key in series]
            ax.bar(x + (j - (len(metrics) - 1) / 2) * width, values, width, label=label)
        ax.set_xticks(x, [labels[key] for key in series], rotation=30, ha="right")
        ax.set_ylim(0, 1.08)
        ax.set_title(title)
        ax.legend(fontsize=8)
        ax.grid(axis="y", alpha=.2)
    save(fig, "overall_quality")
    heatmap(item_matrix("selected_iou"), items, "Selected best IoU by item", "item_iou")
    heatmap(item_matrix("recall50"), items, "Recall @ IoU .50 by item", "item_detection")

    fig, ax = plt.subplots(figsize=(max(11, len(items) * 1.5), 5.5))
    x, width = np.arange(len(items)), .8 / len(series)
    for i, key in enumerate(series):
        values = [by_item[key].get(item, {}).get("request_ms", np.nan) for item in items]
        errors = [by_item[key].get(item, {}).get("request_std_ms", 0.) for item in items]
        ax.bar(x + (i - (len(series) - 1) / 2) * width, values, width,
               yerr=errors, capsize=2, color=colors[key], label=labels[key])
    ax.set_xticks(x, items, rotation=30, ha="right")
    ax.set_ylabel("Full-scene item request latency (ms)")
    ax.set_title("Per-item inference time (error bars: repeated-sample standard deviation)")
    if log_time:
        ax.set_yscale("log")
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=.2)
    save(fig, "item_latency")

    stages = sorted({stage for summary in summaries.values() for stage in summary["stages_ms"]})
    fig, ax = plt.subplots(figsize=(max(8, len(series) * 1.8), 5))
    bottom = np.zeros(len(series))
    for stage in stages:
        values = np.array([summaries[key]["stages_ms"].get(stage) or 0. for key in series])
        ax.bar(np.arange(len(series)), values, bottom=bottom, label=stage.removesuffix("_ms").replace("_", " "))
        bottom += values
    other = np.maximum(0., np.array([summaries[key]["request_ms"] for key in series]) - bottom)
    ax.bar(np.arange(len(series)), other, bottom=bottom, label="other request work")
    ax.set_xticks(range(len(series)), [labels[key] for key in series], rotation=30, ha="right")
    ax.set_ylabel("Mean latency per item request (ms)")
    ax.set_title("Inference stages (SAM3.1 native grounding includes encoder, prompts and NMS)")
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=.2)
    save(fig, "stage_latency")

    if any('error_masks' in summaries[key] for key in series):
        fig, axes = plt.subplots(1, 2, figsize=(max(12, len(series) * 2.2), 5))
        x, bottom = np.arange(len(series)), np.zeros(len(series))
        for category in ('wrong_item', 'background', 'duplicate', 'localization', 'unassigned'):
            values = np.array([summaries[key].get('error_' + category, 0) /
                               summaries[key]['error_masks'] if summaries[key].get('error_masks') else 0.
                               for key in series])
            axes[0].bar(x, values, bottom=bottom, label=category.replace('_', ' '))
            bottom += values
        axes[0].set_title('FP attribution / selected masks (IoU .50)')
        for j, metric in enumerate(('precision', 'recall', 'f1', 'iou')):
            values = [summaries[key].get('error_pixel_' + metric) for key in series]
            axes[1].bar(x + (j - 1.5) * .2, [v if v is not None else np.nan for v in values], .2, label=metric)
        axes[1].set_title('Pixel quality (prediction unions; duplicates counted once)')
        for ax in axes:
            ax.set_xticks(x, [labels[key] for key in series], rotation=30, ha='right')
            ax.set_ylim(0, 1.08)
            ax.legend(fontsize=8)
            ax.grid(axis='y', alpha=.2)
        for i, key in enumerate(series):
            if not summaries[key].get('error_masks'):
                axes[0].text(i, .02, 'N/A', ha='center', fontsize=8)
        save(fig, 'error_analysis')

    instances = sorted({(record["frame"], obj["instance"]) for record in records for obj in record["objects"]})
    if instances:
        matrix = np.full((len(series), len(instances)), np.nan)
        for i, key in enumerate(series):
            for j, (frame, instance) in enumerate(instances):
                value = mean([obj["selected_best_iou"] for record in records if record["series"] == key
                              and record["frame"] == frame for obj in record["objects"]
                              if obj["instance"] == instance and obj["evaluable"]])
                if value is not None:
                    matrix[i, j] = value
        heatmap(matrix, [frame + " / " + instance for frame, instance in instances],
                "Selected best IoU by instance", "instance_iou")

    (output / "graph_data.json").write_text(json.dumps({
        "schema": 1, "sources": sorted({record["source"] for record in records}),
        "independent_requests": len(records), "series_labels": labels,
        "overall": summaries, "items": by_item,
        "notes": ["Hidden GT excluded; missing mask quality = 0", "Latency counted per request, not per instance",
                  "Separate experiments are separate series", "Each step counted once; per-step JSON has priority",
                  "visible_objects counts evaluated instance-step observations"],
        "figures": paths,
    }, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    return paths


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", type=Path, nargs="+", default=[HERE / "results"])
    parser.add_argument("--output", type=Path, help="Default: <first input directory>/graphs")
    parser.add_argument("--format", choices=("png", "svg", "pdf"), default="png")
    parser.add_argument("--dpi", type=int, default=180)
    parser.add_argument("--log-time", action="store_true", help="Use logarithmic axis for per-item latency")
    args = parser.parse_args()
    if args.dpi < 1:
        parser.error("--dpi must be positive")
    try:
        records = load_records(args.input)
        first = args.input[0].resolve()
        output = args.output or (first if first.is_dir() else first.parent) / "graphs"
        paths = draw(records, output, args.format, args.dpi, args.log_time)
    except (ValueError, OSError, ImportError) as error:
        parser.exit(1, f"{error}\n")
    print(f"Read {len(records)} independent item requests; wrote {len(paths)} figures to {output}")
    for path in paths:
        print(path)


if __name__ == "__main__":
    main()
