"""Full-scene, inventory-item segmentation benchmark (no upper categories or ROI).

Ubuntu: bash benchmark/ubuntu.sh setup, copy package's model/ (including weights),
then bash benchmark/ubuntu.sh check. Run from the project root with .venv active:
  python benchmark/segmentation.py capture
  python benchmark/segmentation.py run
  python benchmark/segmentation.py run --models sam2.1-tiny fastsam --step 100
  python benchmark/segmentation.py run --models sam3.1
  python benchmark/segmentation.py all --dataset benchmark/data/new_scan

capture saves identical RGB and visible-surface MuJoCo instance GT for every model.
run never renders or changes the simulation. Each inventory instruction is an
independent full-scene request, including segmentation and feature extraction.
Initialization/text encoding and warmups are excluded from request latency.
--step N runs and evaluates N independent detections per inventory item on the
same saved scene. Warmups are extra and excluded from all metrics. Each step's
object metrics, counts and latency are saved; these are repeated detections of a
fixed scene, not N different scenes.

SAM2/FastSAM reuse instruction.py segmenters and GroupStream.group/chosen:
automatic masks -> area filter -> DINOv3 groups -> group-mean CLIP image features
vs normalized mean inventory text features -> min-score/margin selection.
DINOv3 and CLIP vectors are not directly compared across embedding spaces.
SAM3.1 uses the production multiplex detector, with inventory.sam3_prompts.
Inventory category/count fields are ignored; inventory.json is never written.

Output: per-model results.json, per-scene/item result.json and step_000001.json, CSV tables,
report.html, masks.npz and overlays. Plot all JSON with benchmark/draw_graph.py.
Raw proposal quality is reported apart
from instruction-selected quality. IoU50/75 success uses score-ordered one-to-one
matching against visible GT, within each independent item request. A mask cannot
count for two instances in that request. No GT is supplied to model inference.
Per-item request latency is repeated on its instance rows for convenience;
it is not a separate inference measurement for each same-item instance.

SAM3.1 defaults to model/sam3/checkpoints/sam3.1_multiplex.pt (from package's model/).
Use --sam3-checkpoint to select another SAM3.1 multiplex checkpoint. Default settings match
the current simulation defaults: SAM2 32x32, CLIP ViT-B/32, group-sim .78,
min-score .25, margin 0. Change these explicitly for a threshold sweep.
"""

import argparse
from datetime import datetime
import hashlib
import html
import importlib.metadata
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time
import traceback
from zoneinfo import ZoneInfo
import csv

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent
MODELS = ("sam2.1-tiny", "sam2.1-small", "sam3.1", "fastsam")
BODY_ITEMS = {
    "coca_cola": "coke", "sprite": "sprite", "spam": "spam",
    "dongwon_tuna": "tuna", "nongshim_claypot_cup": "cup_noodle",
    "pepero": "pepero", "calbee_hot_spicy": "hot_spicy_chips",
    "calbee_prawn_crackers": "prawn_crackers",
}
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")


def stamp():
    return datetime.now(ZoneInfo("Asia/Seoul")).isoformat(timespec="seconds")


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def inventory(path):
    source = json.loads(path.read_text())
    items = {}
    for name, entry in source.items():
        if not re.fullmatch(r"[A-Za-z0-9_-]+", name):
            raise ValueError(f"Unsafe inventory key: {name}")
        prompts = entry.get("prompts")
        sam3 = entry.get("sam3_prompts", prompts)
        for values in (prompts, sam3):
            if not isinstance(values, list) or not values or any(
                    not isinstance(v, str) or not v.strip() for v in values):
                raise ValueError(f"{name}: prompts must be a nonempty list of strings")
        items[name] = {"prompts": prompts, "sam3_prompts": sam3}
    if not items:
        raise ValueError("Inventory is empty")
    return items


def capture(args):
    """Render RGB and geom ownership with the same scene/camera/render options."""
    import mujoco

    sys.path.insert(0, str(ROOT))
    os.environ["UR_VISION_ROBOT"] = args.robot
    from sim import robot

    items = inventory(args.inventory_file)
    mapping = BODY_ITEMS.copy()
    if args.body_items:
        mapping.update(json.loads(args.body_items.read_text()))
    profile = json.loads((ROOT / "configs" / args.robot / "robot.json").read_text())
    poses = json.loads((ROOT / "configs" / args.robot / "pose.json").read_text())
    for pose in args.poses:
        if pose not in poses or not re.fullmatch(r"[A-Za-z0-9_-]+", pose):
            raise ValueError(f"Unknown or unsafe pose: {pose}")
    model = mujoco.MjModel.from_xml_path(str(robot.SCENE))
    if args.camera not in [model.camera(i).name for i in range(model.ncam)]:
        raise ValueError(f"Unknown camera: {args.camera}")
    roots = {int(model.jnt_bodyid[j]) for j in range(model.njnt)
             if model.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE}
    objects = []
    for bid in sorted(roots):
        name = model.body(bid).name
        kind = re.sub(r"_\d+$", "", name)
        item = mapping.get(kind, kind)
        if item not in items:
            raise ValueError(f"No inventory mapping for free body {name}; supply --body-items JSON")
        objects.append({"id": len(objects) + 1, "body_id": bid, "instance": name, "item": item})
    if not objects:
        raise ValueError("Scene has no free-joint objects")
    # Attribute child geometry to its nearest free-body ancestor, not only its immediate body.
    owner = np.zeros(model.nbody, dtype=np.int32)
    object_ids = {row["body_id"]: row["id"] for row in objects}
    for bid in range(model.nbody):
        ancestor = bid
        while ancestor and ancestor not in object_ids:
            ancestor = int(model.body_parentid[ancestor])
        owner[bid] = object_ids.get(ancestor, 0)
    model.vis.global_.offwidth = max(model.vis.global_.offwidth, args.width)
    model.vis.global_.offheight = max(model.vis.global_.offheight, args.height)
    args.dataset.mkdir(parents=True, exist_ok=False)
    frames = []
    renderer = mujoco.Renderer(model, height=args.height, width=args.width)
    try:
        for index, pose in enumerate(dict.fromkeys(args.poses)):
            data = mujoco.MjData(model)
            for joint, degrees in zip(profile["joints"], poses[pose]):
                data.qpos[model.joint(joint).qposadr[0]] = np.radians(degrees)
            mujoco.mj_forward(model, data)
            renderer.disable_segmentation_rendering()
            renderer.update_scene(data, camera=args.camera)
            rgb = renderer.render().copy()
            renderer.enable_segmentation_rendering()
            renderer.update_scene(data, camera=args.camera)
            seg = renderer.render().copy()
            labels = np.zeros((args.height, args.width), np.int32)
            valid = (seg[..., 1] == mujoco.mjtObj.mjOBJ_GEOM) & (seg[..., 0] >= 0)
            labels[valid] = owner[model.geom_bodyid[seg[..., 0][valid]]]
            frame_id = f"{index:03d}_{pose}"
            folder = args.dataset / frame_id
            folder.mkdir()
            Image.fromarray(rgb).save(folder / "rgb.png")
            np.savez_compressed(folder / "gt.npz", labels=labels, qpos=data.qpos.copy())
            overlay(rgb, np.stack([labels == obj["id"] for obj in objects]),
                    [obj["instance"] for obj in objects]).save(folder / "gt_overlay.png")
            camera_id = model.camera(args.camera).id
            frames.append({"id": frame_id, "pose": pose,
                           "rgb": f"{frame_id}/rgb.png", "gt": f"{frame_id}/gt.npz",
                           "rgb_sha256": digest(folder / "rgb.png"),
                           "gt_sha256": digest(folder / "gt.npz"),
                           "camera_position": data.cam_xpos[camera_id].tolist(),
                           "camera_rotation": data.cam_xmat[camera_id].tolist(),
                           "objects": [dict(obj, visible_pixels=int((labels == obj["id"]).sum()))
                                       for obj in objects]})
            print(f"Captured {frame_id}: {sum(o['visible_pixels'] > 0 for o in frames[-1]['objects'])} visible objects",
                  flush=True)
    finally:
        renderer.close()
    write_json(args.dataset / "manifest.json", {
        "schema": 1, "created": stamp(), "robot": args.robot,
        "scene": str(robot.SCENE), "scene_sha256": digest(robot.SCENE),
        "camera": args.camera, "width": args.width, "height": args.height,
        "mujoco_version": mujoco.__version__, "state": "XML qpos + named arm pose; mj_forward only",
        "ground_truth": "Visible surfaces only; 0 = background; not amodal GT",
        "body_items": mapping, "inventory_snapshot": items, "frames": frames,
    })


def overlay(rgb, masks, labels):
    view = rgb.astype(np.float32).copy()
    colors = np.random.default_rng(7).integers(55, 256, size=(len(masks), 3))
    for mask, color in zip(masks, colors):
        view[mask] = .5 * view[mask] + .5 * color
    image = Image.fromarray(view.astype(np.uint8))
    draw = ImageDraw.Draw(image)
    for mask, label in zip(masks, labels):
        y, x = np.nonzero(mask)
        if len(x):
            draw.text((int(x.min()), int(y.min())), str(label), fill="white", stroke_width=1,
                      stroke_fill="black")
    return image


def sync(torch, device):
    if device == "cuda":
        torch.cuda.synchronize()
    elif device == "mps":
        torch.mps.synchronize()


def measure(torch, device, call):
    sync(torch, device)
    start = time.perf_counter()
    result = call()
    sync(torch, device)
    return result, (time.perf_counter() - start) * 1000


class ClassicalPipeline:
    """Reuse the production flat DINO/CLIP path without any hierarchy or live stream."""

    def __init__(self, name, args, items, device):
        sys.path.insert(0, str(ROOT / "model" / "DINOv3"))
        from group import GroupStream, DinoEmbedder, InstanceGrouper
        from instruction import ClipSelector, Sam2Segmenter, FastSamSegmenter

        self.grouper_type = InstanceGrouper
        self.stream = object.__new__(GroupStream)
        self.stream.args = args
        self.stream.selector = ClipSelector(args.clip_model, device)
        self.stream.embedder = DinoEmbedder(args.dino_size, device)
        self.segmenter = (FastSamSegmenter(args.fastsam_variant, device) if name == "fastsam" else
                          Sam2Segmenter(name.replace("-", "_"), device, args.points_per_side))
        self.texts = {}
        for key, item in items.items():
            center = self.stream.selector.encode_texts(item["prompts"]).mean(0)
            self.texts[key] = center / np.linalg.norm(center)

    def predict(self, rgb, item, torch, device):
        (raw, boxes), segment_ms = measure(torch, device, lambda: self.segmenter(rgb))
        keep = self.stream.selector.keep(raw)
        if not len(keep):
            return {"raw": raw, "masks": raw[:0], "scores": np.empty(0),
                    "groups": np.empty(0, int), "raw_indices": keep,
                    "times": {"segmentation_ms": segment_ms, "dino_clip_ms": 0., "selection_ms": 0.}}
        # Reset tracking per still-image request; grouping and CLIP math are the production functions.
        self.stream.grouper = self.grouper_type(self.stream.args.group_sim)
        self.stream.selector.text = self.texts[item]
        result, feature_ms = measure(torch, device, lambda: self.stream.group(rgb, raw, boxes))
        masks, boxes, features, groups, scores, mask_scores = result
        picked, selection_ms = measure(torch, device, lambda: self.stream.chosen(scores))
        return {"raw": raw, "masks": masks[picked], "scores": scores[picked],
                "groups": groups[picked], "raw_indices": keep[picked],
                "dino_features": features, "candidate_groups": groups,
                "candidate_scores": scores, "mask_clip_scores": mask_scores,
                "times": {"segmentation_ms": segment_ms, "dino_clip_ms": feature_ms,
                          "selection_ms": selection_ms}}


class Sam31Pipeline:
    def __init__(self, args, items, device):
        sys.path.insert(0, str(ROOT))
        from model.sam3.runtime import Sam3Detector

        self.detector = Sam3Detector(args.sam3_checkpoint, device, args.sam3_confidence)
        self.prompts = {key: value["sam3_prompts"] for key, value in items.items()}
        self.checkpoint = str(args.sam3_checkpoint.resolve())

    def predict(self, rgb, item, torch, device):
        # The live detector caches identical images/prompts. Independent latency requests
        # must clear both caches so warmups/repeats measure the full model again.
        self.detector._image_key = self.detector._state = None
        self.detector._predictions.clear()
        result, native_ms = measure(torch, device, lambda: self.detector.detect(rgb, self.prompts[item]))
        raw = np.asarray([mask for prompt in self.prompts[item]
                          for mask in self.detector._predictions[prompt][0]], bool).reshape(-1, *rgb.shape[:2])
        return {"raw": raw, "masks": result.masks, "scores": result.scores,
                "groups": np.full(len(result.masks), -1, int), "prompt_indices": result.prompts,
                "times": {"native_grounding_ms": native_ms}}


def mask_iou(a, b):
    return float(np.count_nonzero(a & b) / max(np.count_nonzero(a | b), 1))


def quality(masks, gt):
    if not len(masks):
        return {"index": -1, "iou": 0., "dice": 0., "precision": 0., "recall": 0.}
    intersections = np.count_nonzero(masks & gt, axis=(1, 2))
    areas = masks.sum((1, 2))
    gt_area = int(gt.sum())
    ious = intersections / np.maximum(areas + gt_area - intersections, 1)
    index = int(ious.argmax())
    intersection, area = int(intersections[index]), int(areas[index])
    return {"index": index if intersection else -1, "iou": float(ious[index]),
            "dice": float(2 * intersection / max(area + gt_area, 1)),
            "precision": float(intersection / max(area, 1)),
            "recall": float(intersection / max(gt_area, 1))}


def match(masks, scores, truths, threshold):
    """Score-ordered, one-to-one instance matching for a single item instruction."""
    found = {}
    for index in np.argsort(-scores, kind="stable"):
        candidates = [(mask_iou(masks[index], gt), j) for j, gt in enumerate(truths) if j not in found]
        if candidates:
            iou, j = max(candidates)
            if iou >= threshold:
                found[j] = int(index)
    return found


def distribution(values):
    values = np.asarray(values, float)
    return {"mean": float(values.mean()), "median": float(np.median(values)),
            "p95": float(np.percentile(values, 95)), "std": float(values.std())}


def write_csv(path, rows):
    keys = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def worker(args):
    """One model per process, to release accelerator memory before the next model."""
    import torch

    output = args.output / args.models[0]
    config = json.loads((args.output / "settings.json").read_text())
    items = config["items"]
    manifest = json.loads((args.dataset / "manifest.json").read_text())
    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    name = args.models[0]
    with torch.inference_mode():
        pipeline, load_ms = measure(torch, device, lambda: (
            Sam31Pipeline(args, items, device) if name == "sam3.1" else ClassicalPipeline(name, args, items, device)))
        objects, requests, timings = [], [], []
        for frame in manifest["frames"]:
            rgb = np.asarray(Image.open(args.dataset / frame["rgb"]).convert("RGB"))
            with np.load(args.dataset / frame["gt"]) as gt_data:
                labels = gt_data["labels"].copy()
            for item in items:
                folder = output / frame["id"] / item
                folder.mkdir(parents=True)
                for _ in range(args.warmup):
                    pipeline.predict(rgb, item, torch, device)
                samples, item_objects, item_requests = [], [], []
                visible = [obj for obj in frame["objects"] if obj["item"] == item
                           and obj["visible_pixels"] >= args.min_visible_pixels]
                truths = [labels == obj["id"] for obj in visible]
                visible_index = {obj["id"]: index for index, obj in enumerate(visible)}
                for step in range(1, args.step + 1):
                    prediction, elapsed = measure(torch, device, lambda: pipeline.predict(rgb, item, torch, device))
                    row = {"model": name, "frame": frame["id"], "item": item, "step": step,
                           "request_ms": elapsed, **prediction["times"]}
                    timings.append(row)
                    samples.append(row)
                    matches = {threshold: match(prediction["masks"], prediction["scores"], truths, threshold)
                               for threshold in (.5, .75)}
                    request = {"model": name, "frame": frame["id"], "item": item, "step": step,
                               "device": device, "gt_visible": len(visible),
                               "raw_masks": len(prediction["raw"]), "selected_masks": len(prediction["masks"]),
                               "tp50": len(matches[.5]), "fp50": len(prediction["masks"]) - len(matches[.5]),
                               "fn50": len(visible) - len(matches[.5]), "tp75": len(matches[.75]),
                               "request_ms_mean": elapsed, "request_ms_median": elapsed,
                               "request_ms_p95": elapsed, "request_ms_std": 0.,
                               **{key + "_mean": value for key, value in prediction["times"].items()}}
                    requests.append(request)
                    item_requests.append(request)
                    step_objects = []
                    for obj in (o for o in frame["objects"] if o["item"] == item):
                        evaluable = obj["id"] in visible_index
                        gt = labels == obj["id"]
                        raw = quality(prediction["raw"], gt) if evaluable else None
                        selected = quality(prediction["masks"], gt) if evaluable else None
                        index = visible_index.get(obj["id"])
                        row = {"model": name, "frame": frame["id"], "item": item, "step": step,
                               "instance": obj["instance"], "visible_pixels": obj["visible_pixels"],
                               "evaluable": evaluable,
                               "has_raw_overlap": raw["iou"] > 0 if raw else None,
                               "has_selected_overlap": selected["iou"] > 0 if selected else None,
                               "detected_iou50": index in matches[.5] if evaluable else None,
                               "detected_iou75": index in matches[.75] if evaluable else None,
                               "matched_mask50": matches[.5].get(index, -1) if evaluable else None,
                               "item_request_ms": elapsed,
                               "item_request_ms_mean": elapsed, "item_request_ms_p95": elapsed}
                        for prefix, metrics in (("raw_best", raw), ("selected_best", selected)):
                            for key in ("index", "iou", "dice", "precision", "recall"):
                                row[f"{prefix}_{key}"] = metrics[key] if metrics else None
                        objects.append(row)
                        item_objects.append(row)
                        step_objects.append(row)
                    write_json(folder / f"step_{step:06d}.json", {
                        "schema": 2, "record_type": "step_result", "experiment": args.output.name,
                        "model": name, "frame": frame["id"], "item": item, "step": step,
                        "device": device, "inventory_context": items[item],
                        "objects": step_objects, "requests": [request], "timings": [samples[-1]]})
                    print(f"{name} / {frame['id']} / {item} / step {step}/{args.step}: "
                          f"{request['tp50']}/{len(visible)} IoU50, {elapsed:.1f} ms/request", flush=True)
                latency = distribution([row["request_ms"] for row in samples])
                # Representative masks/images are the final step; all steps' metrics are JSON.
                np.savez_compressed(folder / "masks.npz", **{key: value for key, value in prediction.items()
                                                           if isinstance(value, np.ndarray)})
                overlay(rgb, prediction["raw"], [f"raw {i}" for i in range(len(prediction["raw"]))]).save(
                    folder / "raw_overlay.png")
                overlay(rgb, prediction["masks"],
                        [f"{item} #{i} {score:.3f}" for i, score in enumerate(prediction["scores"])]).save(
                            folder / "selected_overlay.png")
                for obj in visible:
                    gt = labels == obj["id"]
                    selected = quality(prediction["masks"], gt)
                    # Every panel remains full-frame; crops are never inference inputs.
                    views = [Image.fromarray(rgb), overlay(rgb, gt[None], [obj["instance"] + " GT"])]
                    if selected["index"] >= 0:
                        views.append(overlay(rgb, prediction["masks"][[selected["index"]]],
                                             [f"selected IoU={selected['iou']:.3f}"]))
                    else:
                        views.append(Image.fromarray(rgb))
                    panel = Image.new("RGB", (rgb.shape[1] * 3, rgb.shape[0]))
                    for i, view in enumerate(views):
                        panel.paste(view, (i * rgb.shape[1], 0))
                    panel.save(folder / f"{obj['instance']}.png")
                write_json(folder / "result.json", {
                    "schema": 2, "record_type": "item_result", "experiment": args.output.name,
                    "model": name, "frame": frame["id"], "item": item, "device": device,
                    "checkpoint": getattr(pipeline, "checkpoint", None),
                    "inventory_context": items[item],
                    "settings_file": str(args.output / "settings.json"),
                    "steps": args.step, "representative_step": args.step, "latency_ms": latency,
                    "objects": item_objects, "requests": item_requests, "timings": samples})
        versions = {}
        for package in ("torch", "torchvision", "ultralytics", "numpy", "pillow"):
            try:
                versions[package] = importlib.metadata.version(package)
            except importlib.metadata.PackageNotFoundError:
                pass
        write_json(output / "results.json", {"schema": 2, "record_type": "model_results", "steps": args.step,
                   "experiment": args.output.name, "model": name, "device": device, "load_ms": load_ms,
                   "sam3_checkpoint": getattr(pipeline, "checkpoint", None), "versions": versions,
                   "device_name": torch.cuda.get_device_name() if device == "cuda" else device,
                   "objects": objects, "requests": requests, "timings": timings})


def summarize(output, names):
    objects, requests, timings, models, item_rows = [], [], [], [], []
    for name in names:
        file = output / name / "results.json"
        if not file.exists():
            continue
        result = json.loads(file.read_text())
        objects.extend(result["objects"])
        requests.extend(result["requests"])
        timings.extend(result["timings"])
        for item in dict.fromkeys(row["item"] for row in result["requests"]):
            reqs = [row for row in result["requests"] if row["item"] == item]
            rows = [row for row in result["objects"] if row["item"] == item and row["evaluable"]]
            item_rows.append(aggregate(name, rows, reqs, item=item))
        models.append(aggregate(name, [row for row in result["objects"] if row["evaluable"]], result["requests"],
                                device=result["device"], load_ms=result["load_ms"]))
    for filename, rows in (("objects.csv", objects), ("items.csv", item_rows), ("models.csv", models),
                           ("requests.csv", requests), ("timings.csv", timings)):
        write_csv(output / filename, rows)
    errors = json.loads((output / "errors.json").read_text())
    parts = ["<!doctype html><meta charset='utf-8'><title>Full-scene segmentation benchmark</title>",
             "<style>body{font:15px sans-serif;margin:28px}table{border-collapse:collapse}"
             "td,th{border:1px solid #ccc;padding:7px}img{max-width:100%}details{margin:12px 0}</style>",
             "<h1>Full-scene inventory segmentation</h1>",
             "<p>상위 범주·ROI 없이 동일한 전체 scene을 평가합니다. SAM2/FastSAM: DINOv3 그룹 + CLIP instruction. "
             "SAM3.1 multiplex: inventory의 품목 텍스트. 품목별 요청은 독립적이며 동일 마스크를 서로 다른 품목이 선택할 수 있습니다.</p>",
             "<p>IoU50/75: 보이는 정답 인스턴스와 일대일 매칭. mean IoU/Dice: 선택 마스크 중 정답별 최고 값, "
             "미검출 0 포함. raw IoU는 분할 후보 자체를 진단하는 정답 기반 최고값입니다. "
             "완전 가림/화면 밖 물체는 평가에서 제외합니다. 지표는 모든 step의 결과를 합산하며, "
             "비교 이미지는 마지막 step의 대표 결과입니다.</p>",
             "<p>request_ms: 한 품목 instruction에 대한 전체 scene 분할부터 최종 마스크 선택까지. "
             "초기화·텍스트 임베딩 준비·warmup 제외. 같은 품목의 여러 인스턴스는 요청 시간을 공유합니다. "
             "SAM3.1의 native_grounding_ms는 캐시 없이 image encoder·품목 프롬프트·운영 NMS를 포함합니다.</p>"]
    if errors:
        parts.append("<h2>Failed models (excluded from scores)</h2><pre>" + html.escape(json.dumps(errors, indent=2)) + "</pre>")
    for title, rows in (("Models", models), ("Items", item_rows), ("Objects", objects)):
        parts.append(f"<h2>{title}</h2>" + html_table(rows))
    shown = set()
    for req in requests:
        name, frame, item = req["model"], req["frame"], req["item"]
        if (name, frame, item) in shown:
            continue
        shown.add((name, frame, item))
        link = f"{name}/{frame}/{item}/selected_overlay.png"
        parts.append(f"<details><summary>{html.escape(name + ' / ' + frame + ' / ' + item)}</summary>"
                     f"<a href='{link}'>selected overlay</a><img loading='lazy' src='{link}'></details>")
    (output / "report.html").write_text("\n".join(parts))
    print(f"Results: {output / 'report.html'}", flush=True)


def aggregate(name, rows, requests, **extra):
    tp, fp, fn = (sum(req[key] for req in requests) for key in ("tp50", "fp50", "fn50"))
    return {"model": name, **extra, "gt_visible": len(rows),
            "unique_visible_instances": len({(row["frame"], row["instance"]) for row in rows}), "detected50": tp,
            "recall50": tp / (tp + fn) if tp + fn else None,
            "precision50": tp / (tp + fp) if tp + fp else None,
            "recall75": sum(req["tp75"] for req in requests) / len(rows) if rows else None,
            "mean_raw_best_iou": float(np.mean([row["raw_best_iou"] for row in rows])) if rows else None,
            "mean_selected_best_iou": float(np.mean([row["selected_best_iou"] for row in rows])) if rows else None,
            "mean_selected_best_dice": float(np.mean([row["selected_best_dice"] for row in rows])) if rows else None,
            "mean_item_request_ms": float(np.mean([req["request_ms_mean"] for req in requests])),
            "independent_requests": len(requests)}


def html_table(rows):
    if not rows:
        return "<p>No results</p>"
    keys = list(dict.fromkeys(key for row in rows for key in row))
    def cell(value):
        return html.escape(f"{value:.4f}" if isinstance(value, float) else str(value) if value is not None else "N/A")
    return ("<div style='overflow:auto'><table><tr>" + "".join(f"<th>{html.escape(k)}</th>" for k in keys) +
            "</tr>" + "".join("<tr>" + "".join(f"<td>{cell(row.get(k))}</td>" for k in keys) +
                               "</tr>" for row in rows) + "</table></div>")


def run(args):
    manifest = json.loads((args.dataset / "manifest.json").read_text())
    items = inventory(args.inventory_file)
    for frame in manifest["frames"]:
        for key in ("rgb", "gt"):
            if digest(args.dataset / frame[key]) != frame[key + "_sha256"]:
                raise ValueError(f"Dataset changed since capture: {frame[key]}")
        missing = {obj["item"] for obj in frame["objects"]} - set(items)
        if missing:
            raise ValueError(f"GT inventory items missing from inventory.json: {missing}")
    if not manifest["frames"]:
        raise ValueError("Dataset has no frames")
    args.output.mkdir(parents=True, exist_ok=False)
    settings = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}
    settings.update(created=stamp(), items=items, inventory_sha256=digest(args.inventory_file),
                    manifest_sha256=digest(args.dataset / "manifest.json"),
                    source_sha256=digest(Path(__file__)),
                    timing_unit="independent full-scene item request; shared by same-item instances",
                    categories_used=False, roi_used=False)
    settings["production_source_sha256"] = {
        name: digest(ROOT / name) for name in (
            "model/CLIP/instruction.py", "model/DINOv3/group.py", "model/sam2/eval.py",
            "model/sam3/runtime.py",
            "model/sam3/sam3/model_builder.py", "model/sam3/sam3/model/sam3_image_processor.py")}
    settings["checkpoint_files"] = {}
    for path in (ROOT / "model/sam2/checkpoints/sam2.1_hiera_tiny.pt",
                 ROOT / "model/sam2/checkpoints/sam2.1_hiera_small.pt",
                 ROOT / f"model/fastsam/checkpoints/{args.fastsam_variant}.pt",
                 ROOT / "model/DINOv3/checkpoints/dinov3_vits16_pretrain_lvd1689m-08c60483.pth",
                 args.sam3_checkpoint):
        settings["checkpoint_files"][str(path)] = (
            {"bytes": path.stat().st_size, "mtime_ns": path.stat().st_mtime_ns} if path.is_file() else None)
    write_json(args.output / "settings.json", settings)
    errors = {}
    for name in dict.fromkeys(args.models):
        folder = args.output / name
        folder.mkdir()
        command = [sys.executable, str(Path(__file__).resolve()), "_worker", "--dataset", str(args.dataset),
                   "--output", str(args.output), "--models", name]
        # Each worker receives the same immutable settings, not a reread of the live inventory.
        for key in ("device", "clip_model", "dino_size", "group_sim", "min_score", "margin",
                    "points_per_side", "fastsam_variant", "sam3_checkpoint", "sam3_confidence",
                    "warmup", "step", "min_visible_pixels"):
            command.extend(["--" + key.replace("_", "-"), str(getattr(args, key))])
        print(f"Starting {name} (log: {folder / 'worker.log'})", flush=True)
        with (folder / "worker.log").open("w") as log:
            process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                       text=True, bufsize=1, cwd=ROOT)
            try:
                for line in process.stdout:
                    print(line, end="", flush=True)
                    log.write(line)
                    log.flush()
                status = process.wait()
            except BaseException:
                process.terminate()
                process.wait()
                raise
        if status:
            errors[name] = {"exit_code": status, "log": f"{name}/worker.log"}
    write_json(args.output / "errors.json", errors)
    summarize(args.output, args.models)
    return 1 if errors else 0


def parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("command", choices=("capture", "run", "all", "_worker"))
    p.add_argument("--dataset", type=Path, default=HERE / "data" / "m0609_scan")
    p.add_argument("--output", type=Path, default=HERE / "results" / datetime.now(
        ZoneInfo("Asia/Seoul")).strftime("%Y%m%d_%H%M%S_%f"))
    p.add_argument("--inventory-file", type=Path, default=ROOT / "configs" / "inventory.json")
    p.add_argument("--robot", choices=sorted(path.name for path in (ROOT / "configs").iterdir()
                                           if (path / "robot.json").is_file()), default="m0609")
    p.add_argument("--poses", nargs="+", default=["scan_pose"])
    p.add_argument("--camera", default="wrist_color")
    p.add_argument("--width", type=int, default=640)
    p.add_argument("--height", type=int, default=480)
    p.add_argument("--body-items", type=Path, help="Optional JSON: scene body kind -> inventory key")
    p.add_argument("--models", nargs="+", choices=MODELS, default=list(MODELS))
    p.add_argument("--device", choices=("auto", "cpu", "mps", "cuda"), default="auto")
    p.add_argument("--clip-model", default="ViT-B/32")
    p.add_argument("--dino-size", type=int, default=224)
    p.add_argument("--group-sim", type=float, default=.78)
    p.add_argument("--min-score", type=float, default=.25)
    p.add_argument("--margin", type=float, default=0.)
    p.add_argument("--points-per-side", type=int, default=32)
    p.add_argument("--fastsam-variant", choices=("FastSAM-s", "FastSAM-x"), default="FastSAM-s")
    p.add_argument("--sam3-checkpoint", type=Path, default=ROOT / "model/sam3/checkpoints/sam3.1_multiplex.pt")
    p.add_argument("--sam3-confidence", type=float, default=.5)
    p.add_argument("--warmup", type=int, default=1)
    p.add_argument("--step", type=int, default=10,
                   help="Measured full-scene detection/evaluation steps per item (warmups excluded).")
    p.add_argument("--min-visible-pixels", type=int, default=1)
    return p


def main():
    p = parser()
    args = p.parse_args()
    for key in ("dataset", "output", "inventory_file", "sam3_checkpoint", "body_items"):
        value = getattr(args, key)
        if value is not None:
            setattr(args, key, value.resolve())
    if min(args.width, args.height, args.points_per_side, args.dino_size, args.step, args.min_visible_pixels) < 1:
        p.error("Image sizes, sampling, step and min-visible-pixels must be positive")
    if args.warmup < 0 or args.margin < 0:
        p.error("warmup and margin must be nonnegative")
    if args.dino_size % 16:
        p.error("dino-size must be divisible by 16")
    for key in ("group_sim", "min_score", "sam3_confidence"):
        if not 0 <= getattr(args, key) <= 1:
            p.error(key.replace("_", "-") + " must be in [0,1]")
    if args.command in ("capture", "all"):
        capture(args)
    if args.command in ("run", "all"):
        return run(args)
    if args.command == "_worker":
        worker(args)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception:
        traceback.print_exc()
        raise SystemExit(1)
