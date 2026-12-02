"""Small synthetic benchmark checks. No renderer, model loading or inference is used."""

import importlib.util
import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import xml.etree.ElementTree as ET

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.dont_write_bytecode = True
spec = importlib.util.spec_from_file_location("segmentation_benchmark", ROOT / "benchmark/segmentation.py")
bench = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bench)
graph_spec = importlib.util.spec_from_file_location("benchmark_graphs", ROOT / "benchmark/draw_graph.py")
graphs = importlib.util.module_from_spec(graph_spec)
graph_spec.loader.exec_module(graphs)


class BenchmarkChecks(unittest.TestCase):
    def test_sam31_defaults_and_uncached_requests(self):
        import torch

        args = bench.parser().parse_args(["run"])
        self.assertIn("sam3.1", args.models)
        self.assertNotIn("sam3", args.models)
        self.assertEqual(args.sam3_checkpoint.name, "sam3.1_multiplex.pt")
        self.assertTrue(args.sam3_checkpoint.is_file())
        self.assertFalse(hasattr(args, "download_sam3"))
        calls = []

        class FakeDetector:
            def __init__(self, checkpoint, device, confidence):
                self._image_key, self._state = "old image", "old state"
                self._predictions = {"old prompt": None}

            def detect(inner, rgb, prompts):
                self.assertIsNone(inner._image_key)
                self.assertIsNone(inner._state)
                self.assertEqual(inner._predictions, {})
                calls.append(list(prompts))
                mask = np.zeros((1, *rgb.shape[:2]), bool)
                mask[:, :2, :2] = True
                for prompt in prompts:
                    inner._predictions[prompt] = (mask, np.zeros((1, 4)), np.array([.9]))
                inner._image_key, inner._state = "new image", "new state"
                return SimpleNamespace(masks=mask, scores=np.array([.9]), prompts=np.array([0]))

        with patch.dict(sys.modules, {"model.sam3.runtime": SimpleNamespace(Sam3Detector=FakeDetector)}):
            pipeline = bench.Sam31Pipeline(args, {"coke": {"sam3_prompts": ["can", "coke"]}}, "cpu")
        for _ in range(2):
            prediction = pipeline.predict(np.zeros((8, 8, 3), np.uint8), "coke", torch, "cpu")
            self.assertEqual(len(prediction["raw"]), 2)
            self.assertEqual(len(prediction["masks"]), 1)
            self.assertIn("native_grounding_ms", prediction["times"])
        self.assertEqual(len(calls), 2)

    def test_inventory_and_scene_mapping(self):
        items = bench.inventory(ROOT / "configs/inventory.json")
        self.assertEqual(len(items), 8)
        self.assertTrue(all(set(item) == {"prompts", "sam3_prompts"} for item in items.values()))
        scene = ET.parse(ROOT / "assets/scene/scene.mjcf")
        bodies = [body for body in scene.iter("body") if body.find("freejoint") is not None]
        counts = dict.fromkeys(items, 0)
        for body in bodies:
            kind = bench.re.sub(r"_\d+$", "", body.attrib["name"])
            counts[bench.BODY_ITEMS.get(kind, kind)] += 1
        self.assertEqual(list(counts.values()), [2] * 8)

    def test_empty_fragment_and_exact_masks(self):
        gt = np.zeros((4, 4), bool)
        gt[:2, :2] = True
        empty = np.empty((0, 4, 4), bool)
        self.assertEqual(bench.quality(empty, gt)["iou"], 0.)
        self.assertEqual(bench.quality(gt[None], gt)["dice"], 1.)
        fragment = gt.copy()
        fragment[1] = False
        result = bench.quality(fragment[None], gt)
        self.assertEqual(result["iou"], .5)
        self.assertEqual(result["precision"], 1.)
        self.assertEqual(result["recall"], .5)

    def test_merged_mask_cannot_detect_two_instances(self):
        left = np.zeros((2, 4), bool)
        left[:, :2] = True
        right = ~left
        masks = (left | right)[None]
        self.assertEqual(len(bench.match(masks, np.array([.9]), [left, right], .5)), 1)
        self.assertEqual(len(bench.match(masks, np.array([.9]), [left, right], .75)), 0)
        self.assertEqual(bench.quality(masks, left)["iou"], .5)

    def test_production_group_and_clip_selection(self):
        import torch

        sys.path.insert(0, str(ROOT / "model/DINOv3"))
        from group import GroupStream, InstanceGrouper

        pipeline = object.__new__(bench.ClassicalPipeline)
        pipeline.grouper_type = InstanceGrouper
        pipeline.stream = object.__new__(GroupStream)
        pipeline.stream.args = SimpleNamespace(group_sim=.78, min_score=.25, margin=0.)
        masks = np.zeros((3, 8, 8), bool)
        masks[0, :2, :2] = True
        masks[1, :2, 3:5] = True
        masks[2, 4:6, :2] = True
        boxes = np.array([[0, 0, 2, 2], [3, 0, 5, 2], [0, 4, 2, 6]], float)
        pipeline.segmenter = lambda rgb: (masks, boxes)
        pipeline.stream.selector = SimpleNamespace(
            keep=lambda m: np.arange(len(m)),
            embed=lambda rgb, m, b: np.array([[1., 0.], [.8, .6], [.6, .8]]))
        pipeline.stream.embedder = lambda rgb, m, b: np.array([[1., 0.], [1., 0.], [0., 1.]])
        pipeline.texts = {"coke": np.array([1., 0.])}
        result = pipeline.predict(np.zeros((8, 8, 3), np.uint8), "coke", torch, "cpu")
        np.testing.assert_array_equal(result["raw_indices"], [0, 1])
        np.testing.assert_array_equal(result["masks"], masks[:2])
        np.testing.assert_allclose(result["scores"], [.9 / np.sqrt(.9 ** 2 + .3 ** 2)] * 2)
        self.assertEqual(result["groups"][0], result["groups"][1])

    def test_worker_outputs_with_missing_and_hidden_objects(self):
        """Exercise saving, aggregation, latency rows and zero selections using synthetic predictions."""
        with tempfile.TemporaryDirectory(dir=ROOT / "Agent_util", prefix="benchmark_check_") as tmp:
            base = Path(tmp)
            data, output = base / "data", base / "results"
            data.mkdir()
            (output / "fastsam").mkdir(parents=True)
            rgb = np.zeros((8, 8, 3), np.uint8)
            labels = np.zeros((8, 8), np.int32)
            labels[:2, :2] = 1
            labels[:2, 4:6] = 2
            Image.fromarray(rgb).save(data / "rgb.png")
            np.savez_compressed(data / "gt.npz", labels=labels)
            frame_objects = [{"id": i, "instance": f"coca_cola_{i}", "item": "coke",
                              "visible_pixels": int((labels == i).sum())} for i in (1, 2, 3)]
            bench.write_json(data / "manifest.json", {"frames": [{"id": "scan", "rgb": "rgb.png",
                               "gt": "gt.npz", "objects": frame_objects}]})
            bench.write_json(output / "settings.json", {"items": {"coke": {"prompts": ["can"]}}})
            args = SimpleNamespace(dataset=data, output=output, models=["fastsam"], device="cpu",
                                   warmup=0, step=2, min_visible_pixels=1)
            class FakePipeline:
                def __init__(self, *args):
                    self.calls = 0

                def predict(self, *args):
                    self.calls += 1
                    selected = (np.empty((0, 8, 8), bool) if self.calls == 1 else
                                np.stack([labels == 1, labels == 2]))
                    return {"raw": (labels > 0)[None], "masks": selected,
                            "scores": np.ones(len(selected)), "groups": np.arange(len(selected)),
                            "times": {"segmentation_ms": 1., "dino_clip_ms": 2., "selection_ms": 0.}}

            with patch.object(bench, "ClassicalPipeline", FakePipeline):
                bench.worker(args)
            result = json.loads((output / "fastsam/results.json").read_text())
            self.assertEqual(result["requests"][0]["fn50"], 2)
            self.assertEqual(len(result["timings"]), 2)
            self.assertEqual(len(result["requests"]), 2)
            self.assertEqual(len(result["objects"]), 6)
            self.assertTrue(result["objects"][3]["detected_iou50"])
            self.assertEqual(result["objects"][3]["step"], 2)
            self.assertEqual(result["objects"][0]["raw_best_iou"], .5)
            self.assertFalse(result["objects"][0]["detected_iou50"])
            self.assertIsNone(result["objects"][2]["selected_best_iou"])
            self.assertFalse(result["objects"][2]["evaluable"])
            self.assertGreater(result["requests"][0]["request_ms_mean"], 0.)
            with np.load(output / "fastsam/scan/coke/masks.npz") as saved:
                self.assertEqual(saved["masks"].shape, (2, 8, 8))
            item_json = output / "fastsam/scan/coke/result.json"
            leaf = json.loads(item_json.read_text())
            self.assertEqual(leaf["record_type"], "item_result")
            self.assertEqual(len(leaf["objects"]), 6)
            self.assertEqual(len(leaf["timings"]), 2)
            bench.write_json(output / "errors.json", {"sam3.1": {"exit_code": 1, "log": "sam3.1/worker.log"}})
            bench.summarize(output, ["fastsam", "sam3.1"])
            self.assertIn("Failed models", (output / "report.html").read_text())
            self.assertIn("raw_best_iou", (output / "objects.csv").read_text())
            self.assertTrue((output / "items.csv").is_file())
            # Read both granular and aggregate JSON, and overlapping input directories, once.
            records = graphs.load_records([output, output / "fastsam/results.json"])
            self.assertEqual(len(records), 2)
            self.assertTrue(all(Path(row["source"]).name.startswith("step_") for row in records))
            summary = graphs.aggregate(records)
            self.assertEqual(summary["visible_objects"], 4)
            self.assertEqual(summary["unique_visible_instances"], 2)
            self.assertEqual(summary["requests"], 2)
            self.assertEqual(summary["recall50"], .5)
            self.assertEqual(summary["selected_iou"], .5)
            self.assertEqual(summary["request_ms"], np.mean([r["request_ms_mean"] for r in result["requests"]]))
            with patch.dict(os.environ, {"MPLCONFIGDIR": str(base / "mplconfig")}):
                figures = graphs.draw(records, output / "graphs", dpi=50)
            self.assertEqual(len(figures), 6)
            self.assertTrue(all(Path(path).stat().st_size > 0 for path in figures))
            graph_data = json.loads((output / "graphs/graph_data.json").read_text())
            self.assertEqual(graph_data["independent_requests"], 2)
            item_json.unlink()
            (output / "fastsam/results.json").unlink()
            self.assertEqual(len(graphs.load_records([output])), 2)

    def test_graphs_keep_experiments_separate(self):
        with tempfile.TemporaryDirectory(dir=ROOT / "Agent_util", prefix="graph_check_") as tmp:
            base = Path(tmp)
            for experiment in ("first", "second"):
                path = base / experiment / "fastsam"
                path.mkdir(parents=True)
                bench.write_json(path / "results.json", {
                    "model": "fastsam", "device": "cpu", "objects": [],
                    "requests": [{"frame": "scan", "item": "coke", "tp50": 0, "tp75": 0, "fp50": 0,
                                  "request_ms_mean": 10.}],
                    "timings": [{"frame": "scan", "item": "coke", "request_ms": 10.}]})
            records = graphs.load_records([base])
            self.assertEqual(len(records), 2)
            series, labels, _, _, _ = graphs.prepare(records)
            self.assertEqual(len(series), 2)
            self.assertEqual(len(set(labels.values())), 2)


if __name__ == "__main__":
    unittest.main()
