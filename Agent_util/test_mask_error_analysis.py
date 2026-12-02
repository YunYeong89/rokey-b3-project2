"""GT overlap diagnostics on synthetic masks; never loads model weights or runs inference."""
import importlib.util
import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.dont_write_bytecode = True


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, ROOT / path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


bench = load('error_benchmark', 'benchmark/segmentation.py')
graphs = load('error_graphs', 'benchmark/draw_graph.py')


class ErrorAnalysisChecks(unittest.TestCase):
    def setUp(self):
        self.labels = np.zeros((12, 18), np.int32)
        self.labels[:6, :6] = 1
        self.labels[:6, 6:12] = 2
        self.labels[6:, :6] = 3
        self.objects = [dict(id=i, item='sprite' if i == 3 else 'coke', instance=f'object_{i}',
                             visible_pixels=36) for i in (1, 2, 3)]
        exact, other = self.labels == 1, self.labels == 3
        bg = np.zeros_like(exact)
        bg[6:, 12:] = True
        partial = self.labels == 2
        partial[2:] = False
        masks = np.stack([exact, exact, other, bg, partial, (self.labels == 1) | (self.labels == 2)])
        self.prediction = dict(raw=masks, masks=masks, scores=np.arange(6, 0, -1, dtype=float),
                               groups=np.arange(6))

    def test_fp_attribution_merge_and_pixel_unions(self):
        result = bench.analyze_mask_errors(self.prediction, self.labels, self.objects, 'coke')
        summary = result['summary']
        self.assertEqual([row['status'] for row in result['masks']],
                         ['true_positive', 'duplicate', 'wrong_item', 'background', 'localization', 'true_positive'])
        self.assertEqual(summary['error_fp50'], 4)
        self.assertEqual(summary['error_merged'], 1)
        self.assertEqual(summary['error_pixel_tp'], 72)
        self.assertEqual(summary['error_pixel_wrong_item'], 36)
        self.assertEqual(summary['error_pixel_background'], 36)
        self.assertEqual(summary['error_pixel_fn'], 0)
        self.assertEqual(result['masks'][2]['best_any_item'], 'sprite')
        self.assertEqual(result['masks'][2]['best_any_iou'], 1.)
        self.assertEqual(result['masks'][5]['best_target_precision'], .5)
        self.assertEqual(result['masks'][5]['best_target_coverage'], 1.)
        pooled = bench.error_summary([summary])
        self.assertAlmostEqual(pooled['error_false_discovery_rate'], 4 / 6)
        self.assertEqual(pooled['error_pixel_precision'], .5)
        self.assertEqual(pooled['error_pixel_recall'], 1.)
        self.assertEqual(pooled['error_pixel_wrong_item_fraction'], .25)
        self.assertEqual(pooled['error_pixel_background_fraction'], .25)
        self.assertAlmostEqual(pooled['error_pixel_f1'], 2 / 3)
        json.dumps(result, allow_nan=False)

    def test_fragments_and_proposal_vs_selection_misses(self):
        pieces = []
        for y in (0, 2, 4):
            piece = np.zeros_like(self.labels, bool)
            piece[y:y + 2, :6] = True
            pieces.append(piece)
        prediction = dict(raw=(self.labels == 1)[None], masks=np.stack(pieces), scores=np.ones(3))
        result = bench.analyze_mask_errors(prediction, self.labels, self.objects, 'coke')
        objects = {row['instance']: row for row in result['objects']}
        self.assertEqual(objects['object_1']['diagnostic_reason'], 'selection_miss')
        self.assertTrue(objects['object_1']['fragmented'])
        self.assertEqual(objects['object_1']['pieces_union_iou'], 1.)
        self.assertEqual(objects['object_2']['diagnostic_reason'], 'proposal_miss')
        self.assertEqual(result['summary']['error_fragmented_instances'], 1)

    def test_empty_masks_and_count_weighted_rates(self):
        empty = dict(raw=np.empty((0, 12, 18), bool), masks=np.empty((0, 12, 18), bool), scores=np.empty(0))
        result = bench.analyze_mask_errors(empty, self.labels, self.objects, 'coke')
        summary = bench.error_summary([result['summary']])
        self.assertIsNone(summary['error_false_discovery_rate'])
        self.assertIsNone(summary['error_pixel_precision'])
        self.assertEqual(summary['error_missed_instances'], 2)
        self.assertEqual(summary['error_pixel_recall'], 0.)
        full = bench.analyze_mask_errors(self.prediction, self.labels, self.objects, 'coke')['summary']
        one = dict(raw=(self.labels == 1)[None], masks=(self.labels == 1)[None], scores=np.ones(1))
        single = bench.analyze_mask_errors(one, self.labels, self.objects, 'coke')['summary']
        pooled = bench.error_summary([full, single])
        self.assertAlmostEqual(pooled['error_false_discovery_rate'], 4 / 7)

    def test_worker_json_csv_evidence_and_error_plot(self):
        with tempfile.TemporaryDirectory(dir=ROOT / 'Agent_util', prefix='error_check_') as tmp:
            base = Path(tmp)
            data, output = base / 'data', base / 'result'
            data.mkdir()
            (output / 'fastsam').mkdir(parents=True)
            Image.fromarray(np.full((12, 18, 3), 100, np.uint8)).save(data / 'rgb.png')
            np.savez_compressed(data / 'gt.npz', labels=self.labels)
            bench.write_json(data / 'manifest.json', dict(frames=[dict(id='scan', rgb='rgb.png', gt='gt.npz',
                                                                     objects=self.objects)]))
            bench.write_json(output / 'settings.json', dict(items={'coke': dict(prompts=['can'], sam3_prompts=['can'])}))
            prediction = dict(self.prediction, times=dict(segmentation_ms=0.))
            class FakePipeline:
                def __init__(self, *args):
                    pass

                def predict(self, *args):
                    return prediction

            args = SimpleNamespace(output=output, dataset=data, models=['fastsam'], device='cpu', warmup=0,
                                   step=1, min_visible_pixels=1, analyze_errors=True, error_overlap=.1,
                                   save_error_images=True)
            with patch.object(bench, 'ClassicalPipeline', FakePipeline):
                bench.worker(args)
            bench.write_json(output / 'errors.json', {})
            bench.summarize(output, ['fastsam'])
            result = json.loads((output / 'error_analysis.json').read_text())
            self.assertEqual(result['summary']['error_fp50'], 4)
            self.assertEqual(len(result['masks']), 6)
            self.assertIn('wrong_item', (output / 'mask_errors.csv').read_text())
            folder = output / 'fastsam/scan/coke'
            evidence = list((folder / 'errors/step_000001').glob('*.png'))
            self.assertEqual(len(evidence), 5)
            with Image.open(evidence[0]) as image:
                self.assertEqual(image.size, (54, 12))
            step = json.loads((folder / 'step_000001.json').read_text())
            self.assertEqual(step['error_analysis']['criteria']['iou_threshold'], .5)
            records = graphs.load_records([output])
            self.assertEqual(len(records), 1)
            with patch.dict(os.environ, {'MPLCONFIGDIR': str(base / 'mplconfig')}):
                figures = graphs.draw(records, output / 'graphs', dpi=40)
            self.assertEqual(len(figures), 7)
            self.assertTrue((output / 'graphs/error_analysis.png').is_file())
            self.assertEqual(graphs.aggregate(records)['error_pixel_precision'], .5)


if __name__ == '__main__':
    unittest.main()
