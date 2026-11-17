import csv
import tempfile
import unittest
from pathlib import Path
import numpy as np
from thermal import PCADetector, classification_metrics, generate_dataset, load_dataset, analyze


class DetectorTests(unittest.TestCase):
    def test_reconstruct_known_rank_one_plane(self):
        x=np.array([[i,2*i,3*i] for i in range(8)],dtype=float)
        model=PCADetector(1).fit(x)
        np.testing.assert_allclose(model.reconstruct(x),x,atol=1e-10)
        self.assertGreater(model.score(np.array([[0.,5.,0.]]))[0],1)

    def test_auc_ties_and_confusion(self):
        m=classification_metrics([0,0,1,1],[0.,1.,1.,2.],.5)
        self.assertEqual((m['tp'],m['fp'],m['tn'],m['fn']),(2,1,1,0))
        self.assertAlmostEqual(m['auroc'],.875)
        self.assertAlmostEqual(m['f1'],.8)

    def test_single_class_auc_is_undefined(self):
        self.assertIsNone(classification_metrics([0,0],[.1,.2],.15)['auroc'])

    def test_invalid_model_rank(self):
        with self.assertRaises(ValueError): PCADetector(3).fit(np.eye(3))

    def test_group_split_and_demo_anomalies(self):
        with tempfile.TemporaryDirectory() as d:
            manifest=generate_dataset(Path(d))
            frames=load_dataset(manifest)
            model,metrics,_,_,_=analyze(frames)
            self.assertEqual(metrics['counts'],{'train':60,'calibration':30,'test':80})
            # Deterministic injected local hotspots should produce higher residuals.
            self.assertGreater(metrics['pca']['auroc'],.95)
            self.assertGreater(metrics['pca']['recall'],.9)
            with manifest.open(encoding='utf-8') as source:
                rows=list(csv.DictReader(source))
            rows[-1]['run_id']=rows[0]['run_id']
            with manifest.open('w',newline='') as f:
                w=csv.DictWriter(f,fieldnames=['file','split','label','run_id']);w.writeheader();w.writerows(rows)
            with self.assertRaisesRegex(ValueError,'leakage'): load_dataset(manifest)

    def test_nonfinite_rejected(self):
        with self.assertRaises(ValueError): PCADetector(1).fit(np.array([[1,2],[3,np.nan]]))

    def test_fractional_labels_rejected_before_cast(self):
        with self.assertRaises(ValueError): classification_metrics([.5,1.9],[.1,.9],.5)

    def test_missing_manifest_value_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            manifest=Path(d)/'manifest.csv'
            manifest.write_text('file,split,label,run_id\na.csv,train,0\n',encoding='utf-8')
            with self.assertRaisesRegex(ValueError,'Missing required'): load_dataset(manifest)


if __name__ == '__main__': unittest.main()
