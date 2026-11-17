"""Normal-only PCA reconstruction of temperature matrices; no safety claims."""
from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
import numpy as np


@dataclass
class Frame:
    name: str
    split: str
    label: int
    run_id: str
    values: np.ndarray


def synthetic_frame(rng: np.random.Generator, anomaly: bool, size: int = 24) -> np.ndarray:
    """Illustrative temperatures in deg C, not a calibrated welding model."""
    y, x = np.mgrid[-1:1:complex(size), -1:1:complex(size)]
    cx, cy = rng.normal(0, .035, 2)
    sigma = rng.uniform(.21, .25)
    surface = rng.normal(27, .35) + rng.uniform(29, 35) * np.exp(-((x-cx)**2+(y-cy)**2)/(2*sigma**2))
    surface += rng.normal(0, .11, (size, size)) + rng.uniform(-.5, .5)*x
    if anomaly:
        angle = rng.uniform(0, 2*np.pi)
        radius = rng.uniform(.37, .69)
        ax, ay = radius*np.cos(angle), radius*np.sin(angle)
        surface += rng.uniform(10, 21) * np.exp(-((x-ax)**2+(y-ay)**2)/(2*.10**2))
    return surface


def generate_dataset(directory: Path, seed: int = 20261026) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    records = []
    # Independent generator streams; no transformed copy crosses a split.
    for split, count, offset in [('train', 60, 0), ('calibration', 30, 1000), ('test', 80, 2000)]:
        rng = np.random.default_rng(seed+offset)
        for i in range(count):
            label = int(split == 'test' and i >= count//2)
            name = f'{split}_{i:03d}.csv'
            np.savetxt(directory/name, synthetic_frame(rng, bool(label)), delimiter=',', fmt='%.5f')
            records.append([name, split, label, f'{split}-independent-{i:03d}'])
    with (directory/'manifest.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(['file', 'split', 'label', 'run_id'])
        writer.writerows(records)
    return directory/'manifest.csv'


def load_dataset(manifest: Path) -> list[Frame]:
    with manifest.open(encoding='utf-8-sig', newline='') as f:
        reader = csv.DictReader(f)
        if not {'file','split','label','run_id'} <= set(reader.fieldnames or []):
            raise ValueError('manifest needs file,split,label,run_id columns')
        rows = list(reader)
    frames, files, group_splits = [], set(), {}
    shape = None
    for line_number, row in enumerate(rows, start=2):
        if any(not isinstance(row.get(key), str) or not row[key].strip()
               for key in ('file','split','label','run_id')):
            raise ValueError(f'Missing required manifest value at line {line_number}')
        split = row['split']
        if split not in {'train','calibration','test'}:
            raise ValueError(f'Unknown split: {split}')
        label = int(row['label'])
        if label not in (0,1) or (split != 'test' and label != 0):
            raise ValueError('Only labels 0/1; training and calibration must be normal (0)')
        run = row['run_id'].strip()
        if not run:
            raise ValueError('run_id cannot be empty')
        if run in group_splits and group_splits[run] != split:
            raise ValueError(f'Run leakage across splits: {run}')
        group_splits[run] = split
        path = (manifest.parent/row['file']).resolve()
        if path in files:
            raise ValueError(f'Duplicate frame path: {row["file"]}')
        files.add(path)
        values = np.loadtxt(path, delimiter=',')
        if values.ndim != 2 or min(values.shape) < 2 or not np.isfinite(values).all():
            raise ValueError(f'Invalid finite 2D temperature matrix: {path.name}')
        if shape is None:
            shape = values.shape
        if values.shape != shape:
            raise ValueError('All frames must have identical dimensions')
        frames.append(Frame(row['file'], split, label, run, values))
    if any(not any(f.split == s for f in frames) for s in ('train','calibration','test')):
        raise ValueError('All three splits are required')
    return frames


class PCADetector:
    def __init__(self, components: int = 5):
        self.components = components
        self.mean = None
        self.basis = None

    def fit(self, values: np.ndarray) -> 'PCADetector':
        x = np.asarray(values, dtype=float)
        if x.ndim != 2 or not np.isfinite(x).all():
            raise ValueError('Training input must be a finite samples-by-pixels matrix')
        if not 1 <= self.components < min(x.shape):
            raise ValueError('components must be >=1 and below both sample count and pixel count')
        self.mean = x.mean(axis=0)
        _, _, vt = np.linalg.svd(x-self.mean, full_matrices=False)
        self.basis = vt[:self.components]
        return self

    def reconstruct(self, values: np.ndarray) -> np.ndarray:
        if self.mean is None or self.basis is None:
            raise ValueError('Model is not fitted')
        x = np.asarray(values, dtype=float)
        if x.ndim != 2 or x.shape[1] != len(self.mean) or not np.isfinite(x).all():
            raise ValueError('Input matrix has incompatible shape or nonfinite values')
        return ((x-self.mean)@self.basis.T)@self.basis+self.mean

    def score(self, values: np.ndarray) -> np.ndarray:
        return np.sqrt(np.mean((values-self.reconstruct(values))**2, axis=1))


def classification_metrics(labels, scores, threshold: float) -> dict:
    raw_labels = np.asarray(labels, dtype=float)
    if not np.isfinite(raw_labels).all() or not np.isin(raw_labels, [0,1]).all():
        raise ValueError('Labels must be exactly 0 or 1')
    y = raw_labels.astype(int)
    s = np.asarray(scores, dtype=float)
    if y.shape != s.shape or y.ndim != 1 or len(y) == 0 or not np.isfinite(s).all():
        raise ValueError('labels/scores need equal nonempty finite 1D arrays')
    if not np.isin(y, [0,1]).all() or not np.isfinite(threshold):
        raise ValueError('Binary labels and a finite threshold required')
    pred = s > threshold
    tp = int(np.sum((y == 1)&pred)); fp = int(np.sum((y == 0)&pred))
    tn = int(np.sum((y == 0)&~pred)); fn = int(np.sum((y == 1)&~pred))
    precision = tp/(tp+fp) if tp+fp else 0.
    recall = tp/(tp+fn) if tp+fn else 0.
    positive, negative = s[y == 1], s[y == 0]
    auc = float(np.mean((positive[:,None] > negative).astype(float) + .5*(positive[:,None] == negative))) if len(positive) and len(negative) else None
    return {'tp':tp,'fp':fp,'tn':tn,'fn':fn, 'precision':precision,'recall':recall,
            'f1':2*precision*recall/(precision+recall) if precision+recall else 0.,
            'auroc':auc,'threshold':float(threshold),'count':len(y)}


def analyze(frames: list[Frame], components: int = 5, quantile: float = .98):
    if not 0 < quantile < 1:
        raise ValueError('quantile must be between 0 and 1')
    subsets = {s:[f for f in frames if f.split == s] for s in ('train','calibration','test')}
    matrix = {s:np.stack([f.values.ravel() for f in group]) for s,group in subsets.items()}
    model = PCADetector(components).fit(matrix['train'])
    pca_threshold = float(np.quantile(model.score(matrix['calibration']), quantile))
    baseline_threshold = float(np.quantile(matrix['calibration'].max(axis=1), quantile))
    pca_scores = model.score(matrix['test'])
    baseline_scores = matrix['test'].max(axis=1)
    labels = [f.label for f in subsets['test']]
    metrics = {'data_origin':'synthetic demonstration unless an external manifest is supplied',
               'counts':{s:len(v) for s,v in subsets.items()},'components':components,'calibration_quantile':quantile,
               'pca':classification_metrics(labels,pca_scores,pca_threshold),
               'max_temperature':classification_metrics(labels,baseline_scores,baseline_threshold)}
    return model, metrics, subsets['test'], pca_scores, baseline_scores
