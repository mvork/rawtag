"""DEAM (Database for Emotional Analysis in Music) dataset.

Regression task: predict valence and arousal for each song on a continuous
scale [1, 9] (MediaEval annotation standard).

Returns (waveform_segment, label_float2, clip_id_int) where:
  waveform_segment : (sample_len, 1)  — same layout as MTAT / GTZAN
  label_float2     : (2,) float32     — [valence, arousal] in [1, 9]
  clip_id_int      : int              — song_id for clip-level aggregation

Splits: DEAM has no official train/val/test split. We apply a deterministic
80/10/10 split over sorted song IDs (seed=42) so results are reproducible.

Data layout expected on disk:

    data/deam/
    ├── DEAM_audio/
    │   ├── 2.mp3
    │   ├── 3.mp3
    │   └── ...
    └── annotations/
        └── static_annotations_averaged_songs_1_2000.csv

See scripts/setup_deam.sh for download instructions.
The annotation CSV must contain at minimum columns for song_id, valence (mean)
and arousal (mean). Several column-name variants are handled automatically.
"""

from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import torchaudio


# ---------------------------------------------------------------------------
# Annotation loading helpers
# ---------------------------------------------------------------------------

def _load_annotations(csv_path: Path) -> dict:
    """Parse the static annotation CSV → {song_id: (valence, arousal)}.

    Handles the three most common column-name variants found in DEAM releases:
      Variant A: song_id, mean_valence, mean_arousal
      Variant B: song_id, valence_mean, arousal_mean
      Variant C: song_id, valence(mean), arousal(mean)  [case-insensitive]
    """
    import csv

    with open(csv_path, newline="") as f:
        # Peek at header to detect delimiter (comma or semicolon)
        sample = f.read(1024)
        f.seek(0)
        dialect = csv.Sniffer().sniff(sample, delimiters=",;\t")
        reader = csv.DictReader(f, dialect=dialect)
        raw_rows = list(reader)

    if not raw_rows:
        raise ValueError(f"Empty annotation file: {csv_path}")

    # Normalise column names: lowercase, strip whitespace, remove parens
    def _norm(name):
        return name.lower().strip().replace("(", "").replace(")", "").replace(" ", "_")

    norm_keys = {_norm(k): k for k in raw_rows[0].keys()}

    def _find(candidates):
        for c in candidates:
            if c in norm_keys:
                return norm_keys[c]
        raise KeyError(
            f"Could not find column {candidates} in {list(norm_keys.keys())}. "
            "Check the annotation CSV column names."
        )

    id_col  = _find(["song_id", "songid", "id"])
    val_col = _find(["mean_valence", "valence_mean", "valencemean"])
    aro_col = _find(["mean_arousal", "arousal_mean", "arousalmean"])

    annotations = {}
    for row in raw_rows:
        try:
            sid = int(float(row[id_col]))
            val = float(row[val_col])
            aro = float(row[aro_col])
            annotations[sid] = (val, aro)
        except (ValueError, KeyError):
            continue

    return annotations


def _split_song_ids(song_ids, seed=42):
    """Deterministic 80/10/10 train/val/test split over sorted song IDs."""
    ids = sorted(song_ids)
    rng = np.random.RandomState(seed)
    rng.shuffle(ids)
    n = len(ids)
    train = set(ids[:int(0.8 * n)])
    val   = set(ids[int(0.8 * n):int(0.9 * n)])
    test  = set(ids[int(0.9 * n):])
    return train, val, test


# ---------------------------------------------------------------------------
# Dataset class
# ---------------------------------------------------------------------------

class DEAMDataset(torch.utils.data.Dataset):
    """DEAM regression dataset.

    Args:
        root:       Path to the DEAM root directory (e.g. data/deam/).
        split:      One of 'train', 'val', 'test'.
        sample_len: Number of samples per segment (at target_sr).
                    Clips are split into non-overlapping windows; last window
                    is zero-padded. None → return full clip.
        target_sr:  Target sample rate (default 16000).
    """

    DIMENSIONS = ["valence", "arousal"]

    _AUDIO_SUBDIRS = [
        "DEAM_audio/MEMD_audio",          # Kaggle layout (actual)
        "DEAM_audio",
        "DEAM_audio/DEAM_audio",
        "audio",
        "",
    ]
    # All known annotation CSV paths across Kaggle and official DEAM releases.
    # The dataloader reads ALL that exist and merges them (covers songs 1–2058).
    _ANNOTATION_CANDIDATES = [
        # Kaggle layout (actual) — two files covering different song-ID ranges
        "DEAM_Annotations/annotations/annotations averaged per song/song_level/"
        "static_annotations_averaged_songs_1_2000.csv",
        "DEAM_Annotations/annotations/annotations averaged per song/song_level/"
        "static_annotations_averaged_songs_2000_2058.csv",
        # Alternative flat layouts
        "annotations/static_annotations_averaged_songs_1_2000.csv",
        "annotations/static_annotations_averaged_songs_2000_2058.csv",
        "annotations.csv",
        "static_annotations.csv",
    ]

    def __init__(self, root, split, sample_len=59136, target_sr=16000):
        self.root       = Path(root)
        self.sample_len = sample_len
        self.target_sr  = target_sr
        self._resamplers = {}

        assert split in ("train", "val", "test"), \
            "split must be one of 'train', 'val', 'test'"

        # --- Locate annotation CSV(s) — read all that exist and merge ---
        ann_paths = [self.root / c for c in self._ANNOTATION_CANDIDATES
                     if (self.root / c).exists()]
        if not ann_paths:
            raise FileNotFoundError(
                f"No annotation CSV found under {self.root}. "
                "Expected one of:\n" +
                "\n".join(f"  {self.root / c}" for c in self._ANNOTATION_CANDIDATES) +
                "\nRun scripts/setup_deam.sh for instructions."
            )

        annotations = {}
        for p in ann_paths:
            annotations.update(_load_annotations(p))

        # --- Locate audio directory ---
        audio_dir = None
        for subdir in self._AUDIO_SUBDIRS:
            candidate = self.root / subdir if subdir else self.root
            mp3s = list(candidate.glob("*.mp3"))
            if mp3s:
                audio_dir = candidate
                break
        if audio_dir is None:
            raise FileNotFoundError(
                f"No MP3 files found under {self.root}. "
                "Download DEAM audio from Kaggle and extract to "
                f"{self.root}/DEAM_audio/"
            )

        # --- Filter to songs that have both audio and annotation ---
        available = {}
        for sid, (val, aro) in annotations.items():
            mp3 = audio_dir / f"{sid}.mp3"
            if mp3.exists():
                available[sid] = (mp3, val, aro)

        if not available:
            raise FileNotFoundError(
                f"No matching audio+annotation pairs found. "
                f"Annotation file has {len(annotations)} entries; "
                f"audio dir is {audio_dir}."
            )

        # --- Deterministic split ---
        train_ids, val_ids, test_ids = _split_song_ids(list(available.keys()))
        split_ids = {"train": train_ids, "val": val_ids, "test": test_ids}[split]
        split_songs = {sid: v for sid, v in available.items() if sid in split_ids}

        if not split_songs:
            raise ValueError(f"No songs in '{split}' split. Total available: {len(available)}")

        # --- Determine native segment length from first audio file ---
        first_path = next(iter(split_songs.values()))[0]
        info = torchaudio.info(str(first_path))
        self._orig_sr    = info.sample_rate
        orig_frames      = info.num_frames
        self._native_seg = None
        n_segs           = 1

        if sample_len is not None:
            self._native_seg = int(sample_len * self._orig_sr / target_sr)
            n_segs = max(1, orig_frames // self._native_seg)

        # --- Build flat segment list ---
        self.examples = []   # (mp3_path, valence, arousal, song_id, start_frame)
        for sid, (mp3, val, aro) in sorted(split_songs.items()):
            for seg_idx in range(n_segs):
                start = seg_idx * (self._native_seg or 0)
                self.examples.append((mp3, val, aro, sid, start))

        print(
            f"DEAMDataset [{split}]: {len(split_songs)} songs, "
            f"{len(self.examples)} segments"
        )

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, idx):
        mp3_path, valence, arousal, song_id, start_frame = self.examples[idx]

        if self._native_seg is not None:
            seq, sr = torchaudio.load(
                str(mp3_path),
                frame_offset=start_frame,
                num_frames=self._native_seg,
            )
        else:
            seq, sr = torchaudio.load(str(mp3_path))

        # Mono
        if seq.shape[0] > 1:
            seq = seq.mean(dim=0, keepdim=True)

        # Resample if needed
        if sr != self.target_sr:
            if sr not in self._resamplers:
                self._resamplers[sr] = torchaudio.transforms.Resample(
                    orig_freq=sr, new_freq=self.target_sr
                )
            seq = self._resamplers[sr](seq)

        # Pad / crop to exactly sample_len
        if self.sample_len is not None:
            L = seq.shape[-1]
            if L < self.sample_len:
                seq = F.pad(seq, (0, self.sample_len - L))
            elif L > self.sample_len:
                seq = seq[..., :self.sample_len]

        # (1, L) → (L, 1) to match MTAT / GTZAN layout
        seq = seq.transpose(0, 1)

        label = torch.tensor([valence, arousal], dtype=torch.float32)
        return seq, label, torch.tensor(song_id, dtype=torch.long)
