"""GTZAN genre dataset with Kereliuk fault-filtered splits.

Segments each 30s clip into non-overlapping windows of `sample_len` samples
after resampling to `target_sr`. Returns (waveform_segment, label_int, clip_id_int)
with the same (L, 1) waveform layout as MagnaTagATuneDataset.

Data layout expected on disk:
    data/gtzan/
    ├── genres_original/          # or genres/
    │   ├── blues/blues.00000.wav
    │   └── ...
    ├── train_filtered.txt
    ├── valid_filtered.txt
    └── test_filtered.txt

Run scripts/setup_gtzan.sh to download the split files.
Download the audio from Kaggle and extract it to genres_original/.
"""

from pathlib import Path

import torch
import torch.nn.functional as F
import torchaudio


class GTZANDataset(torch.utils.data.Dataset):
    """GTZAN genre dataset with Kereliuk fault-filtered splits.

    Args:
        root: Path to the GTZAN data directory (e.g. data/gtzan/).
        split: One of 'train', 'valid', 'test'.
        sample_len: Number of samples per segment (in target_sr). Clips are
            split into non-overlapping windows of this length. The last window
            is zero-padded if shorter.
        target_sr: Target sample rate. Clips are resampled on-the-fly if needed.
    """

    GENRES = [
        "blues", "classical", "country", "disco", "hiphop",
        "jazz", "metal", "pop", "reggae", "rock",
    ]

    _SPLIT_FILES = {
        "train": "train_filtered.txt",
        "valid": "valid_filtered.txt",
        "test": "test_filtered.txt",
    }

    def __init__(self, root, split, sample_len=59136, target_sr=16000):
        self.root = Path(root)
        self.sample_len = sample_len
        self.target_sr = target_sr
        self._resamplers = {}

        assert split in self._SPLIT_FILES, f"split must be one of {list(self._SPLIT_FILES)}"
        split_file = self.root / self._SPLIT_FILES[split]
        assert split_file.exists(), (
            f"Split file {split_file} not found. "
            "Run scripts/setup_gtzan.sh to download the split files."
        )

        # Parse split file: one relative path per line, e.g. "blues/blues.00000.wav"
        rel_paths = []
        with open(split_file) as f:
            for line in f:
                line = line.strip()
                if line:
                    rel_paths.append(line)

        # Locate audio files (handle both genres_original/ and genres/ layouts)
        clips = []  # (wav_path, genre_idx, clip_id)
        for clip_id, rel_path in enumerate(rel_paths):
            genre_str = rel_path.split("/")[0]
            genre_idx = self.GENRES.index(genre_str)
            wav_path = None
            for subdir in ("genres_original", "genres"):
                candidate = self.root / subdir / rel_path
                if candidate.exists():
                    wav_path = candidate
                    break
            if wav_path is None:
                continue  # skip missing files with a warning-free silent skip
            clips.append((wav_path, genre_idx, clip_id))

        if not clips:
            raise FileNotFoundError(
                f"No audio files found under {self.root}. "
                "Download GTZAN from Kaggle and extract to genres_original/."
            )

        # Determine native segment length from the first file (all GTZAN clips share sr/duration)
        info = torchaudio.info(str(clips[0][0]))
        self._orig_sr = info.sample_rate
        orig_frames = info.num_frames

        if sample_len is not None:
            # Number of native frames that correspond to sample_len target frames
            self._native_sample_len = int(sample_len * self._orig_sr / target_sr)
            n_segs = max(1, orig_frames // self._native_sample_len)
        else:
            self._native_sample_len = None
            n_segs = 1

        # Expand clips → flat segment list
        self.examples = []
        for wav_path, genre_idx, clip_id in clips:
            for seg_idx in range(n_segs):
                start = seg_idx * (self._native_sample_len or 0)
                self.examples.append((wav_path, genre_idx, clip_id, start))

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, idx):
        wav_path, label, clip_id, start_frame = self.examples[idx]

        if self._native_sample_len is not None:
            seq, sr = torchaudio.load(
                str(wav_path),
                frame_offset=start_frame,
                num_frames=self._native_sample_len,
            )
        else:
            seq, sr = torchaudio.load(str(wav_path))

        # Average to mono
        if seq.shape[0] > 1:
            seq = seq.mean(dim=0, keepdim=True)

        # Resample to target_sr if needed
        if sr != self.target_sr:
            if sr not in self._resamplers:
                self._resamplers[sr] = torchaudio.transforms.Resample(
                    orig_freq=sr, new_freq=self.target_sr
                )
            seq = self._resamplers[sr](seq)

        # Pad or crop to exactly sample_len (resampling can shift length by ±1)
        if self.sample_len is not None:
            L = seq.shape[-1]
            if L < self.sample_len:
                seq = F.pad(seq, (0, self.sample_len - L))
            elif L > self.sample_len:
                seq = seq[..., : self.sample_len]

        # (1, L) → (L, 1) to match MagnaTagATuneDataset layout
        seq = seq.transpose(0, 1)

        return (
            seq,
            torch.tensor(label, dtype=torch.long),
            torch.tensor(clip_id, dtype=torch.long),
        )
