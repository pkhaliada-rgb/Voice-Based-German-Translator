"""
====================================================
STEP 1 - Audio Input & Dataset Loader
Project: German Speech to English Translation Pipeline
File: G:\Ahmad_projects\German_English_Helper\src\data_loader.py
====================================================
"""

import os
import pandas as pd
import librosa
from pathlib import Path


# ─────────────────────────────────────────────
# PATHS - Matched to your exact folder structure
# ─────────────────────────────────────────────

PROJECT_ROOT   = Path(r"G:\Ahmad_projects\German_English_Helper")
VOICE_DIR      = PROJECT_ROOT / "voice data set"
TEXT_FILE      = PROJECT_ROOT / "German to English Translations text form" / "English_Translated_Reports.csv"

# Common Voice split folders
SPLITS = {
    "valid_train" : VOICE_DIR / "cv-valid-train",
    "valid_dev"   : VOICE_DIR / "cv-valid-dev",
    "valid_test"  : VOICE_DIR / "cv-valid-test",
    "other_train" : VOICE_DIR / "cv-other-train",
    "other_dev"   : VOICE_DIR / "cv-other-dev",
    "other_test"  : VOICE_DIR / "cv-other-test",
    "invalid"     : VOICE_DIR / "cv-invalid",
}

# Common Voice CSV metadata files
SPLIT_CSVS = {
    "valid_train" : VOICE_DIR / "cv-valid-train.csv",
    "valid_dev"   : VOICE_DIR / "cv-valid-dev.csv",
    "valid_test"  : VOICE_DIR / "cv-valid-test.csv",
    "other_train" : VOICE_DIR / "cv-other-train.csv",
    "other_dev"   : VOICE_DIR / "cv-other-dev.csv",
    "other_test"  : VOICE_DIR / "cv-other-test.csv",
    "invalid"     : VOICE_DIR / "cv-invalid.csv",
}

SUPPORTED_AUDIO = {".wav", ".mp3", ".flac", ".ogg"}


# ─────────────────────────────────────────────
# 1. LOAD METADATA CSV FOR A SPLIT
# ─────────────────────────────────────────────

def load_split_metadata(split_name: str) -> pd.DataFrame:
    csv_path = SPLIT_CSVS.get(split_name)
    if not csv_path or not csv_path.exists():
        print(f"  WARNING: CSV not found for split '{split_name}'")
        return pd.DataFrame()

    df = pd.read_csv(csv_path)
    print(f"  {split_name:<15} -> {len(df):>6} rows | columns: {list(df.columns)}")
    return df


# ─────────────────────────────────────────────
# 2. SCAN AUDIO FILES IN A SPLIT FOLDER
# ─────────────────────────────────────────────

def scan_audio_files(split_name: str) -> list:
    folder = SPLITS.get(split_name)
    if not folder or not folder.exists():
        print(f"  WARNING: Folder not found -> {folder}")
        return []

    files = [
        f for f in folder.rglob("*")
        if f.suffix.lower() in SUPPORTED_AUDIO
    ]
    return files


# ─────────────────────────────────────────────
# 3. LOAD A SINGLE AUDIO FILE
# ─────────────────────────────────────────────

def load_audio(filepath: str, target_sr: int = 16000):
    """
    Loads audio and resamples to 16kHz mono - required format for Whisper.
    """
    audio, sr = librosa.load(filepath, sr=target_sr, mono=True)
    duration  = round(len(audio) / sr, 2)
    return audio, sr, duration


# ─────────────────────────────────────────────
# 4. LOAD TRANSLATION TEXT FILE
# ─────────────────────────────────────────────

def load_translation_file() -> pd.DataFrame:
    print(f"\n  Loading translation file...")
    print(f"  Path: {TEXT_FILE}")

    if not TEXT_FILE.exists():
        print("  WARNING: Translation file not found!")
        return pd.DataFrame()

    df = pd.read_csv(TEXT_FILE)
    print(f"  Rows    : {len(df)}")
    print(f"  Columns : {list(df.columns)}")
    print(f"\n  Preview (first 3 rows):")
    print(df.head(3).to_string())
    return df


# ─────────────────────────────────────────────
# 5. FULL DATASET SUMMARY
# ─────────────────────────────────────────────

def summarize_dataset():
    print("\n" + "=" * 55)
    print("  DATASET SUMMARY")
    print("=" * 55)

    total_audio  = 0
    total_size   = 0

    print("\n  AUDIO SPLITS (Common Voice):")
    print(f"  {'Split':<18} {'Audio Files':>12} {'CSV Rows':>10}")
    print("  " + "-" * 42)

    for split in SPLITS:
        audio_files = scan_audio_files(split)
        csv_path    = SPLIT_CSVS[split]
        csv_rows    = len(pd.read_csv(csv_path)) if csv_path.exists() else 0
        size_mb     = sum(f.stat().st_size for f in audio_files) / (1024 * 1024)

        print(f"  {split:<18} {len(audio_files):>12} {csv_rows:>10}")
        total_audio += len(audio_files)
        total_size  += size_mb

    print("  " + "-" * 42)
    print(f"  {'TOTAL':<18} {total_audio:>12}")
    print(f"  Total audio size : {round(total_size, 2)} MB")

    print("\n  TRANSLATION TEXT FILE:")
    if TEXT_FILE.exists():
        df = pd.read_csv(TEXT_FILE)
        print(f"  Rows    : {len(df)}")
        print(f"  Columns : {list(df.columns)}")
    else:
        print("  Not found - check path")

    print("=" * 55)


# ─────────────────────────────────────────────
# MAIN - Run Step 1
# ─────────────────────────────────────────────

if __name__ == "__main__":

    print("=" * 55)
    print("  STEP 1 - Audio Input & Dataset Loader")
    print("=" * 55)

    # 1. Load metadata for all splits
    print("\n  LOADING SPLIT METADATA (CSV files):")
    print("  " + "-" * 42)
    for split in SPLITS:
        load_split_metadata(split)

    # 2. Test loading one audio file from cv-valid-train
    print("\n  TESTING AUDIO LOAD (cv-valid-train):")
    print("  " + "-" * 42)
    sample_files = scan_audio_files("valid_train")

    if sample_files:
        sample_path = sample_files[0]
        print(f"  File     : {sample_path.name}")
        audio, sr, duration = load_audio(str(sample_path))
        print(f"  SR       : {sr} Hz")
        print(f"  Duration : {duration} seconds")
        print(f"  Samples  : {len(audio)}")
        print("  Audio loaded successfully!")
    else:
        print("  No audio files found in cv-valid-train folder.")

    # 3. Load translation text file
    print("\n  TRANSLATION TEXT FILE:")
    print("  " + "-" * 42)
    df_translation = load_translation_file()

    # 4. Full summary
    summarize_dataset()

    print("\n  Step 1 Complete - Ready for Step 2 (Whisper ASR)")
    print("=" * 55)
    