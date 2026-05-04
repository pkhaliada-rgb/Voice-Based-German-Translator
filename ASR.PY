"""
====================================================
STEP 2 - Whisper ASR (Speech to German Text)
Project: German Speech to English Translation Pipeline
File: G:\Ahmad_projects\German_English_Helper\src\asr.py
====================================================
"""

import whisper
import pandas as pd
import time
import json
import os
from pathlib import Path
from datetime import datetime


# ─────────────────────────────────────────────
# PATHS
# ─────────────────────────────────────────────

PROJECT_ROOT = Path(r"G:\Ahmad_projects\German_English_Helper")
VOICE_DIR    = PROJECT_ROOT / "voice data set"
OUTPUTS_DIR  = PROJECT_ROOT / "outputs"
LOGS_DIR     = PROJECT_ROOT / "logs"

OUTPUTS_DIR.mkdir(exist_ok=True)
LOGS_DIR.mkdir(exist_ok=True)

# FIX: Add FFmpeg to PATH automatically so Whisper can find it
os.environ["PATH"] = r"G:\ffmpeg\bin" + os.pathsep + os.environ.get("PATH", "")

# All splits
SPLITS = {
    "valid_train" : (VOICE_DIR / "cv-valid-train", VOICE_DIR / "cv-valid-train.csv"),
    "valid_dev"   : (VOICE_DIR / "cv-valid-dev",   VOICE_DIR / "cv-valid-dev.csv"),
    "valid_test"  : (VOICE_DIR / "cv-valid-test",  VOICE_DIR / "cv-valid-test.csv"),
    "other_train" : (VOICE_DIR / "cv-other-train", VOICE_DIR / "cv-other-train.csv"),
    "other_dev"   : (VOICE_DIR / "cv-other-dev",   VOICE_DIR / "cv-other-dev.csv"),
    "other_test"  : (VOICE_DIR / "cv-other-test",  VOICE_DIR / "cv-other-test.csv"),
}

# ─────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────

MODEL_SIZE  = "small"
SAMPLE_MODE = True
SAMPLE_SIZE = 50          # Changed from 1000 to 50


# ─────────────────────────────────────────────
# 1. LOAD WHISPER MODEL
# ─────────────────────────────────────────────

def load_model(model_size: str = MODEL_SIZE):
    print(f"\n  Loading Whisper '{model_size}' model...")
    model = whisper.load_model(model_size)
    print(f"  Whisper '{model_size}' loaded successfully!")
    return model


# ─────────────────────────────────────────────
# 2. TRANSCRIBE A SINGLE AUDIO FILE
# ─────────────────────────────────────────────

def transcribe_audio(model, audio_path: str) -> str:
    result = model.transcribe(audio_path, language="de", fp16=False)
    return result["text"].strip()


# ─────────────────────────────────────────────
# 3. RESOLVE AUDIO PATH
# ─────────────────────────────────────────────

def resolve_audio_path(filename: str, audio_dir: Path) -> Path:
    direct = audio_dir / Path(filename).name
    if direct.exists():
        return direct

    relative = VOICE_DIR / filename
    if relative.exists():
        return relative

    matches = list(audio_dir.rglob(Path(filename).name))
    if matches:
        return matches[0]

    return None


# ─────────────────────────────────────────────
# 4. PROCESS ONE SPLIT
# ─────────────────────────────────────────────

def process_split(model, split_name: str, audio_dir: Path, csv_path: Path,
                  sample_mode: bool = False, sample_size: int = 50):

    print(f"\n  Processing split : {split_name}")
    print(f"  Mode             : {'SAMPLE (' + str(sample_size) + ' files)' if sample_mode else 'FULL dataset'}")
    print("  " + "-" * 50)

    suffix      = f"_sample{sample_size}" if sample_mode else ""
    output_file = OUTPUTS_DIR / f"{split_name}{suffix}_transcriptions.csv"
    log_file    = LOGS_DIR    / f"{split_name}{suffix}_log.json"

    df = pd.read_csv(csv_path)
    if sample_mode:
        df = df.head(sample_size)
    total = len(df)

    # Resume support
    processed = set()
    results   = []

    if output_file.exists():
        existing  = pd.read_csv(output_file)
        processed = set(existing["filename"].tolist())
        results   = existing.to_dict("records")
        print(f"  Resuming... {len(processed)} done, {total - len(processed)} remaining")
    else:
        print(f"  Starting fresh... {total} files to process")

    if len(df) > 0:
        sample_fn = df.iloc[0]["filename"]
        resolved  = resolve_audio_path(sample_fn, audio_dir)
        print(f"  CSV filename example : {sample_fn}")
        print(f"  Resolved path        : {resolved}")
        print(f"  File exists          : {resolved is not None and resolved.exists()}")

    start_time = time.time()
    success    = 0
    errors     = 0

    for idx, row in df.iterrows():
        filename = row["filename"]

        if filename in processed:
            continue

        resolved_path = resolve_audio_path(filename, audio_dir)

        if resolved_path is None or not resolved_path.exists():
            errors += 1
            if errors <= 3:
                print(f"  NOT FOUND: {filename}")
            continue

        try:
            transcription = transcribe_audio(model, str(resolved_path))
            results.append({
                "filename"      : filename,
                "ground_truth"  : row.get("text", ""),
                "transcription" : transcription,
                "duration"      : row.get("duration", ""),
            })
            processed.add(filename)
            success += 1

            # Show progress every 10 files (good for small runs)
            if success % 10 == 0:
                elapsed   = time.time() - start_time
                rate      = success / elapsed
                remaining = (total - len(processed)) / rate if rate > 0 else 0
                minutes   = int(remaining // 60)
                seconds   = int(remaining % 60)
                print(f"  [{split_name}] {success}/{total} done | "
                      f"Rate: {rate:.2f} files/sec | "
                      f"ETA: {minutes}m {seconds}s")

        except Exception as e:
            errors += 1
            if errors <= 5:
                print(f"  ERROR on {filename}: {e}")

    pd.DataFrame(results).to_csv(output_file, index=False)

    elapsed = time.time() - start_time
    summary = {
        "split"       : split_name,
        "mode"        : "sample" if sample_mode else "full",
        "total"       : total,
        "success"     : success,
        "errors"      : errors,
        "elapsed_min" : round(elapsed / 60, 2),
        "output"      : str(output_file),
        "timestamp"   : datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }

    with open(log_file, "w") as f:
        json.dump(summary, f, indent=2)

    print(f"\n  {split_name} COMPLETE")
    print(f"  Success  : {success}")
    print(f"  Errors   : {errors}")
    print(f"  Time     : {round(elapsed / 60, 2)} minutes")
    print(f"  Saved to : {output_file.name}")

    return summary


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────

if __name__ == "__main__":

    print("=" * 55)
    print("  STEP 2 - Whisper ASR (Speech to German Text)")
    print(f"  Model : Whisper {MODEL_SIZE}")
    print(f"  Mode  : SAMPLE - {SAMPLE_SIZE} files")
    print("=" * 55)

    model = load_model(MODEL_SIZE)

    audio_dir, csv_path = SPLITS["valid_train"]
    summary = process_split(
        model, "valid_train",
        audio_dir, csv_path,
        sample_mode=True,
        sample_size=SAMPLE_SIZE
    )

    print("\n" + "=" * 55)
    print("  SAMPLE RUN COMPLETE")
    print("=" * 55)
    print(f"  Files processed : {summary['success']}")
    print(f"  Errors          : {summary['errors']}")
    print(f"  Time            : {summary['elapsed_min']} minutes")
    print(f"  Output          : outputs/valid_train_sample50_transcriptions.csv")
    print(f"\n  To run FULL dataset -> set SAMPLE_MODE = False in asr.py")
    print("=" * 55)