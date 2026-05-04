"""
====================================================
STEP 3 - German Text to English Translator
Project: German Speech to English Translation Pipeline
File: G:\Ahmad_projects\German_English_Helper\src\translator.py
====================================================
"""

from transformers import MarianMTModel, MarianTokenizer
import pandas as pd
import time
import json
import os
from pathlib import Path
from datetime import datetime


# ─────────────────────────────────────────────────
# PATHS
# ─────────────────────────────────────────────────

PROJECT_ROOT = Path(r"G:\Ahmad_projects\German_English_Helper")
OUTPUTS_DIR  = PROJECT_ROOT / "outputs"
LOGS_DIR     = PROJECT_ROOT / "logs"

OUTPUTS_DIR.mkdir(exist_ok=True)
LOGS_DIR.mkdir(exist_ok=True)

# ─────────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────────

MODEL_NAME  = "Helsinki-NLP/opus-mt-de-en"   # Best free German→English model
BATCH_SIZE  = 32                              # Texts per batch (tune for your RAM)
MAX_LENGTH  = 512                             # Max token length per sentence


# ─────────────────────────────────────────────────
# 1. LOAD TRANSLATION MODEL
# ─────────────────────────────────────────────────

def load_translator():
    print(f"\n  Loading translation model: {MODEL_NAME}")
    print("  (Downloads ~300MB on first run, cached after that)")
    tokenizer = MarianTokenizer.from_pretrained(MODEL_NAME)
    model     = MarianMTModel.from_pretrained(MODEL_NAME)
    print("  Translation model loaded successfully!")
    return tokenizer, model


# ─────────────────────────────────────────────────
# 2. TRANSLATE A SINGLE TEXT
# ─────────────────────────────────────────────────

def translate_text(text: str, tokenizer, model) -> str:
    """Translate a single German sentence to English."""
    if not text or not text.strip():
        return ""
    inputs = tokenizer(
        [text],
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=MAX_LENGTH
    )
    translated = model.generate(**inputs)
    result     = tokenizer.decode(translated[0], skip_special_tokens=True)
    return result.strip()


# ─────────────────────────────────────────────────
# 3. TRANSLATE A BATCH OF TEXTS (faster)
# ─────────────────────────────────────────────────

def translate_batch(texts: list, tokenizer, model) -> list:
    """Translate a list of German texts to English in one batch."""
    if not texts:
        return []
    inputs = tokenizer(
        texts,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=MAX_LENGTH
    )
    translated = model.generate(**inputs)
    results    = [
        tokenizer.decode(t, skip_special_tokens=True)
        for t in translated
    ]
    return results


# ─────────────────────────────────────────────────
# 4. TRANSLATE A FULL TRANSCRIPTION CSV
#    (Output from ASR Step 2)
# ─────────────────────────────────────────────────

def translate_transcription_file(
    input_csv:  str,
    output_csv: str,
    tokenizer,
    model,
    batch_size: int = BATCH_SIZE
):
    """
    Reads ASR output CSV (has 'transcription' column with German text),
    adds 'english_translation' column, saves new CSV.
    """
    print(f"\n  Input  : {input_csv}")
    print(f"  Output : {output_csv}")

    df = pd.read_csv(input_csv)
    print(f"  Rows to translate : {len(df)}")

    # Resume support – skip already translated rows
    if Path(output_csv).exists():
        existing = pd.read_csv(output_csv)
        done_idx = set(existing.index[existing["english_translation"].notna()])
        print(f"  Resuming... {len(done_idx)} already done")
    else:
        existing = df.copy()
        existing["english_translation"] = None
        done_idx = set()

    start_time  = time.time()
    translated  = 0
    errors      = 0
    save_every  = 200

    texts      = df["transcription"].fillna("").tolist()
    total      = len(texts)

    for i in range(0, total, batch_size):
        batch_indices = list(range(i, min(i + batch_size, total)))
        batch_texts   = [texts[j] for j in batch_indices if j not in done_idx]

        if not batch_texts:
            continue

        try:
            batch_translations = translate_batch(batch_texts, tokenizer, model)

            for idx, translation in zip(
                [j for j in batch_indices if j not in done_idx],
                batch_translations
            ):
                existing.at[idx, "english_translation"] = translation
                translated += 1

        except Exception as e:
            errors += 1
            if errors <= 5:
                print(f"  ERROR on batch {i}-{i+batch_size}: {e}")

        # Progress report
        if translated > 0 and translated % 200 == 0:
            elapsed   = time.time() - start_time
            rate      = translated / elapsed
            remaining = (total - translated - len(done_idx)) / rate if rate > 0 else 0
            print(f"  [{translated}/{total}] | Rate: {rate:.1f}/sec | ETA: {int(remaining//60)}m {int(remaining%60)}s")

        # Checkpoint save
        if translated % save_every == 0:
            existing.to_csv(output_csv, index=False)
            print(f"  Checkpoint saved -> {Path(output_csv).name}")

    # Final save
    existing.to_csv(output_csv, index=False)
    elapsed = time.time() - start_time

    # Save log
    summary = {
        "input_csv"   : str(input_csv),
        "output_csv"  : str(output_csv),
        "total_rows"  : total,
        "translated"  : translated,
        "errors"      : errors,
        "elapsed_min" : round(elapsed / 60, 2),
        "timestamp"   : datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }
    log_path = LOGS_DIR / (Path(output_csv).stem + "_translation_log.json")
    with open(log_path, "w") as f:
        json.dump(summary, f, indent=2)

    print(f"\n  TRANSLATION COMPLETE")
    print(f"  Translated : {translated}")
    print(f"  Errors     : {errors}")
    print(f"  Time       : {round(elapsed / 60, 2)} minutes")
    print(f"  Saved to   : {Path(output_csv).name}")

    return existing


# ─────────────────────────────────────────────────
# 5. TRANSLATE THE REFERENCE TEXT CSV
#    (English_Translated_Reports.csv — verify alignment)
# ─────────────────────────────────────────────────

def verify_translation_quality(tokenizer, model, n_samples: int = 10):
    """
    Loads the reference CSV with pre-existing English translations,
    runs our model on the German text, compares side-by-side.
    Good way to verify model quality before processing everything.
    """
    text_file = PROJECT_ROOT / "German to English Translations text form" / "English_Translated_Reports.csv"

    if not text_file.exists():
        print("  Reference CSV not found — skipping quality check.")
        return

    df = pd.read_csv(text_file)
    print(f"\n  Columns in reference CSV: {list(df.columns)}")
    print(f"  Running quality check on {n_samples} samples...\n")

    # Detect German and English columns
    german_col  = None
    english_col = None
    for col in df.columns:
        col_lower = col.lower()
        if "german" in col_lower or "de" in col_lower or "source" in col_lower:
            german_col = col
        if "english" in col_lower or "en" in col_lower or "target" in col_lower or "translat" in col_lower:
            english_col = col

    if not german_col or not english_col:
        print(f"  Could not auto-detect columns. Available: {list(df.columns)}")
        print("  Please check column names and update this function.")
        return

    sample = df.head(n_samples)
    print(f"  {'#':<4} {'German (source)':<45} {'Reference English':<35} {'Our Translation'}")
    print("  " + "-" * 130)

    for i, row in sample.iterrows():
        german    = str(row[german_col])[:45]
        reference = str(row[english_col])[:35]
        our_trans = translate_text(str(row[german_col]), tokenizer, model)[:45]
        print(f"  {i:<4} {german:<45} {reference:<35} {our_trans}")


# ─────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────

if __name__ == "__main__":

    print("=" * 55)
    print("  STEP 3 - German → English Translator")
    print(f"  Model : {MODEL_NAME}")
    print("=" * 55)

    # Load model
    tokenizer, model = load_translator()

    # --- Option A: Quick test with custom text ---
    print("\n  QUICK TEST:")
    print("  " + "-" * 42)
    test_sentences = [
        "Guten Morgen, wie geht es Ihnen?",
        "Das Wetter ist heute sehr schön.",
        "Ich studiere an der Universität.",
        "Können Sie mir bitte helfen?",
        "Die Vorlesung beginnt um neun Uhr.",
    ]
    for sentence in test_sentences:
        translation = translate_text(sentence, tokenizer, model)
        print(f"  DE: {sentence}")
        print(f"  EN: {translation}")
        print()

    # --- Option B: Check quality vs reference CSV ---
    print("\n  QUALITY CHECK vs Reference CSV:")
    print("  " + "-" * 42)
    verify_translation_quality(tokenizer, model, n_samples=5)

    # --- Option C: Translate ASR output CSV ---
    # Uncomment to translate your ASR output:
    #
    # input_csv  = OUTPUTS_DIR / "valid_train_sample1000_transcriptions.csv"
    # output_csv = OUTPUTS_DIR / "valid_train_sample1000_with_english.csv"
    # translate_transcription_file(str(input_csv), str(output_csv), tokenizer, model)

    print("\n  Step 3 Complete - Ready for Step 4 (Streamlit App)")
    print("=" * 55)