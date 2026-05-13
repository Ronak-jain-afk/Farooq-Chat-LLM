#!/usr/bin/env python3
import re
import argparse
from pathlib import Path

MEDIA_PATTERNS = [
    "<Media omitted>",
    "image omitted",
    "video omitted",
    "audio omitted",
    "sticker omitted",
    "GIF omitted",
    "document omitted",
    "Contact card omitted",
]

SYSTEM_PATTERNS = [
    r"Messages and calls are end-to-end encrypted.*",
    r"Your security code with .* changed.*",
    r".* was added",
    r".* left",
    r".* changed their phone number",
    r".* changed the group description",
    r".* changed the subject",
    r".* changed this group's icon",
    r"This message was deleted",
    r"You deleted this message",
]

TIMESTAMP_PATTERNS = [
    re.compile(r"^\[\d{1,2}/\d{1,2}/\d{2,4},?\s*\d{1,2}:\d{2}(?::\d{2})?\s*(?:[APap][Mm])?\s*\]"),
    re.compile(r"^\d{1,2}/\d{1,2}/\d{2,4},?\s*\d{1,2}:\d{2}(?:\s*[APap][Mm])?\s*-\s*"),
]

UNICODE_ARTIFACTS = {
    '\ufeff': '',
    '\u200e': '',
    '\u2018': "'",
    '\u2019': "'",
    '\u201c': '"',
    '\u201d': '"',
    '\u2026': '...',
    '\x00': '',
}


def clean_line(line):
    for old, new in UNICODE_ARTIFACTS.items():
        line = line.replace(old, new)
    return line


def extract_message(line):
    for pattern in TIMESTAMP_PATTERNS:
        match = pattern.match(line)
        if match:
            remaining = line[match.end():].strip()
            if remaining:
                colon_idx = remaining.find(': ')
                if colon_idx != -1:
                    return remaining[colon_idx + 2:].strip()
                return remaining
            return None
    return line.strip() if line.strip() else None


def is_media_line(line):
    stripped = line.strip()
    for pattern in MEDIA_PATTERNS:
        if stripped == pattern:
            return True
    return False


def is_system_line(line):
    for pattern in SYSTEM_PATTERNS:
        if re.match(pattern, line.strip()):
            return True
    return False


def merge_multiline(lines):
    merged = []
    current = None

    for line in lines:
        line = line.strip()
        if not line:
            if current is not None:
                merged.append(current)
                current = None
            continue

        has_timestamp = any(p.match(line) for p in TIMESTAMP_PATTERNS)

        if has_timestamp:
            if current is not None:
                merged.append(current)
            current = line
        else:
            if current is not None:
                current = current + " " + line
            else:
                current = line

    if current is not None:
        merged.append(current)

    return merged


def clean_chat(input_path, output_path):
    with open(input_path, 'r', encoding='utf-8', errors='replace') as f:
        raw_lines = f.readlines()

    lines_before = len(raw_lines)

    raw_lines = [clean_line(line) for line in raw_lines]

    merged_lines = merge_multiline(raw_lines)

    cleaned = []
    media_removed = 0
    system_removed = 0
    empty_removed = 0

    for line in merged_lines:
        msg = extract_message(line)
        if msg is None or not msg.strip():
            empty_removed += 1
            continue

        msg = msg.strip()

        if is_media_line(msg):
            media_removed += 1
            continue

        if is_system_line(msg):
            system_removed += 1
            continue

        cleaned.append(msg)

    final_lines = []
    blank_count = 0
    for line in cleaned:
        if not line:
            blank_count += 1
            if blank_count <= 1:
                final_lines.append(line)
        else:
            blank_count = 0
            final_lines.append(line)

    lines_after = len(final_lines)

    word_count = sum(len(l.split()) for l in final_lines)
    estimated_tokens = int(word_count * 1.3)

    with open(output_path, 'w', encoding='utf-8') as f:
        for line in final_lines:
            f.write(line + '\n')

    preview_path = Path(output_path).parent / f"{Path(output_path).stem}_preview.txt"
    with open(preview_path, 'w', encoding='utf-8') as f:
        for line in final_lines[:200]:
            f.write(line + '\n')

    print(f"\n{'='*50}")
    print("CHAT CLEANING SUMMARY")
    print(f"{'='*50}")
    print(f"Lines before cleaning:      {lines_before}")
    print(f"Lines after cleaning:      {lines_after}")
    print(f"Lines removed:             {lines_before - lines_after}")
    print(f"  - Media lines:            {media_removed}")
    print(f"  - System lines:           {system_removed}")
    print(f"  - Empty/filtered:         {empty_removed}")
    print(f"Estimated token count:     ~{estimated_tokens:,}")
    print(f"{'='*50}")
    print("\nFirst 5 lines:")
    for i, line in enumerate(final_lines[:5], 1):
        print(f"  {i}: {line[:80]}{'...' if len(line) > 80 else ''}")
    print("\nLast 5 lines:")
    for i, line in enumerate(final_lines[-5:], 1):
        print(f"  {i}: {line[:80]}{'...' if len(line) > 80 else ''}")
    print(f"\nPreview saved to: {preview_path}")


def main():
    parser = argparse.ArgumentParser(description="Clean WhatsApp chat export")
    parser.add_argument("--input", required=True, help="Input chat file")
    parser.add_argument("--output", required=True, help="Output cleaned file")
    args = parser.parse_args()

    clean_chat(args.input, args.output)


if __name__ == "__main__":
    main()
