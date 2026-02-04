import argparse
import json
from pathlib import Path


def extract_qa(messages):
    user_text = None
    assistant_text = None
    for msg in messages:
        role = msg.get("role")
        content = msg.get("content")
        if role == "user" and user_text is None:
            user_text = content
        elif role == "assistant" and assistant_text is None:
            assistant_text = content
        if user_text is not None and assistant_text is not None:
            break

    return user_text, assistant_text


def convert_file(input_path: Path, output_path: Path) -> None:
    with input_path.open("r", encoding="utf-8") as fin, output_path.open(
        "a", encoding="utf-8"
    ) as fout:
        for line_number, line in enumerate(fin, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Line {line_number} is not valid JSON") from exc

            messages = record.get("messages")
            if not isinstance(messages, list):
                raise ValueError(f"Line {line_number} missing 'messages' list")

            user_text, assistant_text = extract_qa(messages)
            if user_text is None or assistant_text is None:
                raise ValueError(
                    f"Line {line_number} missing user/assistant content"
                )

            out_record = {"input": user_text, "output": assistant_text}
            fout.write(json.dumps(out_record, ensure_ascii=False) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Convert chat-style JSONL to input/output JSONL format."
    )
    parser.add_argument(
        "--input",
        default="data.jsonl",
        help="Path to source JSONL file with messages.",
    )
    parser.add_argument(
        "--output",
        default="datasets-1AArW8iROpsD-custom-2026-01-29.jsonl",
        help="Path to output JSONL file with input/output fields.",
    )
    args = parser.parse_args()

    convert_file(Path(args.input), Path(args.output))


if __name__ == "__main__":
    main()