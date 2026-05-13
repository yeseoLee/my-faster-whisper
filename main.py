from pathlib import Path
import argparse

from faster_whisper import WhisperModel
from tqdm import tqdm


AUDIO_DIR = Path("audios")
TEXT_DIR = Path("texts")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Transcribe an OPIc audio file with faster-whisper."
    )
    parser.add_argument(
        "name",
        help="Audio filename without extension. Example: 오픽051315",
    )
    parser.add_argument(
        "--model",
        default="large-v3",
        help="Whisper model name. Default: large-v3",
    )
    parser.add_argument(
        "--device",
        default="cuda",
        choices=["cuda", "cpu"],
        help="Device to use. Default: cuda",
    )
    parser.add_argument(
        "--compute-type",
        default="float16",
        help="Compute type. Example: float16, int8. Default: float16",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    audio_path = AUDIO_DIR / f"{args.name}.m4a"
    output_path = TEXT_DIR / f"{args.name}.txt"

    if not audio_path.exists():
        raise FileNotFoundError(f"Audio file not found: {audio_path}")

    TEXT_DIR.mkdir(parents=True, exist_ok=True)

    print(f"Input audio: {audio_path}")
    print(f"Output text: {output_path}")
    print(f"Model: {args.model}")
    print(f"Device: {args.device}")
    print(f"Compute type: {args.compute_type}")
    print("Loading model...")

    model = WhisperModel(
        args.model,
        device=args.device,
        compute_type=args.compute_type,
    )

    print("Model loaded.")
    print("Starting transcription...")

    segments, info = model.transcribe(
        str(audio_path),
        language="en",
        task="transcribe",
        beam_size=5,
        vad_filter=True,
        condition_on_previous_text=False,
    )

    print(f"Detected language: {info.language}")
    print(f"Audio duration: {info.duration:.2f} sec")

    with output_path.open("w", encoding="utf-8") as f:
        with tqdm(
            total=info.duration,
            unit="sec",
            desc="Transcribing",
        ) as pbar:
            last_end = 0.0

            for segment in segments:
                text = segment.text.strip()
                line = f"[{segment.start:.2f} - {segment.end:.2f}] {text}"

                print(line)
                f.write(line + "\n")
                f.flush()

                progress = max(0.0, segment.end - last_end)
                pbar.update(progress)
                last_end = segment.end

            if last_end < info.duration:
                pbar.update(info.duration - last_end)

    print(f"Saved transcript: {output_path}")


if __name__ == "__main__":
    main()