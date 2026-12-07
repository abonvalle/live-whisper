"""Pre-download an OpenAI Whisper model into the local cache."""

import argparse
import hashlib
import http.client
import os
import sys
import time
import urllib.error
import urllib.request

import whisper
from tqdm import tqdm


def sha256_file(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def fetch(url: str, partial: str, retries: int, timeout: int) -> None:
    """Download into `partial`, resuming from wherever a previous attempt stopped."""
    offset = os.path.getsize(partial) if os.path.isfile(partial) else 0
    if offset:
        print(f"Resuming download at {offset / 1e6:.0f} MB")

    attempt = 0
    while True:
        try:
            headers = {"Range": f"bytes={offset}-"} if offset else {}
            request = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(request, timeout=timeout) as response:
                if offset and response.status != 206:
                    print("Server ignored the resume request, starting over")
                    offset = 0

                length = int(response.headers.get("Content-Length") or 0)
                expected_end = offset + length if length else None
                with open(partial, "ab" if offset else "wb") as output:
                    with tqdm(
                        total=expected_end,
                        initial=offset,
                        ncols=80,
                        unit="iB",
                        unit_scale=True,
                        unit_divisor=1024,
                    ) as progress:
                        while True:
                            try:
                                chunk = response.read(1024 * 1024)
                            except http.client.IncompleteRead as e:
                                # keep whatever arrived before the connection died
                                chunk = e.partial or b""
                                if chunk:
                                    output.write(chunk)
                                    offset += len(chunk)
                                    progress.update(len(chunk))
                                raise ConnectionError("connection closed mid-transfer")
                            if not chunk:
                                break
                            output.write(chunk)
                            offset += len(chunk)
                            progress.update(len(chunk))
            if expected_end is not None and offset < expected_end:
                raise ConnectionError(
                    f"connection closed early, {expected_end - offset} bytes missing"
                )
            return
        except (urllib.error.URLError, OSError, http.client.HTTPException) as error:
            attempt += 1
            if attempt > retries:
                sys.exit(
                    f"Download failed after {attempt} attempts "
                    f"({offset / 1e6:.0f} MB fetched): {error}\n"
                    f"Nothing was lost: run the command again to resume from {partial}\n"
                    "If the CDN stays unreachable, retry later/on another network, or "
                    "pass --url with a mirror serving the identical file."
                )
            delay = min(2**attempt, 30)
            print(
                f"  {type(error).__name__}: {error}\n"
                f"  Retrying in {delay}s (resuming at {offset / 1e6:.0f} MB, "
                f"attempt {attempt}/{retries})"
            )
            time.sleep(delay)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model",
        default=os.getenv("WHISPER_MODEL", "turbo"),
        help="Model name, e.g. tiny.en, base, small, medium, large-v3, turbo (default: %(default)s)",
    )
    parser.add_argument(
        "--download-root",
        default=os.getenv("WHISPER_DOWNLOAD_ROOT"),
        help="Cache directory (default: ~/.cache/whisper)",
    )
    parser.add_argument(
        "--retries",
        type=int,
        default=10,
        help="Consecutive connection failures tolerated before giving up (default: %(default)s)",
    )
    parser.add_argument(
        "--timeout",
        type=int,
        default=60,
        help="Socket timeout in seconds (default: %(default)s)",
    )
    parser.add_argument(
        "--url",
        help="Download URL override, e.g. a mirror serving the same file (default: official CDN)",
    )
    parser.add_argument(
        "--sha256",
        help="Expected SHA-256 of the model file (default: the official hash for --model)",
    )
    args = parser.parse_args()

    if args.model not in whisper._MODELS:
        parser.error(
            f"unknown model {args.model!r}, choose from: {', '.join(whisper._MODELS)}"
        )

    url = args.url or whisper._MODELS[args.model]
    expected_sha256 = args.sha256 or whisper._MODELS[args.model].split("/")[-2]
    download_root = args.download_root or os.path.join(
        os.path.expanduser("~"), ".cache", "whisper"
    )
    target = os.path.join(download_root, os.path.basename(whisper._MODELS[args.model]))
    partial = f"{target}.part"

    if os.path.isfile(target):
        if sha256_file(target) == expected_sha256:
            print(f"Model {args.model!r} already cached: {target}")
            return
        print(f"Cached model {args.model!r} is incomplete or corrupt, re-downloading")

    os.makedirs(download_root, exist_ok=True)
    print(f"Downloading model {args.model!r} to {target}")

    attempts_left = 2  # start over once if the finished file fails verification
    while True:
        fetch(url, partial, args.retries, args.timeout)
        actual_sha256 = sha256_file(partial)
        if actual_sha256 == expected_sha256:
            break
        os.remove(partial)
        attempts_left -= 1
        if attempts_left == 0:
            sys.exit(
                "Download failed: SHA256 checksum mismatch "
                f"(expected {expected_sha256}, got {actual_sha256}), please retry"
            )
        print("Checksum mismatch, downloading again from scratch")

    os.replace(partial, target)
    print(f"Ready ({os.path.getsize(target) / 1e9:.2f} GB): {target}")


if __name__ == "__main__":
    main()
