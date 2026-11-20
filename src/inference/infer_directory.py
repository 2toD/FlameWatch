"""Predict each JPG, JPEG, and PNG under one directory independently."""

from inference_cli import run

if __name__ == "__main__":
    raise SystemExit(run(directory=True))
