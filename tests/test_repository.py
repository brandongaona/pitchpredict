"""Guards on files that must never change, and on what may be committed."""

# ruff: noqa: E501
import hashlib
import subprocess

import pytest

from src.config import PROJECT_ROOT

# SHA-256 with line endings normalised, because Git may convert them on checkout.
# These files are historical records. If this fails, restore the file: don't
# update the hash without the owner's approval.
FROZEN = {
    "reports/forward/forward_protocol.json": "6995a68989ad60ffbb172f3a1f619c14107ae8f3f7ff067dcabe69e86b371702",
    "reports/forward/v2_tuning.csv": "1c660571145f5977ffe98cd3f6df49e0ead574374621387d82d5d8af5eee396a",
    "reports/models/test_protocol.json": "b5a9c461a876567510f356441c149135fa220999e079b344836f7d3b9ca73196",
    "reports/models/test_results.json": "9034449f8ffe588ae4f174182a23b8b82e525daa3622b84af6d0f05b4802902e",
    "reports/predictions/prediction_log.csv": "2cde1ca1e3fd912d193ca6382fc537f191738fb44091875ac63f2b36a94fd9ea",
    "reports/predictions/predictions_20261218.csv": "2cde1ca1e3fd912d193ca6382fc537f191738fb44091875ac63f2b36a94fd9ea",
}


def normalised_sha256(relative: str) -> str:
    content = (PROJECT_ROOT / relative).read_bytes().replace(b"\r\n", b"\n")
    return hashlib.sha256(content).hexdigest()


@pytest.mark.parametrize("relative", FROZEN)
def test_registered_and_historical_records_are_unchanged(relative):
    assert normalised_sha256(relative) == FROZEN[relative]


def test_no_raw_data_models_or_secrets_are_tracked():
    result = subprocess.run(["git", "ls-files"], cwd=PROJECT_ROOT, capture_output=True, text=True)
    if result.returncode != 0:
        pytest.skip("not a git checkout")
    allowed = {"data/raw/download_manifest.json"}
    bad = [
        f
        for f in result.stdout.splitlines()
        if f not in allowed
        and (
            f.startswith("data/raw/")
            or f.endswith((".parquet", ".joblib", ".pkl", ".env", "secrets.toml"))
        )
    ]
    assert bad == []


def test_runtime_pins_match_the_full_requirements():
    def pins(name):
        lines = (PROJECT_ROOT / name).read_text(encoding="utf-8").splitlines()
        return {line.strip() for line in lines if line.strip() and not line.startswith("#")}

    assert pins("requirements-app.txt") <= pins("requirements.txt")
