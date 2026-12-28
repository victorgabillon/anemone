"""Stage one local ABI-specific binary in a new isolated directory, without pip."""

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import sysconfig
from pathlib import Path


def main() -> None:
    """Copy only the built artifact and smoke; run with site packages disabled."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("artifact", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    suffix = sysconfig.get_config_var("EXT_SUFFIX")
    artifact = args.artifact.resolve(strict=True)
    destination = args.destination.resolve()
    destination.mkdir()  # refuse an existing destination; no environment writes
    installed = destination / ("anemone_native_consumer" + suffix)
    shutil.copyfile(artifact, installed)
    shutil.copyfile(Path(__file__).with_name("smoke.py"), destination / "smoke.py")
    receipt = dict(
        python=sys.version,
        platform=sysconfig.get_platform(),
        artifact=installed.name,
        sha256=hashlib.sha256(installed.read_bytes()).hexdigest(),
        bytes=installed.stat().st_size,
        scope="local ABI-specific staging; no wheel, dependency install or publication",
    )
    # Neither a source checkout, site packages, Cargo nor a compiler is available
    # to this child. The standard-library loader opens only the staged binary.
    result = subprocess.run(
        [sys.executable, "-I", "-S", str(destination / "smoke.py"), str(installed)],
        cwd=destination,
        env={"PATH": "/usr/bin:/bin"},
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    receipt.update(
        returncode=result.returncode, stdout=result.stdout, stderr=result.stderr
    )
    (destination / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps(receipt, indent=2))
    result.check_returncode()


if __name__ == "__main__":
    main()
