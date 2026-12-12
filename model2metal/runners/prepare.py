"""Files and launch instructions that live beyond the installer or uvx process."""
from __future__ import annotations

import re
import shlex
import shutil
import tempfile
from pathlib import Path
from typing import Any

from . import SCRIPTS


def stage_support(command: str, model_dir: Path) -> tuple[list[str], list[str]]:
    """Stage runner/patch code without any catalog, plans or keys."""
    if "model2metal." not in command:
        return [], []
    package = Path(__file__).resolve().parent.parent
    files = {"__init__.py": package / "__init__.py"}
    for source in (package / "patches").glob("*.py"):
        files["patches/" + source.name] = source
    match = re.search(r"-m model2metal\.runners\.(\w+)", command)
    if match:
        module = match[1]
        legacy = next((key for key, name in SCRIPTS.items() if name == module), None)
        if not legacy and module != "dit_2stage":
            raise ValueError(f"Unsupported runner module: {module}")
        files["runners/__init__.py"] = package / "runners/__init__.py"
        rel = f"runners/{module}.py"
        source = package / rel
        if not source.is_file() and legacy:
            source = package.parent / legacy
        files[rel] = source

    runtime = model_dir / ".m2m-runtime"
    written = []
    for rel, source in files.items():
        target = runtime / "model2metal" / rel
        if not target.resolve().is_relative_to(model_dir):
            raise ValueError("The support directory must stay inside the selected model folder.")
        target.parent.mkdir(parents=True, exist_ok=True)
        with source.open("rb") as stream, tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as tmp:
            shutil.copyfileobj(stream, tmp)
        Path(tmp.name).replace(target)
        written.append(str(target))
    return ["export PYTHONPATH=" + shlex.quote(str(runtime)) + '${PYTHONPATH:+:"$PYTHONPATH"}'], written


def media_launch(command: str, usage: dict[str, Any]) -> list[str]:
    """Give each run its own output folder. A benchmark with no artifact is a failure."""
    out = usage["output_file"]
    root = Path(usage["output_directory"])
    lines = [
        f"output_root={shlex.quote(str(root))}",
        'mkdir -p "$output_root"',
        'cd "$(mktemp -d "$output_root/run.XXXXXXXX")"',
    ]
    # Keep the user's prompt as one argument including spaces and punctuation.
    if "--prompt ..." in command:
        lines.append('prompt=${M2M_PROMPT:-"A quiet garden at sunrise, warm light, gentle breeze"}')
        command = command.replace("--prompt ...", '--prompt "$prompt"')
    elif " -c " not in command and "--prompt" not in command:
        lines.append('if [ -n "${M2M_PROMPT:-}" ]; then set -- --prompt "$M2M_PROMPT"; else set --; fi')
        command += ' "$@"'
    lines.extend([
        command,
        f'if [ ! -s {out} ]; then echo "No {out} was written. Check the engine output above." >&2; exit 1; fi',
        f'echo "Saved: $PWD/{out}"',
    ])
    return lines
