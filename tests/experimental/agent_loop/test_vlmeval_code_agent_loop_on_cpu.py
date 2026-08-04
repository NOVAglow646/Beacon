import subprocess
import sys
import textwrap
from pathlib import Path

from custom_examples.Beacon.vlmeval_code_runtime import RuntimeImageRegistry, SandboxSessionExecutor


def test_runtime_import_does_not_import_ray():
    script = textwrap.dedent(
        """
        import builtins

        original_import = builtins.__import__

        def reject_ray(name, *args, **kwargs):
            if name == "ray" or name.startswith("ray."):
                raise AssertionError(f"unexpected Ray import: {name}")
            return original_import(name, *args, **kwargs)

        builtins.__import__ = reject_ray

        from custom_examples.Beacon.vlmeval_code_runtime import (
            RuntimeImageRegistry,
            SandboxSessionExecutor,
            _extract_answer,
        )

        assert RuntimeImageRegistry
        assert SandboxSessionExecutor
        assert _extract_answer("<answer>2</answer>") == "2"
        """
    )

    subprocess.run([sys.executable, "-c", script], check=True)


def test_sandbox_relative_writes_go_to_output_dir(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    output_dir = tmp_path / "sandbox_outputs"
    executor = SandboxSessionExecutor(RuntimeImageRegistry(), output_dir=output_dir)

    try:
        result = executor.execute(
            "\n".join(
                [
                    "from pathlib import Path",
                    "Path('probe.txt').write_text('ok')",
                    "Path.cwd().name",
                ]
            )
        )
    finally:
        executor.close()

    assert result.error is None
    assert (output_dir / "probe.txt").read_text() == "ok"
    assert not (tmp_path / "probe.txt").exists()
    assert "sandbox_outputs" in result.text
