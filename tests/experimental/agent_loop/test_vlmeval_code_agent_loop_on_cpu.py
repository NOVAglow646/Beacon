from pathlib import Path

from verl.experimental.agent_loop.vlmeval_code_agent_loop import RuntimeImageRegistry, SandboxSessionExecutor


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
