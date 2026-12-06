from __future__ import annotations

import json

from edge6g import cli


def test_doctor_json_is_parseable(capsys):
    assert cli.main(["doctor", "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert "python" in payload
    assert isinstance(payload["presets"], list)


def test_bench_writes_results(capsys, tmp_path):
    code = cli.main(
        [
            "bench",
            "--device",
            "cpu",
            "--snr",
            "10",
            "--iters",
            "2",
            "--fft",
            "32",
            "--batch",
            "2",
            "--out",
            str(tmp_path),
        ]
    )
    assert code == 0
    data = json.loads((tmp_path / "results.json").read_text(encoding="utf-8"))
    assert data["rows"]
    row = data["rows"][0]
    for key in ("device", "dtype", "ms_step", "snr_db", "ls", "mmse"):
        assert key in row
    assert row["ls"] > 0
