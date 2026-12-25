"""El notebook de entrenamiento es JSON nbformat 4 y no guarda secretos."""

import json
from pathlib import Path

NOTEBOOK = Path(__file__).resolve().parents[1] / "notebooks" / "train_rfdetr_tennis_ball.ipynb"


def test_training_notebook_is_valid_nbformat() -> None:
    payload = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    assert payload["nbformat"] == 4
    assert isinstance(payload["nbformat_minor"], int)
    cells = payload["cells"]
    assert isinstance(cells, list) and cells
    sources = []
    for cell in cells:
        assert cell["cell_type"] in {"markdown", "code"}
        source = cell["source"]
        text = "".join(source) if isinstance(source, list) else str(source)
        sources.append(text)
        if cell["cell_type"] == "code":
            assert "outputs" in cell
            assert cell.get("execution_count") is None
    joined = "\n".join(sources)
    assert "Apache-2.0" in joined
    assert "CC BY 4.0" in joined
    assert "rfdetr[plus]" in joined
    assert "ROBOFLOW_API_KEY" in joined
    assert "google.colab.userdata" in joined
    assert "RFDETRNano" in joined
    assert "rfdetr_nano_tennis_ball.pth" in joined
    assert "weights_path" in joined
    lowered = joined.lower()
    assert 'api_key="' not in lowered
    assert 'roboflow_api_key = "' not in lowered
