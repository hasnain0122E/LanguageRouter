"""
Copy the trained model (outputs/model.json) into the web page (frontend/index.html).

The web page keeps its own copy of the model so that it works offline by double-click.
language_router.py calls this automatically after training. You can also run it alone:

    python src/update_frontend.py
"""
import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
START = "<script>window.MODEL = "
END = ";</script>"


def embed_model(model_path, html_path):
    model = json.loads(Path(model_path).read_text(encoding="utf-8"))
    html = Path(html_path).read_text(encoding="utf-8")

    start = html.find(START)
    if start == -1:
        print("Could not find the model inside", html_path, "- page left unchanged.")
        return
    end = html.find(END, start)

    model_js = json.dumps(model, ensure_ascii=False, separators=(",", ":"))
    html = html[:start] + START + model_js + html[end:]
    Path(html_path).write_text(html, encoding="utf-8")
    print("Web app updated with the new model:", Path(html_path).relative_to(PROJECT_ROOT))


if __name__ == "__main__":
    embed_model(PROJECT_ROOT / "outputs" / "model.json", PROJECT_ROOT / "frontend" / "index.html")
