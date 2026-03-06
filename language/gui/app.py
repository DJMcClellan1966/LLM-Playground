# Flask GUI: Build (desktop dict -> .mdf) and Query (plane narrow + glosses).
# Run from language/: python gui/app.py  -> http://127.0.0.1:5000

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from flask import Flask, render_template, request

app = Flask(__name__, template_folder="templates")


@app.route("/", methods=["GET", "POST"])
def index():
    build_message = None
    build_message_type = "success"
    query_message = None
    query_message_type = "success"
    query_results = None

    if request.method == "POST":
        action = request.form.get("action")
        if action == "build":
            build_message, build_message_type = do_build(request)
        elif action == "query":
            query_message, query_message_type, query_results = do_query(request)

    return render_template(
        "index.html",
        build_message=build_message,
        build_message_type=build_message_type,
        query_message=query_message,
        query_message_type=query_message_type,
        query_results=query_results,
    )


def do_build(req):
    vocab = (req.form.get("vocab") or "").strip()
    definitions = (req.form.get("definitions") or "").strip()
    graph = (req.form.get("graph") or "").strip()
    output_mdf = (req.form.get("output_mdf") or "").strip()
    if not all([vocab, definitions, graph, output_mdf]):
        return "Fill all Build fields (vocab, definitions, graph, output .mdf path).", "error"
    vp, dp, gp, op = Path(vocab), Path(definitions), Path(graph), Path(output_mdf)
    if not vp.is_file():
        return f"Not a file: {vocab}", "error"
    if not dp.is_file():
        return f"Not a file: {definitions}", "error"
    if not gp.is_file():
        return f"Not a file: {graph}", "error"
    try:
        from convert_desktop_dict import convert
        from mdf.writer import MDFWriter
        senses, relations = convert(vp, dp, gp)
        if not senses:
            return "No senses produced (no headwords in both definitions and vocabulary?).", "error"
        op.parent.mkdir(parents=True, exist_ok=True)
        writer = MDFWriter(senses, relations)
        writer.write(op)
        return f"Built {op}. {len(senses)} senses, {len(relations)} relations.", "success"
    except Exception as e:
        return f"Build failed: {e}", "error"


def do_query(req):
    mdf_path = (req.form.get("mdf_path") or "").strip()
    query_text = (req.form.get("query_text") or "").strip()
    if not mdf_path:
        return "Enter .mdf file path.", "error", None
    if not query_text:
        return "Enter query words.", "error", None
    p = Path(mdf_path)
    if not p.is_file():
        return f"Not a file: {mdf_path}", "error", None
    try:
        from mdf.reader import MDFReader
        from plane.plane import Plane
        reader = MDFReader(p)
        try:
            plane = Plane(reader)
            words = [w.strip() for w in query_text.split() if w.strip()]
            narrowed = plane.narrow_by_context(words)
            results = []
            for sid in sorted(narrowed):
                gloss = plane.get_gloss(sid)
                results.append((sid, gloss))
            if not results:
                return "No senses found for that query.", "error", None
            return f"Narrowed to {len(results)} sense(s).", "success", results
        finally:
            reader.close()
    except Exception as e:
        return f"Query failed: {e}", "error", None


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
