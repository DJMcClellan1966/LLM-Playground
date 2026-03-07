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
    build_wordnet_message = None
    build_wordnet_message_type = "success"
    query_message = None
    query_message_type = "success"
    query_results = None
    query_rephrase = None
    query_rephrase_error = None
    query_neighborhood = None
    query_relation_path = None
    query_intent = None
    query_why_block = None
    query_grammar_block = None
    corpus_message = None
    corpus_message_type = "success"
    corpus_output = None

    if request.method == "POST":
        action = request.form.get("action")
        if action == "build":
            build_message, build_message_type = do_build(request)
        elif action == "build_wordnet":
            build_wordnet_message, build_wordnet_message_type = do_build_wordnet(request)
        elif action == "query":
            query_message, query_message_type, query_results, query_rephrase, query_rephrase_error, query_neighborhood, query_relation_path, query_intent, query_why_block, query_grammar_block = do_query(request)
        elif action == "tokenize":
            corpus_message, corpus_message_type, corpus_output = do_tokenize(request)
        elif action == "train":
            corpus_message, corpus_message_type, corpus_output = do_train(request)
        elif action == "generate":
            corpus_message, corpus_message_type, corpus_output = do_generate(request)
        elif action == "compare":
            corpus_message, corpus_message_type, corpus_output = do_compare(request)

    return render_template(
        "index.html",
        build_message=build_message,
        build_message_type=build_message_type,
        build_wordnet_message=build_wordnet_message,
        build_wordnet_message_type=build_wordnet_message_type,
        query_message=query_message,
        query_message_type=query_message_type,
        query_results=query_results,
        query_rephrase=query_rephrase,
        query_rephrase_error=query_rephrase_error,
        query_neighborhood=query_neighborhood,
        query_relation_path=query_relation_path,
        query_intent=query_intent,
        query_why_block=query_why_block,
        query_grammar_block=query_grammar_block,
        corpus_message=corpus_message,
        corpus_message_type=corpus_message_type,
        corpus_output=corpus_output,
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


def do_build_wordnet(req):
    """Build from WordNet; optionally tokenize."""
    output_json = (req.form.get("output_json") or "").strip()
    output_mdf = (req.form.get("output_mdf") or "").strip()
    also_tokenize = req.form.get("also_tokenize") == "on"
    tokenize_out_dir = (req.form.get("tokenize_out_dir") or "corpus").strip()
    if not output_json and not output_mdf:
        return "Specify at least Output JSON or Output MDF path.", "error"
    try:
        from corpus.wordnet_to_mdf import build_senses_and_relations, _ensure_wordnet
        import json
        _ensure_wordnet()
        senses, relations = build_senses_and_relations()
        payload = {"senses": senses, "relations": relations}
        messages = []
        if output_json:
            out = Path(output_json)
            out.parent.mkdir(parents=True, exist_ok=True)
            with open(out, "w", encoding="utf-8") as f:
                json.dump(payload, f, ensure_ascii=False, indent=2)
            messages.append(f"Wrote {out} ({len(senses)} senses, {len(relations)} relations).")
        if output_mdf:
            from mdf.writer import MDFWriter
            out = Path(output_mdf)
            out.parent.mkdir(parents=True, exist_ok=True)
            MDFWriter(senses, relations).write(out)
            messages.append(f"Wrote {out}.")
        if also_tokenize and output_json:
            from corpus.tokenize_corpus import run as tokenize_run
            tokenize_run(Path(output_json), Path(tokenize_out_dir))
            messages.append(f"Tokenized to {tokenize_out_dir}.")
        return " ".join(messages), "success"
    except Exception as e:
        return f"Build failed: {e}", "error"


def do_query(req):
    mdf_path = (req.form.get("mdf_path") or "").strip()
    query_text = (req.form.get("query_text") or "").strip()
    checkpoint_path = (req.form.get("checkpoint_path") or "").strip()
    corpus_dir = (req.form.get("corpus_dir") or "corpus").strip()
    use_sample = req.form.get("use_sample") == "on"
    if use_sample:
        sample_json = ROOT / "data" / "sample_dict.json"
        if not sample_json.is_file():
            return "Sample dictionary not found: data/sample_dict.json", "error", None, None, None, None, None, None, None, None
        try:
            import json
            from mdf.writer import MDFWriter
            with open(sample_json, encoding="utf-8") as f:
                data = json.load(f)
            out_mdf = ROOT / "out.dict.mdf"
            out_mdf.parent.mkdir(parents=True, exist_ok=True)
            MDFWriter(data["senses"], data["relations"]).write(out_mdf)
            mdf_path = str(out_mdf)
        except Exception as e:
            return f"Build sample failed: {e}", "error", None, None, None, None, None, None, None, None
    if not mdf_path:
        return "Enter .mdf file path.", "error", None, None, None, None, None, None, None, None
    inspect_sense_id_raw = (req.form.get("inspect_sense_id") or "").strip()
    if not query_text and not inspect_sense_id_raw:
        return "Enter query words or an Inspect sense ID.", "error", None, None, None, None, None, None, None, None
    p = Path(mdf_path)
    if not p.is_file():
        return f"Not a file: {mdf_path}", "error", None, None, None, None, None, None, None, None
    try:
        from mdf.reader import MDFReader
        from plane import Plane, query_with_intent
        grammar_path = ROOT / "data" / "grammar_symbols.json"
        grammar_map = None
        if grammar_path.is_file():
            try:
                import json as _json
                grammar_map = _json.loads(grammar_path.read_text(encoding="utf-8"))
            except Exception:
                pass
        with MDFReader(p) as reader:
            plane = Plane(reader)
            results = []
            rephrase_text = None
            rephrase_err = None
            relation_path = None
            intent_label = None
            why_block = None
            grammar_block = None
            if query_text:
                intent_result = query_with_intent(
                    plane, query_text, top_k=50, include_relations=True, include_explain=True, grammar_map=grammar_map
                )
                results = intent_result.get("results", [])
                relation_path = intent_result.get("relation_path")
                intent_label = intent_result.get("intent", "query")
                why_block = intent_result.get("why_block") or None
                grammar_block = intent_result.get("grammar_block") or None
                if results and checkpoint_path and Path(checkpoint_path).is_file() and corpus_dir:
                    from scripts.hybrid_query import rephrase_gloss
                    rephrase_text, rephrase_err = rephrase_gloss(
                        results[0]["gloss"], checkpoint_path, Path(corpus_dir)
                    )
            neighborhood = None
            if inspect_sense_id_raw:
                try:
                    sid = int(inspect_sense_id_raw)
                    sense = reader.get_sense(sid)
                    if sense:
                        word_form = reader.get_string(sense.get("word_form_string_id", 0))
                        gloss = plane.get_gloss(sid)
                        relations = []
                        for type_name, target_sid in plane.relations_from_named(sid):
                            target_sense = reader.get_sense(target_sid)
                            target_word = reader.get_string(target_sense.get("word_form_string_id", 0)) if target_sense else "?"
                            relations.append((type_name, target_word))
                        neighborhood = {"sense_id": sid, "word_form": word_form, "gloss": gloss, "relations": relations}
                except (ValueError, TypeError):
                    pass
            msg = f"Narrowed to {len(results)} sense(s)." if results else ("Neighborhood shown." if neighborhood else "No results.")
            msg_type = "error" if not results and not neighborhood else "success"
            if not results and not neighborhood and query_text:
                msg = "No senses found for that query."
            return msg, msg_type, results or None, rephrase_text, rephrase_err, neighborhood, relation_path, intent_label, why_block, grammar_block
    except Exception as e:
        return f"Query failed: {e}", "error", None, None, None, None, None, None, None, None


def do_tokenize(req):
    input_path = (req.form.get("tokenize_input") or "").strip()
    out_dir = (req.form.get("tokenize_out_dir") or "corpus").strip()
    if not input_path:
        return "Enter input JSON path.", "error", None
    p = Path(input_path)
    if not p.is_file():
        return f"Not a file: {input_path}", "error", None
    try:
        from corpus.tokenize_corpus import run as tokenize_run
        tokenize_run(p, Path(out_dir))
        return f"Tokenized to {out_dir}.", "success", None
    except Exception as e:
        return f"Tokenize failed: {e}", "error", str(e)


def do_train(req):
    corpus_dir = (req.form.get("train_corpus_dir") or "corpus").strip()
    save_path = (req.form.get("train_save_path") or "").strip()
    epochs = int(req.form.get("train_epochs") or "2")
    max_steps = int(req.form.get("train_max_steps") or "0")
    if not corpus_dir:
        return "Enter corpus directory.", "error", None
    try:
        from scripts.train_tiny_llm import run as train_run
        ok, msg = train_run(Path(corpus_dir), save_path=save_path, epochs=epochs, max_steps=max_steps)
        if ok:
            return msg, "success", msg
        return msg, "error", msg
    except Exception as e:
        return f"Train failed: {e}", "error", str(e)


def do_generate(req):
    checkpoint_path = (req.form.get("gen_checkpoint") or "").strip()
    corpus_dir = (req.form.get("gen_corpus_dir") or "corpus").strip()
    prompt = (req.form.get("gen_prompt") or "").strip()
    length = int(req.form.get("gen_length") or "40")
    if not checkpoint_path:
        return "Enter checkpoint path.", "error", None
    if not Path(checkpoint_path).is_file():
        return f"Not a file: {checkpoint_path}", "error", None
    try:
        from scripts.generate_tiny_llm import run as generate_run
        ok, text = generate_run(checkpoint_path, Path(corpus_dir), prompt=prompt, length=length)
        if ok:
            return "Generated.", "success", text
        return text, "error", text
    except Exception as e:
        return f"Generate failed: {e}", "error", str(e)


def do_compare(req):
    mdf_path = (req.form.get("compare_mdf") or "").strip()
    no_llm = req.form.get("compare_no_llm") == "on"
    out_path = (req.form.get("compare_out") or "").strip()
    try:
        from scripts.compare_plane_llm import run as compare_run
        if mdf_path and Path(mdf_path).is_file():
            p = Path(mdf_path)
        else:
            import json
            from mdf.writer import MDFWriter
            data_path = ROOT / "data" / "sample_dict.json"
            if not data_path.is_file():
                return "Enter .mdf path or ensure data/sample_dict.json exists.", "error", None
            with open(data_path, encoding="utf-8") as f:
                data = json.load(f)
            p = ROOT / "out.dict.mdf"
            MDFWriter(data["senses"], data["relations"]).write(p)
        out_p = Path(out_path) if out_path else None
        ok, output_text, err = compare_run(p, out_path=out_p, no_llm=no_llm)
        if not ok:
            return err or "Compare failed", "error", None
        return "Comparison complete.", "success", output_text
    except Exception as e:
        return f"Compare failed: {e}", "error", str(e)


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
