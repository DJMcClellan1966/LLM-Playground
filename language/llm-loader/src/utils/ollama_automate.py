import subprocess
import json
import os


def ollama_show(model_name):
    result = subprocess.run(["ollama", "show", model_name], capture_output=True, text=True, encoding="utf-8", errors="replace")
    return result.stdout

def ollama_generate(model_name, prompt):
    result = subprocess.run(["ollama", "run", model_name, prompt], capture_output=True, text=True, encoding="utf-8", errors="replace")
    return result.stdout

def extract_metadata(model_name, out_path):
    meta = ollama_show(model_name)
    print(f"[INFO] Metadata for {model_name}:\n{meta}")
    file_path = os.path.join(out_path, f"{model_name}_meta.txt")
    with open(file_path, "w", encoding="utf-8") as f:
        if meta:
            f.write(meta)
        else:
            f.write("[ERROR] No metadata returned by Ollama CLI.\n")
    print(f"[INFO] Metadata written to {file_path}")

def generate_and_serialize(model_name, prompt, out_path):
    output = ollama_generate(model_name, prompt)
    print(f"[INFO] Output for prompt '{prompt}':\n{output}")
    file_path = os.path.join(out_path, f"{model_name}_output.jsonl")
    with open(file_path, "w", encoding="utf-8") as f:
        if output:
            f.write(json.dumps({"prompt": prompt, "output": output}) + "\n")
        else:
            f.write(json.dumps({"prompt": prompt, "output": "[ERROR] No output returned by Ollama CLI."}) + "\n")
    print(f"[INFO] Output written to {file_path}")


if __name__ == "__main__":
    out_path = os.path.join(os.path.dirname(__file__), '../../outputs')
    out_path = os.path.abspath(out_path)
    os.makedirs(out_path, exist_ok=True)
    model_name = "qwen2.5-coder:14b"
    prompt = "Hello world!"
    extract_metadata(model_name, out_path)
    generate_and_serialize(model_name, prompt, out_path)
