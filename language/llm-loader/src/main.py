import argparse
from loader import Loader
from converter import Converter
from utils import log_message, handle_errors
from utils.to_dictionary import to_dictionary


def main():
    parser = argparse.ArgumentParser(description="LLM Loader and Converter")
    parser.add_argument('--model-path', type=str, required=True, help='Path to the model or directory with vocab.jsonl')
    parser.add_argument('--output-path', type=str, default=None, help='Path to save the converted JSONL file (required if not using --dictionary-out)')
    parser.add_argument('--dictionary-out', type=str, default=None, help='Path to write dictionary JSON for language/MDF pipeline')
    parser.add_argument('--dictionary-top-k', type=int, default=0, help='If >0 and embeddings available, add see_also relations from top-k similar tokens')
    args = parser.parse_args()

    if not args.dictionary_out and not args.output_path:
        parser.error("Either --output-path or --dictionary-out must be provided.")

    log_message("Starting the LLM loading process.")
    loader = Loader()
    try:
        model = loader.load_model(args.model_path)
        if not loader.validate_model(model):
            log_message("Model validation failed.")
            return
        log_message("Model loaded and validated successfully.")

        if args.dictionary_out:
            vocab = model["vocab"]
            embeddings = model.get("embeddings")
            to_dictionary(
                vocab,
                args.dictionary_out,
                embeddings=embeddings,
                top_k=args.dictionary_top_k,
            )
            log_message(f"Dictionary written to {args.dictionary_out} ({len(vocab)} senses).")
            return

        converter = Converter()
        jsonl_data = converter.convert_to_jsonl(model)
        converter.save_jsonl(jsonl_data, args.output_path)
        log_message(f"Converted JSONL saved to {args.output_path}.")
    except Exception as e:
        handle_errors(e)


if __name__ == "__main__":
    main()
