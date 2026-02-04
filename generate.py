import argparse
from pathlib import Path

import torch
from omegaconf import OmegaConf
from safetensors.torch import load_file as safetensors_load
from transformers import AutoModelForCausalLM, AutoTokenizer


DEFAULT_SYSTEM_PROMPT = "You are a helpful assistant."


def _resolve_dtype(dtype_name: str, device: str) -> torch.dtype:
	if device == "cpu":
		return torch.float32

	name = (dtype_name or "").lower()
	if name in {"bf16", "bfloat16"}:
		if torch.cuda.is_available() and torch.cuda.is_bf16_supported():
			return torch.bfloat16
		return torch.float16
	if name in {"fp16", "float16"}:
		return torch.float16
	return torch.float32


def _find_checkpoint_file(output_dir: Path) -> Path:
	if (output_dir / "model.safetensors").exists():
		return output_dir / "model.safetensors"

	candidates = list(output_dir.rglob("*.safetensors"))
	if candidates:
		return max(candidates, key=lambda p: p.stat().st_mtime)

	candidates = list(output_dir.rglob("pytorch_model.bin"))
	if candidates:
		return max(candidates, key=lambda p: p.stat().st_mtime)

	raise FileNotFoundError(f"No checkpoint found in {output_dir}")


def _build_prompt(tokenizer, user_prompt: str, system_prompt: str) -> str:
	messages = [
		{"role": "system", "content": system_prompt},
		{"role": "user", "content": user_prompt},
	]
	if hasattr(tokenizer, "apply_chat_template"):
		return tokenizer.apply_chat_template(
			messages,
			tokenize=False,
			add_generation_prompt=True,
		)

	return (
		"<|im_start|>user\n"
		f"{user_prompt}\n"
		"<|im_end|>\n"
		"<|im_start|>assistant\n"
	)


def _load_model(
	base_model_dir: Path,
	finetuned_checkpoint: Path,
	dtype: torch.dtype,
	device: str,
):
	model_dir = finetuned_checkpoint.parent
	config_path = model_dir / "config.json"
	if config_path.exists():
		model = AutoModelForCausalLM.from_pretrained(
			str(model_dir),
			torch_dtype=dtype,
			device_map="auto" if device != "cpu" else None,
		)
		return model

	model = AutoModelForCausalLM.from_pretrained(
		str(base_model_dir),
		torch_dtype=dtype,
		device_map="auto" if device != "cpu" else None,
	)

	if finetuned_checkpoint.suffix == ".safetensors":
		state_dict = safetensors_load(str(finetuned_checkpoint))
		model.load_state_dict(state_dict, strict=False)
	else:
		state_dict = torch.load(str(finetuned_checkpoint), map_location="cpu")
		if isinstance(state_dict, dict) and "model" in state_dict:
			state_dict = state_dict["model"]
		model.load_state_dict(state_dict, strict=False)

	return model


def main() -> None:
	parser = argparse.ArgumentParser(description="Generate with a finetuned Qwen2.5 model.")
	parser.add_argument("--config", default="config.yaml", help="Path to torchtune config.")
	parser.add_argument("--prompt", required=True, help="User prompt to generate from.")
	parser.add_argument("--system", default=DEFAULT_SYSTEM_PROMPT, help="System prompt.")
	parser.add_argument("--checkpoint", default=None, help="Path to finetuned checkpoint file.")
	parser.add_argument("--max-new-tokens", type=int, default=256)
	parser.add_argument("--temperature", type=float, default=0.2)
	parser.add_argument("--top-p", type=float, default=0.9)
	parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
	args = parser.parse_args()

	cfg = OmegaConf.load(args.config)
	base_model_dir = Path(cfg.checkpointer.checkpoint_dir)
	output_dir = Path(cfg.output_dir)
	tokenizer_dir = base_model_dir

	finetuned_checkpoint = (
		Path(args.checkpoint) if args.checkpoint else _find_checkpoint_file(output_dir)
	)

	dtype = _resolve_dtype(getattr(cfg, "dtype", ""), args.device)

	tokenizer = AutoTokenizer.from_pretrained(
		str(tokenizer_dir),
		trust_remote_code=True,
	)
	model = _load_model(base_model_dir, finetuned_checkpoint, dtype, args.device)
	model.eval()

	prompt_text = _build_prompt(tokenizer, args.prompt, args.system)
	inputs = tokenizer(prompt_text, return_tensors="pt")
	input_ids = inputs["input_ids"].to(model.device)

	do_sample = args.temperature > 0
	with torch.no_grad():
		outputs = model.generate(
			input_ids=input_ids,
			max_new_tokens=args.max_new_tokens,
			do_sample=do_sample,
			temperature=args.temperature if do_sample else None,
			top_p=args.top_p if do_sample else None,
		)

	generated = outputs[0][input_ids.shape[1] :]
	text = tokenizer.decode(generated, skip_special_tokens=True)
	print(text.strip())


if __name__ == "__main__":
	main()
