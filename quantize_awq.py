from datasets import load_dataset
from awq import AutoAWQForCausalLM
from transformers import AutoTokenizer

model_path = '/tmp/torchtune/qwen2_5_0_5B/full_single_device/epoch_3'
quant_path = '/tmp/torchtune/qwen2_5_0_5B/full_single_device/epoch_3_awq_quantized'
quant_config = { "zero_point": True, "q_group_size": 128, "w_bit": 4, "version": "GEMM" }

# Load model
model = AutoAWQForCausalLM.from_pretrained(model_path)
tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)

def load_data(data_path: str = "data.jsonl", max_samples: int = 256):
	dataset = load_dataset("json", data_files=data_path, split="train")
	texts = []

	for idx, item in enumerate(dataset):
		if max_samples is not None and idx >= max_samples:
			break

		messages = item.get("messages")
		if messages and hasattr(tokenizer, "apply_chat_template"):
			text = tokenizer.apply_chat_template(
				messages,
				tokenize=False,
				add_generation_prompt=False,
			)
		elif "text" in item:
			text = item["text"]
		elif messages:
			text = "\n".join(
				f"{m.get('role', 'user')}: {m.get('content', '')}" for m in messages
			)
		else:
			continue

		text = text.strip()
		if text:
			texts.append(text)

	return texts


# Quantize
model.quantize(tokenizer, quant_config=quant_config, calib_data=load_data())

# Save quantized model
model.save_quantized(quant_path)
tokenizer.save_pretrained(quant_path)

print(f'Model is quantized and saved at "{quant_path}"')