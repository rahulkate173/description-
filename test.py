import torch
from transformers import AutoProcessor, AutoModelForMultimodalLM
from peft import PeftModel
import os
from dotenv import load_dotenv
load_dotenv()
HF_TOKEN = os.getenv("HF_TOKEN")
# 1. Paths matching your setup
base_model_id = "HuggingFaceTB/SmolVLM2-500M-Video-Instruct"
peft_model_id = "RahulKate-173/smol-product-description-vlm-eval"

# 2. Determine device dynamically
if torch.cuda.is_available():
    device = "cuda"
    torch_dtype = torch.bfloat16
    # Keep your QLoRA model_kwargs for GPU execution if needed, 
    # but for pure inference, standard loading is cleaner.
    model_kwargs = {"torch_dtype": torch_dtype, "device_map": "auto"}
else:
    device = "cpu"
    torch_dtype = torch.float32  # CPU inference is most stable on float32
    model_kwargs = {"torch_dtype": torch_dtype}

# 3. Load the processor
processor = AutoProcessor.from_pretrained(peft_model_id)

# 4. Load the base model cleanly without forced 4-bit quantization on CPU
base_model = AutoModelForMultimodalLM.from_pretrained(
    base_model_id,
    token=HF_TOKEN,
    **model_kwargs,
)

# 5. Load your PEFT adapters on top
model = PeftModel.from_pretrained(base_model, peft_model_id)

# If on CPU, explicitly move the final merged state to CPU memory
if device == "cpu":
    model = model.to(device)

model.eval()

print(f"[INFO] Fine-tuned PEFT adapters loaded onto SmolVLM2 perfectly on {device.upper()}!")


# System message for the assistant
system_message = "You are an expert product description writer for Amazon."

# User prompt that combines the user query and the schema
user_prompt = """Create a Short Product description based on the provided <PRODUCT> and <CATEGORY> and image.
Only return description. The description should be SEO optimized and for a better mobile search experience.

<PRODUCT>
{product}
</PRODUCT>

<CATEGORY>
{category}
</CATEGORY>
"""


# Inference 
import requests
from PIL import Image

# 1. Test sample with Product Name, Category and Image
sample = {
    "product_name": "Hasbro Marvel Avengers-Serie Marvel Assemble Titan-Held, Iron Man, 30,5 cm Actionfigur",
    "category": "Toys & Games | Toy Figures & Playsets | Action Figures",
    "image": Image.open(requests.get("https://m.media-amazon.com/images/I/81+7Up7IWyL._AC_SY300_SX300_.jpg", stream=True).raw).convert("RGB")
}

def generate_description(sample, model, processor):
    # 2. Convert sample into messages structure matching your formatting step
    messages = [
        {
            "role": "system", 
            "content": [{"type": "text", "text": system_message}]
        },
        {
            "role": "user", 
            "content": [
                {"type": "text", "text": user_prompt.format(product=sample["product_name"], category=sample["category"])},
                {"type": "image"} # SmolVLM processor prefers a plain placeholder dict here
            ]
        },
    ]
    
    # 3. Apply Chat Template natively
    text = processor.apply_chat_template(
        messages, 
        add_generation_prompt=True
    )
    
    # 4. Extract the PIL images explicitly for the batch processor
    # Since process_vision_info relies on global variables from earlier cells, 
    # passing the sample image directly ensures a clean standalone batch execution.
    images = [[sample["image"]]] 
    
    # 5. Multimodal Tokenization
    inputs = processor(
        text=[text],
        images=images,
        padding=True,
        return_tensors="pt",
    )
    
    # Move inputs to your active T4 GPU device map
    inputs = inputs.to(model.device)

    # 6. Correct Stop Token IDs for SmolVLM2
    # SmolVLM2 uses '<end_of_utterance>' (ID: 49279) as its sequence terminator
    stop_token_ids = [processor.tokenizer.eos_token_id]
    
    # 7. Generate Output (with bfloat16 compatibility)
    with torch.no_grad():
        generated_ids = model.generate(
            **inputs, 
            max_new_tokens=256, 
            top_p=1.0, 
            do_sample=True, 
            temperature=0.8, 
            eos_token_id=stop_token_ids
        )
        
    # Trim prompt text prefix tokens from final generation sequence
    generated_ids_trimmed = [
        out_ids[len(in_ids) :] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
    ]
    
    output_text = processor.batch_decode(
        generated_ids_trimmed, 
        skip_special_tokens=True, 
        clean_up_tokenization_spaces=False
    )
    
    return output_text[0]

# Generate the fine-tuned description
description = generate_description(sample, model, processor)
print("MODEL OUTPUT >> \n")
print(description)