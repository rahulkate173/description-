import streamlit as st
import torch
from transformers import AutoProcessor, AutoModelForMultimodalLM
from peft import PeftModel
from PIL import Image
import os
from dotenv import load_dotenv
load_dotenv()
# os.environ["HF_HOME"] = "D:/huggingface_cache"
HF_TOKEN = os.getenv("HF_TOKEN")

# If not found in environment variables, check Streamlit secrets
if not HF_TOKEN and "HF_TOKEN" in st.secrets:
    HF_TOKEN = st.secrets["HF_TOKEN"]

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

# --- 1. Load Model & Processor (Cached) ---
@st.cache_resource(show_spinner="Loading model into memory... This might take a minute.")
def load_model_and_processor():
    base_model_id = "HuggingFaceTB/SmolVLM2-500M-Video-Instruct"
    peft_model_id = "RahulKate-173/smol-product-description-vlm-eval"

    if torch.cuda.is_available():
        device = "cuda"
        torch_dtype = torch.bfloat16
        model_kwargs = {"torch_dtype": torch_dtype, "device_map": "auto"}
    else:
        device = "cpu"
        torch_dtype = torch.float32 
        model_kwargs = {"torch_dtype": torch_dtype}

    # Load processor and base model
    processor = AutoProcessor.from_pretrained(peft_model_id,token=HF_TOKEN)
    base_model = AutoModelForMultimodalLM.from_pretrained(
        base_model_id,
        token=HF_TOKEN,
        **model_kwargs
    )

    # Load PEFT adapters
    model = PeftModel.from_pretrained(base_model, peft_model_id)

    if device == "cpu":
        model = model.to(device)

    model.eval()
    return model, processor, device

# --- 2. Generation Function ---
def generate_description(product_name, category, image, model, processor, device):
    messages = [
        {
            "role": "system", 
            "content": [{"type": "text", "text": system_message}]
        },
        {
            "role": "user", 
            "content": [
                {"type": "text", "text": user_prompt.format(product=product_name, category=category)},
                {"type": "image"} 
            ]
        },
    ]
    
    # Apply Chat Template
    text = processor.apply_chat_template(
        messages, 
        add_generation_prompt=True
    )
    
    images = [[image]] 
    
    # Multimodal Tokenization
    inputs = processor(
        text=[text],
        images=images,
        padding=True,
        return_tensors="pt",
    )
    
    # Move inputs to active device
    inputs = inputs.to(model.device)

    stop_token_ids = [processor.tokenizer.eos_token_id]
    
    # Generate Output
    with torch.no_grad():
        generated_ids = model.generate(
            **inputs, 
            max_new_tokens=256, 
            top_p=1.0, 
            do_sample=True, 
            temperature=0.8, 
            eos_token_id=stop_token_ids
        )
        
    generated_ids_trimmed = [
        out_ids[len(in_ids):] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
    ]
    
    output_text = processor.batch_decode(
        generated_ids_trimmed, 
        skip_special_tokens=True, 
        clean_up_tokenization_spaces=False
    )
    
    return output_text[0]

# --- 3. Streamlit UI Layout ---
st.set_page_config(page_title="AI Product Describer", layout="centered")

st.title("🛒 Multimodal Product Description Generator")
st.markdown("Generate detailed product descriptions using fine-tuned **SmolVLM2** + PEFT adapters.")

# Initialize model
try:
    model, processor, current_device = load_model_and_processor()
except Exception as e:
    st.error(f"Error loading model: {e}")
    st.stop()

# Input columns
col1, col2 = st.columns(2)
with col1:
    prod_name = st.text_input("Product Name", placeholder="e.g. Iron Man Action Figure")
with col2:
    prod_category = st.text_input("Category", placeholder="e.g. Toys & Games")

# Image Uploader
uploaded_file = st.file_uploader("Upload Product Image", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    # Display the uploaded image
    pil_image = Image.open(uploaded_file).convert("RGB")
    st.image(pil_image, caption="Product Image", use_container_width=True)

# Generate Button
if st.button("✨ Generate Description", type="primary", use_container_width=True):
    if not prod_name or not prod_category or uploaded_file is None:
        st.warning("Please provide a Product Name, Category, and upload an Image to proceed.")
    else:
        with st.spinner(f"Running inference on {current_device.upper()}..."):
            try:
                result = generate_description(prod_name, prod_category, pil_image, model, processor, current_device)
                
                st.success("Generation Complete!")
                st.subheader("Generated Output:")
                st.write(result)
            except Exception as e:
                st.error(f"An error occurred during generation: {e}")