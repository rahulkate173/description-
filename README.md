# Multimodal Amazon Product Description Generator 🛍️📸

An AI-powered web application that automatically generates high-quality, SEO-optimized, and mobile-friendly product descriptions for Amazon listings. By leveraging a state-of-the-art vision-language model, the app takes a product image, name, and category as inputs to produce professional, engaging, and conversion-focused copy.

## 🚀 Live Demo

Check out the live application on Streamlit Cloud:  
**👉 [https://multimodaldescriptiongenerator173.streamlit.app/](https://multimodaldescriptiongenerator173.streamlit.app/)**

---

## ✨ Features

- **Multimodal Inputs:** Upload an image of your product, enter its title/name, and select or input its category.
- **Fine-Tuned Vision-Language Model:** Powered by a customized model fine-tuned on Amazon product description datasets.
  - **Base Model:** `HuggingFaceTB/SmolVLM2-500M-Video-Instruct` (by Hugging Face)
  - **PEFT Adapters (LoRA):** `RahulKate-173/smol-product-description-vlm-eval`
- **SEO & Mobile Optimized:** Specifically optimized for search discoverability and streamlined readability on mobile devices.
- **Interactive UI:** Built using Streamlit for a fast, responsive, and intuitive user experience.

---

## 🛠️ Tech Stack

- **Frontend/Application Framework:** Streamlit
- **Deep Learning & NLP/Vision:** PyTorch, Hugging Face Transformers, PEFT (Parameter-Efficient Fine-Tuning/LoRA), Accelerate, Pillow (PIL)
- **Programming Language:** Python 3

---

## 💻 Local Installation & Setup

If you would like to run the application locally on your machine, follow these steps:

### Prerequisite: Hugging Face Token
You will need a Hugging Face API Token (with access to the models if restricted/private).
- Create or copy your token from [Hugging Face Settings](https://huggingface.co/settings/tokens).

### 1. Clone the Repository
```bash
git clone <repository_url>
cd Amazon_product_description
```

### 2. Set Up a Virtual Environment
```bash
# Using Python's venv
python -m venv .venv

# Activate the virtual environment
# On Windows:
.venv\Scripts\activate
# On macOS/Linux:
source .venv/bin/activate
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

### 4. Configure Environment Variables
Create a `.env` file in the root directory and add your Hugging Face API key:
```env
HF_TOKEN=your_hugging_face_token_here
```

### 5. Run the Streamlit Application
```bash
streamlit run main.py
```
Open your browser and navigate to `http://localhost:8501` to use the application locally.

---

## 📊 Notebooks & Training
For details on how the model was trained, check the Jupyter Notebooks located in the `notebooks/` directory:
- `Fine_Tune_SMOLVLM_2_for_Vision_Tasks_using_Hugging_Face_Transformers_and_QLoRA.ipynb` — Covers the training process, data preparation, and QLoRA configuration.
- `Fine_Tune_SMOLVLM_2_for_Vision_Tasks_using_Hugging_Face_Transformers_and_QLoRA_EVal.ipynb` — Covers model evaluation, inference testing, and result metrics.
