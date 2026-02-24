import os
import re
import torch
import json
import pandas as pd
import numpy as np
from tqdm import tqdm
from PIL import Image
from sklearn.metrics import cohen_kappa_score, accuracy_score
from transformers import AutoProcessor, AutoModelForCausalLM, BitsAndBytesConfig
from peft import PeftModel

def get_hf_token() -> str:
    """Lee el HF_TOKEN desde Kaggle Secrets o variable de entorno."""
    try:
        from kaggle_secrets import UserSecretsClient
        return UserSecretsClient().get_secret("HF_TOKEN")
    except Exception:
        token = os.environ.get("HF_TOKEN", "")
        if not token:
            raise RuntimeError("HF_TOKEN no encontrado. Añádelo en Kaggle Secrets o export HF_TOKEN=...")
        return token

# ==========================================
# CONFIGURATION
# ==========================================
BASE_MODEL_ID = "google/medgemma-1.5-4b-it"
ADAPTER_HUB_ID = "808Tecnologia/retinai-medgemma-curriculum"
VAL_DATA_PATH = "/kaggle/input/aptos2019-blindness-detection/train_images" # Localización en Kaggle
VAL_CSV_PATH = "/kaggle/input/aptos2019-blindness-detection/train.csv"
MAX_SAMPLES = 500  # Para una evaluación rápida, ajustar según necesidad

def load_evaluation_model(base_id, adapter_id, hf_token: str = None):
    print(f"Loading base model: {base_id}")
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
    )
    
    hf_token = hf_token or get_hf_token()
    processor = AutoProcessor.from_pretrained(base_id, token=hf_token)
    
    # Intentar cargar como Gemma3 si está disponible, sino AutoModel
    try:
        from transformers import Gemma3ForConditionalGeneration
        model_class = Gemma3ForConditionalGeneration
    except ImportError:
        model_class = AutoModelForCausalLM
        
    base_model = model_class.from_pretrained(
        base_id,
        quantization_config=bnb_config,
        device_map="auto",
        token=hf_token,      # ← REQUERIDO: medgemma es un repo privado/gated
        attn_implementation="eager",
    )
    
    print(f"Loading adapters from Hugging Face: {adapter_id}")
    model = PeftModel.from_pretrained(base_model, adapter_id, token=hf_token)
    model.eval()
    
    return model, processor

def predict_single(image_path, model, processor):
    """
    Realiza inferencia para una sola imagen.
    """
    try:
        image = Image.open(image_path).convert("RGB")
        prompt = [
            {
                "role": "user",
                "content": [
                    {"type": "image"},
                    {"type": "text", "text": "Eres un oftalmólogo experto en retina. Determina el grado de retinopatía diabética (0-4) en esta imagen."}
                ]
            }
        ]
        
        # Aplicar plantillas de chat
        text_prompt = processor.apply_chat_template(prompt, add_generation_prompt=True, tokenize=False)
        
        inputs = processor(text=text_prompt, images=image, return_tensors="pt").to(model.device)
        
        # Gemma3 requiere token_type_ids en batch, pero para inferencia singular suele manejarse internamente.
        # Si da error, inyectamos zeros:
        if "token_type_ids" not in inputs and hasattr(model.config, "model_type") and "gemma3" in model.config.model_type:
            inputs["token_type_ids"] = torch.zeros_like(inputs["input_ids"])

        with torch.no_grad():
            output = model.generate(
                **inputs,
                max_new_tokens=5,
                do_sample=False,
                use_cache=True
            )
        
        # Decodificar solo la respuesta
        full_text = processor.decode(output[0], skip_special_tokens=True)
        # Extraer el número (usualmente después de 'model\n')
        # Buscamos el último dígito 0-4
        import re
        matches = re.findall(r'[0-4]', full_text)
        if matches:
            return int(matches[-1])
        return 0 # Fallback
    except Exception as e:
        print(f"Error procesando {image_path}: {e}")
        return 0

def run_benchmark():
    if not os.path.exists(VAL_CSV_PATH):
        print(f"Error: No se encontró el dataset APTOS en {VAL_CSV_PATH}")
        return

    df = pd.read_csv(VAL_CSV_PATH)
    df = df.sample(min(len(df), MAX_SAMPLES), random_state=42)
    
    hf_token = get_hf_token()
    model, processor = load_evaluation_model(BASE_MODEL_ID, ADAPTER_HUB_ID, hf_token)
    
    y_true = []
    y_pred = []
    
    print(f"Iniciando evaluación sobre {len(df)} imágenes...")
    
    for _, row in tqdm(df.iterrows(), total=len(df)):
        img_id = row['id_code']
        label = row['diagnosis']
        img_path = os.path.join(VAL_DATA_PATH, f"{img_id}.png")
        
        if os.path.exists(img_path):
            pred = predict_single(img_path, model, processor)
            y_true.append(label)
            y_pred.append(pred)
            
    # Métricas
    qwk = cohen_kappa_score(y_true, y_pred, weights="quadratic")
    acc = accuracy_score(y_true, y_pred)
    
    print("\n" + "="*30)
    print(f"BENCHMARK RESULTS ({ADAPTER_HUB_ID})")
    print("="*30)
    print(f"Quadratic Weighted Kappa (QWK): {qwk:.4f}")
    print(f"Accuracy: {acc:.4f}")
    print("="*30)
    
    # Guardar resultados
    results = {
        "model": ADAPTER_HUB_ID,
        "qwk": qwk,
        "accuracy": acc,
        "samples": len(y_true)
    }
    with open("benchmark_results.json", "w") as f:
        json.dump(results, f, indent=4)

if __name__ == "__main__":
    run_benchmark()
