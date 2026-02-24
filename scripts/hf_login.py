"""Login to HuggingFace using token from .env file."""
import os
from dotenv import load_dotenv
from huggingface_hub import login

load_dotenv()
token = os.getenv("HF_TOKEN", "")
if token and token.startswith("hf_"):
    login(token=token)
    print(f"✅ Logged in to HuggingFace (token: {token[:8]}...)")
else:
    print(f"❌ HF_TOKEN not found or invalid (length={len(token)})")
    print("   Set HF_TOKEN in .env file")
