import modal
import io
import base64
import requests
import gc

def download_bria():
    from rembg import new_session
    new_session("bria-rmbg")

# Define our exact dependencies
image = modal.Image.debian_slim().pip_install(
    "rembg[cpu]==2.0.74", 
    "Pillow>=12.1.0", 
    "requests==2.31.0",
    "fastapi[standard]"
).run_function(download_bria)

app = modal.App("dyslexia-rembg-api")

PREDICTION_API_URL = "https://dibakarb-dyslexianoapi.hf.space/predict/"

@app.function(image=image, memory=2048, cpu=4.0) 
@modal.fastapi_endpoint(method="POST")
def process(data: dict):
    from rembg import remove, new_session
    from PIL import Image

    print("1. Received image from Flutter. Processing base64...")
    base64_str = data.get("image_base64")
    if not base64_str:
        return {"error": "No image provided"}
        
    if "," in base64_str:
        base64_str = base64_str.split(",")[1]
        
    img_bytes = base64.b64decode(base64_str)
    input_image = Image.open(io.BytesIO(img_bytes)).convert("RGB")
    
    print("2. Removing background with BRIA...")
    input_image.thumbnail((512, 512), Image.Resampling.LANCZOS)
    session = new_session("bria-rmbg")
    transparent_img = remove(input_image, session=session).convert("RGBA")
    
    black_bg = Image.new("RGBA", transparent_img.size, (0, 0, 0, 255))
    final_img = Image.alpha_composite(black_bg, transparent_img).convert("RGB")
    
    out_byte_arr = io.BytesIO()
    final_img.save(out_byte_arr, format='JPEG')
    out_bytes = out_byte_arr.getvalue()
    
    # --- THE SAFETY NET ---
    print("3. Sending clean image to Hugging Face API...")
    files = {"file": ("processed_image.jpg", out_bytes, "image/jpeg")}
    try:
        # Force it to give up if HF ghosts us for more than 60 seconds
        response = requests.post(PREDICTION_API_URL, files=files, timeout=60)
        response.raise_for_status() # Catches 500 Internal Server errors from HF
        prediction_result = response.json()
        print("4. Hugging Face replied successfully!")
    except Exception as e:
        print(f"FAILED: Hugging Face Error: {str(e)}")
        prediction_result = {"error": f"Hugging Face API failed: {str(e)}"}
        
    out_base64 = base64.b64encode(out_bytes).decode('utf-8')
    
    del input_image, transparent_img, black_bg, out_byte_arr
    gc.collect()
    
    print("5. Done! Sending final data back to Flutter.")
    return {
        "processed_image_base64": f"data:image/jpeg;base64,{out_base64}",
        "prediction": prediction_result
    }