import os
import tempfile
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from gradio_client import Client, handle_file

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

HF_TOKEN = os.environ.get("HF_TOKEN")

@app.get("/")
def health_check():
    return {"status": "Virtual Try-On Backend is Live"}

@app.post("/api/try-on")
async def virtual_try_on(
    person_img: UploadFile = File(...),
    garment_img: UploadFile = File(...),
    garment_description: str = Form("A stylish garment")
):
    with tempfile.NamedTemporaryFile(delete=False, suffix=".jpg") as p_tmp, \
         tempfile.NamedTemporaryFile(delete=False, suffix=".jpg") as g_tmp:
        p_tmp.write(await person_img.read())
        g_tmp.write(await garment_img.read())
        person_path, garment_path = p_tmp.name, g_tmp.name

    try:
        client = Client("yisol/IDM-VTON", token=HF_TOKEN)
        result = client.predict(
            dict={"background": handle_file(person_path), "layers": [], "composite": None},
            garm_img=handle_file(garment_path),
            garment_des=garment_description,
            is_checked=True,
            is_checked_crop=False,
            denoise_steps=30,
            seed=42,
            api_name="/tryon"
        )
        return FileResponse(result[0], media_type="image/png")

    except Exception as primary_error:
        print(f"IDM-VTON busy ({primary_error}), trying fallback...")

    try:
        fallback_client = Client("Kwai-Kolors/Kolors-Virtual-Try-On", token=HF_TOKEN)
        result = fallback_client.predict(
            person_img=handle_file(person_path),
            garment_img=handle_file(garment_path),
            seed=0,
            randomize_seed=True,
            api_name="/tryon"
        )
        return FileResponse(result[0], media_type="image/png")

    except Exception as fallback_error:
        raise HTTPException(
            status_code=503,
            detail=f"Free GPU queues are currently full. Try again shortly. ({fallback_error})"
        )
