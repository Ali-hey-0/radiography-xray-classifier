from fastapi import FastAPI, File, UploadFile, Request
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
from model.model_loader import load_model
from model.predictor import predict_image
from model.gradcam import generate_gradcam
from model.utils import save_prediction_log
import pandas as pd
from fastapi.responses import HTMLResponse
from pathlib import Path
import shutil
import os



app = FastAPI()
templates = Jinja2Templates(directory="templates")
model = load_model()

@app.get("/", response_class=HTMLResponse)
async def form_page(request: Request):
    return templates.TemplateResponse("upload_form.html", {"request": request})


@app.get("/history", response_class=HTMLResponse)
async def show_history(request: Request):
    try:
        df = pd.read_csv("history/predictions.csv")
        table_html = df.to_html(classes="table", index=False, escape=False)
    except:
        table_html = "<p>No history found yet.</p>"

    return templates.TemplateResponse("history.html", {
        "request": request,
        "table": table_html
    })





@app.post("/predict")
async def predict_api(file: UploadFile = File(...)):
    result = predict_image(file.file, model)
    file.file.seek(0)  # برای Grad-CAM
    heatmap_filename = generate_gradcam(model, file.file, target_class=result["class_index"])
    result["heatmap_url"] = f"/static/heatmaps/{heatmap_filename}"
    

    # ✅ ذخیره در تاریخچه
    save_prediction_log(
        filename=file.filename,
        class_name=result["class_name"],
        confidence=result["confidence"],
        heatmap_path=result["heatmap_url"]
    )

    return result

    



@app.post("/predict_html", response_class=HTMLResponse)
async def predict_html(request: Request, file: UploadFile = File(...)):
    # 📁 ذخیره فایل آپلود شده برای نمایش مجدد در HTML
    uploads_dir = Path("static/uploads")
    uploads_dir.mkdir(parents=True, exist_ok=True)
    image_save_path = uploads_dir / file.filename
    with open(image_save_path, "wb") as f:
        shutil.copyfileobj(file.file, f)

    # 🔍 پیش‌بینی
    file.file.seek(0)
    result = predict_image(file.file, model)

    # 🎯 Grad-CAM
    file.file.seek(0)
    heatmap_filename = generate_gradcam(model, file.file, target_class=result["class_index"])
    heatmap_url = f"/static/heatmaps/{heatmap_filename}"

    # 📝 ذخیره در تاریخچه
    save_prediction_log(
        filename=file.filename,
        class_name=result["class_name"],
        confidence=result["confidence"],
        heatmap_path=heatmap_url
    )

    # 📦 ارسال داده‌ها به HTML
    result = {
        "class_name": result["class_name"],
        "confidence": float(result["confidence"]),
        "heatmap_path": heatmap_url,
        "input_image_url": f"/static/uploads/{file.filename}"
    }

    return templates.TemplateResponse("upload_form.html", {
        "request": request,
        "result": result
    })
