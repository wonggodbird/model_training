from fastapi import FastAPI, File, UploadFile, Request
from typing import List
from fastapi.responses import HTMLResponse, StreamingResponse, FileResponse
from fastapi.templating import Jinja2Templates
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from ultralytics import YOLO
from PIL import Image, UnidentifiedImageError
import io
import csv
import os
import re
import base64

app = FastAPI()

BASE_RUNS_DIR = "static/runs"
os.makedirs(os.path.join(BASE_RUNS_DIR, "full"), exist_ok=True)
os.makedirs(os.path.join(BASE_RUNS_DIR, "thumbs"), exist_ok=True)
app.mount("/static", StaticFiles(directory="static"), name="static")

templates = Jinja2Templates(directory="templates")
model = YOLO("runs/classify/train-2/weights/best.pt")

REPORT_FILE = "latest_report.csv"

class RejectionPayload(BaseModel):
    rejected_filenames: List[str]

def clean_filename(filename: str) -> str:
    cleaned = re.sub(r'[\\/*?:"<>|]', "", filename)
    cleaned = re.sub(r'\s+', "-", cleaned)
    return cleaned

@app.get("/", response_class=HTMLResponse)
async def home(request: Request):
    return templates.TemplateResponse(
        request=request, name="index.html",
        context={"result": None, "has_report": os.path.exists(REPORT_FILE)}
    )

@app.post("/predict", response_class=HTMLResponse)
async def predict(request: Request, file: UploadFile = File(...)):
    image_bytes = await file.read()
    image = Image.open(io.BytesIO(image_bytes))
    result = model(image)
    
    probs = result[0].probs
    class_id = probs.top1
    confidence = float(probs.top1conf)
    class_name = result[0].names[class_id]
    image_base64 = base64.b64encode(image_bytes).decode("utf-8")

    return templates.TemplateResponse(
        request=request, name="index.html",
        context={
            "result": class_name,
            "confidence": round(confidence * 100, 2),
            "image_data": image_base64,
            "has_report": os.path.exists(REPORT_FILE)
        }
    )

@app.post("/predict-folder", response_class=HTMLResponse)
async def predict_folder(request: Request, files: List[UploadFile] = File(...)):
    usable_count = 0
    non_usable_count = 0
    total = 0

    DIRS_TO_CLEAN = [os.path.join(BASE_RUNS_DIR, "full"), os.path.join(BASE_RUNS_DIR, "thumbs")]
    for directory in DIRS_TO_CLEAN:
        if not os.path.exists(directory):
            os.makedirs(directory, exist_ok=True)
            continue
        for filename in os.listdir(directory):
            filepath = os.path.join(directory, filename)
            try:
                if os.path.isfile(filepath):
                    os.unlink(filepath)
            except Exception:
                pass

    report_data = [["Filename", "Prediction", "Confidence (%)", "Status"]]

    for file in files:
        safe_filename = clean_filename(file.filename)
        full_save_path = os.path.join(BASE_RUNS_DIR, "full", safe_filename)
        thumb_save_path = os.path.join(BASE_RUNS_DIR, "thumbs", safe_filename)
        
        try:
            image_bytes = await file.read()
            image = Image.open(io.BytesIO(image_bytes))
            result = model(image)

            probs = result[0].probs
            class_id = probs.top1
            class_name = result[0].names[class_id]
            confidence = float(probs.top1conf)

            total += 1
            status = "PASS" if class_name == "good" else "FAIL"
            
            if class_name == "good":
                usable_count += 1
            else:
                non_usable_count += 1

            with open(full_save_path, "wb") as f:
                f.write(image_bytes)

            img_thumb = image.copy()
            if img_thumb.mode != "RGB":
                img_thumb = img_thumb.convert("RGB") 
            img_thumb.thumbnail((300, 300)) 
            img_thumb.save(thumb_save_path) 
            
            report_data.append([safe_filename, class_name.upper(), round(confidence * 100, 2), status])

        except UnidentifiedImageError:
            report_data.append([safe_filename, "N/A", 0.0, "ERROR: Invalid Image"]) 
        except Exception as e:
            print(f"❌ พังตอนประมวลผลไฟล์ {safe_filename}: {str(e)}") 
            report_data.append([safe_filename, "N/A", 0.0, f"ERROR: {str(e)}"])

    if total > 0:
        usable_percent = round((usable_count / total) * 100, 2)
        non_usable_percent = round((non_usable_count / total) * 100, 2)
    else:
        usable_percent = 0.0
        non_usable_percent = 0.0

    with open(REPORT_FILE, mode="w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerows(report_data)

    return templates.TemplateResponse(
        request=request, name="index.html",
        context={
            "total": total,
            "usable_count": usable_count,
            "non_usable_count": non_usable_count,
            "usable_percent": usable_percent,
            "non_usable_percent": non_usable_percent,
            "has_report": True
        }
    )

# 🛠️ แก้ไขสัญญาลักษณ์และการสรุปผล 3 ข้อลงในไฟล์ CSV ท้ายตาราง
@app.post("/download-report")
async def download_report(payload: RejectionPayload):
    if not os.path.exists(REPORT_FILE):
        return {"error": "ไม่พบรายงานพื้นฐานในระบบ"}

    output = io.StringIO()
    writer = csv.writer(output)
    writer.writerow(["Filename", "AI Prediction", "Confidence (%)", "AI Status", "Human Action", "Final Status"])
    
    total_records = 0
    total_rejects = len(payload.rejected_filenames)
    ai_good_count = 0
    human_good_count = 0

    with open(REPORT_FILE, mode="r", encoding="utf-8-sig") as f:
        reader = csv.reader(f)
        header = next(reader, None)
        
        for row in reader:
            if not row: continue
            filename, prediction, confidence, ai_status = row[0], row[1], row[2], row[3]
            if prediction == "N/A": continue
            total_records += 1
            
            if prediction == "GOOD": 
                ai_good_count += 1

            if filename in payload.rejected_filenames:
                human_action = "REJECTED"
                if ai_status == "PASS":
                    final_status = "FAIL (OVERRIDDEN)"
                else:
                    final_status = "PASS (OVERRIDDEN)"
                    human_good_count += 1 # เปลี่ยนจากเสียให้กลายเป็นดี
            else:
                human_action = "CONFIRMED"
                final_status = ai_status
                if ai_status == "PASS":
                    human_good_count += 1

            writer.writerow([filename, prediction, confidence, ai_status, human_action, final_status])

    ai_bad_count = total_records - ai_good_count
    human_bad_count = total_records - human_good_count
    match_count = total_records - total_rejects

    ai_good_pct = round((ai_good_count / total_records) * 100, 2) if total_records > 0 else 0.0
    ai_bad_pct = round((ai_bad_count / total_records) * 100, 2) if total_records > 0 else 0.0
    human_good_pct = round((human_good_count / total_records) * 100, 2) if total_records > 0 else 0.0
    human_bad_pct = round((human_bad_count / total_records) * 100, 2) if total_records > 0 else 0.0
    match_pct = round((match_count / total_records) * 100, 2) if total_records > 0 else 0.0

    # 🛠️ ยัดหัวข้อสรุปผล 3 ข้อลงไปล่างสุดของตาราง CSV ตามเงื่อนไขเป๊ะๆ
    writer.writerow([])
    writer.writerow(["สรุปผลการวิเคราะห์"])
    writer.writerow([f"1. โมเดลวิเคราะห์รูป -> ใช้ได้ {ai_good_count}รูป({ai_good_pct}%) / รูปใช้ไม่ได้ {ai_bad_count}รูป ({ai_bad_pct}%)"])
    writer.writerow([f"2. คนวิเคราะห์รูป -> ใช้ได้ {human_good_count}รูป({human_good_pct}%) / รูปใช้ไม่ได้ {human_bad_count}รูป ({human_bad_pct}%)"])
    writer.writerow([f"3. โมเดลวิเคราะห์ กับ คนวิเคราะห์รูป -> มีการวิเคราะห์ที่เหมือนกัน {match_pct}%"])

    output.seek(0)
    return StreamingResponse(
        io.BytesIO(output.getvalue().encode("utf-8-sig")),
        media_type="text/csv",
        headers={"Content-Disposition": "attachment; filename=final_classification_report.csv"}
    )

@app.get("/report", response_class=HTMLResponse)
async def view_report(request: Request):
    if not os.path.exists(REPORT_FILE):
        return HTMLResponse("<h1 style='color:red; text-align:center;'>❌ ยังไม่มีข้อมูล กรุณาวิเคราะห์โฟลเดอร์ก่อน</h1>")

    folder_results = []
    total = 0
    with open(REPORT_FILE, mode="r", encoding="utf-8-sig") as f:
        reader = csv.reader(f)
        header = next(reader, None)
        for row in reader:
            if not row: continue
            filename, prediction, confidence = row[0], row[1], row[2]
            if prediction == "N/A": continue
            total += 1
            
            folder_results.append({
                "id": total,
                "filename": filename,
                "thumb_url": f"/static/runs/thumbs/{filename}", 
                "full_url": f"/static/runs/full/{filename}",
                "prediction": prediction,
                "confidence": confidence
            })

    return templates.TemplateResponse(
        request=request, name="report.html",
        context={"folder_results": folder_results, "total": total}
    )