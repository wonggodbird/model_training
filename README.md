# model_training

ระบบตรวจสอบคุณภาพรูปมิเตอร์ (จำแนก `good` / `bad`) ด้วยโมเดล YOLO classification
ผ่านหน้าเว็บที่สร้างด้วย FastAPI

โมเดลที่ใช้งาน: `runs/classify/train-2/weights/best.pt`

## เริ่มต้นใช้งานครั้งแรก (First Run)

1. สร้าง Virtual Environment:

   ```bash
   python3 -m venv venv
   ```

2. เปิดใช้งาน (Activate):

   macOS / Linux:
   ```bash
   source venv/bin/activate
   ```

   Windows:
   ```powershell
   .\venv\Scripts\activate
   ```

   (เมื่อสำเร็จ คุณจะเห็นคำว่า `(venv)` ขึ้นมาอยู่หน้าชื่อ User ใน Terminal)

3. ติดตั้งแพ็กเกจที่จำเป็น:

   ```bash
   pip install -r requirements.txt
   ```

   > **หมายเหตุ:** `requirements.txt` พิน `torch==2.8.0` และ `numpy==2.0.2` ไว้ แต่บาง
   > environment (เช่น macOS + Python 3.12 ที่ผ่านการทดสอบ) หา `torch==2.8.0` ไม่เจอใน
   > index ที่ใช้ได้จริง และจะได้ `torch==2.2.2` แทน ซึ่ง **เข้ากันไม่ได้กับ numpy 2.x**
   > (จะเจอ error `RuntimeError: Numpy is not available` ตอนเรียก `/predict`)
   >
   > ถ้าเจอปัญหานี้ ให้ลงเวอร์ชันที่เข้ากันได้กับ numpy 1.x แทน:
   > ```bash
   > pip install "numpy==1.26.4" "opencv-python==4.9.0.80" "scipy==1.13.1"
   > ```

4. รันแอปพลิเคชัน:

   ```bash
   uvicorn app:app --reload
   ```

5. เปิดเบราว์เซอร์ไปที่ [http://127.0.0.1:8000](http://127.0.0.1:8000)

## หน้าเว็บ / Endpoints

| Method | Path | คำอธิบาย |
|---|---|---|
| GET | `/` | หน้าแรก อัปโหลดรูปเดี่ยวเพื่อทำนาย |
| POST | `/predict` | ทำนายรูปเดียว คืน `class_name` + `confidence` |
| POST | `/predict-folder` | ทำนายหลายไฟล์พร้อมกัน สร้าง thumbnail และรายงานสรุปที่ `latest_report.csv` |
| GET | `/report` | ดูผลสรุปจาก `latest_report.csv` พร้อมรูปตัวอย่าง |
| POST | `/download-report` | ดาวน์โหลดรายงานฉบับสมบูรณ์ (CSV) รวมผลตรวจสอบโดยคนที่ override ผลของโมเดล |

ไฟล์ที่อัปโหลดผ่าน `/predict-folder` จะถูกเก็บไว้ที่ `static/runs/full/` และ
`static/runs/thumbs/` (โฟลเดอร์นี้จะถูกล้างข้อมูลเก่าทุกครั้งที่เรียก endpoint นี้)

## อ้างอิง

- แนวทางการพัฒนา/ออกแบบ: https://gemini.google.com/app/fd8e0eb519bb1e00
