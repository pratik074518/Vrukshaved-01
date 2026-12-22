# VrukshaVed — Ayurvedic Plant Intelligence 🌿
### वृक्षवेद · ConvNeXt-Small + TTA · 80 Medicinal Species

---

## 📁 Project Structure

```
VrukshaVed/
├── app.py                          ← FastAPI backend (main server)
├── requirements.txt                ← Python dependencies
├── start.sh                        ← One-click startup script
├── model/
│   ├── leaf80_best_convnext_small.pth   ← ⭐ Place your model here!
│   └── leaf80_label_to_class.json      ← Class label mapping (included)
├── templates/
│   └── index.html                  ← Main HTML page
└── static/
    ├── css/style.css               ← Styling
    └── js/app.js                   ← Frontend JavaScript
```

---

## ⚡ Quick Start

### Step 1 — Place your model file
Copy `leaf80_best_convnext_small.pth` into the `model/` folder.
```
model/leaf80_best_convnext_small.pth   ✅
```

### Step 2 — Install dependencies
```bash
pip install -r requirements.txt
```

### Step 3 — Start the server
```bash
# Option A: Using the startup script (Linux/macOS)
chmod +x start.sh
./start.sh

# Option B: Direct Python
python app.py

# Option C: Uvicorn directly
uvicorn app:app --host 0.0.0.0 --port 8000
```

### Step 4 — Open your browser
```
http://localhost:8000
```

---

## 🔬 Technical Details

| Property | Value |
|---|---|
| **Architecture** | ConvNeXt-Small |
| **Classes** | 80 Medicinal Leaf Species |
| **Input size** | 224 × 224 px |
| **Dropout** | 0.4 |
| **TTA passes** | 5 |
| **Confidence threshold** | 70% |
| **Backend** | FastAPI + Uvicorn |
| **Device** | Auto (CUDA / CPU) |

### TTA Transforms Applied
1. **Original** — Resize 224×224, Normalize
2. **H-Flip** — Horizontal flip + Normalize
3. **Center Crop** — Resize 256→CenterCrop 224
4. **Random Crop** — Resize 256→RandomCrop 224
5. **Colour Jitter** — Brightness/Contrast variation

---

## 🌐 API Endpoints

| Endpoint | Method | Description |
|---|---|---|
| `/` | GET | Main website |
| `/api/predict` | POST | Upload leaf image → prediction |
| `/api/plants` | GET | List all 80 species |
| `/api/plant/{name}` | GET | Detailed plant info |
| `/api/health` | GET | Server health check |

### Example: Predict via curl
```bash
curl -X POST "http://localhost:8000/api/predict" \
     -F "file=@your_leaf.jpg"
```

### Example: Predict via Python
```python
import requests

with open("leaf.jpg", "rb") as f:
    r = requests.post("http://localhost:8000/api/predict",
                      files={"file": f})
print(r.json())
```

---

## ⚠️ Demo Mode
If the model file is not found, the server starts in **Demo Mode** — it returns plausible-looking (but random) predictions. All other features (UI, plant database, API) work normally.

---

## 📋 Requirements
- Python 3.9+
- 4 GB RAM minimum (8 GB recommended for CUDA)
- CUDA GPU (optional, CPU inference also works)

---

## 📚 Dataset
**Indian Medicinal Leaves Image Datasets**  
Pushpa B R, Shobha Rani (2023)  
DOI: [10.17632/748f8jkphb.3](https://doi.org/10.17632/748f8jkphb.3) · CC BY 4.0

---

## ⚕️ Disclaimer
For **educational purposes only**. Consult a qualified Ayurvedic practitioner before using any herbal remedy. Do not use AI predictions for medical diagnosis or treatment.
