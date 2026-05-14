# ANN Project Final Connected Version

This is the final connected project:

- React professional dashboard frontend
- FastAPI backend
- SANAD dataset
- TF-IDF baseline
- Feedforward ANN
- LSTM/RNN
- AraModernBERT Transformer
- GPU-aware training

## Run Backend

```cmd
cd backend
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
uvicorn main:app --reload
```

Backend URL:

```text
http://127.0.0.1:8000
```

## Run Frontend

Open a second terminal:

```cmd
cd frontend
npm install
npm run dev
```

Frontend URL:

```text
http://localhost:5173
```

## Best Settings for GTX 1650 Ti

For ANN:

```text
samples per class: 1000
epochs: 3
batch size: 32
```

For AraModernBERT:

```text
samples per class: 100
epochs: 1
BERT max length: 512
```

If CUDA memory error happens, reduce samples per class.
