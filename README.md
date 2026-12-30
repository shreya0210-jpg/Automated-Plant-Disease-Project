# Automated Plant Disease Detection

## Run the app (model included)
    pip install -r requirements.txt
    streamlit run app.py

## Reproduce training
    git clone https://github.com/spMohanty/PlantVillage-Dataset pv
    curl -L -o effb0.pth https://github.com/huggingface/pytorch-image-models/releases/download/v0.1-weights/efficientnet_b0_ra-3dd342df.pth
    mkdir -p models outputs
    python src/prepare.py pv
    python src/train.py effb0.pth   # re-run until it stops saying "paused"
    python src/baseline.py
    python src/evaluate.py          # same: re-run while "paused"
Delete `cache/` and `outputs/pred.json` before retraining.

## Deploy
- Streamlit Community Cloud: push this folder to GitHub, sign in at share.streamlit.io, create an app with `app.py`.
- Any Docker host: `docker build -t plant . && docker run -p 8501:8501 plant`
