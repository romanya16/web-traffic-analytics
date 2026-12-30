# Website Traffic Analytics

Stack: Streamlit (frontend) + FastAPI (backend) + SQLite (database) + scikit-learn (ML)

## Run steps
```
pip install -r requirements.txt
python generate_data.py                 # 1. DB create + dummy data
uvicorn backend:app --reload            # 2. Backend (terminal 1)
streamlit run app.py                    # 3. Frontend (terminal 2)
```
Dashboard: http://localhost:8501   |   API docs: http://127.0.0.1:8000/docs

## Files
| File | Work |
|---|---|
| database.py | SQLite table, load/insert |
| generate_data.py | Dummy data generate |
| backend.py | API + analysis + ML |
| app.py | Dashboard UI |
