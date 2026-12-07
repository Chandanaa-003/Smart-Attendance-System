# Face Recognition Attendance Management System (Web App)

A web-based attendance management system built with **Next.js** (frontend) and **FastAPI** (backend) using **SQLite** and **OpenCV**.

## Project Structure
- `frontend/` — Next.js 15 + React 19 web application (runs on `http://localhost:3000`)
- `backend/` — FastAPI server (`fastapi_app.py`) with SQLite (`attendance.db`) and OpenCV face matching (runs on `http://127.0.0.1:5000`)

## How to Run Manually

### 1. Start the Backend (FastAPI — port `5000`)
```powershell
cd backend
python -m pip install -r requirements.txt
python fastapi_app.py
```
Interactive API docs are available at `http://127.0.0.1:5000/docs`.

### 2. Start the Frontend (Next.js — port `3000`)
```powershell
cd frontend
npm install
npm run dev
```
Open `http://localhost:3000` in your browser.
