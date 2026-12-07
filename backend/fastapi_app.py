"""FastAPI backend using SQLite and OpenCV (no TensorFlow or MongoDB required)."""

from __future__ import annotations

import base64
import io
import json
import os
import sqlite3
import time
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any

import bcrypt
import cv2
import numpy as np
from fastapi import FastAPI, Header, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from PIL import Image
from scipy.spatial.distance import cosine
import uvicorn

BASE_DIR = Path(__file__).resolve().parent
ROOT_DIR = BASE_DIR.parent
DB_PATH = BASE_DIR / "attendance.db"
THRESHOLD = float(os.getenv("THRESHOLD", "0.35"))

# Locate Haar cascade XML (prefer repo root, fallback to OpenCV's built-in data)
_LOCAL_CASCADE = ROOT_DIR / "haarcascade_frontalface_default.xml"
if _LOCAL_CASCADE.exists():
    CASCADE_PATH = str(_LOCAL_CASCADE)
elif hasattr(cv2, "data"):
    CASCADE_PATH = os.path.join(cv2.data.haarcascades, "haarcascade_frontalface_default.xml")
else:
    CASCADE_PATH = ""

_CascadeCls = getattr(cv2, "CascadeClassifier", None)
face_cascade = _CascadeCls(CASCADE_PATH) if (_CascadeCls and CASCADE_PATH) else None


# ---------------------------------------------------------------------------
# SQLite helpers
# ---------------------------------------------------------------------------

def get_conn() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn


def init_db() -> None:
    with get_conn() as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS auth_users (
                id TEXT PRIMARY KEY,
                username TEXT NOT NULL,
                email TEXT UNIQUE NOT NULL,
                password TEXT NOT NULL,
                userType TEXT NOT NULL DEFAULT 'student',
                status TEXT NOT NULL DEFAULT 'active',
                created_at REAL NOT NULL
            );

            CREATE TABLE IF NOT EXISTS auth_teachers (
                id TEXT PRIMARY KEY,
                username TEXT NOT NULL,
                email TEXT UNIQUE NOT NULL,
                password TEXT NOT NULL,
                userType TEXT NOT NULL DEFAULT 'teacher',
                employeeId TEXT NOT NULL,
                department TEXT,
                role TEXT NOT NULL DEFAULT 'teacher',
                status TEXT NOT NULL DEFAULT 'active',
                created_at REAL NOT NULL
            );

            CREATE TABLE IF NOT EXISTS students (
                id TEXT PRIMARY KEY,
                studentId TEXT UNIQUE NOT NULL,
                studentName TEXT NOT NULL,
                department TEXT NOT NULL,
                year TEXT NOT NULL,
                division TEXT NOT NULL,
                semester TEXT NOT NULL,
                email TEXT UNIQUE NOT NULL,
                phoneNumber TEXT NOT NULL,
                status TEXT NOT NULL DEFAULT 'active',
                embeddings TEXT NOT NULL,
                face_registered INTEGER NOT NULL DEFAULT 1,
                created_at REAL NOT NULL,
                updated_at REAL NOT NULL
            );

            CREATE TABLE IF NOT EXISTS attendance_sessions (
                id TEXT PRIMARY KEY,
                date TEXT,
                subject TEXT,
                department TEXT,
                year TEXT,
                division TEXT,
                created_at TEXT NOT NULL,
                finalized INTEGER NOT NULL DEFAULT 0,
                ended_at TEXT,
                students TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS demo_sessions (
                id TEXT PRIMARY KEY,
                created_at REAL NOT NULL,
                logs TEXT NOT NULL
            );
            """
        )


def _row_to_student(row: sqlite3.Row, include_embeddings: bool = False) -> dict[str, Any]:
    d = dict(row)
    d["_id"] = d.pop("id")
    d["face_registered"] = bool(d.get("face_registered", 1))
    if include_embeddings:
        d["embeddings"] = json.loads(d["embeddings"]) if d.get("embeddings") else []
    else:
        d.pop("embeddings", None)
    return d


# ---------------------------------------------------------------------------
# OpenCV face detection & lightweight embedding helpers
# ---------------------------------------------------------------------------

def decode_base64_image(image_b64: str) -> np.ndarray:
    if image_b64.startswith("data:"):
        image_b64 = image_b64.split(",", 1)[1]
    img = Image.open(io.BytesIO(base64.b64decode(image_b64))).convert("RGB")
    return np.array(img)


def detect_faces_rgb(rgb_image: np.ndarray) -> list[dict[str, Any]]:
    h_img, w_img = rgb_image.shape[:2]
    if face_cascade is not None and not face_cascade.empty():
        gray = cv2.cvtColor(rgb_image, cv2.COLOR_RGB2GRAY)
        gray = cv2.equalizeHist(gray)
        rects = face_cascade.detectMultiScale(
            gray, scaleFactor=1.1, minNeighbors=5, minSize=(50, 50)
        )
        faces: list[dict[str, Any]] = []
        for (x, y, w, h) in rects:
            x_i, y_i, w_i, h_i = int(x), int(y), int(w), int(h)
            face_rgb = rgb_image[y_i : y_i + h_i, x_i : x_i + w_i]
            faces.append({"box": [x_i, y_i, w_i, h_i], "face": face_rgb, "confidence": 0.99})
        return faces

    # Fallback when OpenCV build lacks CascadeClassifier: use centered face crop
    if w_img < 60 or h_img < 60:
        return []
    x_i, y_i = w_img // 4, h_img // 6
    w_i, h_i = max(w_img // 2, 50), max((2 * h_img) // 3, 50)
    face_rgb = rgb_image[y_i : y_i + h_i, x_i : x_i + w_i]
    return [{"box": [x_i, y_i, w_i, h_i], "face": face_rgb, "confidence": 0.9}]


def extract_embedding(face_rgb: np.ndarray) -> np.ndarray | None:
    try:
        gray = cv2.cvtColor(face_rgb, cv2.COLOR_RGB2GRAY)
        resized = cv2.resize(gray, (64, 64), interpolation=cv2.INTER_AREA)
        equalized = cv2.equalizeHist(resized).astype(np.float32) / 255.0
        vec = equalized.flatten()
        norm = np.linalg.norm(vec)
        if norm > 0:
            vec = vec / norm
        return vec
    except Exception:
        return None


def find_best_match(
    emb: np.ndarray, students: list[dict[str, Any]], threshold: float = THRESHOLD
) -> tuple[dict[str, Any] | None, float]:
    best: dict[str, Any] | None = None
    min_dist = float("inf")
    for student in students:
        stored_embeddings = student.get("embeddings") or []
        if not stored_embeddings:
            continue
        avg_emb = np.mean(np.array(stored_embeddings, dtype=np.float32), axis=0)
        d = float(cosine(emb, avg_emb))
        if d < min_dist:
            min_dist = d
            best = student
    return (best if min_dist < threshold else None), min_dist


# ---------------------------------------------------------------------------
# FastAPI app setup
# ---------------------------------------------------------------------------

app = FastAPI(title="Attendance Management System API (FastAPI)")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.on_event("startup")
def on_startup() -> None:
    init_db()


@app.get("/health")
def health_check() -> dict[str, Any]:
    return {
        "status": "healthy",
        "models_ready": True,
        "models_healthy": True,
        "backend": "fastapi-opencv-sqlite",
        "timestamp": time.time(),
    }


# ---------------------------------------------------------------------------
# Auth routes
# ---------------------------------------------------------------------------

@app.post("/api/signup")
async def api_signup(request: Request) -> JSONResponse:
    data = await request.json()
    username = data.get("username")
    email = data.get("email")
    password = data.get("password")
    user_type = data.get("userType", "student")

    if not all([username, email, password]):
        return JSONResponse({"success": False, "error": "All fields required"}, status_code=400)

    hashed_pw = bcrypt.hashpw(password.encode("utf-8"), bcrypt.gensalt()).decode("utf-8")
    uid = uuid.uuid4().hex
    now = time.time()

    with get_conn() as conn:
        if user_type == "teacher":
            employee_id = data.get("employeeId")
            department = data.get("department")
            if not employee_id:
                return JSONResponse(
                    {"success": False, "error": "Employee ID required for teachers"},
                    status_code=400,
                )
            existing = conn.execute(
                "SELECT id FROM auth_teachers WHERE email = ?", (email,)
            ).fetchone()
            if existing:
                return JSONResponse(
                    {"success": False, "error": f"Email already registered as {user_type}"},
                    status_code=400,
                )
            conn.execute(
                """
                INSERT INTO auth_teachers
                (id, username, email, password, userType, employeeId, department, role, status, created_at)
                VALUES (?, ?, ?, ?, 'teacher', ?, ?, 'teacher', 'active', ?)
                """,
                (uid, username, email, hashed_pw, employee_id, department, now),
            )
        else:
            existing = conn.execute(
                "SELECT id FROM auth_users WHERE email = ?", (email,)
            ).fetchone()
            if existing:
                return JSONResponse(
                    {"success": False, "error": f"Email already registered as {user_type}"},
                    status_code=400,
                )
            conn.execute(
                """
                INSERT INTO auth_users
                (id, username, email, password, userType, status, created_at)
                VALUES (?, ?, ?, ?, ?, 'active', ?)
                """,
                (uid, username, email, hashed_pw, user_type, now),
            )

    return JSONResponse({"success": True, "message": f"{user_type.capitalize()} registered successfully"})


@app.post("/api/signin")
async def api_signin(request: Request) -> JSONResponse:
    data = await request.json()
    email = data.get("email")
    password = data.get("password")
    user_type = data.get("userType", "student")

    if not all([email, password]):
        return JSONResponse({"success": False, "error": "Email and password required"}, status_code=400)

    table = "auth_teachers" if user_type == "teacher" else "auth_users"
    user_role = "teacher" if user_type == "teacher" else "student"

    with get_conn() as conn:
        user = conn.execute(f"SELECT * FROM {table} WHERE email = ?", (email,)).fetchone()
        if not user:
            return JSONResponse(
                {"success": False, "error": f"No {user_type} account found with this email"},
                status_code=401,
            )

        if not bcrypt.checkpw(password.encode("utf-8"), user["password"].encode("utf-8")):
            return JSONResponse({"success": False, "error": "Invalid password"}, status_code=401)

        if user["status"] == "inactive":
            return JSONResponse(
                {"success": False, "error": "Account is deactivated. Contact administrator."},
                status_code=401,
            )

        user_info: dict[str, Any] = {
            "_id": user["id"],
            "username": user["username"],
            "email": user["email"],
            "userType": user_type,
            "role": user_role,
        }

        student_record = conn.execute(
            "SELECT studentId, studentName, department FROM students WHERE email = ?", (email,)
        ).fetchone()

        if user_type == "teacher":
            user_info.update(
                {
                    "employeeId": user["employeeId"],
                    "department": user["department"],
                    "name": user["username"],
                }
            )
            if student_record:
                user_info["hasStudentRecord"] = True
                user_info["studentId"] = student_record["studentId"]
        elif student_record:
            user_info.update(
                {
                    "studentId": student_record["studentId"],
                    "studentName": student_record["studentName"],
                    "department": student_record["department"],
                    "hasStudentRecord": True,
                }
            )

    return JSONResponse(
        {
            "success": True,
            "message": f"Signed in successfully as {user_type}",
            "user": user_info,
            "userType": user_type,
        }
    )


@app.post("/api/logout")
def api_logout() -> dict[str, Any]:
    return {"success": True, "message": "Logged out successfully"}


@app.get("/api/user/profile")
def get_user_profile(
    x_user_email: str | None = Header(default=None),
    x_user_type: str = Header(default="student"),
) -> JSONResponse:
    if not x_user_email:
        return JSONResponse({"success": False, "error": "Unauthorized"}, status_code=401)

    table = "auth_teachers" if x_user_type == "teacher" else "auth_users"
    with get_conn() as conn:
        user = conn.execute(f"SELECT * FROM {table} WHERE email = ?", (x_user_email,)).fetchone()
    if not user:
        return JSONResponse({"success": False, "error": "User not found"}, status_code=404)

    profile = dict(user)
    profile["_id"] = profile.pop("id")
    profile.pop("password", None)
    return JSONResponse({"success": True, "user": profile})


@app.post("/api/switch-role")
async def switch_role(request: Request) -> dict[str, Any]:
    data = await request.json()
    return {"success": True, "userType": data.get("userType", "student")}


# ---------------------------------------------------------------------------
# Student registration & management routes
# ---------------------------------------------------------------------------

@app.post("/api/register-student")
async def register_student(request: Request) -> JSONResponse:
    data = await request.json()
    if not data:
        return JSONResponse({"success": False, "error": "Invalid JSON data"}, status_code=400)

    required_fields = [
        "studentName",
        "studentId",
        "department",
        "year",
        "division",
        "semester",
        "email",
        "phoneNumber",
        "images",
    ]
    for field in required_fields:
        if not data.get(field):
            return JSONResponse({"success": False, "error": f"{field} is required"}, status_code=400)

    images = data.get("images")
    if not isinstance(images, list) or len(images) != 5:
        return JSONResponse(
            {"success": False, "error": "Exactly 5 images are required"}, status_code=400
        )

    with get_conn() as conn:
        if conn.execute(
            "SELECT id FROM students WHERE studentId = ?", (data["studentId"],)
        ).fetchone():
            return JSONResponse(
                {"success": False, "error": "Student ID already exists"}, status_code=400
            )
        if conn.execute("SELECT id FROM students WHERE email = ?", (data["email"],)).fetchone():
            return JSONResponse(
                {"success": False, "error": "Email already registered"}, status_code=400
            )

        embeddings: list[list[float]] = []
        for idx, img_b64 in enumerate(images):
            try:
                rgb = decode_base64_image(img_b64)
            except Exception:
                return JSONResponse(
                    {"success": False, "error": f"Invalid image data at index {idx}"},
                    status_code=400,
                )

            faces = detect_faces_rgb(rgb)
            if len(faces) != 1:
                return JSONResponse(
                    {
                        "success": False,
                        "error": f"Ensure exactly one face in each image (failed at image {idx + 1})",
                    },
                    status_code=400,
                )

            emb = extract_embedding(faces[0]["face"])
            if emb is None:
                return JSONResponse(
                    {
                        "success": False,
                        "error": f"Failed to extract face features for image {idx + 1}",
                    },
                    status_code=500,
                )
            embeddings.append(emb.tolist())

        record_id = uuid.uuid4().hex
        now = time.time()
        conn.execute(
            """
            INSERT INTO students
            (id, studentId, studentName, department, year, division, semester, email, phoneNumber,
             status, embeddings, face_registered, created_at, updated_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 'active', ?, 1, ?, ?)
            """,
            (
                record_id,
                data["studentId"],
                data["studentName"],
                data["department"],
                str(data["year"]),
                data["division"],
                str(data["semester"]),
                data["email"],
                str(data["phoneNumber"]),
                json.dumps(embeddings),
                now,
                now,
            ),
        )

    return JSONResponse(
        {"success": True, "studentId": data["studentId"], "record_id": record_id}
    )


@app.get("/api/students/count")
def get_student_count() -> dict[str, Any]:
    with get_conn() as conn:
        count = conn.execute("SELECT COUNT(*) FROM students").fetchone()[0]
    return {"success": True, "count": count}


@app.get("/api/students/departments")
def get_departments() -> dict[str, Any]:
    with get_conn() as conn:
        rows = conn.execute("SELECT DISTINCT department FROM students").fetchall()
    departments = [r[0] for r in rows if r[0]]
    return {"success": True, "departments": departments, "count": len(departments)}


@app.get("/api/students")
def get_students(
    user_email: str | None = Query(default=None),
    department: str = Query(default=""),
    year: str = Query(default=""),
    search: str = Query(default=""),
    x_user_email: str | None = Header(default=None),
    x_user_type: str = Header(default="student"),
) -> JSONResponse:
    email = x_user_email or user_email
    if not email:
        return JSONResponse(
            {"success": False, "error": "User email required for authorization"}, status_code=401
        )
    if x_user_type != "student":
        return JSONResponse(
            {"success": False, "error": "Teachers should use /api/admin/students endpoint"},
            status_code=400,
        )

    sql = "SELECT * FROM students WHERE email = ?"
    params: list[Any] = [email]
    if department:
        sql += " AND department = ?"
        params.append(department)
    if year:
        sql += " AND year = ?"
        params.append(year)
    if search:
        sql += " AND (LOWER(studentName) LIKE ? OR LOWER(studentId) LIKE ?)"
        like = f"%{search.lower()}%"
        params.extend([like, like])
    sql += " ORDER BY studentName ASC"

    with get_conn() as conn:
        rows = conn.execute(sql, params).fetchall()
    students = [_row_to_student(r) for r in rows]
    return JSONResponse(
        {
            "success": True,
            "students": students,
            "count": len(students),
            "authorized_email": email,
            "user_type": x_user_type,
        }
    )


@app.get("/api/admin/students")
@app.get("/api/students/search")
@app.get("/api/teacher/students/search")
def search_students_teacher(
    studentId: str = Query(default=""),
    studentName: str = Query(default=""),
    department: str = Query(default=""),
    year: str = Query(default=""),
    division: str = Query(default=""),
    search: str = Query(default=""),
    x_user_type: str | None = Header(default=None),
    request: Request = None,  # type: ignore[assignment]
) -> JSONResponse:
    if request and "/teacher/" in str(request.url.path) and x_user_type != "teacher":
        return JSONResponse(
            {"success": False, "error": "Unauthorized: Teacher access required"}, status_code=403
        )

    sql = "SELECT * FROM students WHERE 1=1"
    params: list[Any] = []
    if studentId.strip():
        sql += " AND LOWER(studentId) LIKE ?"
        params.append(f"%{studentId.strip().lower()}%")
    if studentName.strip():
        sql += " AND LOWER(studentName) LIKE ?"
        params.append(f"%{studentName.strip().lower()}%")
    if search.strip():
        sql += " AND (LOWER(studentName) LIKE ? OR LOWER(studentId) LIKE ?)"
        like = f"%{search.strip().lower()}%"
        params.extend([like, like])
    if department.strip():
        sql += " AND department = ?"
        params.append(department.strip())
    if year.strip():
        sql += " AND year = ?"
        params.append(year.strip())
    if division.strip():
        sql += " AND division = ?"
        params.append(division.strip())
    sql += " ORDER BY studentName ASC LIMIT 50"

    with get_conn() as conn:
        rows = conn.execute(sql, params).fetchall()
    students = [_row_to_student(r) for r in rows]
    return JSONResponse({"success": True, "students": students, "count": len(students)})


@app.get("/api/students/stats")
def get_student_stats() -> dict[str, Any]:
    with get_conn() as conn:
        total = conn.execute("SELECT COUNT(*) FROM students").fetchone()[0]
        depts = conn.execute(
            "SELECT department, COUNT(*) as cnt FROM students GROUP BY department"
        ).fetchall()
    return {
        "success": True,
        "totalStudents": total,
        "byDepartment": {r["department"]: r["cnt"] for r in depts},
    }


def _find_student_by_any_id(conn: sqlite3.Connection, sid: str) -> sqlite3.Row | None:
    row = conn.execute("SELECT * FROM students WHERE id = ?", (sid,)).fetchone()
    if not row:
        row = conn.execute("SELECT * FROM students WHERE studentId = ?", (sid,)).fetchone()
    return row


@app.get("/api/students/{student_id}")
@app.get("/api/teacher/student/{student_id}")
def get_student_by_id(student_id: str) -> JSONResponse:
    with get_conn() as conn:
        row = _find_student_by_any_id(conn, student_id)
    if not row:
        return JSONResponse(
            {"success": False, "error": f"Student with ID '{student_id}' not found"},
            status_code=404,
        )
    return JSONResponse({"success": True, "student": _row_to_student(row)})


@app.put("/api/students/{student_id}")
@app.put("/api/update-student/{student_id}")
@app.put("/api/teacher/student/{student_id}")
async def update_student(student_id: str, request: Request) -> JSONResponse:
    data = await request.json()
    with get_conn() as conn:
        row = _find_student_by_any_id(conn, student_id)
        if not row:
            return JSONResponse({"success": False, "error": "Student not found"}, status_code=404)

        allowed = [
            "studentName",
            "studentId",
            "department",
            "year",
            "division",
            "semester",
            "email",
            "phoneNumber",
            "status",
        ]
        updates: list[str] = ["updated_at = ?"]
        params: list[Any] = [time.time()]
        for field in allowed:
            if field in data and data[field] is not None:
                updates.append(f"{field} = ?")
                params.append(str(data[field]))
        params.append(row["id"])
        conn.execute(f"UPDATE students SET {', '.join(updates)} WHERE id = ?", params)
        updated = conn.execute("SELECT * FROM students WHERE id = ?", (row["id"],)).fetchone()

    return JSONResponse({"success": True, "student": _row_to_student(updated)})


@app.delete("/api/students/{student_id}")
@app.delete("/api/delete-student/{student_id}")
@app.delete("/api/teacher/student/{student_id}")
def delete_student(student_id: str) -> JSONResponse:
    with get_conn() as conn:
        row = _find_student_by_any_id(conn, student_id)
        if not row:
            return JSONResponse({"success": False, "error": "Student not found"}, status_code=404)
        conn.execute("DELETE FROM students WHERE id = ?", (row["id"],))
    return JSONResponse({"success": True, "message": "Student deleted successfully"})


# ---------------------------------------------------------------------------
# Demo session & recognition routes
# ---------------------------------------------------------------------------

@app.post("/api/demo/recognize")
async def demo_recognize(request: Request) -> JSONResponse:
    start_time = time.time()
    data = await request.json()
    image_b64 = data.get("image", "")
    try:
        rgb = decode_base64_image(image_b64)
    except Exception:
        return JSONResponse({"success": False, "error": "Invalid base64 image"}, status_code=400)

    det_start = time.time()
    faces = detect_faces_rgb(rgb)
    det_time = time.time() - det_start

    if not faces:
        return JSONResponse(
            {
                "success": True,
                "faces": [],
                "processing_time": round(time.time() - start_time, 3),
                "detection_time": round(det_time, 3),
            }
        )

    with get_conn() as conn:
        rows = conn.execute("SELECT * FROM students WHERE embeddings IS NOT NULL").fetchall()
    students = [_row_to_student(r, include_embeddings=True) for r in rows]

    results: list[dict[str, Any]] = []
    for f in faces:
        emb_start = time.time()
        emb = extract_embedding(f["face"])
        emb_time = time.time() - emb_start
        if emb is None:
            results.append(
                {"match": None, "distance": None, "box": f["box"], "error": "Failed to extract embedding"}
            )
            continue

        search_start = time.time()
        best_match, min_dist = find_best_match(emb, students, THRESHOLD)
        search_time = time.time() - search_start

        if best_match:
            results.append(
                {
                    "match": {"user_id": best_match["studentId"], "name": best_match["studentName"]},
                    "distance": round(float(min_dist), 4),
                    "confidence": round((1 - min_dist) * 100, 1),
                    "box": f["box"],
                    "timing": {"embedding": round(emb_time, 3), "search": round(search_time, 3)},
                }
            )
        else:
            results.append(
                {
                    "match": None,
                    "distance": round(float(min_dist), 4) if np.isfinite(min_dist) else None,
                    "box": f["box"],
                    "timing": {"embedding": round(emb_time, 3), "search": round(search_time, 3)},
                }
            )

    total_time = time.time() - start_time
    return JSONResponse(
        {
            "success": True,
            "faces": results,
            "processing_time": round(total_time, 3),
            "detailed_timing": {"detection": round(det_time, 3), "total": round(total_time, 3)},
            "performance_info": {"models_preloaded": True, "cache_enabled": True},
        }
    )


@app.post("/api/demo/session")
def create_demo_session() -> dict[str, Any]:
    sid = uuid.uuid4().hex
    with get_conn() as conn:
        conn.execute(
            "INSERT INTO demo_sessions (id, created_at, logs) VALUES (?, ?, ?)",
            (sid, time.time(), "[]"),
        )
    return {"success": True, "session_id": sid}


@app.post("/api/demo/session/{session_id}/log")
async def log_demo_session(session_id: str, request: Request) -> JSONResponse:
    data = await request.json()
    with get_conn() as conn:
        row = conn.execute("SELECT logs FROM demo_sessions WHERE id = ?", (session_id,)).fetchone()
        if not row:
            return JSONResponse({"success": False, "error": "Session not found"}, status_code=404)
        logs = json.loads(row["logs"])
        logs.append({**data, "timestamp": time.time()})
        conn.execute("UPDATE demo_sessions SET logs = ? WHERE id = ?", (json.dumps(logs), session_id))
    return JSONResponse({"success": True})


@app.get("/api/demo/models/status")
@app.get("/api/attendance/models/status")
def models_status() -> dict[str, Any]:
    return {
        "success": True,
        "models_ready": True,
        "health_check": True,
        "detector": "opencv-haar-cascade" if face_cascade is not None else "opencv-center-crop",
        "recognizer": "opencv-normalized-gray",
    }


# ---------------------------------------------------------------------------
# Teacher attendance session & student attendance view routes
# ---------------------------------------------------------------------------

@app.post("/api/attendance/create_session")
async def create_attendance_session(request: Request) -> dict[str, Any]:
    data = await request.json()
    sql = "SELECT studentId, studentName FROM students WHERE 1=1"
    params: list[Any] = []
    if data.get("department"):
        sql += " AND department = ?"
        params.append(data["department"])
    if data.get("year"):
        sql += " AND year = ?"
        params.append(str(data["year"]))
    if data.get("division"):
        sql += " AND division = ?"
        params.append(data["division"])

    with get_conn() as conn:
        rows = conn.execute(sql, params).fetchall()
        session_students = [
            {
                "student_id": r["studentId"],
                "student_name": r["studentName"],
                "present": False,
                "marked_at": None,
            }
            for r in rows
        ]
        sid = uuid.uuid4().hex
        conn.execute(
            """
            INSERT INTO attendance_sessions
            (id, date, subject, department, year, division, created_at, finalized, ended_at, students)
            VALUES (?, ?, ?, ?, ?, ?, ?, 0, NULL, ?)
            """,
            (
                sid,
                data.get("date"),
                data.get("subject"),
                data.get("department"),
                str(data.get("year")) if data.get("year") else None,
                data.get("division"),
                datetime.now().isoformat(),
                json.dumps(session_students),
            ),
        )

    return {"session_id": sid, "students_count": len(session_students)}


@app.post("/api/attendance/end_session")
async def end_attendance_session(request: Request) -> JSONResponse:
    data = await request.json()
    session_id = data.get("session_id")
    if not session_id:
        return JSONResponse({"error": "Missing session_id"}, status_code=400)

    with get_conn() as conn:
        row = conn.execute(
            "SELECT * FROM attendance_sessions WHERE id = ?", (session_id,)
        ).fetchone()
        if not row:
            return JSONResponse({"error": "Session not found"}, status_code=404)

        session_students = json.loads(row["students"])
        present_count = sum(1 for s in session_students if s.get("present"))
        absent_count = sum(1 for s in session_students if not s.get("present"))
        conn.execute(
            "UPDATE attendance_sessions SET finalized = 1, ended_at = ? WHERE id = ?",
            (datetime.now().isoformat(), session_id),
        )

    return JSONResponse(
        {
            "success": True,
            "session_id": session_id,
            "present_count": present_count,
            "absent_count": absent_count,
        }
    )


@app.post("/api/attendance/real-mark")
async def mark_attendance(request: Request) -> JSONResponse:
    data = await request.json()
    session_id = data.get("session_id")
    image_b64 = data.get("image")
    if not session_id or not image_b64:
        return JSONResponse({"error": "Missing session_id or image"}, status_code=400)

    try:
        rgb = decode_base64_image(image_b64)
    except Exception:
        return JSONResponse({"error": "Invalid image data"}, status_code=400)

    faces = detect_faces_rgb(rgb)
    if not faces:
        return JSONResponse({"message": "No faces detected", "faces": []})

    with get_conn() as conn:
        session_row = conn.execute(
            "SELECT * FROM attendance_sessions WHERE id = ?", (session_id,)
        ).fetchone()
        if not session_row:
            return JSONResponse({"error": "Session not found"}, status_code=404)
        if session_row["finalized"]:
            return JSONResponse({"error": "Session already finalized"}, status_code=400)

        session_students: list[dict[str, Any]] = json.loads(session_row["students"])
        already_present = {
            s.get("student_id") for s in session_students if s.get("present") is True
        }

        student_rows = conn.execute("SELECT * FROM students WHERE embeddings IS NOT NULL").fetchall()
        students = [_row_to_student(r, include_embeddings=True) for r in student_rows]

        results: list[dict[str, Any]] = []
        now_iso = datetime.now().isoformat()

        for f in faces:
            emb = extract_embedding(f["face"])
            if emb is None:
                results.append(
                    {"match": None, "distance": None, "box": f["box"], "error": "Failed to extract embedding"}
                )
                continue

            best, min_d = find_best_match(emb, students, THRESHOLD)
            if best:
                sid = best["studentId"]
                sname = best["studentName"]
                already = sid in already_present
                if not already:
                    already_present.add(sid)
                    updated_existing = False
                    for entry in session_students:
                        if entry.get("student_id") == sid:
                            entry["present"] = True
                            entry["marked_at"] = now_iso
                            updated_existing = True
                            break
                    if not updated_existing:
                        session_students.append(
                            {
                                "student_id": sid,
                                "student_name": sname,
                                "present": True,
                                "marked_at": now_iso,
                            }
                        )

                results.append(
                    {
                        "match": {"user_id": sid, "name": sname},
                        "distance": round(float(min_d), 4),
                        "confidence": round((1 - min_d) * 100, 1),
                        "box": f["box"],
                        "already_marked": already,
                    }
                )
            else:
                results.append(
                    {
                        "match": None,
                        "distance": round(float(min_d), 4) if np.isfinite(min_d) else None,
                        "box": f["box"],
                    }
                )

        conn.execute(
            "UPDATE attendance_sessions SET students = ? WHERE id = ?",
            (json.dumps(session_students), session_id),
        )

    return JSONResponse({"success": True, "faces": results})


@app.get("/api/attendance")
def get_attendance(
    date: str | None = Query(default=None),
    department: str | None = Query(default=None),
    year: str | None = Query(default=None),
    division: str | None = Query(default=None),
    subject: str | None = Query(default=None),
    student_id: str | None = Query(default=None),
) -> JSONResponse:
    sess_sql = "SELECT * FROM attendance_sessions WHERE 1=1"
    sess_params: list[Any] = []
    if date:
        sess_sql += " AND date = ?"
        sess_params.append(date)
    if department:
        sess_sql += " AND department = ?"
        sess_params.append(department)
    if year:
        sess_sql += " AND year = ?"
        sess_params.append(str(year))
    if division:
        sess_sql += " AND division = ?"
        sess_params.append(division)
    if subject:
        sess_sql += " AND subject = ?"
        sess_params.append(subject)
    sess_sql += " ORDER BY created_at DESC LIMIT 1"

    roster_sql = "SELECT * FROM students WHERE 1=1"
    roster_params: list[Any] = []
    if department:
        roster_sql += " AND department = ?"
        roster_params.append(department)
    if year:
        roster_sql += " AND year = ?"
        roster_params.append(str(year))
    if division:
        roster_sql += " AND division = ?"
        roster_params.append(division)

    with get_conn() as conn:
        attendance_doc = conn.execute(sess_sql, sess_params).fetchone()
        roster = conn.execute(roster_sql, roster_params).fetchall() if roster_params else []

    session_students = json.loads(attendance_doc["students"]) if attendance_doc else []
    session_map = {s.get("student_id"): s for s in session_students}

    attendance_list: list[dict[str, Any]] = []
    seen: set[str] = set()

    for student in roster:
        sid = student["studentId"]
        if not sid or sid in seen:
            continue
        seen.add(sid)
        if student_id and sid != student_id:
            continue
        sess = session_map.get(sid)
        present = bool(sess.get("present")) if sess else False
        marked_at = sess.get("marked_at") if sess else None
        attendance_list.append(
            {
                "studentId": sid,
                "studentName": student["studentName"],
                "date": str(attendance_doc["date"]) if attendance_doc else str(date or ""),
                "subject": str(attendance_doc["subject"]) if attendance_doc else str(subject or ""),
                "department": str(attendance_doc["department"]) if attendance_doc else str(department or ""),
                "year": str(attendance_doc["year"]) if attendance_doc else str(year or ""),
                "division": str(attendance_doc["division"]) if attendance_doc else str(division or ""),
                "status": "present" if present else "absent",
                "markedAt": marked_at,
            }
        )

    for s in session_students:
        sid = s.get("student_id")
        if not sid or sid in seen:
            continue
        if student_id and sid != student_id:
            continue
        seen.add(sid)
        attendance_list.append(
            {
                "studentId": str(sid),
                "studentName": s.get("student_name"),
                "date": str(attendance_doc["date"]) if attendance_doc else "",
                "subject": str(attendance_doc["subject"]) if attendance_doc else "",
                "department": str(attendance_doc["department"]) if attendance_doc else "",
                "year": str(attendance_doc["year"]) if attendance_doc else "",
                "division": str(attendance_doc["division"]) if attendance_doc else "",
                "status": "present" if s.get("present") else "absent",
                "markedAt": s.get("marked_at"),
            }
        )

    total_students = len(roster)
    present_count = sum(1 for r in attendance_list if r.get("status") == "present")
    absent_count = max(total_students - present_count, 0)
    attendance_rate = round((present_count / total_students * 100) if total_students > 0 else 0, 1)

    return JSONResponse(
        {
            "success": True,
            "attendance": attendance_list,
            "stats": {
                "totalStudents": total_students,
                "presentToday": present_count,
                "absentToday": absent_count,
                "attendanceRate": attendance_rate,
            },
        }
    )


@app.get("/api/attendance/export")
def export_attendance(
    date: str | None = Query(default=None),
    department: str | None = Query(default=None),
    year: str | None = Query(default=None),
    division: str | None = Query(default=None),
    subject: str | None = Query(default=None),
) -> JSONResponse:
    res = get_attendance(date=date, department=department, year=year, division=division, subject=subject)
    body = json.loads(res.body.decode("utf-8"))
    export_data = [
        {
            "studentId": r["studentId"],
            "name": r["studentName"],
            "subject": r["subject"] or "N/A",
            "date": r["date"] or "N/A",
            "status": r["status"],
        }
        for r in body.get("attendance", [])
    ]
    return JSONResponse({"success": True, "data": export_data})


if __name__ == "__main__":
    uvicorn.run("fastapi_app:app", host="0.0.0.0", port=5000, reload=False)
