import os
import io
import base64
import sqlite3
from datetime import datetime, timedelta, timezone
from flask import Flask, render_template, request, redirect, url_for, session, jsonify
from werkzeug.security import generate_password_hash, check_password_hash
import tensorflow as tf
from PIL import Image
import numpy as np
from google import genai

# 台灣時區 (UTC+8)
TW_TZ = timezone(timedelta(hours=8))

def now_tw(fmt="%Y-%m-%d %H:%M:%S"):
    return datetime.now(TW_TZ).strftime(fmt)

# 判斷是否使用 PostgreSQL（Render 環境會自動有 DATABASE_URL）
DATABASE_URL = os.environ.get("DATABASE_URL")
USE_POSTGRES = bool(DATABASE_URL)

if USE_POSTGRES:
    import psycopg2
    from psycopg2.extras import RealDictCursor

# 初始化 Gemini（讀取環境變數 GEMINI_API_KEY）
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY")
gemini_client = genai.Client(api_key=GEMINI_API_KEY) if GEMINI_API_KEY else None

app = Flask(__name__)
app.secret_key = os.environ.get("SECRET_KEY", "ncnu-waste-secret-key-2026")
app.permanent_session_lifetime = timedelta(days=7)  # 記住登入狀態 7 天

DB_PATH = "waste_app.db"
CLASS_NAMES = ["PET", "carton", "glass"]

# 共用的暨南大學 & 埔里垃圾車點位資料
TRUCK_POINTS = [
    {
        "name": "暨南大學 - 學生宿舍區（示意）",
        "area": "暨南大學",
        "lat": 23.9532,
        "lng": 120.9275,
        "time": "請依校內總務處公告時段",
        "status": "定點清運 / 資源回收",
    },
    {
        "name": "暨南大學 - 學生活動中心周邊（示意）",
        "area": "暨南大學",
        "lat": 23.9516,
        "lng": 120.9301,
        "time": "請依校內總務處公告時段",
        "status": "定點清運 / 資源回收",
    },
    {
        "name": "暨南大學 - 科技學院周邊（示意）",
        "area": "暨南大學",
        "lat": 23.9498,
        "lng": 120.9332,
        "time": "請依校內總務處公告時段",
        "status": "定點清運 / 資源回收",
    },
    {
        "name": "埔里鎮 - 桃米里 / 台21線沿線（示意）",
        "area": "埔里鎮",
        "lat": 23.9455,
        "lng": 120.9395,
        "time": "週一、二、四、五、六 傍晚（依公所路線為準）",
        "status": "沿線清運",
    },
    {
        "name": "埔里鎮 - 埔里轉運站 / 中正路周邊（示意）",
        "area": "埔里鎮",
        "lat": 23.9658,
        "lng": 120.9675,
        "time": "週一、二、四、五、六 晚間（依公所路線為準）",
        "status": "沿線清運",
    },
    {
        "name": "埔里鎮 - 地理中心碑周邊（示意）",
        "area": "埔里鎮",
        "lat": 23.9735,
        "lng": 120.9788,
        "time": "週一、二、四、五、六 晚間（依公所路線為準）",
        "status": "沿線清運",
    },
]

# ===== 載入 TFLite 模型 =====
interpreter = tf.lite.Interpreter(model_path="model.tflite")
interpreter.allocate_tensors()
input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()


# ===== 資料庫連線與統一查詢工具 =====
def get_db():
    if USE_POSTGRES:
        url = DATABASE_URL.replace("postgres://", "postgresql://", 1)
        return psycopg2.connect(url, cursor_factory=RealDictCursor)
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def query_db(sql, params=(), fetch=None):
    """統一處理 SQLite(?) 與 PostgreSQL(%s) 的查詢"""
    if USE_POSTGRES:
        sql = sql.replace("?", "%s")
    with get_db() as conn:
        cur = conn.cursor()
        cur.execute(sql, params)
        if fetch == "one":
            result = cur.fetchone()
        elif fetch == "all":
            result = cur.fetchall()
        else:
            result = None
        conn.commit()
        return result


def init_db():
    print(f">>> DB MODE: {'PostgreSQL' if USE_POSTGRES else 'SQLite'}", flush=True)
    id_type = "SERIAL PRIMARY KEY" if USE_POSTGRES else "INTEGER PRIMARY KEY AUTOINCREMENT"
    query_db(f"""
        CREATE TABLE IF NOT EXISTS users (
            id {id_type},
            username TEXT UNIQUE NOT NULL,
            password_hash TEXT NOT NULL,
            classify_count INTEGER DEFAULT 0,
            created_at TEXT NOT NULL
        )
    """)
    query_db(f"""
        CREATE TABLE IF NOT EXISTS scores (
            id {id_type},
            user_id INTEGER,
            username TEXT NOT NULL,
            score INTEGER NOT NULL,
            played_at TEXT NOT NULL
        )
    """)
    query_db(f"""
        CREATE TABLE IF NOT EXISTS login_logs (
            id {id_type},
            user_id INTEGER NOT NULL,
            username TEXT NOT NULL,
            login_time TEXT NOT NULL
        )
    """)


init_db()


# ===== 1. 首頁：垃圾分類辨識 =====
@app.route("/", methods=["GET", "POST"])
def home():
    result = None
    image_data = None

    if request.method == "POST":
        image_file = request.files.get("image")

        if image_file and image_file.filename:
            try:
                image_bytes = image_file.read()
                image_data = base64.b64encode(image_bytes).decode("utf-8")

                image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
                image = image.resize((224, 224))
                image_array = np.array(image, dtype=np.float32)
                # 若訓練時有做 /255.0 正規化，請取消下面這行註解
                # image_array = image_array / 255.0
                image_array = np.expand_dims(image_array, axis=0)

                interpreter.set_tensor(input_details[0]["index"], image_array)
                interpreter.invoke()
                predictions = interpreter.get_tensor(output_details[0]["index"])

                predicted_index = int(np.argmax(predictions[0]))
                result = CLASS_NAMES[predicted_index]

                # 若已登入，幫會員累計辨識次數
                if "user_id" in session:
                    query_db(
                        "UPDATE users SET classify_count = classify_count + 1 WHERE id = ?",
                        (session["user_id"],),
                    )

            except Exception as e:
                result = f"Image processing failed: {e}"
                image_data = None

    user_stats = None
    if "user_id" in session:
        user_stats = query_db(
            "SELECT username, classify_count FROM users WHERE id = ?",
            (session["user_id"],),
            fetch="one",
        )

    return render_template(
        "index.html",
        result=result,
        image_data=image_data,
        user_stats=user_stats,
    )


# ===== 2. 限時垃圾分類小遊戲 =====
@app.route("/game")
def game():
    return render_template("game.html")


@app.route("/api/score", methods=["POST"])
def save_score():
    data = request.get_json(silent=True) or {}
    try:
        score = int(data.get("score", 0))
    except (TypeError, ValueError):
        return jsonify({"ok": False, "error": "分數格式錯誤"}), 400

    if score <= 0:
        return jsonify({"ok": False, "error": "分數必須大於 0"}), 400

    user_id = session.get("user_id")
    username = session.get("username") or (data.get("guest_name") or "匿名玩家").strip()[:16]
    if not username:
        username = "匿名玩家"

    now = now_tw("%Y-%m-%d %H:%M")
    query_db(
        "INSERT INTO scores (user_id, username, score, played_at) VALUES (?, ?, ?, ?)",
        (user_id, username, score, now),
    )

    return jsonify({"ok": True, "username": username, "score": score})


# ===== 3. 全站共用排行榜（所有人都看得到彼此） =====
@app.route("/leaderboard")
def leaderboard():
    top_scores = query_db(
        "SELECT username, score, played_at FROM scores ORDER BY score DESC, played_at ASC LIMIT 15",
        fetch="all",
    )
    top_classifiers = query_db(
        "SELECT username, classify_count FROM users WHERE classify_count > 0 ORDER BY classify_count DESC LIMIT 10",
        fetch="all",
    )
    return render_template(
        "leaderboard.html",
        top_scores=top_scores,
        top_classifiers=top_classifiers,
    )


# ===== 4. 會員系統（註冊 / 登入 / 登出 / 登入紀錄） =====
@app.route("/login", methods=["GET", "POST"])
def login():
    error = None
    if request.method == "POST":
        username = request.form.get("username", "").strip()
        password = request.form.get("password", "")

        user = query_db(
            "SELECT * FROM users WHERE username = ?",
            (username,),
            fetch="one",
        )

        if user and check_password_hash(user["password_hash"], password):
            session.permanent = True
            session["user_id"] = user["id"]
            session["username"] = user["username"]

            now = now_tw("%Y-%m-%d %H:%M:%S")
            query_db(
                "INSERT INTO login_logs (user_id, username, login_time) VALUES (?, ?, ?)",
                (user["id"], user["username"], now),
            )
            return redirect(url_for("home"))
        error = "帳號或密碼錯誤"

    return render_template("auth.html", mode="login", error=error)


@app.route("/register", methods=["GET", "POST"])
def register():
    error = None
    if request.method == "POST":
        username = request.form.get("username", "").strip()
        password = request.form.get("password", "")

        if len(username) < 2 or len(password) < 4:
            error = "帳號至少 2 個字，密碼至少 4 碼"
        else:
            existing = query_db(
                "SELECT id FROM users WHERE username = ?",
                (username,),
                fetch="one",
            )
            if existing:
                error = "這個帳號已經被註冊過了"
            else:
                now = now_tw("%Y-%m-%d %H:%M")
                query_db(
                    "INSERT INTO users (username, password_hash, created_at) VALUES (?, ?, ?)",
                    (username, generate_password_hash(password), now),
                )
                new_user = query_db(
                    "SELECT id, username FROM users WHERE username = ?",
                    (username,),
                    fetch="one",
                )
                session.permanent = True
                session["user_id"] = new_user["id"]
                session["username"] = new_user["username"]
                return redirect(url_for("home"))

    return render_template("auth.html", mode="register", error=error)


@app.route("/history")
def history():
    if "user_id" not in session:
        return redirect(url_for("login"))

    logs = query_db(
        "SELECT login_time FROM login_logs WHERE user_id = ? ORDER BY id DESC LIMIT 20",
        (session["user_id"],),
        fetch="all",
    )
    return render_template("history.html", logs=logs)


@app.route("/logout")
def logout():
    session.clear()
    return redirect(url_for("home"))


# ===== 5. 暨南大學 & 埔里垃圾車動態 + Gemini 查詢 =====
@app.route("/truck")
def truck():
    return render_template("truck.html")


@app.route("/api/trucks")
def api_trucks():
    return jsonify({"updated_at": now_tw("%Y-%m-%d %H:%M:%S"), "points": TRUCK_POINTS})


@app.route("/api/truck_chat", methods=["POST"])
def truck_chat():
    if not gemini_client:
        return jsonify({"reply": "尚未設定 GEMINI_API_KEY，請先在 Render 環境變數中設定。"}), 500

    data = request.get_json(silent=True) or {}
    user_msg = (data.get("message") or "").strip()[:100]
    if not user_msg:
        return jsonify({"reply": "請輸入你想查詢的問題！"}), 400

    current_time = now_tw("%Y-%m-%d %H:%M (%A)")
    prompt = f"""
你是「暨南大學與埔里垃圾車小幫手」，請使用繁體中文、簡短親切地回答使用者的問題。
現在的台灣時間是：{current_time}

以下是目前系統中已知的清運點位資料：
{TRUCK_POINTS}

規則：
1. 只能根據上述資料回答，如果使用者問到資料中沒有的細節或即時 GPS 位置，請誠實提醒他「目前僅提供示意點位與公告時段，實際位置請以校內總務處或公所公告為準」。
2. 回答控制在 3 句話以內，重點清楚。

使用者的問題：{user_msg}
"""
    try:
        response = gemini_client.models.generate_content(
            model="gemini-3.5-flash-lite",
            contents=prompt,
        )
        return jsonify({"reply": response.text})
    except Exception as e:
        return jsonify({"reply": f"Gemini 查詢發生錯誤：{e}"}), 500


if __name__ == "__main__":
    app.run(debug=True)
