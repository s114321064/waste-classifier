import os
import io
import base64
import sqlite3
from datetime import datetime
from flask import Flask, render_template, request, redirect, url_for, session, jsonify
from werkzeug.security import generate_password_hash, check_password_hash
import tensorflow as tf
from PIL import Image
import numpy as np
import os
import sqlite3

DATABASE_URL = os.environ.get("DATABASE_URL")
USE_POSTGRES = bool(DATABASE_URL)

if USE_POSTGRES:
    import psycopg2
    from psycopg2.extras import RealDictCursor

app = Flask(__name__)
from datetime import timedelta  

app.permanent_session_lifetime = timedelta(days=7)  # 登入狀態保留 7 天
from datetime import timedelta  # 記得加在檔案最上面的 import 區

app.permanent_session_lifetime = timedelta(days=7)  # 登入狀態保留 7 天
app.secret_key = os.environ.get("SECRET_KEY", "ncnu-waste-secret-key-2026")

DB_PATH = "waste_app.db"
CLASS_NAMES = ["PET", "carton", "glass"]

# ===== 載入 TFLite 模型 =====
interpreter = tf.lite.Interpreter(model_path="model.tflite")
interpreter.allocate_tensors()
input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()


# ===== 資料庫初始化 =====
def get_db():
    if USE_POSTGRES:
        # Render 提供的網址有時是 postgres://，psycopg2 需要 postgresql://
        url = DATABASE_URL.replace("postgres://", "postgresql://", 1)
        return psycopg2.connect(url, cursor_factory=RealDictCursor)
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def query_db(sql, params=(), fetch=None):
    """統一處理 SQLite(?) 與 PostgreSQL(%s) 的查詢輔助函式"""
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


# ===== 1. 首頁：AI 垃圾分類辨識 =====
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

                
                if "user_id" in session:
                    with get_db() as conn:
                        conn.execute(
                            "UPDATE users SET classify_count = classify_count + 1 WHERE id = ?",
                            (session["user_id"],),
                        )
                        conn.commit()

            except Exception as e:
                result = f"Image processing failed: {e}"
                image_data = None

    user_stats = None
    if "user_id" in session:
        with get_db() as conn:
            user_stats = conn.execute(
                "SELECT username, classify_count FROM users WHERE id = ?",
                (session["user_id"],),
            ).fetchone()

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

    now = datetime.now().strftime("%Y-%m-%d %H:%M")
    with get_db() as conn:
        conn.execute(
            "INSERT INTO scores (user_id, username, score, played_at) VALUES (?, ?, ?, ?)",
            (user_id, username, score, now),
        )
        conn.commit()

    return jsonify({"ok": True, "username": username, "score": score})


# ===== 3. 排行榜 =====
@app.route("/leaderboard")
def leaderboard():
    with get_db() as conn:
        top_scores = conn.execute(
            "SELECT username, score, played_at FROM scores ORDER BY score DESC, played_at ASC LIMIT 15"
        ).fetchall()
        top_classifiers = conn.execute(
            "SELECT username, classify_count FROM users WHERE classify_count > 0 ORDER BY classify_count DESC LIMIT 10"
        ).fetchall()
    return render_template(
        "leaderboard.html",
        top_scores=top_scores,
        top_classifiers=top_classifiers,
    )


# ===== 4. 會員系統（註冊 / 登入 / 登出） =====
@app.route("/login", methods=["GET", "POST"])
def login():
    error = None
    if request.method == "POST":
        username = request.form.get("username", "").strip()
        password = request.form.get("password", "")

        with get_db() as conn:
            user = conn.execute(
                "SELECT * FROM users WHERE username = ?", (username,)
            ).fetchone()

        if user and check_password_hash(user["password_hash"], password):
            now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            with get_db() as conn:
                conn.execute(
                    "INSERT INTO login_logs (user_id, username, login_time) VALUES (?, ?, ?)",
                    (user["id"], user["username"], now),
                )
                conn.commit()
            session.permanent = True
            session["user_id"] = user["id"]
            session["username"] = user["username"]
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
            try:
                now = datetime.now().strftime("%Y-%m-%d %H:%M")
                with get_db() as conn:
                    cur = conn.execute(
                        "INSERT INTO users (username, password_hash, created_at) VALUES (?, ?, ?)",
                        (username, generate_password_hash(password), now),
                    )
                    conn.commit()
                    session["user_id"] = cur.lastrowid
                    session["username"] = username
                return redirect(url_for("home"))
            except sqlite3.IntegrityError:
                error = "這個帳號已經被註冊過了"

    return render_template("auth.html", mode="register", error=error)


@app.route("/logout")
def logout():
    session.clear()
    return redirect(url_for("home"))


# ===== 5. 暨南大學 & 埔里垃圾車動態 =====
@app.route("/truck")
def truck():
    return render_template("truck.html")


@app.route("/api/trucks")
def api_trucks():

    points = [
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
    return jsonify({"updated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"), "points": points})

@app.route("/history")
def history():
    if "user_id" not in session:
        return redirect(url_for("login"))

    with get_db() as conn:
        logs = conn.execute(
            "SELECT login_time FROM login_logs WHERE user_id = ? ORDER BY id DESC LIMIT 20",
            (session["user_id"],),
        ).fetchall()
    return render_template("history.html", logs=logs)
if __name__ == "__main__":
    app.run(debug=True)
