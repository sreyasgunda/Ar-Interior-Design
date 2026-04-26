from flask import Flask, request, jsonify, send_from_directory, render_template, Response, session, redirect, url_for
from flask_cors import CORS
import os
import subprocess
import base64
import shutil
import requests
import sqlite3
from datetime import datetime
from urllib.parse import unquote
import io
import json
import uuid
from openai import OpenAI
from werkzeug.security import generate_password_hash, check_password_hash

# AI / image
import torch
import numpy as np
from PIL import Image, ImageFilter
from transformers import SegformerImageProcessor, SegformerForSemanticSegmentation
PEXELS_API_KEY = "3rNEvGNTr6sOmdpz9ZwPK2TCUYkyO4reyqpMAlsnk2qVE2ishZ9yfBGU"

app = Flask(__name__, static_folder="static", template_folder="templates")
app.secret_key = "interior_design_secret_key_change_this_later"
app.config["SESSION_PERMANENT"] = False
CORS(app)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
UPLOAD_FOLDER = r"C:\Users\gunda\OneDrive\Pictures\Desktop\ar-interior-design\uploads"
OUTPUT_FOLDER = os.path.join(BASE_DIR, "outputs")
DB_PATH = os.path.join(BASE_DIR, "interior_design.db")
OPENAI_API_KEY = os.environ.get("OPENAI_API_KEY", "").strip()
openai_client = OpenAI(api_key=OPENAI_API_KEY) if OPENAI_API_KEY else None

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(OUTPUT_FOLDER, exist_ok=True)

MODEL_ROOMS = ["living", "kitchen", "bedroom"]
SURFACE_KEYS = ["back_wall", "left_wall", "right_wall", "front_wall", "ceiling", "floor"]


# ============================================================
# Database
# ============================================================
def get_db():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    conn = get_db()

    conn.execute("""
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT NOT NULL UNIQUE,
            email TEXT NOT NULL UNIQUE,
            password_hash TEXT NOT NULL,
            created_at TEXT NOT NULL
        )
    """)

    conn.execute("""
        CREATE TABLE IF NOT EXISTS rooms (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id INTEGER NOT NULL,
            room_name TEXT NOT NULL,
            length_ft REAL NOT NULL,
            width_ft REAL NOT NULL,
            height_ft REAL NOT NULL,
            created_at TEXT NOT NULL,
            FOREIGN KEY (user_id) REFERENCES users (id)
        )
    """)

    conn.execute("""
        CREATE TABLE IF NOT EXISTS room_surfaces (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            room_id INTEGER NOT NULL,
            surface_type TEXT NOT NULL,
            image_path TEXT NOT NULL,
            created_at TEXT NOT NULL,
            UNIQUE(room_id, surface_type),
            FOREIGN KEY (room_id) REFERENCES rooms (id)
        )
    """)

    conn.commit()
    conn.close()


init_db()


# ============================================================
# Auth helpers
# ============================================================
def get_current_user_id():
    return session.get("user_id")


def get_current_username():
    return session.get("username")


def is_logged_in():
    return "user_id" in session


def login_required_json():
    if not is_logged_in():
        return jsonify({"error": "Login required"}), 401
    return None


def get_user_by_username(username):
    conn = get_db()
    row = conn.execute("SELECT * FROM users WHERE username = ?", (username,)).fetchone()
    conn.close()
    return row


def get_user_by_email(email):
    conn = get_db()
    row = conn.execute("SELECT * FROM users WHERE email = ?", (email,)).fetchone()
    conn.close()
    return row


# ============================================================
# Room helpers
# ============================================================
def get_user_rooms(user_id):
    conn = get_db()
    rows = conn.execute(
        "SELECT * FROM rooms WHERE user_id = ? ORDER BY id DESC",
        (user_id,)
    ).fetchall()
    conn.close()
    return rows


def get_user_room(user_id, room_id):
    conn = get_db()
    row = conn.execute(
        "SELECT * FROM rooms WHERE id = ? AND user_id = ?",
        (room_id, user_id)
    ).fetchone()
    conn.close()
    return row

def get_room_by_id(room_id):
    conn = get_db()
    row = conn.execute(
        "SELECT * FROM rooms WHERE id = ?",
        (room_id,)
    ).fetchone()
    conn.close()
    return row


def get_room_surfaces(room_id):
    conn = get_db()
    rows = conn.execute(
        "SELECT * FROM room_surfaces WHERE room_id = ? ORDER BY id ASC",
        (room_id,)
    ).fetchall()
    conn.close()
    return rows


def get_surface_map(room_id):
    rows = get_room_surfaces(room_id)
    out = {}
    for r in rows:
        out[r["surface_type"]] = r["image_path"]
    return out


def user_owns_surface_file(user_id, filename):
    conn = get_db()
    row = conn.execute("""
        SELECT rs.id
        FROM room_surfaces rs
        JOIN rooms r ON rs.room_id = r.id
        WHERE r.user_id = ? AND rs.image_path = ?
        LIMIT 1
    """, (user_id, filename)).fetchone()
    conn.close()
    return row is not None


# ============================================================
# SegFormer wall mask model
# ============================================================
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

processor = SegformerImageProcessor.from_pretrained("nvidia/segformer-b0-finetuned-ade-512-512")
seg_model = SegformerForSemanticSegmentation.from_pretrained(
    "nvidia/segformer-b0-finetuned-ade-512-512"
).to(DEVICE)
seg_model.eval()


def _label_id(name: str):
    for k, v in seg_model.config.id2label.items():
        if v.lower() == name.lower():
            return int(k)
    return None


WALL_ID = _label_id("wall")
WINDOW_ID = _label_id("windowpane")
DOOR_ID = _label_id("door")
CURTAIN_ID = _label_id("curtain")
PICTURE_ID = _label_id("picture")
MIRROR_ID = _label_id("mirror")


# ============================================================
# Auth routes
# ============================================================
@app.route("/register", methods=["GET", "POST"])
def register():
    if request.method == "GET":
        return render_template("register.html")

    username = request.form.get("username", "").strip()
    email = request.form.get("email", "").strip().lower()
    password = request.form.get("password", "").strip()

    if not username or not email or not password:
        return render_template("register.html", error="All fields are required")

    if len(password) < 6:
        return render_template("register.html", error="Password must be at least 6 characters")

    if get_user_by_username(username):
        return render_template("register.html", error="Username already exists")

    if get_user_by_email(email):
        return render_template("register.html", error="Email already registered")

    password_hash = generate_password_hash(password)

    conn = get_db()
    cur = conn.execute("""
        INSERT INTO users (username, email, password_hash, created_at)
        VALUES (?, ?, ?, ?)
    """, (username, email, password_hash, datetime.now().isoformat(timespec="seconds")))
    conn.commit()
    user_id = cur.lastrowid
    conn.close()

    session["user_id"] = user_id
    session["username"] = username

    return redirect(url_for("create_room_page"))


@app.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "GET":
        return render_template("login.html")

    username = request.form.get("username", "").strip()
    password = request.form.get("password", "").strip()

    if not username or not password:
        return render_template("login.html", error="Username and password required")

    user = get_user_by_username(username)
    if not user or not check_password_hash(user["password_hash"], password):
        return render_template("login.html", error="Invalid username or password")

    session["user_id"] = user["id"]
    session["username"] = user["username"]

    return redirect(url_for("create_room_page"))


@app.route("/logout")
def logout():
    session.clear()
    return redirect(url_for("login"))


# ============================================================
# Pages
# ============================================================
@app.route("/")
def index():
    if not is_logged_in():
        return redirect(url_for("login"))
    return redirect(url_for("create_room_page"))


@app.route("/create_room_page")
def create_room_page():
    if not is_logged_in():
        return redirect(url_for("login"))

    rooms = get_user_rooms(get_current_user_id())
    return render_template("create_room.html", username=get_current_username(), rooms=rooms)


@app.route("/create_room", methods=["POST"])
def create_room():
    if not is_logged_in():
        return redirect(url_for("login"))

    user_id = get_current_user_id()

    room_name = request.form.get("room_name", "").strip()
    length = request.form.get("length", "").strip()
    width = request.form.get("width", "").strip()
    height = request.form.get("height", "").strip()

    if not room_name or not length or not width or not height:
        rooms = get_user_rooms(user_id)
        return render_template(
            "create_room.html",
            username=get_current_username(),
            rooms=rooms,
            error="All fields are required"
        )

    try:
        length = float(length)
        width = float(width)
        height = float(height)
    except ValueError:
        rooms = get_user_rooms(user_id)
        return render_template(
            "create_room.html",
            username=get_current_username(),
            rooms=rooms,
            error="Length, width, and height must be numbers"
        )

    conn = get_db()
    cur = conn.execute("""
        INSERT INTO rooms (user_id, room_name, length_ft, width_ft, height_ft, created_at)
        VALUES (?, ?, ?, ?, ?, ?)
    """, (
        user_id,
        room_name,
        length,
        width,
        height,
        datetime.now().isoformat(timespec="seconds")
    ))
    conn.commit()
    room_id = cur.lastrowid
    conn.close()

    return redirect(url_for("upload_surfaces_page", room_id=room_id))

@app.route("/api/search_models")
def search_models():
    auth_error = login_required_json()
    if auth_error:
        return auth_error

    room = request.args.get("room", "").strip().lower()
    category = request.args.get("type", "").strip().lower()

    if not room or not category:
        return jsonify({"error": "room and type required"}), 400

    # 🔥 Build search query
    query_map = {
     "sofa": "modern luxury sofa interior",
    "table": "modern coffee table living room",
    "lamp": "modern interior lamp aesthetic",
    "bed": "modern bedroom bed luxury",
    "chair": "modern chair interior design"
    }

    query = query_map.get(category, category)

    try:
        import requests

        url = "https://api.pexels.com/v1/search"
        headers = {
            "Authorization": PEXELS_API_KEY
        }
        params = {
            "query": query,
            "per_page": 20
        }

        res = requests.get(url, headers=headers, params=params)
        data = res.json()

        items = []

        for i, photo in enumerate(data.get("photos", [])):
            items.append({
                "id": f"{category}_{i}",
                "name": f"{category.capitalize()} {i+1}",
                "preview": photo["src"]["medium"],  # real image
                "download_url": None
            })

        return jsonify({"items": items})

    except Exception as e:
        print("PEXELS ERROR:", e)
        return jsonify({"items": []})


@app.route("/upload_surfaces_page/<int:room_id>")
def upload_surfaces_page(room_id):
    if not is_logged_in():
        return redirect(url_for("login"))

    room = get_user_room(get_current_user_id(), room_id)
    if not room:
        return "Room not found", 404

    return render_template("upload_surfaces.html", username=get_current_username(), room=room)


@app.route("/upload_surface/<int:room_id>", methods=["POST"])
def upload_surface(room_id):
    if not is_logged_in():
        return redirect(url_for("login"))

    user_id = get_current_user_id()
    room = get_user_room(user_id, room_id)
    if not room:
        return "Room not found", 404

    conn = get_db()

    for surface in SURFACE_KEYS:
        file = request.files.get(surface)

        if file and file.filename:
            ext = os.path.splitext(file.filename)[1].lower() or ".jpg"
            filename = f"room{room_id}_{surface}{ext}"
            filepath = os.path.join(UPLOAD_FOLDER, filename)

            file.save(filepath)

            conn.execute(
                "DELETE FROM room_surfaces WHERE room_id = ? AND surface_type = ?",
                (room_id, surface)
            )
            conn.execute("""
                INSERT INTO room_surfaces (room_id, surface_type, image_path, created_at)
                VALUES (?, ?, ?, ?)
            """, (
                room_id,
                surface,
                filename,
                datetime.now().isoformat(timespec="seconds")
            ))

    conn.commit()
    conn.close()

    return redirect(url_for("viewer", room_id=room_id))


@app.route("/viewer")
def viewer():
    if not is_logged_in():
        return redirect(url_for("login"))

    room_id = request.args.get("room_id", "").strip()

    if not room_id:
        rooms = get_user_rooms(get_current_user_id())
        if not rooms:
            return redirect(url_for("create_room_page"))
        room_id = str(rooms[0]["id"])

    room = get_user_room(get_current_user_id(), int(room_id))
    if not room:
        return "Room not found", 404

    surfaces = get_surface_map(room["id"])

    return render_template(
        "viewer.html",
        username=get_current_username(),
        room=room,
        surfaces=surfaces
    )


# ============================================================
# Debug
# ============================================================
@app.route("/debug_paths")
def debug_paths():
    if not is_logged_in():
        return jsonify({"error": "Login required"}), 401

    user_id = get_current_user_id()
    rooms = [dict(r) for r in get_user_rooms(user_id)]

    return jsonify({
        "BASE_DIR": BASE_DIR,
        "UPLOAD_FOLDER": UPLOAD_FOLDER,
        "OUTPUT_FOLDER": OUTPUT_FOLDER,
        "DB_PATH": DB_PATH,
        "user_id": user_id,
        "username": get_current_username(),
        "rooms": rooms,
        "uploads_dir_list": os.listdir(UPLOAD_FOLDER) if os.path.exists(UPLOAD_FOLDER) else []
    })


# ============================================================
# Serve uploads
# ============================================================
@app.route("/uploads/<path:filename>")
def get_upload_file(filename):
    if not is_logged_in():
        return jsonify({"error": "Login required"}), 401

    user_id = get_current_user_id()
    if not user_owns_surface_file(user_id, filename):
        return jsonify({"error": "File not found for this user"}), 404

    return send_from_directory(UPLOAD_FOLDER, filename)


@app.route("/outputs/<path:filename>")
def get_output_file(filename):
    if not is_logged_in():
        return jsonify({"error": "Login required"}), 401
    return send_from_directory(OUTPUT_FOLDER, filename)


# ============================================================
# Wall mask for smart paint
# ============================================================
@app.route("/api/wall_mask")
def api_wall_mask():
    auth_error = login_required_json()
    if auth_error:
        return auth_error

    filename = request.args.get("file", "").strip()
    force = request.args.get("force", "0")

    if not filename:
        return jsonify({"error": "file query param required"}), 400

    user_id = get_current_user_id()
    if not user_owns_surface_file(user_id, filename):
        return jsonify({"error": "file not found for this user"}), 404

    img_path = os.path.join(UPLOAD_FOLDER, filename)
    if not os.path.exists(img_path):
        return jsonify({"error": "file missing on disk"}), 404

    cache_name = f"{os.path.splitext(filename)[0]}_wallmask.png"
    cache_path = os.path.join(OUTPUT_FOLDER, cache_name)

    if force != "1" and os.path.exists(cache_path):
        return send_from_directory(OUTPUT_FOLDER, cache_name)

    if WALL_ID is None:
        return jsonify({"error": "Wall label not found in model"}), 500

    image = Image.open(img_path).convert("RGB")
    inputs = processor(images=image, return_tensors="pt").to(DEVICE)

    with torch.no_grad():
        outputs = seg_model(**inputs)
        logits = outputs.logits

    up = torch.nn.functional.interpolate(
        logits,
        size=image.size[::-1],
        mode="bilinear",
        align_corners=False
    )
    pred = up.argmax(dim=1)[0].detach().cpu().numpy().astype(np.uint8)

    mask = (pred == WALL_ID)

    for ex_id in [WINDOW_ID, DOOR_ID, CURTAIN_ID, PICTURE_ID, MIRROR_ID]:
        if ex_id is not None:
            mask = mask & (pred != ex_id)

    alpha = (mask.astype(np.uint8) * 255)
    alpha_img = Image.fromarray(alpha, mode="L")

    alpha_img = alpha_img.filter(ImageFilter.MaxFilter(7))
    alpha_img = alpha_img.filter(ImageFilter.MinFilter(7))
    alpha_img = alpha_img.filter(ImageFilter.MinFilter(7))
    alpha_img = alpha_img.filter(ImageFilter.GaussianBlur(1))

    alpha = np.array(alpha_img, dtype=np.uint8)

    rgba = np.zeros((alpha.shape[0], alpha.shape[1], 4), dtype=np.uint8)
    rgba[..., 0] = 255
    rgba[..., 1] = 255
    rgba[..., 2] = 255
    rgba[..., 3] = alpha

    mask_img = Image.fromarray(rgba, mode="RGBA")
    mask_img.save(cache_path)

    return send_from_directory(OUTPUT_FOLDER, cache_name)
# @app.route("/api/wall_mask")
# def api_wall_mask():
#     return jsonify({"error": "Wall mask temporarily disabled"}), 503


# ============================================================
# List room surfaces for dropdown in viewer
# ============================================================
@app.route("/list_room_surfaces")
def list_room_surfaces():
    auth_error = login_required_json()
    if auth_error:
        return auth_error

    room_id = request.args.get("room_id", "").strip()
    if not room_id:
        return jsonify({"error": "room_id required"}), 400

    room = get_user_room(get_current_user_id(), int(room_id))
    if not room:
        return jsonify({"error": "Room not found"}), 404

    rows = get_room_surfaces(room["id"])

    files = []
    for r in rows:
        files.append({
            "surface_type": r["surface_type"],
            "saved_filename": r["image_path"],
            "uploaded_at": r["created_at"]
        })

    return jsonify({"files": files})


# ============================================================
# Pexels
# ============================================================
PEXELS_URL = "https://api.pexels.com/v1/search"


def _pexels_search(query: str, per_page=12, page=1, orientation="landscape"):
    api_key = os.environ.get("PEXELS_API_KEY", "").strip()
    if not api_key:
        return None, ("PEXELS_API_KEY not set", 400)

    r = requests.get(
        PEXELS_URL,
        headers={"Authorization": api_key},
        params={
            "query": query,
            "per_page": int(per_page),
            "page": int(page),
            "orientation": orientation
        },
        timeout=20
    )

    if r.status_code != 200:
        return None, (f"Pexels request failed: {r.status_code}", 500)

    data = r.json()
    items = []
    for p in data.get("photos", []):
        src = p.get("src", {}) or {}
        items.append({
            "id": p.get("id"),
            "thumb": src.get("medium") or src.get("small"),
            "full": src.get("large2x") or src.get("large") or src.get("original"),
            "photographer": p.get("photographer", "")
        })
    return items, None


def _multi_query_search(queries, per_page=18, page=1, orientation="landscape"):
    all_items = []
    seen = set()
    each = max(6, per_page // max(1, len(queries)))

    for q in queries:
        items, err = _pexels_search(q, per_page=each, page=page, orientation=orientation)
        if err:
            continue
        for it in items:
            if it["id"] in seen:
                continue
            seen.add(it["id"])
            all_items.append(it)

    return all_items[:per_page]

def _is_good_ceiling_item(item):
    bad_words = [
        # objects (very important)
        "bed", "sofa", "chair", "table", "tv", "lamp", "plant",
        "kitchen", "bathroom", "living room", "bedroom",

        # structures
        "door", "window", "stairs", "hallway",

        # junk
        "fake", "news", "gaming", "monitor", "screen", "poster"
    ]

    text = " ".join([
        str(item.get("photographer", "")).lower(),
        str(item.get("thumb", "")).lower(),
        str(item.get("full", "")).lower()
    ])

    for word in bad_words:
        if word in text:
            return False

    return True

@app.route("/api/ceiling_designs")
def api_ceiling_designs():
    auth_error = login_required_json()
    if auth_error:
        return auth_error

    style = request.args.get("style", "modern").strip().lower()
    page = int(request.args.get("page", "1"))
    per_page = int(request.args.get("per_page", "12"))

    # Much stricter ceiling-only queries
    style_queries = {
            "modern": [
        "modern ceiling design LED top view",
        "false ceiling LED pattern top view",
        "ceiling panel lights top view",
        "gypsum ceiling design top view",
        "ceiling lighting pattern top view"
    ],
    "luxury": [
        "luxury ceiling chandelier top view",
        "luxury false ceiling design top view",
        "designer ceiling panel lighting top view"
    ],
    "minimal": [
        "minimal ceiling LED top view",
        "simple ceiling light pattern top view"
    ],
        "classic": [
            "classic ceiling chandelier design",
            "classic false ceiling design",
            "traditional luxury ceiling"
        ],
        "scandinavian": [
            "scandinavian wood ceiling design",
            "nordic ceiling lighting",
            "minimal wood slat ceiling"
        ],
        "industrial": [
            "industrial ceiling lighting",
            "industrial wood slat ceiling",
            "architectural ceiling lights"
        ],
        "3d": [
            "3d false ceiling design",
            "geometric ceiling led design",
            "ceiling panel geometric lighting"
        ],
        "wood": [
            "wooden ceiling design led",
            "wood slat ceiling interior",
            "modern wood panel ceiling"
        ],
        "pop": [
            "POP ceiling design led",
            "POP false ceiling modern",
            "POP tray ceiling luxury"
        ],
    }

    queries = style_queries.get(style, [
        f"{style} false ceiling design led",
        f"{style} tray ceiling design",
    ])

    # fetch a bit more, then filter
    raw_items = _multi_query_search(
        queries,
        per_page=max(per_page * 3, 24),
        page=page,
        orientation="landscape"
    )

    filtered_items = []
    seen = set()

    for item in raw_items:
        if not _is_good_ceiling_item(item):
            continue

        key = item.get("full") or item.get("thumb")
        if not key or key in seen:
            continue
        seen.add(key)

        filtered_items.append(item)

        if len(filtered_items) >= 6:
            break

    if not filtered_items:
        return jsonify({
            "error": "No good ceiling designs found. Try another style.",
            "items": []
        }), 500

    return jsonify({
        "items": filtered_items,
        "style": style,
        "page": page,
        "queries_used": queries
    })

def _is_good_floor_item(item):
    bad_words = [
        # objects
        "sofa", "chair", "table", "bed", "tv", "lamp", "plant",

        # rooms
        "living room", "bedroom", "kitchen", "bathroom", "hall",

        # structures
        "door", "window", "stairs",

        # junk
        "person", "people", "interior", "furniture"
    ]

    text = " ".join([
        str(item.get("photographer", "")).lower(),
        str(item.get("thumb", "")).lower(),
        str(item.get("full", "")).lower()
    ])

    for word in bad_words:
        if word in text:
            return False

    return True

@app.route("/api/floor_tiles")
def api_floor_tiles():
    auth_error = login_required_json()
    if auth_error:
        return auth_error

    material = request.args.get("material", "marble").strip().lower()
    page = int(request.args.get("page", "1"))
    per_page = int(request.args.get("per_page", "12"))

    material_queries = {
        "marble": [
            "white marble floor texture top view",
            "marble tile texture seamless",
            "polished marble floor texture",
            "marble slab texture top view"
        ],
        "wood": [
            "wood floor texture top view",
            "wooden floor planks texture",
            "oak wood floor texture seamless",
            "laminate wood flooring texture"
        ],
        "granite": [
            "granite floor texture top view",
            "black granite tile texture",
            "polished granite floor texture"
        ],
        "tiles": [
            "floor tile texture top view",
            "ceramic tile texture seamless",
            "modern floor tiles pattern top view"
        ],
        "terrazzo": [
            "terrazzo floor texture top view",
            "terrazzo tile seamless texture"
        ]
    }

    queries = material_queries.get(material, [
        f"{material} floor texture top view",
        f"{material} flooring texture seamless",
    ])

    raw_items = _multi_query_search(
        queries,
        per_page=max(per_page * 3, 24),
        page=page,
        orientation="landscape"
    )

    filtered_items = []
    seen = set()

    for item in raw_items:
        if not _is_good_floor_item(item):
            continue

        key = item.get("full") or item.get("thumb")
        if not key or key in seen:
            continue

        seen.add(key)
        filtered_items.append(item)

        if len(filtered_items) >= per_page:
            break

    if not filtered_items:
        return jsonify({
            "error": "No good floor tiles found. Try another material.",
            "items": []
        }), 500

    return jsonify({
        "items": filtered_items,
        "material": material,
        "page": page,
        "queries_used": queries
    })

# ============================================================
# GLB Model Catalog
# ============================================================
def _infer_category(filename: str) -> str:
    n = filename.lower()
    if "sofa" in n or "couch" in n:
        return "sofa"
    if "table" in n:
        return "table"
    if "lamp" in n or "light" in n:
        return "lamp"
    if "bed" in n:
        return "bed"
    if "chair" in n:
        return "chair"
    if "tv" in n:
        return "tv"
    if "shelf" in n or "rack" in n:
        return "shelf"
    if "plant" in n:
        return "plant"
    return "other"


@app.route("/api/model_catalog")
def api_model_catalog():
    auth_error = login_required_json()
    if auth_error:
        return auth_error

    base = os.path.join(app.static_folder, "models")
    out = {}

    for room in MODEL_ROOMS:
        room_dir = os.path.join(base, room)
        if not os.path.isdir(room_dir):
            out[room] = {}
            continue

        buckets = {}
        for f in os.listdir(room_dir):
            if not f.lower().endswith(".glb"):
                continue
            cat = _infer_category(f)
            buckets.setdefault(cat, []).append({
                "name": f,
                "url": f"/static/models/{room}/{f}"
            })

        for k in buckets:
            buckets[k].sort(key=lambda x: x["name"].lower())

        ordered = {}
        for key in ["sofa", "table", "chair", "bed", "lamp", "tv", "shelf", "plant", "other"]:
            if key in buckets:
                ordered[key] = buckets[key]

        out[room] = ordered

    return jsonify(out)


# ============================================================
# Save frame / video
# ============================================================
@app.route("/save_frame", methods=["POST"])
def save_frame():
    auth_error = login_required_json()
    if auth_error:
        return auth_error

    data = request.get_json()
    if not data or "image" not in data or "index" not in data:
        return jsonify({"error": "missing image or index"}), 400

    img_data = data["image"]
    index = int(data["index"])

    frames_dir = os.path.join(OUTPUT_FOLDER, "frames")
    os.makedirs(frames_dir, exist_ok=True)

    header = "data:image/png;base64,"
    if img_data.startswith(header):
        img_data = img_data[len(header):]

    img_bytes = base64.b64decode(img_data)

    filename = f"frame_{index:04d}.png"
    filepath = os.path.join(frames_dir, filename)

    with open(filepath, "wb") as f:
        f.write(img_bytes)

    return jsonify({"message": "saved", "file": filename})


@app.route("/make_video", methods=["POST"])
def make_video():
    auth_error = login_required_json()
    if auth_error:
        return auth_error

    frames_dir = os.path.join(OUTPUT_FOLDER, "frames")
    out_video = os.path.join(OUTPUT_FOLDER, "walkthrough.mp4")

    first_frame = os.path.join(frames_dir, "frame_0001.png")
    if not os.path.exists(first_frame):
        return jsonify({"error": "frame_0001.png not found. Frames missing."}), 400

    if os.path.exists(out_video):
        os.remove(out_video)

    ffmpeg_path = r"C:\ffmpeg\ffmpeg\bin\ffmpeg.exe"

    cmd = [
        ffmpeg_path, "-y",
        "-framerate", "30",
        "-i", "frame_%04d.png",
        "-vf", "scale=trunc(iw/2)*2:trunc(ih/2)*2",
        "-c:v", "libx264",
        "-pix_fmt", "yuv420p",
        "..\\walkthrough.mp4"
    ]

    result = subprocess.run(cmd, cwd=frames_dir, capture_output=True, text=True)

    if result.returncode != 0:
        return jsonify({"error": "ffmpeg failed", "details": result.stderr}), 500

    return jsonify({"message": "Video created successfully", "video_url": "/outputs/walkthrough.mp4"})


@app.route("/clear_frames", methods=["POST"])
def clear_frames():
    auth_error = login_required_json()
    if auth_error:
        return auth_error

    frames_dir = os.path.join(OUTPUT_FOLDER, "frames")
    if os.path.exists(frames_dir):
        shutil.rmtree(frames_dir)
    os.makedirs(frames_dir, exist_ok=True)
    return jsonify({"message": "frames cleared"})

@app.route("/api/cache_model", methods=["POST"])
def cache_model():
    auth_error = login_required_json()
    if auth_error:
        return auth_error

    data = request.get_json() or {}

    room = (data.get("room") or "").strip().lower()
    category = (data.get("type") or "").strip().lower()
    model_id = (data.get("model_id") or "").strip()

    if not room or not category or not model_id:
        return jsonify({"error": "room, type, and model_id are required"}), 400

    # 🔥 extract index (sofa_0 → 0)
    index = 0
    try:
        index = int(model_id.split("_")[-1])
    except:
        pass

    # 🔥 dynamic mapping (Step 13)
    if room == "living" and category == "sofa":
        sofa_variants = [
            "living/sofa.glb",
            "living/wooden_sofa.glb",
            "living/low_poly__sofa.glb"
        ]
        rel_source = sofa_variants[index % len(sofa_variants)]

    elif room == "living" and category == "table":
        table_variants = [
            "living/table.glb",
            "living/table.glb"
        ]
        rel_source = table_variants[index % len(table_variants)]

    elif room == "living" and category == "lamp":
        lamp_variants = [
            "living/lamp.glb",
            "living/lamp.glb"
        ]
        rel_source = lamp_variants[index % len(lamp_variants)]

    elif room == "bedroom":
        rel_source = "bedroom/sofa.glb"

    elif room == "kitchen":
        rel_source = "kitchen/table.glb"

    else:
        rel_source = "living/sofa.glb"

    # 🔒 safety fallback
    source_path = os.path.join(app.static_folder, "models", *rel_source.split("/"))

    if not os.path.exists(source_path):
        return jsonify({"error": f"Model not found: {rel_source}"}), 404

    # 🔥 cache file
    safe_name = f"{room}_{category}_{model_id}.glb".replace(" ", "_").replace("/", "_")

    cache_dir = os.path.join(app.static_folder, "model_cache")
    os.makedirs(cache_dir, exist_ok=True)

    cache_path = os.path.join(cache_dir, safe_name)

    shutil.copyfile(source_path, cache_path)

    return jsonify({
        "message": "Model cached successfully",
        "name": safe_name,
        "url": f"/static/model_cache/{safe_name}"
    })
# ============================================================
# Proxy image
# ============================================================
@app.route("/proxy_image")
def proxy_image():
    auth_error = login_required_json()
    if auth_error:
        return auth_error

    url = request.args.get("url", "")
    url = unquote(url)

    if not url.startswith("https://images.pexels.com/"):
        return jsonify({"error": "Only pexels images allowed"}), 400

    try:
        r = requests.get(url, timeout=25)
        if r.status_code != 200:
            return jsonify({"error": f"Failed to fetch image: {r.status_code}"}), 500

        content_type = r.headers.get("Content-Type", "image/jpeg")
        return Response(r.content, content_type=content_type)

    except Exception as e:
        return jsonify({"error": str(e)}), 500
    

@app.route("/api/local_models")
def api_local_models():
    auth_error = login_required_json()
    if auth_error:
        return auth_error

    room = request.args.get("room", "").strip().lower()
    category = request.args.get("type", "").strip().lower()

    if not room or not category:
        return jsonify({"error": "room and type are required"}), 400

    folder = os.path.join(app.static_folder, "models", room, category)

    if not os.path.isdir(folder):
        return jsonify({"error": f"Folder not found: {folder}", "items": []}), 404

    items = []

    for filename in sorted(os.listdir(folder)):
        if not filename.lower().endswith(".glb"):
            continue

        base_name = os.path.splitext(filename)[0]

        preview_file = None
        for ext in [".jpg", ".jpeg", ".png", ".webp"]:
            test_file = base_name + ext
            if os.path.exists(os.path.join(folder, test_file)):
                preview_file = test_file
                break

        if not preview_file:
            print(f"Preview missing for {filename} in {folder}")
            continue

        items.append({
            "id": base_name,
            "name": base_name.replace("_", " ").replace("-", " ").title(),
            "preview": f"/static/models/{room}/{category}/{preview_file}",
            "model_url": f"/static/models/{room}/{category}/{filename}"
        })

    return jsonify({"items": items})

def build_ai_design_prompt(room, surfaces):
    room_name = (room["room_name"] or "").strip()

    available_surfaces = ", ".join(sorted(surfaces.keys()))

    return f"""
Redesign this room into a trendy 2026 interior design.

Room type/name: {room_name}
Room dimensions:
- width: {room["width_ft"]} ft
- length: {room["length_ft"]} ft
- height: {room["height_ft"]} ft

Available room reference photos:
{available_surfaces}

Instructions:
- Preserve the room structure, perspective, proportions, doors, windows, and camera angle from the main input image.
- Keep it photorealistic and premium.
- Make the design modern, trendy, elegant, and visually impressive.
- Use stylish wall colors, refined ceiling design, realistic flooring, balanced lighting, and tasteful decor.
- Add suitable interior furniture and decoration based on the room type.
- Avoid outdated furniture styles.
- Make it look like a professional architect/interior designer render.
- Ensure the final result looks realistic, clean, fashionable, and high-end.
""".strip()

import random

import random

import random

def generate_ai_preset(room, surfaces):
    room_name = (room["room_name"] or "").lower()

    # -------- Detect room type --------
    if "bed" in room_name:
        room_type = "bedroom"
    elif "living" in room_name or "hall" in room_name:
        room_type = "living_room"
    elif "kitchen" in room_name:
        room_type = "kitchen"
    else:
        room_type = "generic"

    # -------- Theme families with multiple matching palettes --------
    themes = [
    {
        "name": "modern_warm",
        "style": "modern",
        "floor_material": "wood",
        "ceiling_style": "modern",
        "palettes": [
            {"wall_mode": "solid", "wall_color": "#d9c7ae", "gradient_1": "#d9c7ae", "gradient_2": "#b6926f"},
            {"wall_mode": "solid", "wall_color": "#e8d9c8", "gradient_1": "#e8d9c8", "gradient_2": "#c9a98a"},
            {"wall_mode": "solid", "wall_color": "#cdb79e", "gradient_1": "#cdb79e", "gradient_2": "#9e7e62"},
        ]
    },
    {
        "name": "modern_luxury",
        "style": "luxury",
        "floor_material": "marble",
        "ceiling_style": "luxury",
        "palettes": [
            {"wall_mode": "solid", "wall_color": "#e6dfd4", "gradient_1": "#e6dfd4", "gradient_2": "#bca792"},
            {"wall_mode": "solid", "wall_color": "#d8d0c4", "gradient_1": "#d8d0c4", "gradient_2": "#a89077"},
            {"wall_mode": "solid", "wall_color": "#f0e7dc", "gradient_1": "#f0e7dc", "gradient_2": "#ccb49a"},
        ]
    },
    {
        "name": "minimal_bright",
        "style": "minimal",
        "floor_material": "marble",
        "ceiling_style": "modern",
        "palettes": [
            {"wall_mode": "solid", "wall_color": "#f5f5f2", "gradient_1": "#f5f5f2", "gradient_2": "#dad7d0"},
            {"wall_mode": "solid", "wall_color": "#eceae4", "gradient_1": "#eceae4", "gradient_2": "#d2cec6"},
            {"wall_mode": "solid", "wall_color": "#fffaf2", "gradient_1": "#fffaf2", "gradient_2": "#e6ded0"},
        ]
    },
    {
        "name": "earthy_modern",
        "style": "modern",
        "floor_material": "wood",
        "ceiling_style": "modern",
        "palettes": [
            {"wall_mode": "solid", "wall_color": "#c4ab8f", "gradient_1": "#c4ab8f", "gradient_2": "#8d6f56"},
            {"wall_mode": "solid", "wall_color": "#d2b89c", "gradient_1": "#d2b89c", "gradient_2": "#a07e60"},
            {"wall_mode": "solid", "wall_color": "#bda287", "gradient_1": "#bda287", "gradient_2": "#87664a"},
        ]
    },
    {
        "name": "soft_luxury",
        "style": "luxury",
        "floor_material": "marble",
        "ceiling_style": "luxury",
        "palettes": [
            {"wall_mode": "solid", "wall_color": "#ddd2c4", "gradient_1": "#ddd2c4", "gradient_2": "#b29a7f"},
            {"wall_mode": "solid", "wall_color": "#e9ddcf", "gradient_1": "#e9ddcf", "gradient_2": "#c1a487"},
            {"wall_mode": "solid", "wall_color": "#d6cabd", "gradient_1": "#d6cabd", "gradient_2": "#a88e73"},
        ]
    },
    {
        "name": "cool_modern",
        "style": "modern",
        "floor_material": "marble",
        "ceiling_style": "modern",
        "palettes": [
            {"wall_mode": "solid", "wall_color": "#d9e1e5", "gradient_1": "#d9e1e5", "gradient_2": "#a7b4bc"},
            {"wall_mode": "solid", "wall_color": "#cfd8de", "gradient_1": "#cfd8de", "gradient_2": "#96a5af"},
            {"wall_mode": "solid", "wall_color": "#e3eaee", "gradient_1": "#e3eaee", "gradient_2": "#b8c4cb"},
        ]
    }
]
    # -------- Room based theme preference --------
    if room_type == "living_room":
        allowed_theme_names = ["modern_warm", "modern_luxury", "earthy_modern", "soft_luxury", "cool_modern"]
        furniture = ["sofa", "table", "lamp", "plant"]
    elif room_type == "bedroom":
        allowed_theme_names = ["minimal_bright", "modern_warm", "soft_luxury", "cool_modern"]
        furniture = ["bed", "table", "lamp", "plant"]
    elif room_type == "kitchen":
        allowed_theme_names = ["minimal_bright", "modern_warm", "cool_modern"]
        furniture = ["table", "chair", "lamp"]
    else:
        allowed_theme_names = ["modern_warm", "minimal_bright", "cool_modern"]
        furniture = ["sofa", "table", "lamp"]

    filtered_themes = [t for t in themes if t["name"] in allowed_theme_names]
    random.shuffle(filtered_themes)
    chosen_theme = filtered_themes[0]

    palette_options = chosen_theme["palettes"][:]
    random.shuffle(palette_options)
    chosen_palette = palette_options[0]

    return {
        "theme_name": chosen_theme["name"],
        "style": chosen_theme["style"],
        "room_type": room_type,
        "wall_mode": chosen_palette["wall_mode"],
        "wall_color": chosen_palette["wall_color"],
        "gradient_1": chosen_palette["gradient_1"],
        "gradient_2": chosen_palette["gradient_2"],
        "floor_material": chosen_theme["floor_material"],
        "ceiling_style": chosen_theme["ceiling_style"],
        "furniture": furniture
    }
@app.route("/generate-ai-design", methods=["POST"])
def generate_ai_design():
    auth_error = login_required_json()
    if auth_error:
        return auth_error

    data = request.get_json() or {}
    room_id = data.get("room_id")

    if not room_id:
        return jsonify({"success": False, "error": "room_id is required"}), 400

    try:
        room_id = int(room_id)
    except ValueError:
        return jsonify({"success": False, "error": "Invalid room_id"}), 400

    user_id = get_current_user_id()
    room = get_user_room(user_id, room_id)

    if not room:
        return jsonify({"success": False, "error": "Room not found"}), 404

    surfaces = get_surface_map(room_id)

    # 🔥 NEW: Generate AI preset
    preset = generate_ai_preset(room, surfaces)

    response = jsonify({
      "success": True,
      "message": "AI preset generated",
      "preset": preset
       })
    response.headers["Cache-Control"] = "no-store, no-cache, must-revalidate, max-age=0"
    response.headers["Pragma"] = "no-cache"
    response.headers["Expires"] = "0"
    return response

@app.route("/ar_viewer")
def ar_viewer():
    if not is_logged_in():
        return redirect(url_for("login"))

    model_url = request.args.get("model_url", "").strip()
    if not model_url:
        return "model_url is required", 400

    return render_template("ar_viewer.html", model_url=model_url)

@app.route("/ar_scene", methods=["POST"])
def ar_scene():
    if not is_logged_in():
        return jsonify({"success": False, "error": "Login required"}), 401

    data = request.get_json() or {}
    items = data.get("items", [])

    if not items:
        return jsonify({"success": False, "error": "No scene items provided"}), 400

    scene_id = str(uuid.uuid4())
    scene_file = os.path.join(OUTPUT_FOLDER, f"ar_scene_{scene_id}.json")

    with open(scene_file, "w", encoding="utf-8") as f:
        json.dump(items, f)

    return jsonify({
        "success": True,
        "scene_url": url_for("ar_scene_viewer", scene_id=scene_id)
    })
        
@app.route("/ar_scene_viewer")
def ar_scene_viewer():
    if not is_logged_in():
        return redirect(url_for("login"))

    scene_id = request.args.get("scene_id", "").strip()
    if not scene_id:
        return "scene_id is required", 400

    scene_file = os.path.join(OUTPUT_FOLDER, f"ar_scene_{scene_id}.json")
    if not os.path.exists(scene_file):
        return "AR scene not found", 404

    with open(scene_file, "r", encoding="utf-8") as f:
        items = json.load(f)

    return render_template("ar_scene.html", items=items)

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)