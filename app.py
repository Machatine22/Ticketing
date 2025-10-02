from flask import Flask, request, jsonify, render_template, redirect, url_for
import os, cv2, sqlite3, easyocr
from ultralytics import YOLO

app = Flask(__name__)

# Load YOLO + OCR
plate_model = YOLO("license-plate-detection.pt")  # Make sure file is available
reader = easyocr.Reader(['en'])

# Database setup
DB_FILE = "tickets.db"
conn = sqlite3.connect(DB_FILE, check_same_thread=False)
cursor = conn.cursor()
cursor.execute('''CREATE TABLE IF NOT EXISTS tickets
                  (id INTEGER PRIMARY KEY AUTOINCREMENT,
                   plate TEXT,
                   location TEXT)''')
conn.commit()


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/upload", methods=["POST"])
def upload():
    file = request.files["image"]
    location = request.form.get("location", "Unknown")

    filepath = os.path.join("uploads", file.filename)
    os.makedirs("uploads", exist_ok=True)
    file.save(filepath)

    # Run YOLO (detect plates)
    yolo_results = plate_model(filepath)
    plate_text = "UNKNOWN"

    for r in yolo_results:
        for box in r.boxes.data.tolist():
            x1, y1, x2, y2, score, class_id = box
            img = cv2.imread(filepath)
            crop = img[int(y1):int(y2), int(x1):int(x2)]

            # OCR
            results = reader.readtext(crop)
            if results:
                plate_text = " ".join([res[1] for res in results])

    # Save to DB
    cursor.execute("INSERT INTO tickets (plate, location) VALUES (?, ?)", (plate_text, location))
    conn.commit()

    return redirect(url_for("list_tickets"))


@app.route("/tickets")
def list_tickets():
    cursor.execute("SELECT * FROM tickets")
    rows = cursor.fetchall()
    return render_template("tickets.html", tickets=rows)


# API endpoints (still available)
@app.route("/api/tickets", methods=["GET"])
def api_tickets():
    cursor.execute("SELECT * FROM tickets")
    rows = cursor.fetchall()
    return jsonify(rows)


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=10000)
