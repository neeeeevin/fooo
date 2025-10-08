# healthy_food_game_final.py
from transformers import pipeline
from ultralytics import YOLO
from PIL import Image
import numpy as np
import gradio as gr
import time

# ------------------ Load Models ------------------
print("Loading Kaludi Food Classifier...")
food_model = pipeline(
    "image-classification",
    model="Kaludi/food-category-classification-v2.0",
    framework="pt",
    top_k=1
)

print("Loading YOLOv5 for object detection...")
yolo_model = YOLO("yolov5su.pt")  # updated YOLOv5 'u' model

# ------------------ Food Categories ------------------
HEALTHY = {"fruit", "vegetable", "soup", "seafood", "rice", "noodles",
           "oatmeal", "grilled chicken", "quinoa salad", "salmon",
           "dal", "idli", "dosa", "upma", "poha", "roti", "chapati",
           "khichdi", "sambar", "raita", "curd", "buttermilk", "sprouts"}

JUNK = {"fried food", "dessert", "burger", "pizza", "chips", "coke", "pepsi",
        "ice cream", "chocolate", "pav bhaji", "vada pav", "samosa", "pakora",
        "puri bhaji", "paratha", "puffs", "donuts", "gulab jamun", "jalebi",
        "ladoo", "barfi", "cake", "bread pakora", "maggi", "french fries"}

TIPS = {**{f: f"Eat {f} — healthy choice!" for f in HEALTHY},
        **{f: f"{f} is often unhealthy — eat in moderation!" for f in JUNK},
        "unknown": "Eat balanced meals and stay hydrated!"}

# ------------------ Game State ------------------
GAME_DURATION = 60  # seconds
MAX_LIVES = 3
scores = {}
leaderboard = []

# ------------------ Helper Functions ------------------
def detect_packaged(img):
    res = yolo_model.predict(img, verbose=False)
    for r in res:
        for b in r.boxes:
            cls = r.names[int(b.cls)]
            if cls in ["bottle", "cup", "can"]:
                return cls
    return None

def classify(img, user):
    if img is None or user.strip() == "":
        return {"Message": "Please upload an image and enter your name.",
                "Score": 0, "Lives": MAX_LIVES, "Remaining": GAME_DURATION}, ""

    # Convert numpy array to PIL
    if isinstance(img, np.ndarray):
        img = Image.fromarray(img)
    if img.mode != "RGB":
        img = img.convert("RGB")

    label = detect_packaged(img)
    conf = 1.0

    if not label:
        out = food_model(img)[0]
        label, conf = out["label"].lower(), out["score"]

    # Determine points
    if label in HEALTHY:
        result = "Healthy 🍏"
        pts = 10
    else:  # everything else is Junk
        result = "Junk 🍔"
        pts = -5

    tip = TIPS.get(label, TIPS["unknown"])

    # Update user stats
    if user not in scores:
        scores[user] = {"score": 0, "lives": MAX_LIVES, "start": time.time()}

    state = scores[user]
    state["score"] += pts
    if "Junk" in result:
        state["lives"] -= 1

    # Check game over
    elapsed = time.time() - state["start"]
    remaining = max(0, GAME_DURATION - int(elapsed))
    over = remaining <= 0 or state["lives"] <= 0

    # Update leaderboard if game over
    board_str = ""
    if over:
        leaderboard.append((user, state["score"]))
        leaderboard.sort(key=lambda x: x[1], reverse=True)
        board_str = "\n".join([f"{i+1}. {n}: {s}" for i, (n, s) in enumerate(leaderboard[:5])])
        msg = f"🏁 Game Over! Final Score: {state['score']}"
        if state["lives"] <= 0:
            msg += " 😵 You lost all lives!"
        else:
            msg += " ⏰ Time up!"
        del scores[user]
        return {"Message": msg, "Score": state["score"], "Lives": state["lives"], "Remaining": 0}, board_str

    # Regular game update
    board_str = "\n".join([f"{i+1}. {n}: {s}" for i, (n, s) in enumerate(leaderboard[:5])])
    msg = f"{result} | +{pts} points | {state['score']} total | ⏱ {remaining}s | ❤️ {state['lives']} lives"
    return {"Message": msg, "Score": state["score"], "Lives": state["lives"], "Remaining": remaining, "Tip": tip}, board_str

def reset(user):
    if user.strip() == "":
        return {"Message": "Enter your name to start!", "Score": 0, "Lives": MAX_LIVES, "Remaining": GAME_DURATION}, ""
    scores[user] = {"score": 0, "lives": MAX_LIVES, "start": time.time()}
    board_str = "\n".join([f"{i+1}. {n}: {s}" for i, (n, s) in enumerate(leaderboard[:5])])
    return {"Message": f"🎮 Game started for {user}!", "Score": 0, "Lives": MAX_LIVES, "Remaining": GAME_DURATION}, board_str

# ------------------ Gradio Interface ------------------
with gr.Blocks() as demo:
    gr.Markdown("# 🍎 Healthy Hero — Food & Waste Challenge")
    gr.Markdown("Upload food items. Get points for healthy choices, lose lives for junk food!")

    with gr.Row():
        name = gr.Textbox(label="Player Name", placeholder="Enter your name")
        image = gr.Image(label="Upload your food item")

    with gr.Row():
        start_btn = gr.Button("🚀 Start Game")
        play_btn = gr.Button("🍴 Classify Food")

    out_json = gr.JSON(label="Game Status")
    leaderboard_box = gr.Textbox(label="Leaderboard", interactive=False)

    start_btn.click(reset, inputs=[name], outputs=[out_json, leaderboard_box])
    play_btn.click(classify, inputs=[image, name], outputs=[out_json, leaderboard_box])

    gr.Markdown("""
    ### 🧩 Rules:
    - ⏱ 60 seconds per round  
    - 🍏 Healthy food: +10 points  
    - 🍔 Junk food: -5 points and lose a life  
    - ❤️ Lose all lives or time → game ends  
    - 🏆 Top 5 scores displayed on leaderboard  
    """)

if __name__ == "__main__":
    demo.launch(share=True)
