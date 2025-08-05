import streamlit as st
import cv2
import numpy as np
import face_recognition
import requests
from PIL import Image

# 🎯 Load Known Players (Face Encodings)
players = {
    "virat_kohli": {
        "name": "Virat Kohli",
        "image": "https://upload.wikimedia.org/wikipedia/commons/7/71/Virat_Kohli.jpg",
        "api_id": "253802"
    },
    "rohit_sharma": {
        "name": "Rohit Sharma",
        "image": "https://upload.wikimedia.org/wikipedia/commons/c/c8/Rohit_Sharma_%28cropped%29.jpg",
        "api_id": "34102"
    }
}

known_faces = []
known_names = []

for player, data in players.items():
    response = requests.get(data["image"])
    if response.status_code == 200:
        img_np = np.frombuffer(response.content, np.uint8)
        img = cv2.imdecode(img_np, cv2.IMREAD_COLOR)
        face_encoding = face_recognition.face_encodings(img)
        if face_encoding:
            known_faces.append(face_encoding[0])
            known_names.append(player)

# 🎯 Function to Fetch Player Stats
def fetch_player_data(player_id):
    api_key = "YOUR_CRICAPI_KEY"  # Replace this with your actual key
    url = f"https://api.cricapi.com/v1/players/{player_id}?apikey={api_key}"
    response = requests.get(url)
    if response.status_code == 200:
        return response.json()
    return None

# 🎯 Streamlit UI
st.title("🏏 Cricket Player Face Recognition")
st.write("Upload an image of a cricketer. We'll identify them and fetch their stats.")

uploaded_file = st.file_uploader("Upload a Player's Image", type=["jpg", "jpeg", "png"])

if uploaded_file:
    image = Image.open(uploaded_file)
    st.image(image, caption="Uploaded Image", use_column_width=True)

    image_np = np.array(image)
    rgb_image = cv2.cvtColor(image_np, cv2.COLOR_RGB2BGR)
    face_encodings = face_recognition.face_encodings(rgb_image)

    if face_encodings:
        face_encoding = face_encodings[0]
        matches = face_recognition.compare_faces(known_faces, face_encoding)

        if True in matches:
            matched_index = matches.index(True)
            player_id = known_names[matched_index]
            player_info = players[player_id]

            stats = fetch_player_data(player_info["api_id"])
            if stats:
                st.success(f"🎉 Recognized: {player_info['name']}")
                st.image(player_info["image"], caption=player_info["name"], width=200)
                st.subheader("🏆 Player Achievements:")
                for stat in stats.get("data", {}).get("career", []):
                    st.write(f"**{stat['type']}**: {stat.get('runs', 'N/A')} runs, {stat.get('wickets', 'N/A')} wickets")
            else:
                st.warning("Player recognized but stats not available.")
        else:
            st.error("Player not found in the database.")
    else:
        st.error("No face detected in the uploaded image.")
