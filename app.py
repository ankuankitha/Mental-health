
import streamlit as st
import cv2
import numpy as np
from PIL import Image

st.set_page_config(page_title="MindEase AI", layout="wide")

# ------------------ UI ------------------
st.title("🧠 MindEase AI Companion")
st.caption("Lightweight Streamlit version – 100% deployable")

tabs = st.tabs(["Emotion Detection", "Chatbot", "Music Suggestions", "About"])

# ------------------ Emotion Detection ------------------
with tabs[0]:
    st.subheader("😊 Emotion Detection (OpenCV Haar)")

    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    smile_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_smile.xml")

    uploaded = st.file_uploader("Upload face image", type=["jpg","png","jpeg"])

    def detect(img):
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray,1.3,5)
        emotion="Neutral"

        for (x,y,w,h) in faces:
            roi=gray[y:y+h,x:x+w]
            smiles=smile_cascade.detectMultiScale(roi,1.8,20)
            if len(smiles)>0:
                emotion="Happy"
            cv2.rectangle(img,(x,y),(x+w,y+h),(0,255,0),2)

        return img,emotion

    if uploaded:
        img = np.array(Image.open(uploaded).convert("RGB"))
        out,emo = detect(img)
        st.image(out,use_column_width=True)
        st.success(f"Detected Emotion: {emo}")

# ------------------ Chatbot ------------------
with tabs[1]:
    st.subheader("💬 Mental Health Chatbot")

    if "chat" not in st.session_state:
        st.session_state.chat=[]

    user=st.text_input("You:")

    def reply(msg):
        msg=msg.lower()
        if "sad" in msg: return "I'm here for you. It's okay to feel sad sometimes."
        if "happy" in msg: return "That's wonderful! Keep smiling 🌸"
        if "stress" in msg: return "Try taking a deep breath and relaxing."
        if "hi" in msg or "hello" in msg: return "Hello! I'm your MindEase assistant 😊"
        return "I'm listening. Tell me more."

    if st.button("Send"):
        if user:
            st.session_state.chat.append(("You",user))
            st.session_state.chat.append(("Bot",reply(user)))

    for sender,msg in st.session_state.chat:
        st.write(f"**{sender}:** {msg}")

# ------------------ Music Suggestions ------------------
with tabs[2]:
    st.subheader("🎵 Mood Based Music Suggestions")

    mood=st.selectbox("Select your mood",["Happy","Sad","Relaxed","Energetic"])

    songs={
        "Happy":["Happy - Pharrell Williams","Best Day Of My Life"],
        "Sad":["Let Her Go","Someone Like You"],
        "Relaxed":["Weightless","River Flows In You"],
        "Energetic":["Believer","Thunder"]
    }

    st.write("Suggested Songs:")
    for s in songs[mood]:
        st.write("🎶",s)

# ------------------ About ------------------
with tabs[3]:
    st.info("""
MindEase AI Companion  
Lightweight Streamlit Deployment Version  
Emotion Detection + Chatbot + Music Suggestions  

This version is fully compatible with Streamlit Cloud.
""")
