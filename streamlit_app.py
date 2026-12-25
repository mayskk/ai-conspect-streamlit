import streamlit as st

st.title("ИИ-конспектировщик")

st.write("Сайт для автоматического создания конспектов лекций из аудиозаписей.")

audio_file = st.file_uploader(
    "Загрузите аудиозапись лекции",
    type=["wav", "mp3", "m4a", "ogg", "flac"]
)
