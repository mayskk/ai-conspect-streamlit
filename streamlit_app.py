import streamlit as st
from faster_whisper import WhisperModel
@st.cache_resource
def load_model():
    model = WhisperModel(
        "base",
        device="cpu",
        compute_type="int8"
    )

    return model


model = load_model()
st.title("ИИ-конспектировщик")

st.write("Сайт для автоматического создания конспектов лекций из аудиозаписей.")

audio_file = st.file_uploader(
    "Загрузите аудиозапись лекции",
    type=["wav", "mp3", "m4a", "ogg", "flac"]
)

if audio_file is not None:
    st.success("Аудиозапись успешно загружена!")

    st.write("Название файла:", audio_file.name)
