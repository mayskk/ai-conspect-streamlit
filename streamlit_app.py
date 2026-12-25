import streamlit as st
from faster_whisper import WhisperModel
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
import tempfile
import os
import torch

# Загрузка модели Whisper
@st.cache_resource
def load_model():
    model = WhisperModel(
        "base",
        device="cpu",
        compute_type="int8"
    )
    return model


model = load_model()
# Загрузка модели для создания конспекта
@st.cache_resource
def load_summarization_model():
    model_name = "cointegrated/rut5-base-absum"

    tokenizer = AutoTokenizer.from_pretrained(model_name)

    summarization_model = AutoModelForSeq2SeqLM.from_pretrained(
        model_name
    )

    return tokenizer, summarization_model
# Заголовок сайта
st.title("ИИ-конспектировщик")

st.write(
    "Сайт для автоматического создания конспектов "
    "лекций из аудиозаписей."
)

# Загрузка аудиофайла
audio_file = st.file_uploader(
    "Загрузите аудиозапись лекции",
    type=["wav", "mp3", "m4a", "ogg", "flac"]
)

# Проверка загрузки аудио
if audio_file is not None:
    st.success("Аудиозапись успешно загружена!")

    st.write("Название файла:", audio_file.name)

    # Кнопка распознавания речи
    if st.button("Распознать речь"):

        with st.spinner("Распознаём аудиозапись..."):

            # Создание временного файла
            file_extension = os.path.splitext(audio_file.name)[1]

            with tempfile.NamedTemporaryFile(
                delete=False,
                suffix=file_extension
            ) as temp_audio:

                temp_audio.write(audio_file.getvalue())
                temp_audio_path = temp_audio.name

            try:
                # Распознавание речи
                segments, info = model.transcribe(
                    temp_audio_path
                )

                # Сбор распознанного текста
                transcript = ""

                for segment in segments:
                    transcript += segment.text + " "

                # Вывод результата
                st.subheader("Распознанный текст")
                st.write(transcript)

            except Exception as error:
                st.error(f"Ошибка при распознавании: {error}")

            finally:
                # Удаление временного файла
                if os.path.exists(temp_audio_path):
                    os.remove(temp_audio_path)
