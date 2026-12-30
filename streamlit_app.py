
import streamlit as st
from faster_whisper import WhisperModel
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
import tempfile
import os
import torch

# Загрузка модели Whisper
@st.cache_resource
def load_model():
    return WhisperModel(
        "base",
        device="cpu",
        compute_type="int8"
    )


# Загрузка модели ruT5
@st.cache_resource
def load_summarization_model():
    model_name = "cointegrated/rut5-base-absum"

    tokenizer = AutoTokenizer.from_pretrained(model_name)

    summarization_model = AutoModelForSeq2SeqLM.from_pretrained(
        model_name
    )

    return tokenizer, summarization_model


# Функция создания конспекта
def make_summary(text):
    tokenizer, summarization_model = load_summarization_model()

    inputs = tokenizer(
        text,
        return_tensors="pt",
        max_length=512,
        truncation=True
    )

    with torch.no_grad():
        summary_ids = summarization_model.generate(
            inputs["input_ids"],
            attention_mask=inputs["attention_mask"],
            max_new_tokens=120,
            min_new_tokens=20,
            num_beams=4,
            repetition_penalty=2.0,
            no_repeat_ngram_size=3,
            early_stopping=True
        )

    summary = tokenizer.decode(
        summary_ids[0],
        skip_special_tokens=True
    )

    return summary


# Заголовок сайта
st.title("ИИ-конспектировщик")

st.write(
    "Сайт для автоматического создания конспектов "
    "лекций из аудиозаписей."
)

# Выбор способа получения аудио
st.subheader("Добавить аудиозапись")

tab1, tab2 = st.tabs([
    "Загрузить файл",
    "Записать с микрофона"
])

# Первая вкладка — загрузка файла
with tab1:
    uploaded_audio = st.file_uploader(
        "Выберите аудиофайл",
        type=["wav", "mp3", "m4a", "ogg", "flac"]
    )

# Вторая вкладка — запись с микрофона
with tab2:
    recorded_audio = st.audio_input(
        "Нажмите, чтобы записать лекцию",
        sample_rate=16000
    )

# Выбор аудиозаписи
audio_file = (
    uploaded_audio
    if uploaded_audio is not None
    else recorded_audio
)

# Обработка аудиозаписи
if audio_file is not None:

    st.success("Аудиозапись успешно получена!")

    st.write(
        "Название файла:",
        audio_file.name
    )

    # Прослушивание записи
    st.audio(audio_file)

    if st.button("Создать конспект"):

        temp_audio_path = None

        try:
            # Распознавание речи
            with st.spinner("Распознаём аудиозапись..."):

                file_extension = os.path.splitext(
                    audio_file.name
                )[1] or ".wav"

                with tempfile.NamedTemporaryFile(
                    delete=False,
                    suffix=file_extension
                ) as temp_audio:

                    temp_audio.write(audio_file.getvalue())
                    temp_audio_path = temp_audio.name

                whisper_model = load_model()

                segments, info = whisper_model.transcribe(
                    temp_audio_path
                )

                transcript = " ".join(
                    segment.text for segment in segments
                ).strip()

            # Проверка распознанного текста
            if not transcript:

                st.warning(
                    "Не удалось распознать речь в аудиозаписи."
                )

            else:

                st.subheader("Распознанный текст")

                st.text_area(
                    "Текст лекции",
                    transcript,
                    height=250
                )

                # Создание конспекта
                with st.spinner("Создаём конспект..."):

                    summary = make_summary(transcript)

                st.subheader("Готовый конспект")

                st.write(summary)

                # Скачивание конспекта
                st.download_button(
                    label="Скачать конспект",
                    data=summary,
                    file_name="konspekt.txt",
                    mime="text/plain"
                )

        except Exception as error:

            st.error(
                f"Ошибка при обработке: {error}"
            )

        finally:

            # Удаление временного аудиофайла
            if (
                temp_audio_path is not None
                and os.path.exists(temp_audio_path)
            ):
                os.remove(temp_audio_path)
