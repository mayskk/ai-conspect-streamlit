
import streamlit as st
from faster_whisper import WhisperModel
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
import tempfile
import os
import torch
import re
from collections import Counter

# Настройки страницы
st.set_page_config(
    page_title="ИИ-конспектировщик",
    page_icon="🎓",
    layout="centered"
)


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

    model = AutoModelForSeq2SeqLM.from_pretrained(
        model_name
    )

    model.eval()

    return tokenizer, model


# Запасной алгоритм создания конспекта
def extractive_summary(text):

    sentences = re.split(
        r'(?<=[.!?])\s+',
        text.strip()
    )

    sentences = [
        sentence.strip()
        for sentence in sentences
        if len(sentence.split()) >= 4
    ]

    if len(sentences) <= 3:
        return " ".join(sentences)

    stop_words = {
        "и", "в", "во", "на", "с", "со", "по", "к", "у",
        "из", "от", "до", "за", "для", "а", "но", "или",
        "что", "это", "как", "так", "же", "не", "ни",
        "он", "она", "они", "мы", "вы", "их", "его",
        "ее", "который", "которая", "которые", "при",
        "быть", "был", "была", "были", "есть"
    }

    words = re.findall(r"[а-яёa-z]+", text.lower())

    words = [
        word for word in words
        if len(word) > 2 and word not in stop_words
    ]

    frequencies = Counter(words)

    scored_sentences = []

    for index, sentence in enumerate(sentences):

        sentence_words = re.findall(
            r"[а-яёa-z]+",
            sentence.lower()
        )

        useful_words = [
            word for word in sentence_words
            if len(word) > 2 and word not in stop_words
        ]

        if useful_words:
            score = sum(
                frequencies[word] for word in useful_words
            ) / len(useful_words)
        else:
            score = 0

        scored_sentences.append((score, index, sentence))

    count = max(3, round(len(sentences) * 0.4))
    count = min(count, 8, len(sentences))

    selected = sorted(
        scored_sentences,
        key=lambda item: item[0],
        reverse=True
    )[:count]

    selected.sort(key=lambda item: item[1])

    return " ".join(
        item[2] for item in selected
    )


# Создание конспекта с помощью ruT5
def make_summary(text):

    tokenizer, model = load_summarization_model()

    sentences = re.split(
        r'(?<=[.!?])\s+',
        text.strip()
    )

    # Разделение длинного текста на части
    chunks = []
    current_chunk = ""

    for sentence in sentences:

        if not sentence.strip():
            continue

        candidate = (
            current_chunk + " " + sentence
        ).strip()

        token_count = len(
            tokenizer.encode(
                candidate,
                add_special_tokens=True
            )
        )

        if token_count > 400 and current_chunk:
            chunks.append(current_chunk)
            current_chunk = sentence
        else:
            current_chunk = candidate

    if current_chunk:
        chunks.append(current_chunk)

    summaries = []

    # Обработка каждой части
    for chunk in chunks:

        inputs = tokenizer(
            chunk,
            return_tensors="pt",
            max_length=512,
            truncation=True
        )

        with torch.no_grad():

            summary_ids = model.generate(
                inputs["input_ids"],
                attention_mask=inputs["attention_mask"],
                max_new_tokens=150,
                num_beams=4,
                repetition_penalty=2.0,
                no_repeat_ngram_size=3,
                length_penalty=1.2,
                early_stopping=True
            )

        summary = tokenizer.decode(
            summary_ids[0],
            skip_special_tokens=True
        ).strip()

        # Проверка качества результата
        original_words = len(chunk.split())
        summary_words = len(summary.split())

        if (
            not summary
            or summary_words < 8
            or summary_words < original_words * 0.15
        ):
            summary = extractive_summary(chunk)

        summaries.append(summary)

    result = " ".join(summaries).strip()

    # Удаление случайных повторов предложений
    unique_sentences = []
    seen = set()

    for sentence in re.split(
        r'(?<=[.!?])\s+',
        result
    ):

        normalized = sentence.lower().strip()

        if normalized and normalized not in seen:
            seen.add(normalized)
            unique_sentences.append(sentence)

    return " ".join(unique_sentences)


# Заголовок сайта
st.title("🎓 ИИ-конспектировщик")

st.write(
    "Сайт для автоматического создания конспектов "
    "лекций из аудиозаписей."
)

# Выбор способа получения аудио
st.subheader("Добавить аудиозапись")

tab1, tab2 = st.tabs([
    "📁 Загрузить файл",
    "🎙️ Записать с микрофона"
])

with tab1:

    uploaded_audio = st.file_uploader(
        "Выберите аудиофайл",
        type=["wav", "mp3", "m4a", "ogg", "flac"]
    )

with tab2:

    recorded_audio = st.audio_input(
        "Запишите лекцию",
        sample_rate=16000
    )

# Выбор аудио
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

    st.audio(audio_file)

    if st.button(
        "Создать конспект",
        type="primary"
    ):

        temp_audio_path = None

        try:

            # Сохранение временного аудиофайла
            file_extension = (
                os.path.splitext(audio_file.name)[1]
                or ".wav"
            )

            with tempfile.NamedTemporaryFile(
                delete=False,
                suffix=file_extension
            ) as temp_audio:

                temp_audio.write(
                    audio_file.getvalue()
                )

                temp_audio_path = temp_audio.name

            # Распознавание речи
            with st.spinner(
                "Распознаём лекцию..."
            ):

                whisper_model = load_model()

                segments, info = whisper_model.transcribe(
                    temp_audio_path,
                    language="ru",
                    beam_size=5,
                    vad_filter=True
                )

                transcript = " ".join(
                    segment.text for segment in segments
                ).strip()

            if not transcript:

                st.warning(
                    "Не удалось распознать речь. "
                    "Попробуйте другую запись."
                )

            else:

                st.subheader("Распознанный текст")

                st.text_area(
                    "Текст лекции",
                    transcript,
                    height=250
                )

                # Создание конспекта
                with st.spinner(
                    "Создаём конспект..."
                ):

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

                st.success(
                    "Конспект успешно создан!"
                )

        except Exception as error:

            st.error(
                f"Ошибка при обработке: {error}"
            )

        finally:

            # Удаление временного файла
            if (
                temp_audio_path is not None
                and os.path.exists(temp_audio_path)
            ):
                os.remove(temp_audio_path)
