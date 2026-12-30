
import streamlit as st
from faster_whisper import WhisperModel
import tempfile
import os
import re
from collections import Counter


# Настройки сайта
st.set_page_config(
    page_title="ИИ-конспектировщик",
    page_icon="🎓"
)


# Загрузка модели распознавания речи
@st.cache_resource
def load_model():
    model = WhisperModel(
        "base",
        device="cpu",
        compute_type="int8"
    )
    return model


# Функция создания конспекта
def make_summary(text):

    # Разделяем текст на предложения
    sentences = re.split(r'(?<=[.!?])\s+', text)

    sentences = [
        sentence.strip()
        for sentence in sentences
        if len(sentence.split()) >= 4
    ]

    if not sentences:
        return "Не удалось создать конспект."

    if len(sentences) <= 3:
        return " ".join(sentences)

    # Слова, которые не несут основной смысловой нагрузки
    stop_words = {
        "и", "в", "во", "на", "с", "со", "по", "к",
        "у", "из", "от", "до", "за", "для", "а",
        "но", "или", "что", "это", "как", "так",
        "же", "не", "ни", "он", "она", "они",
        "мы", "вы", "их", "его", "ее", "при",
        "быть", "был", "была", "были", "есть"
    }

    # Считаем частоту значимых слов
    words = re.findall(r"[а-яёa-z]+", text.lower())

    useful_words = [
        word for word in words
        if len(word) > 2 and word not in stop_words
    ]

    frequencies = Counter(useful_words)

    # Оцениваем важность каждого предложения
    scored_sentences = []

    for index, sentence in enumerate(sentences):

        sentence_words = re.findall(
            r"[а-яёa-z]+",
            sentence.lower()
        )

        sentence_words = [
            word for word in sentence_words
            if len(word) > 2 and word not in stop_words
        ]

        if sentence_words:
            score = sum(
                frequencies[word]
                for word in sentence_words
            ) / len(sentence_words)
        else:
            score = 0

        scored_sentences.append(
            (score, index, sentence)
        )

    # Выбираем важные предложения
    count = max(
        3,
        round(len(sentences) * 0.6)
    )

    count = min(count, 8, len(sentences))

    selected = sorted(
        scored_sentences,
        key=lambda item: item[0],
        reverse=True
    )[:count]

    # Возвращаем предложения в исходном порядке
    selected.sort(key=lambda item: item[1])

    summary = " ".join(
        item[2] for item in selected
    )

    return summary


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


# Загрузка готовой записи
with tab1:

    uploaded_audio = st.file_uploader(
        "Выберите аудиофайл",
        type=["wav", "mp3", "m4a", "ogg", "flac"]
    )


# Запись через микрофон
with tab2:

    recorded_audio = st.audio_input(
        "Запишите лекцию",
        sample_rate=16000
    )


# Выбираем аудиозапись
audio_file = (
    uploaded_audio
    if uploaded_audio is not None
    else recorded_audio
)


# Обработка аудиозаписи
if audio_file is not None:

    st.success("Аудиозапись успешно получена!")

    st.write("Название файла:", audio_file.name)

    st.audio(audio_file)

    if st.button("Создать конспект", type="primary"):

        temp_audio_path = None

        try:

            # Сохраняем аудио во временный файл
            file_extension = (
                os.path.splitext(audio_file.name)[1]
                or ".wav"
            )

            with tempfile.NamedTemporaryFile(
                delete=False,
                suffix=file_extension
            ) as temp_audio:

                temp_audio.write(audio_file.getvalue())

                temp_audio_path = temp_audio.name


            # Распознаём речь
            with st.spinner("Распознаём лекцию..."):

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


            # Проверяем результат распознавания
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


                # Создаём конспект
                with st.spinner("Создаём конспект..."):

                    summary = make_summary(transcript)


                st.subheader("Готовый конспект")

                st.write(summary)


                # Скачивание результата
                st.download_button(
                    label="Скачать конспект",
                    data=summary,
                    file_name="konspekt.txt",
                    mime="text/plain"
                )

                st.success("Конспект успешно создан!")


        except Exception as error:

            st.error(
                f"Ошибка при обработке: {error}"
            )


        finally:

            # Удаляем временный аудиофайл
            if (
                temp_audio_path is not None
                and os.path.exists(temp_audio_path)
            ):
                os.remove(temp_audio_path)
