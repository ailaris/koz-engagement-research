import cv2
import streamlit as st
from inference import EngagementPredictor, CLASSES
CLASSES_EN = ["Very Low", "Low", "High", "Very High"]
st.set_page_config(page_title='Сравнение моделей', layout='wide')
st.markdown('''<style>
.stApp {background:#EFF4F8;color:#0C2544}
[data-testid="stHeader"] {background:transparent}
.block-container {padding-top:2rem;max-width:1500px}
.hero {background:#0C2544;color:white;padding:16px 24px;border-radius:12px;margin-bottom:12px}
.hero h2 {color:white;margin:0;font-size:26px}
.panel {background:white;border:1px solid #D3DDE8;border-radius:12px;padding:18px;min-height:320px;color:#0C2544}
.panel h3 {background:#0C8985;color:white;padding:10px;border-radius:8px;font-size:18px;margin:0 0 12px}
.result {font-size:22px;font-weight:700;color:#0C8985;margin:12px 0}
.track {background:#D3DDE8;border-radius:5px;height:8px;margin:4px 0 10px;overflow:hidden}
.fill {background:#0C8985;height:100%;border-radius:5px}
.meta {font-size:13px;color:#435B73}
</style>''', unsafe_allow_html=True)
st.markdown('<div class="hero"><h2>Демонстрация работы моделей</h2>Оценка визуальных признаков вовлечённости</div>', unsafe_allow_html=True)
st.caption('CPU · 112 × 112 · 4 класса · Интервал предсказаний около 2 секунд')
if 'predictor' not in st.session_state:
    st.session_state.predictor = EngagementPredictor()
if 'cap' not in st.session_state:
    st.session_state.cap = None
predictor = st.session_state.predictor
consent = st.checkbox('Я согласен на обработку изображения с камеры в рамках демонстрации. Кадры не сохраняются.')
a,b = st.columns(2)
if a.button('Запустить камеру', disabled=not consent, width="stretch"):
    if st.session_state.cap is None:
        cap = cv2.VideoCapture(0)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        if cap.isOpened():
            st.session_state.cap = cap
            predictor.reset()
        else:
            cap.release()
            st.error('Не удалось открыть камеру. Проверьте разрешения.')
stop = b.button('Остановить камеру', width="stretch")
if (stop or not consent) and st.session_state.cap is not None:
    st.session_state.cap.release()
    st.session_state.cap = None
    predictor.reset()

@st.fragment(run_every=0.2 if st.session_state.cap is not None else None)
def dashboard():
    camera, info = st.columns([3,1], gap="large")
    results = None
    with camera:
        st.subheader('Камера')
        cap = st.session_state.cap
        if cap is not None:
            ok, frame = cap.read()
            if ok:
                box, results, motion = predictor.predict(frame)
                if box is not None:
                    x,y,w,h = map(int,box)
                    cv2.rectangle(frame,(x,y),(x+w,y+h),(133,137,12),2)
                st.image(cv2.cvtColor(frame,cv2.COLOR_BGR2RGB),width="stretch")
                st.caption('Лицо не обнаружено' if box is None else ('Два кадра доступны' if motion else 'Первый кадр: нейтральная карта движения'))
            else:
                predictor.reset()
                st.warning('Кадр недоступен')
        else:
            st.info('Камера выключена')
    with info:
        st.subheader('Методика')
        st.write('CNN + ViT анализирует изображение лица. Fusion и Weighted Fusion используют изображение лица и разность последовательных кадров.')
        st.write('Weighted Fusion отличается обучением с учётом дисбаланса классов.')
        st.caption('Оценки моделей не являются измерением реального внимания или психологического состояния.')
    cols = st.columns(3)
    for col,(name,count) in zip(cols,predictor.params.items()):
        html = f'<div class="panel"><h3>{name}</h3><div class="meta">Параметры: {count:,}</div>'
        if results is not None:
            probs,ms = results[name]
            idx = max(range(4),key=lambda i:probs[i])
            html += f'<div class="result">{CLASSES_EN[idx]}</div>'
            html += f'<div class="meta">{CLASSES[idx]}</div>'
            html += f'<div class="meta">Прямой проход: {ms:.2f} мс</div>'
            for en, ru, p in zip(CLASSES_EN, CLASSES, probs):
                html += f'<div>{en} ({ru}) · {p:.1%}</div><div class="track"><div class="fill" style="width:{p*100:.2f}%"></div></div>'
        else:
            html += '<div class="result">Нет предсказания</div>'
        col.markdown(html+'</div>',unsafe_allow_html=True)

dashboard()
st.caption('Отображается среднее трёх последних предсказаний')
