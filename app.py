from pathlib import Path
import pickle
import pandas as pd
import streamlit as st
from inference import predict

ROOT = Path(__file__).resolve().parent
st.set_page_config(page_title='Прогноз стоимости авто', layout='wide')
st.title('Прогноз стоимости автомобиля')
st.caption('Линейные модели • ДЗ-1 • Регрессия')

@st.cache_resource
def load_model():
    with (ROOT / 'model.pickle').open('rb') as f:
        return pickle.load(f)

if not (ROOT / 'model.pickle').exists():
    st.error('Обученная модель отсутствует. Выполните python run_all.py и перезапустите приложение.')
    st.stop()

m = load_model()
st.write('Модель:', m['model_name'])
a, b = st.columns(2)
a.metric('R² на test', f"{m['metrics']['R2_test']:.3f}")
b.metric('Прогнозы с ошибкой ≤ 10%', f"{m['metrics']['business_test']:.1%}")
t1, t2, t3 = st.tabs(['Прогноз', 'EDA', 'Коэффициенты'])
labels = {'year':'Год выпуска', 'km_driven':'Пробег, км', 'mileage':'Экономичность, км/л или км/кг', 'engine':'Объём двигателя, см³', 'max_power':'Мощность, bhp', 'seats':'Число мест', 'fuel':'Топливо', 'seller_type':'Тип продавца', 'transmission':'Коробка передач', 'owner':'Владельцы'}
with t1:
    st.subheader('Один автомобиль')
    with st.form('single'):
        vals = {}
        cols = st.columns(2)
        for i, c in enumerate(m['features']):
            with cols[i % 2]:
                label = labels.get(c, c)
                if c in m['categories']:
                    options = m['categories'][c]
                    vals[c] = st.selectbox(label, options, index=options.index(m['defaults'][c]))
                elif c in ['year','km_driven','engine','seats']:
                    vals[c] = st.number_input(label, min_value=0, value=int(m['defaults'][c]), step=1)
                else:
                    vals[c] = st.number_input(label, min_value=0.0, value=float(m['defaults'][c]), step=0.1)
        run = st.form_submit_button('Рассчитать цену')
    if run:
        try:
            v = predict(pd.DataFrame([vals]), m)[0]
            st.metric('Прогноз цены (в единицах датасета)', f'{v:,.0f}')
            if v < 0: st.warning('Отрицательный прогноз: линейная модель плохо применима к этому объекту.')
        except Exception as e:
            st.error(str(e))
    st.subheader('Пакетный прогноз CSV')
    st.caption('Обязательные столбцы: ' + ', '.join(m['features']))
    template = pd.DataFrame([m['defaults']])[m['features']].to_csv(index=False).encode('utf-8-sig')
    st.download_button('Скачать пример CSV', template, 'example.csv', 'text/csv')
    upload = st.file_uploader('CSV с признаками автомобилей', type=['csv'])
    if upload is not None:
        try:
            df = pd.read_csv(upload)
            if df.empty: raise ValueError('Файл не содержит объектов')
            df['predicted_price'] = predict(df, m)
            st.dataframe(df)
            if (df['predicted_price'] < 0).any(): st.warning('Есть отрицательные прогнозы; проверьте входные характеристики.')
            st.download_button('Скачать прогнозы', df.to_csv(index=False).encode('utf-8-sig'), 'predictions.csv', 'text/csv')
        except Exception as e:
            st.error(f'Не удалось обработать CSV: {e}')
with t2:
    st.subheader('Исследование обучающей выборки')
    for fn, caption in [('distributions.png','Распределение цены и цены по типу топлива'),('correlation.png','Корреляции числовых признаков')]:
        path = ROOT / 'eda' / fn
        if path.exists(): st.image(str(path), caption=caption)
        else: st.info(f'График {fn} появится после выполнения ноутбука.')
with t3:
    st.subheader('Веса обученной модели')
    st.caption(m['coefficient_note'])
    co = pd.Series(m['coefficients'], name='Коэффициент').sort_values(key=abs, ascending=False)
    st.bar_chart(co)
    st.dataframe(co.to_frame())
    st.caption('Знак показывает направление связи при прочих равных; корреляция признаков ограничивает интерпретацию.')
