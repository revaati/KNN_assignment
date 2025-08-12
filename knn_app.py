import streamlit as st
import pickle as pkl

model = pkl.load(open('knn_5.pkl', 'rb'))
scaler = pkl.load(open('scaler.pkl', 'rb'))
st.title('KNN Age-Salary Classifier')

age = st.number_input('Enter your age:')
salary = st.number_input('Enter your salary:')

if st.button('Submit'):
    input_data = [[age, salary]]
    input_data_scaler = scaler.transform(input_data)
    predicted_premium = model.predict(input_data_scaler)
    st.success(f'Estimated Insurance Premium: {predicted_premium[0]:.2f}')