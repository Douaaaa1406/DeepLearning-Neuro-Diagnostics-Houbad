import streamlit as st
import tensorflow as tf
from PIL import Image, ImageEnhance
import numpy as np
from fpdf import FPDF
import datetime
import os
import gdown
import pytz

# --- 1. CONFIGURATION DE LA PAGE ---
st.set_page_config(
    page_title="NeuroScan AI | Diagnostic Assisté",
    page_icon="🧠",
    layout="wide"
)

# --- 2. DESIGN CSS PERSONNALISÉ ---
st.markdown("""
<style>
    [data-testid="stAppViewContainer"] {
        background: linear-gradient(135deg, #f5f7fa 0%, #c3cfe2 100%);
    }
    .main-header {
        color: #1E3A5F;
        font-family: 'Helvetica Neue', sans-serif;
        font-size: 2.8em;
        font-weight: 800;
        text-align: center;
        margin-bottom: 5px;
        text-transform: uppercase;
        letter-spacing: 2px;
    }
    .sub-header {
        color: #4A90E2;
        text-align: center;
        font-size: 1.2em;
        margin-bottom: 40px;
        font-style: italic;
    }
    .result-card {
        background-color: white;
        padding: 25px;
        border-radius: 15px;
        border-left: 8px solid #1E3A5F;
        box-shadow: 0 10px 25px rgba(0,0,0,0.1);
        margin-top: 20px;
    }
    .info-bar {
        background-color: #ffffff;
        padding: 15px;
        border-radius: 10px;
        border: 1px solid #e0e0e0;
        text-align: center;
        font-weight: bold;
        color: #1E3A5F;
    }
</style>
""", unsafe_allow_html=True)

# --- 3. CHARGEMENT DU MODÈLE ---
@st.cache_resource
def load_neuro_model():
    model_path = 'brain_tumor_model_v5_classes.keras'
    # ID de ton nouveau modèle 5 classes
    file_id = '1Sn5JMN8Xt3s1Fud6oGERollhC1s8e-UX' 
    url = f'https://drive.google.com/uc?id={file_id}'
    
    if not os.path.exists(model_path):
        with st.spinner("Initialisation du moteur IA en cours..."):
            try:
                gdown.download(url, model_path, quiet=False)
            except Exception as e:
                st.error(f"Erreur de téléchargement : {e}")
    
    # Reconstruction de l'architecture pour 5 classes
    base_model = tf.keras.applications.MobileNetV2(input_shape=(224, 224, 3), include_top=False, weights=None)
    model = tf.keras.Sequential([
        base_model,
        tf.keras.layers.GlobalAveragePooling2D(),
        tf.keras.layers.Dense(256, activation='relu'),
        tf.keras.layers.Dropout(0.5),
        tf.keras.layers.Dense(5, activation='softmax')
    ])
    model.load_weights(model_path)
    return model

# --- 4. ENTÊTE ET LOGO ---
col_logo1, col_logo2, col_logo3 = st.columns([1, 2, 1])
with col_logo2:
    st.markdown('<div style="text-align:center"><span style="font-size:80px;">🧠</span></div>', unsafe_allow_html=True)
    st.markdown('<p class="main-header">NeuroScan AI</p>', unsafe_allow_html=True)
    st.markdown('<p class="sub-header">Système d\'aide au diagnostic radiologique</p>', unsafe_allow_html=True)

# --- 5. BARRE D'INFOS (ALGERIE) ---
algeria_tz = pytz.timezone('Africa/Algiers')
now = datetime.datetime.now(algeria_tz)
st.markdown(f"""
    <div class="info-bar">
        📍 Algérie | 📅 {now.strftime("%d/%m/%Y")} | ⌚ {now.strftime("%H:%M:%S")}
    </div>
""", unsafe_allow_html=True)

# --- 6. FORMULAIRE PATIENT ---
st.write("###")
with st.container():
    col1, col2 = st.columns(2)
    with col1:
        st.subheader("👤 Dossier Patient")
        nom = st.text_input("Nom de famille").upper()
        prenom = st.text_input("Prénom").capitalize()
        date_n = st.date_input("Date de naissance", value=datetime.date(1990, 1, 1))
        lieu_n = st.text_input("Lieu de naissance")

    with col2:
        st.subheader("🖼️ Acquisition Image")
        uploaded_file = st.file_uploader("Charger l'IRM cérébrale (Coupe Axiale)", type=["jpg", "jpeg", "png"])

# --- 7. LOGIQUE DE PRÉDICTION ---
if uploaded_file is not None:
    image = Image.open(uploaded_file).convert('RGB')
    st.image(image, width=350, caption="Scanner chargé avec succès")
    
    if st.button("🚀 LANCER L'ANALYSE NEURONALE"):
        model = load_neuro_model()
        
        # Prétraitement
        img_resized = image.resize((224, 224))
        img_array = np.array(img_resized) / 255.0
        img_array = np.expand_dims(img_array, axis=0)
        
        # Prédiction
        with st.spinner("Analyse spectrale des tissus..."):
            preds = model.predict(img_array)[0]
        
        # --- ORDRE DES CLASSES CORRIGÉ SELON TON COLAB ---
        # 0: Unknown, 1: glioma, 2: meningioma, 3: notumor, 4: pituitary
        classes = ['Image Invalide', 'Gliome', 'Méningiome', 'Pas de tumeur', 'Pituitaire']
        
        idx = np.argmax(preds)
        resultat = classes[idx]
        confiance = preds[idx] * 100

        # Vérification de sécurité
        if resultat == 'Image Invalide' or confiance < 70:
            st.error("❌ ÉCHEC DU DIAGNOSTIC : L'image n'est pas reconnue comme une IRM cérébrale valide.")
            st.info("Veuillez charger un cliché médical authentique en niveaux de gris.")
        else:
            # Affichage Résultat
            st.markdown(f"""
                <div class="result-card">
                    <h2 style="color: #1E3A5F; margin-top:0;">Résultat Final : {resultat}</h2>
                    <h4 style="color: #4A90E2;">Indice de confiance : {confiance:.2f}%</h4>
                    <p style="color: #666; font-size: 0.9em;">Analyse effectuée par MobileNetV2 (NeuroScan v5.0)</p>
                </div>
            """, unsafe_allow_html=True)

            # --- 8. GÉNÉRATION DU RAPPORT PDF ---
            pdf = FPDF()
            pdf.add_page()
            
            # Design Rapport
            pdf.set_fill_color(30, 58, 95)
            pdf.rect(0, 0, 210, 50, 'F')
            pdf.set_text_color(255, 255, 255)
            pdf.set_font('Arial', 'B', 22)
            pdf.cell(0, 30, 'RAPPORT CLINIQUE NEUROSCAN AI', 0, 1, 'C')
            
            pdf.set_y(60)
            pdf.set_text_color(0, 0, 0)
            pdf.set_font('Arial', 'B', 12)
            pdf.cell(0, 10, f"GÉNÉRÉ LE : {now.strftime('%d/%m/%Y %H:%M')}", 0, 1, 'R')
            
            pdf.set_font('Arial', 'B', 14)
            pdf.cell(0, 10, "1. IDENTIFICATION DU PATIENT", 1, 1, 'L')
            pdf.set_font('Arial', '', 12)
            pdf.cell(95, 10, f"Nom : {nom}", 0, 0)
            pdf.cell(95, 10, f"Prénom : {prenom}", 0, 1)
            pdf.cell(95, 10, f"Né le : {date_n}", 0, 0)
            pdf.cell(95, 10, f"Lieu : {lieu_n}", 0, 1)
            
            pdf.ln(10)
            pdf.set_font('Arial', 'B', 14)
            pdf.cell(0, 10, "2. ANALYSE IA", 1, 1, 'L')
            pdf.set_font('Arial', 'B', 16)
            pdf.set_text_color(20, 50, 100)
            pdf.cell(0, 20, f"DIAGNOSTIC : {resultat.upper()}", 0, 1, 'C')
            pdf.set_font('Arial', '', 12)
            pdf.set_text_color(0, 0, 0)
            pdf.cell(0, 10, f"Probabilité : {confiance:.2f}%", 0, 1, 'C')
            
            image.save("temp_img.jpg")
            pdf.image("temp_img.jpg", x=60, w=90)
            
            pdf.set_y(-50)
            pdf.set_font('Arial', 'I', 10)
            pdf.multi_cell(0, 5, "Ce document est une aide au diagnostic issue d'un traitement algorithmique. Une validation par un neuro-radiologue est impérative.", align='C')
            pdf.ln(5)
            pdf.set_font('Arial', 'B', 11)
            pdf.cell(0, 10, f"Ingénieur Responsable : HOUBAD DOUAA", 0, 1, 'C')

            pdf_out = pdf.output(dest='S').encode('latin-1')
            st.write("###")
            st.download_button(
                label="📥 TÉLÉCHARGER LE RAPPORT PDF",
                data=pdf_out,
                file_name=f"Rapport_{nom}_{prenom}.pdf",
                mime="application/pdf"
            )

# --- 9. PIED DE PAGE ---
st.markdown("---")
st.markdown("""
    <div style="text-align: center; color: #7f8c8d; font-size: 0.8em;">
        © 2026 NeuroScan Pro | Algérie | Développé par <b>HOUBAD Douaa</b><br>
        <i>Ingénierie Biomédicale & Intelligence Artificielle</i>
    </div>
""", unsafe_allow_html=True)
