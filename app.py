import streamlit as st
import tensorflow as tf
from PIL import Image, ImageEnhance
import numpy as np
from fpdf import FPDF
import datetime
import os
import gdown
import pytz

# --- CONFIGURATION DE LA PAGE ---
st.set_page_config(
    page_title="NeuroScan AI | Diagnostic Assisté",
    page_icon="🧠",
    layout="wide"
)

# --- DESIGN CSS PERSONNALISÉ ---
st.markdown("""
<style>
    /* Fond et Overlay */
    [data-testid="stAppViewContainer"] {
        background: linear-gradient(135deg, #f5f7fa 0%, #c3cfe2 100%);
    }
    
    /* Titres */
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

    /* Cartes de résultats */
    .result-card {
        background-color: white;
        padding: 25px;
        border-radius: 15px;
        border-left: 8px solid #1E3A5F;
        box-shadow: 0 10px 25px rgba(0,0,0,0.1);
        margin-top: 20px;
    }

    /* Status Bar */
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

# --- FONCTION : CHARGEMENT DU MODÈLE ---
@st.cache_resource
def load_neuro_model():
    model_path = 'brain_tumor_model_v5_classes.keras'
    # ID du fichier sur Drive (Assurez-vous qu'il est en mode "Public")
    file_id = '1Sn5JMN8Xt3s1Fud6oGERollhC1s8e-UX' 
    url = f'https://drive.google.com/uc?id={file_id}'
    
    if not os.path.exists(model_path):
        with st.spinner("Initialisation du moteur IA en cours..."):
            try:
                gdown.download(url, model_path, quiet=False)
            except:
                st.error("Erreur de téléchargement. Vérifiez l'ID Drive.")
    
    # Architecture MobileNetV2 pour 5 classes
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

# --- LOGO ET ENTÊTE ---
col_logo1, col_logo2, col_logo3 = st.columns([1, 2, 1])
with col_logo2:
    # Utilisation d'un icône cerveau stylisé comme logo
    st.markdown('<div style="text-align:center"><span style="font-size:80px;">🧠</span></div>', unsafe_allow_html=True)
    st.markdown('<p class="main-header">NeuroScan AI</p>', unsafe_allow_html=True)
    st.markdown('<p class="sub-header">Système d\'aide au diagnostic radiologique</p>', unsafe_allow_html=True)

# --- BARRE D'INFOS (DATE ALGERIE) ---
algeria_tz = pytz.timezone('Africa/Algiers')
now = datetime.datetime.now(algeria_tz)
st.markdown(f"""
    <div class="info-bar">
        📍 Algérie | 📅 {now.strftime("%d/%m/%Y")} | ⌚ {now.strftime("%H:%M:%S")}
    </div>
""", unsafe_allow_html=True)

# --- FORMULAIRE PATIENT ---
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

# --- TRAITEMENT ET PRÉDICTION ---
if uploaded_file is not None:
    # Affichage de l'image
    image = Image.open(uploaded_file).convert('RGB')
    st.image(image, width=350, caption="Scanner chargé avec succès")
    
    if st.button("🚀 LANCER L'ANALYSE NEURONALE"):
        model = load_neuro_model()
        
        # Prétraitement
        img_resized = image.resize((224, 224))
        img_array = np.array(img_resized) / 255.0
        img_array = np.expand_dims(img_array, axis=0)
        
        # Prédiction
        with st.spinner("L'IA examine les tissus..."):
            preds = model.predict(img_array)[0]
        
        # Classes (Ordre alphabétique Keras)
        classes = ['Gliome', 'Méningiome', 'Pas de tumeur', 'Pituitaire', 'Image Invalide']
        idx = np.argmax(preds)
        resultat = classes[idx]
        confiance = preds[idx] * 100

        # --- GESTION DU REJET (Unknown) ---
        if resultat == 'Image Invalide' or confiance < 75:
            st.error("❌ ÉCHEC DU DIAGNOSTIC : L'image n'est pas reconnue comme une IRM cérébrale valide ou la qualité est insuffisante.")
            st.info("Veuillez charger un cliché médical authentique en niveaux de gris.")
        else:
            # Affichage Propre
            st.markdown(f"""
                <div class="result-card">
                    <h2 style="color: #1E3A5F; margin-top:0;">Résultat : {resultat}</h2>
                    <h4 style="color: #4A90E2;">Indice de confiance : {confiance:.2f}%</h4>
                    <p style="color: #666; font-size: 0.9em;">Analyse effectuée par MobileNetV2 Fine-Tuned (NeuroScan v5.0)</p>
                </div>
            """, unsafe_allow_html=True)

            # --- GÉNÉRATION DU RAPPORT PDF ---
            pdf = FPDF()
            pdf.add_page()
            
            # En-tête
            pdf.set_fill_color(30, 58, 95)
            pdf.rect(0, 0, 210, 50, 'F')
            pdf.set_text_color(255, 255, 255)
            pdf.set_font('Arial', 'B', 22)
            pdf.cell(0, 30, 'RAPPORT CLINIQUE NEUROSCAN AI', 0, 1, 'C')
            
            # Données Patient
            pdf.set_y(60)
            pdf.set_text_color(0, 0, 0)
            pdf.set_font('Arial', 'B', 12)
            pdf.cell(0, 10, f"DATE DU DIAGNOSTIC : {now.strftime('%d/%m/%Y %H:%M')}", 0, 1, 'R')
            
            pdf.set_font('Arial', 'B', 14)
            pdf.cell(0, 10, "1. IDENTIFICATION DU PATIENT", 1, 1, 'L')
            pdf.set_font('Arial', '', 12)
            pdf.cell(95, 10, f"Nom : {nom}", 0, 0)
            pdf.cell(95, 10, f"Prénom : {prenom}", 0, 1)
            pdf.cell(95, 10, f"Né le : {date_n}", 0, 0)
            pdf.cell(95, 10, f"Lieu : {lieu_n}", 0, 1)
            
            # Résultats
            pdf.ln(10)
            pdf.set_font('Arial', 'B', 14)
            pdf.cell(0, 10, "2. RÉSULTATS DE L'ANALYSE IA", 1, 1, 'L')
            pdf.set_font('Arial', 'B', 16)
            pdf.set_text_color(20, 50, 100)
            pdf.cell(0, 20, f"DIAGNOSTIC : {resultat.upper()}", 0, 1, 'C')
            pdf.set_font('Arial', '', 12)
            pdf.set_text_color(0, 0, 0)
            pdf.cell(0, 10, f"Probabilité calculée : {confiance:.2f}%", 0, 1, 'C')
            
            # Image Scan
            pdf.ln(5)
            image.save("temp_img.jpg")
            pdf.image("temp_img.jpg", x=60, w=90)
            
            # Pied de page
            pdf.set_y(-50)
            pdf.set_font('Arial', 'I', 10)
            pdf.multi_cell(0, 5, "Ce rapport est généré par un système d'intelligence artificielle. Il doit être validé par un neuro-radiologue certifié avant toute décision clinique.", align='C')
            pdf.ln(5)
            pdf.set_font('Arial', 'B', 10)
            pdf.cell(0, 10, f"Ingénieur Responsable : HOUBAD DOUAA", 0, 1, 'C')

            # Téléchargement
            pdf_out = pdf.output(dest='S').encode('latin-1')
            st.write("###")
            st.download_button(
                label="📥 TÉLÉCHARGER LE COMPTE-RENDU PDF",
                data=pdf_out,
                file_name=f"Rapport_{nom}_{prenom}.pdf",
                mime="application/pdf"
            )

# --- PIED DE PAGE ---
st.markdown("---")
st.markdown("""
    <div style="text-align: center; color: #7f8c8d; font-size: 0.8em;">
        © 2026 NeuroScan Pro | Algérie | Développé par <b>HOUBAD Douaa</b><br>
        <i>Master en Ingénierie Biomédicale & IA</i>
    </div>
""", unsafe_allow_html=True)
